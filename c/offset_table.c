/* offset_table.c
 *
 * Compaction offset table with a compile-time-adaptive segment LUT:
 *   NUM_BITS <= 256 -> 8-bit segments  (256-entry table,  ~4 KB, fits L1)
 *   NUM_BITS >  256 -> 16-bit segments (64K-entry table,   2 MB, scales to
 *                                         512x512 / 1024x1024 bitmatrices)
 *
 * The small 8-bit table keeps the offset phase in L1 for the common 256-object
 * case; the 16-bit table is retained for large matrices.  Both produce the
 * identical offset vector, verified here against a scalar reference.
 *
 * Build: make c   (auto-discovered)
 *   default             -> 8-bit LUT  (NUM_BITS = 256)
 *   -DNUM_BITS=512   -> 16-bit LUT
 *
 * Optimisation note: this is the size-adaptive variant of the offset table
 * that lives (16-bit only) in bitvectors.c.
 */

#include "config.h"
#include "peel.h"

#if ((NUM_BITS % 16) != 0)
#error "offset_table requires NUM_BITS to be a multiple of 16"
#endif

#if (NUM_BITS <= 256)
#define SEG_BITS 8
#else
#define SEG_BITS 16
#endif

/* ------------------------------------------------------------------ */
/*  adaptive offset LUT                                               */
/* ------------------------------------------------------------------ */
#if (SEG_BITS == 8)

typedef union {
    __m128i vec;
    uint16_t lane[8];
} OffsetDelta;

static OffsetDelta offset_delta_table[1 << 8] __attribute__((aligned(16)));
static uint8_t dead_count_table[1 << 8];

static void init_offset_tables(void)
{
    for (int bits = 0; bits < (1 << 8); bits++) {
        int live_before = 0;
        for (int i = 0; i < 8; i++) {
            offset_delta_table[bits].lane[i] = (uint16_t)(i - live_before);
            live_before += (bits >> i) & 1;
        }
        dead_count_table[bits] = (uint8_t)(8 - live_before);
    }
}

__attribute__((noinline))
static void compute_offset_table(uint16_t *restrict offsets,
                                 const uint64_t *restrict live_set)
{
    const uint8_t *live_bytes = (const uint8_t *)live_set;
    int dead_before = 0;

    for (int i = 0; i < NUM_BITS / 8; i += 2) {
        uint8_t bits0 = live_bytes[i + 0];
        uint8_t bits1 = live_bytes[i + 1];
        int dead0 = dead_count_table[bits0];
        __m128i base0 = _mm_set1_epi16((short)dead_before);
        __m128i base1 = _mm_set1_epi16((short)(dead_before + dead0));

        __m128i lo = _mm_add_epi16(offset_delta_table[bits0].vec, base0);
        __m128i hi = _mm_add_epi16(offset_delta_table[bits1].vec, base1);
        __m256i out = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        _mm256_storeu_si256((__m256i *)(offsets + i * 8), out);

        dead_before += dead0 + dead_count_table[bits1];
    }
}

#else  /* SEG_BITS == 16 */

typedef union {
    __m256i vec;
    uint16_t lane[16];
} OffsetDelta;

static OffsetDelta offset_delta_table[1 << 16] __attribute__((aligned(32)));
static uint8_t dead_count_table[1 << 16];

static void init_offset_tables(void)
{
    for (int bits = 0; bits < (1 << 16); bits++) {
        int live_before = 0;
        for (int i = 0; i < 16; i++) {
            offset_delta_table[bits].lane[i] = (uint16_t)(i - live_before);
            live_before += (bits >> i) & 1;
        }
        dead_count_table[bits] = (uint8_t)(16 - live_before);
    }
}

__attribute__((noinline))
static void compute_offset_table(uint16_t *restrict offsets,
                                 const uint64_t *restrict live_set)
{
    const uint16_t *live_halves = (const uint16_t *)live_set;
    int dead_before = 0;

    for (int i = 0; i < NUM_BITS / 16; i += 2) {
        uint16_t bits0 = live_halves[i + 0];
        uint16_t bits1 = live_halves[i + 1];
        int dead0 = dead_count_table[bits0];
        __m256i base0 = _mm256_set1_epi16((short)dead_before);
        __m256i base1 = _mm256_set1_epi16((short)(dead_before + dead0));

        _mm256_storeu_si256((__m256i *)(offsets + i * 16),
                            _mm256_add_epi16(offset_delta_table[bits0].vec, base0));
        _mm256_storeu_si256((__m256i *)(offsets + i * 16 + 16),
                            _mm256_add_epi16(offset_delta_table[bits1].vec, base1));
        dead_before += dead0 + dead_count_table[bits1];
    }
}

#endif

/* ------------------------------------------------------------------ */
/*  scalar reference                                                  */
/* ------------------------------------------------------------------ */
static void scalar_offset_table(uint16_t *restrict offsets,
                                const uint64_t *restrict live_set)
{
    /* offset[i] = old_index - new_index = number of dead bits before i */
    int dead_before = 0;
    for (int i = 0; i < NUM_BITS; i++) {
        offsets[i] = (uint16_t)dead_before;
        int alive = (live_set[i >> 6] >> (i & 63)) & 1;
        if (!alive)
            dead_before++;
    }
}

/* ------------------------------------------------------------------ */

int main(void)
{
    srand(time(NULL));
    static Vector vectors[NUM_BITS];
    static Vector result;
    uint16_t offsets[NUM_BITS];
    uint16_t ref_offsets[NUM_BITS];

    build_graph(vectors);
    mark_root_rows(vectors);

    compute_live_set(&result, vectors, PASSES);
    init_offset_tables();

    /* benchmark */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_offset_table(offsets, result.word);
        asm volatile("" : : "m"(offsets) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    /* verify */
    scalar_offset_table(ref_offsets, result.word);
    int ok = 1;
    unsigned sum = 0;
    for (int i = 0; i < NUM_BITS; i++) {
        if (offsets[i] != ref_offsets[i])
            ok = 0;
        sum += offsets[i];
    }

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run = (sec / RUNS) * 1e9;
    size_t lut_bytes = sizeof(offset_delta_table) + sizeof(dead_count_table);

    printf("offset_table : adaptive segment LUT (%d-bit segments)\n", SEG_BITS);
    printf("matrix       : %dx%d (%d live bits)\n", NUM_BITS, NUM_BITS,
           __builtin_popcountll(result.word[0]) +
           (ACTIVE_WORDS > 1 ? __builtin_popcountll(result.word[1]) : 0) +
           (ACTIVE_WORDS > 2 ? __builtin_popcountll(result.word[2]) : 0) +
           (ACTIVE_WORDS > 3 ? __builtin_popcountll(result.word[3]) : 0));
    printf("LUT footprint: %zu bytes (%.1f KB)\n", lut_bytes, lut_bytes / 1024.0);
    printf("%d runs x offset table in %.3f s\n", RUNS, sec);
    printf("time         : %.1f ns/run\n", ns_run);
    printf("offset sum   : %u\n", sum);
    printf("verify       : %s\n", ok ? "PASS" : "FAIL");

    return 0;
}
