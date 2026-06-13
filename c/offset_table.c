/* offset_table.c
 *
 * Compaction offset table with a compile-time-adaptive segment LUT:
 *   NUM_VECTORS <= 256 -> 8-bit segments  (256-entry table,  ~4 KB, fits L1)
 *   NUM_VECTORS >  256 -> 16-bit segments (64K-entry table,   2 MB, scales to
 *                                         512x512 / 1024x1024 bitmatrices)
 *
 * The small 8-bit table keeps the offset phase in L1 for the common 256-object
 * case; the 16-bit table is retained for large matrices.  Both produce the
 * identical offset vector, verified here against a scalar reference.
 *
 * Build: make c   (auto-discovered)
 *   default             -> 8-bit LUT  (NUM_VECTORS = 256)
 *   -DNUM_VECTORS=512   -> 16-bit LUT
 *
 * Optimisation note: this is the size-adaptive variant of the offset table
 * that lives (16-bit only) in bitvectors.c.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <immintrin.h>

#ifndef NUM_VECTORS
#define NUM_VECTORS 256
#endif

#ifndef BITS
#define BITS        256
#endif

#ifndef SET_BITS
#define SET_BITS    8
#endif

#ifndef PASSES
#define PASSES      5
#endif

#ifndef RUNS
#define RUNS        10000000
#endif

#define VEC_REGS         (((BITS) + 255) / 256)
#define ACTIVE_WORDS     ((NUM_VECTORS) / 64)
#define VECTORS_PER_WORD 64

#if ((NUM_VECTORS % 16) != 0)
#error "offset_table requires NUM_VECTORS to be a multiple of 16"
#endif

#if (NUM_VECTORS <= 256)
#define SEG_BITS 8
#else
#define SEG_BITS 16
#endif

typedef union {
    __m256i  reg[VEC_REGS];
    uint64_t word[VEC_REGS * 4];
} Vector;

/* ------------------------------------------------------------------ */
/*  vertical live-set (needed to produce a realistic live_set)        */
/* ------------------------------------------------------------------ */
#define DENSE_PASS(acc, block)                                          \
  do {                                                                  \
    for (int _r = 0; _r < VEC_REGS; _r++) {                             \
      __m256i t0 = _mm256_setzero_si256();                              \
      __m256i t1 = _mm256_setzero_si256();                              \
      __m256i t2 = _mm256_setzero_si256();                              \
      __m256i t3 = _mm256_setzero_si256();                              \
      for (int _i = 0; _i < VECTORS_PER_WORD; _i += 8) {                \
        t0 = _mm256_or_si256(t0, (block)[_i+0].reg[_r]);                \
        t1 = _mm256_or_si256(t1, (block)[_i+1].reg[_r]);                \
        t2 = _mm256_or_si256(t2, (block)[_i+2].reg[_r]);                \
        t3 = _mm256_or_si256(t3, (block)[_i+3].reg[_r]);                \
        t0 = _mm256_or_si256(t0, (block)[_i+4].reg[_r]);                \
        t1 = _mm256_or_si256(t1, (block)[_i+5].reg[_r]);                \
        t2 = _mm256_or_si256(t2, (block)[_i+6].reg[_r]);                \
        t3 = _mm256_or_si256(t3, (block)[_i+7].reg[_r]);                \
      }                                                                 \
      acc[_r] = _mm256_or_si256(acc[_r],                                \
            _mm256_or_si256(                                            \
                _mm256_or_si256(t0, t1),                                \
                _mm256_or_si256(t2, t3)));                              \
    }                                                                   \
  } while (0)

__attribute__((noinline))
static void compute_live_set(Vector *restrict out, const Vector *restrict vecs, int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;

    for (int p = 0; p < passes; p++) {
        __m256i acc[VEC_REGS];
        for (int r = 0; r < VEC_REGS; r++)
            acc[r] = _mm256_setzero_si256();

        for (int w = 0; w < ACTIVE_WORDS; w++) {
            uint64_t a = active[w];
            if (a == 0)
                continue;
            const Vector *block = vecs + w * VECTORS_PER_WORD;
            if (a == ~0ULL) {
                DENSE_PASS(acc, block);
            } else {
                while (a) {
                    int b = __builtin_ctzll(a);
                    a &= a - 1;
                    for (int r = 0; r < VEC_REGS; r++)
                        acc[r] = _mm256_or_si256(acc[r], block[b].reg[r]);
                }
            }
        }
        for (int r = 0; r < VEC_REGS; r++)
            out->reg[r] = acc[r];
        for (int j = 0; j < ACTIVE_WORDS; j++)
            active[j] &= out->word[j];
    }
}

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

    for (int i = 0; i < NUM_VECTORS / 8; i += 2) {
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

    for (int i = 0; i < NUM_VECTORS / 16; i += 2) {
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
    for (int i = 0; i < NUM_VECTORS; i++) {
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
    static Vector vectors[NUM_VECTORS];
    static Vector result;
    uint16_t offsets[NUM_VECTORS];
    uint16_t ref_offsets[NUM_VECTORS];

    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > BITS) range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;
            int word = bit >> 6;
            int b = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(vectors[i].word[word] & mask)) {
                vectors[i].word[word] |= mask;
                set++;
            }
        }
    }
    {
        int root = NUM_VECTORS - 1;
        int word = root >> 6;
        int b = root & 63;
        uint64_t mask = 1ULL << b;
        for (int i = 0; i < NUM_VECTORS; i++)
            vectors[i].word[word] |= mask;
    }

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
    for (int i = 0; i < NUM_VECTORS; i++) {
        if (offsets[i] != ref_offsets[i])
            ok = 0;
        sum += offsets[i];
    }

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run = (sec / RUNS) * 1e9;
    size_t lut_bytes = sizeof(offset_delta_table) + sizeof(dead_count_table);

    printf("offset_table : adaptive segment LUT (%d-bit segments)\n", SEG_BITS);
    printf("matrix       : %dx%d (%d live bits)\n", NUM_VECTORS, BITS,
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
