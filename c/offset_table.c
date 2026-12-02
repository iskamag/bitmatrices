/* offset_table.c
 *
 * Compaction offset table: offsets[i] = count of dead bits before i.
 * Compares the compile-time-adaptive 8/16-bit segment LUT (AVX2) against
 * a LUT-free AVX-512 BITALG prefix-rank kernel (block-local base folding).
 */
#include "config.h"
#include "peel.h"
#include <string.h>

#if (NUM_BITS <= 0 || NUM_BITS > 65536 || (NUM_BITS % 64) != 0)
#error "offset_table requires 0 < NUM_BITS <= 65536 and a multiple of 64"
#endif

#if (NUM_BITS <= 256)
#define SEG_BITS 8
#else
#define SEG_BITS 16
#endif

/* ------------------------------------------------------------------ */
/*  adaptive offset LUT (AVX2)                                         */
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

__attribute__((target("avx2"), noinline))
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

__attribute__((target("avx2"), noinline))
static void compute_offset_table(uint16_t *restrict offsets,
                                 const uint64_t *restrict live_set)
{
    const uint8_t *live_bytes = (const uint8_t *)live_set;
    int dead_before = 0;

    for (int i = 0; i < NUM_BITS / 16; i += 2) {
        uint16_t bits0, bits1;
        memcpy(&bits0, live_bytes + i * 2, 2);
        memcpy(&bits1, live_bytes + i * 2 + 2, 2);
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
/*  LUT-free AVX-512 BITALG offset kernel                              */
/*  Folds within-256-object block base into byte-prefix multiply       */
/*  (max local rank = 255, never overflows uint8) then widens once.    */
/* ------------------------------------------------------------------ */
static inline int avx512_offset_available(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512bitalg") &&
           __builtin_cpu_supports("popcnt");
}

__attribute__((target("avx512f,avx512vl,avx512bw,avx512bitalg,popcnt"), noinline))
static void compute_offset_table_avx512(uint16_t *restrict out,
                                        const uint64_t *restrict live)
{
    const __m512i sh = _mm512_set_epi64(
        0x0707070707070707ULL, 0x0606060606060606ULL,
        0x0505050505050505ULL, 0x0404040404040404ULL,
        0x0303030303030303ULL, 0x0202020202020202ULL,
        0x0101010101010101ULL, 0);
    const __m512i lower = _mm512_set1_epi64(0x7f3f1f0f07030100ULL);
    unsigned base = 0, blockbase = 0;

#if NUM_BITS <= 512
#pragma GCC unroll 8
#endif
    for (unsigned w = 0; w < ACTIVE_WORDS; ++w) {
        if (w % 4 == 0) {
            blockbase += base;
            base = 0;
        }
        uint64_t d = ~live[w];
        __m512i broadcast = _mm512_set1_epi64((long long)d);
        uint64_t v = (uint64_t)_mm_cvtsi128_si64(
            _mm_popcnt_epi8(_mm512_castsi512_si128(broadcast)));
        uint64_t prefix = ((v << 8) + base) * 0x0101010101010101ULL;
        __m512i bits = _mm512_shuffle_epi8(broadcast, sh);
        __m512i pre = _mm512_shuffle_epi8(_mm512_set1_epi64((long long)prefix), sh);
        __m512i counts = _mm512_add_epi8(pre, _mm512_popcnt_epi8(_mm512_and_si512(bits, lower)));
        __m512i b = _mm512_set1_epi16((short)blockbase);

        __m256i lo = _mm512_castsi512_si256(counts);
        __m256i hi = _mm512_castsi512_si256(_mm512_shuffle_i64x2(counts, counts, 0xee));
        _mm512_storeu_si512(out + w * 64,
            w < 4 ? _mm512_cvtepu8_epi16(lo) : _mm512_add_epi16(b, _mm512_cvtepu8_epi16(lo)));
        _mm512_storeu_si512(out + w * 64 + 32,
            w < 4 ? _mm512_cvtepu8_epi16(hi) : _mm512_add_epi16(b, _mm512_cvtepu8_epi16(hi)));
        base += (unsigned)__builtin_popcountll(d);
    }
}

/* ------------------------------------------------------------------ */
/*  scalar reference                                                   */
/* ------------------------------------------------------------------ */
static void scalar_offset_table(uint16_t *restrict offsets,
                                const uint64_t *restrict live_set)
{
    int dead_before = 0;
    for (int i = 0; i < NUM_BITS; i++) {
        offsets[i] = (uint16_t)dead_before;
        int alive = (live_set[i >> 6] >> (i & 63)) & 1;
        if (!alive)
            dead_before++;
    }
}

int main(int argc, char **argv)
{
    int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
    if (argc > 1 && !verify_only) {
        fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
        return 2;
    }

    srand(1);
    static Vector vectors[NUM_BITS];
    static Vector result;
    uint16_t offsets[NUM_BITS];
    uint16_t offsets512[NUM_BITS];
    uint16_t ref_offsets[NUM_BITS];

    build_graph(vectors);
    mark_root_rows(vectors);
    compute_live_set(&result, vectors, PASSES);
    init_offset_tables();

    int have_avx512 = avx512_offset_available();
    int ok = 1, ok512 = 1;
    uint64_t cases[4][ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++) {
        cases[0][w] = result.word[w];
        cases[1][w] = 0ULL;
        cases[2][w] = ~0ULL;
        cases[3][w] = 0x5555555555555555ULL;
    }
    for (int c = 0; c < 4; c++) {
        scalar_offset_table(ref_offsets, cases[c]);
        memset(offsets, 0xa5, sizeof offsets);
        compute_offset_table(offsets, cases[c]);
        ok = ok && !memcmp(offsets, ref_offsets, sizeof ref_offsets);
        if (have_avx512) {
            memset(offsets512, 0xa5, sizeof offsets512);
            compute_offset_table_avx512(offsets512, cases[c]);
            ok512 = ok512 && !memcmp(offsets512, ref_offsets, sizeof ref_offsets);
        }
    }
    compute_offset_table(offsets, result.word);

    if (!ok || !ok512) {
        fprintf(stderr, "verify FAIL (lut=%d avx512=%d)\n", ok, ok512);
        return 1;
    }
    if (verify_only) {
        printf("offset_table %d verify PASS (lut=PASS avx512=%s)\n",
               NUM_BITS, have_avx512 ? "PASS" : "SKIP");
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_offset_table(offsets, result.word);
        asm volatile("" : : "m"(offsets) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    unsigned sum = 0;
    for (int i = 0; i < NUM_BITS; i++)
        sum += offsets[i];

    size_t lut_bytes = sizeof(offset_delta_table) + sizeof(dead_count_table);
    printf("offset_table : %dx%d (%d live bits), LUT=%d-bit (%.1f KB)\n",
           NUM_BITS, NUM_BITS, popcount_words(result.word, ACTIVE_WORDS),
           SEG_BITS, lut_bytes / 1024.0);
    printf("%-16s %10s %12s\n", "impl", "time(s)", "ns/run");
    printf("%-16s %10.3f %12.1f\n", "LUT AVX2", sec, (sec / RUNS) * 1e9);

    if (have_avx512) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            compute_offset_table_avx512(offsets512, result.word);
            asm volatile("" : : "m"(offsets512) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double sec512 = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        printf("%-16s %10.3f %12.1f\n", "BITALG AVX-512", sec512, (sec512 / RUNS) * 1e9);
    } else {
        printf("%-16s SKIP (requires AVX512F+VL+BW+BITALG+POPCNT)\n", "BITALG AVX-512");
    }

    printf("offset sum   : %u\n", sum);
    printf("verify       : PASS\n");
    return 0;
}
