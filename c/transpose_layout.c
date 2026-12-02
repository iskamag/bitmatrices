/* transpose_layout.c
 *
 * Word-layout transpose: word-major matrix[w][i] -> row-contiguous
 * vectors[i].word[w], followed by the raw vertical peel from peel.h.
 * Includes the AVX-512 layout transpose and fused convert+first-peel pass.
 */
#include "config.h"
#include "peel.h"
#include "points_to.h"
#include <string.h>

static uint64_t matrix[VEC_WORDS][NUM_BITS] __attribute__((aligned(64)));

/* ------------------------------------------------------------------ */
/*  AVX2 4x4 word-layout transpose (with safe tail for any W)          */
/* ------------------------------------------------------------------ */
__attribute__((target("avx2"), noinline))
static void transpose_layout(Vector *restrict vectors)
{
    for (int i = 0; i < NUM_BITS; i += 4) {
        int r = 0;
        for (; (r + 1) * 4 <= VEC_WORDS; r++) {
            int w0 = r * 4;
            __m256i a = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 0][i]);
            __m256i b = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 1][i]);
            __m256i c = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 2][i]);
            __m256i d = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 3][i]);

            __m256i ab_lo = _mm256_unpacklo_epi64(a, b);
            __m256i ab_hi = _mm256_unpackhi_epi64(a, b);
            __m256i cd_lo = _mm256_unpacklo_epi64(c, d);
            __m256i cd_hi = _mm256_unpackhi_epi64(c, d);

            vectors[i + 0].reg[r] = _mm256_permute2x128_si256(ab_lo, cd_lo, 0x20);
            vectors[i + 1].reg[r] = _mm256_permute2x128_si256(ab_hi, cd_hi, 0x20);
            vectors[i + 2].reg[r] = _mm256_permute2x128_si256(ab_lo, cd_lo, 0x31);
            vectors[i + 3].reg[r] = _mm256_permute2x128_si256(ab_hi, cd_hi, 0x31);
        }
        for (int w = r * 4; w < VEC_WORDS; w++)
            for (int j = 0; j < 4; j++)
                vectors[i + j].word[w] = matrix[w][i + j];
        for (int w = VEC_WORDS; w < ROW_WORDS; w++)
            for (int j = 0; j < 4; j++)
                vectors[i + j].word[w] = 0;
    }
}

/* ------------------------------------------------------------------ */
/*  AVX-512 8x8 ZMM layout transpose + fused convert-and-first-peel    */
/* ------------------------------------------------------------------ */
PEEL512_TARGET __attribute__((always_inline))
static inline void transpose_layout_avx512_core(Vector *restrict dst,
                                                uint64_t *restrict seed,
                                                int fuse_peel)
{
#if VEC_WORDS == 4
    /* Paired 8x4 ZMM network: 4x 512-bit loads -> 4x 512-bit stores (2 rows/ZMM). */
    __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < NUM_BITS; i += 8) {
        __m512i a = _mm512_loadu_si512(&matrix[0][i]);
        __m512i b = _mm512_loadu_si512(&matrix[1][i]);
        __m512i c = _mm512_loadu_si512(&matrix[2][i]);
        __m512i d = _mm512_loadu_si512(&matrix[3][i]);
        __m512i l = _mm512_unpacklo_epi64(a, b), h = _mm512_unpackhi_epi64(a, b);
        __m512i m = _mm512_unpacklo_epi64(c, d), n = _mm512_unpackhi_epi64(c, d);
        __m512i x = _mm512_shuffle_i64x2(l, m, 0x88), y = _mm512_shuffle_i64x2(h, n, 0x88);
        __m512i z = _mm512_shuffle_i64x2(l, m, 0xdd), t = _mm512_shuffle_i64x2(h, n, 0xdd);
        __m512i p0 = _mm512_shuffle_i64x2(x, y, 0x88);
        __m512i p1 = _mm512_shuffle_i64x2(z, t, 0x88);
        __m512i p2 = _mm512_shuffle_i64x2(x, y, 0xdd);
        __m512i p3 = _mm512_shuffle_i64x2(z, t, 0xdd);
        _mm512_storeu_si512(dst[i + 0].word, p0);
        _mm512_storeu_si512(dst[i + 2].word, p1);
        _mm512_storeu_si512(dst[i + 4].word, p2);
        _mm512_storeu_si512(dst[i + 6].word, p3);
        if (fuse_peel) {
            s0 = _mm512_or_si512(s0, p0);
            s1 = _mm512_or_si512(s1, p1);
            s2 = _mm512_or_si512(s2, p2);
            s3 = _mm512_or_si512(s3, p3);
        }
    }
    if (fuse_peel) {
        __m512i acc = _mm512_or_si512(_mm512_or_si512(s0, s1), _mm512_or_si512(s2, s3));
        _mm256_storeu_si256((__m256i *)seed,
            _mm256_or_si256(_mm512_castsi512_si256(acc),
                            _mm512_extracti64x4_epi64(acc, 1)));
    }
#else
    for (int w = 0; w < VEC_WORDS; w += 8) {
        int n = VEC_WORDS - w < 8 ? VEC_WORDS - w : 8;
        __mmask8 mask = (__mmask8)((1u << n) - 1);
        __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
        for (int i = 0; i < NUM_BITS; i += 8) {
            __m512i a[8], b[8], c[8], r[8];
            for (int k = 0; k < 8; k++)
                a[k] = w + k < VEC_WORDS ? _mm512_loadu_si512(&matrix[w + k][i])
                                         : _mm512_setzero_si512();
            for (int k = 0; k < 4; k++) {
                b[2 * k]     = _mm512_unpacklo_epi64(a[2 * k], a[2 * k + 1]);
                b[2 * k + 1] = _mm512_unpackhi_epi64(a[2 * k], a[2 * k + 1]);
            }
            for (int k = 0; k < 2; k++) {
                c[4 * k + 0] = _mm512_shuffle_i64x2(b[4 * k],     b[4 * k + 2], 0x88);
                c[4 * k + 1] = _mm512_shuffle_i64x2(b[4 * k + 1], b[4 * k + 3], 0x88);
                c[4 * k + 2] = _mm512_shuffle_i64x2(b[4 * k],     b[4 * k + 2], 0xdd);
                c[4 * k + 3] = _mm512_shuffle_i64x2(b[4 * k + 1], b[4 * k + 3], 0xdd);
            }
            for (int k = 0; k < 4; k++) {
                r[k]     = _mm512_shuffle_i64x2(c[k], c[k + 4], 0x88);
                r[k + 4] = _mm512_shuffle_i64x2(c[k], c[k + 4], 0xdd);
            }
            for (int k = 0; k < 8; k++)
                _mm512_mask_storeu_epi64(dst[i + k].word + w, mask, r[k]);
            if (fuse_peel) {
                s0 = _mm512_or_si512(s0, _mm512_or_si512(r[0], r[4]));
                s1 = _mm512_or_si512(s1, _mm512_or_si512(r[1], r[5]));
                s2 = _mm512_or_si512(s2, _mm512_or_si512(r[2], r[6]));
                s3 = _mm512_or_si512(s3, _mm512_or_si512(r[3], r[7]));
            }
        }
        if (fuse_peel)
            _mm512_mask_storeu_epi64(seed + w, mask,
                _mm512_or_si512(_mm512_or_si512(s0, s1), _mm512_or_si512(s2, s3)));
    }
    for (int i = 0; i < NUM_BITS; i++)
        for (int w = VEC_WORDS; w < ROW_WORDS; w++)
            dst[i].word[w] = 0;
#endif
}

PEEL512_TARGET __attribute__((noinline))
static void transpose_layout_avx512(Vector *restrict dst)
{
    transpose_layout_avx512_core(dst, NULL, 0);
}

/* Fused convert + first raw peel pass, then continue from seed via peel.h. */
PEEL512_TARGET __attribute__((noinline))
static void transpose_and_peel_avx512(uint64_t *restrict out,
                                      Vector *restrict dst,
                                      int passes)
{
    if (passes <= 0) {
        transpose_layout_avx512(dst);
        for (int w = 0; w < ACTIVE_WORDS; w++)
            out[w] = UINT64_MAX;
        return;
    }
    uint64_t seed[ACTIVE_WORDS];
    transpose_layout_avx512_core(dst, seed, 1);
    if (passes == 1) {
        memcpy(out, seed, sizeof seed);
        return;
    }
    uint64_t full = UINT64_MAX;
    for (int w = 0; w < ACTIVE_WORDS; w++)
        full &= seed[w];
    if (full == UINT64_MAX) {
        memcpy(out, seed, sizeof seed);
        return;
    }
    compute_live_set_avx512_from(out, dst, seed, passes - 1, 0);
}

static void scalar_live_set(uint64_t *restrict out, int passes)
{
    for (int w = 0; w < ACTIVE_WORDS; w++)
        out[w] = UINT64_MAX;
    for (int p = 0; p < passes; p++) {
        uint64_t next[ACTIVE_WORDS] = {0};
        for (int i = 0; i < NUM_BITS; i++)
            if ((out[i >> 6] >> (i & 63)) & 1)
                for (int w = 0; w < VEC_WORDS; w++)
                    next[w] |= matrix[w][i];
        for (int w = 0; w < ACTIVE_WORDS; w++)
            out[w] &= next[w];
    }
}

static int verify_layout(const Vector *vectors)
{
    for (int i = 0; i < NUM_BITS; i++)
        for (int w = 0; w < VEC_WORDS; w++)
            if (vectors[i].word[w] != matrix[w][i])
                return 0;
    return 1;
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
    uint64_t ref[ACTIVE_WORDS];
    uint64_t out512[ACTIVE_WORDS];

    build_graph_wm(matrix);
    mark_root_wm(matrix);

    memset(vectors, 0xa5, sizeof vectors);
    transpose_layout(vectors);
    int tr_ok = verify_layout(vectors);
    scalar_live_set(ref, PASSES);
    compute_live_set_raw(&result, vectors, PASSES);
    int live_ok = words_equal(result.word, ref, ACTIVE_WORDS);

    int have_avx512 = peel512_available();
    int tr512_ok = 1, fused_ok = 1;
    if (have_avx512) {
        memset(vectors, 0xa5, sizeof vectors);
        transpose_layout_avx512(vectors);
        tr512_ok = verify_layout(vectors);

        memset(vectors, 0xa5, sizeof vectors);
        transpose_and_peel_avx512(out512, vectors, PASSES);
        fused_ok = verify_layout(vectors) && words_equal(out512, ref, ACTIVE_WORDS);
    }

    if (!tr_ok || !live_ok || !tr512_ok || !fused_ok) {
        fprintf(stderr, "verify FAIL (tr=%d live=%d tr512=%d fused=%d)\n",
                tr_ok, live_ok, tr512_ok, fused_ok);
        return 1;
    }
    if (verify_only) {
        printf("transpose_layout %dx%d verify PASS (avx2=PASS avx512=%s)\n",
               NUM_BITS, NUM_BITS, have_avx512 ? "PASS" : "SKIP");
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        transpose_layout(vectors);
        asm volatile("" : : "m"(vectors) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double tr_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set_raw(&result, vectors, PASSES);
        asm volatile("" : : "m"(result) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double live_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    double graph_kb = (double)NUM_BITS * sizeof(Vector) / 1024.0;
    printf("transpose_layout : word-major -> row-contiguous + raw peel (%dx%d, %.1f KB)\n\n",
           NUM_BITS, NUM_BITS, graph_kb);
    printf("%-18s %10s %12s %12s\n", "phase", "time(s)", "runs/sec", "ns/run");
    printf("%-18s %10.3f %12.0f %12.1f\n",
           "transpose AVX2", tr_sec, RUNS / tr_sec, (tr_sec / RUNS) * 1e9);
    printf("%-18s %10.3f %12.0f %12.1f\n",
           "peel raw AVX2", live_sec, RUNS / live_sec, (live_sec / RUNS) * 1e9);

    if (have_avx512) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            transpose_layout_avx512(vectors);
            asm volatile("" : : "m"(vectors) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double tr512_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            transpose_and_peel_avx512(out512, vectors, PASSES);
            asm volatile("" : : "m"(vectors), "m"(out512) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double fused_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

        printf("%-18s %10.3f %12.0f %12.1f\n",
               "transpose AVX-512", tr512_sec, RUNS / tr512_sec, (tr512_sec / RUNS) * 1e9);
        printf("%-18s %10.3f %12.0f %12.1f\n",
               "fused AVX-512", fused_sec, RUNS / fused_sec, (fused_sec / RUNS) * 1e9);
    } else {
        printf("%-18s SKIP (requires AVX512F+VL)\n", "AVX-512");
    }

    printf("\nverify : PASS\n");
    print_bits(result.word, NUM_BITS);
    return 0;
}
