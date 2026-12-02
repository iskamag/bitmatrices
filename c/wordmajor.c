/* wordmajor.c
 *
 * Word-major vertical live-set peel: matrix[w][i] = word w of source i's
 * outgoing row.  Compares the AVX2 plane-wise OR against the AVX-512
 * source-group hybrid reduction (with saturation early-exit and exact
 * fixedpoint termination).
 */
#include "config.h"
#include "points_to.h"
#include <string.h>

#define VECTORS_PER_WORD 64

static uint64_t matrix[VEC_WORDS][NUM_BITS];

static inline int avx512_wm_available(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("popcnt");
}

/* ------------------------------------------------------------------ */
/*  AVX2 dense OR of 64 contiguous uint64_t values                     */
/* ------------------------------------------------------------------ */
__attribute__((target("avx2")))
static inline uint64_t dense_or_64(const uint64_t *plane)
{
    __m256i t0 = _mm256_setzero_si256();
    __m256i t1 = _mm256_setzero_si256();
    __m256i t2 = _mm256_setzero_si256();
    __m256i t3 = _mm256_setzero_si256();

    for (int i = 0; i < VECTORS_PER_WORD; i += 16) {
        t0 = _mm256_or_si256(t0, _mm256_loadu_si256((const __m256i *)(plane + i + 0)));
        t1 = _mm256_or_si256(t1, _mm256_loadu_si256((const __m256i *)(plane + i + 4)));
        t2 = _mm256_or_si256(t2, _mm256_loadu_si256((const __m256i *)(plane + i + 8)));
        t3 = _mm256_or_si256(t3, _mm256_loadu_si256((const __m256i *)(plane + i + 12)));
    }

    __m256i acc = _mm256_or_si256(_mm256_or_si256(t0, t1),
                                  _mm256_or_si256(t2, t3));
    __m128i x = _mm_or_si128(_mm256_castsi256_si128(acc),
                             _mm256_extracti128_si256(acc, 1));
    return (uint64_t)_mm_cvtsi128_si64(x) | (uint64_t)_mm_extract_epi64(x, 1);
}

__attribute__((target("avx2"), noinline))
static void compute_live_set(uint64_t *restrict out, int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = out[j] = UINT64_MAX;

    for (int p = 0; p < passes; p++) {
        for (int w = 0; w < VEC_WORDS; w++) {
            uint64_t word_acc = 0;
            for (int aw = 0; aw < ACTIVE_WORDS; aw++) {
                uint64_t a = active[aw];
                if (a == 0)
                    continue;
                const uint64_t *plane = matrix[w] + aw * VECTORS_PER_WORD;
                if (a == UINT64_MAX) {
                    word_acc |= dense_or_64(plane);
                } else {
                    while (a) {
                        int b = __builtin_ctzll(a);
                        a &= a - 1;
                        word_acc |= plane[b];
                    }
                }
            }
            out[w] = word_acc;
        }
        uint64_t changed = 0;
        for (int j = 0; j < ACTIVE_WORDS; j++) {
            uint64_t next_a = active[j] & out[j];
            changed |= active[j] ^ next_a;
            active[j] = next_a;
        }
        if (!changed)
            break;
    }
}

/* ------------------------------------------------------------------ */
/*  AVX-512 word-major reduction: full 512-bit ZMM dense pass with     */
/*  saturation early-exit + source-group hybrid (ctz vs masked ZMM)    */
/* ------------------------------------------------------------------ */
__attribute__((target("avx512f,avx512vl,popcnt"), noinline))
static void vl_dense(uint64_t *restrict out)
{
    int probe_first = matrix[0][0] != 0;
    for (int w = 0; w < VEC_WORDS; w++) {
        __m512i a = _mm512_loadu_si512(matrix[w]);
        __m512i b = _mm512_loadu_si512(matrix[w] + 8);
        __m512i c = _mm512_loadu_si512(matrix[w] + 16);
        __m512i d = _mm512_loadu_si512(matrix[w] + 24);
        if (probe_first) {
            __m512i p = _mm512_or_si512(_mm512_or_si512(a, b), _mm512_or_si512(c, d));
            if ((uint64_t)_mm512_reduce_or_epi64(p) == UINT64_MAX) {
                out[w] = UINT64_MAX;
                continue;
            }
        }
        for (int i = 32; i < NUM_BITS; i += 32) {
            a = _mm512_or_si512(a, _mm512_loadu_si512(matrix[w] + i));
            b = _mm512_or_si512(b, _mm512_loadu_si512(matrix[w] + i + 8));
            c = _mm512_or_si512(c, _mm512_loadu_si512(matrix[w] + i + 16));
            d = _mm512_or_si512(d, _mm512_loadu_si512(matrix[w] + i + 24));
        }
        __m512i acc = _mm512_or_si512(_mm512_or_si512(a, b), _mm512_or_si512(c, d));
        out[w] = _mm512_reduce_or_epi64(acc);
    }
}

__attribute__((target("avx512f,popcnt")))
static inline __m512i dense512_vector(const uint64_t *p)
{
    __m512i a = _mm512_loadu_si512(p),      b = _mm512_loadu_si512(p + 8);
    __m512i c = _mm512_loadu_si512(p + 16), d = _mm512_loadu_si512(p + 24);
    a = _mm512_or_si512(a, _mm512_loadu_si512(p + 32));
    b = _mm512_or_si512(b, _mm512_loadu_si512(p + 40));
    c = _mm512_or_si512(c, _mm512_loadu_si512(p + 48));
    d = _mm512_or_si512(d, _mm512_loadu_si512(p + 56));
    return _mm512_or_si512(_mm512_or_si512(a, b), _mm512_or_si512(c, d));
}

__attribute__((target("avx512f,popcnt"), always_inline))
static inline void or512_partial(uint64_t *restrict out, const uint64_t *restrict active)
{
    uint64_t r[VEC_WORDS] = {0};
    __m512i v[VEC_WORDS];
    int used = 0;
#pragma GCC unroll 8
    for (int w = 0; w < VEC_WORDS; w++)
        v[w] = _mm512_setzero_si512();

    for (int aw = 0; aw < ACTIVE_WORDS; aw++) {
        uint64_t a = active[aw];
        if (!a)
            continue;
        if (__builtin_popcountll(a) <= 8) {
            while (a) {
                unsigned src = 64 * aw + __builtin_ctzll(a);
                a &= a - 1;
#pragma GCC unroll 8
                for (int w = 0; w < VEC_WORDS; w++)
                    r[w] |= matrix[w][src];
            }
        } else {
            used = 1;
            if (a == UINT64_MAX) {
#pragma GCC unroll 8
                for (int w = 0; w < VEC_WORDS; w++)
                    v[w] = _mm512_or_si512(v[w], dense512_vector(matrix[w] + 64 * aw));
            } else {
                for (int b = 0; b < 64; b += 8) {
                    __mmask8 k = (__mmask8)(a >> b);
                    if (!k)
                        continue;
                    int src = 64 * aw + b;
                    if (k == 0xFF) {
#pragma GCC unroll 8
                        for (int w = 0; w < VEC_WORDS; w++)
                            v[w] = _mm512_or_si512(v[w], _mm512_loadu_si512(matrix[w] + src));
                    } else {
#pragma GCC unroll 8
                        for (int w = 0; w < VEC_WORDS; w++)
                            v[w] = _mm512_mask_or_epi64(
                                v[w], k, v[w], _mm512_loadu_si512(matrix[w] + src));
                    }
                }
            }
        }
    }
#pragma GCC unroll 8
    for (int w = 0; w < VEC_WORDS; w++)
        out[w] = r[w] | (used ? _mm512_reduce_or_epi64(v[w]) : 0);
}

__attribute__((target("avx512f,popcnt"), noinline))
static void live512_partial(uint64_t *out, int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int p = 0; p < passes; p++) {
        for (int w = 0; w < ACTIVE_WORDS; w++)
            active[w] = out[w];
        or512_partial(out, active);
        uint64_t changed = 0;
        for (int w = 0; w < ACTIVE_WORDS; w++)
            changed |= active[w] ^ out[w];
        if (!changed)
            return;
    }
}

__attribute__((noinline))
static void compute_live_set_avx512(uint64_t *out, int passes)
{
    for (int w = 0; w < ACTIVE_WORDS; w++)
        out[w] = UINT64_MAX;
    if (passes <= 0)
        return;
    vl_dense(out);
    uint64_t all = UINT64_MAX;
    for (int w = 0; w < ACTIVE_WORDS; w++)
        all &= out[w];
    if (all != UINT64_MAX)
        live512_partial(out, passes - 1);
}

static void scalar_live_set(uint64_t *out, int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++)
        active[w] = out[w] = UINT64_MAX;
    for (int p = 0; p < passes; p++) {
        uint64_t next[ACTIVE_WORDS] = {0};
        for (int src = 0; src < NUM_BITS; src++)
            if ((active[src >> 6] >> (src & 63)) & 1)
                for (int w = 0; w < VEC_WORDS; w++)
                    next[w] |= matrix[w][src];
        for (int w = 0; w < ACTIVE_WORDS; w++) {
            out[w] = next[w];
            active[w] &= next[w];
        }
    }
}

int main(int argc, char **argv)
{
    int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
    if (argc > 1 && !verify_only) {
        fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
        return 2;
    }

    int have_avx512 = avx512_wm_available();
    uint64_t expected[VEC_WORDS], result[VEC_WORDS], result512[VEC_WORDS];
    int ok = 1, ok512 = 1;

    /* Verify across sparse, dense, and canonical graphs to hit all branches. */
    for (int mode = 0; mode < 3; mode++) {
        memset(matrix, 0, sizeof matrix);
        if (mode == 0) {
            for (int i = 0; i < NUM_BITS; i++)
                matrix[(i >> 6)][i] = 1ULL << (i & 63);
            matrix[0][0] |= 1ULL << 1;
        } else if (mode == 1) {
            memset(matrix, 0xff, sizeof matrix);
            matrix[0][0] = 0;
        } else {
            srand(1);
            build_graph_wm(matrix);
            mark_root_wm(matrix);
        }
        scalar_live_set(expected, PASSES);
        memset(result, 0xa5, sizeof result);
        compute_live_set(result, PASSES);
        ok = ok && !memcmp(result, expected, sizeof expected);
        if (have_avx512) {
            memset(result512, 0xa5, sizeof result512);
            compute_live_set_avx512(result512, PASSES);
            ok512 = ok512 && !memcmp(result512, expected, sizeof expected);
        }
    }

    if (!ok || !ok512) {
        fprintf(stderr, "verify FAIL (avx2=%d avx512=%d)\n", ok, ok512);
        return 1;
    }
    if (verify_only) {
        printf("wordmajor %dx%d verify PASS (avx2=PASS avx512=%s)\n",
               NUM_BITS, NUM_BITS, have_avx512 ? "PASS" : "SKIP");
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(result, PASSES);
        asm volatile("" : : "m"(result) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run = (sec / RUNS) * 1e9;

    double matrix_kb = (double)NUM_BITS * VEC_WORDS * sizeof(uint64_t) / 1024.0;
    printf("%d runs x %d passes (WORD-MAJOR vertical, %.1f KB)\n", RUNS, PASSES, matrix_kb);
    printf("%-14s %10s %12s %12s %12s\n", "impl", "time(s)", "runs/sec", "ns/run", "ns/pass");
    printf("%-14s %10.3f %12.0f %12.1f %12.1f\n",
           "AVX2", sec, RUNS / sec, ns_run, ns_run / PASSES);

    if (have_avx512) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            compute_live_set_avx512(result512, PASSES);
            asm volatile("" : : "m"(result512) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double sec512 = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        double ns512 = (sec512 / RUNS) * 1e9;
        printf("%-14s %10.3f %12.0f %12.1f %12.1f\n",
               "AVX-512", sec512, RUNS / sec512, ns512, ns512 / PASSES);
    } else {
        printf("%-14s SKIP (requires AVX512F+VL+POPCNT)\n", "AVX-512");
    }

    printf("verify       : PASS\n");
    print_bits(result, NUM_BITS);
    return 0;
}
