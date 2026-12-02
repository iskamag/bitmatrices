/* bitvectors_horizontal.c
 *
 * Horizontal pointed-by live-set peel: keep object j alive iff
 * (refs[j] & active) != 0.  Compares column-wise AVX2 against an
 * 8-column-tiled AVX-512 kernel (one-time packing outside timing).
 *
 * Diagonal bits remain references here (not diagonal-as-storage).
 */
#include "config.h"
#include <string.h>

#define TARGET_BLOCKS (NUM_BITS / 8)

typedef uint64_t Column[ACTIVE_WORDS];
typedef uint64_t Tile[ACTIVE_WORDS][8];

static Column refs[NUM_BITS];
static Tile tiles[TARGET_BLOCKS] __attribute__((aligned(64)));

static void pack_columns(void)
{
    for (int j = 0; j < NUM_BITS; j++)
        for (int w = 0; w < ACTIVE_WORDS; w++)
            tiles[j / 8][w][j % 8] = refs[j][w];
}

/* ------------------------------------------------------------------ */
/*  horizontal live-set (AVX2, column-wise with safe tail)             */
/* ------------------------------------------------------------------ */
__attribute__((target("avx2"), noinline))
static void compute_live_set(uint64_t *restrict active_out,
                             const Column *restrict graph,
                             int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = UINT64_MAX;

    for (int p = 0; p < passes; p++) {
        uint64_t next[ACTIVE_WORDS] = {0};

        for (int dw = 0; dw < ACTIVE_WORDS; dw++) {
            if (active[dw] == 0)
                continue;               /* skip 64 dead objects */

            uint64_t word = 0;
            for (int b = 0; b < 64; b++) {
                const uint64_t *col = graph[dw * 64 + b];
                int alive = 0, w = 0;
                for (; w + 4 <= ACTIVE_WORDS; w += 4) {
                    __m256i a = _mm256_loadu_si256((const __m256i *)(active + w));
                    __m256i r = _mm256_loadu_si256((const __m256i *)(col + w));
                    if (!_mm256_testz_si256(a, r)) { alive = 1; break; }
                }
                if (!alive)
                    for (; w < ACTIVE_WORDS; w++)
                        if (active[w] & col[w]) { alive = 1; break; }
                if (alive)
                    word |= UINT64_C(1) << b;
            }
            next[dw] = word;
        }

        if (!memcmp(active, next, sizeof active))
            break;
        memcpy(active, next, sizeof active);
    }

    memcpy(active_out, active, sizeof active);
}

/* ------------------------------------------------------------------ */
/*  horizontal live-set (AVX-512, 8 destination columns per ZMM)       */
/* ------------------------------------------------------------------ */
__attribute__((target("avx512f"), noinline))
static void compute_live_set_avx512(uint64_t *restrict active_out,
                                    const Tile *restrict graph,
                                    int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++)
        active[w] = UINT64_MAX;

    for (int p = 0; p < passes; p++) {
        uint64_t next[ACTIVE_WORDS] = {0};
        __m512i act[ACTIVE_WORDS];
        for (int w = 0; w < ACTIVE_WORDS; w++)
            act[w] = _mm512_set1_epi64((long long)active[w]);

        for (int dw = 0; dw < ACTIVE_WORDS; dw++) {
            if (!active[dw])
                continue;
            uint64_t bits = 0;
            for (int b = 0; b < 8; b++) {
                const uint64_t (*tile)[8] = graph[dw * 8 + b];
                __m512i acc = _mm512_setzero_si512();
                for (int w = 0; w < ACTIVE_WORDS; w++) {
                    __m512i r = _mm512_loadu_si512((const void *)tile[w]);
                    acc = _mm512_or_si512(acc, _mm512_and_si512(r, act[w]));
                }
                bits |= (uint64_t)_mm512_cmpneq_epi64_mask(
                    acc, _mm512_setzero_si512()) << (b * 8);
            }
            next[dw] = bits;
        }

        if (!memcmp(active, next, sizeof active))
            break;
        memcpy(active, next, sizeof active);
    }

    memcpy(active_out, active, sizeof active);
}

static void scalar_live_set(uint64_t *out, int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++)
        active[w] = UINT64_MAX;

    for (int p = 0; p < passes; p++) {
        uint64_t next[ACTIVE_WORDS] = {0};
        for (int j = 0; j < NUM_BITS; j++)
            for (int w = 0; w < ACTIVE_WORDS; w++)
                if (refs[j][w] & active[w]) {
                    next[j / 64] |= UINT64_C(1) << (j % 64);
                    break;
                }
        memcpy(active, next, sizeof active);
    }
    memcpy(out, active, sizeof active);
}

static double elapsed(struct timespec a, struct timespec b)
{
    return (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
}

int main(int argc, char **argv)
{
    int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
    if (argc > 1 && !verify_only) {
        fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
        return 2;
    }

    __builtin_cpu_init();
    int have_avx2 = !!__builtin_cpu_supports("avx2");
    int have_avx512 = !!__builtin_cpu_supports("avx512f");

    srand(1);
    memset(refs, 0, sizeof refs);
    for (int i = 0; i < NUM_BITS; i++) {
        int range = i + 1;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int target = rand() % range;
            int w = i >> 6;
            int b = i & 63;
            uint64_t mask = 1ULL << b;
            if (!(refs[target][w] & mask)) {
                refs[target][w] |= mask;
                set++;
            }
        }
    }
    for (int w = 0; w < ACTIVE_WORDS; w++)
        refs[NUM_BITS - 1][w] = UINT64_MAX;
    pack_columns();

    uint64_t expected[ACTIVE_WORDS], result[ACTIVE_WORDS];
    scalar_live_set(expected, PASSES);

    int ok_avx2 = 1, ok_avx512 = 1;
    if (have_avx2) {
        memset(result, 0xa5, sizeof result);
        compute_live_set(result, refs, PASSES);
        ok_avx2 = !memcmp(result, expected, sizeof result);
    }
    if (have_avx512) {
        memset(result, 0xa5, sizeof result);
        compute_live_set_avx512(result, tiles, PASSES);
        ok_avx512 = !memcmp(result, expected, sizeof result);
    }

    if (!ok_avx2 || !ok_avx512) {
        fprintf(stderr, "verify FAIL (avx2=%d avx512=%d)\n", ok_avx2, ok_avx512);
        return 1;
    }
    if (verify_only) {
        printf("horizontal %dx%d verify PASS (avx2=%s avx512=%s)\n",
               NUM_BITS, NUM_BITS,
               have_avx2 ? "PASS" : "SKIP",
               have_avx512 ? "PASS" : "SKIP");
        return 0;
    }

    double graph_kb = (double)sizeof(refs) / 1024.0;
    printf("horizontal %dx%d, %d runs x %d passes (%.1f KB graph)\n",
           NUM_BITS, NUM_BITS, RUNS, PASSES, graph_kb);
    printf("%-14s %10s %12s %12s %12s\n",
           "impl", "time(s)", "runs/sec", "ns/run", "ns/pass");

    struct timespec t0, t1;
    if (have_avx2) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            compute_live_set(result, refs, PASSES);
            asm volatile("" : : "m"(result) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double sec = elapsed(t0, t1);
        double ns = sec * 1e9 / RUNS;
        printf("%-14s %10.3f %12.0f %12.1f %12.1f\n",
               "AVX2 column", sec, RUNS / sec, ns, ns / PASSES);
    }
    if (have_avx512) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            compute_live_set_avx512(result, tiles, PASSES);
            asm volatile("" : : "m"(result) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double sec = elapsed(t0, t1);
        double ns = sec * 1e9 / RUNS;
        printf("%-14s %10.3f %12.0f %12.1f %12.1f\n",
               "AVX-512 x8", sec, RUNS / sec, ns, ns / PASSES);
    } else {
        printf("%-14s SKIP (requires AVX512F)\n", "AVX-512 x8");
    }

    printf("verify       : PASS\n");
    print_bits(expected, NUM_BITS);
    return 0;
}
