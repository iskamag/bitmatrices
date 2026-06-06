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

/* ------------------------------------------------------------------ */
/*  Word-major layout: matrix[w][i] = word w of the outgoing row      */
/*  for source object i.  Each "word plane" w is a contiguous array   */
/*  of NUM_VECTORS uint64_t values.                                   */
/* ------------------------------------------------------------------ */
#define VEC_WORDS      ((BITS + 63) / 64)
#define ACTIVE_WORDS   ((NUM_VECTORS + 63) / 64)
#define VECTORS_PER_WORD 64

static uint64_t matrix[VEC_WORDS][NUM_VECTORS];

/* ------------------------------------------------------------------ */
/*  Dense OR of 64 contiguous uint64_t values using AVX2.             */
/* ------------------------------------------------------------------ */
static inline uint64_t dense_or_64(const uint64_t *plane)
{
    __m256i t0 = _mm256_setzero_si256();
    __m256i t1 = _mm256_setzero_si256();
    __m256i t2 = _mm256_setzero_si256();
    __m256i t3 = _mm256_setzero_si256();

    for (int i = 0; i < VECTORS_PER_WORD; i += 16) {
        t0 = _mm256_or_si256(t0, _mm256_loadu_si256((__m256i *)(plane + i + 0)));
        t1 = _mm256_or_si256(t1, _mm256_loadu_si256((__m256i *)(plane + i + 4)));
        t2 = _mm256_or_si256(t2, _mm256_loadu_si256((__m256i *)(plane + i + 8)));
        t3 = _mm256_or_si256(t3, _mm256_loadu_si256((__m256i *)(plane + i + 12)));
    }

    __m256i acc = _mm256_or_si256(_mm256_or_si256(t0, t1),
                                  _mm256_or_si256(t2, t3));
    /* reduce 256-bit AVX2 register to scalar */
    union { __m256i v; uint64_t w[4]; } u;
    u.v = acc;
    return u.w[0] | u.w[1] | u.w[2] | u.w[3];
}

static void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

/* ------------------------------------------------------------------ */
/*  Word-major vertical live-set:                                     */
/*    For each word plane w, OR all active rows' word w.              */
/*    Then mask dead objects.                                         */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_live_set(uint64_t *restrict out,
                             int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;

    uint64_t acc[VEC_WORDS];

    for (int p = 0; p < passes; p++) {
        for (int w = 0; w < VEC_WORDS; w++) {
            uint64_t word_acc = 0;

            for (int aw = 0; aw < ACTIVE_WORDS; aw++) {
                uint64_t a = active[aw];
                if (a == 0)
                    continue;

                const uint64_t *plane = matrix[w] + aw * VECTORS_PER_WORD;

                if (a == ~0ULL) {
                    word_acc |= dense_or_64(plane);
                } else {
                    while (a) {
                        int b = __builtin_ctzll(a);
                        a &= a - 1;
                        word_acc |= plane[b];
                    }
                }
            }
            acc[w] = word_acc;
        }

        for (int j = 0; j < ACTIVE_WORDS; j++)
            active[j] &= acc[j];  /* mask dead, keep live */
    }

    for (int w = 0; w < VEC_WORDS; w++)
        out[w] = acc[w];
}

/* ------------------------------------------------------------------ */

int main(void)
{
    srand(time(NULL));

    /* build reference graph in word-major layout */
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > BITS)
            range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit  = rand() % range;
            int w    = bit >> 6;
            int b    = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(matrix[w][i] & mask)) {
                matrix[w][i] |= mask;
                set++;
            }
        }
    }

    /* object N-1 is root, every object points to it */
    {
        int root = NUM_VECTORS - 1;
        int w    = root >> 6;
        int b    = root & 63;
        uint64_t mask = 1ULL << b;
        for (int i = 0; i < NUM_VECTORS; i++)
            matrix[w][i] |= mask;
    }

    uint64_t result[VEC_WORDS];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(result, PASSES);
        asm volatile("" : : "m"(result) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run  = (sec / RUNS) * 1e9;
    double ns_pass = ns_run / PASSES;
    double matrix_kb = (double)NUM_VECTORS * VEC_WORDS * sizeof(uint64_t) / 1024.0;
    double peak_gb_s = (matrix_kb * 1024.0 * PASSES * RUNS / sec) / 1e9;

    printf("%d runs x %d passes (WORD-MAJOR vertical)\n", RUNS, PASSES);
    printf("throughput : %.0f runs/sec\n", RUNS / sec);
    printf("time       : %.1f ns/run, %.1f ns/pass\n", ns_run, ns_pass);
    printf("matrix size: %.1f KB | peak bandwidth: %.1f GB/s\n", matrix_kb, peak_gb_s);
    print_bits(result, BITS);

    return 0;
}
