#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <immintrin.h>

#define NUM_VECTORS 256
#define BITS        256
#define SET_BITS    8

#define ACTIVE_WORDS   ((NUM_VECTORS + 63) / 64)
#define VEC_WORDS      ((BITS + 63) / 64)

#ifndef RUNS
#define RUNS        10000000
#endif

typedef uint64_t RefSet[ACTIVE_WORDS];

/* ------------------------------------------------------------------ */
/*  Points-to matrix stored as SoA: pt[w][i] is word w of row i.      */
/*  This makes column extraction contiguous and vectorizable.         */
/* ------------------------------------------------------------------ */
static uint64_t pt[VEC_WORDS][NUM_VECTORS];

static void build_points_to_matrix(void)
{
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > BITS) range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit  = rand() % range;
            int w    = bit >> 6;
            int b    = bit & 63;
            pt[w][i] |= (1ULL << b);
            set++;
        }
    }
    int root = NUM_VECTORS - 1;
    int w    = root >> 6;
    int b    = root & 63;
    for (int i = 0; i < NUM_VECTORS; i++)
        pt[w][i] |= (1ULL << b);
}

/* ------------------------------------------------------------------ */
/*  Vectorized pointed-by column extraction using AVX2.               */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_pointed_by_line(RefSet *restrict refs,
                                    int target)
{
    int tw   = target >> 6;
    int tbit = target & 63;
    const uint64_t *restrict col = pt[tw];
    __m256i vshift = _mm256_set1_epi64x(63 - tbit);

    for (int w = 0; w < ACTIVE_WORDS; w++) {
        uint64_t word = 0;
        const uint64_t *src = &col[w * 64];

        for (int k = 0; k < 8; k++) {
            __m256i a = _mm256_loadu_si256((__m256i *)(src + k * 8 + 0));
            __m256i b = _mm256_loadu_si256((__m256i *)(src + k * 8 + 4));

            a = _mm256_sllv_epi64(a, vshift);
            b = _mm256_sllv_epi64(b, vshift);

            int ma = _mm256_movemask_pd((__m256d)a);
            int mb = _mm256_movemask_pd((__m256d)b);

            word |= (uint64_t)ma << (k * 8 + 0);
            word |= (uint64_t)mb << (k * 8 + 4);
        }

        refs[target][w] = word;
    }
}

/* ------------------------------------------------------------------ */
/*  Compute ALL pointed-by columns (full transpose).                  */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_all_pointed_by(RefSet *restrict refs)
{
    for (int target = 0; target < NUM_VECTORS; target++)
        compute_pointed_by_line(refs, target);
}

/* ------------------------------------------------------------------ */

static void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

int main(void)
{
    srand(time(NULL));
    static RefSet refs[NUM_VECTORS];

    build_points_to_matrix();

    int target = NUM_VECTORS / 2;

    /* warm-up */
    for (int run = 0; run < 1000; run++) {
        compute_pointed_by_line(refs, target);
        asm volatile("" : : "m"(refs) : "memory");
    }

    /* benchmark: single column */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_pointed_by_line(refs, target);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run  = (sec / RUNS) * 1e9;
    double col_kb  = (double)(NUM_VECTORS * sizeof(uint64_t)) / 1024.0;
    double peak_gb_s = (col_kb * 1024.0 * RUNS / sec) / 1e9;

    printf("%d runs x 1 column extraction\n", RUNS);
    printf("%-12s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "peak GB/s");
    printf("%-12s %10.3f %12.0f %12.1f %12.1f\n",
           "column", sec, RUNS / sec, ns_run, peak_gb_s);
    printf("column size: %.1f KB\n", col_kb);
    printf("\n");

    /* benchmark: full matrix transpose (all columns) */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < (RUNS / 256 + 1); run++) {
        compute_all_pointed_by(refs);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    int full_runs = RUNS / 256 + 1;
    double sec_full = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run_full  = (sec_full / full_runs) * 1e9;
    double ns_col_full  = ns_run_full / NUM_VECTORS;
    double matrix_kb = (double)(NUM_VECTORS * VEC_WORDS * sizeof(uint64_t)) / 1024.0;
    double peak_gb_s_full = (matrix_kb * 1024.0 * full_runs / sec_full) / 1e9;

    printf("%d runs x %d columns (full transpose)\n", full_runs, NUM_VECTORS);
    printf("%-12s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/column", "peak GB/s");
    printf("%-12s %10.3f %12.0f %12.1f %12.1f\n",
           "transpose", sec_full, full_runs / sec_full, ns_col_full, peak_gb_s_full);
    printf("matrix size: %.1f KB\n", matrix_kb);
    printf("\n");

    printf("Pointed-by column for target %d:\n", target);
    print_bits(refs[target], NUM_VECTORS);

    return 0;
}
