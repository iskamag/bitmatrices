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
/*  Row-major points-to matrix: pt[i][w] = word w of row i.           */
/*  Each row is a 256-bit bitset (4 qwords).                          */
/* ------------------------------------------------------------------ */
static uint64_t pt[NUM_VECTORS][VEC_WORDS];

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
            pt[i][w] |= (1ULL << b);
            set++;
        }
    }
    int root = NUM_VECTORS - 1;
    int w    = root >> 6;
    int b    = root & 63;
    for (int i = 0; i < NUM_VECTORS; i++)
        pt[i][w] |= (1ULL << b);
}

/* ------------------------------------------------------------------ */
/*  Pack word `tw` from four rows (r0..r3) into one YMM register.     */
/*  r0..r3 are full rows: each is 4 qwords loaded into a YMM reg.     */
/*  Returns [r0[tw], r1[tw], r2[tw], r3[tw]] in 64-bit lanes.        */
/* ------------------------------------------------------------------ */
static inline __m256i gather_word_from_4rows(__m256i r0, __m256i r1,
                                              __m256i r2, __m256i r3,
                                              int tw)
{
    /* tw is known at compile time in the unrolled caller,             */
    /* so the compiler eliminates the switch branches entirely.         */
    __m256i t0, t1;
    switch (tw) {
    case 0:
        t0 = _mm256_unpacklo_epi64(r0, r1);   /* [r0[0],r1[0],r0[2],r1[2]] */
        t1 = _mm256_unpacklo_epi64(r2, r3);   /* [r2[0],r3[0],r2[2],r3[2]] */
        return _mm256_permute2x128_si256(t0, t1, 0x20); /* low128(t0),low128(t1) */
    case 1:
        t0 = _mm256_unpackhi_epi64(r0, r1);   /* [r0[1],r1[1],r0[3],r1[3]] */
        t1 = _mm256_unpackhi_epi64(r2, r3);   /* [r2[1],r3[1],r2[3],r3[3]] */
        return _mm256_permute2x128_si256(t0, t1, 0x20); /* low128(t0),low128(t1) */
    case 2:
        t0 = _mm256_unpacklo_epi64(r0, r1);   /* [r0[0],r1[0],r0[2],r1[2]] */
        t1 = _mm256_unpacklo_epi64(r2, r3);   /* [r2[0],r3[0],r2[2],r3[2]] */
        return _mm256_permute2x128_si256(t0, t1, 0x31); /* high128(t0),high128(t1) */
    default: /* case 3 */
        t0 = _mm256_unpackhi_epi64(r0, r1);   /* [r0[1],r1[1],r0[3],r1[3]] */
        t1 = _mm256_unpackhi_epi64(r2, r3);   /* [r2[1],r3[1],r2[3],r3[3]] */
        return _mm256_permute2x128_si256(t0, t1, 0x31); /* high128(t0),high128(t1) */
    }
}

/* ------------------------------------------------------------------ */
/*  Vectorized pointed-by column extraction from ROW-MAJOR matrix.    */
/*  Processes 4 rows at a time with AVX2 cross-lane shuffles.         */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_pointed_by_line(RefSet *restrict refs,
                                    int target)
{
    int tw   = target >> 6;
    int tbit = target & 63;
    __m256i vshift = _mm256_set1_epi64x(63 - tbit);

    for (int w = 0; w < ACTIVE_WORDS; w++) {
        uint64_t word = 0;
        const uint64_t *base = &pt[w * 64][0];

        /* 16 groups of 4 rows = 64 sources per output word */
        for (int g = 0; g < 16; g++) {
            const uint64_t *p = base + g * 4 * VEC_WORDS;
            __m256i r0 = _mm256_loadu_si256((__m256i *)(p + 0 * VEC_WORDS));
            __m256i r1 = _mm256_loadu_si256((__m256i *)(p + 1 * VEC_WORDS));
            __m256i r2 = _mm256_loadu_si256((__m256i *)(p + 2 * VEC_WORDS));
            __m256i r3 = _mm256_loadu_si256((__m256i *)(p + 3 * VEC_WORDS));

            __m256i gathered = gather_word_from_4rows(r0, r1, r2, r3, tw);
            gathered = _mm256_sllv_epi64(gathered, vshift);
            int mask = _mm256_movemask_pd((__m256d)gathered);
            word |= (uint64_t)mask << (g * 4);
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
/*  8x8 bit-matrix transpose on a uint64 (byte r = row r -> byte c).  */
/*  Hacker's Delight / Bit Twiddling Hacks, three shift/mask steps.   */
/* ------------------------------------------------------------------ */
static inline uint64_t transpose8x8(uint64_t x)
{
    uint64_t t;
    t = (x ^ (x >> 7))  & 0x00AA00AA00AA00AAULL;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    x = x ^ t ^ (t << 28);
    return x;
}

/* ------------------------------------------------------------------ */
/*  Full transpose, blocked 8x8 SWAR over the ROW-major matrix.       */
/*  Reads each source word once (vs N passes above): gathers byte cb  */
/*  of 8 consecutive rows' word cw, transposes, emits one byte to     */
/*  each of 8 pointed-by rows.  ~2x faster than compute_all_pointed_  */
/*  by; word-major storage would be needed to go further (see         */
/*  bmi2_lab.c / translate_bmi2.c).                                   */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_all_pointed_by_blocked(RefSet *restrict refs)
{
    for (int R = 0; R < NUM_VECTORS; R += 8) {
        int rw = R >> 6;
        int rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            for (int cb = 0; cb < 8; cb++) {
                uint64_t A = 0;
                for (int k = 0; k < 8; k++)
                    A |= (uint64_t)((const uint8_t *)&pt[R + k][cw])[cb]
                         << (k * 8);
                uint64_t At = transpose8x8(A);
                for (int m = 0; m < 8; m++)
                    ((uint8_t *)&refs[cw * 64 + cb * 8 + m][rw])[rb] =
                        (uint8_t)((At >> (m * 8)) & 0xFF);
            }
        }
    }
}

/* ------------------------------------------------------------------ */

static int verify_pointed_by(const RefSet *r)
{
    for (int i = 0; i < NUM_VECTORS; i++)
        for (int j = 0; j < NUM_VECTORS; j++) {
            int has_pt = (pt[i][j >> 6] >> (j & 63)) & 1;
            int has_pb = (r[j][i >> 6] >> (i & 63)) & 1;
            if (has_pt != has_pb)
                return 0;
        }
    return 1;
}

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

    printf("%d runs x 1 column extraction (ROW-MAJOR)\n", RUNS);
    printf("%-12s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "peak GB/s");
    printf("%-12s %10.3f %12.0f %12.1f %12.1f\n",
           "column", sec, RUNS / sec, ns_run, peak_gb_s);
    printf("column size: %.1f KB\n", col_kb);
    printf("\n");

    /* benchmark: full matrix transpose (all columns), N-pass baseline */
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
    int npass_ok = verify_pointed_by((const RefSet *)refs);

    printf("%d runs x %d columns (full transpose, ROW-MAJOR, %d-pass)\n",
           full_runs, NUM_VECTORS, NUM_VECTORS);
    printf("%-12s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/column", "peak GB/s");
    printf("%-12s %10.3f %12.0f %12.1f %12.1f %s\n",
           "transpose", sec_full, full_runs / sec_full, ns_col_full,
           peak_gb_s_full, npass_ok ? "" : "FAIL");
    printf("matrix size: %.1f KB\n", matrix_kb);
    printf("\n");

    /* benchmark: blocked SWAR full transpose (reads each word once) */
    compute_all_pointed_by_blocked(refs);
    int blk_ok = verify_pointed_by((const RefSet *)refs);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < (RUNS / 256 + 1); run++) {
        compute_all_pointed_by_blocked(refs);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec_blk = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_col_blk = (sec_blk / full_runs) * 1e9 / NUM_VECTORS;
    double peak_gb_s_blk = (matrix_kb * 1024.0 * full_runs / sec_blk) / 1e9;

    printf("%d runs x %d columns (full transpose, ROW-MAJOR, blocked swar)\n",
           full_runs, NUM_VECTORS);
    printf("%-12s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/column", "peak GB/s");
    printf("%-12s %10.3f %12.0f %12.1f %12.1f %s\n",
           "transpose", sec_blk, full_runs / sec_blk, ns_col_blk,
           peak_gb_s_blk, blk_ok ? "" : "FAIL");
    printf("speedup vs %d-pass: %.2fx\n",
           NUM_VECTORS, sec_full / sec_blk);
    printf("\n");

    printf("Pointed-by column for target %d:\n", target);
    print_bits(refs[target], NUM_VECTORS);

    return 0;
}
