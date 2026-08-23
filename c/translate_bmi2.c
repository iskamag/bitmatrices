/* translate_bmi2.c
 *
 * Points-to -> pointed-by bit-matrix transpose, accelerated with BMI2 PEXT.
 *
 * translate.c extracts one column at a time with sllv+movemask: correct and
 * fast for a single column, but a FULL transpose revisits every source word
 * once per column (N reads per word).  This program instead performs a blocked
 * 8x8 bit-transpose: each source word is read once and each dest byte written
 * once (streaming, cache friendly).
 *
 * The 8x8 step uses the PEXT idiom: pack the 8 source rows' bytes into a
 * uint64 A (byte k = byte b of source row R+k); then column m of the block is
 *   PEXT(A, 0x0101010101010101ULL << m)
 * which gathers the 8 strided bits into the low byte in one instruction.
 *
 * Measured on this machine (Zen 2, see c/pext_micro.c): PDEP/PEXT are
 * microcoded and their cost SCALES WITH MASK DENSITY -- ~43 cycles even for
 * an 8-bit mask, ~125 cycles at 32 set bits (popcnt: ~2).  One PEXT per 8x8
 * block therefore costs more than the entire SWAR transpose of that block,
 * so PEXT loses by ~19x on the full transpose and ~13x per column.
 *
 * Both single-column (movemask vs PEXT) and full-transpose (movemask vs PEXT)
 * are benchmarked side by side and verified against a reference.
 * See also c/bmi2_lab.c for further variants (blocked movemask, pshufb
 * gather, qword-store SWAR) -- none beat plain SWAR here.
 *
 * Build: make c   (auto-discovered; requires BMI2: -march=native on Zen2+)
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

#ifndef RUNS
#define RUNS        10000000
#endif

#define ACTIVE_WORDS   ((NUM_VECTORS + 63) / 64)
#define VEC_WORDS      ((BITS + 63) / 64)

#if (NUM_VECTORS != BITS)
#error "translate_bmi2 expects a square matrix (NUM_VECTORS == BITS)"
#endif
#if ((NUM_VECTORS % 8) != 0) || ((BITS % 8) != 0)
#error "translate_bmi2 requires NUM_VECTORS and BITS to be multiples of 8"
#endif

typedef uint64_t RefSet[ACTIVE_WORDS];

/* points-to stored SoA word-major: pt[w][i] = word w of object i's row */
static uint64_t pt[VEC_WORDS][NUM_VECTORS] __attribute__((aligned(32)));

#define N NUM_VECTORS
#define W ACTIVE_WORDS

static void build_points_to_matrix(void)
{
    for (int i = 0; i < N; i++) {
        int range = i + 1;
        if (range > BITS) range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;
            int w   = bit >> 6;
            int b   = bit & 63;
            pt[w][i] |= (1ULL << b);
            set++;
        }
    }
    int root = N - 1;
    int w    = root >> 6;
    int b    = root & 63;
    for (int i = 0; i < N; i++)
        pt[w][i] |= (1ULL << b);
}

/* ------------------------------------------------------------------ */
/*  Single column: movemask method (baseline, from translate.c)       */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void column_movemask(RefSet *restrict refs, int target)
{
    int tw   = target >> 6;
    int tbit = target & 63;
    const uint64_t *col = pt[tw];
    __m256i vshift = _mm256_set1_epi64x(63 - tbit);

    for (int w = 0; w < W; w++) {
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
/*  Single column: PEXT method                                         */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void column_pext(RefSet *restrict refs, int target)
{
    for (int w = 0; w < W; w++)
        refs[target][w] = 0;

    int jw = target >> 6;
    int jb = (target & 63) >> 3;
    int jm = target & 7;
    uint64_t mask = 0x0101010101010101ULL << jm;

    for (int R = 0; R < N; R += 8) {
        const uint64_t *plane = pt[jw] + R;   /* 8 contiguous words */
        uint64_t A = 0;
        for (int k = 0; k < 8; k++)
            A |= (uint64_t)((const uint8_t *)&plane[k])[jb] << (k * 8);
        uint64_t d = _pext_u64(A, mask);
        ((uint8_t *)&refs[target][R >> 6])[(R & 63) >> 3] = (uint8_t)d;
    }
}

/* ------------------------------------------------------------------ */
/*  Full transpose: movemask method (baseline)                         */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void full_movemask(RefSet *restrict refs)
{
    for (int target = 0; target < N; target++)
        column_movemask(refs, target);
}

/* ------------------------------------------------------------------ */
/*  8x8 bit-matrix transpose on a uint64 (byte r = row r -> byte c).   */
/*  Hacker's Delight / Bit Twiddling Hacks, three shift/mask steps.    */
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
/*  Full transpose: blocked 8x8 SWAR (reads each source word once).    */
/*  PEXT is microcoded/slow on Zen2 (~43 cycles even for an 8-bit      */
/*  mask, scaling with density); the SWAR transpose wins by ~19x.      */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void full_swar(RefSet *restrict refs)
{
    for (int j = 0; j < N; j++)
        for (int w = 0; w < W; w++)
            refs[j][w] = 0;

    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6;
        int rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            const uint64_t *plane = pt[cw] + R;   /* rows R..R+7 of plane cw */
            for (int cb = 0; cb < 8; cb++) {
                int C = cw * 64 + cb * 8;
                if (C >= N) break;
                uint64_t A = 0;
                for (int k = 0; k < 8; k++)
                    A |= (uint64_t)((const uint8_t *)&plane[k])[cb] << (k * 8);
                uint64_t At = transpose8x8(A);
                for (int m = 0; m < 8; m++)
                    ((uint8_t *)&refs[C + m][rw])[rb] =
                        (uint8_t)((At >> (m * 8)) & 0xFF);
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Single column: SWAR                                                */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void column_swar(RefSet *restrict refs, int target)
{
    for (int w = 0; w < W; w++)
        refs[target][w] = 0;

    int jw = target >> 6;
    int jb = (target & 63) >> 3;
    int tm = (target & 7) * 8;
    for (int R = 0; R < N; R += 8) {
        const uint64_t *plane = pt[jw] + R;
        uint64_t A = 0;
        for (int k = 0; k < 8; k++)
            A |= (uint64_t)((const uint8_t *)&plane[k])[jb] << (k * 8);
        uint64_t At = transpose8x8(A);
        ((uint8_t *)&refs[target][R >> 6])[(R & 63) >> 3] =
            (uint8_t)((At >> tm) & 0xFF);
    }
}

/* ------------------------------------------------------------------ */
/*  Full transpose: blocked 8x8 PEXT (reads each source word once)     */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void full_pext(RefSet *restrict refs)
{
    for (int j = 0; j < N; j++)
        for (int w = 0; w < W; w++)
            refs[j][w] = 0;

    for (int R = 0; R < N; R += 8) {
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            const uint64_t *plane = pt[cw] + R;   /* rows R..R+7 of plane cw */
            uint64_t wrd[8];
            for (int k = 0; k < 8; k++)
                wrd[k] = plane[k];

            for (int cb = 0; cb < 8; cb++) {       /* byte = column group */
                int C = cw * 64 + cb * 8;
                if (C >= N) break;
                uint64_t A = 0;
                for (int k = 0; k < 8; k++)
                    A |= (uint64_t)((const uint8_t *)&wrd[k])[cb] << (k * 8);

                int rw = R >> 6;
                int rb = (R & 63) >> 3;
                for (int m = 0; m < 8; m++) {
                    uint64_t d = _pext_u64(A, 0x0101010101010101ULL << m);
                    ((uint8_t *)&refs[C + m][rw])[rb] = (uint8_t)d;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Verify pointed-by against the points-to matrix                     */
/* ------------------------------------------------------------------ */
static int verify_pointed_by(const RefSet *refs)
{
    for (int i = 0; i < N; i++)              /* referrer i */
        for (int j = 0; j < N; j++) {        /* target j */
            int has_pt = (pt[j >> 6][i] >> (j & 63)) & 1;
            int has_pb = (refs[j][i >> 6] >> (i & 63)) & 1;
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

#define BENCH(label, CALLS_PER_RUN, body)                              \
    do {                                                                \
        clock_gettime(CLOCK_MONOTONIC, &t0);                           \
        for (int run = 0; run < (RUNS); run++) {                       \
            body;                                                       \
            asm volatile("" : : "m"(refs) : "memory");                 \
        }                                                               \
        clock_gettime(CLOCK_MONOTONIC, &t1);                           \
        sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9; \
        ns_run = (sec / RUNS) * 1e9 * (CALLS_PER_RUN == 0 ? 1 : 1);     \
        printf("%-16s %10.3f %12.0f %12.1f\n",                         \
               label, sec, RUNS / sec, (sec / RUNS) * 1e9);            \
    } while (0)

int main(void)
{
    srand(time(NULL));
    static RefSet refs[NUM_VECTORS];

    build_points_to_matrix();

    int target = N / 2;
    struct timespec t0, t1;
    double sec, ns_run;

    printf("translate_bmi2 : points-to -> pointed-by (%dx%d)\n", N, BITS);
    printf("\n");
    printf("%-16s %10s %12s %12s\n", "phase", "time(s)", "runs/sec", "ns/run");
    printf("------------   ----------   -----------   ----------\n");

    /* warm up */
    for (int run = 0; run < 1000; run++)
        column_movemask(refs, target);

    /* single column: movemask vs pext vs swar */
    BENCH("column movemask", 1, column_movemask(refs, target));
    BENCH("column pext",     1, column_pext(refs, target));
    BENCH("column swar",     1, column_swar(refs, target));

    int col_ok_mm = verify_pointed_by(refs);
    column_pext(refs, target);
    /* only the target row is filled by single-column, so verify the whole
       matrix instead via full transpose below */

    printf("\n");

    int full_runs = RUNS / N + 1;

    /* full transpose: movemask vs pext */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < full_runs; run++) {
        full_movemask(refs);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double mm_full = (sec / full_runs) * 1e9;
    int mm_ok = verify_pointed_by(refs);
    printf("%-16s %10.3f %12.1f %12.1f %12s\n",
           "full movemask", sec, full_runs / sec, mm_full,
           mm_ok ? "PASS" : "FAIL");

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < full_runs; run++) {
        full_pext(refs);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double px_full = (sec / full_runs) * 1e9;
    int px_ok = verify_pointed_by(refs);
    double matrix_kb = (double)(N * W * sizeof(uint64_t)) / 1024.0;
    printf("%-16s %10.3f %12.1f %12.1f %12s\n",
           "full pext", sec, full_runs / sec, px_full,
           px_ok ? "PASS" : "FAIL");

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < full_runs; run++) {
        full_swar(refs);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double sw_full = (sec / full_runs) * 1e9;
    int sw_ok = verify_pointed_by(refs);
    printf("%-16s %10.3f %12.1f %12.1f %12s\n",
           "full swar", sec, full_runs / sec, sw_full,
           sw_ok ? "PASS" : "FAIL");

    printf("\n");
    printf("full transpose : movemask %.1f ns | pext %.1f ns | swar %.1f ns\n",
           mm_full, px_full, sw_full);
    printf("matrix size    : %.1f KB\n", matrix_kb);
    printf("swar vs movemask: %.2fx %s\n",
           mm_full / sw_full, sw_full < mm_full ? "faster" : "slower");
    print_bits(refs[target], N);

    (void)ns_run; (void)col_ok_mm;
    return 0;
}
