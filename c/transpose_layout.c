/* transpose_layout.c
 *
 * Layout transpose: word-major [w][i]  ->  row-contiguous (pure vertical) [i][w],
 * then run the fast vertical peel (DENSE_PASS) to obtain the live set.
 *
 * vertical(points-to) and horizontal(points-to) compute the SAME live set
 * (object j survives iff some live object points to j), so the row-contiguous
 * vertical peel IS the fast horizontal: it produces the horizontal result at
 * vertical speed.  The one-time layout transpose puts a word-major-stored
 * matrix into the row-contiguous form the fast interleaved-accumulator peel
 * needs; for a static graph it amortizes over many GC cycles.
 *
 * Stats are printed for BOTH the transpose and the peel.
 *
 * Build: make c   (auto-discovered)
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
#define VEC_WORDS        (((BITS) + 63) / 64)
#define ACTIVE_WORDS     ((NUM_VECTORS) / 64)
#define VECTORS_PER_WORD 64

#if (VEC_WORDS % 4) != 0
#error "transpose_layout requires BITS to be a multiple of 256"
#endif

typedef union {
    __m256i  reg[VEC_REGS];
    uint64_t word[VEC_REGS * 4];
} Vector;

/* word-major source: matrix[w][i] = word w of object i's outgoing row */
static uint64_t matrix[VEC_WORDS][NUM_VECTORS] __attribute__((aligned(32)));

/* ------------------------------------------------------------------ */
/*  dense fast-path: OR 64 vectors with 4 interleaved accumulators    */
/*  to hide the 3-cycle vpor latency.                                 */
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

/* ------------------------------------------------------------------ */
/*  Layout transpose: matrix[w][i] -> vectors[i].word[w]
 *  Blocked 4x4 transpose of uint64 lanes: process 4 objects at a time,
 *  loading each of the 4 word-planes for those objects (4 contiguous
 *  loads), then unpack/permute into row-contiguous form.  Fully
 *  streaming over the word-planes (cache friendly).
 * ------------------------------------------------------------------ */
__attribute__((noinline))
static void transpose_layout(Vector *restrict vectors)
{
    for (int i = 0; i < NUM_VECTORS; i += 4) {
        for (int r = 0; r < VEC_REGS; r++) {
            int w0 = r * 4;
            __m256i a = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 0][i]);
            __m256i b = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 1][i]);
            __m256i c = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 2][i]);
            __m256i d = _mm256_loadu_si256((const __m256i *)&matrix[w0 + 3][i]);

            __m256i ab_lo = _mm256_unpacklo_epi64(a, b);  /* [a0,b0,a2,b2] */
            __m256i ab_hi = _mm256_unpackhi_epi64(a, b);  /* [a1,b1,a3,b3] */
            __m256i cd_lo = _mm256_unpacklo_epi64(c, d);  /* [c0,d0,c2,d2] */
            __m256i cd_hi = _mm256_unpackhi_epi64(c, d);  /* [c1,d1,c3,d3] */

            vectors[i + 0].reg[r] = _mm256_permute2x128_si256(ab_lo, cd_lo, 0x20); /* [a0,b0,c0,d0] */
            vectors[i + 1].reg[r] = _mm256_permute2x128_si256(ab_hi, cd_hi, 0x20); /* [a1,b1,c1,d1] */
            vectors[i + 2].reg[r] = _mm256_permute2x128_si256(ab_lo, cd_lo, 0x31); /* [a2,b2,c2,d2] */
            vectors[i + 3].reg[r] = _mm256_permute2x128_si256(ab_hi, cd_hi, 0x31); /* [a3,b3,c3,d3] */
        }
    }
}

/* ------------------------------------------------------------------ */
/*  vertical live-set on the row-contiguous matrix (== fast horizontal) */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_live_set(Vector *restrict out,
                             const Vector *restrict vecs,
                             int passes)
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
/*  scalar reference (shape-independent) for verification              */
/* ------------------------------------------------------------------ */
static void scalar_live_set(uint64_t *restrict out,
                            const Vector *restrict vecs,
                            int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;

    uint64_t acc[VEC_REGS * 4];

    for (int p = 0; p < passes; p++) {
        for (int k = 0; k < VEC_REGS * 4; k++)
            acc[k] = 0;

        for (int w = 0; w < ACTIVE_WORDS; w++) {
            uint64_t a = active[w];
            while (a) {
                int b = __builtin_ctzll(a);
                a &= a - 1;
                int src = w * VECTORS_PER_WORD + b;
                for (int k = 0; k < VEC_REGS * 4; k++)
                    acc[k] |= vecs[src].word[k];
            }
        }

        for (int k = 0; k < VEC_REGS * 4; k++)
            out[k] = acc[k];
        for (int j = 0; j < ACTIVE_WORDS; j++)
            active[j] &= out[j];
    }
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
    static Vector vectors[NUM_VECTORS];
    static Vector result;
    uint64_t ref[VEC_REGS * 4];

    /* build reference graph in word-major layout: each object i references
       SET_BITS lower-or-equal objects */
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

    /* --- verify the layout transpose itself --- */
    transpose_layout(vectors);
    int tr_ok = 1;
    for (int i = 0; i < NUM_VECTORS && tr_ok; i++)
        for (int w = 0; w < VEC_WORDS; w++)
            if (vectors[i].word[w] != matrix[w][i]) {
                tr_ok = 0;
                break;
            }

    /* --- benchmark the layout transpose --- */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        transpose_layout(vectors);
        asm volatile("" : : "m"(vectors) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double tr_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double tr_ns  = (tr_sec / RUNS) * 1e9;
    double tr_kb  = (double)(NUM_VECTORS * VEC_WORDS * sizeof(uint64_t)) / 1024.0;
    double tr_gbs = (tr_kb * 1024.0 * RUNS / tr_sec) / 1e9;

    /* --- benchmark the vertical peel (= fast horizontal) --- */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(&result, vectors, PASSES);
        asm volatile("" : : "m"(result) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double live_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double live_ns  = (live_sec / RUNS) * 1e9;
    double live_ns_pass = live_ns / PASSES;
    double graph_kb = (double)NUM_VECTORS * sizeof(Vector) / 1024.0;
    double live_gbs = (graph_kb * 1024.0 * PASSES * RUNS / live_sec) / 1e9;

    /* --- verify the live set vs scalar reference --- */
    scalar_live_set(ref, vectors, PASSES);
    int live_ok = 1;
    for (int k = 0; k < VEC_REGS * 4; k++)
        if (result.word[k] != ref[k]) {
            live_ok = 0;
            break;
        }

    printf("transpose_layout : word-major -> row-contiguous + vertical peel\n");
    printf("graph size       : %.1f KB (%dx%d)\n", graph_kb, NUM_VECTORS, BITS);
    printf("\n");
    printf("%-12s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "ns/pass");
    printf("%-12s %10.3f %12.0f %12.1f %12s\n",
           "transpose", tr_sec, RUNS / tr_sec, tr_ns, "-");
    printf("%-12s %10.3f %12.0f %12.1f %12.1f\n",
           "peel", live_sec, RUNS / live_sec, live_ns, live_ns_pass);
    printf("\n");
    printf("transpose bw : %.1f GB/s | peel bw: %.1f GB/s\n", tr_gbs, live_gbs);
    printf("amortized    : %.1f ns/run after 1 transpose (%.0f peels to amortize)\n",
           tr_ns + live_ns,
           tr_ns / live_ns + 1);
    printf("verify       : transpose %s | live set %s\n",
           tr_ok ? "PASS" : "FAIL",
           live_ok ? "PASS" : "FAIL");
    print_bits(result.word, BITS);

    return 0;
}
