/* peel_space.c
 *
 * Space efficiency of the live set as a function of peel (pass) count.
 *
 * The vertical peel is a greatest-fixpoint computation: start with every
 * object alive and, each pass, drop objects that no live object points to.
 * More passes shrink the live set further toward the true fixpoint, so more
 * dead objects are reclaimed -- but each extra pass costs time.  This program
 * measures, for a range of peel counts, how many objects are retained, how
 * much that exceeds the converged fixpoint (over-retained "wasted" space),
 * and the per-run / per-pass cost, showing the space/time trade-off of
 * under-peeling.
 *
 * Build: make c   (auto-discovered)
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <immintrin.h>

#ifndef NUM_VECTORS
#define NUM_VECTORS 512
#endif

#ifndef BITS
#define BITS        512
#endif

#ifndef SET_BITS
#define SET_BITS    8
#endif

#ifndef RUNS
#define RUNS        1000000
#endif

#ifndef MAX_PASSES
#define MAX_PASSES  NUM_VECTORS
#endif

#define VEC_REGS         (((BITS) + 255) / 256)
#define ROW_WORDS        (VEC_REGS * 4)
#define ACTIVE_WORDS     ((NUM_VECTORS) / 64)
#define VECTORS_PER_WORD 64

typedef union {
    __m256i  reg[VEC_REGS];
    uint64_t word[ROW_WORDS];
} Vector;

/* ------------------------------------------------------------------ */
/*  one peel pass: acc = OR of the rows selected by `active`           */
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

static inline void peel_pass(__m256i acc[VEC_REGS],
                             const Vector *restrict vecs,
                             const uint64_t active[ACTIVE_WORDS])
{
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
}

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
        peel_pass(acc, vecs, active);
        for (int r = 0; r < VEC_REGS; r++)
            out->reg[r] = acc[r];
        for (int j = 0; j < ACTIVE_WORDS; j++)
            active[j] &= out->word[j];
    }
}

/* ------------------------------------------------------------------ */

static int popcount_words(const uint64_t *w, int n)
{
    int c = 0;
    for (int i = 0; i < n; i++)
        c += __builtin_popcountll(w[i]);
    return c;
}

static int words_equal(const uint64_t *a, const uint64_t *b, int n)
{
    for (int i = 0; i < n; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

static void copy_words(uint64_t *dst, const uint64_t *src, int n)
{
    for (int i = 0; i < n; i++)
        dst[i] = src[i];
}

static void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

/* ------------------------------------------------------------------ */

int main(void)
{
    srand(time(NULL));
    static Vector vectors[NUM_VECTORS];
    static Vector result;
    static Vector fix_result;

    /* build reference graph: each object i references SET_BITS lower objs */
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > BITS) range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit  = rand() % range;
            int word = bit >> 6;
            int b    = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(vectors[i].word[word] & mask)) {
                vectors[i].word[word] |= mask;
                set++;
            }
        }
    }

    /* object N-1 is root, always alive (every row points to it) */
    {
        int root = NUM_VECTORS - 1;
        int word = root >> 6;
        int b    = root & 63;
        uint64_t mask = 1ULL << b;
        for (int i = 0; i < NUM_VECTORS; i++)
            vectors[i].word[word] |= mask;
    }

    /* ---------------------------------------------------------------- */
    /*  find the converged fixpoint by peeling one pass at a time until  */
    /*  the live set stops shrinking.  live_fix is the space-optimal set. */
    /* ---------------------------------------------------------------- */
    uint64_t active[ACTIVE_WORDS];
    uint64_t prev_live[ROW_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;

    int conv_pass = MAX_PASSES;
    int have_prev = 0;
    for (int p = 1; p <= MAX_PASSES; p++) {
        __m256i acc[VEC_REGS];
        peel_pass(acc, vectors, active);
        for (int r = 0; r < VEC_REGS; r++)
            fix_result.reg[r] = acc[r];

        int eq = have_prev && words_equal(fix_result.word, prev_live, ROW_WORDS);
        copy_words(prev_live, fix_result.word, ROW_WORDS);
        have_prev = 1;

        for (int j = 0; j < ACTIVE_WORDS; j++)
            active[j] &= fix_result.word[j];

        if (eq) { conv_pass = p - 1; break; }
    }
    int live_fix = popcount_words(fix_result.word, ACTIVE_WORDS);

    /* ---------------------------------------------------------------- */
    /*  compare a range of peel counts                                   */
    /* ---------------------------------------------------------------- */
    int pass_list[] = {1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30};
    int np = (int)(sizeof(pass_list) / sizeof(pass_list[0]));

    double graph_kb = (double)NUM_VECTORS * sizeof(Vector) / 1024.0;

    printf("peel_space : live-set size vs peel count (space efficiency)\n");
    printf("%dx%d graph, root = object %d (%.1f KB)\n",
           NUM_VECTORS, BITS, NUM_VECTORS - 1, graph_kb);
    printf("fixpoint   : %d objects retained (stable from pass %d)\n",
           live_fix, conv_pass);
    printf("\n");
    printf("%-7s %6s %6s %8s %8s %11s %10s\n",
           "passes", "live", "dead", "retain%", "excess", "ns/run", "ns/pass");

    for (int pi = 0; pi < np; pi++) {
        int p = pass_list[pi];

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            compute_live_set(&result, vectors, p);
            asm volatile("" : : "m"(result) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);

        int live = popcount_words(result.word, ACTIVE_WORDS);
        int dead = NUM_VECTORS - live;
        int excess = live - live_fix;
        if (excess < 0) excess = 0;
        double retain_pct = 100.0 * (double)live / (double)NUM_VECTORS;
        double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        double ns_run = (sec / RUNS) * 1e9;
        double ns_pass = ns_run / p;

        printf("%-7d %6d %6d %7.1f%% %8d %11.1f %10.1f\n",
               p, live, dead, retain_pct, excess, ns_run, ns_pass);
    }

    printf("\n");
    printf("excess = objects retained beyond the %d-object fixpoint (wasted space)\n",
           live_fix);
    printf("fixpoint live set:\n");
    print_bits(fix_result.word, BITS);

    return 0;
}
