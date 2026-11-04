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

/* this benchmark runs SUM(pass_list) = 104 sweeps per RUNS set, so it
 * uses a tenth of the shared RUNS to keep the same wall-time budget */
#ifndef RUNS
#define RUNS        1000000
#endif

#include "config.h"

#ifndef MAX_PASSES
#define MAX_PASSES  NUM_BITS
#endif

#include "peel.h"

/* ------------------------------------------------------------------ */
/*  one peel pass: acc = OR of the rows selected by `active`           */
/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */

/* ------------------------------------------------------------------ */

int main(void)
{
    srand(time(NULL));
    static Vector vectors[NUM_BITS];
    static Vector result;
    static Vector fix_result;

        build_graph(vectors);

    /* object N-1 is root, always alive (every row points to it) */
    mark_root_rows(vectors);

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

    double graph_kb = (double)NUM_BITS * sizeof(Vector) / 1024.0;

    printf("peel_space : live-set size vs peel count (space efficiency)\n");
    printf("%dx%d graph, root = object %d (%.1f KB)\n",
           NUM_BITS, NUM_BITS, NUM_BITS - 1, graph_kb);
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
        int dead = NUM_BITS - live;
        int excess = live - live_fix;
        if (excess < 0) excess = 0;
        double retain_pct = 100.0 * (double)live / (double)NUM_BITS;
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
    print_bits(fix_result.word, NUM_BITS);

    return 0;
}
