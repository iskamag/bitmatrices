/* bitvectors_nodiag.c
 *
 * Vertical live-set with the self-reference diagonal cleared before peeling.
 *
 * The points-to bitmatrix can contain self-loops (object i -> object i), either
 * from genuine self-references or, always, the always-alive root (every row has
 * the root bit set, so root -> root).  A self-loop lets an object sustain its
 * own liveness in the peel's greatest-fixpoint: an otherwise-unreachable object
 * that points to itself stays "live".  Clearing the diagonal (bit i of row i)
 * removes these false positives, yielding a tighter, more accurate live set
 * for the same peel cost.  The blog notes diagonals "should be ignored".
 *
 * This program compares the live set with and without diagonal clearing, and
 * benchmarks the peel.
 *
 * Build: make c   (auto-discovered)
 */

#include "config.h"

#include "peel.h"

/* clear bit i of row i for every object (the self-reference diagonal);
 * only valid when the diagonal carries no metadata (see the notes on
 * diagonal-as-storage: metadata requires a masking peel instead) */
static void clear_diagonal(Vector *vecs)
{
    for (int i = 0; i < NUM_BITS; i++) {
        int w = i >> 6;
        int b = i & 63;
        if (w < VEC_REGS * 4)
            vecs[i].word[w] &= ~(1ULL << b);
    }
}

/* scalar reference peel (for verification) */
static void scalar_live_set(uint64_t *restrict out, const Vector *restrict vecs, int passes)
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

int main(void)
{
    srand(time(NULL));
    static Vector vectors[NUM_BITS];
    static Vector result_diag;
    static Vector result_nodiag;
    uint64_t ref[VEC_REGS * 4];

        build_graph(vectors);
    mark_root_rows(vectors);

    /* count self-references present on the diagonal */
    int self_refs = 0;
    for (int i = 0; i < NUM_BITS; i++) {
        int w = i >> 6;
        int b = i & 63;
        if ((vectors[i].word[w] >> b) & 1)
            self_refs++;
    }

    /* live set WITH diagonal (baseline) */
    compute_live_set(&result_diag, vectors, PASSES);
    int live_diag = popcount_words(result_diag.word, VEC_REGS * 4);

    /* clear diagonal, then peel again */
    clear_diagonal(vectors);
    compute_live_set(&result_nodiag, vectors, PASSES);

    /* verify nodiag against scalar reference */
    scalar_live_set(ref, vectors, PASSES);
    int ok = 1;
    for (int k = 0; k < VEC_REGS * 4; k++)
        if (result_nodiag.word[k] != ref[k]) { ok = 0; break; }

    int live_nodiag = popcount_words(result_nodiag.word, VEC_REGS * 4);
    int false_live = live_diag - live_nodiag;

    /* benchmark the nodiag peel */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(&result_nodiag, vectors, PASSES);
        asm volatile("" : : "m"(result_nodiag) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run = (sec / RUNS) * 1e9;
    double ns_pass = ns_run / PASSES;
    double graph_kb = (double)NUM_BITS * sizeof(Vector) / 1024.0;
    double peak_gbs = (graph_kb * 1024.0 * PASSES * RUNS / sec) / 1e9;

    printf("bitvectors_nodiag : vertical peel with diagonal cleared\n");
    printf("%dx%d, %d self-references on diagonal (incl. root)\n",
           NUM_BITS, NUM_BITS, self_refs);
    printf("\n");
    printf("%-14s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "ns/pass");
    printf("%-14s %10.3f %12.0f %12.1f %12.1f\n",
           "peel (nodiag)", sec, RUNS / sec, ns_run, ns_pass);
    printf("\n");
    printf("live set      : %d (with diagonal) -> %d (nodiag)\n", live_diag, live_nodiag);
    printf("false-live    : %d objects kept alive only by self-loops\n", false_live);
    printf("graph size    : %.1f KB | peak bandwidth: %.1f GB/s\n", graph_kb, peak_gbs);
    printf("verify        : %s\n", ok ? "PASS" : "FAIL");
    print_bits(result_nodiag.word, NUM_BITS);

    return 0;
}
