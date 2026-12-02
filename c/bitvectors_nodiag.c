/* bitvectors_nodiag.c
 *
 * Vertical live-set peel that ignores the self-reference diagonal.
 *
 * The points-to bitmatrix can contain self-loops (object i -> object i),
 * either from genuine self-references or, always, the always-alive root
 * (every row has the root bit set, so root -> root).  A self-loop lets an
 * object sustain its own liveness in the peel's greatest-fixpoint: an
 * otherwise-unreachable object that points to itself stays "live".  The
 * blog notes diagonals "should be ignored".
 *
 * The diagonal is also storage ("diagonal-as-storage"): bit i of row i
 * holds per-object metadata, so it must not be cleared destructively.
 * This program saves the identity bits into a standalone bitset, then
 * runs the masking peel: every row is OR-ed in with its own diagonal bit
 * masked off, so self-loops never sustain liveness while the metadata
 * bits stay untouched in the graph.
 *
 * Three peels are compared, all on the same graph:
 *   - masked: each row AND-ed with its diagonal mask in the pass
 *   - scratch: diagonal cleared into a scratch copy, raw kernel on it
 *   - diag (baseline): raw kernel, identity diagonal counted
 * The scratch peel is bit-identical to the masked one but pays one
 * clear-copy per graph change instead of the per-pass masking; the
 * baseline shows the false-live self-loops cause.  Verifications:
 * masked peel vs a scalar reference on the cleared copy, scratch vs
 * masked, deterministic diagonal properties, and that the saved
 * diagonal still matches the graph after peeling.
 *
 * Build: make c   (auto-discovered)
 */

#include "config.h"
#include "peel.h"
#include <string.h>

/* clear bit i of row i of a SCRATCH copy only; the live graph keeps its
 * diagonal (metadata) -- the peel masks it instead of clearing it */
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

/* deterministic checks of the diagonal semantics: self-loops sustain
 * nothing, but a self-looping object referenced by a live object lives */
static int verify_properties(void)
{
    static Vector g[NUM_BITS];
    Vector out;
    int ok = 1;

    for (int i = 0; i < NUM_BITS; i++)          /* self-loop on every object */
        g[i].word[i >> 6] |= 1ULL << (i & 63);
    mark_root_rows(g);

    compute_live_set(&out, g, NUM_BITS);        /* masked: nothing survives;
                                                  the root's only in-edge from
                                                  a live object is gone too */
    ok = popcount_words(out.word, ACTIVE_WORDS) == 0;
    compute_live_set_raw(&out, g, NUM_BITS);    /* diagonal counted: the
                                                  self-loops keep it all */
    ok = ok && popcount_words(out.word, ACTIVE_WORDS) == NUM_BITS;

    for (int i = 0; i < NUM_BITS; i++)          /* reset, then: root -> t, t -> t */
        for (int k = 0; k < ROW_WORDS; k++)
            g[i].word[k] = 0;
    mark_root_rows(g);
    int t = NUM_BITS / 2;
    g[NUM_BITS - 1].word[t >> 6] |= 1ULL << (t & 63);
    g[t].word[t >> 6] |= 1ULL << (t & 63);

    compute_live_set(&out, g, NUM_BITS);        /* live set = {root, t} */
    ok = ok && popcount_words(out.word, ACTIVE_WORDS) == 2;
    if (peel512_available()) {
        memset(&out, 0xa5, sizeof out);
        compute_live_set_avx512(&out, g, NUM_BITS, 1);
        ok = ok && popcount_words(out.word, ACTIVE_WORDS) == 2;
        for (int i = 0; i < NUM_BITS; i++)
            g[i].word[i >> 6] |= 1ULL << (i & 63);
        memset(&out, 0xa5, sizeof out);
        compute_live_set_avx512(&out, g, NUM_BITS, 1);
        ok = ok && popcount_words(out.word, ACTIVE_WORDS) == 2;
        g[NUM_BITS - 1].word[t >> 6] &= ~(1ULL << (t & 63));
        memset(&out, 0xa5, sizeof out);
        compute_live_set_avx512(&out, g, NUM_BITS, 1);
        ok = ok && popcount_words(out.word, ACTIVE_WORDS) == 0;
    }
    return ok;
}

int main(int argc, char **argv)
{
    int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
    if (argc > 1 && !verify_only) {
        fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
        return 2;
    }

    srand(1);
    static Vector vectors[NUM_BITS];
    static Vector scratch[NUM_BITS];
    static Vector result_diag;
    static Vector result_nodiag;
    static Vector result_scratch;
    uint64_t diag_saved[ACTIVE_WORDS];
    uint64_t diag_after[ACTIVE_WORDS];
    uint64_t ref[VEC_REGS * 4];

    build_graph(vectors);
    mark_root_rows(vectors);

    /* save the identity bits: they are the metadata payload */
    extract_diagonal(diag_saved, vectors);
    int self_refs = popcount_words(diag_saved, ACTIVE_WORDS);

    /* baseline: plain peel, identity diagonal counted as alive */
    compute_live_set_raw(&result_diag, vectors, PASSES);
    int live_diag = popcount_words(result_diag.word, VEC_REGS * 4);

    /* masking peel: diagonal ignored, graph left untouched */
    compute_live_set(&result_nodiag, vectors, PASSES);
    int live_nodiag = popcount_words(result_nodiag.word, VEC_REGS * 4);

    /* scalar reference on a diagonal-cleared scratch copy */
    copy_words(scratch[0].word, vectors[0].word, NUM_BITS * ROW_WORDS);
    clear_diagonal(scratch);
    scalar_live_set(ref, scratch, PASSES);
    int ok_peel = words_equal(result_nodiag.word, ref, VEC_REGS * 4);

    /* scratch peel: cleared copy + raw kernel must reproduce it */
    compute_live_set_raw(&result_scratch, scratch, PASSES);
    ok_peel = ok_peel && words_equal(result_nodiag.word, result_scratch.word, VEC_REGS * 4);

    int have_avx512 = peel512_available();
    if (have_avx512) {
        static Vector result_512;
        memset(&result_512, 0xa5, sizeof result_512);
        compute_live_set_avx512(&result_512, vectors, PASSES, 1);
        ok_peel = ok_peel && words_equal(result_512.word, ref, ACTIVE_WORDS);
        memset(&result_512, 0xa5, sizeof result_512);
        compute_live_set_avx512(&result_512, vectors, PASSES, 0);
        ok_peel = ok_peel && words_equal(result_512.word, result_diag.word, ACTIVE_WORDS);
    }

    /* the peel must leave the metadata diagonal intact */
    extract_diagonal(diag_after, vectors);
    int ok_diag = words_equal(diag_saved, diag_after, ACTIVE_WORDS);
    int ok_prop = verify_properties();

    if (!ok_peel || !ok_diag || !ok_prop) {
        fprintf(stderr, "verify FAIL (peel=%d diag=%d prop=%d)\n",
                ok_peel, ok_diag, ok_prop);
        return 1;
    }
    if (verify_only) {
        printf("bitvectors_nodiag %dx%d verify PASS (avx2=PASS avx512=%s diag=PASS prop=PASS)\n",
               NUM_BITS, NUM_BITS, have_avx512 ? "PASS" : "SKIP");
        return 0;
    }

    int false_live = live_diag - live_nodiag;

    /* benchmark peels */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(&result_nodiag, vectors, PASSES);
        asm volatile("" : : "m"(result_nodiag) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double m_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    double m512_sec = 0.0;
    if (have_avx512) {
        static Vector result_512;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            compute_live_set_avx512(&result_512, vectors, PASSES, 1);
            asm volatile("" : : "m"(result_512) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        m512_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    }

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set_raw(&result_diag, vectors, PASSES);
        asm volatile("" : : "m"(result_diag) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double r_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    /* scratch peel: full per-cycle cost, clear-copy included */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        copy_words(scratch[0].word, vectors[0].word, NUM_BITS * ROW_WORDS);
        clear_diagonal(scratch);
        compute_live_set_raw(&result_scratch, scratch, PASSES);
        asm volatile("" : : "m"(result_scratch) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double s_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;

    double m_ns_run = (m_sec / RUNS) * 1e9, m_ns_pass = m_ns_run / PASSES;
    double r_ns_run = (r_sec / RUNS) * 1e9, r_ns_pass = r_ns_run / PASSES;
    double s_ns_run = (s_sec / RUNS) * 1e9, s_ns_pass = s_ns_run / PASSES;
    double graph_kb = (double)NUM_BITS * sizeof(Vector) / 1024.0;
    double peak_gbs = (graph_kb * 1024.0 * PASSES * RUNS / m_sec) / 1e9;

    printf("bitvectors_nodiag : masking peel, diagonal saved as metadata\n");
    printf("%dx%d, %d identity bits on the diagonal (incl. root)\n",
           NUM_BITS, NUM_BITS, self_refs);
    printf("\n");
    printf("%-16s %10s %12s %12s %12s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "ns/pass");
    printf("%-16s %10.3f %12.0f %12.1f %12.1f\n",
           "peel masked", m_sec, RUNS / m_sec, m_ns_run, m_ns_pass);
    if (have_avx512) {
        double ns512 = (m512_sec / RUNS) * 1e9;
        printf("%-16s %10.3f %12.0f %12.1f %12.1f\n",
               "peel avx512", m512_sec, RUNS / m512_sec, ns512, ns512 / PASSES);
    } else {
        printf("%-16s %s\n", "peel avx512", "SKIP (requires AVX512F+VL)");
    }
    printf("%-16s %10.3f %12.0f %12.1f %12.1f\n",
           "peel diag", r_sec, RUNS / r_sec, r_ns_run, r_ns_pass);
    printf("%-16s %10.3f %12.0f %12.1f %12.1f\n",
           "peel scratch", s_sec, RUNS / s_sec, s_ns_run, s_ns_pass);
    printf("\n");
    printf("peel scratch = clear-copy + raw peel per cycle; it beats the\n");
    printf("masking peel only when the cleared copy is reused across cycles\n");
    printf("(the copy costs more than the per-pass masking spread over the\n");
    printf("%d passes of one cycle)\n", PASSES);
    printf("the mask stripe is 8 KB regardless of matrix size; at the\n");
    printf("canonical 256x256 the whole working set stays in L1\n");
    printf("\n");
    printf("live set      : %d (diagonal counted) -> %d (masked)\n",
           live_diag, live_nodiag);
    printf("false-live    : %d objects kept alive only by self-loops\n", false_live);
    printf("identity bits : %d saved, %s in the graph after peeling\n",
           self_refs, ok_diag ? "intact" : "LOST");
    printf("graph size    : %.1f KB | masked peel bandwidth: %.1f GB/s\n",
           graph_kb, peak_gbs);
    printf("verify        : masked+scratch peel %s / diagonal intact %s / properties %s\n",
           ok_peel ? "PASS" : "FAIL", ok_diag ? "PASS" : "FAIL",
           ok_prop ? "PASS" : "FAIL");
    print_bits(result_nodiag.word, NUM_BITS);

    return (ok_peel && ok_diag && ok_prop) ? 0 : 1;
}
