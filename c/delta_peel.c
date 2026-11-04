/* delta_peel.c
 *
 * Incremental live-set update from a write-barrier delta.
 *
 * A remembered set is maintained incrementally: between GC cycles the write
 * barrier records newly created references as a sparse "delta" bitmatrix.
 * Re-peeling the whole graph from scratch every cycle is the expensive case
 * (PASSES full sweeps).  Instead, keep the previous live set and do FORWARD
 * marking seeded only by the delta:
 *
 *   seed       = OR_{i in old_live} delta[i]          (new targets from live sources)
 *   frontier_0 = seed & ~old_live
 *   frontier_{p+1} = (OR_{i in frontier_p} matrix[i]) & ~(old_live | seen)
 *   new_live  = old_live | all frontiers
 *
 * This is the dual of convergence-early-stop and is robust to long chains:
 * inserting one edge into a linked list yields a one-object frontier and one
 * propagation pass, versus N passes for a full re-peel.  Result is verified
 * bit-identical to a full re-peel on the updated matrix.
 *
 * Build: make c   (auto-discovered)
 */

#include "config.h"
#include "peel.h"

#ifndef DELTA_EDGES
#define DELTA_EDGES  8
#endif

/* ------------------------------------------------------------------ */
/*  full re-peel baseline (DENSE_PASS, from bitvectors.c)              */
/* ------------------------------------------------------------------ */

/* OR the rows selected by `sel` into acc (vectorized dense fast path) */
static inline void or_rows(uint64_t *restrict acc,
                           const Vector *restrict vecs,
                           const uint64_t *restrict sel)
{
    __m256i a[VEC_REGS];
    for (int r = 0; r < VEC_REGS; r++)
        a[r] = _mm256_setzero_si256();

    for (int w = 0; w < ACTIVE_WORDS; w++) {
        uint64_t s = sel[w];
        if (s == 0)
            continue;
        const Vector *block = vecs + w * VECTORS_PER_WORD;
        if (s == ~0ULL) {
            DENSE_PASS(a, block);
        } else {
            while (s) {
                int b = __builtin_ctzll(s);
                s &= s - 1;
                for (int r = 0; r < VEC_REGS; r++)
                    a[r] = _mm256_or_si256(a[r], block[b].reg[r]);
            }
        }
    }

    for (int r = 0; r < VEC_REGS; r++)
        _mm256_storeu_si256((__m256i *)&acc[r * 4], a[r]);
}

static inline int any_nonzero(const uint64_t *w)
{
    for (int j = 0; j < ACTIVE_WORDS; j++)
        if (w[j]) return 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/*  delta-peel: forward marking seeded by the delta                    */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static int delta_peel(uint64_t *restrict new_active,
                      const Vector *restrict mat,
                      const uint64_t *restrict old_active,
                      const Vector *restrict delta)
{
    uint64_t frontier[ACTIVE_WORDS];
    uint64_t next[ACTIVE_WORDS];
    uint64_t seen[ACTIVE_WORDS];

    for (int j = 0; j < ACTIVE_WORDS; j++) {
        new_active[j] = old_active[j];
        seen[j] = old_active[j];
    }

    /* seed = new targets from already-live sources */
    or_rows(frontier, delta, old_active);
    for (int j = 0; j < ACTIVE_WORDS; j++)
        frontier[j] &= ~seen[j];

    int passes = 0;
    while (any_nonzero(frontier)) {
        for (int j = 0; j < ACTIVE_WORDS; j++) {
            new_active[j] |= frontier[j];
            seen[j] |= frontier[j];
        }
        or_rows(next, mat, frontier);
        for (int j = 0; j < ACTIVE_WORDS; j++)
            frontier[j] = next[j] & ~seen[j];
        passes++;
    }
    return passes;
}

/* ------------------------------------------------------------------ */

int main(void)
{
    srand(time(NULL));
    static Vector matrix[NUM_BITS];
    static Vector delta[NUM_BITS];
    static Vector full_result;
    uint64_t old_active[ACTIVE_WORDS];
    uint64_t delta_active[ACTIVE_WORDS];
    uint64_t full_words[ROW_WORDS];

    build_graph(matrix);
    mark_root_rows(matrix);

    /* previous cycle's live set (on the old matrix) */
    compute_live_set(&full_result, matrix, PASSES);
    for (int j = 0; j < ACTIVE_WORDS; j++)
        old_active[j] = full_result.word[j];
    int old_live = popcount_words(old_active, ACTIVE_WORDS);

    /* write-barrier delta: DELTA_EDGES new edges from LIVE sources to
       (mostly) previously-unreachable targets, so they create real new
       liveness.  delta[] is the sparse new-edge bitmatrix. */
    int added = 0, attempts = 0;
    while (added < DELTA_EDGES && attempts < DELTA_EDGES * 64) {
        attempts++;
        int src = rand() % NUM_BITS;
        int sw = src >> 6, sb = src & 63;
        if (!((old_active[sw] >> sb) & 1))
            continue;                       /* source must be live */
        int dst = rand() % NUM_BITS;
        int dw = dst >> 6, db = dst & 63;
        uint64_t mask = 1ULL << db;
        if (matrix[src].word[dw] & mask)
            continue;                       /* edge already exists */
        delta[src].word[dw] |= mask;        /* record in delta */
        matrix[src].word[dw] |= mask;       /* apply to matrix */
        added++;
    }

    /* full re-peel on updated matrix */
    compute_live_set(&full_result, matrix, PASSES);
    for (int k = 0; k < ROW_WORDS; k++)
        full_words[k] = full_result.word[k];
    int full_live = popcount_words(full_words, ACTIVE_WORDS);

    /* delta-peel */
    int dp_passes = delta_peel(delta_active, matrix, old_active, delta);
    int dp_live = popcount_words(delta_active, ACTIVE_WORDS);

    /* verify: delta-peel == full re-peel */
    int ok = 1;
    for (int j = 0; j < ACTIVE_WORDS; j++)
        if (delta_active[j] != full_words[j]) { ok = 0; break; }

    /* benchmark full re-peel */
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(&full_result, matrix, PASSES);
        asm volatile("" : : "m"(full_result) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double full_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double full_ns = (full_sec / RUNS) * 1e9;

    /* benchmark delta-peel */
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        delta_peel(delta_active, matrix, old_active, delta);
        asm volatile("" : : "m"(delta_active) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dp_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double dp_ns = (dp_sec / RUNS) * 1e9;

    printf("delta_peel : incremental live-set from write-barrier delta\n");
    printf("%dx%d, %d delta edges (%d applied from live sources)\n",
           NUM_BITS, NUM_BITS, DELTA_EDGES, added);
    printf("\n");
    printf("%-14s %10s %12s %10s %10s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "passes");
    printf("%-14s %10.3f %12.0f %10.1f %10d\n",
           "full re-peel", full_sec, RUNS / full_sec, full_ns, PASSES);
    printf("%-14s %10.3f %12.0f %10.1f %10s\n",
           "delta-peel", dp_sec, RUNS / dp_sec, dp_ns, "-");
    printf("\n");
    printf("live set   : %d (old) -> %d (new), +%d from delta (delta-peel used %d passes)\n",
           old_live, full_live, full_live - old_live, dp_passes);
    printf("speedup    : %.1fx (%.1f ns vs %.1f ns)\n",
           full_ns / dp_ns, dp_ns, full_ns);
    printf("verify     : %s\n", ok ? "PASS" : "FAIL");

    return 0;
}
