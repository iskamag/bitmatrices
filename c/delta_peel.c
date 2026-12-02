/* delta_peel.c
 *
 * Incremental live-set update from a write-barrier delta:
 *   seed       = OR_{i in old_live} delta[i]
 *   frontier_0 = seed & ~old_live
 *   frontier_{p+1} = (OR_{i in frontier_p} matrix[i]) & ~(old_live | seen)
 *   new_live   = old_live | all frontiers
 *
 * Compares full re-peel, AVX2 delta-peel, and register-resident AVX-512
 * delta-peel (reusing peel.h's shared SIMD backend).
 */
#include "config.h"
#include "peel.h"
#include <string.h>

#ifndef DELTA_EDGES
#define DELTA_EDGES  8
#endif

/* ------------------------------------------------------------------ */
/*  AVX2 row union (unmasked: forward marking intersects with ~seen)   */
/* ------------------------------------------------------------------ */
__attribute__((target("avx2")))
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

__attribute__((target("avx2"), noinline))
static int delta_peel(uint64_t *restrict new_active,
                      const Vector *restrict mat,
                      const uint64_t *restrict old_active,
                      const Vector *restrict delta)
{
    uint64_t frontier[ROW_WORDS];
    uint64_t next[ROW_WORDS];
    uint64_t seen[ROW_WORDS];

    for (int j = 0; j < ACTIVE_WORDS; j++) {
        new_active[j] = old_active[j];
        seen[j] = old_active[j];
    }
    for (int j = ACTIVE_WORDS; j < ROW_WORDS; j++)
        seen[j] = ~0ULL;

    or_rows(frontier, delta, old_active);
    for (int j = 0; j < ROW_WORDS; j++)
        frontier[j] &= ~seen[j];

    int passes = 0;
    while (any_nonzero(frontier)) {
        for (int j = 0; j < ACTIVE_WORDS; j++) {
            new_active[j] |= frontier[j];
            seen[j] |= frontier[j];
        }
        or_rows(next, mat, frontier);
        for (int j = 0; j < ROW_WORDS; j++)
            frontier[j] = next[j] & ~seen[j];
        passes++;
    }
    return passes;
}

/* ------------------------------------------------------------------ */
/*  AVX-512 delta-peel (uses shared ZMM/VL row union from peel.h)      */
/* ------------------------------------------------------------------ */
PEEL512_TARGET __attribute__((noinline))
static int delta_peel_avx512(uint64_t *restrict out,
                             const Vector *restrict mat,
                             const uint64_t *restrict old_active,
                             const Vector *restrict delta)
{
    uint64_t frontier[ACTIVE_WORDS], next[ACTIVE_WORDS], seen[ACTIVE_WORDS];
    uint64_t all = UINT64_MAX;
    for (int w = 0; w < ACTIVE_WORDS; w++) {
        seen[w] = old_active[w];
        all &= seen[w];
    }
    if (all == UINT64_MAX) {
        memcpy(out, seen, sizeof seen);
        return 0;
    }

    peel_pass_avx512_impl(next, delta, seen, 0);
    uint64_t any = 0;
    for (int w = 0; w < ACTIVE_WORDS; w++) {
        frontier[w] = next[w] & ~seen[w];
        any |= frontier[w];
    }
    int passes = 0;
    while (any) {
        uint64_t full = UINT64_MAX;
        for (int w = 0; w < ACTIVE_WORDS; w++) {
            seen[w] |= frontier[w];
            full &= seen[w];
        }
        passes++;
        if (full == UINT64_MAX)
            break;
        peel_pass_avx512_impl(next, mat, frontier, 0);
        any = 0;
        for (int w = 0; w < ACTIVE_WORDS; w++) {
            frontier[w] = next[w] & ~seen[w];
            any |= frontier[w];
        }
    }
    memcpy(out, seen, sizeof seen);
    return passes;
}

int main(int argc, char **argv)
{
    int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
    if (argc > 1 && !verify_only) {
        fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
        return 2;
    }

    srand(1);
    static Vector matrix[NUM_BITS];
    static Vector delta[NUM_BITS];
    static Vector full_result;
    uint64_t old_active[ACTIVE_WORDS];
    uint64_t delta_active[ROW_WORDS];
    uint64_t delta512_active[ROW_WORDS];
    uint64_t full_words[ROW_WORDS];

    build_graph(matrix);
    mark_root_rows(matrix);

    compute_live_set(&full_result, matrix, PASSES);
    for (int j = 0; j < ACTIVE_WORDS; j++)
        old_active[j] = full_result.word[j];
    int old_live = popcount_words(old_active, ACTIVE_WORDS);

    int added = 0, attempts = 0;
    while (added < DELTA_EDGES && attempts < DELTA_EDGES * 64) {
        attempts++;
        int src = rand() % NUM_BITS;
        if (!((old_active[src >> 6] >> (src & 63)) & 1))
            continue;
        int dst = rand() % NUM_BITS;
        uint64_t mask = 1ULL << (dst & 63);
        if (matrix[src].word[dst >> 6] & mask)
            continue;
        delta[src].word[dst >> 6] |= mask;
        matrix[src].word[dst >> 6] |= mask;
        added++;
    }

    compute_live_set(&full_result, matrix, PASSES);
    for (int k = 0; k < ROW_WORDS; k++)
        full_words[k] = full_result.word[k];
    int full_live = popcount_words(full_words, ACTIVE_WORDS);

    memset(delta_active, 0xa5, sizeof delta_active);
    int dp_passes = delta_peel(delta_active, matrix, old_active, delta);
    int ok = words_equal(delta_active, full_words, ACTIVE_WORDS);

    int have_avx512 = peel512_available();
    int dp512_passes = 0, ok512 = 1;
    if (have_avx512) {
        memset(delta512_active, 0xa5, sizeof delta512_active);
        dp512_passes = delta_peel_avx512(delta512_active, matrix, old_active, delta);
        ok512 = words_equal(delta512_active, delta_active, ACTIVE_WORDS) &&
                dp512_passes == dp_passes;
    }

    if (!ok || !ok512) {
        fprintf(stderr, "verify FAIL (avx2=%d avx512=%d)\n", ok, ok512);
        return 1;
    }
    if (verify_only) {
        printf("delta_peel %dx%d verify PASS (avx2=PASS avx512=%s)\n",
               NUM_BITS, NUM_BITS, have_avx512 ? "PASS" : "SKIP");
        return 0;
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        compute_live_set(&full_result, matrix, PASSES);
        asm volatile("" : : "m"(full_result) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double full_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double full_ns = (full_sec / RUNS) * 1e9;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++) {
        delta_peel(delta_active, matrix, old_active, delta);
        asm volatile("" : : "m"(delta_active) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dp_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double dp_ns = (dp_sec / RUNS) * 1e9;

    printf("delta_peel : incremental live-set from write-barrier delta\n");
    printf("%dx%d, %d delta edges (%d applied from live sources)\n\n",
           NUM_BITS, NUM_BITS, DELTA_EDGES, added);
    printf("%-16s %10s %12s %10s %10s\n",
           "phase", "time(s)", "runs/sec", "ns/run", "passes");
    printf("%-16s %10.3f %12.0f %10.1f %10d\n",
           "full re-peel", full_sec, RUNS / full_sec, full_ns, PASSES);
    printf("%-16s %10.3f %12.0f %10.1f %10d\n",
           "delta AVX2", dp_sec, RUNS / dp_sec, dp_ns, dp_passes);

    if (have_avx512) {
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int run = 0; run < RUNS; run++) {
            delta_peel_avx512(delta512_active, matrix, old_active, delta);
            asm volatile("" : : "m"(delta512_active) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dp512_sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        double dp512_ns = (dp512_sec / RUNS) * 1e9;
        printf("%-16s %10.3f %12.0f %10.1f %10d\n",
               "delta AVX-512", dp512_sec, RUNS / dp512_sec, dp512_ns, dp512_passes);
    } else {
        printf("%-16s SKIP (requires AVX512F+VL)\n", "delta AVX-512");
    }

    printf("\nlive set   : %d (old) -> %d (new), +%d from delta\n",
           old_live, full_live, full_live - old_live);
    printf("verify     : PASS\n");
    return 0;
}
