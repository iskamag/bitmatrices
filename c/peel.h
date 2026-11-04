/* peel.h
 *
 * Shared core of the live-set (vertical peel) experiments: the Vector
 * shape, the dense per-word peel pass, and the small word helpers.
 * Live-set family: bitvectors, bitvectors_nodiag, delta_peel, peel_space.
 */
#ifndef PEEL_H
#define PEEL_H

#include "config.h"

#define VEC_REGS         (((NUM_BITS) + 255) / 256)
#define ROW_WORDS        (VEC_REGS * 4)
#define VECTORS_PER_WORD 64

typedef union {
    __m256i  reg[VEC_REGS];
    uint64_t word[VEC_REGS * 4];
} Vector;

/* ------------------------------------------------------------------ */
/*  one peel pass: acc = OR of the rows selected by `active`           */
/* ------------------------------------------------------------------ */
#define DENSE_PASS(acc, block)                                          \
    do {                                                                \
        for (int _r = 0; _r < VEC_REGS; _r++) {                         \
            __m256i t0 = _mm256_setzero_si256();                       \
            __m256i t1 = _mm256_setzero_si256();                       \
            __m256i t2 = _mm256_setzero_si256();                       \
            __m256i t3 = _mm256_setzero_si256();                       \
            for (int _i = 0; _i < VECTORS_PER_WORD; _i += 8) {          \
                t0 = _mm256_or_si256(t0, (block)[_i+0].reg[_r]);        \
                t1 = _mm256_or_si256(t1, (block)[_i+1].reg[_r]);        \
                t2 = _mm256_or_si256(t2, (block)[_i+2].reg[_r]);        \
                t3 = _mm256_or_si256(t3, (block)[_i+3].reg[_r]);        \
                t0 = _mm256_or_si256(t0, (block)[_i+4].reg[_r]);        \
                t1 = _mm256_or_si256(t1, (block)[_i+5].reg[_r]);        \
                t2 = _mm256_or_si256(t2, (block)[_i+6].reg[_r]);        \
                t3 = _mm256_or_si256(t3, (block)[_i+7].reg[_r]);        \
            }                                                           \
            acc[_r] = _mm256_or_si256(acc[_r],                          \
                  _mm256_or_si256(                                     \
                      _mm256_or_si256(t0, t1),                          \
                      _mm256_or_si256(t2, t3)));                         \
        }                                                               \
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

/* iterate peel passes from all-alive; out = live set after `passes` */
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

/* random reference graph: object i references SET_BITS lower objects */
static void build_graph(Vector *vectors)
{
    for (int i = 0; i < NUM_BITS; i++) {
        int range = i + 1;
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
}

/* ------------------------------------------------------------------ */
/*  mark object N-1 as root: alive in every row of the graph           */
/* ------------------------------------------------------------------ */
static void mark_root_rows(Vector *vectors)
{
    int root = NUM_BITS - 1;
    int w    = root >> 6;
    int b    = root & 63;
    uint64_t mask = 1ULL << b;
    for (int i = 0; i < NUM_BITS; i++)
        vectors[i].word[w] |= mask;
}

#endif /* PEEL_H */
