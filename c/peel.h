/* peel.h
 *
 * Shared core of the live-set (vertical peel) experiments: the Vector
 * shape, the dense per-word peel pass, and the small word helpers.
 * The peel masks the identity diagonal: bit i of row i is metadata
 * ("diagonal-as-storage"), not a reference, so a self-loop can never
 * sustain liveness.  The per-row masks are a 256-entry stripe: the mask
 * of row i depends only on (i >> 6) & 3 and i & 63, so it is periodic
 * with period 256 and the table stays 8 KB no matter the matrix size.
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

/* save the identity bits as a standalone bitset: the metadata payload */
static inline void extract_diagonal(uint64_t *restrict diag,
                                    const Vector *restrict vecs)
{
    for (int j = 0; j < ACTIVE_WORDS; j++)
        diag[j] = 0;
    for (int i = 0; i < NUM_BITS; i++)
        diag[i >> 6] |= vecs[i].word[i >> 6] & (1ULL << (i & 63));
}

/* stripe[i & 255] clears bit (i & 63) of 64-bit lane (i >> 6) & 3: the
 * own-bit mask of row i and, by periodicity, of row i + 256 */
static __m256i diag_mask_stripe[256];

static inline void ensure_diag_masks(void)
{
    static int filled = 0;
    if (filled)
        return;
    filled = 1;
    union { __m256i v; uint64_t w[4]; } m;
    for (int j = 0; j < 256; j++) {
        for (int k = 0; k < 4; k++)
            m.w[k] = ~0ULL;
        m.w[(j >> 6) & 3] &= ~(1ULL << (j & 63));
        diag_mask_stripe[j] = m.v;
    }
}

/* ------------------------------------------------------------------ */
/*  dense fast path: OR 64 contiguous rows into one accumulator        */
/*  register, 4 interleaved chains to hide the 3-cycle vpor latency   */
/* ------------------------------------------------------------------ */
#define DENSE_PASS_R(acc, block, R)                                    \
    do {                                                                \
        __m256i t0 = _mm256_setzero_si256();                           \
        __m256i t1 = _mm256_setzero_si256();                           \
        __m256i t2 = _mm256_setzero_si256();                           \
        __m256i t3 = _mm256_setzero_si256();                           \
        for (int _i = 0; _i < VECTORS_PER_WORD; _i += 8) {              \
            t0 = _mm256_or_si256(t0, (block)[_i+0].reg[R]);            \
            t1 = _mm256_or_si256(t1, (block)[_i+1].reg[R]);            \
            t2 = _mm256_or_si256(t2, (block)[_i+2].reg[R]);            \
            t3 = _mm256_or_si256(t3, (block)[_i+3].reg[R]);            \
            t0 = _mm256_or_si256(t0, (block)[_i+4].reg[R]);            \
            t1 = _mm256_or_si256(t1, (block)[_i+5].reg[R]);            \
            t2 = _mm256_or_si256(t2, (block)[_i+6].reg[R]);            \
            t3 = _mm256_or_si256(t3, (block)[_i+7].reg[R]);            \
        }                                                               \
        (acc)[R] = _mm256_or_si256((acc)[R],                            \
              _mm256_or_si256(                                         \
                  _mm256_or_si256(t0, t1),                              \
                  _mm256_or_si256(t2, t3)));                             \
    } while (0)

/* acc |= row & own-bit mask (pure AVX2 baseline; AVX-512 uses peel_pass_avx512) */
#define OR_MASK_INTO(acc, rowv, ownbit) \
    _mm256_or_si256((acc), _mm256_and_si256((rowv), (ownbit)))

#define OWN_BIT_MASK(masksrc, i) ((masksrc)[i])

/* same for one register, each row AND-ed with its own-bit mask.
 * masking must happen per row -- clearing the diagonal of the
 * accumulator afterwards would also drop genuine references to
 * self-looping objects */
#define DENSE_PASS_MASKED_R(acc, block, masksrc, R)                     \
    do {                                                                \
        __m256i t0 = _mm256_setzero_si256();                           \
        __m256i t1 = _mm256_setzero_si256();                           \
        __m256i t2 = _mm256_setzero_si256();                           \
        __m256i t3 = _mm256_setzero_si256();                           \
        for (int _i = 0; _i < VECTORS_PER_WORD; _i += 8) {              \
            t0 = OR_MASK_INTO(t0, (block)[_i+0].reg[R], OWN_BIT_MASK(masksrc, _i+0)); \
            t1 = OR_MASK_INTO(t1, (block)[_i+1].reg[R], OWN_BIT_MASK(masksrc, _i+1)); \
            t2 = OR_MASK_INTO(t2, (block)[_i+2].reg[R], OWN_BIT_MASK(masksrc, _i+2)); \
            t3 = OR_MASK_INTO(t3, (block)[_i+3].reg[R], OWN_BIT_MASK(masksrc, _i+3)); \
            t0 = OR_MASK_INTO(t0, (block)[_i+4].reg[R], OWN_BIT_MASK(masksrc, _i+4)); \
            t1 = OR_MASK_INTO(t1, (block)[_i+5].reg[R], OWN_BIT_MASK(masksrc, _i+5)); \
            t2 = OR_MASK_INTO(t2, (block)[_i+6].reg[R], OWN_BIT_MASK(masksrc, _i+6)); \
            t3 = OR_MASK_INTO(t3, (block)[_i+7].reg[R], OWN_BIT_MASK(masksrc, _i+7)); \
        }                                                               \
        (acc)[R] = _mm256_or_si256((acc)[R],                            \
              _mm256_or_si256(                                         \
                  _mm256_or_si256(t0, t1),                              \
                  _mm256_or_si256(t2, t3)));                             \
    } while (0)

/* whole-word dense pass: all registers, no masking */
#define DENSE_PASS(acc, block)                                          \
    do {                                                                \
        for (int _r = 0; _r < VEC_REGS; _r++)                            \
            DENSE_PASS_R(acc, block, _r);                              \
    } while (0)

/* one masked AVX2 peel pass: acc = OR of the rows selected by `active`,
 * each with its own identity bit excluded */
__attribute__((target("avx2")))
static inline void peel_pass(__m256i acc[VEC_REGS],
                             const Vector *restrict vecs,
                             const uint64_t active[ACTIVE_WORDS])
{
    ensure_diag_masks();

    for (int r = 0; r < VEC_REGS; r++)
        acc[r] = _mm256_setzero_si256();

    for (int w = 0; w < ACTIVE_WORDS; w++) {
        uint64_t a = active[w];
        if (a == 0)
            continue;
        const Vector *block = vecs + w * VECTORS_PER_WORD;
        int dr = w >> 2;
        const __m256i *masksrc = diag_mask_stripe + (w & 3) * VECTORS_PER_WORD;
        if (a == ~0ULL) {
            for (int r = 0; r < VEC_REGS; r++) {
                if (r == dr)
                    DENSE_PASS_MASKED_R(acc, block, masksrc, r);
                else
                    DENSE_PASS_R(acc, block, r);
            }
        } else {
            while (a) {
                int b = __builtin_ctzll(a);
                a &= a - 1;
                for (int r = 0; r < dr; r++)
                    acc[r] = _mm256_or_si256(acc[r], block[b].reg[r]);
                acc[dr] = OR_MASK_INTO(acc[dr], block[b].reg[dr], masksrc[b]);
                for (int r = dr + 1; r < VEC_REGS; r++)
                    acc[r] = _mm256_or_si256(acc[r], block[b].reg[r]);
            }
        }
    }
}

/* baseline pass without diagonal masking: the identity bits count as
 * references; used only to measure the false-live self-loops cause */
__attribute__((target("avx2")))
static inline void peel_pass_raw(__m256i acc[VEC_REGS],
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

/* iterate peel passes from all-alive; out = live set after `passes` (with
 * exact fixedpoint early-exit matching compute_live_set_avx512). */
__attribute__((target("avx2"), noinline, unused))
static void compute_live_set(Vector *restrict out,
                             const Vector *restrict vecs,
                             int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;
    for (int j = 0; j < ACTIVE_WORDS; j++)
        out->word[j] = ~0ULL;
    for (int j = ACTIVE_WORDS; j < ROW_WORDS; j++)
        out->word[j] = 0;

    for (int p = 0; p < passes; p++) {
        __m256i acc[VEC_REGS];
        peel_pass(acc, vecs, active);
        for (int r = 0; r < VEC_REGS; r++)
            out->reg[r] = acc[r];
        uint64_t changed = 0;
        for (int j = 0; j < ACTIVE_WORDS; j++) {
            uint64_t next_a = active[j] & out->word[j];
            changed |= active[j] ^ next_a;
            active[j] = next_a;
        }
        if (!changed)
            break;
    }
}

/* same iteration with the identity diagonal counted as a reference */
__attribute__((target("avx2"), noinline, unused))
static void compute_live_set_raw(Vector *restrict out,
                                 const Vector *restrict vecs,
                                 int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;
    for (int j = 0; j < ACTIVE_WORDS; j++)
        out->word[j] = ~0ULL;
    for (int j = ACTIVE_WORDS; j < ROW_WORDS; j++)
        out->word[j] = 0;

    for (int p = 0; p < passes; p++) {
        __m256i acc[VEC_REGS];
        peel_pass_raw(acc, vecs, active);
        for (int r = 0; r < VEC_REGS; r++)
            out->reg[r] = acc[r];
        uint64_t changed = 0;
        for (int j = 0; j < ACTIVE_WORDS; j++) {
            uint64_t next_a = active[j] & out->word[j];
            changed |= active[j] ^ next_a;
            active[j] = next_a;
        }
        if (!changed)
            break;
    }
}

/* ------------------------------------------------------------------ */
/*  Runtime-dispatched AVX-512 vertical peel (shared by C kernels)     */
/* ------------------------------------------------------------------ */
#define PEEL512_TARGET __attribute__((target("avx2,avx512f,avx512vl,popcnt")))

static inline int peel512_available(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("popcnt");
}

/* One AVX-512 peel pass (GPR-driven active words, compile-time mask_diagonal).
 * On Zen 5 (native 512-bit loads/ALU):
 *  - N=256 dense path pairs 2 adjacent 256-bit rows per 512-bit ZMM load.
 *  - Dense diagonal masks advance via immediate shifts (zero GPR->XMM moves).
 *  - Sparse ctz loops unroll 2x into independent accumulator chains. */
PEEL512_TARGET __attribute__((always_inline))
static inline void peel_pass_avx512_impl(uint64_t *restrict out,
                                         const Vector *restrict vecs,
                                         const uint64_t *restrict selected,
                                         int mask_diagonal)
{
#if ACTIVE_WORDS == 4
    static const uint64_t pair_hot[4][8] = {
        { 1, 0, 0, 0, 2, 0, 0, 0 },
        { 0, 1, 0, 0, 0, 2, 0, 0 },
        { 0, 0, 1, 0, 0, 0, 2, 0 },
        { 0, 0, 0, 1, 0, 0, 0, 2 },
    };
    __m512i acc512 = _mm512_setzero_si512();
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    int used512 = 0;

    for (int w = 0; w < 4; w++) {
        uint64_t a = selected[w];
        if (!a)
            continue;
        const Vector *block = vecs + (size_t)w * VECTORS_PER_WORD;
        if (a == UINT64_MAX) {
            used512 = 1;
            __m512i t0 = _mm512_setzero_si512(), t1 = t0, t2 = t0, t3 = t0;
            __m512i m0 = mask_diagonal ? _mm512_loadu_si512(pair_hot[w]) : _mm512_setzero_si512();
            __m512i m1 = mask_diagonal ? _mm512_slli_epi64(m0, 2) : m0;
            __m512i m2 = mask_diagonal ? _mm512_slli_epi64(m0, 4) : m0;
            __m512i m3 = mask_diagonal ? _mm512_slli_epi64(m0, 6) : m0;
            for (int b = 0; b < VECTORS_PER_WORD; b += 8) {
                __m512i v0 = _mm512_loadu_si512(block[b + 0].word);
                __m512i v1 = _mm512_loadu_si512(block[b + 2].word);
                __m512i v2 = _mm512_loadu_si512(block[b + 4].word);
                __m512i v3 = _mm512_loadu_si512(block[b + 6].word);
                if (mask_diagonal) {
                    t0 = _mm512_ternarylogic_epi64(t0, v0, m0, 0xf4);
                    t1 = _mm512_ternarylogic_epi64(t1, v1, m1, 0xf4);
                    t2 = _mm512_ternarylogic_epi64(t2, v2, m2, 0xf4);
                    t3 = _mm512_ternarylogic_epi64(t3, v3, m3, 0xf4);
                    m0 = _mm512_slli_epi64(m0, 8);
                    m1 = _mm512_slli_epi64(m1, 8);
                    m2 = _mm512_slli_epi64(m2, 8);
                    m3 = _mm512_slli_epi64(m3, 8);
                } else {
                    t0 = _mm512_or_si512(t0, v0);
                    t1 = _mm512_or_si512(t1, v1);
                    t2 = _mm512_or_si512(t2, v2);
                    t3 = _mm512_or_si512(t3, v3);
                }
            }
            acc512 = _mm512_or_si512(acc512, _mm512_or_si512(
                _mm512_or_si512(t0, t1), _mm512_or_si512(t2, t3)));
        } else if (__builtin_popcountll(a) >= 24) {
            static const __mmask8 pair_mask[4] = { 0x00, 0x0f, 0xf0, 0xff };
            used512 = 1;
            __m512i t0 = _mm512_setzero_si512(), t1 = t0, t2 = t0, t3 = t0;
            __m512i m0 = mask_diagonal ? _mm512_loadu_si512(pair_hot[w]) : _mm512_setzero_si512();
            __m512i m1 = mask_diagonal ? _mm512_slli_epi64(m0, 2) : m0;
            __m512i m2 = mask_diagonal ? _mm512_slli_epi64(m0, 4) : m0;
            __m512i m3 = mask_diagonal ? _mm512_slli_epi64(m0, 6) : m0;
            for (int b = 0; b < VECTORS_PER_WORD; b += 8) {
                __mmask8 pm0 = pair_mask[(a >> (b + 0)) & 3u];
                __mmask8 pm1 = pair_mask[(a >> (b + 2)) & 3u];
                __mmask8 pm2 = pair_mask[(a >> (b + 4)) & 3u];
                __mmask8 pm3 = pair_mask[(a >> (b + 6)) & 3u];
                __m512i v0 = _mm512_loadu_si512(block[b + 0].word);
                __m512i v1 = _mm512_loadu_si512(block[b + 2].word);
                __m512i v2 = _mm512_loadu_si512(block[b + 4].word);
                __m512i v3 = _mm512_loadu_si512(block[b + 6].word);
                if (mask_diagonal) {
                    t0 = _mm512_mask_ternarylogic_epi64(t0, pm0, v0, m0, 0xf4);
                    t1 = _mm512_mask_ternarylogic_epi64(t1, pm1, v1, m1, 0xf4);
                    t2 = _mm512_mask_ternarylogic_epi64(t2, pm2, v2, m2, 0xf4);
                    t3 = _mm512_mask_ternarylogic_epi64(t3, pm3, v3, m3, 0xf4);
                    m0 = _mm512_slli_epi64(m0, 8);
                    m1 = _mm512_slli_epi64(m1, 8);
                    m2 = _mm512_slli_epi64(m2, 8);
                    m3 = _mm512_slli_epi64(m3, 8);
                } else {
                    t0 = _mm512_mask_or_epi64(t0, pm0, t0, v0);
                    t1 = _mm512_mask_or_epi64(t1, pm1, t1, v1);
                    t2 = _mm512_mask_or_epi64(t2, pm2, t2, v2);
                    t3 = _mm512_mask_or_epi64(t3, pm3, t3, v3);
                }
            }
            acc512 = _mm512_or_si512(acc512, _mm512_or_si512(
                _mm512_or_si512(t0, t1), _mm512_or_si512(t2, t3)));
        } else {
            __m256i hot = mask_diagonal ? _mm256_maskz_set1_epi64((__mmask8)(1u << w), 1)
                                        : _mm256_setzero_si256();
            while (a) {
                int b0 = __builtin_ctzll(a);
                a &= a - 1;
                __m256i v0 = _mm256_loadu_si256((const __m256i *)block[b0].word);
                if (mask_diagonal)
                    acc0 = _mm256_ternarylogic_epi64(acc0, v0, _mm256_sll_epi64(hot, _mm_cvtsi64_si128(b0)), 0xf4);
                else
                    acc0 = _mm256_or_si256(acc0, v0);
                if (!a)
                    break;
                int b1 = __builtin_ctzll(a);
                a &= a - 1;
                __m256i v1 = _mm256_loadu_si256((const __m256i *)block[b1].word);
                if (mask_diagonal)
                    acc1 = _mm256_ternarylogic_epi64(acc1, v1, _mm256_sll_epi64(hot, _mm_cvtsi64_si128(b1)), 0xf4);
                else
                    acc1 = _mm256_or_si256(acc1, v1);
            }
        }
    }
    __m256i res = _mm256_or_si256(acc0, acc1);
    if (used512) {
        __m256i folded = _mm256_or_si256(_mm512_castsi512_si256(acc512),
                                         _mm512_extracti64x4_epi64(acc512, 1));
        res = _mm256_or_si256(res, folded);
    }
    _mm256_storeu_si256((__m256i *)out, res);
#elif ACTIVE_WORDS < 4
    const __mmask8 valid = (__mmask8)((1u << ACTIVE_WORDS) - 1);
    __m256i acc = _mm256_setzero_si256();
    for (int w = 0; w < ACTIVE_WORDS; w++) {
        uint64_t a = selected[w];
        if (!a)
            continue;
        const Vector *block = vecs + (size_t)w * VECTORS_PER_WORD;
        __m256i hot = mask_diagonal ? _mm256_maskz_set1_epi64((__mmask8)(1u << w), 1)
                                    : _mm256_setzero_si256();
        if (a == UINT64_MAX) {
            __m256i t0 = _mm256_setzero_si256(), t1 = t0, t2 = t0, t3 = t0;
            __m256i m0 = hot;
            __m256i m1 = mask_diagonal ? _mm256_slli_epi64(hot, 1) : hot;
            __m256i m2 = mask_diagonal ? _mm256_slli_epi64(hot, 2) : hot;
            __m256i m3 = mask_diagonal ? _mm256_slli_epi64(hot, 3) : hot;
            for (int b = 0; b < VECTORS_PER_WORD; b += 4) {
                __m256i v0 = _mm256_maskz_loadu_epi64(valid, block[b + 0].word);
                __m256i v1 = _mm256_maskz_loadu_epi64(valid, block[b + 1].word);
                __m256i v2 = _mm256_maskz_loadu_epi64(valid, block[b + 2].word);
                __m256i v3 = _mm256_maskz_loadu_epi64(valid, block[b + 3].word);
                if (mask_diagonal) {
                    t0 = _mm256_ternarylogic_epi64(t0, v0, m0, 0xf4);
                    t1 = _mm256_ternarylogic_epi64(t1, v1, m1, 0xf4);
                    t2 = _mm256_ternarylogic_epi64(t2, v2, m2, 0xf4);
                    t3 = _mm256_ternarylogic_epi64(t3, v3, m3, 0xf4);
                    m0 = _mm256_slli_epi64(m0, 4);
                    m1 = _mm256_slli_epi64(m1, 4);
                    m2 = _mm256_slli_epi64(m2, 4);
                    m3 = _mm256_slli_epi64(m3, 4);
                } else {
                    t0 = _mm256_or_si256(t0, v0);
                    t1 = _mm256_or_si256(t1, v1);
                    t2 = _mm256_or_si256(t2, v2);
                    t3 = _mm256_or_si256(t3, v3);
                }
            }
            acc = _mm256_or_si256(acc, _mm256_or_si256(
                _mm256_or_si256(t0, t1), _mm256_or_si256(t2, t3)));
        } else {
            while (a) {
                int b = __builtin_ctzll(a);
                a &= a - 1;
                __m256i v = _mm256_maskz_loadu_epi64(valid, block[b].word);
                if (mask_diagonal)
                    acc = _mm256_ternarylogic_epi64(acc, v, _mm256_sll_epi64(hot, _mm_cvtsi64_si128(b)), 0xf4);
                else
                    acc = _mm256_or_si256(acc, v);
            }
        }
    }
    _mm256_mask_storeu_epi64(out, valid, acc);
#else
#define P512_LOAD_CHUNK(ptr) \
    (n == 8 ? _mm512_loadu_si512((const void *)(ptr)) : _mm512_maskz_loadu_epi64(valid, (ptr)))
    for (int r = 0; r < ACTIVE_WORDS; r += 8) {
        int n = ACTIVE_WORDS - r < 8 ? ACTIVE_WORDS - r : 8;
        __mmask8 valid = (__mmask8)((1u << n) - 1);
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        for (int w = 0; w < ACTIVE_WORDS; w++) {
            uint64_t a = selected[w];
            if (!a)
                continue;
            const Vector *block = vecs + (size_t)w * VECTORS_PER_WORD;
            int diag_here = mask_diagonal && w >= r && w < r + 8;
            __m512i hot = diag_here ? _mm512_maskz_set1_epi64((__mmask8)(1u << (w - r)), 1)
                                    : _mm512_setzero_si512();
            if (a == UINT64_MAX) {
                __m512i t0 = _mm512_setzero_si512(), t1 = t0, t2 = t0, t3 = t0;
                if (diag_here) {
                    __m512i m0 = hot;
                    __m512i m1 = _mm512_slli_epi64(hot, 1);
                    __m512i m2 = _mm512_slli_epi64(hot, 2);
                    __m512i m3 = _mm512_slli_epi64(hot, 3);
                    for (int b = 0; b < VECTORS_PER_WORD; b += 4) {
                        t0 = _mm512_ternarylogic_epi64(t0, P512_LOAD_CHUNK(block[b + 0].word + r), m0, 0xf4);
                        t1 = _mm512_ternarylogic_epi64(t1, P512_LOAD_CHUNK(block[b + 1].word + r), m1, 0xf4);
                        t2 = _mm512_ternarylogic_epi64(t2, P512_LOAD_CHUNK(block[b + 2].word + r), m2, 0xf4);
                        t3 = _mm512_ternarylogic_epi64(t3, P512_LOAD_CHUNK(block[b + 3].word + r), m3, 0xf4);
                        m0 = _mm512_slli_epi64(m0, 4);
                        m1 = _mm512_slli_epi64(m1, 4);
                        m2 = _mm512_slli_epi64(m2, 4);
                        m3 = _mm512_slli_epi64(m3, 4);
                    }
                } else {
                    for (int b = 0; b < VECTORS_PER_WORD; b += 4) {
                        t0 = _mm512_or_si512(t0, P512_LOAD_CHUNK(block[b + 0].word + r));
                        t1 = _mm512_or_si512(t1, P512_LOAD_CHUNK(block[b + 1].word + r));
                        t2 = _mm512_or_si512(t2, P512_LOAD_CHUNK(block[b + 2].word + r));
                        t3 = _mm512_or_si512(t3, P512_LOAD_CHUNK(block[b + 3].word + r));
                    }
                }
                acc0 = _mm512_or_si512(acc0, _mm512_or_si512(
                    _mm512_or_si512(t0, t1), _mm512_or_si512(t2, t3)));
            } else if (__builtin_popcountll(a) >= 28) {
                __m512i t0 = _mm512_setzero_si512(), t1 = t0, t2 = t0, t3 = t0;
                if (diag_here) {
                    __m512i m0 = hot;
                    __m512i m1 = _mm512_slli_epi64(hot, 1);
                    __m512i m2 = _mm512_slli_epi64(hot, 2);
                    __m512i m3 = _mm512_slli_epi64(hot, 3);
                    for (int b = 0; b < VECTORS_PER_WORD; b += 4) {
                        __mmask8 k0 = (__mmask8)(0u - ((a >> (b + 0)) & 1u)) & valid;
                        __mmask8 k1 = (__mmask8)(0u - ((a >> (b + 1)) & 1u)) & valid;
                        __mmask8 k2 = (__mmask8)(0u - ((a >> (b + 2)) & 1u)) & valid;
                        __mmask8 k3 = (__mmask8)(0u - ((a >> (b + 3)) & 1u)) & valid;
                        t0 = _mm512_mask_ternarylogic_epi64(t0, k0, P512_LOAD_CHUNK(block[b + 0].word + r), m0, 0xf4);
                        t1 = _mm512_mask_ternarylogic_epi64(t1, k1, P512_LOAD_CHUNK(block[b + 1].word + r), m1, 0xf4);
                        t2 = _mm512_mask_ternarylogic_epi64(t2, k2, P512_LOAD_CHUNK(block[b + 2].word + r), m2, 0xf4);
                        t3 = _mm512_mask_ternarylogic_epi64(t3, k3, P512_LOAD_CHUNK(block[b + 3].word + r), m3, 0xf4);
                        m0 = _mm512_slli_epi64(m0, 4);
                        m1 = _mm512_slli_epi64(m1, 4);
                        m2 = _mm512_slli_epi64(m2, 4);
                        m3 = _mm512_slli_epi64(m3, 4);
                    }
                } else {
                    for (int b = 0; b < VECTORS_PER_WORD; b += 4) {
                        __mmask8 k0 = (__mmask8)(0u - ((a >> (b + 0)) & 1u)) & valid;
                        __mmask8 k1 = (__mmask8)(0u - ((a >> (b + 1)) & 1u)) & valid;
                        __mmask8 k2 = (__mmask8)(0u - ((a >> (b + 2)) & 1u)) & valid;
                        __mmask8 k3 = (__mmask8)(0u - ((a >> (b + 3)) & 1u)) & valid;
                        t0 = _mm512_mask_or_epi64(t0, k0, t0, P512_LOAD_CHUNK(block[b + 0].word + r));
                        t1 = _mm512_mask_or_epi64(t1, k1, t1, P512_LOAD_CHUNK(block[b + 1].word + r));
                        t2 = _mm512_mask_or_epi64(t2, k2, t2, P512_LOAD_CHUNK(block[b + 2].word + r));
                        t3 = _mm512_mask_or_epi64(t3, k3, t3, P512_LOAD_CHUNK(block[b + 3].word + r));
                    }
                }
                acc0 = _mm512_or_si512(acc0, _mm512_or_si512(
                    _mm512_or_si512(t0, t1), _mm512_or_si512(t2, t3)));
            } else {
                while (a) {
                    int b0 = __builtin_ctzll(a);
                    a &= a - 1;
                    __m512i v0 = P512_LOAD_CHUNK(block[b0].word + r);
                    if (diag_here)
                        acc0 = _mm512_ternarylogic_epi64(acc0, v0, _mm512_sll_epi64(hot, _mm_cvtsi64_si128(b0)), 0xf4);
                    else
                        acc0 = _mm512_or_si512(acc0, v0);
                    if (!a)
                        break;
                    int b1 = __builtin_ctzll(a);
                    a &= a - 1;
                    __m512i v1 = P512_LOAD_CHUNK(block[b1].word + r);
                    if (diag_here)
                        acc1 = _mm512_ternarylogic_epi64(acc1, v1, _mm512_sll_epi64(hot, _mm_cvtsi64_si128(b1)), 0xf4);
                    else
                        acc1 = _mm512_or_si512(acc1, v1);
                }
            }
        }
        __m512i res = _mm512_or_si512(acc0, acc1);
        if (n == 8)
            _mm512_storeu_si512(out + r, res);
        else
            _mm512_mask_storeu_epi64(out + r, valid, res);
    }
#undef P512_LOAD_CHUNK
#endif
}

PEEL512_TARGET __attribute__((noinline, unused))
static void peel_pass_avx512(uint64_t *restrict out,
                             const Vector *restrict vecs,
                             const uint64_t *restrict selected,
                             int mask_diagonal)
{
    if (mask_diagonal)
        peel_pass_avx512_impl(out, vecs, selected, 1);
    else
        peel_pass_avx512_impl(out, vecs, selected, 0);
}

/* Seeded synchronous AVX-512 peel with exact fixedpoint termination. */
PEEL512_TARGET __attribute__((noinline, unused))
static void compute_live_set_avx512_from(uint64_t *restrict out,
                                         const Vector *restrict vecs,
                                         const uint64_t *restrict initial,
                                         int passes,
                                         int mask_diagonal)
{
    uint64_t active[ACTIVE_WORDS], next[ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++)
        active[w] = initial[w];
    if (mask_diagonal) {
        for (int p = 0; p < passes; p++) {
            peel_pass_avx512_impl(next, vecs, active, 1);
            uint64_t changed = 0;
            for (int w = 0; w < ACTIVE_WORDS; w++) {
                next[w] &= active[w];
                changed |= next[w] ^ active[w];
                active[w] = next[w];
            }
            if (!changed)
                break;
        }
    } else {
        for (int p = 0; p < passes; p++) {
            peel_pass_avx512_impl(next, vecs, active, 0);
            uint64_t changed = 0;
            for (int w = 0; w < ACTIVE_WORDS; w++) {
                next[w] &= active[w];
                changed |= next[w] ^ active[w];
                active[w] = next[w];
            }
            if (!changed)
                break;
        }
    }
    for (int w = 0; w < ACTIVE_WORDS; w++)
        out[w] = active[w];
}

PEEL512_TARGET __attribute__((noinline, unused))
static void compute_live_set_avx512(Vector *restrict out,
                                    const Vector *restrict vecs,
                                    int passes,
                                    int mask_diagonal)
{
    uint64_t initial[ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++)
        initial[w] = UINT64_MAX;
    for (int w = ACTIVE_WORDS; w < ROW_WORDS; w++)
        out->word[w] = 0;
    compute_live_set_avx512_from(out->word, vecs, initial, passes, mask_diagonal);
}

static inline int popcount_words(const uint64_t *w, int n)
{
    int c = 0;
    for (int i = 0; i < n; i++)
        c += __builtin_popcountll(w[i]);
    return c;
}

static inline int words_equal(const uint64_t *a, const uint64_t *b, int n)
{
    for (int i = 0; i < n; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

static inline void copy_words(uint64_t *dst, const uint64_t *src, int n)
{
    for (int i = 0; i < n; i++)
        dst[i] = src[i];
}

/* random reference graph: object i references SET_BITS lower objects */
static inline void build_graph(Vector *vectors)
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
static inline void mark_root_rows(Vector *vectors)
{
    int root = NUM_BITS - 1;
    int w    = root >> 6;
    int b    = root & 63;
    uint64_t mask = 1ULL << b;
    for (int i = 0; i < NUM_BITS; i++)
        vectors[i].word[w] |= mask;
}

#endif /* PEEL_H */
