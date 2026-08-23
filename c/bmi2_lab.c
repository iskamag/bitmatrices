/* bmi2_lab.c
 *
 * Where can BMI2 help the row/column-major bitmatrix kernels?
 * Everything is benchmarked side by side and verified against a scalar
 * reference.  Storage layouts:
 *
 *   pt_wm[w][i]  word-major : word w of row i at pt_wm[w][i]
 *   pt_rm[i][w]  row-major  : word w of row i at pt_rm[i][w]
 *
 * Kernels:
 *   single pointed-by column extraction:
 *     col_movemask_wm  AVX2 sllv+movemask over contiguous plane (translate.c)
 *     col_avx2_rm      AVX2 unpack/permute cross-lane (translate_rowmajor.c)
 *     col_pext_wm      byte-gather + 1 PEXT / 8 rows (BMI2 candidate)
 *     col_pext_rm      same, strided row-major reads
 *     col_swar_wm      byte-gather + SWAR 8x8 transpose
 *     col_swar_rm      same, strided row-major reads
 *
 *   full transpose:
 *     full_movemask    N column passes (baseline)
 *     full_pext        blocked, 1 PEXT / 8x8 block
 *     full_swar        blocked SWAR, as in translate_bmi2.c
 *     full_swar_hoist  blocked SWAR, row words hoisted out of the byte loop
 *                      (the byte-scatter stores may force reloads otherwise)
 *     full_blockmask   NEW: blocked movemask -- each source word read once,
 *                      8x (sllv + movemask) emit one dest byte per target
 *
 * Build: make c
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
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
#ifndef RUNS_COL
#define RUNS_COL    3000000
#endif
#ifndef RUNS_FULL
#define RUNS_FULL   20000
#endif

#define N            NUM_VECTORS
#define ACTIVE_WORDS ((NUM_VECTORS + 63) / 64)
#define VEC_WORDS    ((BITS + 63) / 64)
#define W            ACTIVE_WORDS

#if (NUM_VECTORS != BITS)
#error "bmi2_lab expects a square matrix"
#endif

typedef uint64_t RefSet[W];
typedef uint64_t Matrix[N][W];

static uint64_t pt_wm[VEC_WORDS][NUM_VECTORS] __attribute__((aligned(32)));
static uint64_t pt_rm[NUM_VECTORS][VEC_WORDS] __attribute__((aligned(32)));
static Matrix refs;
static Matrix ref_gold;

static void build_matrix(void)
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
            pt_wm[w][i] |= (1ULL << b);
            set++;
        }
    }
    int root = N - 1;
    int w    = root >> 6;
    int b    = root & 63;
    for (int i = 0; i < N; i++)
        pt_wm[w][i] |= (1ULL << b);

    for (int i = 0; i < N; i++)
        for (int j = 0; j < VEC_WORDS; j++)
            pt_rm[i][j] = pt_wm[j][i];
}

static void gold_transpose(void)
{
    memset(ref_gold, 0, sizeof(ref_gold));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            if ((pt_wm[j >> 6][i] >> (j & 63)) & 1)
                ref_gold[j][i >> 6] |= 1ULL << (i & 63);
}

static int verify(const Matrix *r)
{
    return memcmp(r, ref_gold, sizeof(ref_gold)) == 0;
}

/* ---------------- single column ---------------- */

static void col_movemask_wm(Matrix *restrict out, int target)
{
    int tw = target >> 6, tb = target & 63;
    const uint64_t *col = pt_wm[tw];
    __m256i vshift = _mm256_set1_epi64x(63 - tb);
    for (int w = 0; w < W; w++) {
        uint64_t word = 0;
        const uint64_t *src = &col[w * 64];
        for (int k = 0; k < 8; k++) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(src + k * 8));
            __m256i b = _mm256_loadu_si256((const __m256i *)(src + k * 8 + 4));
            a = _mm256_sllv_epi64(a, vshift);
            b = _mm256_sllv_epi64(b, vshift);
            word |= (uint64_t)_mm256_movemask_pd((__m256d)a) << (k * 8);
            word |= (uint64_t)_mm256_movemask_pd((__m256d)b) << (k * 8 + 4);
        }
        (*out)[target][w] = word;
    }
}

static inline __m256i pick_word_4rows(__m256i r0, __m256i r1,
                                      __m256i r2, __m256i r3, int tw)
{
    __m256i t0, t1;
    switch (tw) {
    case 0:
        t0 = _mm256_unpacklo_epi64(r0, r1);
        t1 = _mm256_unpacklo_epi64(r2, r3);
        return _mm256_permute2x128_si256(t0, t1, 0x20);
    case 1:
        t0 = _mm256_unpackhi_epi64(r0, r1);
        t1 = _mm256_unpackhi_epi64(r2, r3);
        return _mm256_permute2x128_si256(t0, t1, 0x20);
    case 2:
        t0 = _mm256_unpacklo_epi64(r0, r1);
        t1 = _mm256_unpacklo_epi64(r2, r3);
        return _mm256_permute2x128_si256(t0, t1, 0x31);
    default:
        t0 = _mm256_unpackhi_epi64(r0, r1);
        t1 = _mm256_unpackhi_epi64(r2, r3);
        return _mm256_permute2x128_si256(t0, t1, 0x31);
    }
}

static void col_avx2_rm(Matrix *restrict out, int target)
{
    int tw = target >> 6, tb = target & 63;
    __m256i vshift = _mm256_set1_epi64x(63 - tb);
    for (int w = 0; w < W; w++) {
        uint64_t word = 0;
        const uint64_t *base = &pt_rm[w * 64][0];
        for (int g = 0; g < 16; g++) {
            const uint64_t *p = base + g * 4 * VEC_WORDS;
            __m256i r0 = _mm256_loadu_si256((const __m256i *)(p + 0 * VEC_WORDS));
            __m256i r1 = _mm256_loadu_si256((const __m256i *)(p + 1 * VEC_WORDS));
            __m256i r2 = _mm256_loadu_si256((const __m256i *)(p + 2 * VEC_WORDS));
            __m256i r3 = _mm256_loadu_si256((const __m256i *)(p + 3 * VEC_WORDS));
            __m256i g4 = pick_word_4rows(r0, r1, r2, r3, tw);
            g4 = _mm256_sllv_epi64(g4, vshift);
            word |= (uint64_t)_mm256_movemask_pd((__m256d)g4) << (g * 4);
        }
        (*out)[target][w] = word;
    }
}

static inline uint64_t gather_bytes(const uint64_t *plane, int jb, int strided)
{
    uint64_t a = 0;
    for (int k = 0; k < 8; k++) {
        const uint64_t *p = strided ? plane + k * VEC_WORDS : plane + k;
        a |= (uint64_t)((const uint8_t *)p)[jb] << (k * 8);
    }
    return a;
}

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

static void col_pext_wm(Matrix *restrict out, int target)
{
    memset((*out)[target], 0, sizeof(RefSet));
    int jw = target >> 6, jb = (target & 63) >> 3, jm = target & 7;
    uint64_t mask = 0x0101010101010101ULL << jm;
    for (int R = 0; R < N; R += 8) {
        uint64_t d = _pext_u64(gather_bytes(pt_wm[jw] + R, jb, 0), mask);
        ((uint8_t *)&(*out)[target][R >> 6])[(R & 63) >> 3] = (uint8_t)d;
    }
}

static void col_pext_rm(Matrix *restrict out, int target)
{
    memset((*out)[target], 0, sizeof(RefSet));
    int jw = target >> 6, jb = (target & 63) >> 3, jm = target & 7;
    uint64_t mask = 0x0101010101010101ULL << jm;
    for (int R = 0; R < N; R += 8) {
        uint64_t d = _pext_u64(gather_bytes(&pt_rm[R][jw], jb, 1), mask);
        ((uint8_t *)&(*out)[target][R >> 6])[(R & 63) >> 3] = (uint8_t)d;
    }
}

static void col_swar_impl(Matrix *restrict out, int target, int strided)
{
    memset((*out)[target], 0, sizeof(RefSet));
    int jw = target >> 6, jb = (target & 63) >> 3, tm = (target & 7) * 8;
    for (int R = 0; R < N; R += 8) {
        const uint64_t *p = strided ? &pt_rm[R][jw] : pt_wm[jw] + R;
        uint64_t At = transpose8x8(gather_bytes(p, jb, strided));
        ((uint8_t *)&(*out)[target][R >> 6])[(R & 63) >> 3] =
            (uint8_t)((At >> tm) & 0xFF);
    }
}

static void col_swar_wm(Matrix *restrict out, int target)
{
    col_swar_impl(out, target, 0);
}

static void col_swar_rm(Matrix *restrict out, int target)
{
    col_swar_impl(out, target, 1);
}

/* ---------------- full transpose ---------------- */

static void full_movemask(Matrix *restrict out)
{
    for (int t = 0; t < N; t++)
        col_movemask_wm(out, t);
}

static void full_pext(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6, rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            const uint64_t *plane = pt_wm[cw] + R;
            uint64_t wrd[8];
            for (int k = 0; k < 8; k++)
                wrd[k] = plane[k];
            for (int cb = 0; cb < 8; cb++) {
                uint64_t A = 0;
                for (int k = 0; k < 8; k++)
                    A |= (uint64_t)((const uint8_t *)&wrd[k])[cb] << (k * 8);
                for (int m = 0; m < 8; m++) {
                    uint64_t d = _pext_u64(A, 0x0101010101010101ULL << m);
                    ((uint8_t *)&(*out)[cw * 64 + cb * 8 + m][rw])[rb] = (uint8_t)d;
                }
            }
        }
    }
}

static void full_swar(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6, rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            const uint64_t *plane = pt_wm[cw] + R;
            for (int cb = 0; cb < 8; cb++) {
                uint64_t At = transpose8x8(gather_bytes(plane, cb, 0));
                for (int m = 0; m < 8; m++)
                    ((uint8_t *)&(*out)[cw * 64 + cb * 8 + m][rw])[rb] =
                        (uint8_t)((At >> (m * 8)) & 0xFF);
            }
        }
    }
}

static void full_swar_hoist(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6, rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            const uint64_t *plane = pt_wm[cw] + R;
            uint64_t wrd0 = plane[0], wrd1 = plane[1];
            uint64_t wrd2 = plane[2], wrd3 = plane[3];
            uint64_t wrd4 = plane[4], wrd5 = plane[5];
            uint64_t wrd6 = plane[6], wrd7 = plane[7];
            for (int cb = 0; cb < 8; cb++) {
                int sh = cb * 8;
                uint64_t A =
                    ((wrd0 >> sh) & 0xFF)        |
                    (((wrd1 >> sh) & 0xFF) << 8) |
                    (((wrd2 >> sh) & 0xFF) << 16)|
                    (((wrd3 >> sh) & 0xFF) << 24)|
                    (((wrd4 >> sh) & 0xFF) << 32)|
                    (((wrd5 >> sh) & 0xFF) << 40)|
                    (((wrd6 >> sh) & 0xFF) << 48)|
                    (((wrd7 >> sh) & 0xFF) << 56);
                uint64_t At = transpose8x8(A);
                for (int m = 0; m < 8; m++)
                    ((uint8_t *)&(*out)[cw * 64 + cb * 8 + m][rw])[rb] =
                        (uint8_t)((At >> (m * 8)) & 0xFF);
            }
        }
    }
}

/* blocked movemask: per 64-row x 64-target block every source word is read
 * once per target-byte group; one sllv + movemask emits 4 transposed bits */
static void full_blockmask(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    for (int cw = 0; cw < VEC_WORDS; cw++) {
        const uint64_t *plane = pt_wm[cw];
        for (int R = 0; R < N; R += 64) {
            const uint64_t *src = plane + R;
            int rw = R >> 6;
            for (int mh = 0; mh < 8; mh++) {
                uint64_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int g = 0; g < 16; g++) {
                    __m256i v = _mm256_loadu_si256(
                        (const __m256i *)(src + g * 4));
                    for (int j = 0; j < 8; j++) {
                        __m256i t = _mm256_sllv_epi64(
                            v, _mm256_set1_epi64x(63 - (mh * 8 + j)));
                        acc[j] |=
                            (uint64_t)_mm256_movemask_pd((__m256d)t) << (g * 4);
                    }
                }
                for (int j = 0; j < 8; j++)
                    (*out)[cw * 64 + mh * 8 + j][rw] = acc[j];
            }
        }
    }
}

/* blocked SWAR straight off ROW-major storage (strided row reads) */
static void full_swar_rm(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6, rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            for (int cb = 0; cb < 8; cb++) {
                const uint64_t *p = &pt_rm[R][cw];
                uint64_t At = transpose8x8(gather_bytes(p, cb, 1));
                for (int m = 0; m < 8; m++)
                    (*out)[cw * 64 + cb * 8 + m][rw] =
                        ((*out)[cw * 64 + cb * 8 + m][rw] & ~(0xFFULL << (rb * 8))) |
                        (uint64_t)((At >> (m * 8)) & 0xFF) << (rb * 8);
            }
        }
    }
}

/* pshufb byte-gather, natural order: per source-pair one 128-bit shuffle,
 * then two unpacks build A = q0 q1 | q2 q3 | q4 q5 | q6 q7 directly */
static void full_pshufb(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    __m128i ctrl[8];
    for (int k = 0; k < 8; k++) {
        uint8_t c[16];
        memset(c, 0x80, 16);
        c[0] = (uint8_t)k;
        c[1] = (uint8_t)(k + 8);
        ctrl[k] = _mm_loadu_si128((const __m128i *)c);
    }

    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6, rb = (R & 63) >> 3;
        for (int cw = 0; cw < VEC_WORDS; cw++) {
            const uint64_t *plane = pt_wm[cw] + R;
            __m128i v01 = _mm_loadu_si128((const __m128i *)(plane + 0));
            __m128i v23 = _mm_loadu_si128((const __m128i *)(plane + 2));
            __m128i v45 = _mm_loadu_si128((const __m128i *)(plane + 4));
            __m128i v67 = _mm_loadu_si128((const __m128i *)(plane + 6));
            for (int cb = 0; cb < 8; cb++) {
                __m128i a  = _mm_shuffle_epi8(v01, ctrl[cb]);   /* q0,q1   */
                __m128i b  = _mm_shuffle_epi8(v23, ctrl[cb]);   /* q2,q3   */
                __m128i e  = _mm_shuffle_epi8(v45, ctrl[cb]);   /* q4,q5   */
                __m128i f  = _mm_shuffle_epi8(v67, ctrl[cb]);   /* q6,q7   */
                __m128i ab = _mm_unpacklo_epi16(a, b);          /* q0..q3  */
                __m128i ef = _mm_unpacklo_epi16(e, f);          /* q4..q7  */
                uint64_t A = (uint64_t)_mm_cvtsi128_si64(ab) |
                             ((uint64_t)_mm_cvtsi128_si64(ef) << 32);
                uint64_t At = transpose8x8(A);
                for (int m = 0; m < 8; m++)
                    ((uint8_t *)&(*out)[cw * 64 + cb * 8 + m][rw])[rb] =
                        (uint8_t)((At >> (m * 8)) & 0xFF);
            }
        }
    }
}

/* SWAR with qword stores: accumulate the 8 sub-blocks of a 64-row group
 * in registers, one 64-bit store per destination row (vs 8 byte stores) */
static void full_swar_qw(Matrix *restrict out)
{
    memset(out, 0, sizeof(Matrix));
    for (int cw = 0; cw < VEC_WORDS; cw++) {
        const uint64_t *plane = pt_wm[cw];
        for (int RS = 0; RS < N; RS += 64) {
            int rw = RS >> 6;
            for (int cb = 0; cb < 8; cb++) {
                uint64_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int k = 0; k < 8; k++) {
                    const uint64_t *p = plane + RS + k * 8;
                    uint64_t A = 0;
                    for (int j = 0; j < 8; j++)
                        A |= (uint64_t)((const uint8_t *)&p[j])[cb] << (j * 8);
                    uint64_t At = transpose8x8(A);
                    for (int m = 0; m < 8; m++)
                        acc[m] |= ((At >> (m * 8)) & 0xFF) << (k * 8);
                }
                for (int m = 0; m < 8; m++)
                    (*out)[cw * 64 + cb * 8 + m][rw] = acc[m];
            }
        }
    }
}

/* ---------------- harness ---------------- */

static double bench(void (*fn)(void))
{
    struct timespec t0, t1;
    fn(); fn();
    clock_gettime(CLOCK_MONOTONIC, &t0);
    fn();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
}

#define BENCH_COL(label, fn)                                           \
    do {                                                               \
        int ok;                                                        \
        struct timespec t0, t1;                                        \
        fn(&refs, N / 2);                                              \
        ok = refs[N / 2][0] == ref_gold[N / 2][0];                     \
        clock_gettime(CLOCK_MONOTONIC, &t0);                           \
        for (int run = 0; run < RUNS_COL; run++)                       \
            fn(&refs, N / 2);                                          \
        clock_gettime(CLOCK_MONOTONIC, &t1);                           \
        double sec = (t1.tv_sec - t0.tv_sec) +                         \
                     (t1.tv_nsec - t0.tv_nsec) / 1e9;                  \
        printf("%-18s %10.1f %12s\n", label,                           \
               (sec / RUNS_COL) * 1e9, ok ? "PASS" : "FAIL");          \
    } while (0)

#define BENCH_FULL(label, fn)                                          \
    do {                                                               \
        struct timespec t0, t1;                                        \
        fn(&refs);                                                     \
        int ok = verify(&refs);                                        \
        clock_gettime(CLOCK_MONOTONIC, &t0);                           \
        for (int run = 0; run < RUNS_FULL; run++)                      \
            fn(&refs);                                                 \
        clock_gettime(CLOCK_MONOTONIC, &t1);                           \
        double sec = (t1.tv_sec - t0.tv_sec) +                         \
                     (t1.tv_nsec - t0.tv_nsec) / 1e9;                  \
        printf("%-18s %14.0f %10.1f %8s\n", label,                     \
               (sec / RUNS_FULL) * 1e9,                                \
               (double)(sec / RUNS_FULL) * 1e9 / N,                    \
               ok ? "PASS" : "FAIL");                                  \
    } while (0)

int main(void)
{
    srand(time(NULL));
    build_matrix();
    gold_transpose();

    printf("bmi2_lab : %dx%d points-to -> pointed-by\n", N, BITS);
    printf("\nsingle column:\n");
    printf("%-18s %10s %12s\n", "kernel", "ns/run", "verify");
    BENCH_COL("col_movemask_wm", col_movemask_wm);
    BENCH_COL("col_avx2_rm", col_avx2_rm);
    BENCH_COL("col_pext_wm", col_pext_wm);
    BENCH_COL("col_pext_rm", col_pext_rm);
    BENCH_COL("col_swar_wm", col_swar_wm);
    BENCH_COL("col_swar_rm", col_swar_rm);

    printf("\nfull transpose:\n");
    printf("%-18s %14s %10s %8s\n", "kernel", "ns/full", "ns/col", "verify");
    BENCH_FULL("full_movemask", full_movemask);
    BENCH_FULL("full_pext", full_pext);
    BENCH_FULL("full_swar", full_swar);
    BENCH_FULL("full_swar_hoist", full_swar_hoist);
    BENCH_FULL("full_swar_rm", full_swar_rm);
    BENCH_FULL("full_pshufb", full_pshufb);
    BENCH_FULL("full_swar_qw", full_swar_qw);
    BENCH_FULL("full_blockmask", full_blockmask);

    return 0;
}
