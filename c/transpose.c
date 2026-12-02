/* transpose.c
 *
 * Points-to -> pointed-by bit-matrix transpose: compares single-column and
 * full-matrix kernels (AVX2 movemask, BMI2 PEXT, blocked 8x8 SWAR, full
 * AVX2 streaming, and AVX-512 GFNI + VBMI + scatter).
 */
#include "config.h"
#include "points_to.h"
#include <string.h>

#define N NUM_BITS
#define W ACTIVE_WORDS

static inline int avx512_available(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
}

static inline int gfni_available(void)
{
    __builtin_cpu_init();
    return __builtin_cpu_supports("gfni") &&
           __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi");
}

/* ------------------------------------------------------------------ */
/*  Single column kernels                                              */
/* ------------------------------------------------------------------ */
__attribute__((target("avx2"), noinline))
static void column_movemask(RefSet *restrict refs, int target)
{
    int tw   = target >> 6;
    int tbit = target & 63;
    const uint64_t *col = pt[tw];
    __m256i vshift = _mm256_set1_epi64x(63 - tbit);

    for (int w = 0; w < W; w++) {
        uint64_t word = 0;
        const uint64_t *src = &col[w * 64];
        for (int k = 0; k < 8; k++) {
            __m256i a = _mm256_loadu_si256((const __m256i *)(src + k * 8 + 0));
            __m256i b = _mm256_loadu_si256((const __m256i *)(src + k * 8 + 4));
            a = _mm256_sllv_epi64(a, vshift);
            b = _mm256_sllv_epi64(b, vshift);
            int ma = _mm256_movemask_pd(_mm256_castsi256_pd(a));
            int mb = _mm256_movemask_pd(_mm256_castsi256_pd(b));
            word |= (uint64_t)(unsigned)ma << (k * 8 + 0);
            word |= (uint64_t)(unsigned)mb << (k * 8 + 4);
        }
        refs[target][w] = word;
    }
}

__attribute__((target("bmi2"), noinline))
static void column_pext(RefSet *restrict refs, int target)
{
    int jw = target >> 6;
    int jb = (target & 63) >> 3;
    int jm = target & 7;
    uint64_t mask = 0x0101010101010101ULL << jm;

    for (int R = 0; R < N; R += 8) {
        const uint64_t *plane = pt[jw] + R;
        uint64_t A = 0;
        for (int k = 0; k < 8; k++)
            A |= (uint64_t)((const uint8_t *)&plane[k])[jb] << (k * 8);
        uint64_t d = _pext_u64(A, mask);
        ((uint8_t *)&refs[target][R >> 6])[(R & 63) >> 3] = (uint8_t)d;
    }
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

__attribute__((noinline))
static void column_swar(RefSet *restrict refs, int target)
{
    int jw = target >> 6;
    int jb = (target & 63) >> 3;
    int tm = (target & 7) * 8;
    for (int R = 0; R < N; R += 8) {
        const uint64_t *plane = pt[jw] + R;
        uint64_t A = 0;
        for (int k = 0; k < 8; k++)
            A |= (uint64_t)((const uint8_t *)&plane[k])[jb] << (k * 8);
        uint64_t At = transpose8x8(A);
        ((uint8_t *)&refs[target][R >> 6])[(R & 63) >> 3] =
            (uint8_t)((At >> tm) & 0xFF);
    }
}

__attribute__((target("avx512f"), noinline))
static void column_avx512(RefSet *restrict refs, int target)
{
    const uint64_t *col = pt[target >> 6];
    const __m512i vbit = _mm512_set1_epi64((long long)(1ULL << (target & 63)));
    for (int w = 0; w < W; w++) {
        const uint64_t *src = &col[w * 64];
        uint64_t word = 0;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src +  0), vbit) <<  0;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src +  8), vbit) <<  8;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src + 16), vbit) << 16;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src + 24), vbit) << 24;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src + 32), vbit) << 32;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src + 40), vbit) << 40;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src + 48), vbit) << 48;
        word |= (uint64_t)_mm512_test_epi64_mask(_mm512_loadu_si512(src + 56), vbit) << 56;
        refs[target][w] = word;
    }
}

/* ------------------------------------------------------------------ */
/*  Full transpose kernels                                             */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void full_movemask(RefSet *restrict refs)
{
    for (int target = 0; target < N; target++)
        column_movemask(refs, target);
}

__attribute__((noinline))
static void full_swar(RefSet *restrict refs)
{
    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6;
        int rb = (R & 63) >> 3;
        for (int cw = 0; cw < W; cw++) {
            const uint64_t *plane = pt[cw] + R;
            for (int cb = 0; cb < 8; cb++) {
                int C = cw * 64 + cb * 8;
                uint64_t A = 0;
                for (int k = 0; k < 8; k++)
                    A |= (uint64_t)((const uint8_t *)&plane[k])[cb] << (k * 8);
                uint64_t At = transpose8x8(A);
                for (int m = 0; m < 8; m++)
                    ((uint8_t *)&refs[C + m][rw])[rb] =
                        (uint8_t)((At >> (m * 8)) & 0xFF);
            }
        }
    }
}

__attribute__((target("bmi2"), noinline))
static void full_pext(RefSet *restrict refs)
{
    for (int R = 0; R < N; R += 8) {
        int rw = R >> 6;
        int rb = (R & 63) >> 3;
        for (int cw = 0; cw < W; cw++) {
            const uint64_t *plane = pt[cw] + R;
            uint64_t wrd[8];
            for (int k = 0; k < 8; k++)
                wrd[k] = plane[k];
            for (int cb = 0; cb < 8; cb++) {
                int C = cw * 64 + cb * 8;
                uint64_t A = 0;
                for (int k = 0; k < 8; k++)
                    A |= (uint64_t)((const uint8_t *)&wrd[k])[cb] << (k * 8);
                for (int m = 0; m < 8; m++) {
                    uint64_t d = _pext_u64(A, 0x0101010101010101ULL << m);
                    ((uint8_t *)&refs[C + m][rw])[rb] = (uint8_t)d;
                }
            }
        }
    }
}

/* Full streaming AVX2 transpose visiting every (cw, rw) 64x64 tile pair. */
__attribute__((target("avx2"), noinline))
static void full_stream_avx2(RefSet *restrict refs)
{
    for (int cw = 0; cw < W; cw++) {
        for (int rw = 0; rw < W; rw++) {
            const uint64_t *src = &pt[cw][64 * rw];
            for (int c = 0; c < 64; c++) {
                __m256i vs = _mm256_set1_epi64x(63 - c);
                uint64_t q = 0;
                for (int k = 0; k < 64; k += 4) {
                    __m256i a = _mm256_loadu_si256((const __m256i *)(src + k));
                    a = _mm256_sllv_epi64(a, vs);
                    q |= (uint64_t)(unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(a)) << k;
                }
                refs[64 * cw + c][rw] = q;
            }
        }
    }
}

/* Full 64x64 tile transpose via GFNI affine + AVX-512 VBMI.
 * Avoids microcoded vpscatterqq by staging up to 8 row-word tiles in a 4 KB
 * L1-resident scratch buffer and writing full-width contiguous 512-bit stores. */
__attribute__((target("gfni,avx512f,avx512bw,avx512vbmi"), noinline))
static void full_gfni(RefSet *restrict refs)
{
    static const unsigned char packing[64] = {
        56,48,40,32,24,16,8,0, 57,49,41,33,25,17,9,1,
        58,50,42,34,26,18,10,2, 59,51,43,35,27,19,11,3,
        60,52,44,36,28,20,12,4, 61,53,45,37,29,21,13,5,
        62,54,46,38,30,22,14,6, 63,55,47,39,31,23,15,7
    };
    static const int col_off[8] = { 0, 1, 16, 17, 32, 33, 48, 49 };
    const __m512i index = _mm512_loadu_si512(packing);
    const __m512i basis = _mm512_set1_epi64(0x8040201008040201ULL);
    _Alignas(64) uint64_t tile[8][64];

    for (int cw = 0; cw < W; ++cw) {
        for (int rw0 = 0; rw0 < W; rw0 += 8) {
            int nw = W - rw0 < 8 ? W - rw0 : 8;
            for (int r = 0; r < nw; ++r) {
                int rw = rw0 + r;
                __m512i a0 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 0])), 0);
                __m512i a1 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 8])), 0);
                __m512i a2 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 16])), 0);
                __m512i a3 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 24])), 0);
                __m512i a4 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 32])), 0);
                __m512i a5 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 40])), 0);
                __m512i a6 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 48])), 0);
                __m512i a7 = _mm512_gf2p8affine_epi64_epi8(basis, _mm512_permutexvar_epi8(index, _mm512_loadu_si512(&pt[cw][rw * 64 + 56])), 0);

                __m512i t0 = _mm512_unpacklo_epi8(a0, a1), t1 = _mm512_unpackhi_epi8(a0, a1);
                __m512i t2 = _mm512_unpacklo_epi8(a2, a3), t3 = _mm512_unpackhi_epi8(a2, a3);
                __m512i t4 = _mm512_unpacklo_epi8(a4, a5), t5 = _mm512_unpackhi_epi8(a4, a5);
                __m512i t6 = _mm512_unpacklo_epi8(a6, a7), t7 = _mm512_unpackhi_epi8(a6, a7);

                __m512i u0 = _mm512_unpacklo_epi16(t0, t2), u1 = _mm512_unpackhi_epi16(t0, t2);
                __m512i u2 = _mm512_unpacklo_epi16(t1, t3), u3 = _mm512_unpackhi_epi16(t1, t3);
                __m512i u4 = _mm512_unpacklo_epi16(t4, t6), u5 = _mm512_unpackhi_epi16(t4, t6);
                __m512i u6 = _mm512_unpacklo_epi16(t5, t7), u7 = _mm512_unpackhi_epi16(t5, t7);

                _mm512_store_si512(&tile[r][ 0], _mm512_unpacklo_epi32(u0, u4));
                _mm512_store_si512(&tile[r][ 8], _mm512_unpackhi_epi32(u0, u4));
                _mm512_store_si512(&tile[r][16], _mm512_unpacklo_epi32(u1, u5));
                _mm512_store_si512(&tile[r][24], _mm512_unpackhi_epi32(u1, u5));
                _mm512_store_si512(&tile[r][32], _mm512_unpacklo_epi32(u2, u6));
                _mm512_store_si512(&tile[r][40], _mm512_unpackhi_epi32(u2, u6));
                _mm512_store_si512(&tile[r][48], _mm512_unpacklo_epi32(u3, u7));
                _mm512_store_si512(&tile[r][56], _mm512_unpackhi_epi32(u3, u7));
            }
#if W == 4
            (void)col_off;
            for (int k = 0; k < 8; ++k) {
                __m512i a0 = _mm512_load_si512(&tile[0][k * 8]);
                __m512i a1 = _mm512_load_si512(&tile[1][k * 8]);
                __m512i a2 = _mm512_load_si512(&tile[2][k * 8]);
                __m512i a3 = _mm512_load_si512(&tile[3][k * 8]);
                __m512i b0 = _mm512_unpacklo_epi64(a0, a1), b1 = _mm512_unpackhi_epi64(a0, a1);
                __m512i b2 = _mm512_unpacklo_epi64(a2, a3), b3 = _mm512_unpackhi_epi64(a2, a3);
                __m512i c0 = _mm512_shuffle_i64x2(b0, b2, 0x88);
                __m512i c1 = _mm512_shuffle_i64x2(b1, b3, 0x88);
                __m512i c2 = _mm512_shuffle_i64x2(b0, b2, 0xdd);
                __m512i c3 = _mm512_shuffle_i64x2(b1, b3, 0xdd);
                _mm512_storeu_si512(&refs[cw * 64 + 2 * k +  0][0], _mm512_shuffle_i64x2(c0, c1, 0x88));
                _mm512_storeu_si512(&refs[cw * 64 + 2 * k + 32][0], _mm512_shuffle_i64x2(c0, c1, 0xdd));
                _mm512_storeu_si512(&refs[cw * 64 + 2 * k + 16][0], _mm512_shuffle_i64x2(c2, c3, 0x88));
                _mm512_storeu_si512(&refs[cw * 64 + 2 * k + 48][0], _mm512_shuffle_i64x2(c2, c3, 0xdd));
            }
#else
            __mmask8 smask = (__mmask8)((1u << nw) - 1);
            for (int k = 0; k < 8; ++k) {
                __m512i a[8], b[8], c[8], out[8];
                for (int r = 0; r < 8; ++r)
                    a[r] = r < nw ? _mm512_load_si512(&tile[r][k * 8]) : _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    b[2 * j]     = _mm512_unpacklo_epi64(a[2 * j], a[2 * j + 1]);
                    b[2 * j + 1] = _mm512_unpackhi_epi64(a[2 * j], a[2 * j + 1]);
                }
                for (int j = 0; j < 2; ++j) {
                    c[4 * j + 0] = _mm512_shuffle_i64x2(b[4 * j],     b[4 * j + 2], 0x88);
                    c[4 * j + 1] = _mm512_shuffle_i64x2(b[4 * j + 1], b[4 * j + 3], 0x88);
                    c[4 * j + 2] = _mm512_shuffle_i64x2(b[4 * j],     b[4 * j + 2], 0xdd);
                    c[4 * j + 3] = _mm512_shuffle_i64x2(b[4 * j + 1], b[4 * j + 3], 0xdd);
                }
                for (int j = 0; j < 4; ++j) {
                    out[j]     = _mm512_shuffle_i64x2(c[j], c[j + 4], 0x88);
                    out[j + 4] = _mm512_shuffle_i64x2(c[j], c[j + 4], 0xdd);
                }
                if (nw == 8) {
                    for (int lane = 0; lane < 8; ++lane)
                        _mm512_storeu_si512(&refs[cw * 64 + 2 * k + col_off[lane]][rw0], out[lane]);
                } else {
                    for (int lane = 0; lane < 8; ++lane)
                        _mm512_mask_storeu_epi64(&refs[cw * 64 + 2 * k + col_off[lane]][rw0], smask, out[lane]);
                }
            }
#endif
        }
    }
}

/* ------------------------------------------------------------------ */
/*  Verification                                                       */
/* ------------------------------------------------------------------ */
static int verify_pointed_by(const RefSet *refs)
{
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            int has_pt = (pt[j >> 6][i] >> (j & 63)) & 1;
            int has_pb = (refs[j][i >> 6] >> (i & 63)) & 1;
            if (has_pt != has_pb)
                return 0;
        }
    return 1;
}

typedef void (*full_fn)(RefSet *);

static double bench_full(const char *label, full_fn fn, RefSet *refs, int runs, int *ok_out)
{
    /* Poison output first so incomplete tile coverage cannot false-PASS. */
    memset(refs, 0xa5, sizeof(RefSet) * N);
    fn(refs);
    int ok = verify_pointed_by(refs);
    *ok_out = ok;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < runs; run++) {
        fn(refs);
        asm volatile("" : : "m"(refs) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns = (sec / runs) * 1e9;
    printf("%-16s %10.3f %12.1f %12.1f %8s\n",
           label, sec, runs / sec, ns, ok ? "PASS" : "FAIL");
    return ns;
}

#define BENCH_COL(label, body)                                          \
    do {                                                                \
        clock_gettime(CLOCK_MONOTONIC, &t0);                            \
        for (int run = 0; run < (RUNS); run++) {                        \
            body;                                                       \
            asm volatile("" : : "m"(refs) : "memory");                  \
        }                                                               \
        clock_gettime(CLOCK_MONOTONIC, &t1);                            \
        sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;\
        printf("%-16s %10.3f %12.0f %12.1f\n",                          \
               label, sec, RUNS / sec, (sec / RUNS) * 1e9);             \
    } while (0)

int main(int argc, char **argv)
{
    int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
    if (argc > 1 && !verify_only) {
        fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
        return 2;
    }

    srand(1);
    _Alignas(64) static RefSet refs[NUM_BITS];
    build_points_to_matrix();

    int have_avx512 = avx512_available();
    int have_gfni = gfni_available();
    if (verify_only) {
        full_fn fns[] = { full_movemask, full_pext, full_swar, full_stream_avx2 };
        const char *names[] = { "movemask", "pext", "swar", "stream_avx2" };
        for (size_t k = 0; k < sizeof fns / sizeof fns[0]; k++) {
            memset(refs, 0xa5, sizeof refs);
            fns[k](refs);
            if (!verify_pointed_by(refs)) {
                fprintf(stderr, "FAIL %s\n", names[k]);
                return 1;
            }
        }
        typedef void (*col_fn)(RefSet *, int);
        col_fn cfns[] = { column_pext, column_swar };
        const char *cnames[] = { "column_pext", "column_swar" };
        for (size_t k = 0; k < sizeof cfns / sizeof cfns[0]; k++) {
            memset(refs, 0xa5, sizeof refs);
            for (int target = 0; target < N; target++)
                cfns[k](refs, target);
            if (!verify_pointed_by(refs)) {
                fprintf(stderr, "FAIL %s\n", cnames[k]);
                return 1;
            }
        }
        if (have_avx512) {
            memset(refs, 0xa5, sizeof refs);
            for (int target = 0; target < N; target++)
                column_avx512(refs, target);
            if (!verify_pointed_by(refs)) {
                fprintf(stderr, "FAIL column_avx512\n");
                return 1;
            }
        }
        if (have_gfni) {
            memset(refs, 0xa5, sizeof refs);
            full_gfni(refs);
            if (!verify_pointed_by(refs)) {
                fprintf(stderr, "FAIL gfni\n");
                return 1;
            }
        }
        printf("transpose %dx%d verify PASS (avx2/swar/pext=PASS col512=%s gfni=%s)\n",
               N, N, have_avx512 ? "PASS" : "SKIP", have_gfni ? "PASS" : "SKIP");
        return 0;
    }

    int target = N / 2;
    struct timespec t0, t1;
    double sec;

    printf("transpose : points-to -> pointed-by (%dx%d)\n\n", N, N);
    printf("%-16s %10s %12s %12s\n", "phase", "time(s)", "runs/sec", "ns/run");
    printf("------------   ----------   -----------   ----------\n");

    for (int run = 0; run < 1000; run++)
        column_movemask(refs, target);

    BENCH_COL("column movemask", column_movemask(refs, target));
    BENCH_COL("column pext",     column_pext(refs, target));
    BENCH_COL("column swar",     column_swar(refs, target));
    if (have_avx512)
        BENCH_COL("column avx512", column_avx512(refs, target));
    else
        printf("%-16s SKIP (requires AVX512F)\n", "column avx512");
    printf("\n");

    int full_runs = RUNS / N + 1;
    int ok_mm, ok_px, ok_sw, ok_st, ok_gf = 1;
    double mm_full = bench_full("full movemask", full_movemask,    refs, full_runs, &ok_mm);
    double px_full = bench_full("full pext",     full_pext,        refs, full_runs, &ok_px);
    double sw_full = bench_full("full swar",     full_swar,        refs, full_runs, &ok_sw);
    double st_full = bench_full("full stream",   full_stream_avx2, refs, full_runs, &ok_st);
    double gf_full = 0.0;
    if (have_gfni)
        gf_full = bench_full("full gfni", full_gfni, refs, full_runs, &ok_gf);
    else
        printf("%-16s SKIP (requires GFNI+AVX512F/BW/VBMI)\n", "full gfni");

    double matrix_kb = (double)(N * W * sizeof(uint64_t)) / 1024.0;
    printf("\nmatrix size    : %.1f KB\n", matrix_kb);
    printf("full transpose : movemask %.1f ns | pext %.1f ns | swar %.1f ns | stream %.1f ns",
           mm_full, px_full, sw_full, st_full);
    if (have_gfni)
        printf(" | gfni %.1f ns", gf_full);
    printf("\n");
    print_bits(refs[target], N);

    return (ok_mm && ok_px && ok_sw && ok_st && ok_gf) ? 0 : 1;
}
