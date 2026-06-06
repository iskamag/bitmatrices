#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include <hip/hip_runtime.h>

#define NUM_VECTORS 256
#define WORDS       4
#define PASSES      5
#define SET_BITS    8

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s (%d)\n", \
                __FILE__, __LINE__, hipGetErrorString(err), err); \
        exit(1); \
    } \
} while (0)

static void build_graph(uint64_t *vectors, uint64_t *refs)
{
    ::memset(vectors, 0, sizeof(uint64_t) * NUM_VECTORS * WORDS);
    ::memset(refs,    0, sizeof(uint64_t) * NUM_VECTORS * WORDS);
    srand(42);
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1; if (range > 256) range = 256;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range, w = bit >> 6, b = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(vectors[i * WORDS + w] & mask)) {
                vectors[i * WORDS + w] |= mask;
                refs[bit * WORDS + (i >> 6)] |= (1ULL << (i & 63));
                set++;
            }
        }
    }
    int root = NUM_VECTORS - 1, rw = root >> 6, rb = root & 63;
    uint64_t rmask = 1ULL << rb;
    for (int i = 0; i < NUM_VECTORS; i++) {
        vectors[i * WORDS + rw] |= rmask;
        refs[root * WORDS + (i >> 6)] |= (1ULL << (i & 63));
    }
}

/* ------------------------------------------------------------------ */
/*  DPP-based OR reduction for wave32                                 */
/*  4 DPP row-shift steps, 1 ds_bpermute cross-row, 1 DPP broadcast   */
/* ------------------------------------------------------------------ */

template <unsigned Ctrl> __device__ __forceinline__ uint32_t dpp_or(uint32_t val)
{
    return val | __builtin_amdgcn_mov_dpp(val, Ctrl, 0xf, 0xf, false);
}

__device__ __forceinline__ uint32_t bpermute(uint32_t src_lane, uint32_t val)
{
    return __builtin_amdgcn_ds_bpermute(src_lane << 2, val);
}

__device__ __forceinline__ void wf_or_dpp(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    uint32_t &r4, uint32_t &r5, uint32_t &r6, uint32_t &r7)
{
    /* 4 DPP row-shift steps: each ORs with shifted value within 16-lane row */
    r0 = dpp_or<0x118>(r0); r1 = dpp_or<0x118>(r1);
    r2 = dpp_or<0x118>(r2); r3 = dpp_or<0x118>(r3);
    r4 = dpp_or<0x118>(r4); r5 = dpp_or<0x118>(r5);
    r6 = dpp_or<0x118>(r6); r7 = dpp_or<0x118>(r7);

    r0 = dpp_or<0x114>(r0); r1 = dpp_or<0x114>(r1);
    r2 = dpp_or<0x114>(r2); r3 = dpp_or<0x114>(r3);
    r4 = dpp_or<0x114>(r4); r5 = dpp_or<0x114>(r5);
    r6 = dpp_or<0x114>(r6); r7 = dpp_or<0x114>(r7);

    r0 = dpp_or<0x112>(r0); r1 = dpp_or<0x112>(r1);
    r2 = dpp_or<0x112>(r2); r3 = dpp_or<0x112>(r3);
    r4 = dpp_or<0x112>(r4); r5 = dpp_or<0x112>(r5);
    r6 = dpp_or<0x112>(r6); r7 = dpp_or<0x112>(r7);

    r0 = dpp_or<0x111>(r0); r1 = dpp_or<0x111>(r1);
    r2 = dpp_or<0x111>(r2); r3 = dpp_or<0x111>(r3);
    r4 = dpp_or<0x111>(r4); r5 = dpp_or<0x111>(r5);
    r6 = dpp_or<0x111>(r6); r7 = dpp_or<0x111>(r7);

    /* lane 15 and 31 do cross-row ds_bpermute */
    if (threadIdx.x == 15 || threadIdx.x == 31) {
        uint32_t peer = (threadIdx.x == 15) ? 31 : 15;
        r0 |= bpermute(peer, r0); r1 |= bpermute(peer, r1);
        r2 |= bpermute(peer, r2); r3 |= bpermute(peer, r3);
        r4 |= bpermute(peer, r4); r5 |= bpermute(peer, r5);
        r6 |= bpermute(peer, r6); r7 |= bpermute(peer, r7);
    }

    /* broadcast: all lanes ds_bpermute from their row's final lane (15 or 31) */
    /* On GFX10, DPP_ROW_BCAST15 is not available. Use ds_bpermute instead. */
    {
        uint32_t src = (threadIdx.x < 16) ? 15 : 31;
        r0 = r0 | bpermute(src, r0); r1 = r1 | bpermute(src, r1);
        /* Only need to broadcast the active mask, not all 8 values.
           But for simplicity, broadcast all 8. */
        r2 = r2 | bpermute(src, r2); r3 = r3 | bpermute(src, r3);
        /* Actually, we only need r0-r3 (active mask words). r4-r7 are
           intermediate accumulators that don't need broadcast. */
    }
}

/* ------------------------------------------------------------------ */
/*  Latency kernel                                                    */
/* ------------------------------------------------------------------ */

__global__ void __launch_bounds__(32, 16)
live_set_v_latency(
    const uint64_t * __restrict__ graph,
    uint64_t *results,
    int num_runs)
{
    __shared__ uint32_t lds[256 * 8]; /* 8 KB */

    int lane = threadIdx.x;

    /* cooperative load into LDS */
    for (int i = lane; i < 256 * 8; i += 32)
        lds[i] = ((const uint32_t *)graph)[i];

    uint64_t checksum = 0;

    for (int run = 0; run < num_runs; run++) {
        uint32_t a0l = ~0u, a0h = ~0u, a1l = ~0u, a1h = ~0u;
        uint32_t a2l = ~0u, a2h = ~0u, a3l = ~0u, a3h = ~0u;

        int base = lane << 3;

        /* pass 0: branchless */
        {
            uint32_t r0l = 0, r0h = 0, r1l = 0, r1h = 0;
            uint32_t r2l = 0, r2h = 0, r3l = 0, r3h = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int off = (base + i) << 3;
                r0l |= lds[off+0]; r0h |= lds[off+1];
                r1l |= lds[off+2]; r1h |= lds[off+3];
                r2l |= lds[off+4]; r2h |= lds[off+5];
                r3l |= lds[off+6]; r3h |= lds[off+7];
            }
            wf_or_dpp(r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h);
            a0l = r0l; a0h = r0h; a1l = r1l; a1h = r1h;
            a2l = r2l; a2h = r2h; a3l = r3l; a3h = r3h;
        }

        for (int p = 1; p < PASSES; p++) {
            uint32_t r0l = 0, r0h = 0, r1l = 0, r1h = 0;
            uint32_t r2l = 0, r2h = 0, r3l = 0, r3h = 0;

            int word = lane >> 3;
            uint32_t mlo = (word == 0) ? a0l : (word == 1) ? a1l :
                           (word == 2) ? a2l : a3l;
            uint32_t mhi = (word == 0) ? a0h : (word == 1) ? a1h :
                           (word == 2) ? a2h : a3h;
            uint64_t mask = ((uint64_t)mhi << 32) | mlo;
            uint64_t live = mask >> (base & 63);

            #pragma unroll
            for (int i = 0; i < 8; i++) {
                if (live & (1ULL << i)) {
                    int off = (base + i) << 3;
                    r0l |= lds[off+0]; r0h |= lds[off+1];
                    r1l |= lds[off+2]; r1h |= lds[off+3];
                    r2l |= lds[off+4]; r2h |= lds[off+5];
                    r3l |= lds[off+6]; r3h |= lds[off+7];
                }
            }
            wf_or_dpp(r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h);
            a0l &= r0l; a0h &= r0h; a1l &= r1l; a1h &= r1h;
            a2l &= r2l; a2h &= r2h; a3l &= r3l; a3h &= r3h;
        }

        if (lane == 0)
            checksum ^= (((uint64_t)a0h<<32)|a0l) ^ (((uint64_t)a1h<<32)|a1l) ^
                        (((uint64_t)a2h<<32)|a2l) ^ (((uint64_t)a3h<<32)|a3l) ^ (uint64_t)run;
    }

    if (lane == 0)
        results[0] = checksum;
}

__global__ void __launch_bounds__(32, 16)
live_set_h_latency(
    const uint64_t * __restrict__ graph,
    uint64_t *results,
    int num_runs)
{
    __shared__ uint32_t lds[256 * 8];

    int lane = threadIdx.x;

    for (int i = lane; i < 256 * 8; i += 32)
        lds[i] = ((const uint32_t *)graph)[i];

    uint64_t checksum = 0;

    for (int run = 0; run < num_runs; run++) {
        uint32_t a0l = ~0u, a0h = ~0u, a1l = ~0u, a1h = ~0u;
        uint32_t a2l = ~0u, a2h = ~0u, a3l = ~0u, a3h = ~0u;

        int base = lane << 3;

        {
            uint32_t r0l = 0, r0h = 0, r1l = 0, r1h = 0;
            uint32_t r2l = 0, r2h = 0, r3l = 0, r3h = 0;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int off = (base + i) << 3;
                r0l |= lds[off+0]; r0h |= lds[off+1];
                r1l |= lds[off+2]; r1h |= lds[off+3];
                r2l |= lds[off+4]; r2h |= lds[off+5];
                r3l |= lds[off+6]; r3h |= lds[off+7];
            }
            wf_or_dpp(r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h);
            a0l = r0l; a0h = r0h; a1l = r1l; a1h = r1h;
            a2l = r2l; a2h = r2h; a3l = r3l; a3h = r3h;
        }

        for (int p = 1; p < PASSES; p++) {
            uint32_t r0l = 0, r0h = 0, r1l = 0, r1h = 0;
            uint32_t r2l = 0, r2h = 0, r3l = 0, r3h = 0;

            int word = lane >> 3;
            uint32_t mlo = (word == 0) ? a0l : (word == 1) ? a1l :
                           (word == 2) ? a2l : a3l;
            uint32_t mhi = (word == 0) ? a0h : (word == 1) ? a1h :
                           (word == 2) ? a2h : a3h;
            uint64_t mask = ((uint64_t)mhi << 32) | mlo;
            uint64_t live = mask >> (base & 63);

            #pragma unroll
            for (int i = 0; i < 8; i++) {
                if (live & (1ULL << i)) {
                    int off = (base + i) << 3;
                    r0l |= lds[off+0]; r0h |= lds[off+1];
                    r1l |= lds[off+2]; r1h |= lds[off+3];
                    r2l |= lds[off+4]; r2h |= lds[off+5];
                    r3l |= lds[off+6]; r3h |= lds[off+7];
                }
            }
            wf_or_dpp(r0l, r0h, r1l, r1h, r2l, r2h, r3l, r3h);
            a0l &= r0l; a0h &= r0h; a1l &= r1l; a1h &= r1h;
            a2l &= r2l; a2h &= r2h; a3l &= r3l; a3h &= r3h;
        }

        if (lane == 0)
            checksum ^= (((uint64_t)a0h<<32)|a0l) ^ (((uint64_t)a1h<<32)|a1l) ^
                        (((uint64_t)a2h<<32)|a2l) ^ (((uint64_t)a3h<<32)|a3l) ^ (uint64_t)run;
    }

    if (lane == 0)
        results[0] = checksum;
}

int main(int argc, char **argv)
{
    int vertical = 1;
    if (argc > 1) {
        if (::strcmp(argv[1], "horizontal") == 0) vertical = 0;
        else if (::strcmp(argv[1], "vertical") == 0) vertical = 1;
    }

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s, CU: %d, Wavefront: %d\n\n", prop.name, prop.multiProcessorCount, prop.warpSize);

    uint64_t h_vectors[NUM_VECTORS * WORDS];
    uint64_t h_refs[NUM_VECTORS * WORDS];
    build_graph(h_vectors, h_refs);

    uint64_t *d_data, *d_out;
    HIP_CHECK(hipMalloc(&d_data, NUM_VECTORS * WORDS * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_out, sizeof(uint64_t)));

    uint64_t *host_data = vertical ? h_vectors : h_refs;
    HIP_CHECK(hipMemcpy(d_data, host_data, NUM_VECTORS * WORDS * sizeof(uint64_t), hipMemcpyHostToDevice));

    const char *label = vertical ? "vertical" : "horizontal";
    printf("=== %s (DPP + ds_bpermute OR reduction, LDS-cached) ===\n", label);
    printf("CPU AVX2 baseline: ~448 ns/run (89.6 ns/pass)\n\n");
    printf("%-12s %12s %12s %12s\n", "runs", "time(ms)", "ns/run", "ns/pass");

    for (int n = 1000; n <= 128000; n *= 4) {
        hipEvent_t start, stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));
        HIP_CHECK(hipEventRecord(start));

        if (vertical)
            live_set_v_latency<<<1, 32>>>(d_data, d_out, n);
        else
            live_set_h_latency<<<1, 32>>>(d_data, d_out, n);

        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));

        float ms;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));

        double ns_per = (ms * 1e6) / n;
        printf("%-12d %12.3f %12.1f %12.1f\n", n, ms, ns_per, ns_per / PASSES);

        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));
    }

    HIP_CHECK(hipFree(d_data));
    HIP_CHECK(hipFree(d_out));
    return 0;
}