#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include <hip/hip_runtime.h>

#ifndef NUM_VECTORS
#define NUM_VECTORS 512
#endif

#ifndef BITS
#define BITS NUM_VECTORS
#endif

#ifndef SET_BITS
#define SET_BITS 8
#endif

#ifndef PASSES
#define PASSES 5
#endif

#define WORDS ((NUM_VECTORS + 63) / 64)
#define SEG_BITS 16
#define SEGMENTS (NUM_VECTORS / SEG_BITS)

static_assert(NUM_VECTORS % SEG_BITS == 0, "NUM_VECTORS must be a multiple of 16");
static_assert(SEGMENTS <= 32, "NUM_VECTORS must fit in one wave");

#define HIP_CHECK(call) do { \
    hipError_t err = call; \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s (%d)\n", \
                __FILE__, __LINE__, hipGetErrorString(err), err); \
        exit(1); \
    } \
} while (0)

__device__ __constant__ uint32_t offset_delta8_packed[256][4];
__device__ __constant__ uint8_t dead_count8[256];

static void init_offset_tables(uint32_t packed[256][4], uint8_t counts[256])
{
    for (int bits = 0; bits < 256; bits++) {
        int live_before = 0;
        for (int pair = 0; pair < 4; pair++) {
            int i0 = pair * 2 + 0;
            int i1 = pair * 2 + 1;
            uint32_t d0 = (uint16_t)(i0 - live_before);
            live_before += (bits >> i0) & 1;
            uint32_t d1 = (uint16_t)(i1 - live_before);
            live_before += (bits >> i1) & 1;
            packed[bits][pair] = d0 | (d1 << 16);
        }
        counts[bits] = (uint8_t)(8 - live_before);
    }
}

static void build_graph(uint64_t *vectors)
{
    ::memset(vectors, 0, sizeof(uint64_t) * NUM_VECTORS * WORDS);

    srand(time(NULL));
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > BITS) range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;
            int w = bit >> 6;
            int b = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(vectors[i * WORDS + w] & mask)) {
                vectors[i * WORDS + w] |= mask;
                set++;
            }
        }
    }

    int root = NUM_VECTORS - 1;
    int rw = root >> 6;
    int rb = root & 63;
    uint64_t rmask = 1ULL << rb;
    for (int i = 0; i < NUM_VECTORS; i++)
        vectors[i * WORDS + rw] |= rmask;
}

static void compute_live_set_reference(uint64_t *active_out,
                                       const uint64_t *vectors)
{
    uint64_t active[WORDS];
    for (int w = 0; w < WORDS; w++) active[w] = ~0ULL;

    for (int p = 0; p < PASSES; p++) {
        uint64_t acc[WORDS] = {0};
        for (int w = 0; w < WORDS; w++) {
            uint64_t a = active[w];
            if (a == 0) continue;
            for (int b = 0; b < 64; b++) {
                if (a & (1ULL << b)) {
                    int obj = (w << 6) + b;
                    if (obj >= NUM_VECTORS) break;
                    for (int j = 0; j < WORDS; j++)
                        acc[j] |= vectors[obj * WORDS + j];
                }
            }
        }
        for (int w = 0; w < WORDS; w++)
            active[w] &= acc[w];
    }

    for (int w = 0; w < WORDS; w++)
        active_out[w] = active[w];
}

static void compute_offset_table_reference(uint16_t *offsets,
                                           const uint64_t *live_set)
{
    int dead_before = 0;

    for (int i = 0; i < NUM_VECTORS; i++) {
        uint64_t bit = (live_set[i >> 6] >> (i & 63)) & 1ULL;
        offsets[i] = (uint16_t)dead_before;
        dead_before += (int)(bit == 0);
    }
}

__device__ __forceinline__ unsigned wave_prefix_inclusive(unsigned value, int lane)
{
    unsigned other;

    other = __shfl_up(value, 1);
    if (lane >= 1) value += other;
    other = __shfl_up(value, 2);
    if (lane >= 2) value += other;
    other = __shfl_up(value, 4);
    if (lane >= 4) value += other;
    other = __shfl_up(value, 8);
    if (lane >= 8) value += other;
    other = __shfl_up(value, 16);
    if (lane >= 16) value += other;

    return value;
}

__device__ __forceinline__ unsigned wave_prefix_exclusive(unsigned value, int lane)
{
    return wave_prefix_inclusive(value, lane) - value;
}

#if NUM_VECTORS == 256

__global__ void __launch_bounds__(32, 1)
offset_table_latency(const uint64_t * __restrict__ live_set,
                     uint16_t *offsets,
                     int num_runs)
{
    const uint8_t *live_bytes = (const uint8_t *)live_set;

    int lane = threadIdx.x & 31;
    unsigned bits = live_bytes[lane];
    unsigned dead_count = dead_count8[bits];
    int base_obj = lane * 8;
    unsigned dead_prefix = wave_prefix_exclusive(dead_count, lane);
    uint32_t rep = (uint16_t)dead_prefix;
    uint4 out;

    rep |= rep << 16;
    out.x = offset_delta8_packed[bits][0] + rep;
    out.y = offset_delta8_packed[bits][1] + rep;
    out.z = offset_delta8_packed[bits][2] + rep;
    out.w = offset_delta8_packed[bits][3] + rep;

    for (int run = 0; run < num_runs; run++) {
        uint4 *dst = (uint4 *)(offsets + (size_t)run * NUM_VECTORS + base_obj);
        dst[0] = out;
    }
}

#else

__global__ void __launch_bounds__(32, 1)
offset_table_latency(const uint64_t * __restrict__ live_set,
                     uint16_t *offsets,
                     int num_runs)
{
    const uint16_t *live_halves = (const uint16_t *)live_set;

    int lane = threadIdx.x & 31;
    uint16_t segment_bits = live_halves[lane];
    unsigned lo_bits = segment_bits & 0xffu;
    unsigned hi_bits = segment_bits >> 8;
    unsigned dead_lo = dead_count8[lo_bits];
    unsigned dead_hi = dead_count8[hi_bits];
    unsigned dead_count = dead_lo + dead_hi;
    int base_obj = lane * SEG_BITS;
    unsigned dead_prefix = wave_prefix_exclusive(dead_count, lane);
    uint32_t rep0 = (uint16_t)dead_prefix;
    uint32_t rep1 = (uint16_t)(dead_prefix + dead_lo);
    uint4 out0;
    uint4 out1;

    rep0 |= rep0 << 16;
    rep1 |= rep1 << 16;

    out0.x = offset_delta8_packed[lo_bits][0] + rep0;
    out0.y = offset_delta8_packed[lo_bits][1] + rep0;
    out0.z = offset_delta8_packed[lo_bits][2] + rep0;
    out0.w = offset_delta8_packed[lo_bits][3] + rep0;
    out1.x = offset_delta8_packed[hi_bits][0] + rep1;
    out1.y = offset_delta8_packed[hi_bits][1] + rep1;
    out1.z = offset_delta8_packed[hi_bits][2] + rep1;
    out1.w = offset_delta8_packed[hi_bits][3] + rep1;

    for (int run = 0; run < num_runs; run++) {
        uint4 *dst = (uint4 *)(offsets + (size_t)run * NUM_VECTORS + base_obj);
        dst[0] = out0;
        dst[1] = out1;
    }
}

#endif

int main(int argc, char **argv)
{
    int single_runs = 0;
    bool verify = true;
    if (argc > 1) single_runs = atoi(argv[1]);
    if (argc > 2 && strcmp(argv[2], "--no-verify") == 0) verify = false;
    int max_runs = single_runs > 0 ? single_runs : 128000;

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s, CU: %d, Wavefront: %d\n\n",
           prop.name, prop.multiProcessorCount, prop.warpSize);

    uint64_t h_vectors[NUM_VECTORS * WORDS];
    uint64_t h_live_set[WORDS];
    uint16_t h_offsets[NUM_VECTORS];
    uint32_t h_offset_delta8_packed[256][4];
    uint8_t h_dead_count8[256];
    build_graph(h_vectors);
    compute_live_set_reference(h_live_set, h_vectors);
    compute_offset_table_reference(h_offsets, h_live_set);
    init_offset_tables(h_offset_delta8_packed, h_dead_count8);

    uint64_t *d_live_set = nullptr;
    uint16_t *d_offsets = nullptr;
    size_t offsets_bytes = (size_t)max_runs * NUM_VECTORS * sizeof(uint16_t);
    HIP_CHECK(hipMalloc(&d_live_set, sizeof(h_live_set)));
    HIP_CHECK(hipMalloc(&d_offsets, offsets_bytes));
    HIP_CHECK(hipMemcpy(d_live_set, h_live_set, sizeof(h_live_set), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(offset_delta8_packed),
                                h_offset_delta8_packed,
                                sizeof(h_offset_delta8_packed)));
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(dead_count8),
                                h_dead_count8,
                                sizeof(h_dead_count8)));

    printf("=== offset table from precomputed live set ===\n");
    printf("objects    : %d\n", NUM_VECTORS);
    printf("input      : final live-set bitvector\n");
    printf("not timed  : graph build or live-set computation\n");
#if NUM_VECTORS == 256
    printf("kernel     : %d threads, 8 objects/lane\n\n", 32);
#else
    printf("kernel     : %d threads, %d objects/lane\n\n", 32, SEG_BITS);
#endif
    printf("%-12s %12s %12s\n", "runs", "time(ms)", "ns/run");

    int start_runs = single_runs > 0 ? single_runs : 1000;
    int end_runs = single_runs > 0 ? single_runs : 128000;
    for (int n = start_runs; n <= end_runs; n *= 4) {
        hipEvent_t start, stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));
        HIP_CHECK(hipEventRecord(start));

        hipLaunchKernelGGL(offset_table_latency, dim3(1), dim3(32), 0, 0,
                           d_live_set, d_offsets, n);
        HIP_CHECK(hipGetLastError());

        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));

        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        printf("%-12d %12.3f %12.1f\n", n, ms, (ms * 1e6) / n);

        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));
        if (single_runs > 0) break;
    }

    if (verify) {
        uint16_t got[NUM_VECTORS];
        hipLaunchKernelGGL(offset_table_latency, dim3(1), dim3(32), 0, 0,
                           d_live_set, d_offsets, 1);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemcpy(got, d_offsets, sizeof(got), hipMemcpyDeviceToHost));

        bool ok = true;
        for (int i = 0; i < NUM_VECTORS; i++) {
            if (got[i] != h_offsets[i]) {
                printf("\nMismatch at %d: got %u expected %u\n",
                       i, (unsigned)got[i], (unsigned)h_offsets[i]);
                ok = false;
                break;
            }
        }

        if (ok) {
            unsigned offset_sum = 0;
            for (int i = 0; i < NUM_VECTORS; i++)
                offset_sum += got[i];
            printf("\nVerification: PASS\n");
            printf("reference   : CPU live set -> CPU offset table\n");
            printf("compared    : GPU live set -> GPU offset table\n");
            printf("offset sum  : %u\n", offset_sum);
        } else {
            printf("Verification: FAIL\n");
        }
    }

    HIP_CHECK(hipFree(d_live_set));
    HIP_CHECK(hipFree(d_offsets));
    return 0;
}
