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

    srand(time(NULL));
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > 256) range = 256;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;
            int w = bit >> 6;
            int b = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(vectors[i * WORDS + w] & mask)) {
                vectors[i * WORDS + w] |= mask;
                refs[bit * WORDS + (i >> 6)] |= (1ULL << (i & 63));
                set++;
            }
        }
    }

    int root = NUM_VECTORS - 1;
    int rw = root >> 6;
    int rb = root & 63;
    uint64_t rmask = 1ULL << rb;
    for (int i = 0; i < NUM_VECTORS; i++) {
        vectors[i * WORDS + rw] |= rmask;
        refs[root * WORDS + (i >> 6)] |= (1ULL << (i & 63));
    }
}

static uint64_t reference_checksum(const uint64_t *vectors)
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
                    for (int j = 0; j < WORDS; j++)
                        acc[j] |= vectors[obj * WORDS + j];
                }
            }
        }
        for (int w = 0; w < WORDS; w++) active[w] &= acc[w];
    }

    uint64_t cksum = 0;
    for (int w = 0; w < WORDS; w++) cksum ^= active[w];
    return cksum;
}

__global__ void __launch_bounds__(128, 1)
live_set_peel_latency(
    const uint64_t * __restrict__ refs,
    uint64_t *results,
    int num_runs)
{
    __shared__ uint32_t next_words[8];

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;

    // Each thread owns two nodes: tid and tid + 128.
    uint64_t r0a = refs[tid * WORDS + 0];
    uint64_t r1a = refs[tid * WORDS + 1];
    uint64_t r2a = refs[tid * WORDS + 2];
    uint64_t r3a = refs[tid * WORDS + 3];
    uint64_t r0b = refs[(tid + 128) * WORDS + 0];
    uint64_t r1b = refs[(tid + 128) * WORDS + 1];
    uint64_t r2b = refs[(tid + 128) * WORDS + 2];
    uint64_t r3b = refs[(tid + 128) * WORDS + 3];

    uint64_t checksum = 0;
    for (int run = 0; run < num_runs; run++) {
        uint64_t active0 = ~0ULL;
        uint64_t active1 = ~0ULL;
        uint64_t active2 = ~0ULL;
        uint64_t active3 = ~0ULL;

        #pragma unroll
        for (int pass = 0; pass < PASSES; pass++) {
            bool has_incoming_a = ((r0a & active0) | (r1a & active1) | (r2a & active2) | (r3a & active3)) != 0;
            bool has_incoming_b = ((r0b & active0) | (r1b & active1) | (r2b & active2) | (r3b & active3)) != 0;
            uint32_t next_mask_a = (uint32_t) __ballot(has_incoming_a);
            uint32_t next_mask_b = (uint32_t) __ballot(has_incoming_b);

            if (lane == 0) {
                next_words[wave] = next_mask_a;
                next_words[wave + 4] = next_mask_b;
            }
            __syncthreads();

            active0 = ((uint64_t) next_words[1] << 32) | next_words[0];
            active1 = ((uint64_t) next_words[3] << 32) | next_words[2];
            active2 = ((uint64_t) next_words[5] << 32) | next_words[4];
            active3 = ((uint64_t) next_words[7] << 32) | next_words[6];
            // All waves must finish reading before any overwrites next_words.
            __syncthreads();
        }

        if (tid == 0)
            checksum ^= active0 ^ active1 ^ active2 ^ active3 ^ (uint64_t) run;
    }

    if (tid == 0)
        results[0] = checksum;
}

int main(int argc, char **argv)
{
    int single_runs = 0;
    bool verify = true;
    if (argc > 1) single_runs = atoi(argv[1]);
    if (argc > 2 && strcmp(argv[2], "--no-verify") == 0) verify = false;

    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s, CU: %d, Wavefront: %d\n\n", prop.name, prop.multiProcessorCount, prop.warpSize);

    uint64_t h_vectors[NUM_VECTORS * WORDS];
    uint64_t h_refs[NUM_VECTORS * WORDS];
    build_graph(h_vectors, h_refs);
    uint64_t expected = reference_checksum(h_vectors);

    uint64_t *d_refs = nullptr;
    uint64_t *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_refs, sizeof(h_refs)));
    HIP_CHECK(hipMalloc(&d_out, sizeof(uint64_t)));
    HIP_CHECK(hipMemcpy(d_refs, h_refs, sizeof(h_refs), hipMemcpyHostToDevice));

    printf("=== sparse incoming-bitset peel kernel (128 threads) ===\n");
    printf("CPU AVX2 baseline: ~448 ns/run (89.6 ns/pass)\n");
    printf("ASM baseline: ~1637 ns/run\n\n");
    printf("%-12s %12s %12s %12s\n", "runs", "time(ms)", "ns/run", "ns/pass");

    int start_runs = single_runs > 0 ? single_runs : 1000;
    int end_runs = single_runs > 0 ? single_runs : 128000;
    for (int n = start_runs; n <= end_runs; n *= 4) {
        hipEvent_t start, stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));
        HIP_CHECK(hipEventRecord(start));

        hipLaunchKernelGGL(live_set_peel_latency, dim3(1), dim3(128), 0, 0,
                           d_refs, d_out, n);
        HIP_CHECK(hipGetLastError());

        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));

        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        double ns_per = (ms * 1e6) / n;
        printf("%-12d %12.3f %12.1f %12.1f\n", n, ms, ns_per, ns_per / PASSES);

        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));
        if (single_runs > 0) break;
    }

    if (verify) {
        uint64_t h_out = 0;
        hipLaunchKernelGGL(live_set_peel_latency, dim3(1), dim3(128), 0, 0,
                           d_refs, d_out, 1);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipMemcpy(&h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost));
        printf("\nChecksum (1 run): 0x%016lx\n", h_out);
        printf("Expected checksum: 0x%016lx\n", expected);
        if (h_out == expected) printf("CHECKSUM MATCH: PASS\n");
        else                   printf("CHECKSUM MISMATCH: FAIL\n");
    }

    HIP_CHECK(hipFree(d_refs));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
