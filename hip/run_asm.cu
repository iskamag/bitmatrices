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

static void build_graph(uint64_t *vectors)
{
    ::memset(vectors, 0, sizeof(uint64_t) * NUM_VECTORS * WORDS);
    srand(time(NULL));
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1; if (range > 256) range = 256;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range, w = bit >> 6, b = bit & 63;
            uint64_t mask = 1ULL << b;
            if (!(vectors[i * WORDS + w] & mask)) {
                vectors[i * WORDS + w] |= mask;
                set++;
            }
        }
    }
    int root = NUM_VECTORS - 1, rw = root >> 6, rb = root & 63;
    uint64_t rmask = 1ULL << rb;
    for (int i = 0; i < NUM_VECTORS; i++)
        vectors[i * WORDS + rw] |= rmask;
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
    build_graph(h_vectors);

    uint64_t *d_data, *d_out;
    HIP_CHECK(hipMalloc(&d_data, NUM_VECTORS * WORDS * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_out, sizeof(uint64_t)));
    HIP_CHECK(hipMemcpy(d_data, h_vectors, NUM_VECTORS * WORDS * sizeof(uint64_t), hipMemcpyHostToDevice));

    /* Load the hand-written assembly kernel */
    hipModule_t module;
    hipFunction_t func;

    HIP_CHECK(hipModuleLoad(&module, "live_set_asm.co"));
    HIP_CHECK(hipModuleGetFunction(&func, module, "_Z18live_set_v_asm_hipPKmPmi"));

    printf("=== hand-written assembly (v_mov_b32_dpp + v_or_b32, 58 VGPRs) ===\n");
    printf("CPU AVX2 baseline: ~448 ns/run (89.6 ns/pass)\n\n");
    printf("%-12s %12s %12s %12s\n", "runs", "time(ms)", "ns/run", "ns/pass");

    /* Prepare kernarg buffer */
    struct {
        uint64_t graph;
        uint64_t results;
        int num_runs;
    } kernarg;

    kernarg.graph = (uint64_t)d_data;
    kernarg.results = (uint64_t)d_out;
    kernarg.num_runs = 1000;

    int start_runs = single_runs > 0 ? single_runs : 1000;
    int end_runs = single_runs > 0 ? single_runs : 128000;
    int step_mul = 4;

    for (int n = start_runs; n <= end_runs; n *= step_mul) {
        kernarg.num_runs = n;

        /* Set kernarg pointer */
        size_t kernarg_size = sizeof(kernarg);
        void *config[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &kernarg,
            HIP_LAUNCH_PARAM_BUFFER_SIZE, &kernarg_size,
            HIP_LAUNCH_PARAM_END
        };

        hipEvent_t start, stop;
        HIP_CHECK(hipEventCreate(&start));
        HIP_CHECK(hipEventCreate(&stop));
        HIP_CHECK(hipEventRecord(start));

        /* Launch: 1 block, 32 threads */
        HIP_CHECK(hipModuleLaunchKernel(func,
                                        1, 1, 1,        /* grid: 1 block */
                                        32, 1, 1,       /* block: 32 threads */
                                        0, NULL,         /* shared mem = 0 (LDS declared in kernel) */
                                        NULL, config));

        HIP_CHECK(hipEventRecord(stop));
        HIP_CHECK(hipEventSynchronize(stop));

        float ms;
        HIP_CHECK(hipEventElapsedTime(&ms, start, stop));

        double ns_per = (ms * 1e6) / n;
        printf("%-12d %12.3f %12.1f %12.1f\n", n, ms, ns_per, ns_per / PASSES);

        HIP_CHECK(hipEventDestroy(start));
        HIP_CHECK(hipEventDestroy(stop));

        if (single_runs > 0) break;
    }

    /* Verify correctness with a single run */
    if (verify) {
        kernarg.num_runs = 1;
        size_t kernarg_size = sizeof(kernarg);
        void *config[] = {
            HIP_LAUNCH_PARAM_BUFFER_POINTER, &kernarg,
            HIP_LAUNCH_PARAM_BUFFER_SIZE, &kernarg_size,
            HIP_LAUNCH_PARAM_END
        };
        uint64_t h_out = 0;
        HIP_CHECK(hipModuleLaunchKernel(func, 1, 1, 1, 32, 1, 1, 0, NULL, NULL, config));
        HIP_CHECK(hipMemcpy(&h_out, d_out, sizeof(uint64_t), hipMemcpyDeviceToHost));
        printf("\nChecksum (1 run): 0x%016lx\n", h_out);

        /* Compute expected checksum on CPU */
        uint64_t active[WORDS];
        for (int w = 0; w < WORDS; w++) active[w] = ~0ULL;
        uint64_t cksum = 0;
        for (int p = 0; p < PASSES; p++) {
            uint64_t acc[WORDS] = {0};
            for (int w = 0; w < WORDS; w++) {
                uint64_t a = active[w];
                if (a == 0) continue;
                for (int b = 0; b < 64; b++) {
                    if (a & (1ULL << b)) {
                        int obj = (w << 6) + b;
                        for (int j = 0; j < WORDS; j++)
                            acc[j] |= h_vectors[obj * WORDS + j];
                    }
                }
            }
            for (int w = 0; w < WORDS; w++) active[w] &= acc[w];
        }
        for (int w = 0; w < WORDS; w++) cksum ^= active[w];
        printf("Expected checksum: 0x%016lx\n", cksum);
        if (h_out == cksum) {
            printf("CHECKSUM MATCH: PASS\n");
        } else {
            printf("CHECKSUM MISMATCH: FAIL\n");
        }
    }

    HIP_CHECK(hipModuleUnload(module));
    HIP_CHECK(hipFree(d_data));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
