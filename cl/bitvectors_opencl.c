#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <CL/cl.h>

#define NUM_VECTORS 256
#define BITS        256
#define SET_BITS    8
#define WORDS       ((BITS + 63) / 64)
#define PASSES      5

static void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

static void check(cl_int err, const char *what)
{
    if (err != CL_SUCCESS) {
        fprintf(stderr, "OpenCL error %d at %s\n", err, what);
        exit(1);
    }
}

static char *read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc(len + 1);
    fread(buf, 1, len, f);
    buf[len] = '\0';
    fclose(f);
    *out_len = len;
    return buf;
}

/* Resolve the kernel source regardless of CWD: try the working directory,
   the cl/ sibling, and the executable's own directory tree (Linux). */
static char *find_kernel(size_t *out_len)
{
    static char exedir[4096], p1[4096], p2[4096];
    const char *cands[8];
    int n = 0;

    cands[n++] = "kernel.cl";        /* run from cl/        */
    cands[n++] = "cl/kernel.cl";     /* run from repo root  */
    cands[n++] = "../cl/kernel.cl";  /* run from build/     */

    ssize_t l = readlink("/proc/self/exe", exedir, sizeof(exedir) - 1);
    if (l > 0) {
        exedir[l] = '\0';
        char *slash = strrchr(exedir, '/');
        if (slash) *slash = '\0'; else strcpy(exedir, ".");
        snprintf(p1, sizeof(p1), "%s/../cl/kernel.cl", exedir);     /* build/cl -> cl */
        cands[n++] = p1;
        snprintf(p2, sizeof(p2), "%s/../../cl/kernel.cl", exedir);  /* build/c  -> cl */
        cands[n++] = p2;
    }

    for (int i = 0; i < n; i++) {
        FILE *f = fopen(cands[i], "rb");
        if (f) {
            fclose(f);
            return read_file(cands[i], out_len);
        }
    }
    fprintf(stderr, "cannot locate kernel.cl (checked CWD, cl/, and exe dir)\n");
    exit(1);
}

static void build_graph(uint64_t *vectors, uint64_t *refs)
{
    memset(vectors, 0, sizeof(uint64_t) * NUM_VECTORS * WORDS);
    memset(refs,    0, sizeof(uint64_t) * NUM_VECTORS * WORDS);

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

int main(int argc, char **argv)
{
    int vertical = 1;
    if (argc > 1) {
        if (strcmp(argv[1], "horizontal") == 0) vertical = 0;
        else if (strcmp(argv[1], "vertical") == 0) vertical = 1;
        else {
            fprintf(stderr, "Usage: %s [vertical|horizontal]\n", argv[0]);
            return 1;
        }
    }

    srand(time(NULL));

    uint64_t vectors[NUM_VECTORS * WORDS];
    uint64_t refs[NUM_VECTORS * WORDS];
    build_graph(vectors, refs);

    cl_int err;
    cl_platform_id platform;
    cl_device_id device;

    err = clGetPlatformIDs(1, &platform, NULL);          check(err, "platform");
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    if (err != CL_SUCCESS)
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, NULL);
    check(err, "device");

    cl_uint num_cus;
    clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(num_cus), &num_cus, NULL);
    printf("Compute units: %u\n", num_cus);

    cl_context ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &err); check(err, "context");
    cl_command_queue queue = clCreateCommandQueueWithProperties(ctx, device, NULL, &err); check(err, "queue");

    size_t src_len;
    char *src = find_kernel(&src_len);

    cl_program prog = clCreateProgramWithSource(ctx, 1, (const char **)&src, &src_len, &err); check(err, "program");
    err = clBuildProgram(prog, 1, &device, "", NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t log_size;
        clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        char *log = malloc(log_size);
        clGetProgramBuildInfo(prog, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        fprintf(stderr, "Build log:\n%s\n", log);
        free(log);
        exit(1);
    }

    const char *kern_name = vertical ? "live_set_pass_v" : "live_set_pass_h";
    cl_kernel kern = clCreateKernel(prog, kern_name, &err); check(err, kern_name);

    size_t data_sz = sizeof(uint64_t) * NUM_VECTORS * WORDS;
    size_t max_runs = 524288ULL;
    size_t out_sz  = sizeof(uint64_t) * max_runs;

    cl_mem data_buf = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     data_sz, vertical ? vectors : refs, &err); check(err, "data_buf");
    cl_mem out_buf  = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, out_sz, NULL, &err); check(err, "out_buf");

    clSetKernelArg(kern, 0, sizeof(cl_mem), &data_buf);
    clSetKernelArg(kern, 1, sizeof(cl_mem), &out_buf);

    printf("=== %s (scalar, independent threads) ===\n", vertical ? "vertical" : "horizontal");

    size_t local = 256;

    /* warm-up */
    {
        size_t global = local * 64;
        clEnqueueNDRangeKernel(queue, kern, 1, NULL, &global, &local, 0, NULL, NULL);
        clFinish(queue);
    }

    /* scaling benchmark */
    printf("\n%-10s %12s %12s %12s %12s\n", "threads", "time(ms)", "runs/sec", "ns/run", "ns/run/CU");
    for (int groups = 1; groups <= 2048; groups *= 2) {
        size_t global = (size_t)groups * local;

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        clEnqueueNDRangeKernel(queue, kern, 1, NULL, &global, &local, 0, NULL, NULL);
        clFinish(queue);
        clock_gettime(CLOCK_MONOTONIC, &t1);

        double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
        double total = (double)global;
        double ns_per_run = (sec / total) * 1e9;
        double ns_per_cu = ns_per_run * num_cus;

        printf("%-10zu %12.3f %12.0f %12.2f %12.2f\n",
               global, sec * 1000, total / sec, ns_per_run, ns_per_cu);
    }

    clReleaseMemObject(data_buf);
    clReleaseMemObject(out_buf);
    clReleaseKernel(kern);
    clReleaseProgram(prog);
    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    free(src);

    return 0;
}