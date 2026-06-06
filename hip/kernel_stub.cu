/* Minimal kernel to extract .note section template */
#include <cstdint>
#include <hip/hip_runtime.h>

__global__ void __launch_bounds__(32, 16)
live_set_asm_hand(const uint64_t * __restrict__ graph,
                  uint64_t *results,
                  int num_runs)
{
    __shared__ uint32_t lds[256 * 8];
    (void)lds;
    (void)graph;
    (void)results;
    (void)num_runs;
}
