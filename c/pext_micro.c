/* pext_micro.c
 *
 * Microbenchmark: raw cost of BMI2 ops on THIS cpu.
 * Measures dependent-chain latency and independent-stream throughput
 * for pext, pdep, popcnt (control), rorx (control).
 *
 * Build: make c
 */
#include <stdio.h>
#include <stdint.h>
#include <immintrin.h>
#include <time.h>

#ifndef RUNS
#define RUNS 100000000ULL
#endif

static inline uint64_t cycle_now(void)
{
    uint32_t lo, hi;
    asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

__attribute__((noinline))
static uint64_t chain_pext(uint64_t x, int n)
{
    const uint64_t m = 0x0F0F0F0F0F0F0F0FULL;
    for (int i = 0; i < n; i++)
        x = _pext_u64(x, m);
    return x;
}

__attribute__((noinline))
static uint64_t chain_pdep(uint64_t x, int n)
{
    const uint64_t m = 0x0F0F0F0F0F0F0F0FULL;
    for (int i = 0; i < n; i++)
        x = _pdep_u64(x, m);
    return x;
}

__attribute__((noinline))
static uint64_t chain_popcnt(uint64_t x, int n)
{
    for (int i = 0; i < n; i++)
        x += __builtin_popcountll(x);
    return x;
}

__attribute__((noinline))
static uint64_t indep_pext(uint64_t x, int n)
{
    const uint64_t m = 0x0F0F0F0F0F0F0F0FULL;
    uint64_t a = x, b = x ^ 1, c = x ^ 2, d = x ^ 3;
    n >>= 2;
    for (int i = 0; i < n; i++) {
        a = _pext_u64(a + i, m);
        b = _pext_u64(b + i, m);
        c = _pext_u64(c + i, m);
        d = _pext_u64(d + i, m);
    }
    return a ^ b ^ c ^ d;
}

static double bench(uint64_t (*fn)(uint64_t, int), uint64_t seed, int n)
{
    fn(seed, 1000); /* warm */
    uint64_t t0 = cycle_now();
    uint64_t r = fn(seed, (int)(RUNS / 100));
    uint64_t t1 = cycle_now();
    asm volatile("" : : "r"(r));
    return (double)(t1 - t0) / (double)(RUNS / 100) / (double)n;
}

int main(void)
{
    printf("cycles/op on this cpu (tsc):\n");
    printf("  pext   dependent chain : %5.1f\n", bench(chain_pext, 0x123456789ABCDEF0ULL, 1));
    printf("  pdep   dependent chain : %5.1f\n", bench(chain_pdep, 0x123456789ABCDEF0ULL, 1));
    printf("  popcnt dependent chain : %5.1f\n", bench(chain_popcnt, 1ULL, 1));
    printf("  pext   indep x4 stream : %5.1f\n", bench(indep_pext, 0x123456789ABCDEF0ULL, 4));
    return 0;
}
