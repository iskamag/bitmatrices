/* config.h
 *
 * Compile-time tunables shared by the CPU bit-matrix experiments.
 * The remembered-set matrix is square (all-to-all mapping), so one
 * dimension governs both axes.  Override on the command line
 * (-DNUM_BITS=512); defaults to the canonical 256x256 matrix.
 */
#ifndef CONFIG_H
#define CONFIG_H

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

#ifndef NUM_BITS
#define NUM_BITS 256
#endif

#ifndef SET_BITS
#define SET_BITS    8
#endif

#ifndef RUNS
#define RUNS        10000000
#endif

#ifndef PASSES
#define PASSES      5
#endif

#define ACTIVE_WORDS   (NUM_BITS / 64)
#define VEC_WORDS      (NUM_BITS / 64)

#if (NUM_BITS <= 0 || (NUM_BITS % 64) != 0)
#error "expect NUM_BITS to be a positive multiple of 64"
#endif


static inline void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

/* Parse optional --verify-only flag; exits with code 2 on bad usage. */
static inline int parse_verify_only(int argc, char **argv)
{
    if (argc == 1)
        return 0;
    if (argc == 2 && !strcmp(argv[1], "--verify-only"))
        return 1;
    fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
    exit(2);
}

static inline double elapsed_sec(struct timespec a, struct timespec b)
{
    return (b.tv_sec - a.tv_sec) + (b.tv_nsec - a.tv_nsec) * 1e-9;
}

#define BENCH_SEC(nruns, sink, body)                                        \
    ({                                                                      \
        struct timespec _bt0, _bt1;                                         \
        clock_gettime(CLOCK_MONOTONIC, &_bt0);                              \
        for (int _brun = 0; _brun < (nruns); _brun++) {                     \
            body;                                                           \
            asm volatile("" : : "m"(sink) : "memory");                      \
        }                                                                   \
        clock_gettime(CLOCK_MONOTONIC, &_bt1);                              \
        elapsed_sec(_bt0, _bt1);                                            \
    })

static inline void scalar_offset_table(uint16_t *out, const uint64_t *live)
{
    uint16_t dead = 0;
    for (int i = 0; i < NUM_BITS; i++) {
        out[i] = dead;
        if (!((live[i >> 6] >> (i & 63)) & 1))
            dead++;
    }
}

#endif /* CONFIG_H */
