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

#ifndef RUNS_COL
#define RUNS_COL    3000000
#endif

#ifndef RUNS_FULL
#define RUNS_FULL   20000
#endif

#define ACTIVE_WORDS   (NUM_BITS / 64)
#define VEC_WORDS      (NUM_BITS / 64)

#if ((NUM_BITS % 64) != 0)
#error "expect NUM_BITS to be a multiple of 64"
#endif


static inline void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

#endif /* CONFIG_H */
