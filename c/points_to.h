/* points_to.h
 *
 * The points-to matrix and its generator, shared by the transpose
 * experiments (translate, translate_bmi2).  SoA word-major:
 * pt[w][i] = word w of object i's row.
 */
#ifndef POINTS_TO_H
#define POINTS_TO_H

#include "config.h"


typedef uint64_t RefSet[ACTIVE_WORDS];

static uint64_t pt[VEC_WORDS][NUM_BITS] __attribute__((aligned(32)));

static inline void build_graph_wm(uint64_t matrix[VEC_WORDS][NUM_BITS])
{
    for (int i = 0; i < NUM_BITS; i++) {
        int range = i + 1;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;
            int w   = bit >> 6;
            int b   = bit & 63;
            if (!(matrix[w][i] & (1ULL << b))) {
                matrix[w][i] |= (1ULL << b);
                set++;
            }
        }
    }
}

static inline void mark_root_wm(uint64_t matrix[VEC_WORDS][NUM_BITS])
{
    int root = NUM_BITS - 1;
    int w    = root >> 6;
    int b    = root & 63;
    for (int i = 0; i < NUM_BITS; i++)
        matrix[w][i] |= 1ULL << b;
}

static inline void build_points_to_matrix(void)
{
    for (int i = 0; i < NUM_BITS; i++) {
        int range = i + 1;
        if (range > NUM_BITS) range = NUM_BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;
            int w   = bit >> 6;
            int b   = bit & 63;
            pt[w][i] |= (1ULL << b);
            set++;
        }
    }
    int root = NUM_BITS - 1;
    int w    = root >> 6;
    int b    = root & 63;
    for (int i = 0; i < NUM_BITS; i++)
        pt[w][i] |= (1ULL << b);
}

#endif /* POINTS_TO_H */
