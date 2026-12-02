/* points_to.h
 *
 * Word-major points-to matrix helpers (SoA: pt[w][i] = word w of object i).
 */
#ifndef POINTS_TO_H
#define POINTS_TO_H

#include "config.h"


typedef uint64_t RefSet[ACTIVE_WORDS];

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

static inline void scalar_live_set_wm(uint64_t *out,
                                      uint64_t matrix[VEC_WORDS][NUM_BITS],
                                      int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int w = 0; w < ACTIVE_WORDS; w++)
        active[w] = out[w] = UINT64_MAX;
    for (int p = 0; p < passes; p++) {
        uint64_t next[ACTIVE_WORDS] = {0};
        for (int src = 0; src < NUM_BITS; src++)
            if ((active[src >> 6] >> (src & 63)) & 1)
                for (int w = 0; w < VEC_WORDS; w++)
                    next[w] |= matrix[w][src];
        for (int w = 0; w < ACTIVE_WORDS; w++) {
            out[w] = next[w];
            active[w] &= next[w];
        }
    }
}

#endif /* POINTS_TO_H */
