#define NUM_VECTORS 256
#define WORDS 4
#define PASSES 5

/* ------------------------------------------------------------------ */
/*  vertical — one run per thread, zero barriers, branchless pass 0    */
/*  Each thread processes all 256 objects independently.               */
/* ------------------------------------------------------------------ */
__kernel void live_set_pass_v(
    __global const ulong *vectors,
    __global ulong *results
) {
    int gid = get_global_id(0);

    ulong active0 = ~0UL, active1 = ~0UL;
    ulong active2 = ~0UL, active3 = ~0UL;

    /* pass 0: branchless (all alive) */
    {
        ulong r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll 8
        for (int j = 0; j < NUM_VECTORS; j++) {
            r0 |= vectors[j * WORDS + 0];
            r1 |= vectors[j * WORDS + 1];
            r2 |= vectors[j * WORDS + 2];
            r3 |= vectors[j * WORDS + 3];
        }
        active0 = r0; active1 = r1;
        active2 = r2; active3 = r3;
    }

    /* passes 1..4: only alive objects contribute */
#pragma unroll 1
    for (int p = 1; p < PASSES; p++) {
        ulong r0 = 0, r1 = 0, r2 = 0, r3 = 0;

#pragma unroll 8
        for (int j = 0; j < NUM_VECTORS; j++) {
            int w = j >> 6;
            int b = j & 63;
            ulong bit;
            if      (w == 0) bit = active0 & (1UL << b);
            else if (w == 1) bit = active1 & (1UL << b);
            else if (w == 2) bit = active2 & (1UL << b);
            else              bit = active3 & (1UL << b);
            if (bit) {
                r0 |= vectors[j * WORDS + 0];
                r1 |= vectors[j * WORDS + 1];
                r2 |= vectors[j * WORDS + 2];
                r3 |= vectors[j * WORDS + 3];
            }
        }
        active0 &= r0; active1 &= r1;
        active2 &= r2; active3 &= r3;
    }

    volatile __global ulong *sink = (volatile __global ulong *)results;
    sink[gid] = active0 ^ active1 ^ active2 ^ active3 ^ (ulong)gid;
}

/* ------------------------------------------------------------------ */
/*  horizontal — same structure, refs[] instead of vectors[]            */
/* ------------------------------------------------------------------ */
__kernel void live_set_pass_h(
    __global const ulong *refs,
    __global ulong *results
) {
    int gid = get_global_id(0);

    ulong active0 = ~0UL, active1 = ~0UL;
    ulong active2 = ~0UL, active3 = ~0UL;

    {
        ulong r0 = 0, r1 = 0, r2 = 0, r3 = 0;
#pragma unroll 8
        for (int j = 0; j < NUM_VECTORS; j++) {
            r0 |= refs[j * WORDS + 0];
            r1 |= refs[j * WORDS + 1];
            r2 |= refs[j * WORDS + 2];
            r3 |= refs[j * WORDS + 3];
        }
        active0 = r0; active1 = r1;
        active2 = r2; active3 = r3;
    }

#pragma unroll 1
    for (int p = 1; p < PASSES; p++) {
        ulong r0 = 0, r1 = 0, r2 = 0, r3 = 0;

#pragma unroll 8
        for (int j = 0; j < NUM_VECTORS; j++) {
            int w = j >> 6;
            int b = j & 63;
            ulong bit;
            if      (w == 0) bit = active0 & (1UL << b);
            else if (w == 1) bit = active1 & (1UL << b);
            else if (w == 2) bit = active2 & (1UL << b);
            else              bit = active3 & (1UL << b);
            if (bit) {
                r0 |= refs[j * WORDS + 0];
                r1 |= refs[j * WORDS + 1];
                r2 |= refs[j * WORDS + 2];
                r3 |= refs[j * WORDS + 3];
            }
        }
        active0 &= r0; active1 &= r1;
        active2 &= r2; active3 &= r3;
    }

    volatile __global ulong *sink = (volatile __global ulong *)results;
    sink[gid] = active0 ^ active1 ^ active2 ^ active3 ^ (ulong)gid;
}