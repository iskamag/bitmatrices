#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <immintrin.h>

#define NUM_VECTORS 256
#define BITS        256
#define SET_BITS    8
#define PASSES      5
#define RUNS        10000000

/* ------------------------------------------------------------------ */
/*  one RefSet = one column of the reference graph (objects that       */
/*  reference a single target object).  Stored as 256-bit AVX2 chunks. */
/* ------------------------------------------------------------------ */
#define ACTIVE_WORDS   ((NUM_VECTORS + 63) / 64)
#define REF_REGS       ((ACTIVE_WORDS + 3) / 4)
#define REF_PAD_WORDS  (REF_REGS * 4)

typedef union {
    __m256i  reg[REF_REGS];
    uint64_t word[REF_PAD_WORDS];
} RefSet;

/* ------------------------------------------------------------------ */
/*  true if any object referencing `ref` is currently alive           */
/* ------------------------------------------------------------------ */
static inline int is_alive(const RefSet *ref, const __m256i *act)
{
    for (int r = 0; r < REF_REGS; r++) {
        __m256i t = _mm256_and_si256(ref->reg[r], act[r]);
        if (!_mm256_testz_si256(t, t))
            return 1;
    }
    return 0;
}

static void print_bits(const uint64_t *words, int nbits)
{
    for (int i = 0; i < nbits; i++)
        putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
    putchar('\n');
}

/* ------------------------------------------------------------------ */
/*  horizontal live-set:                                              */
/*    keep object j alive if (refs[j] & active) != 0                  */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_live_set(uint64_t *restrict active_out,
                             const RefSet *restrict refs,
                             int passes)
{
    uint64_t active[ACTIVE_WORDS];
    for (int j = 0; j < ACTIVE_WORDS; j++)
        active[j] = ~0ULL;

    for (int p = 0; p < passes; p++) {
        uint64_t new_active[ACTIVE_WORDS] = {0};

        __m256i act[REF_REGS];
        for (int r = 0; r < REF_REGS; r++)
            act[r] = _mm256_loadu_si256((__m256i *)(active + r * 4));

        for (int w = 0; w < ACTIVE_WORDS; w++) {
            if (active[w] == 0)
                continue;               /* skip 64 dead objects */

            int base = w << 6;
            uint64_t word = 0;

            for (int b = 0; b < 64; b++) {
                int j = base + b;
                if (j >= NUM_VECTORS)
                    break;
                if (is_alive(&refs[j], act))
                    word |= (1ULL << b); /* j stays alive */
            }
            new_active[w] = word;
        }

        for (int j = 0; j < ACTIVE_WORDS; j++)
            active[j] = new_active[j];
    }

    for (int j = 0; j < ACTIVE_WORDS; j++)
        active_out[j] = active[j];
}


int main(void)
{
    srand(time(NULL));
    static RefSet refs[NUM_VECTORS];

    /* build column-major reference graph */
    for (int i = 0; i < NUM_VECTORS; i++) {
        int range = i + 1;
        if (range > BITS)
            range = BITS;
        int max = SET_BITS < range ? SET_BITS : range;
        int set = 0;
        while (set < max) {
            int bit = rand() % range;   /* target object */
            int w = i >> 6;             /* word for referrer i */
            int b = i & 63;             /* bit for referrer i */
            uint64_t mask = 1ULL << b;
            if (!(refs[bit].word[w] & mask)) {
                refs[bit].word[w] |= mask;
                set++;
            }
        }
    }

    /* object N-1 is root — always alive */
    for (int w = 0; w < ACTIVE_WORDS; w++)
        refs[NUM_VECTORS - 1].word[w] = ~0ULL;

    uint64_t result[ACTIVE_WORDS];

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int run = 0; run < RUNS; run++)
        compute_live_set(result, refs, PASSES);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double ns_run  = (sec / RUNS) * 1e9;
    double ns_pass = ns_run / PASSES;
    double graph_kb = (double)NUM_VECTORS * sizeof(RefSet) / 1024.0;
    double peak_gb_s = (graph_kb * 1024.0 * PASSES * RUNS / sec) / 1e9;

    printf("%d runs x %d passes in %.3f s\n", RUNS, PASSES, sec);
    printf("throughput : %.0f runs/sec\n", RUNS / sec);
    printf("time       : %.1f ns/run, %.1f ns/pass\n", ns_run, ns_pass);
    printf("graph size : %.1f KB | peak bandwidth: %.1f GB/s\n", graph_kb, peak_gb_s);
    print_bits(result, BITS);

    return 0;
}
