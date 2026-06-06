#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <immintrin.h>

#ifndef NUM_VECTORS
#define NUM_VECTORS 512
#endif

#ifndef BITS
#define BITS        512
#endif

#ifndef SET_BITS
#define SET_BITS    8
#endif

#ifndef PASSES
#define PASSES      5
#endif

#ifndef RUNS
#define RUNS        10000000
#endif

/* ------------------------------------------------------------------ */
/*  one Vector = one row of the reference graph (objects referenced   */
/*  by a single source object).  Stored as 256-bit AVX2 chunks.       */
/* ------------------------------------------------------------------ */
#define VEC_REGS       (((BITS) + 255) / 256)
#define ACTIVE_WORDS   ((NUM_VECTORS) / 64)
#define VECTORS_PER_WORD 64

typedef union {
    __m256i  reg[VEC_REGS];
    uint64_t word[VEC_REGS * 4];
} Vector;

/* ------------------------------------------------------------------ */
/*  dense fast-path: OR 64 vectors with 4 interleaved accumulators    */
/*  to hide the 3-cycle vpor latency.                                 */
/* ------------------------------------------------------------------ */
#define DENSE_PASS(acc, block)                                          \
  do {									\
    for (int _r = 0; _r < VEC_REGS; _r++) {				\
      __m256i t0 = _mm256_setzero_si256();				\
      __m256i t1 = _mm256_setzero_si256();				\
      __m256i t2 = _mm256_setzero_si256();				\
      __m256i t3 = _mm256_setzero_si256();				\
      for (int _i = 0; _i < VECTORS_PER_WORD; _i += 8) {		\
	t0 = _mm256_or_si256(t0, (block)[_i+0].reg[_r]);		\
	t1 = _mm256_or_si256(t1, (block)[_i+1].reg[_r]);		\
	t2 = _mm256_or_si256(t2, (block)[_i+2].reg[_r]);		\
	t3 = _mm256_or_si256(t3, (block)[_i+3].reg[_r]);		\
	t0 = _mm256_or_si256(t0, (block)[_i+4].reg[_r]);		\
	t1 = _mm256_or_si256(t1, (block)[_i+5].reg[_r]);		\
	t2 = _mm256_or_si256(t2, (block)[_i+6].reg[_r]);		\
	t3 = _mm256_or_si256(t3, (block)[_i+7].reg[_r]);		\
      }									\
      acc[_r] = _mm256_or_si256(acc[_r],				\
                _mm256_or_si256(                                        \
                    _mm256_or_si256(t0, t1),                            \
                    _mm256_or_si256(t2, t3)));				\
    }									\
  } while (0)

static void print_bits(const uint64_t *words, int nbits)
{
  for (int i = 0; i < nbits; i++)
    putchar(((words[i >> 6] >> (i & 63)) & 1) ? '-' : '.');
  putchar('\n');
}

/* ------------------------------------------------------------------ */
/*  compaction offsets:                                               */
/*    for a live object i, offsets[i] is old_index - new_index after  */
/*    compacting the live objects while preserving allocation order.  */
/*    Dead entries carry the same prefix shift at that point.         */
/* ------------------------------------------------------------------ */
typedef union {
  __m256i vec;
  uint16_t lane[16];
} OffsetDelta16;

static OffsetDelta16 offset_delta16_table[1 << 16] __attribute__((aligned(32)));
static uint8_t dead_count16_table[1 << 16];

static void init_offset_tables(void)
{
  for (int bits = 0; bits < (1 << 16); bits++) {
    int live_before = 0;

    for (int i = 0; i < 16; i++) {
      offset_delta16_table[bits].lane[i] = (uint16_t)(i - live_before);
      live_before += (bits >> i) & 1;
    }

    dead_count16_table[bits] = (uint8_t)(16 - live_before);
  }
}

static void compute_offset_table(uint16_t *restrict offsets,
                                 const uint64_t *restrict live_set)
{
  const uint16_t *live_halves = (const uint16_t *)live_set;
  int dead_before = 0;

  for (int i = 0; i < NUM_VECTORS / 16; i += 2) {
    uint16_t bits0 = live_halves[i + 0];
    uint16_t bits1 = live_halves[i + 1];
    int dead0 = dead_count16_table[bits0];
    __m256i base0 = _mm256_set1_epi16((short)dead_before);
    __m256i base1 = _mm256_set1_epi16((short)(dead_before + dead0));

    _mm256_storeu_si256((__m256i *)(offsets + i * 16),
                        _mm256_add_epi16(offset_delta16_table[bits0].vec, base0));
    _mm256_storeu_si256((__m256i *)(offsets + i * 16 + 16),
                        _mm256_add_epi16(offset_delta16_table[bits1].vec, base1));
    dead_before += dead0 + dead_count16_table[bits1];
  }
}

/* ------------------------------------------------------------------ */
/*  vertical live-set:                                                */
/*    OR every active vector into the result, then mask the dead.     */
/* ------------------------------------------------------------------ */
__attribute__((noinline))
static void compute_live_set(Vector *restrict out,
                             const Vector *restrict vecs,
                             int passes)
{
  uint64_t active[ACTIVE_WORDS];
  for (int j = 0; j < ACTIVE_WORDS; j++)
    active[j] = ~0ULL;

  for (int p = 0; p < passes; p++) {
    __m256i acc[VEC_REGS];
    for (int r = 0; r < VEC_REGS; r++)
      acc[r] = _mm256_setzero_si256();

    for (int w = 0; w < ACTIVE_WORDS; w++) {
      uint64_t a = active[w];
      if (a == 0)
	continue;               /* skip 64 dead objects */

      const Vector *block = vecs + w * VECTORS_PER_WORD;

      if (a == ~0ULL) {
	DENSE_PASS(acc, block); /* fast path: all 64 alive */
      } else {
	while (a) {             /* sparse: only live ones */
	  int b = __builtin_ctzll(a);
	  a &= a - 1;
	  for (int r = 0; r < VEC_REGS; r++)
	    acc[r] = _mm256_or_si256(acc[r], block[b].reg[r]);
	}
      }
    }

    for (int r = 0; r < VEC_REGS; r++)
      out->reg[r] = acc[r];

    for (int j = 0; j < ACTIVE_WORDS; j++)
      active[j] &= out->word[j];  /* mask dead, keep live */
  }
}

/* ------------------------------------------------------------------ */

int main(void)
{
  srand(time(NULL));
  static Vector vectors[NUM_VECTORS];
  static Vector result;
  uint16_t offsets[NUM_VECTORS];
  unsigned offset_sum = 0;

  /* build reference graph: each object i references SET_BITS lower objs */
  for (int i = 0; i < NUM_VECTORS; i++) {
    int range = i + 1;
    if (range > BITS)
      range = BITS;
    int max = SET_BITS < range ? SET_BITS : range;
    int set = 0;
    while (set < max) {
      int bit  = rand() % range;
      int word = bit >> 6;
      int b    = bit & 63;
      uint64_t mask = 1ULL << b;
      if (!(vectors[i].word[word] & mask)) {
	vectors[i].word[word] |= mask;
	set++;
      }
    }
  }

  /* object N-1 is root, always alive */
  {
    int root = NUM_VECTORS - 1;
    int word = root >> 6;
    int b    = root & 63;
    uint64_t mask = 1ULL << b;
    for (int i = 0; i < NUM_VECTORS; i++)
      vectors[i].word[word] |= mask;
  }

  init_offset_tables();

  struct timespec live_t0, live_t1, offset_t0, offset_t1;

  clock_gettime(CLOCK_MONOTONIC, &live_t0);
  for (int run = 0; run < RUNS; run++) {
    compute_live_set(&result, vectors, PASSES);
    asm volatile("" : : "m"(result) : "memory");
  }
  clock_gettime(CLOCK_MONOTONIC, &live_t1);

  clock_gettime(CLOCK_MONOTONIC, &offset_t0);
  for (int run = 0; run < RUNS; run++) {
    compute_offset_table(offsets, result.word);
    asm volatile("" : : "m"(offsets) : "memory");
  }
  clock_gettime(CLOCK_MONOTONIC, &offset_t1);

  for (int i = 0; i < NUM_VECTORS; i++)
    offset_sum += offsets[i];

  double live_sec = (live_t1.tv_sec - live_t0.tv_sec) +
                    (live_t1.tv_nsec - live_t0.tv_nsec) / 1e9;
  double offset_sec = (offset_t1.tv_sec - offset_t0.tv_sec) +
                      (offset_t1.tv_nsec - offset_t0.tv_nsec) / 1e9;
  double live_ns_run = (live_sec / RUNS) * 1e9;
  double live_ns_pass = live_ns_run / PASSES;
  double offset_ns_run = (offset_sec / RUNS) * 1e9;
  double graph_kb = (double)NUM_VECTORS * sizeof(Vector) / 1024.0;
  double peak_gb_s = (graph_kb * 1024.0 * PASSES * RUNS / live_sec) / 1e9;

  printf("%d runs x %d passes\n", RUNS, PASSES);
  printf("%-12s %10s %12s %12s %12s\n",
         "phase", "time(s)", "runs/sec", "ns/run", "ns/pass");
  printf("%-12s %10.3f %12.0f %12.1f %12.1f\n",
         "live set", live_sec, RUNS / live_sec, live_ns_run, live_ns_pass);
  printf("%-12s %10.3f %12.0f %12.1f %12s\n",
         "offsets", offset_sec, RUNS / offset_sec, offset_ns_run, "-");
  printf("graph size : %.1f KB | peak bandwidth: %.1f GB/s\n", graph_kb, peak_gb_s);
  printf("offset sum : %u\n", offset_sum);
  print_bits(result.word, BITS);

  return 0;
}
