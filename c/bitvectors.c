#include "config.h"

#include "peel.h"

/* ------------------------------------------------------------------ */
/*  one Vector = one row of the reference graph (objects referenced   */
/*  by a single source object).  Stored as 256-bit AVX2 chunks.       */
/* ------------------------------------------------------------------ */
/* ------------------------------------------------------------------ */
/*  dense fast-path: OR 64 vectors with 4 interleaved accumulators    */
/*  to hide the 3-cycle vpor latency.                                 */
/* ------------------------------------------------------------------ */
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

  for (int i = 0; i < NUM_BITS / 16; i += 2) {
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

/* ------------------------------------------------------------------ */

int main(void)
{
  srand(time(NULL));
  static Vector vectors[NUM_BITS];
  static Vector result;
  uint16_t offsets[NUM_BITS];
  unsigned offset_sum = 0;

      build_graph(vectors);

  /* object N-1 is root, always alive */
    mark_root_rows(vectors);

  init_offset_tables();

  struct timespec live_t0, live_t1, offset_t0, offset_t1;

  clock_gettime(CLOCK_MONOTONIC, &live_t0);
  for (int run = 0; run < RUNS; run++) {
    compute_live_set(&result, vectors, PASSES);
    asm volatile("" : : "m"(result) : "memory");
  }
  clock_gettime(CLOCK_MONOTONIC, &live_t1);

  int have_avx512 = peel512_available();
  double live512_sec = 0.0;
  int ok_avx512 = 1;
  if (have_avx512) {
    static Vector result512;
    struct timespec t512_0, t512_1;
    clock_gettime(CLOCK_MONOTONIC, &t512_0);
    for (int run = 0; run < RUNS; run++) {
      compute_live_set_avx512(&result512, vectors, PASSES, 1);
      asm volatile("" : : "m"(result512) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t512_1);
    live512_sec = (t512_1.tv_sec - t512_0.tv_sec) +
                  (t512_1.tv_nsec - t512_0.tv_nsec) / 1e9;
    ok_avx512 = words_equal(result.word, result512.word, ACTIVE_WORDS);
  }

  clock_gettime(CLOCK_MONOTONIC, &offset_t0);
  for (int run = 0; run < RUNS; run++) {
    compute_offset_table(offsets, result.word);
    asm volatile("" : : "m"(offsets) : "memory");
  }
  clock_gettime(CLOCK_MONOTONIC, &offset_t1);

  for (int i = 0; i < NUM_BITS; i++)
    offset_sum += offsets[i];

  double live_sec = (live_t1.tv_sec - live_t0.tv_sec) +
                    (live_t1.tv_nsec - live_t0.tv_nsec) / 1e9;
  double offset_sec = (offset_t1.tv_sec - offset_t0.tv_sec) +
                      (offset_t1.tv_nsec - offset_t0.tv_nsec) / 1e9;
  double live_ns_run = (live_sec / RUNS) * 1e9;
  double live_ns_pass = live_ns_run / PASSES;
  double offset_ns_run = (offset_sec / RUNS) * 1e9;
  double graph_kb = (double)NUM_BITS * sizeof(Vector) / 1024.0;
  double peak_gb_s = (graph_kb * 1024.0 * PASSES * RUNS / live_sec) / 1e9;

  printf("%d runs x %d passes\n", RUNS, PASSES);
  printf("%-12s %10s %12s %12s %12s\n",
         "phase", "time(s)", "runs/sec", "ns/run", "ns/pass");
  printf("%-12s %10.3f %12.0f %12.1f %12.1f\n",
         "live set", live_sec, RUNS / live_sec, live_ns_run, live_ns_pass);
  if (have_avx512) {
    double ns512 = (live512_sec / RUNS) * 1e9;
    printf("%-12s %10.3f %12.0f %12.1f %12.1f  [%s]\n",
           "live avx512", live512_sec, RUNS / live512_sec, ns512, ns512 / PASSES,
           ok_avx512 ? "PASS" : "FAIL");
  } else {
    printf("%-12s %s\n", "live avx512", "SKIP (requires AVX512F+VL)");
  }
  printf("%-12s %10.3f %12.0f %12.1f %12s\n",
         "offsets", offset_sec, RUNS / offset_sec, offset_ns_run, "-");
  printf("graph size : %.1f KB | peak bandwidth: %.1f GB/s\n", graph_kb, peak_gb_s);
  printf("offset sum : %u\n", offset_sum);
  print_bits(result.word, NUM_BITS);

  return ok_avx512 ? 0 : 1;
}
