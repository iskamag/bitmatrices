#include "config.h"
#include "peel.h"
#include <string.h>

#if NUM_BITS > 65536
#error "uint16_t compaction offsets require NUM_BITS <= 65536"
#endif

/* Compaction offsets: for live object i, offsets[i] = old_index - new_index. */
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

__attribute__((target("avx2")))
static void compute_offset_table(uint16_t *restrict offsets,
                                 const uint64_t *restrict live_set)
{
  const uint8_t *bytes = (const uint8_t *)live_set;
  int dead_before = 0;

  for (int i = 0; i < NUM_BITS / 16; i += 2) {
    uint16_t bits0, bits1;
    memcpy(&bits0, bytes + (i + 0) * 2, sizeof bits0);
    memcpy(&bits1, bytes + (i + 1) * 2, sizeof bits1);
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

static void scalar_offset_table(uint16_t *out, const uint64_t *live)
{
  uint16_t dead = 0;
  for (int i = 0; i < NUM_BITS; i++) {
    out[i] = dead;
    if (!((live[i >> 6] >> (i & 63)) & 1))
      dead++;
  }
}

static void scalar_live_set_masked(uint64_t *out, const Vector *vecs, int passes)
{
  uint64_t active[ACTIVE_WORDS];
  for (int j = 0; j < ACTIVE_WORDS; j++)
    active[j] = out[j] = ~0ULL;
  for (int p = 0; p < passes; p++) {
    uint64_t acc[ACTIVE_WORDS] = {0};
    for (int i = 0; i < NUM_BITS; i++) {
      if ((active[i >> 6] >> (i & 63)) & 1) {
        for (int j = 0; j < ACTIVE_WORDS; j++) {
          uint64_t w = vecs[i].word[j];
          if (j == (i >> 6))
            w &= ~(1ULL << (i & 63));
          acc[j] |= w;
        }
      }
    }
    for (int j = 0; j < ACTIVE_WORDS; j++) {
      out[j] = acc[j];
      active[j] &= acc[j];
    }
  }
}

int main(int argc, char **argv)
{
  int verify_only = argc == 2 && !strcmp(argv[1], "--verify-only");
  if (argc > 1 && !verify_only) {
    fprintf(stderr, "usage: %s [--verify-only]\n", argv[0]);
    return 2;
  }

  srand(1);
  static Vector vectors[NUM_BITS];
  static Vector result;
  uint16_t offsets[NUM_BITS], ref_offsets[NUM_BITS];
  uint64_t ref_live[ACTIVE_WORDS];
  unsigned offset_sum = 0;

  build_graph(vectors);
  mark_root_rows(vectors);
  init_offset_tables();

  scalar_live_set_masked(ref_live, vectors, PASSES);
  memset(&result, 0xa5, sizeof result);
  compute_live_set(&result, vectors, PASSES);
  int ok_avx2 = words_equal(result.word, ref_live, ACTIVE_WORDS);

  int have_avx512 = peel512_available();
  int ok_avx512 = 1;
  static Vector result512;
  if (have_avx512) {
    memset(&result512, 0xa5, sizeof result512);
    compute_live_set_avx512(&result512, vectors, PASSES, 1);
    ok_avx512 = words_equal(result512.word, ref_live, ACTIVE_WORDS);
  }

  scalar_offset_table(ref_offsets, ref_live);
  memset(offsets, 0xa5, sizeof offsets);
  compute_offset_table(offsets, ref_live);
  int ok_off = !memcmp(offsets, ref_offsets, sizeof ref_offsets);

  if (!ok_avx2 || !ok_avx512 || !ok_off) {
    fprintf(stderr, "verify FAIL (avx2=%d avx512=%d offsets=%d)\n",
            ok_avx2, ok_avx512, ok_off);
    return 1;
  }
  if (verify_only) {
    printf("bitvectors %dx%d verify PASS (avx2=PASS avx512=%s offsets=PASS)\n",
           NUM_BITS, NUM_BITS, have_avx512 ? "PASS" : "SKIP");
    return 0;
  }

  struct timespec live_t0, live_t1, offset_t0, offset_t1;

  clock_gettime(CLOCK_MONOTONIC, &live_t0);
  for (int run = 0; run < RUNS; run++) {
    compute_live_set(&result, vectors, PASSES);
    asm volatile("" : : "m"(result) : "memory");
  }
  clock_gettime(CLOCK_MONOTONIC, &live_t1);

  double live512_sec = 0.0;
  if (have_avx512) {
    struct timespec t512_0, t512_1;
    clock_gettime(CLOCK_MONOTONIC, &t512_0);
    for (int run = 0; run < RUNS; run++) {
      compute_live_set_avx512(&result512, vectors, PASSES, 1);
      asm volatile("" : : "m"(result512) : "memory");
    }
    clock_gettime(CLOCK_MONOTONIC, &t512_1);
    live512_sec = (t512_1.tv_sec - t512_0.tv_sec) +
                  (t512_1.tv_nsec - t512_0.tv_nsec) / 1e9;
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
