// Single-wave 256x256 live-set peel in Vulkan compute via tart.
//
// One subgroup per workgroup: incoming edges live in VGPRs, and subgroupBallot
// turns each node's incoming-edge test into a bit of the next live mask so the
// active bitmap stays uniform in SGPRs (zero LDS, zero barriers).
//
// Build: make vk  (or vk/build_and_run.sh)
#include <tart/tart.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using Matrix = std::array<uint64_t, 256 * 4>;   // points-to rows, 4 x u64
using Refs = std::array<uint32_t, 256 * 8>;     // pointed-by rows, 8 x u32
using Active = std::array<uint64_t, 4>;

static constexpr int kNodes = 256;
static constexpr int kPasses = 5;

// ---------------------------------------------------------------- kernel ---

// $SG$ and $PASSES$ are textual substitutions; both become compile-time
// constants so the driver unrolls every loop and keeps the matrices in VGPRs.
static const char *kPeelShader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#define PEEL_SG $SG$
#define PEEL_PASSES $PASSES$
#define PEEL_NODES (256 / PEEL_SG)

layout(local_size_x = PEEL_SG) in;

layout(std430, set = 0, binding = 0) readonly buffer RefsBlock { uint refs[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBlock { uint out_words[]; };
layout(std430, set = 0, binding = 2) readonly volatile buffer SeedBlock { uint seed_words[]; };

layout(push_constant) uniform Params { uint runs; };

void main()
{
    const uint lane = gl_LocalInvocationID.x;

    // Coalesced SoA layout: refs[w * 256 + node] so lanes read consecutive dwords.
    uint incoming[PEEL_NODES][8];
    for (uint k = 0; k < PEEL_NODES; ++k)
    {
        const uint node = lane + k * PEEL_SG;
        for (uint w = 0; w < 8; ++w)
            incoming[k][w] = refs[w * 256u + node];
    }

    uint live[8];
    uint checksum_lo = 0u, checksum_hi = 0u;

    // The seed is ~0. Guarded builds read it from a volatile buffer so the peel
    // cannot be hoisted; the next load is issued one iteration early to hide
    // latency behind the peel.
    uint live_seed = $FIRST_SEED$;
    for (uint run = 0; run < runs; ++run)
    {
        const uint next_seed = $NEXT_SEED$;
        for (uint w = 0; w < 8; ++w)
            live[w] = live_seed;
        live_seed = next_seed;

        for (uint p = 0; p < PEEL_PASSES; ++p)
        {
            uint hit[PEEL_NODES];
            for (uint k = 0; k < PEEL_NODES; ++k)
                hit[k] = 0u;

            // Interleaved dot products hide the v_and/v_or chain latency.
            for (uint w = 0; w < 8; ++w)
                for (uint k = 0; k < PEEL_NODES; ++k)
                    hit[k] |= incoming[k][w] & live[w];

            uint next[8];
            for (uint k = 0; k < PEEL_NODES; ++k)
            {
                const uvec4 ballot = subgroupBallot(hit[k] != 0u);
#if PEEL_SG == 64
                next[2u * k]      = ballot.x;
                next[2u * k + 1u] = ballot.y;
#else
                next[k] = ballot.x;
#endif
            }

            // Starting from all ones the peel is a descending chain, so the
            // old mask need not be retained.
            for (uint w = 0; w < 8; ++w)
                live[w] = next[w];
        }

        checksum_lo ^= live[0] ^ live[2] ^ live[4] ^ live[6] ^ run;
        checksum_hi ^= live[1] ^ live[3] ^ live[5] ^ live[7];
    }

    if (lane == 0u)
    {
        for (uint w = 0; w < 8; ++w)
            out_words[w] = live[w];
        out_words[8] = checksum_lo;
        out_words[9] = checksum_hi;
    }
}
)GLSL";

static std::string expand(const std::string &tpl, const std::string &token,
                          const std::string &value)
{
    std::string out = tpl;
    for (size_t at = out.find(token); at != std::string::npos; at = out.find(token, at))
        out.replace(at, token.size(), value);
    return out;
}

static std::string peel_source(unsigned subgroup_size, unsigned passes, bool guarded)
{
    std::string src = expand(kPeelShader, "$SG$", std::to_string(subgroup_size));
    src = expand(src, "$PASSES$", std::to_string(passes));
    src = expand(src, "$FIRST_SEED$", guarded ? "seed_words[0]" : "0xffffffffu");
    return expand(src, "$NEXT_SEED$",
                  guarded ? "seed_words[(run + 1u) & 31u]" : "0xffffffffu");
}

// ----------------------------------------------------------------- graphs ---

static uint32_t random_word(uint32_t &state)
{ state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }

static void edge(Matrix &rows, int from, int to)
{ rows[from * 4 + to / 64] |= uint64_t(1) << (to % 64); }

static Matrix transpose(const Matrix &rows)
{
    Matrix refs{};
    for (int i = 0; i < kNodes; ++i)
        for (int j = 0; j < kNodes; ++j)
            if ((rows[i * 4 + j / 64] >> (j % 64)) & 1) edge(refs, j, i);
    return refs;
}

// Pack pointed-by u64 rows into coalesced SoA u32 layout: out[w * 256 + node].
static Refs refs_words(const Matrix &refs)
{
    Refs out{};
    for (int node = 0; node < kNodes; ++node) {
        for (int w64 = 0; w64 < 4; ++w64) {
            uint64_t v = refs[node * 4 + w64];
            out[(2 * w64 + 0) * kNodes + node] = uint32_t(v);
            out[(2 * w64 + 1) * kNodes + node] = uint32_t(v >> 32);
        }
    }
    return out;
}

static Active reference(const Matrix &rows, int passes)
{
    Active active; active.fill(~uint64_t(0));
    for (int p = 0; p < passes; ++p) {
        Active next{};
        for (int i = 0; i < kNodes; ++i)
            if ((active[i / 64] >> (i % 64)) & 1)
                for (int w = 0; w < 4; ++w) next[w] |= rows[i * 4 + w];
        for (int w = 0; w < 4; ++w) active[w] &= next[w];
    }
    return active;
}

static Matrix graph(int kind, uint32_t seed)
{
    Matrix rows{};
    for (int i = 0; i < kNodes; ++i) {
        if (kind == 1) edge(rows, i, i);
        if (kind == 2) edge(rows, i, (i + 1) % kNodes);
        if (kind == 3 && i < 255) edge(rows, i, i + 1);
        if (kind == 4 && i > 0) edge(rows, i, i - 1);
        if (kind == 5) for (int w = 0; w < 4; ++w) rows[i * 4 + w] = ~uint64_t(0);
        if (kind == 6) for (int j = 0; j < 8; ++j) edge(rows, i, random_word(seed) % (i + 1));
        if (kind == 7 || kind == 8)
            for (int j = 0; j < (kind == 7 ? 2 : 32); ++j) edge(rows, i, random_word(seed) % kNodes);
    }
    return rows;
}

// Graph classes 6..9 match the benchmark suite (triangular, sparse, dense, root-pinned).
static Matrix research_graph(int kind, uint32_t seed)
{
    Matrix rows = graph(kind < 9 ? kind : 0, seed);
    if (kind == 9) {
        srand(seed);
        for (int i = 0; i < kNodes; ++i) {
            int count = 0, limit = std::min(8, i + 1);
            while (count < limit) {
                int j = rand() % (i + 1);
                uint64_t mask = uint64_t(1) << (j % 64);
                if (!(rows[i * 4 + j / 64] & mask)) { edge(rows, i, j); ++count; }
            }
            edge(rows, i, 255);
        }
    }
    if (kind == 10)  // permuted acyclic chain crossing every bitmap word
        for (int i = 0; i < 255; ++i) edge(rows, (i * 73) % kNodes, ((i + 1) * 73) % kNodes);
    if (kind == 11) {  // dense arbitrary bit patterns, including zero words
        uint32_t state = seed;
        for (int i = 0; i < kNodes; ++i)
            for (int w = 0; w < 4; ++w)
                if (random_word(state) & 1) {
                    uint64_t lo = random_word(state), hi = random_word(state);
                    rows[i * 4 + w] = lo | (hi << 32);
                }
    }
    return rows;
}

// ------------------------------------------------------------------ setup ---

struct Peel
{
    tart::device_ptr device;
    tart::buffer_ptr refs, out, seed;
    std::array<tart::pipeline_ptr, kPasses + 1> pipelines;  // by pass count

    static constexpr size_t kOutWords = 10;  // 8 live words + 2 checksum words

    Peel(const tart::device_ptr &dev, unsigned sg, uint32_t req_sg, bool guarded) : device(dev)
    {
        refs = device->allocateBuffer(256 * 8 * sizeof(uint32_t));
        out = device->allocateBuffer(kOutWords * sizeof(uint32_t));
        seed = device->allocateBuffer(32 * sizeof(uint32_t));
        std::vector<uint32_t> ones(32, ~uint32_t(0));
        seed->copyIn(ones.data(), ones.size() * sizeof(uint32_t));

        for (unsigned passes = 1; passes <= kPasses; ++passes) {
            auto module = device->compileGLSL(peel_source(sg, passes, guarded));
            pipelines[passes] = device->createPipeline(module, "main", {}, {}, req_sg);
        }
    }

    void load(const Matrix &pointed_by)
    {
        Refs words = refs_words(pointed_by);
        refs->copyIn(words.data(), words.size() * sizeof(uint32_t));
    }

    void dispatch(unsigned passes, uint32_t runs)
    {
        std::vector<uint8_t> params(sizeof(uint32_t));
        std::memcpy(params.data(), &runs, sizeof(uint32_t));
        device->enqueuePipeline(pipelines[passes], {1, 1, 1}, {refs, out, seed}, params);
        device->sync();
    }

    std::array<uint32_t, kOutWords> read_back()
    {
        std::array<uint32_t, kOutWords> words{};
        out->copyOut(words.data(), words.size() * sizeof(uint32_t));
        return words;
    }
};

struct Checksum { uint32_t lo, hi; };

static Checksum checksum_of(const Active &expected, uint32_t runs)
{
    // Mirrors the kernel's checksum: XOR of the low u32s of every live word,
    // XOR of the high u32s, and the repetition index mixed into the low half.
    uint32_t lo = 0, hi = 0;
    for (uint64_t word : expected) {
        lo ^= uint32_t(word);
        hi ^= uint32_t(word >> 32);
    }
    Checksum sum{0, 0};
    for (uint32_t r = 0; r < runs; ++r) {
        sum.lo ^= lo ^ r;
        sum.hi ^= hi;
    }
    return sum;
}

static bool check_result(const std::array<uint32_t, Peel::kOutWords> &got,
                         const Active &expected, const Checksum &sum, const char *where)
{
    Active active{};
    for (int w = 0; w < 4; ++w)
        active[w] = uint64_t(got[2 * w]) | (uint64_t(got[2 * w + 1]) << 32);
    if (active == expected && got[8] == sum.lo && got[9] == sum.hi)
        return true;
    fprintf(stderr, "%s: mismatch\n", where);
    for (int w = 0; w < 4; ++w)
        fprintf(stderr, "  word %d: %016lx expected %016lx\n",
                w, (unsigned long)active[w], (unsigned long)expected[w]);
    fprintf(stderr, "  checksum %08x%08x expected %08x%08x\n",
            got[9], got[8], sum.hi, sum.lo);
    fprintf(stderr, "  raw:");
    for (uint32_t word : got) fprintf(stderr, " %08x", word);
    fprintf(stderr, "\n");
    return false;
}

// ------------------------------------------------------------ verify/bench ---

static int verify(Peel &peel)
{
    int cases = 0;
    for (int kind = 0; kind < 12; ++kind)
        for (uint32_t seed = 1; seed <= (kind >= 6 ? 32u : 1u); ++seed) {
            Matrix rows = research_graph(kind, seed);
            peel.load(transpose(rows));
            for (unsigned passes = 1; passes <= kPasses; ++passes) {
                Active expected = reference(rows, passes);
                for (uint32_t runs : {1u, 2u, 17u}) {
                    peel.dispatch(passes, runs);
                    char where[64];
                    snprintf(where, sizeof(where), "kind=%d seed=%u passes=%u runs=%u",
                             kind, seed, passes, runs);
                    if (!check_result(peel.read_back(), expected, checksum_of(expected, runs), where))
                        return 1;
                }
                ++cases;
            }
        }
    printf("PASS: %d graph/pass cases x 3 repetition counts, all 256 bits\n", cases);
    return 0;
}

static void bench(Peel &peel, uint32_t runs)
{
    static const char *names[] = {"triangular", "sparse", "dense", "root-pinned"};
    printf("Median of 7 warmed samples; loads amortized.\n");
    printf("%-13s %-12s %10s %10s\n", "graph", "kernel", "ns/run", "ns/pass");
    for (int kind = 6; kind < 10; ++kind) {
        Matrix rows = research_graph(kind, kind == 9 ? 42 : 1);
        Active expected = reference(rows, kPasses);
        Checksum sum = checksum_of(expected, runs);
        peel.load(transpose(rows));
        peel.dispatch(kPasses, 1000);

        std::vector<double> samples;
        for (int sample = 0; sample < 7; ++sample) {
            auto start = std::chrono::steady_clock::now();
            peel.dispatch(kPasses, runs);
            auto stop = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::nano>(stop - start).count() / runs);
            if (!check_result(peel.read_back(), expected, sum, names[kind - 6]))
                exit(1);
        }
        std::sort(samples.begin(), samples.end());
        printf("%-13s %-12s %10.1f %10.1f\n", names[kind - 6], "scalar",
               samples[3], samples[3] / kPasses);
        fflush(stdout);
    }
}

static int run(int argc, char **argv);

int main(int argc, char **argv)
{
    try {
        return run(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "exception: %s\n", e.what());
        return 2;
    }
}

static int run(int argc, char **argv)
{
    uint32_t runs = 128000;
    uint32_t forced_sg = 0;
    bool verify_only = false;
    bool guarded = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) { verify_only = true; continue; }
        if (strcmp(argv[i], "--unguarded") == 0) { guarded = false; continue; }
        if (strncmp(argv[i], "--sg=", 5) == 0) {
            char *end = nullptr;
            long v = strtol(argv[i] + 5, &end, 10);
            if (*end || (v != 32 && v != 64)) {
                fprintf(stderr, "invalid --sg value (expected 32 or 64)\n");
                return 1;
            }
            forced_sg = uint32_t(v);
            continue;
        }
        char *end = nullptr;
        long value = strtol(argv[i], &end, 10);
        if (*end || value < 1 || value > 100000000) {
            fprintf(stderr, "usage: %s [runs] [--sg=32|64] [--verify-only] [--unguarded]\n", argv[0]);
            return 1;
        }
        runs = uint32_t(value);
    }

    tart::Instance instance;
    if (instance.getNumDevices() == 0) { fprintf(stderr, "no Vulkan device\n"); return 1; }
    tart::device_ptr device = instance.getDevice(0);
    const auto &meta = device->getMetadata();
    unsigned sg = forced_sg ? forced_sg : meta.subgroupSize;
    uint32_t req_sg = 0;
    if (forced_sg) {
        if (!meta.subgroupSizeControl) {
            fprintf(stderr, "device does not support VK_EXT_subgroup_size_control\n");
            return 1;
        }
        if (forced_sg < meta.minSubgroupSize || forced_sg > meta.maxSubgroupSize) {
            fprintf(stderr, "requested subgroup size %u outside device range [%u, %u]\n",
                    forced_sg, meta.minSubgroupSize, meta.maxSubgroupSize);
            return 1;
        }
        req_sg = forced_sg;
    } else if (meta.subgroupSizeControl &&
               sg >= meta.minSubgroupSize && sg <= meta.maxSubgroupSize) {
        req_sg = sg;
    }
    if (sg != 32 && sg != 64) {
        fprintf(stderr, "unsupported subgroup size %u (need 32 or 64)\n", sg);
        return 1;
    }
    printf("%s, subgroup size %u%s, vulkan %u.%u\n", meta.name().c_str(), sg,
           req_sg ? " (required)" : "",
           VK_VERSION_MAJOR(meta.physicalDeviceProperties.apiVersion),
           VK_VERSION_MINOR(meta.physicalDeviceProperties.apiVersion));

    if (!guarded)
        printf("--unguarded: repetition peel is loop-invariant; check the ISA to be "
               "sure the driver kept it in the loop\n");
    Peel peel(device, sg, req_sg, guarded);
    int rc = verify(peel);
    if (rc == 0 && !verify_only)
        bench(peel, runs);
    return rc;
}
