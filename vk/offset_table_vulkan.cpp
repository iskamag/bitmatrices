// Single-wave 256-object relocation offset table in Vulkan compute via tart.
//
// Given a 256-bit live mask, out[i] = popcount(dead bits strictly below i).
// Each lane owns 256/SG contiguous bits, computes local dead count with
// bitCount, gets its lane base in ~6 cycles via subgroupExclusiveAdd (zero
// LDS, zero barriers), and emits packed u16 pairs.
//
// Build: make vk
#include <tart/tart.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr int kNodes = 256;

static const char *kOffsetShader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#define O_SG $SG$
#define O_PER_LANE (256 / O_SG)
#define O_PAIRS (O_PER_LANE / 2)

layout(local_size_x = O_SG) in;

layout(std430, set = 0, binding = 0) readonly buffer LiveBlock { uint live_words[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBlock { uint out_pairs[]; };
layout(std430, set = 0, binding = 2) readonly volatile buffer GuardBlock { uint guard_words[]; };

layout(push_constant) uniform Params { uint runs; };

void main()
{
    const uint lane = gl_LocalInvocationID.x;
    const uint bit0 = lane * O_PER_LANE;
    const uint word_idx = bit0 >> 5u;
    const uint bit_off = bit0 & 31u;
    const uint slice_mask = (1u << O_PER_LANE) - 1u;

    const uint live_word = live_words[word_idx];
    const uint zero_mask = guard_words[0];
    uint pairs[O_PAIRS];
    uint acc = 0u;

    for (uint run = 0u; run < runs; ++run) {
        const uint dead = (~(live_word ^ (acc & zero_mask)) >> bit_off) & slice_mask;
        uint running = subgroupExclusiveAdd(uint(bitCount(dead)));
        for (uint p = 0u; p < O_PAIRS; ++p) {
            uint d0 = (dead >> (2u * p)) & 1u;
            uint d1 = (dead >> (2u * p + 1u)) & 1u;
            uint o0 = running;
            running += d0;
            uint o1 = running;
            running += d1;
            uint packed = (o0 & 0xffffu) | ((o1 & 0xffffu) << 16u);
            pairs[p] = packed;
            acc ^= packed;
        }
        acc ^= run;
    }

    const uint out_base = lane * O_PAIRS;
    for (uint p = 0u; p < O_PAIRS; ++p)
        out_pairs[out_base + p] = pairs[p];
    out_pairs[128u + lane] = acc;
}
)GLSL";

static std::string expand(const std::string &tpl, const std::string &tok, const std::string &val)
{
    std::string s = tpl;
    for (size_t p = s.find(tok); p != std::string::npos; p = s.find(tok, p))
        s.replace(p, tok.size(), val);
    return s;
}

static uint32_t xorshift(uint32_t &s)
{ s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

static std::array<uint16_t, kNodes> cpu_offset_table(const std::array<uint32_t, 8> &live)
{
    std::array<uint16_t, kNodes> out{};
    uint16_t dead = 0;
    for (int i = 0; i < kNodes; ++i) {
        out[i] = dead;
        if (!((live[i >> 5] >> (i & 31)) & 1u))
            dead++;
    }
    return out;
}

static int run_app(int argc, char **argv)
{
    uint32_t runs = 256000;
    uint32_t forced_sg = 0;
    bool verify_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) { verify_only = true; continue; }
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
            fprintf(stderr, "usage: %s [runs] [--sg=32|64] [--verify-only]\n", argv[0]);
            return 1;
        }
        runs = uint32_t(value);
    }

    tart::Instance inst;
    if (inst.getNumDevices() == 0) { fprintf(stderr, "no Vulkan device\n"); return 1; }
    auto dev = inst.getDevice(0);
    const auto &meta = dev->getMetadata();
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
    if (sg != 32 && sg != 64) { fprintf(stderr, "unsupported sg %u\n", sg); return 1; }

    printf("%s, subgroup size %u%s, 256-entry offset table\n",
           meta.name().c_str(), sg, req_sg ? " (required)" : "");

    auto live_buf = dev->allocateBuffer(8 * sizeof(uint32_t));
    auto out_buf = dev->allocateBuffer((128 + sg) * sizeof(uint32_t));
    auto guard_buf = dev->allocateBuffer(32 * sizeof(uint32_t));
    std::vector<uint32_t> zeros(32, 0u);
    guard_buf->copyIn(zeros.data(), zeros.size() * sizeof(uint32_t));

    auto mod = dev->compileGLSL(expand(kOffsetShader, "$SG$", std::to_string(sg)));
    auto pipe = dev->createPipeline(mod, "main", {}, {}, req_sg);

    auto dispatch = [&](uint32_t n) {
        std::vector<uint8_t> pc(sizeof(uint32_t));
        std::memcpy(pc.data(), &n, sizeof(uint32_t));
        dev->enqueuePipeline(pipe, {1, 1, 1}, {live_buf, out_buf, guard_buf}, pc);
        dev->sync();
    };

    std::vector<uint32_t> poison(128 + sg, 0xa5a5a5a5u);
    uint32_t seed = 0x9e3779b9u;
    for (int t = 0; t < 32; ++t) {
        std::array<uint32_t, 8> live{};
        if (t == 0) live.fill(0u);
        else if (t == 1) live.fill(~0u);
        else for (uint32_t &w : live) w = xorshift(seed);

        auto exp = cpu_offset_table(live);
        live_buf->copyIn(live.data(), live.size() * sizeof(uint32_t));
        for (uint32_t r : {1u, 7u}) {
            out_buf->copyIn(poison.data(), poison.size() * sizeof(uint32_t));
            dispatch(r);
            std::vector<uint32_t> raw(128 + sg);
            out_buf->copyOut(raw.data(), raw.size() * sizeof(uint32_t));
            std::array<uint16_t, kNodes> got{};
            std::memcpy(got.data(), raw.data(), sizeof(got));
            if (got != exp) {
                fprintf(stderr, "FAIL test %d (runs=%u)\n", t, r);
                return 1;
            }
        }
    }
    printf("PASS: 32 live-mask cases x 2 run counts (all-dead, all-live, 30 random)\n");
    if (verify_only)
        return 0;

    printf("Median of 7 warmed samples; register-resident (loads/stores amortized).\n");
    dispatch(1000);
    std::vector<double> samples;
    for (int s = 0; s < 7; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        dispatch(runs);
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / runs);
    }
    std::sort(samples.begin(), samples.end());
    printf("%-14s %10.1f ns/run\n", "subgroup_scan", samples[3]);
    return 0;
}

int main(int argc, char **argv)
{
    try {
        return run_app(argc, argv);
    } catch (const std::exception &e) {
        fprintf(stderr, "exception: %s\n", e.what());
        return 2;
    }
}
