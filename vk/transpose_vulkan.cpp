// Single-wave 256x256 bitmatrix transpose in Vulkan compute via tart.
//
// Zero LDS, zero barriers:
//   - butterfly: 5-stage 32x32 subgroupShuffleXor bit-transpose (wave64 runs two
//                32x32 tiles in parallel across its two 32-lane halves)
//   - ballot:    32-step subgroupBallot bit extraction per 32-row tile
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
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int kNodes = 256;
static constexpr int kWords32 = kNodes / 32;  // 8 u32 words per 256-bit row
using Matrix32 = std::array<uint32_t, kNodes * kWords32>;

static const char *kButterflyShader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#define T_SG $SG$
#define T_HALVES (T_SG / 32)
#define T_RBLOCKS (8 / T_HALVES)

layout(local_size_x = T_SG) in;

layout(std430, set = 0, binding = 0) readonly buffer InBlock { uint in_mat[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBlock { uint out_mat[]; };
layout(std430, set = 0, binding = 2) readonly volatile buffer GuardBlock { uint guard_words[]; };

layout(push_constant) uniform Params { uint runs; };

uint transpose32(uint v, uint r)
{
    uint p;
    p = subgroupShuffleXor(v, 16u);
    v = ((r & 16u) != 0u) ? ((v & 0xffff0000u) | ((p >> 16u) & 0x0000ffffu))
                          : ((v & 0x0000ffffu) | ((p << 16u) & 0xffff0000u));
    p = subgroupShuffleXor(v, 8u);
    v = ((r & 8u) != 0u)  ? ((v & 0xff00ff00u) | ((p >> 8u)  & 0x00ff00ffu))
                          : ((v & 0x00ff00ffu) | ((p << 8u)  & 0xff00ff00u));
    p = subgroupShuffleXor(v, 4u);
    v = ((r & 4u) != 0u)  ? ((v & 0xf0f0f0f0u) | ((p >> 4u)  & 0x0f0f0f0fu))
                          : ((v & 0x0f0f0f0fu) | ((p << 4u)  & 0xf0f0f0f0u));
    p = subgroupShuffleXor(v, 2u);
    v = ((r & 2u) != 0u)  ? ((v & 0xccccccccu) | ((p >> 2u)  & 0x33333333u))
                          : ((v & 0x33333333u) | ((p << 2u)  & 0xccccccccu));
    p = subgroupShuffleXor(v, 1u);
    v = ((r & 1u) != 0u)  ? ((v & 0xaaaaaaaau) | ((p >> 1u)  & 0x55555555u))
                          : ((v & 0x55555555u) | ((p << 1u)  & 0xaaaaaaaau));
    return v;
}

void main()
{
    const uint lane = gl_LocalInvocationID.x;
    const uint h = lane >> 5u;
    const uint r = lane & 31u;

    uint src[T_RBLOCKS][8];
    for (uint rb = 0u; rb < T_RBLOCKS; ++rb) {
        const uint row = (rb * T_HALVES + h) * 32u + r;
        for (uint cw = 0u; cw < 8u; ++cw)
            src[rb][cw] = in_mat[row * 8u + cw];
    }

    uint dst[T_RBLOCKS][8];
    uint acc = 0u;
    const uint zero_mask = guard_words[0];
    for (uint run = 0u; run < runs; ++run) {
        const uint dep = acc & zero_mask;
        for (uint rb = 0u; rb < T_RBLOCKS; ++rb) {
            for (uint cw = 0u; cw < 8u; ++cw) {
                uint t = transpose32(src[rb][cw] ^ dep, r);
                dst[rb][cw] = t;
                acc ^= t;
            }
        }
        acc ^= run;
    }

    for (uint rb = 0u; rb < T_RBLOCKS; ++rb) {
        const uint out_w = rb * T_HALVES + h;
        for (uint cw = 0u; cw < 8u; ++cw)
            out_mat[(cw * 32u + r) * 8u + out_w] = dst[rb][cw];
    }
    out_mat[256u * 8u + lane] = acc;
}
)GLSL";

static const char *kBallotShader = R"GLSL(
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#define T_SG $SG$
#define T_RBLOCKS (256 / T_SG)

layout(local_size_x = T_SG) in;

layout(std430, set = 0, binding = 0) readonly buffer InBlock { uint in_mat[]; };
layout(std430, set = 0, binding = 1) writeonly buffer OutBlock { uint out_mat[]; };
layout(std430, set = 0, binding = 2) readonly volatile buffer GuardBlock { uint guard_words[]; };

layout(push_constant) uniform Params { uint runs; };

void main()
{
    const uint lane = gl_LocalInvocationID.x;
    const uint h = lane >> 5u;
    const uint r = lane & 31u;

    uint src[T_RBLOCKS][8];
    for (uint rb = 0u; rb < T_RBLOCKS; ++rb) {
        const uint row = rb * T_SG + lane;
        for (uint cw = 0u; cw < 8u; ++cw)
            src[rb][cw] = in_mat[row * 8u + cw];
    }

    uint dst[T_RBLOCKS][8];
    uint acc = 0u;
    const uint zero_mask = guard_words[0];
    for (uint run = 0u; run < runs; ++run) {
        const uint dep = acc & zero_mask;
        for (uint rb = 0u; rb < T_RBLOCKS; ++rb) {
            for (uint cw = 0u; cw < 8u; ++cw) {
                uint v = src[rb][cw] ^ dep;
                uint mine = 0u;
                for (uint b = 0u; b < 32u; ++b) {
                    uvec4 bal = subgroupBallot((v & (1u << b)) != 0u);
                    uint w = (h == 0u) ? bal.x : bal.y;
                    if (r == b)
                        mine = w;
                }
                dst[rb][cw] = mine;
                acc ^= mine;
            }
        }
        acc ^= run;
    }

    for (uint rb = 0u; rb < T_RBLOCKS; ++rb) {
        const uint out_w = (T_SG == 64) ? (rb * 2u + h) : rb;
        for (uint cw = 0u; cw < 8u; ++cw)
            out_mat[(cw * 32u + r) * 8u + out_w] = dst[rb][cw];
    }
    out_mat[256u * 8u + lane] = acc;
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

static Matrix32 make_matrix(uint32_t seed)
{
    Matrix32 m{};
    for (uint32_t &w : m)
        w = xorshift(seed);
    return m;
}

static Matrix32 cpu_transpose(const Matrix32 &in)
{
    Matrix32 out{};
    for (int i = 0; i < kNodes; ++i)
        for (int j = 0; j < kNodes; ++j)
            if ((in[i * kWords32 + (j >> 5)] >> (j & 31)) & 1u)
                out[j * kWords32 + (i >> 5)] |= 1u << (i & 31);
    return out;
}

struct Runner
{
    tart::device_ptr dev;
    tart::buffer_ptr in_buf, out_buf, guard_buf;
    tart::pipeline_ptr pipe;
    unsigned sg;

    Runner(const tart::device_ptr &d, const char *src, unsigned sg_, uint32_t req_sg)
        : dev(d), sg(sg_)
    {
        in_buf = dev->allocateBuffer(kNodes * kWords32 * sizeof(uint32_t));
        out_buf = dev->allocateBuffer((kNodes * kWords32 + sg) * sizeof(uint32_t));
        guard_buf = dev->allocateBuffer(32 * sizeof(uint32_t));
        std::vector<uint32_t> zeros(32, 0u);
        guard_buf->copyIn(zeros.data(), zeros.size() * sizeof(uint32_t));
        auto mod = dev->compileGLSL(expand(src, "$SG$", std::to_string(sg)));
        pipe = dev->createPipeline(mod, "main", {}, {}, req_sg);
    }

    bool verify(Matrix32 in, const Matrix32 &expected, const char *name)
    {
        in_buf->copyIn(in.data(), in.size() * sizeof(uint32_t));
        std::vector<uint32_t> poison(kNodes * kWords32 + sg, 0xa5a5a5a5u);
        for (uint32_t runs : {1u, 7u}) {
            out_buf->copyIn(poison.data(), poison.size() * sizeof(uint32_t));
            std::vector<uint8_t> pc(sizeof(uint32_t));
            std::memcpy(pc.data(), &runs, sizeof(uint32_t));
            dev->enqueuePipeline(pipe, {1, 1, 1}, {in_buf, out_buf, guard_buf}, pc);
            dev->sync();
            std::vector<uint32_t> got(kNodes * kWords32 + sg);
            out_buf->copyOut(got.data(), got.size() * sizeof(uint32_t));
            if (std::memcmp(got.data(), expected.data(), expected.size() * sizeof(uint32_t)) != 0) {
                fprintf(stderr, "FAIL %s (runs=%u)\n", name, runs);
                return false;
            }
        }
        return true;
    }

    double bench(Matrix32 in, uint32_t runs)
    {
        in_buf->copyIn(in.data(), in.size() * sizeof(uint32_t));
        auto run_once = [&](uint32_t n) {
            std::vector<uint8_t> pc(sizeof(uint32_t));
            std::memcpy(pc.data(), &n, sizeof(uint32_t));
            dev->enqueuePipeline(pipe, {1, 1, 1}, {in_buf, out_buf, guard_buf}, pc);
            dev->sync();
        };
        run_once(1000);
        std::vector<double> samples;
        for (int s = 0; s < 7; ++s) {
            auto t0 = std::chrono::steady_clock::now();
            run_once(runs);
            auto t1 = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / runs);
        }
        std::sort(samples.begin(), samples.end());
        return samples[3];
    }
};

static int run_app(int argc, char **argv)
{
    uint32_t runs = 32000;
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

    printf("%s, subgroup size %u%s, 256x256 transpose\n",
           meta.name().c_str(), sg, req_sg ? " (required)" : "");

    Runner butterfly(dev, kButterflyShader, sg, req_sg);
    Runner ballot(dev, kBallotShader, sg, req_sg);

    for (uint32_t seed = 1; seed <= 8; ++seed) {
        Matrix32 in = make_matrix(seed * 2654435761u);
        Matrix32 exp = cpu_transpose(in);
        if (!butterfly.verify(in, exp, "butterfly") || !ballot.verify(in, exp, "ballot"))
            return 1;
    }
    printf("PASS: 8 random 256x256 matrices (65536 bits each), butterfly + ballot\n");
    if (verify_only)
        return 0;

    printf("Median of 7 warmed samples; register-resident (loads/stores amortized).\n");
    Matrix32 in = make_matrix(0x12345678u);
    double ns_bf = butterfly.bench(in, runs);
    double ns_bl = ballot.bench(in, runs);
    printf("%-14s %10.1f ns/run\n", "butterfly", ns_bf);
    printf("%-14s %10.1f ns/run\n", "ballot", ns_bl);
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
