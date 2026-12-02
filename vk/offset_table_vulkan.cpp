// Single-wave 256-object relocation offset table in Vulkan compute via tart.
//
// Given a 256-bit live mask, out[i] = popcount(dead bits strictly below i).
// Each lane owns 256/SG contiguous bits, computes local dead count with
// bitCount, gets its lane base in ~6 cycles via subgroupExclusiveAdd (zero
// LDS, zero barriers), and emits packed u16 pairs.
//
// Build: make vk
#include "vk_common.hpp"
#include <array>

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
    VkArgs args{256000};
    if (!parse_vk_args(argc, argv, args))
        return 1;
    VkCtx ctx;
    if (!init_vk_ctx(ctx, args.forced_sg))
        return 1;

    printf("%s, subgroup size %u%s, 256-entry offset table\n",
           ctx.name.c_str(), ctx.sg, ctx.req_sg ? " (required)" : "");

    auto live_buf = ctx.dev->allocateBuffer(8 * sizeof(uint32_t));
    auto out_buf = ctx.dev->allocateBuffer((128 + ctx.sg) * sizeof(uint32_t));
    auto guard_buf = ctx.dev->allocateBuffer(32 * sizeof(uint32_t));
    std::vector<uint32_t> zeros(32, 0u);
    guard_buf->copyIn(zeros.data(), zeros.size() * sizeof(uint32_t));

    auto mod = ctx.dev->compileGLSL(vk_expand(kOffsetShader, "$SG$", std::to_string(ctx.sg)));
    auto pipe = ctx.dev->createPipeline(mod, "main", {}, {}, ctx.req_sg);

    auto dispatch = [&](uint32_t n) {
        std::vector<uint8_t> pc(sizeof(uint32_t));
        std::memcpy(pc.data(), &n, sizeof(uint32_t));
        ctx.dev->enqueuePipeline(pipe, {1, 1, 1}, {live_buf, out_buf, guard_buf}, pc);
        ctx.dev->sync();
    };

    std::vector<uint32_t> poison(128 + ctx.sg, 0xa5a5a5a5u);
    uint32_t seed = 0x9e3779b9u;
    for (int t = 0; t < 32; ++t) {
        std::array<uint32_t, 8> live{};
        if (t == 0) live.fill(0u);
        else if (t == 1) live.fill(~0u);
        else for (uint32_t &w : live) w = vk_xorshift(seed);

        auto exp = cpu_offset_table(live);
        live_buf->copyIn(live.data(), live.size() * sizeof(uint32_t));
        for (uint32_t r : {1u, 7u}) {
            out_buf->copyIn(poison.data(), poison.size() * sizeof(uint32_t));
            dispatch(r);
            std::vector<uint32_t> raw(128 + ctx.sg);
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
    if (args.verify_only)
        return 0;

    printf("Median of 7 warmed samples; register-resident (loads/stores amortized).\n");
    printf("%-14s %10.1f ns/run\n", "subgroup_scan", vk_bench_median_ns(args.runs, dispatch));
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
