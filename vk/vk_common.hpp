// Shared CLI, device/subgroup setup, and median-of-7 timing for vk/*.cpp.
#pragma once

#include <tart/tart.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

struct VkArgs
{
    uint32_t runs;
    uint32_t forced_sg = 0;
    bool verify_only = false;
    bool guarded = true;
};

static inline bool parse_vk_args(int argc, char **argv, VkArgs &out, bool allow_unguarded = false)
{
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) { out.verify_only = true; continue; }
        if (allow_unguarded && strcmp(argv[i], "--unguarded") == 0) { out.guarded = false; continue; }
        if (strncmp(argv[i], "--sg=", 5) == 0) {
            char *end = nullptr;
            long v = strtol(argv[i] + 5, &end, 10);
            if (*end || (v != 32 && v != 64)) {
                fprintf(stderr, "invalid --sg value (expected 32 or 64)\n");
                return false;
            }
            out.forced_sg = uint32_t(v);
            continue;
        }
        char *end = nullptr;
        long value = strtol(argv[i], &end, 10);
        if (*end || value < 1 || value > 100000000) {
            fprintf(stderr, "usage: %s [runs] [--sg=32|64] [--verify-only]%s\n",
                    argv[0], allow_unguarded ? " [--unguarded]" : "");
            return false;
        }
        out.runs = uint32_t(value);
    }
    return true;
}

struct VkCtx
{
    tart::Instance inst;
    tart::device_ptr dev;
    unsigned sg = 0;
    uint32_t req_sg = 0;
    std::string name;
    uint32_t api_major = 0, api_minor = 0;
};

static inline bool init_vk_ctx(VkCtx &ctx, uint32_t forced_sg)
{
    if (ctx.inst.getNumDevices() == 0) {
        fprintf(stderr, "no Vulkan device\n");
        return false;
    }
    ctx.dev = ctx.inst.getDevice(0);
    const auto &meta = ctx.dev->getMetadata();
    ctx.sg = forced_sg ? forced_sg : meta.subgroupSize;
    if (forced_sg) {
        if (!meta.subgroupSizeControl) {
            fprintf(stderr, "device does not support VK_EXT_subgroup_size_control\n");
            return false;
        }
        if (forced_sg < meta.minSubgroupSize || forced_sg > meta.maxSubgroupSize) {
            fprintf(stderr, "requested subgroup size %u outside device range [%u, %u]\n",
                    forced_sg, meta.minSubgroupSize, meta.maxSubgroupSize);
            return false;
        }
        ctx.req_sg = forced_sg;
    } else if (meta.subgroupSizeControl &&
               ctx.sg >= meta.minSubgroupSize && ctx.sg <= meta.maxSubgroupSize) {
        ctx.req_sg = ctx.sg;
    }
    if (ctx.sg != 32 && ctx.sg != 64) {
        fprintf(stderr, "unsupported subgroup size %u (need 32 or 64)\n", ctx.sg);
        return false;
    }
    ctx.name = meta.name();
    ctx.api_major = VK_VERSION_MAJOR(meta.physicalDeviceProperties.apiVersion);
    ctx.api_minor = VK_VERSION_MINOR(meta.physicalDeviceProperties.apiVersion);
    return true;
}

static inline std::string vk_expand(const std::string &tpl, const std::string &tok,
                                    const std::string &val)
{
    std::string s = tpl;
    for (size_t p = s.find(tok); p != std::string::npos; p = s.find(tok, p))
        s.replace(p, tok.size(), val);
    return s;
}

static inline uint32_t vk_xorshift(uint32_t &s)
{ s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

template <class Fn>
static inline double vk_bench_median_ns(uint32_t runs, Fn &&dispatch_runs)
{
    dispatch_runs(1000u);
    std::vector<double> samples;
    for (int s = 0; s < 7; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        dispatch_runs(runs);
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / runs);
    }
    std::sort(samples.begin(), samples.end());
    return samples[3];
}
