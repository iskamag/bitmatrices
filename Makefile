.PHONY: all c cl vk clean

BUILD  := build
CC     := gcc
CXX    := g++
CFLAGS := -O3 -march=native

# Vulkan port links against a tart checkout; see vk/build_and_run.sh.
TART_DIR   ?= tart
TART_BUILD ?= tart-build
VKFLAGS    := -std=c++17 -O2 -I$(TART_DIR)/include
VKLDFLAGS  := -L$(TART_BUILD) -Wl,-rpath,$(abspath $(TART_BUILD)) -ltart

all: c cl vk

# ---------------------------------------------------------------------------
# CPU (C)
# ---------------------------------------------------------------------------
# c/*.c are built generically by the wildcard rule below; override matrix size
# with -DNUM_BITS=512 (use `make -B` when changing CFLAGS).
C_SRCS := $(wildcard c/*.c)
C_BINS := $(patsubst c/%.c,$(BUILD)/c/%,$(C_SRCS))

$(BUILD)/c/%: c/%.c c/config.h c/peel.h c/points_to.h | $(BUILD)/c
	$(CC) $(CFLAGS) -o $@ $<

c: $(C_BINS)

# ---------------------------------------------------------------------------
# OpenCL
# ---------------------------------------------------------------------------
$(BUILD)/cl/bitvectors_opencl: cl/bitvectors_opencl.c cl/kernel.cl | $(BUILD)/cl
	$(CC) $(CFLAGS) -lOpenCL -o $@ $<

cl: $(BUILD)/cl/bitvectors_opencl

# ---------------------------------------------------------------------------
# Vulkan (single-wave subgroup kernels via tart)
# ---------------------------------------------------------------------------
VK_SRCS := $(wildcard vk/*.cpp)
VK_BINS := $(patsubst vk/%.cpp,$(BUILD)/vk/%,$(VK_SRCS))

$(BUILD)/vk/%: vk/%.cpp vk/vk_common.hpp | $(BUILD)/vk
	$(CXX) $(VKFLAGS) -o $@ $< $(VKLDFLAGS)

vk: $(VK_BINS)

# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------
$(BUILD)/c $(BUILD)/cl $(BUILD)/vk:
	mkdir -p $@

clean:
	rm -rf $(BUILD)
