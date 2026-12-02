.PHONY: all c cl hip vk clean

BUILD  := build
CC     := gcc
CXX    := g++
HIPCC  := hipcc
CFLAGS := -O3 -march=native
HIPFLAGS := -O3 --offload-arch=gfx1030

# Vulkan port links against a tart checkout; see vk/build_and_run.sh.
TART_DIR   ?= tart
TART_BUILD ?= tart-build
VKFLAGS    := -std=c++17 -O2 -I$(TART_DIR)/include
VKLDFLAGS  := -L$(TART_BUILD) -Wl,-rpath,$(TART_BUILD) -ltart

ROCM_LLVM  := /opt/rocm/llvm/bin
ASM_MC     := $(ROCM_LLVM)/llvm-mc
ASM_LD     := $(ROCM_LLVM)/ld.lld
ASM_OBJCPY := $(ROCM_LLVM)/llvm-objcopy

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
# Vulkan (single-wave subgroup ballot port in vk/peel_vulkan.cpp)
# ---------------------------------------------------------------------------
$(BUILD)/vk/peel_vulkan: vk/peel_vulkan.cpp | $(BUILD)/vk
	$(CXX) $(VKFLAGS) -o $@ $< $(VKLDFLAGS)

vk: $(BUILD)/vk/peel_vulkan

# ---------------------------------------------------------------------------
# HIP (legacy)
# ---------------------------------------------------------------------------
HIP_SRCS := $(filter-out hip/kernel_stub.cu hip/run_asm.cu,$(wildcard hip/*.cu))
HIP_BINS := $(patsubst hip/%.cu,$(BUILD)/hip/%,$(HIP_SRCS))

$(BUILD)/hip/%: hip/%.cu | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -o $@ $<

ASM_CO := live_set_asm.co

$(ASM_CO): hip/live_set_asm.s hip/live_set_dpp_reduce.inc hip/live_set_passes.inc | $(BUILD)/hip
	$(ASM_MC) -triple amdgcn-amd-amdhsa -mcpu=gfx1030 --filetype=obj \
		-o $(BUILD)/hip/live_set_asm.o $<
	$(ASM_LD) -flavor gnu -shared -o $(BUILD)/hip/live_set_asm.raw.co $(BUILD)/hip/live_set_asm.o
	$(ASM_OBJCPY) --add-section .note=hip/note_final.bin \
		--set-section-flags .note=alloc,readonly \
		$(BUILD)/hip/live_set_asm.raw.co $(ASM_CO)
	rm -f $(BUILD)/hip/live_set_asm.raw.co

$(BUILD)/hip/run_asm: hip/run_asm.cu $(ASM_CO) | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -o $@ $<

hip: $(HIP_BINS) $(BUILD)/hip/run_asm

# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------
$(BUILD)/c $(BUILD)/cl $(BUILD)/hip $(BUILD)/vk:
	mkdir -p $@

clean:
	rm -rf $(BUILD) $(ASM_CO)
