.PHONY: all c cl hip clean

BUILD  := build
CC     := gcc
HIPCC  := hipcc
CFLAGS := -O3 -march=native
HIPFLAGS := -O3 --offload-arch=gfx1030

ROCM_LLVM  := /opt/rocm/llvm/bin
ASM_MC     := $(ROCM_LLVM)/llvm-mc
ASM_LD     := $(ROCM_LLVM)/ld.lld
ASM_OBJCPY := $(ROCM_LLVM)/llvm-objcopy

all: c cl hip

# ---------------------------------------------------------------------------
# CPU (C)
# ---------------------------------------------------------------------------
# c/*.c are built generically by the wildcard rule below; each binary's
# matrix size (and, in offset_table, its segment-LUT width) follows the
# NUM_BITS default in c/config.h unless overridden with -DNUM_BITS=...
C_SRCS := $(wildcard c/*.c)
C_BINS := $(patsubst c/%.c,$(BUILD)/c/%,$(C_SRCS))

$(BUILD)/c/%: c/%.c | $(BUILD)/c
	$(CC) $(CFLAGS) -o $@ $<

c: $(C_BINS)

# ---------------------------------------------------------------------------
# OpenCL
# ---------------------------------------------------------------------------
$(BUILD)/cl/bitvectors_opencl: cl/bitvectors_opencl.c cl/kernel.cl | $(BUILD)/cl
	$(CC) $(CFLAGS) -lOpenCL -o $@ $<

cl: $(BUILD)/cl/bitvectors_opencl

# ---------------------------------------------------------------------------
# HIP
# ---------------------------------------------------------------------------
HIP_SRCS := $(filter-out hip/kernel_stub.cu hip/run_asm.cu,$(wildcard hip/*.cu))
HIP_BINS := $(patsubst hip/%.cu,$(BUILD)/hip/%,$(HIP_SRCS))

$(BUILD)/hip/%: hip/%.cu | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -o $@ $<

# Single-wave scalar-mask kernel. Force matching code generation and ballot
# width; a 64-thread launch alone does not select wave64 on RDNA.
$(BUILD)/hip/live_set_scalar_hip: hip/live_set_scalar_hip.cu hip/live_set_scalar.h | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -mno-wavefrontsize64 -o $@ $<

$(BUILD)/hip/live_set_scalar_hip_wave64: hip/live_set_scalar_hip.cu hip/live_set_scalar.h | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -mwavefrontsize64 -DPEEL_WAVE_SIZE=64 -o $@ $<

.PHONY: hip-scalar hip-scalar-wave64
hip-scalar: $(BUILD)/hip/live_set_scalar_hip
hip-scalar-wave64: $(BUILD)/hip/live_set_scalar_hip_wave64

# Assembly kernel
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
$(BUILD)/c $(BUILD)/cl $(BUILD)/hip:
	mkdir -p $@

clean:
	rm -rf $(BUILD) $(ASM_CO)
