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
# c/*.c are built generically by the wildcard rule below; offset_table.c is
# excluded because it is size-adaptive (8-bit vs 16-bit segment LUT) and built
# explicitly at both sizes.
C_SRCS := $(filter-out c/offset_table.c,$(wildcard c/*.c))
C_BINS := $(patsubst c/%.c,$(BUILD)/c/%,$(C_SRCS))

$(BUILD)/c/%: c/%.c | $(BUILD)/c
	$(CC) $(CFLAGS) -o $@ $<

# Offset table: adaptive segment LUT, built at both sizes
#   256 -> 8-bit segments (~4 KB LUT, fits L1)
#   512 -> 16-bit segments (2 MB LUT, scales to 1024x1024)
$(BUILD)/c/offset_table_256: c/offset_table.c | $(BUILD)/c
	$(CC) $(CFLAGS) -DNUM_VECTORS=256 -DBITS=256 -o $@ $<
$(BUILD)/c/offset_table_512: c/offset_table.c | $(BUILD)/c
	$(CC) $(CFLAGS) -DNUM_VECTORS=512 -DBITS=512 -o $@ $<

c: $(C_BINS) $(BUILD)/c/offset_table_256 $(BUILD)/c/offset_table_512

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

# Offset table 256 and 512 variants
$(BUILD)/hip/offset_table_hip_256: hip/offset_table_hip.cu | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -DNUM_VECTORS=256 -DBITS=256 -o $@ $<

$(BUILD)/hip/offset_table_hip_512: hip/offset_table_hip.cu | $(BUILD)/hip
	$(HIPCC) $(HIPFLAGS) -DNUM_VECTORS=512 -DBITS=512 -o $@ $<

hip: $(HIP_BINS) $(BUILD)/hip/run_asm $(BUILD)/hip/offset_table_hip_256 $(BUILD)/hip/offset_table_hip_512

# ---------------------------------------------------------------------------
# Clean
# ---------------------------------------------------------------------------
$(BUILD)/c $(BUILD)/cl $(BUILD)/hip:
	mkdir -p $@

clean:
	rm -rf $(BUILD) $(ASM_CO)
