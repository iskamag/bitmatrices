#!/bin/bash
set -e

ROCM_LLVM="/opt/rocm/llvm/bin"
CC="hipcc"
MC="${ROCM_LLVM}/llvm-mc"
OBJDUMP="${ROCM_LLVM}/llvm-objdump"
OBJCOPY="${ROCM_LLVM}/llvm-objcopy"
RAW_CO="live_set_asm.raw.co"

# Assemble hand-written kernel
echo "=== Assembling kernel ==="
${MC} -triple amdgcn-amd-amdhsa -mcpu=gfx1030 --filetype=obj \
    -o live_set_asm.o live_set_asm.s

echo "=== Linking to code object ==="
${ROCM_LLVM}/ld.lld -flavor gnu -shared -o "${RAW_CO}" live_set_asm.o

echo "=== Injecting HIP note section ==="
${OBJCOPY} --add-section .note=note_final.bin \
    --set-section-flags .note=alloc,readonly \
    "${RAW_CO}" live_set_asm.co
rm -f "${RAW_CO}"

echo "=== Kernel stats ==="
${OBJDUMP} -d live_set_asm.co | wc -l | xargs echo "Total instructions:"
${OBJDUMP} -d live_set_asm.co | grep -c v_mov_b32_dpp | xargs echo "v_mov_b32_dpp:"
${OBJDUMP} -d live_set_asm.co | grep -c v_or_b32_dpp | xargs echo "v_or_b32_dpp:"
${OBJDUMP} -d live_set_asm.co | grep -c ds_bpermute | xargs echo "ds_bpermute:"
${OBJDUMP} -d live_set_asm.co | grep -c s_waitcnt | xargs echo "s_waitcnt:"
${OBJDUMP} -d live_set_asm.co | grep -c "ds_read_b128\|ds_read_b64\|ds_read_b32" | xargs echo "ds_read:"

echo ""
echo "=== Compiling host driver ==="
${CC} -O3 -o run_asm run_asm.cu

echo ""
echo "=== Running benchmark ==="
./run_asm
