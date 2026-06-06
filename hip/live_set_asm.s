	.amdgcn_target "amdgcn-amd-amdhsa--gfx1030"
	.amdhsa_code_object_version 6
	.text

	.protected	_Z18live_set_v_asm_hipPKmPmi
	.globl	_Z18live_set_v_asm_hipPKmPmi
	.p2align	8
	.type	_Z18live_set_v_asm_hipPKmPmi,@function

_Z18live_set_v_asm_hipPKmPmi:

	/* Load kernel args */
	s_load_dwordx2 s[0:1], s[4:5], 0x0	; s[0:1] = graph_ptr
	s_load_dwordx2 s[2:3], s[4:5], 0x8	; s[2:3] = results_ptr
	s_load_dword s11, s[4:5], 0x10		; s11 = num_runs
	s_waitcnt lgkmcnt(0)

	/* Per-lane constants */
	v_lshlrev_b32_e32 v1, 8, v0		; v1 = lane_id * 256
	v_lshrrev_b32_e32 v2, 3, v0		; v2 = lane_id >> 3
	v_lshlrev_b32_e32 v3, 3, v0		; v3 = lane_id * 8
	v_and_b32_e32 v3, 63, v3		; v3 = bit_offset

	/* LDS load */
	v_lshlrev_b32_e32 v20, 2, v0		; v20 = lane_id * 4
	v_or_b32_e64 v21, v0, 0xffffffe0	; v21 = loop counter
	v_add_co_u32 v22, s9, s0, v20
	v_add_co_ci_u32_e64 v23, null, s1, 0, s9
	s_mov_b32 s10, 0

.Lloop_lds:
	global_load_dword v24, v[22:23], off
	v_add_nc_u32_e32 v21, 32, v21
	v_add_co_u32 v22, vcc_lo, 0x80, v22
	v_add_co_ci_u32_e64 v23, null, 0, v23, vcc_lo
	v_cmp_lt_u32_e64 s9, 0x7df, v21
	s_or_b32 s10, s9, s10
	s_waitcnt vmcnt(0)
	ds_write_b32 v20, v24
	v_add_nc_u32_e32 v20, 0x80, v20
	s_andn2_b32 exec_lo, exec_lo, s10
	s_cbranch_execnz .Lloop_lds
	s_or_b32 exec_lo, exec_lo, s10
	s_waitcnt lgkmcnt(0)

	/* Main loop */
	s_mov_b64 s[6:7], 0
	s_mov_b32 s13, 0x76543210
	s_mov_b32 s14, 0xfedcba98
	v_cmp_eq_u32_e32 vcc_lo, 0, v0
	s_cmp_lt_i32 s11, 1
	s_cbranch_scc1 .Lepilogue

.Lpass0:
	/* Zero accumulators */
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0

	/* 4-buffer pass 0: hide LDS latency with a deeper prefetch window */
	ds_read_b128 v[20:23], v1 offset:0
	ds_read_b128 v[24:27], v1 offset:16
	ds_read_b128 v[32:35], v1 offset:32
	ds_read_b128 v[36:39], v1 offset:48
	ds_read_b128 v[40:43], v1 offset:64
	ds_read_b128 v[44:47], v1 offset:80
	ds_read_b128 v[48:51], v1 offset:96
	ds_read_b128 v[52:55], v1 offset:112
	s_waitcnt lgkmcnt(4)
	v_or_b32_e32 v12, v12, v20
	v_or_b32_e32 v13, v13, v21
	v_or_b32_e32 v14, v14, v22
	v_or_b32_e32 v15, v15, v23
	v_or_b32_e32 v16, v16, v24
	v_or_b32_e32 v17, v17, v25
	v_or_b32_e32 v18, v18, v26
	v_or_b32_e32 v19, v19, v27
	ds_read_b128 v[20:23], v1 offset:128
	ds_read_b128 v[24:27], v1 offset:144
	s_waitcnt lgkmcnt(4)
	v_or_b32_e32 v12, v12, v32
	v_or_b32_e32 v13, v13, v33
	v_or_b32_e32 v14, v14, v34
	v_or_b32_e32 v15, v15, v35
	v_or_b32_e32 v16, v16, v36
	v_or_b32_e32 v17, v17, v37
	v_or_b32_e32 v18, v18, v38
	v_or_b32_e32 v19, v19, v39
	ds_read_b128 v[32:35], v1 offset:160
	ds_read_b128 v[36:39], v1 offset:176
	s_waitcnt lgkmcnt(4)
	v_or_b32_e32 v12, v12, v40
	v_or_b32_e32 v13, v13, v41
	v_or_b32_e32 v14, v14, v42
	v_or_b32_e32 v15, v15, v43
	v_or_b32_e32 v16, v16, v44
	v_or_b32_e32 v17, v17, v45
	v_or_b32_e32 v18, v18, v46
	v_or_b32_e32 v19, v19, v47
	ds_read_b128 v[40:43], v1 offset:192
	ds_read_b128 v[44:47], v1 offset:208
	s_waitcnt lgkmcnt(4)
	v_or_b32_e32 v12, v12, v48
	v_or_b32_e32 v13, v13, v49
	v_or_b32_e32 v14, v14, v50
	v_or_b32_e32 v15, v15, v51
	v_or_b32_e32 v16, v16, v52
	v_or_b32_e32 v17, v17, v53
	v_or_b32_e32 v18, v18, v54
	v_or_b32_e32 v19, v19, v55
	ds_read_b128 v[48:51], v1 offset:224
	ds_read_b128 v[52:55], v1 offset:240
	s_waitcnt lgkmcnt(4)
	v_or_b32_e32 v12, v12, v20
	v_or_b32_e32 v13, v13, v21
	v_or_b32_e32 v14, v14, v22
	v_or_b32_e32 v15, v15, v23
	v_or_b32_e32 v16, v16, v24
	v_or_b32_e32 v17, v17, v25
	v_or_b32_e32 v18, v18, v26
	v_or_b32_e32 v19, v19, v27
	s_waitcnt lgkmcnt(2)
	v_or_b32_e32 v12, v12, v32
	v_or_b32_e32 v13, v13, v33
	v_or_b32_e32 v14, v14, v34
	v_or_b32_e32 v15, v15, v35
	v_or_b32_e32 v16, v16, v36
	v_or_b32_e32 v17, v17, v37
	v_or_b32_e32 v18, v18, v38
	v_or_b32_e32 v19, v19, v39
	s_waitcnt lgkmcnt(2)
	v_or_b32_e32 v12, v12, v40
	v_or_b32_e32 v13, v13, v41
	v_or_b32_e32 v14, v14, v42
	v_or_b32_e32 v15, v15, v43
	v_or_b32_e32 v16, v16, v44
	v_or_b32_e32 v17, v17, v45
	v_or_b32_e32 v18, v18, v46
	v_or_b32_e32 v19, v19, v47
	s_waitcnt lgkmcnt(0)
	v_or_b32_e32 v12, v12, v48
	v_or_b32_e32 v13, v13, v49
	v_or_b32_e32 v14, v14, v50
	v_or_b32_e32 v15, v15, v51
	v_or_b32_e32 v16, v16, v52
	v_or_b32_e32 v17, v17, v53
	v_or_b32_e32 v18, v18, v54
	v_or_b32_e32 v19, v19, v55

	/* Wave reduction for pass 0 */
	.include "live_set_dpp_reduce.inc"

	/* Pass 0 seeds the active mask */
	v_mov_b32_e32 v4, v12
	v_mov_b32_e32 v5, v13
	v_mov_b32_e32 v6, v14
	v_mov_b32_e32 v7, v15
	v_mov_b32_e32 v8, v16
	v_mov_b32_e32 v9, v17
	v_mov_b32_e32 v10, v18
	v_mov_b32_e32 v11, v19

	/* Passes 1-4 */
	.include "live_set_passes.inc"

	/* Checksum: a0 ^ a1 ^ a2 ^ a3 ^ run */
	v_xor_b32_e32 v30, v4, v6
	v_xor_b32_e32 v31, v5, v7
	v_xor_b32_e32 v30, v30, v8
	v_xor_b32_e32 v31, v31, v9
	v_xor_b32_e32 v30, v30, v10
	v_xor_b32_e32 v31, v31, v11
	v_mov_b32_e64 v28, s6
	v_mov_b32_e64 v29, s7
	v_xor_b32_e32 v30, v30, v28
	v_xor_b32_e32 v31, v31, v29

	/* Increment run counter */
	s_add_u32 s6, s6, 1
	s_addc_u32 s7, s7, 0
	s_cmp_eq_u32 s6, s11
	s_cbranch_scc1 .Lepilogue
	s_branch .Lpass0

.Lepilogue:
	v_cmp_eq_u32_e64 s9, v0, 0
	s_and_saveexec_b32 s10, s9
	s_cbranch_execz .Lend
	v_mov_b32_e64 v1, s2
	v_mov_b32_e64 v2, s3
	global_store_dwordx2 v[1:2], v[30:31], off
	s_waitcnt vmcnt(0)

.Lend:
	s_or_b32 exec_lo, exec_lo, s10
	s_endpgm

	.size	_Z18live_set_v_asm_hipPKmPmi, .Lend-_Z18live_set_v_asm_hipPKmPmi

	.set _Z18live_set_v_asm_hipPKmPmi.num_vgpr, 58
	.set _Z18live_set_v_asm_hipPKmPmi.num_agpr, 0
	.set _Z18live_set_v_asm_hipPKmPmi.numbered_sgpr, 15
	.set _Z18live_set_v_asm_hipPKmPmi.num_named_barrier, 0
	.set _Z18live_set_v_asm_hipPKmPmi.private_seg_size, 0
	.set _Z18live_set_v_asm_hipPKmPmi.uses_vcc, 1
	.set _Z18live_set_v_asm_hipPKmPmi.uses_flat_scratch, 0
	.set _Z18live_set_v_asm_hipPKmPmi.has_dyn_sized_stack, 0
	.set _Z18live_set_v_asm_hipPKmPmi.has_recursion, 0
	.set _Z18live_set_v_asm_hipPKmPmi.has_indirect_call, 0

	.section	.rodata,"a",@progbits
	.p2align	6, 0x0

	.amdhsa_kernel _Z18live_set_v_asm_hipPKmPmi
		.amdhsa_group_segment_fixed_size 8192
		.amdhsa_private_segment_fixed_size 0
		.amdhsa_kernarg_size 20
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_wavefront_size32 1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 0
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 0
		.amdhsa_system_sgpr_workgroup_id_z 0
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 58
		.amdhsa_next_free_sgpr 15
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_workgroup_processor_mode 1
		.amdhsa_memory_ordered 1
		.amdhsa_forward_progress 1
		.amdhsa_shared_vgpr_count 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text

	.section	.AMDGPU.csdata,"",@progbits
	.section	".note.GNU-stack","",@progbits
