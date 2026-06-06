	/* ================================================================
	 * PASSES 1-4: BRANCHLESS conditional OR + DPP reduce + AND
	 *
	 * No exec masking, no barriers beyond LDS read latency.
	 * Use v_cndmask_b32 to create 0/0xFFFFFFFF mask from live bit.
	 * ================================================================ */

	s_mov_b32 s12, 0
.Lpasses:
	s_add_u32 s12, s12, 1
	s_cmp_eq_u32 s12, 5
	s_cbranch_scc1 .Lpasses_done

	/* --- Compute live mask ---
	 * word_idx = v2 (0-3), bit_offset = v3 (0-56)
	 * Select correct am[word_idx] pair
	 */
	v_cmp_eq_u32_e64 s8, v2, 0
	v_cmp_eq_u32_e64 s9, v2, 1
	v_cmp_eq_u32_e64 s10, v2, 2

	v_cndmask_b32_e64 v28, v10, v4, s8
	v_cndmask_b32_e64 v28, v28, v6, s9
	v_cndmask_b32_e64 v28, v28, v8, s10
	v_cndmask_b32_e64 v29, v11, v5, s8
	v_cndmask_b32_e64 v29, v29, v7, s9
	v_cndmask_b32_e64 v29, v29, v9, s10

	/* 64-bit right shift by bit_offset */
	v_lshrrev_b64 v[28:29], v3, v[28:29]
	/* v28 = 8-bit live mask in bits 0-7 */

	/* --- Zero accumulators --- */
	v_mov_b32_e32 v12, 0
	v_mov_b32_e32 v13, 0
	v_mov_b32_e32 v14, 0
	v_mov_b32_e32 v15, 0
	v_mov_b32_e32 v16, 0
	v_mov_b32_e32 v17, 0
	v_mov_b32_e32 v18, 0
	v_mov_b32_e32 v19, 0

	/* --- Objects 0-7, pipelined across four LDS buffers --- */
	v_bfe_u32 v30, v28, 0, 1
	v_sub_nc_u32_e32 v30, 0, v30
	ds_read_b128 v[20:23], v1 offset:0
	ds_read_b128 v[24:27], v1 offset:16

	v_bfe_u32 v31, v28, 1, 1
	v_sub_nc_u32_e32 v31, 0, v31
	ds_read_b128 v[32:35], v1 offset:32
	ds_read_b128 v[36:39], v1 offset:48

	v_bfe_u32 v56, v28, 2, 1
	v_sub_nc_u32_e32 v56, 0, v56
	ds_read_b128 v[40:43], v1 offset:64
	ds_read_b128 v[44:47], v1 offset:80

	v_bfe_u32 v57, v28, 3, 1
	v_sub_nc_u32_e32 v57, 0, v57
	ds_read_b128 v[48:51], v1 offset:96
	ds_read_b128 v[52:55], v1 offset:112

	s_waitcnt lgkmcnt(6)
	v_and_or_b32 v12, v20, v30, v12
	v_and_or_b32 v13, v21, v30, v13
	v_and_or_b32 v14, v22, v30, v14
	v_and_or_b32 v15, v23, v30, v15
	v_and_or_b32 v16, v24, v30, v16
	v_and_or_b32 v17, v25, v30, v17
	v_and_or_b32 v18, v26, v30, v18
	v_and_or_b32 v19, v27, v30, v19
	v_bfe_u32 v30, v28, 4, 1
	v_sub_nc_u32_e32 v30, 0, v30
	ds_read_b128 v[20:23], v1 offset:128
	ds_read_b128 v[24:27], v1 offset:144

	s_waitcnt lgkmcnt(6)
	v_and_or_b32 v12, v32, v31, v12
	v_and_or_b32 v13, v33, v31, v13
	v_and_or_b32 v14, v34, v31, v14
	v_and_or_b32 v15, v35, v31, v15
	v_and_or_b32 v16, v36, v31, v16
	v_and_or_b32 v17, v37, v31, v17
	v_and_or_b32 v18, v38, v31, v18
	v_and_or_b32 v19, v39, v31, v19
	v_bfe_u32 v31, v28, 5, 1
	v_sub_nc_u32_e32 v31, 0, v31
	ds_read_b128 v[32:35], v1 offset:160
	ds_read_b128 v[36:39], v1 offset:176

	s_waitcnt lgkmcnt(6)
	v_and_or_b32 v12, v40, v56, v12
	v_and_or_b32 v13, v41, v56, v13
	v_and_or_b32 v14, v42, v56, v14
	v_and_or_b32 v15, v43, v56, v15
	v_and_or_b32 v16, v44, v56, v16
	v_and_or_b32 v17, v45, v56, v17
	v_and_or_b32 v18, v46, v56, v18
	v_and_or_b32 v19, v47, v56, v19
	v_bfe_u32 v56, v28, 6, 1
	v_sub_nc_u32_e32 v56, 0, v56
	ds_read_b128 v[40:43], v1 offset:192
	ds_read_b128 v[44:47], v1 offset:208

	s_waitcnt lgkmcnt(6)
	v_and_or_b32 v12, v48, v57, v12
	v_and_or_b32 v13, v49, v57, v13
	v_and_or_b32 v14, v50, v57, v14
	v_and_or_b32 v15, v51, v57, v15
	v_and_or_b32 v16, v52, v57, v16
	v_and_or_b32 v17, v53, v57, v17
	v_and_or_b32 v18, v54, v57, v18
	v_and_or_b32 v19, v55, v57, v19
	v_bfe_u32 v57, v28, 7, 1
	v_sub_nc_u32_e32 v57, 0, v57
	ds_read_b128 v[48:51], v1 offset:224
	ds_read_b128 v[52:55], v1 offset:240

	s_waitcnt lgkmcnt(6)
	v_and_or_b32 v12, v20, v30, v12
	v_and_or_b32 v13, v21, v30, v13
	v_and_or_b32 v14, v22, v30, v14
	v_and_or_b32 v15, v23, v30, v15
	v_and_or_b32 v16, v24, v30, v16
	v_and_or_b32 v17, v25, v30, v17
	v_and_or_b32 v18, v26, v30, v18
	v_and_or_b32 v19, v27, v30, v19

	s_waitcnt lgkmcnt(4)
	v_and_or_b32 v12, v32, v31, v12
	v_and_or_b32 v13, v33, v31, v13
	v_and_or_b32 v14, v34, v31, v14
	v_and_or_b32 v15, v35, v31, v15
	v_and_or_b32 v16, v36, v31, v16
	v_and_or_b32 v17, v37, v31, v17
	v_and_or_b32 v18, v38, v31, v18
	v_and_or_b32 v19, v39, v31, v19

	s_waitcnt lgkmcnt(2)
	v_and_or_b32 v12, v40, v56, v12
	v_and_or_b32 v13, v41, v56, v13
	v_and_or_b32 v14, v42, v56, v14
	v_and_or_b32 v15, v43, v56, v15
	v_and_or_b32 v16, v44, v56, v16
	v_and_or_b32 v17, v45, v56, v17
	v_and_or_b32 v18, v46, v56, v18
	v_and_or_b32 v19, v47, v56, v19

	s_waitcnt lgkmcnt(0)
	v_and_or_b32 v12, v48, v57, v12
	v_and_or_b32 v13, v49, v57, v13
	v_and_or_b32 v14, v50, v57, v14
	v_and_or_b32 v15, v51, v57, v15
	v_and_or_b32 v16, v52, v57, v16
	v_and_or_b32 v17, v53, v57, v17
	v_and_or_b32 v18, v54, v57, v18
	v_and_or_b32 v19, v55, v57, v19

	/* DPP reduce */
	v_or_b32_dpp v12, v12, v12 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v12, v12, v12 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v12, v12, v12 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v12, v12, v12 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:1 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:1 row_mask:0xf bank_mask:0xf

	/* Broadcast the row result within each 16-lane half-wave, then swap the
	 * two half-waves via v_permlanex16_b32 and OR them together. */
	v_mov_b32_dpp v12, v12 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v13, v13 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v14, v14 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v15, v15 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v16, v16 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v17, v17 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v18, v18 row_share:15 row_mask:0xf bank_mask:0xf
	v_mov_b32_dpp v19, v19 row_share:15 row_mask:0xf bank_mask:0xf

	v_permlanex16_b32 v20, v12, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v21, v13, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v22, v14, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v23, v15, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v24, v16, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v25, v17, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v26, v18, s13, s14 op_sel:[0,0]
	v_permlanex16_b32 v27, v19, s13, s14 op_sel:[0,0]
	v_or_b32_e32 v12, v12, v20
	v_or_b32_e32 v13, v13, v21
	v_or_b32_e32 v14, v14, v22
	v_or_b32_e32 v15, v15, v23
	v_or_b32_e32 v16, v16, v24
	v_or_b32_e32 v17, v17, v25
	v_or_b32_e32 v18, v18, v26
	v_or_b32_e32 v19, v19, v27

	/* After pass 0 the dense A & Acc(A) update simplifies to Acc(A). */
	v_mov_b32_e32 v4, v12
	v_mov_b32_e32 v5, v13
	v_mov_b32_e32 v6, v14
	v_mov_b32_e32 v7, v15
	v_mov_b32_e32 v8, v16
	v_mov_b32_e32 v9, v17
	v_mov_b32_e32 v10, v18
	v_mov_b32_e32 v11, v19

	s_branch .Lpasses
.Lpasses_done:
