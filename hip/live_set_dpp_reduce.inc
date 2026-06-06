	/* ================================================================
	 * Wave OR reduction using the compiler-friendly DPP pattern.
	 *
	 * llvm-mc was dropping some v_or_b32_dpp instructions in the full
	 * kernel, so keep the same dataflow but split each step into an
	 * explicit v_mov_b32_dpp followed by v_or_b32_e32.
	 *
	 * Input: acc[0:7] in v12-v19
	 * Output: acc[0:7] in v12-v19 (wavefront OR)
	 * Temps: v20-v27 for DPP/bpermute, v28-v29 for offsets
	 * ================================================================ */

	/* row_shr:8 */
	v_or_b32_dpp v12, v12, v12 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:8 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:8 row_mask:0xf bank_mask:0xf

	/* row_shr:4 */
	v_or_b32_dpp v12, v12, v12 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:4 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:4 row_mask:0xf bank_mask:0xf

	/* row_shr:2 */
	v_or_b32_dpp v12, v12, v12 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v13, v13, v13 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v14, v14, v14 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v15, v15, v15 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v16, v16, v16 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v17, v17, v17 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v18, v18, v18 row_shr:2 row_mask:0xf bank_mask:0xf
	v_or_b32_dpp v19, v19, v19 row_shr:2 row_mask:0xf bank_mask:0xf

	/* row_shr:1 */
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
