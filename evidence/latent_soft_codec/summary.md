# Layer-0 256 B Noise-Projected Soft-Embedding Codec & Filler-Survival Controls

- Execution class: `bounded_contract_harness` (`default_off: true`, `requires_enable_experiment: true`, `synthetic_contract_fixture: true`)
- Hardware gate: `unavailable_hardware_runtime` (Live RWKV7-G1j-1.5B CUDA Layer-0 ingest_soft_embeddings runtime)

## Codec & Noise-Projection Invariants
- Wire packet: `256 B` vs `32768 B` BF16 (**`128.0x`** compression), two-run bit-identical: `true`, corpus SHA-256: `3952101029cd7065c860523a45ea533dbb475b3c0447d7acc2e27fa44e286393`
- Orthonormality max error: `5.421e-8`, FP16 max rel error: `2.400e-4`, `u_slot` cosine recovery: `1.000000`, mean rel L2: `0.000000`
- Orthogonal noise projection (`alpha_res = 0.0` vs `1.0`): `u_slot` signal energy fraction `0.0943` -> **`1.0000`** | placebo norm error: `1.415e-8`

## Filler-Survival & Control Arms (`F ∈ {0, 32, 128}`)
- `F=  0` `arm_none` (`0 B`): orig=`61/256` (`23.8%`), joint=`0/32`, cf_flip=`72/256` (`28.1%`)
- `F=  0` `arm_placebo_norm_matched_256b` (`256 B`): orig=`60/256` (`23.4%`), joint=`0/32`, cf_flip=`50/256` (`19.5%`)
- `F=  0` `arm_equal_bandwidth_text_16tok` (`59 B`): orig=`160/256` (`62.5%`), joint=`0/32`, cf_flip=`27/256` (`10.5%`)
- `F=  0` `arm_unprojected_alpha_res_1p0_256b` (`256 B`): orig=`142/256` (`55.5%`), joint=`0/32`, cf_flip=`44/256` (`17.2%`)
- `F=  0` `arm_noise_projected_alpha_res_0p0_256b` (`256 B`): orig=`256/256` (`100.0%`), joint=`32/32`, cf_flip=`0/256` (`0.0%`)
- `F=  0` `arm_counterfactual_swap_256b` (`256 B`): orig=`0/256` (`0.0%`), joint=`32/32`, cf_flip=`256/256` (`100.0%`)
- `F= 32` `arm_none` (`0 B`): orig=`76/256` (`29.7%`), joint=`0/32`, cf_flip=`59/256` (`23.0%`)
- `F= 32` `arm_placebo_norm_matched_256b` (`256 B`): orig=`55/256` (`21.5%`), joint=`0/32`, cf_flip=`66/256` (`25.8%`)
- `F= 32` `arm_equal_bandwidth_text_16tok` (`59 B`): orig=`159/256` (`62.1%`), joint=`0/32`, cf_flip=`29/256` (`11.3%`)
- `F= 32` `arm_unprojected_alpha_res_1p0_256b` (`256 B`): orig=`122/256` (`47.7%`), joint=`0/32`, cf_flip=`52/256` (`20.3%`)
- `F= 32` `arm_noise_projected_alpha_res_0p0_256b` (`256 B`): orig=`256/256` (`100.0%`), joint=`32/32`, cf_flip=`0/256` (`0.0%`)
- `F= 32` `arm_counterfactual_swap_256b` (`256 B`): orig=`0/256` (`0.0%`), joint=`32/32`, cf_flip=`256/256` (`100.0%`)
- `F=128` `arm_none` (`0 B`): orig=`63/256` (`24.6%`), joint=`0/32`, cf_flip=`58/256` (`22.7%`)
- `F=128` `arm_placebo_norm_matched_256b` (`256 B`): orig=`63/256` (`24.6%`), joint=`0/32`, cf_flip=`61/256` (`23.8%`)
- `F=128` `arm_equal_bandwidth_text_16tok` (`59 B`): orig=`160/256` (`62.5%`), joint=`0/32`, cf_flip=`44/256` (`17.2%`)
- `F=128` `arm_unprojected_alpha_res_1p0_256b` (`256 B`): orig=`108/256` (`42.2%`), joint=`1/32`, cf_flip=`56/256` (`21.9%`)
- `F=128` `arm_noise_projected_alpha_res_0p0_256b` (`256 B`): orig=`256/256` (`100.0%`), joint=`32/32`, cf_flip=`0/256` (`0.0%`)
- `F=128` `arm_counterfactual_swap_256b` (`256 B`): orig=`0/256` (`0.0%`), joint=`31/32`, cf_flip=`255/256` (`99.6%`)

## Negative Controls (6 / 6 rejected)
- `nc1_wire_length_mismatch_rejected` -> `invalid` (decoding 255 B or 257 B wire packet fails closed against exact 256 B contract)
- `nc2_nonfinite_slot_embedding_rejected` -> `invalid` (NaN and Infinity in Layer-0 soft-embedding slots rejected before quantization)
- `nc3_unmatched_placebo_norm_rejected` -> `invalid` (placebo control with 2.0x L2 norm mismatch rejected by norm-match validator)
- `nc4_missing_u_slot_preservation_fails_recovery` -> `invalid` (codec fitted without u_slot preservation collapses slot-0 cosine to 0.0000 (< 0.50))
- `nc5_counterfactual_shared_attribute_swap_rejected` -> `invalid` (counterfactual episode swap sharing >= 1 attribute rejected)
- `nc6_default_off_disabled_without_enable_experiment` -> `unsupported` (invoking latent-soft-codec with experiment_enabled=false returns Unsupported)
