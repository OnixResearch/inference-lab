# Prompt-Locked E=3 Modular Check-Gated Escalation Serving

- Execution class: `bounded_contract_harness` (`default_off: true`, `requires_enable_experiment: true`, `synthetic_contract_fixture: true`)
- Hardware gate: `unavailable_hardware_runtime` (Live RWKV7-G1j-1.5B (26L E=3 CUDA) + Qwen3-8B serving runtime)

## Prompt-Locked E=3 Router & Birth-Drift Invariants
- Tetrahedral pairwise cosines: `[-0.3333, -0.3333, -0.3333]`
- `within_seq_gate_drift`: `0.0` (unlocked mid-loop `if` drift: `0.5853`, co-firing ratio: `409.2x`)
- `min_diag_gate`: `0.9890`, `mean_off_diag_gate`: `0.000553`, `on_ret` (`max_retention_gate`): `9.422e-7` (`< 1e-4`)
- Bit-exact birth drift `birth_max_abs_logit_diff`: `0.0` | Frobenius norm ratio: `7.95x -> 1.00x`

## Serving Cohort `wave_y6v3_e2_n36` (E=2, N=36)
- Check-gated vs RWKV-7: `+6/-0` (exact McNemar `p_2 = 0.03125`), Pareto dominates Qwen3-8B: `true`, Super-Pareto: `true`, Beats DEV entropy speedup: `true`
- `arm_hybrid_rwkv7_only`: `19/36` (`52.8%`), esc=`0` (chk=0, unc=0), silent_false_pass=`0`, wall=`76176.0ms`, speedup=`3.823x`, outcome=`accepted`
- `arm_hybrid_qwen3_only`: `24/36` (`66.7%`), esc=`0` (chk=0, unc=0), silent_false_pass=`0`, wall=`291204.0ms`, speedup=`1.000x`, outcome=`accepted`
- `arm_hybrid_dev_entropy_router`: `24/36` (`66.7%`), esc=`22` (chk=17, unc=5), silent_false_pass=`0`, wall=`254134.0ms`, speedup=`1.146x`, outcome=`accepted`
- `arm_hybrid_check_gated_router`: `25/36` (`69.4%`), esc=`17` (chk=17, unc=0), silent_false_pass=`0`, wall=`213689.0ms`, speedup=`1.363x`, outcome=`accepted`

## Serving Cohort `wave_y7_e3_n54` (E=3, N=54)
- Check-gated vs RWKV-7: `+9/-0` (exact McNemar `p_2 = 0.00391`), Pareto dominates Qwen3-8B: `true`, Super-Pareto: `false`, Beats DEV entropy speedup: `true`
- `arm_hybrid_rwkv7_only`: `33/54` (`61.1%`), esc=`0` (chk=0, unc=0), silent_false_pass=`0`, wall=`104544.0ms`, speedup=`4.534x`, outcome=`accepted`
- `arm_hybrid_qwen3_only`: `42/54` (`77.8%`), esc=`0` (chk=0, unc=0), silent_false_pass=`0`, wall=`474012.0ms`, speedup=`1.000x`, outcome=`accepted`
- `arm_hybrid_dev_entropy_router`: `42/54` (`77.8%`), esc=`28` (chk=21, unc=7), silent_false_pass=`0`, wall=`350328.0ms`, speedup=`1.353x`, outcome=`accepted`
- `arm_hybrid_check_gated_router`: `42/54` (`77.8%`), esc=`21` (chk=21, unc=0), silent_false_pass=`0`, wall=`288882.0ms`, speedup=`1.641x`, outcome=`accepted`

## Negative Controls (6 / 6 rejected)
- `nc1_unlocked_token_level_midloop_drift_rejected` -> `invalid` (unlocked token-level routing on mid-loop if-token drifted by 0.585296 (> 0.0) and is rejected)
- `nc2_nonzero_birth_drift_rejected` -> `invalid` (birth_max_abs_logit_diff=0.000100 violates strict bit-exact 0.0 birth contract)
- `nc3_retention_gate_leak_above_1e_4_rejected` -> `invalid` (uncalibrated retention gate 0.017986 >= 1e-4 retention ceiling rejected)
- `nc4_silent_false_pass_disqualifies_router` -> `invalid` (public-check pass with hidden failure increments silent_false_passes=1 and disqualifies arm)
- `nc5_empty_dev_or_nonfinite_logits_rejected` -> `invalid` (empty DEV calibration cohort and NaN logits both fail closed without bypass)
- `nc6_default_off_disabled_without_enable_experiment` -> `unsupported` (invoking modular-check-routing with experiment_enabled=false returns Unsupported)
