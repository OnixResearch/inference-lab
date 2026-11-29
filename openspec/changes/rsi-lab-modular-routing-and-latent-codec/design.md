# Design: Modular Check-Gated Routing & Layer-0 256 B Soft-Embedding Codec

## Architecture

- Both modules live strictly in the pure dependency-free Rust core (`#![forbid(unsafe_code)]`, zero network/filesystem/clock I/O).
- CLI parsing and publication live in `src/main.rs`. Both new commands are default-off and require `--enable-experiment` alongside `--out NEW_DIRECTORY`; omitting `--enable-experiment` fails closed with exit code `2`.
- All floating-point validations reject `NaN` / `Infinity` explicitly and guard zero denominators.

## Module 1: `src/modular_check_routing.rs`

- `PromptLockedRouterE3`:
  - Tetrahedral 3-way contrastive simplex router (`w_0, w_1, w_2`, pairwise cosine `<= -0.30`) with retention bias.
  - Computes gates once from `h_prompt` and holds `g_t == g_0` for all decode steps `t` (`within_seq_gate_drift == 0.0`).
  - Contrasts directly against an unlocked token-level re-gating simulation where mid-loop `if` tokens pull off-domain gates upward (`> 100x` co-firing).
- `RoutedLmHeadDeltasE3` & `verify_birth_drift_zero`:
  - Applies per-expert native sparse `lm_head` deltas weighted by locked gates `g_e(prompt)` without upscaling distortion.
  - Verifies literal `0.0` `max_abs_logit_diff` when expert output scales are `0.0`.
- `calibrate_entropy_router_on_dev` & `evaluate_serving_escalation`:
  - Exact single-step Shannon entropy (nats) and top-2 logit margin.
  - DEV-only quantile calibration (`p90` entropy, `p10` min top-2 margin, with bounded false-escalation search when DEV silent failures exist).
  - Evaluates `rwkv7_only`, `qwen3_8b_only`, `dev_entropy_threshold_router`, and `pure_check_gated_router` across deterministic `E = 2` (`N = 36`, super-Pareto `1.363x`) and `E = 3` (`N = 54`, Pareto `1.641x`) serving cohorts with `0` silent false passes.

## Module 2: `src/latent_soft_codec.rs`

- `f32_to_fp16_bits` / `fp16_bits_to_f32`:
  - Pure-Rust IEEE-754 binary16 round-to-nearest-even codec with finite clamping.
- `PerSlotInt8Codec256B`:
  - Exact `K = 8` slots, `C = 2048` hidden dim, `rank_per_slot = 30` INT8 coords + `2 B` FP16 per-slot scale = `256 B` wire packet (`128.0x` compression vs `32,768 B` BF16).
  - DEV-only modified Gram-Schmidt per slot prioritizing `u_slot[s]` (`4` dims), `u_emb` (`16` dims), and DEV residuals (`10` dims), verifying `ortho_max_err < 1e-6`.
- `project_sender_slots`:
  - Exact `alpha_sig * P_{u_slot}(e_raw) + alpha_res * (e_raw - P_{u_slot}(e_raw))` rescaled to `mean_embed_norm`, directly comparing `alpha_res = 0.0` (noise-projected) against `alpha_res = 1.0` (unprojected).
- Filler-Survival Receiver Simulation (`F ∈ {0, 32, 128}`):
  - Deterministic recurrent state decay model with boundary/rehearsal anchors `[p_pre, p_post, p_reh_pre, p_reh_post]` (`R = 2`) evaluating `none`, norm-matched `placebo`, `counterfactual_swap`, `unprojected_alpha_res_1p0`, `noise_projected_256b`, and `equal_bandwidth_text`.
