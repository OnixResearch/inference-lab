# Default-Off Prompt-Locked Modular Check-Gated Escalation Serving & Layer-0 256 B Noise-Projected Soft-Embedding Codec

## Why

Two serving and inter-agent inference breakthroughs developed and validated in `OnixResearch/rsi-lab` (Waves Y6-v2, Y6-v3, Y7, Z4, Z5, and Z8) generalize cleanly into bounded, dependency-free inference contracts and deterministic benchmarks in `inference-lab`:

1. **Prompt-Locked `E = 3` Modular Expert Routing & Pure Public-Check-Failure Escalation Serving (`src/modular_check_routing.rs`):**
   - Token-level expert routing suffers mid-sequence co-firing drift (e.g., mid-loop `if` tokens lifting off-domain gates `> 100x`), while geometric-mean norm upscaling distorts shared `lm_head` deltas.
   - Locking a 3-way contrastive simplex router (`E = 3` domains plus base retention) once at prompt prefill achieves exact `within_seq_gate_drift == 0.0`, retention gate suppression `on_ret < 1e-4`, and bit-exact `0.0` birth drift at zero-initialized growth, with separate native `RoutedLmHeadDeltasE3`.
   - Pairing a fast specialist (`RWKV-7 1.5B`) with a larger verifier/fallback (`Qwen3-8B`) via **pure public-check-failure escalation** eliminates unnecessary uncertainty-only escalations incurred by DEV entropy/margin thresholding, achieving `1.36x–1.64x` Pareto speedup over `Qwen3-8B` alone with `0` silent false passes (Waves Y6-v2 `823b131e`, Y6-v3 `f76512e4`, Y7 `158874a6`).

2. **Layer-0 `256 B` Noise-Projected Soft-Embedding Codec (`src/latent_soft_codec.rs`):**
   - Passing raw BF16 soft embeddings (`K = 8, C = 2048 -> 32,768 B` or `K = 4, C = 2048 -> 16,384 B`) dominates inter-agent wire bandwidth, while naive low-rank compression without `u_slot` preservation or orthogonal residual suppression (`alpha_res = 1.0`) leaks out-of-subspace noise and collapses OOD decoding.
   - Projecting out orthogonal noise (`alpha_res = 0.0`), preserving each slot's `u_slot[s]` basis + neutral `u_emb` subspace via DEV-only modified Gram-Schmidt, and quantizing `K = 8` slots to `2 B` IEEE-754 FP16 scale + `30 B` INT8 coordinates yields an exact `256 B` wire packet (`128.0x` compression vs `32,768 B` BF16) with filler-survival anchor framing (`F ∈ {0, 32, 128}`) and mandatory norm-matched placebo and counterfactual-swap controls (Waves Z4 `2de6814b`, Z5 `39aa7c2c`, Z8 `62bdd3d9`).

## Change

1. **`src/modular_check_routing.rs` (`#![forbid(unsafe_code)]`, default-off `--enable-experiment`):**
   - Exact prompt-locked `E = 3` modular router (`PromptLockedRouterE3`), `RoutedLmHeadDeltasE3`, equal-Frobenius-norm balancing, and bit-exact `0.0` birth-drift verification.
   - Exact Shannon entropy + top-2 logit margin, DEV-calibrated entropy/margin router (`calibrate_entropy_router_on_dev`), and pure public-check-failure escalation router benchmarked across both `E = 2` (`N = 36`) and `E = 3` (`N = 54`) deterministic workloads.
   - Executable fail-closed negative controls (unlocked mid-sequence drift, non-zero birth drift, retention gate leak `>= 1e-4`, silent false pass disqualification, empty/NaN calibration inputs, and default-off refusal).
2. **`src/latent_soft_codec.rs` (`#![forbid(unsafe_code)]`, default-off `--enable-experiment`):**
   - Pure-Rust IEEE-754 binary16 scale encoder/decoder (`f32_to_fp16_bits`, `fp16_bits_to_f32`), DEV-only orthonormal basis builder preserving `u_slot[s]` + `u_emb`, `PerSlotInt8Codec256B` (`8 * (2 + 30) = 256 B`, `128.0x` vs `C = 2048` BF16), and `alpha_res = 0.0` vs `alpha_res = 1.0` orthogonal noise projection.
   - Deterministic roundtrip, bit-exact wire SHA-256 verification, bandwidth/compose-latency comparison, and filler-survival (`F ∈ {0, 32, 128}`) anchor-framed receiver harness with mandatory `none`, norm-matched `placebo`, counterfactual-swap, and equal-bandwidth text controls.
   - Executable fail-closed negative controls (wire length mismatch, non-finite inputs, unmatched placebo norm, missing `u_slot` basis preservation, identity counterfactual swap, and default-off refusal).
3. **CLI, Tests & Evidence (`src/lib.rs`, `src/main.rs`, `tests/`, `evidence/`):**
   - Wire default-off CLI commands `modular-check-routing` and `latent-soft-codec` requiring `--enable-experiment` and `--out NEW_DIRECTORY`, publishing `inputs.json`, `results.json`, `summary.md`, `manifest.json`, and 0-byte `COMPLETE` last.
   - Commit sanitized, two-run byte-identical evidence bundles under `evidence/modular_check_routing/` and `evidence/latent_soft_codec/`.

## Scope and Limitations

- Both harnesses run as deterministic CPU `bounded_contract_harness` suites with explicit `unavailable_hardware_runtime` gates for live GPU `RWKV-7 1.5B` / `Qwen3-8B` execution.
- Upstream `OnixResearch/rsi-lab` GPU wave numbers and artifact SHA-256 digests are recorded strictly as pinned upstream provenance references, separate from local contract measurements.
- Strictly default-off (`--enable-experiment`); zero changes to existing commands, `Cargo.toml`, `Cargo.lock`, or existing `evidence/*` directories.
