# Spec: Modular Check-Gated Routing & Layer-0 256 B Soft-Embedding Codec

## Requirements

1. **Default-Off Governance:**
   - `modular-check-routing` and `latent-soft-codec` MUST fail closed when invoked without `--enable-experiment`.
   - Both reports MUST emit `"default_off": true`, `"default_enabled": false`, `"requires_enable_experiment": true`, `"execution_class": "bounded_contract_harness"`, and an explicit `"unavailable_hardware_runtime"` hardware gate.
2. **Prompt-Locked `E = 3` Modular Check-Gated Serving:**
   - `within_seq_gate_drift` MUST equal `0.0` across all decode steps for prompt-locked routing.
   - `max_retention_gate` (`on_ret`) MUST be `< 1e-4`.
   - `birth_max_abs_logit_diff` MUST equal `0.0` (bit-exact) at zero-initialized growth.
   - Pure public-check-failure escalation MUST achieve `0` silent false passes and strictly higher speedup than DEV entropy/margin thresholding while preserving `>= 100%` of the `Qwen3-8B` reference pass count on the deterministic contract cohorts (`1.36x–1.64x` speedup band).
3. **Layer-0 `256 B` Noise-Projected Soft-Embedding Codec:**
   - `PerSlotInt8Codec256B` (`K = 8`, `C = 2048`, `rank_per_slot = 30`) MUST produce exact `256 B` wire packets (`128.0x` vs BF16) with `ortho_max_err < 1e-6`.
   - `alpha_res = 0.0` orthogonal noise projection with `u_slot` basis preservation MUST strictly outperform `alpha_res = 1.0` on OOD signal-to-noise and decoding accuracy, and survive `F ∈ {0, 32, 128}` filler tokens under anchor framing.
   - Norm-matched `placebo` MUST match `mean_embed_norm` within `1e-5` and remain near chance; `counterfactual_swap` MUST flip receiver decoded attributes to the swapped sender's target while collapsing original accuracy.
4. **Sanitized Deterministic Artifacts:**
   - Two consecutive CLI invocations MUST produce byte-identical `inputs.json`, `results.json`, `summary.md`, `manifest.json`, and 0-byte `COMPLETE` (written last), with `0` host-local absolute paths or private IP addresses.
