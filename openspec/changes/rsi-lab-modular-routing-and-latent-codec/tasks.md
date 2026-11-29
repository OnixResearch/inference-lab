# Tasks: Modular Check-Gated Routing & Layer-0 256 B Soft-Embedding Codec

- [x] Author OpenSpec proposal, design, spec, tasks, and register in `openspec/README.md`.
- [x] Implement `src/modular_check_routing.rs` (`PromptLockedRouterE3`, `RoutedLmHeadDeltasE3`, `0.0` birth drift, `on_ret < 1e-4`, `within_seq_gate_drift == 0.0`, pure public-check-failure escalation vs DEV entropy thresholding, 6 executable negative controls, unit tests).
- [x] Implement `src/latent_soft_codec.rs` (IEEE-754 FP16 scale codec, `PerSlotInt8Codec256B` `256 B` / `128x` vs BF16, `alpha_res = 0.0` orthogonal noise projection + `u_slot` preservation, `F ∈ {0, 32, 128}` filler-survival anchor framing, norm-matched placebo & counterfactual swap controls, 6 executable negative controls, unit tests).
- [x] Wire both modules into `src/lib.rs` and default-off `--enable-experiment` CLI commands into `src/main.rs`.
- [x] Add integration tests in `tests/rsi_lab_upstream.rs` verifying contracts, negative controls, default-off enforcement, two-run byte-identical CLI output, overwrite refusal, SHA-256 manifests, and zero path/IP leaks.
- [x] Generate sanitized `evidence/modular_check_routing/` and `evidence/latent_soft_codec/` bundles and verify two-run byte-identical SHA-256 digests.
- [x] Run `cargo fmt --all -- --check`, `cargo clippy -j 4 --locked --all-targets -- -D warnings`, and `cargo test -j 4 --locked --all-targets` + `--doc` on `spark-a0a0` (CPU-only) and clean up `/tmp/upstream-inference-lab`.
