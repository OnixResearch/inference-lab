# Spec: `nemotron-ssm-rsi`

1. `audit_batch_jitter` compares batch tiers `1, 4, 8` against `batch_1` reference, fails closed with `E_JITTER_PASS_RATE_DROP` / `E_JITTER_TOKEN_DIVERGENCE` / `E_JITTER_LOGIT_MAX_ABS_EXCEEDED`, and computes the highest passing `recommended_max_concurrency`.
2. `evaluate_hot_reload_benchmark` compares `cold_container_reload`, `hardlink_shard_restart`, and `in_process_delta_swap`, retains failed trials in population denominators, enforces `p95 < 10,000 ms`, weight digest parity, and incarnation freshness.
3. `execute_ssm_injection` validates Mamba-2 layer indices against Nemotron-3.5-Lightning's 23 Mamba-2 layers, enforces L2 norm matching (`<= 1e-4`), deterministic SplitMix64 placebo shuffling, zero-fixed-point counterfactual derangements, and bounded gain `0 <= alpha <= 1`.
4. All CLI outputs are byte-identical across two runs, carry SHA-256 `manifest.json` + 0-byte `COMPLETE` last, and contain zero host-local paths.
