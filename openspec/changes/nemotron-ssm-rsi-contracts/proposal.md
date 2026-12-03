# Nemotron-3.5-Lightning Hybrid Mamba-2 SSM & Dual-Spark RSI Contracts

## Why

Live Dual-Spark `Nemotron-3.5-Lightning-30B-A3B-BF16` RSI runs and upcoming `Nemotron-Latent-v1` (Mamba-2 SSM-state telepathy) experiments surfaced three concrete serving and recurrent-state contract requirements that belong upstream in `inference-lab` as deterministic, pure-core primitives:

1. **Deterministic Batch-Jitter Audit (`1, 4, 8`):** Under Spark vLLM `8x` continuous batching with Mamba-2 FlashInfer FP16 SSM cache, `r32` Solo accuracy shifted from `14/24` down to `9/24` (`-20.8%`). We need an executable, fail-closed batch-jitter gate comparing batch sizes `1, 4, 8` and outputting exact error codes plus a safe `recommended_max_concurrency`.
2. **Delta Hot-Reload Latency Benchmark Contract (`< 10s`):** Full container reloads take `~70–85s` per generation, dominating RSI iteration wall time. We need a failure-retaining latency and parity contract comparing cold container reload, hardlink shard restart, and in-process delta swap against a `< 10,000 ms` p95 SLA while enforcing weight digest parity and endpoint incarnation freshness.
3. **Mamba-2 SSM-State Snapshot/Inject Contract (`Nemotron-Latent-v1`):** Multi-agent recurrent-state telepathy requires strict layer-topology validation (restricted to Nemotron-3.5-Lightning's 23 Mamba-2 layers), exact L2 norm matching, deterministic seeded placebo shuffling, strict counterfactual derangement validation, bounded injection gain (`0 <= alpha <= 1`), and filler-survival (`F ∈ {0, 32, 128}`) receipts.

## Change

- Add `src/json_parse.rs` (zero-dependency, panic-free bounded JSON parser) and `src/nemotron_ssm_rsi.rs` (pure-core contracts, negative controls, JSON/Markdown/Manifest emitters).
- Wire `inference-lab nemotron-ssm-rsi --out NEW_DIR` (bounded contract harness) plus live JSON-input validation modes (`--audit-batch-jitter`, `--bench-hot-reload`, `--validate-ssm-state` with `--input FILE.json --out NEW_DIR`, exiting `0` on pass and `3` on fail-closed gate rejection).
- Add integration tests in `tests/nemotron_ssm_rsi.rs` and sanitized two-run byte-identical evidence in `evidence/nemotron_ssm_rsi/`.
