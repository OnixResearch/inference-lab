# Nemotron-3.5-Lightning Hybrid Mamba-2 SSM & Dual-Spark RSI Contracts

- **Execution class:** `bounded_contract_harness`
- **Hardware gate:** `unavailable_hardware_runtime` (`Dual-Spark DGX GB10 live Nemotron-3.5-Lightning-30B-A3B-BF16 vLLM & Mamba-2 SSM injection`)
- **Batch-jitter clean pass:** `PASS_DETERMINISTIC` (recommended max concurrency: `batch_8`)
- **Batch-jitter Spark r32 8x regression (`14/24 -> 9/24`):** `FAIL_BATCH_JITTER_DIVERGENCE` (recommended max concurrency capped at `batch_4`)
- **Delta hot-reload contract:** `PASS_UNDER_TARGET` (delta p95=`3320.0` ms vs cold p50=`78200.0` ms, speedup=`26.508474576271`x)
- **Mamba-2 SSM-state arms validated:** `6/6` (plus `3` filler-survival receipts F in {0, 32, 128})
- **Negative controls fail-closed:** `15/15`
