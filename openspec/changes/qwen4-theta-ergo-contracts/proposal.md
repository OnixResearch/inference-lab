# Qwen4-35B-A3B, Theta Weight-Space & Amazon Ergo Qualification Contracts

## Why

December 2026 released three high-impact open-weight artifacts directly relevant to `rsi-lab`, `inference-lab`, `data-lab`, and `environment-lab` on our 3-Spark DGX GB10 fleet:

1. **`Qwen/Qwen4-35B-A3B` (`Apache-2.0`, rev `c93e56b8…`):** 40-layer hybrid (`30x Gated DeltaNet + 10x Qwen Sparse Attention`), 256 routed experts (top-8 + 1 shared), 4-branch Gated Residual, 20B layer-2 PLE n-gram table, 1-layer hybrid MTP, 1M native context. Live `spark-e442` probing surfaced two concrete risks: (a) cached `vllm 0.29.1rc1` exposes pre-release `Qwen4Exp*` instead of `Qwen4MoeForConditionalGeneration` (requiring `vllm >= 0.36.0` / `vllm/vllm-openai:qwen4`), and (b) `tokenizer-compat/` diverges from reference `encoding_qwen4.py` (`tiktoken.model`) on `reasoning_effort="low"` (1 diff) and `enable_thinking=False` (2 diffs, missing closing think token `248069`).
2. **`weightspacelabs/theta` (`MIT`, `theta-200M`/`1B`/`3B`):** Differentiable weight-space VAE operating over padded `2048`-token weight windows. Live GB10 `theta-200M` runs achieved `0.9922` functional cosine on `tiny_mlp_positive_control` and `0.9561` on `rsi_projection_head`, while exposing a bilinear LoRA amplification gap on `rsi_lora_r16_qkv` (`0.9900` weight cosine vs `0.7059` functional cosine under flat weight-only L2).
3. **`Amazon-FMR/Ergo` (`1.1T / 55B active`, `626.1 GB MXFP4`):** Exceeds 3-Spark aggregate unified RAM (`363 GiB`) and must fail closed for pure-RAM local serving and `teacher_calls = 0` RSI when routed via external Bedrock API.

## Change

- Add `src/qwen4_moe_qualify.rs` reusing `qwen38_longbook_gdn::gdn_step`, `qwen38_qsa::QSA_BLOCK_SIZE`, `drafting::check_greedy_token_parity`, and `nemotron_ssm_rsi::BatchConcurrencyTier`.
- Add `src/theta_weight_space.rs` with bounded 8-control contract suite and fail-closed `--verify-probe --input FILE.json --out NEW_DIR` verification of live GB10 GPU receipts.
- Add native Lattice Nickel DAG `workflows/qwen4-theta-prototype.ncl` and integration tests in `tests/qwen4_theta_contracts.rs`.
