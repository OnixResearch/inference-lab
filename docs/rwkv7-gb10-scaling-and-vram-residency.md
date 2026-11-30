# RWKV-7 GB10 Tensor-Core Scaling (`GPU-HW-46A`) & Total-VRAM Residency vs. `Qwen3-8B`

- **Date:** 2026-11-30
- **Source Commit & Receipt:** `OnixResearch/noble-lang` @ `802451b2`
  - `tools/noble-gpu-lower/src/lower_rwkv7_scaled.rs` (parameterized PTX 8.0 emitter + single/sharded SafeTensors host runner + `cuMemcpyDtoD` `STATE_FORK`)
  - `verification/gpu-lower/receipts/hw46a-rwkv-scale-receipt.json`
- **Hardware:** NVIDIA GB10 (`spark-e442`, 128 GiB unified LPDDR5X, ~273 GB/s bandwidth, `libnvidia-ptxjitcompiler.so`)
- **Assurance Tier:** **Tier C (Empirically Validated on Pinned Device/Driver)** — PTX passes through NVIDIA's closed-source JIT before SASS execution; step-0 parity is recorded below and multi-step N-token drift gating is required before promotion.

---

## 1. Live NVIDIA GB10 Scaling Benchmarks (`RWKV7-G1j` BF16)

All 21 parameterized Noble PTX 8.0 kernels (`noble_bf16x8_matvec`, `noble_bf16_mma_b16`, `noble_bf16_mma_b64`, `noble_wkv7_g1j_step_scaled`, etc.) JIT-compiled cleanly across all four scales (`1.5B`, `2.9B`, `7.2B`, `13.3B`; `mma_b64 = 42 regs / 10,240 B smem`, `wkv7 = 48 regs / 1,536 B smem`). Sharded SafeTensors loader, `SELFTEST_MMA` (`max_abs_err = 0.00e+0`), and `SELFTEST_STATE_FORK` passed across all tested scales.

| Model (`fla-hub/...-20260831`) | BF16 Weights | Shape (`L, C, H, FFN, g`) | `B=1` BF16x8 | `B=16` MMA (agg / stream) | `B=64` MMA (agg / stream) | `STATE_FORK` (`B=16`) | Step-0 CPU FP32 Parity (`B=1` / `B=64 MMA`) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **`RWKV7-G1j-1.5B`** | `3.055 GB` | `24, 2048, 32, 8192, 256` | `69.69 tok/s` | `576.04` (`36.00/s`) | **`1,582.40`** (`24.73/s`, `1.33×` vs FP32-unpacked) | `4.025 ms` | `top1=true`, `max_err=1.60e-4` (`cos=1.0000000`) / `top1=true`, `cos=0.9999970` |
| **`RWKV7-G1j-2.9B`** | `5.895 GB` | `32, 2560, 40, 10240, 320` | `36.04 tok/s` | `322.29` (`20.14/s`) | **`905.42`** (`14.15/s`, `1.32×` vs FP32-unpacked) | `5.284 ms` | `top1=true`, `max_err=1.63e-4` (`cos=1.0000000`) / `top1=true`, `cos=0.9999767` |
| **`RWKV7-G1j-7.2B`** | `14.398 GB` | `32, 4096, 64, 16384, 480` | `15.71 tok/s` | `157.56` (`9.85/s`) | **`465.69`** (`7.28/s`, `1.36×` vs FP32-unpacked) | `7.120 ms` | `top1=true`, `max_err=8.11e-5` (`cos=1.0000000`) / `top1=true`, `cos=0.9999978` |
| **`RWKV7-G1j-13.3B`** | `~26.6 GB` | `61, 4096, 64, ...` | *(JIT verified)* | *(JIT verified)* | *(JIT verified)* | — | `21/21` PTX kernels JIT-verified on GB10 |

**Methodological caveat:** Aggregate `B=64` throughput (`465.7 tok/s`) equals **`7.28 tok/s` per stream**; it optimizes parallel Best-of-N search and asynchronous swarm throughput, not single-stream serial repair latency. Step-0 logit parity does not bound multi-step recurrent BF16 drift — N-step rollout drift against frozen CPU FP32 must be measured before runtime promotion.

---

## 2. Exact Total-VRAM & Pause-and-Verify Residency Economics (`RWKV7-7.2B` vs. `Qwen3-8B`)

Comparing models solely by parameter count omits the KV-cache memory and decode-bandwidth tax under Best-of-N and multi-round CEGIS workloads. From the real Hugging Face `config.json` files:

- **`RWKV7-G1j-7.2B`** (`L=32, C=4096, H=64, head_dim=64`):
  - Weights (BF16): `14.40 GiB`
  - Per-stream state (FP32 WKV `32×64×64×64×4 B` + shift `32×2×4096×4 B`): **`33.0 MiB` constant at any context length** (`1.5B` = `12.5 MiB/stream`, `13.3B` = `62.9 MiB/stream`).
- **`Qwen/Qwen3-8B`** (`L=36, hidden=4096, attn_heads=32, kv_heads=8, head_dim=128`, 4:1 GQA):
  - Weights (BF16): `~16.4 GiB`
  - Per-token KV-cache (BF16, K+V): `36 × 2 × 8 × 128 × 2 B` = **`144 KiB / token / stream`**.

| Serving Regime | `RWKV7-7.2B` Total VRAM | `RWKV7-13.3B` Total VRAM | `Qwen3-8B` Total VRAM *(divergent)* | `Qwen3-8B` *(50% shared prefix)* |
| --- | ---: | ---: | ---: | ---: |
| `B=64`, `1K` tokens | **`16.5 GiB`** | `30.5 GiB` | `25.4 GiB` | `~20.9 GiB` |
| `B=64`, `8K` tokens (multi-round CEGIS / module) | **`16.5 GiB`** | `30.5 GiB` | **`88.4 GiB`** *(OOMs 80 GB H100 & GB10 free RAM)* | `~52.4 GiB` |
| `B=64`, `32K` tokens (multi-file repo) | **`16.5 GiB`** | **`30.5 GiB`** | **`304.4 GiB`** *(4× H100)* | `~160.4 GiB` |
| **`1,000` resident `16K`-token agents** *(pause-for-verifier swarm)* | **`47.4 GiB`** *(1× GB10)* | `89.5 GiB` | **`2,266 GiB`** *(~28× H100)* | — |

### Serving Implications for `inference-lab`
1. **Pause-and-Verify Swarm Concurrency:** When code-generation agents pause `0.5–2 s` for Alive2 / Lean 4 verification, RWKV agents snapshot their entire long-context state in `12.5–33 MiB` (`~7 ms` memcpy), allowing `100×–1,000×` higher resident swarm concurrency per GiB without KV-cache pinning or prefill recomputation.
2. **Decode-Bandwidth Scaling:** At `B=64, L=8K`, `Qwen3-8B` must stream `~88.4 GiB/step` vs. `16.5 GiB/step` for `RWKV7-7.2B` (`5.4×` memory-bandwidth penalty per generated token).
3. **Mandatory Dual-Axis Evaluation:** Benchmark recurrent vs. Transformer models under **both** (a) **matched parameter count** (`RWKV7-7.2B` vs. `Qwen3-8B`) to expose any finite-state recall/copying cliff, and (b) **matched total VRAM budget** (`32–48 GiB` cap) measuring **verified solves per wall-second per GiB**.
