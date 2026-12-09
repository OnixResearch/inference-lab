# Design: Qwen4-35B-A3B, Theta Weight-Space & Amazon Ergo Contracts

- **Pure functional core (`#![forbid(unsafe_code)]`, zero external deps, zero panics):**
  - `qwen4_moe_qualify`: exhaustive enums (`Qwen4QuantProfile`, `KvCachePrecision`, `SparkDeploymentMode`, `MemoryFitVerdict`, `RuntimeQualVerdict`, `ErgoPrecision`) with `const` architectural assertions (`30 GDN + 10 QSA == 40`, `40 / 4 == 10`, `QSA_BLOCK_SIZE == 4`).
  - `theta_weight_space`: exhaustive `ThetaBackbone` and `ThetaProbeVerdict` enums; fail-closed SHA-256 digest validation, finite-float enforcement, 48 GiB VRAM custody gate, and refinement non-regression check.
- **Imperative shell (`src/main.rs`):**
  - `inference-lab qwen4-moe-qualify --out NEW_DIR`
  - `inference-lab theta-weight-space --out NEW_DIR`
  - `inference-lab theta-weight-space --verify-probe --input PROBE.json --out NEW_DIR` (exit `0` on pass, `3` on fail-closed gate rejection)
- **Lattice-First orchestration (`workflows/qwen4-theta-prototype.ncl`):**
  - Fans out `qwen4-moe-qualify`, `theta-contract-suite`, and `theta-verify-live-probe` in parallel into a native `Merge(All)` barrier and summary seal node.
