# Tasks

- [x] Implement bounded pure-Rust JSON parser (`src/json_parse.rs`) with zero panics and depth/size bounds.
- [x] Implement batch-jitter audit (`1, 4, 8`), `< 10s` delta hot-reload contract, and Mamba-2 SSM-state snapshot/inject contract (`src/nemotron_ssm_rsi.rs`).
- [x] Wire `nemotron-ssm-rsi` default harness and `--audit-batch-jitter` / `--bench-hot-reload` / `--validate-ssm-state` CLI modes in `src/main.rs`.
- [x] Add integration tests (`tests/nemotron_ssm_rsi.rs`) and verify `cargo fmt --all --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked --all-targets`, and `cargo test --locked --doc`.
- [x] Publish sanitized two-run byte-identical evidence under `evidence/nemotron_ssm_rsi/`.
