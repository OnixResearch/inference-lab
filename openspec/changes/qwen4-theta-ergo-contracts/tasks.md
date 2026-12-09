# Tasks: Qwen4-35B-A3B, Theta Weight-Space & Amazon Ergo Contracts

- [x] Implement `src/qwen4_moe_qualify.rs` reusing `qwen38_longbook_gdn`, `qwen38_qsa`, `drafting`, and `nemotron_ssm_rsi`
- [x] Implement `src/theta_weight_space.rs` with 8 negative controls and `--verify-probe` live JSON verification
- [x] Wire CLI subcommands in `src/main.rs` and parser tests
- [x] Author native Lattice Nickel DAG `workflows/qwen4-theta-prototype.ncl`
- [x] Add integration tests in `tests/qwen4_theta_contracts.rs`
- [x] Run `cargo fmt --all --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked --all-targets`, and live Lattice DAG verification
- [x] Add `theta_lineage_screen` (`--verify-lineage`), 6 adversarial lineage/delta-composition negative controls, and native Lattice DAG `workflows/theta-lineage-and-delta.ncl` verified live on GB10 Option A outputs (`pass_functional_parity` + `pass_genuine_lineage_and_delta`)
