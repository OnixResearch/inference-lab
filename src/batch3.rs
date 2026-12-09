//! Batch 3 aggregate orchestrator covering Issues #12–#21 (`batch3-suite`).
//!
//! Pure deterministic builder producing all 10 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    deepseek_ref, djev_protocol, ggml_ops, graphical_sampling, mla_comparison, qwen38_quant,
    rsi_bench, rwkv_ggml, rwkv_leaf, sparse_moe, suite_artifacts,
};

pub type Batch3Bundle = BatchBundle;

pub fn run_all() -> Result<Batch3Bundle, String> {
    let r12 = rsi_bench::run_default_harness()?;
    let r13 = djev_protocol::run_default_harness()?;
    let r14 = rwkv_leaf::run_default_harness()?;
    let r15 = ggml_ops::run_default_harness()?;
    let r16 = rwkv_ggml::run_default_harness()?;
    let r17 = graphical_sampling::run_default_harness()?;
    let r18 = qwen38_quant::run_default_harness()?;
    let r19 = deepseek_ref::run_default_harness()?;
    let r20 = mla_comparison::run_default_harness()?;
    let r21 = sparse_moe::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(12, "rsi-bench", "issue-12-rsi-bench", r12, rsi_bench),
        suite_artifacts!(
            13,
            "djev-protocol",
            "issue-13-djev-protocol",
            r13,
            djev_protocol
        ),
        suite_artifacts!(14, "rwkv-leaf", "issue-14-rwkv-leaf", r14, rwkv_leaf),
        suite_artifacts!(15, "ggml-ops", "issue-15-ggml-ops", r15, ggml_ops),
        suite_artifacts!(16, "rwkv-ggml", "issue-16-rwkv-ggml", r16, rwkv_ggml),
        suite_artifacts!(
            17,
            "graphical-sampling",
            "issue-17-graphical-sampling",
            r17,
            graphical_sampling
        ),
        suite_artifacts!(
            18,
            "qwen38-quant",
            "issue-18-qwen38-quant",
            r18,
            qwen38_quant
        ),
        suite_artifacts!(
            19,
            "deepseek-ref",
            "issue-19-deepseek-ref",
            r19,
            deepseek_ref
        ),
        suite_artifacts!(
            20,
            "mla-comparison",
            "issue-20-mla-comparison",
            r20,
            mla_comparison
        ),
        suite_artifacts!(21, "sparse-moe", "issue-21-sparse-moe", r21, sparse_moe),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 3,
            issues: &[12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            summary_title: "# Batch 3 Contract & Reference-Math Harness Suite (`#12`–`#21`)",
            hardware_line: "- Physical GPU / CUDA / ggml binary / Tenstorrent P150x2 / JAX / Qwen3.8-27B live serve executed: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications, reference math, or explicit `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
