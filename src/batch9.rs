//! Batch 9 aggregate orchestrator covering Issues #85–#95 (`batch9-suite`).
//!
//! Pure deterministic builder producing all 11 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    alora_prefix_cache, anchor_label_drafter, knowledgator_sys1_extract, ling_fp8kv_alloc_cap,
    link_sparse_attention, loop_kv_compression, mit_qda_quant, moe_spec_roofline,
    parasite_feature_control, perseus_mpk_rdma, suite_artifacts, unlimited_ocr_longdoc,
};

pub type Batch9Bundle = BatchBundle;

pub fn run_all() -> Result<Batch9Bundle, String> {
    let r85 = link_sparse_attention::run_default_harness()?;
    let r86 = mit_qda_quant::run_default_harness()?;
    let r87 = knowledgator_sys1_extract::run_default_harness()?;
    let r88 = unlimited_ocr_longdoc::run_default_harness()?;
    let r89 = loop_kv_compression::run_default_harness()?;
    let r90 = alora_prefix_cache::run_default_harness()?;
    let r91 = perseus_mpk_rdma::run_default_harness()?;
    let r92 = moe_spec_roofline::run_default_harness()?;
    let r93 = anchor_label_drafter::run_default_harness()?;
    let r94 = parasite_feature_control::run_default_harness()?;
    let r95 = ling_fp8kv_alloc_cap::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(
            85,
            "link-sparse-attention",
            "issue-85-link-sparse-attention",
            r85,
            link_sparse_attention
        ),
        suite_artifacts!(
            86,
            "mit-qda-quant",
            "issue-86-mit-qda-quant",
            r86,
            mit_qda_quant
        ),
        suite_artifacts!(
            87,
            "knowledgator-sys1-extract",
            "issue-87-knowledgator-sys1-extract",
            r87,
            knowledgator_sys1_extract
        ),
        suite_artifacts!(
            88,
            "unlimited-ocr-longdoc",
            "issue-88-unlimited-ocr-longdoc",
            r88,
            unlimited_ocr_longdoc
        ),
        suite_artifacts!(
            89,
            "loop-kv-compression",
            "issue-89-loop-kv-compression",
            r89,
            loop_kv_compression
        ),
        suite_artifacts!(
            90,
            "alora-prefix-cache",
            "issue-90-alora-prefix-cache",
            r90,
            alora_prefix_cache
        ),
        suite_artifacts!(
            91,
            "perseus-mpk-rdma",
            "issue-91-perseus-mpk-rdma",
            r91,
            perseus_mpk_rdma
        ),
        suite_artifacts!(
            92,
            "moe-spec-roofline",
            "issue-92-moe-spec-roofline",
            r92,
            moe_spec_roofline
        ),
        suite_artifacts!(
            93,
            "anchor-label-drafter",
            "issue-93-anchor-label-drafter",
            r93,
            anchor_label_drafter
        ),
        suite_artifacts!(
            94,
            "parasite-feature-control",
            "issue-94-parasite-feature-control",
            r94,
            parasite_feature_control
        ),
        suite_artifacts!(
            95,
            "ling-fp8kv-alloc-cap",
            "issue-95-ling-fp8kv-alloc-cap",
            r95,
            ling_fp8kv_alloc_cap
        ),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 9,
            issues: &[85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95],
            summary_title: "# Batch 9 Contract & Reference-Math Harness Suite (`#85`–`#95`)",
            hardware_line: "- Physical GPU / DGX Spark GB10 / 2-node RDMA / vLLM+SGLang OCR / live model execution: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications and numerical references (`default_enabled: false`). Physical accelerators, DGX Spark GB10 262K serves, 2-node RDMA clusters, live model serves, and unlocated public upstream artifacts remain explicit `unavailable_hardware_runtime` / `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
