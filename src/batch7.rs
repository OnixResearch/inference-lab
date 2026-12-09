//! Batch 7 aggregate orchestrator covering Issues #62–#73 (`batch7-suite`).
//!
//! Pure deterministic builder producing all 12 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    disagg_kv_transfer, drafter_opd_replay, hypertune_kv_adapters, k2_uno_mova, lfm3_d1_decision,
    linquant_recurrent, qwen38_longbook_gdn, spark_copydrafter, spark_kv_checkpoint, spark_rdma_tp,
    suite_artifacts, ttf_ternary_qwen, varloop_budget_protocol,
};

pub type Batch7Bundle = BatchBundle;

pub fn run_all() -> Result<Batch7Bundle, String> {
    let r62 = disagg_kv_transfer::run_default_harness()?;
    let r63 = spark_rdma_tp::run_default_harness()?;
    let r64 = spark_kv_checkpoint::run_default_harness()?;
    let r65 = spark_copydrafter::run_default_harness()?;
    let r66 = hypertune_kv_adapters::run_default_harness()?;
    let r67 = qwen38_longbook_gdn::run_default_harness()?;
    let r68 = linquant_recurrent::run_default_harness()?;
    let r69 = varloop_budget_protocol::run_default_harness()?;
    let r70 = ttf_ternary_qwen::run_default_harness()?;
    let r71 = drafter_opd_replay::run_default_harness()?;
    let r72 = k2_uno_mova::run_default_harness()?;
    let r73 = lfm3_d1_decision::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(
            62,
            "disagg-kv-transfer",
            "issue-62-disagg-kv-transfer",
            r62,
            disagg_kv_transfer
        ),
        suite_artifacts!(
            63,
            "spark-rdma-tp",
            "issue-63-spark-rdma-tp",
            r63,
            spark_rdma_tp
        ),
        suite_artifacts!(
            64,
            "spark-kv-checkpoint",
            "issue-64-spark-kv-checkpoint",
            r64,
            spark_kv_checkpoint
        ),
        suite_artifacts!(
            65,
            "spark-copydrafter",
            "issue-65-spark-copydrafter",
            r65,
            spark_copydrafter
        ),
        suite_artifacts!(
            66,
            "hypertune-kv-adapters",
            "issue-66-hypertune-kv-adapters",
            r66,
            hypertune_kv_adapters
        ),
        suite_artifacts!(
            67,
            "qwen38-longbook-gdn",
            "issue-67-qwen38-longbook-gdn",
            r67,
            qwen38_longbook_gdn
        ),
        suite_artifacts!(
            68,
            "linquant-recurrent",
            "issue-68-linquant-recurrent",
            r68,
            linquant_recurrent
        ),
        suite_artifacts!(
            69,
            "varloop-budget-protocol",
            "issue-69-varloop-budget-protocol",
            r69,
            varloop_budget_protocol
        ),
        suite_artifacts!(
            70,
            "ttf-ternary-qwen",
            "issue-70-ttf-ternary-qwen",
            r70,
            ttf_ternary_qwen
        ),
        suite_artifacts!(
            71,
            "drafter-opd-replay",
            "issue-71-drafter-opd-replay",
            r71,
            drafter_opd_replay
        ),
        suite_artifacts!(72, "k2-uno-mova", "issue-72-k2-uno-mova", r72, k2_uno_mova),
        suite_artifacts!(
            73,
            "lfm3-d1-decision",
            "issue-73-lfm3-d1-decision",
            r73,
            lfm3_d1_decision
        ),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 7,
            issues: &[62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73],
            summary_title: "# Batch 7 Contract & Reference-Math Harness Suite (`#62`–`#73`)",
            hardware_line: "- Physical DGX Spark / Apple Mac Studio / RDMA / H100 CUDA 13.0 / 12 GB VRAM / live server execution: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications and numerical references (`default_enabled: false`). Physical accelerators, multi-host 10GbE/RDMA clusters, live model serves, and unlocated/unverified upstream artifacts remain explicit `unavailable_hardware_runtime` / `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
