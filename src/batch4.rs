//! Batch 4 aggregate orchestrator covering Issues #22–#31 (`batch4-suite`).
//!
//! Pure deterministic builder producing all 10 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    expert_placement, flash_topk, hetero_rollout, kv_compression, macaq_r, mtp_decoder,
    nvfp4_mxfp8, qwen38_qsa, spark_engines, suite_artifacts, vision_infusion,
};

pub type Batch4Bundle = BatchBundle;

pub fn run_all() -> Result<Batch4Bundle, String> {
    let r22 = mtp_decoder::run_default_harness()?;
    let r23 = flash_topk::run_default_harness()?;
    let r24 = macaq_r::run_default_harness()?;
    let r25 = hetero_rollout::run_default_harness()?;
    let r26 = nvfp4_mxfp8::run_default_harness()?;
    let r27 = spark_engines::run_default_harness()?;
    let r28 = kv_compression::run_default_harness()?;
    let r29 = expert_placement::run_default_harness()?;
    let r30 = vision_infusion::run_default_harness()?;
    let r31 = qwen38_qsa::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(22, "mtp-decoder", "issue-22-mtp-decoder", r22, mtp_decoder),
        suite_artifacts!(23, "flash-topk", "issue-23-flash-topk", r23, flash_topk),
        suite_artifacts!(24, "macaq-r", "issue-24-macaq-r", r24, macaq_r),
        suite_artifacts!(
            25,
            "hetero-rollout",
            "issue-25-hetero-rollout",
            r25,
            hetero_rollout
        ),
        suite_artifacts!(26, "nvfp4-mxfp8", "issue-26-nvfp4-mxfp8", r26, nvfp4_mxfp8),
        suite_artifacts!(
            27,
            "spark-engines",
            "issue-27-spark-engines",
            r27,
            spark_engines
        ),
        suite_artifacts!(
            28,
            "kv-compression",
            "issue-28-kv-compression",
            r28,
            kv_compression
        ),
        suite_artifacts!(
            29,
            "expert-placement",
            "issue-29-expert-placement",
            r29,
            expert_placement
        ),
        suite_artifacts!(
            30,
            "vision-infusion",
            "issue-30-vision-infusion",
            r30,
            vision_infusion
        ),
        suite_artifacts!(31, "qwen38-qsa", "issue-31-qwen38-qsa", r31, qwen38_qsa),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 4,
            issues: &[22, 23, 24, 25, 26, 27, 28, 29, 30, 31],
            summary_title: "# Batch 4 Contract & Reference-Math Harness Suite (`#22`–`#31`)",
            hardware_line: "- Physical GPU / NVFP4 / TensorRT Edge-LLM / Hyperflare / RustingStrata / Qwen3.8-27B QSA live serve executed: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications and numerical references. Physical hardware and missing trained checkpoints remain explicit `unavailable_hardware_runtime` / `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
