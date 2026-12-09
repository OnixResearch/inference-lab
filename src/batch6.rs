//! Batch 6 aggregate orchestrator covering final Issues #47–#51, #53–#55, #57, #59, #61 (`batch6-suite`).
//!
//! Pure deterministic builder producing all 11 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    adv_spec_reasoning, clairic_extraction, decode_megakernels, harness_lora_compare,
    inkling_mini_serve, latent_feedback, maya_ik2_serve, nvme_coalescing, serving_hill_climb,
    simplehc_mhc, suite_artifacts, tufazip_online_codec,
};

pub type Batch6Bundle = BatchBundle;

pub fn run_all() -> Result<Batch6Bundle, String> {
    let r47 = adv_spec_reasoning::run_default_harness()?;
    let r48 = nvme_coalescing::run_default_harness()?;
    let r49 = harness_lora_compare::run_default_harness()?;
    let r50 = latent_feedback::run_default_harness()?;
    let r51 = simplehc_mhc::run_default_harness()?;
    let r53 = serving_hill_climb::run_default_harness()?;
    let r54 = tufazip_online_codec::run_default_harness()?;
    let r55 = clairic_extraction::run_default_harness()?;
    let r57 = inkling_mini_serve::run_default_harness()?;
    let r59 = maya_ik2_serve::run_default_harness()?;
    let r61 = decode_megakernels::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(
            47,
            "adv-spec-reasoning",
            "issue-47-adv-spec-reasoning",
            r47,
            adv_spec_reasoning
        ),
        suite_artifacts!(
            48,
            "nvme-coalescing",
            "issue-48-nvme-coalescing",
            r48,
            nvme_coalescing
        ),
        suite_artifacts!(
            49,
            "harness-lora-compare",
            "issue-49-harness-lora-compare",
            r49,
            harness_lora_compare
        ),
        suite_artifacts!(
            50,
            "latent-feedback",
            "issue-50-latent-feedback",
            r50,
            latent_feedback
        ),
        suite_artifacts!(
            51,
            "simplehc-mhc",
            "issue-51-simplehc-mhc",
            r51,
            simplehc_mhc
        ),
        suite_artifacts!(
            53,
            "serving-hill-climb",
            "issue-53-serving-hill-climb",
            r53,
            serving_hill_climb
        ),
        suite_artifacts!(
            54,
            "tufazip-online-codec",
            "issue-54-tufazip-online-codec",
            r54,
            tufazip_online_codec
        ),
        suite_artifacts!(
            55,
            "clairic-extraction",
            "issue-55-clairic-extraction",
            r55,
            clairic_extraction
        ),
        suite_artifacts!(
            57,
            "inkling-mini-serve",
            "issue-57-inkling-mini-serve",
            r57,
            inkling_mini_serve
        ),
        suite_artifacts!(
            59,
            "maya-ik2-serve",
            "issue-59-maya-ik2-serve",
            r59,
            maya_ik2_serve
        ),
        suite_artifacts!(
            61,
            "decode-megakernels",
            "issue-61-decode-megakernels",
            r61,
            decode_megakernels
        ),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 6,
            issues: &[47, 48, 49, 50, 51, 53, 54, 55, 57, 59, 61],
            summary_title: "# Batch 6 Contract & Reference-Math Harness Suite (`#47`–`#51`, `#53`–`#55`, `#57`, `#59`, `#61`)",
            hardware_line: "- Physical GPU / NVMe / 2xB200 / RTX 3090 sm_86 / DGX Spark / live server execution: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications and numerical references. Physical accelerators, NVMe drives, live model serves, and missing checkpoints/repos remain explicit `unavailable_hardware_runtime` / `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
