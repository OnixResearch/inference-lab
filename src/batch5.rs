//! Batch 5 aggregate orchestrator covering Issues #32–#39, #42, #44–#46 (`batch5-suite`).
//!
//! Pure deterministic builder producing all 12 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    biollm_protocol, compact_hybrids, cpu_contention, inkling_residuals, intervention_replay,
    native_recurrent_bench, nemotron_spark, phoenix_nano, qsa_state_coherence, quark_eval,
    split_m2_p150, suite_artifacts, tiered_eval,
};

pub type Batch5Bundle = BatchBundle;

pub fn run_all() -> Result<Batch5Bundle, String> {
    let r32 = qsa_state_coherence::run_default_harness()?;
    let r33 = inkling_residuals::run_default_harness()?;
    let r34 = phoenix_nano::run_default_harness()?;
    let r35 = nemotron_spark::run_default_harness()?;
    let r36 = compact_hybrids::run_default_harness()?;
    let r37 = native_recurrent_bench::run_default_harness()?;
    let r38 = tiered_eval::run_default_harness()?;
    let r39 = cpu_contention::run_default_harness()?;
    let r42 = split_m2_p150::run_default_harness()?;
    let r44 = quark_eval::run_default_harness()?;
    let r45 = intervention_replay::run_default_harness()?;
    let r46 = biollm_protocol::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(
            32,
            "qsa-state-coherence",
            "issue-32-qsa-state-coherence",
            r32,
            qsa_state_coherence
        ),
        suite_artifacts!(
            33,
            "inkling-residuals",
            "issue-33-inkling-residuals",
            r33,
            inkling_residuals
        ),
        suite_artifacts!(
            34,
            "phoenix-nano",
            "issue-34-phoenix-nano",
            r34,
            phoenix_nano
        ),
        suite_artifacts!(
            35,
            "nemotron-spark",
            "issue-35-nemotron-spark",
            r35,
            nemotron_spark
        ),
        suite_artifacts!(
            36,
            "compact-hybrids",
            "issue-36-compact-hybrids",
            r36,
            compact_hybrids
        ),
        suite_artifacts!(
            37,
            "native-recurrent-bench",
            "issue-37-native-recurrent-bench",
            r37,
            native_recurrent_bench
        ),
        suite_artifacts!(38, "tiered-eval", "issue-38-tiered-eval", r38, tiered_eval),
        suite_artifacts!(
            39,
            "cpu-contention",
            "issue-39-cpu-contention",
            r39,
            cpu_contention
        ),
        suite_artifacts!(
            42,
            "split-m2-p150",
            "issue-42-split-m2-p150",
            r42,
            split_m2_p150
        ),
        suite_artifacts!(44, "quark-eval", "issue-44-quark-eval", r44, quark_eval),
        suite_artifacts!(
            45,
            "intervention-replay",
            "issue-45-intervention-replay",
            r45,
            intervention_replay
        ),
        suite_artifacts!(
            46,
            "biollm-protocol",
            "issue-46-biollm-protocol",
            r46,
            biollm_protocol
        ),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 5,
            issues: &[32, 33, 34, 35, 36, 37, 38, 39, 42, 44, 45, 46],
            summary_title: "# Batch 5 Contract & Reference-Math Harness Suite (`#32`–`#39`, `#42`, `#44`–`#46`)",
            hardware_line: "- Physical GPU / M2 Ultra / P150 / Nemotron / Phoenix / Quark / BioLLM live execution: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications and numerical references. Physical accelerators, live model serves, and missing checkpoints/recordings remain explicit `unavailable_hardware_runtime` / `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
