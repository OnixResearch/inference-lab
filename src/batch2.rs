//! Batch 2 aggregate orchestrator covering Issues #2–#11 (`batch2-suite`).
//!
//! Pure deterministic builder producing all 10 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    adaptive_spec, deepseek_spark, drafting, kernel_opt, kv_routing, learned_compiler, lifecycle,
    proof_completion, serving_bench, structured_read, suite_artifacts,
};

pub type Batch2Bundle = BatchBundle;

pub fn run_all() -> Result<Batch2Bundle, String> {
    let r2 = proof_completion::run_default_harness();
    let r3 = drafting::run_default_harness()?;
    let r4 = kernel_opt::run_default_harness()?;
    let r5 = kv_routing::run_default_harness();
    let r6 = adaptive_spec::run_default_harness()?;
    let r7 = serving_bench::run_default_harness();
    let r8 = deepseek_spark::run_default_harness();
    let r9 = learned_compiler::run_default_harness();
    let r10 = structured_read::run_default_harness();
    let r11 = lifecycle::run_default_harness();

    let suites = vec![
        suite_artifacts!(
            2,
            "proof-completion",
            "issue-02-proof-completion",
            r2,
            proof_completion
        ),
        suite_artifacts!(3, "drafting", "issue-03-drafting", r3, drafting),
        suite_artifacts!(4, "kernel-opt", "issue-04-kernel-opt", r4, kernel_opt),
        suite_artifacts!(5, "kv-routing", "issue-05-kv-routing", r5, kv_routing),
        suite_artifacts!(
            6,
            "adaptive-spec",
            "issue-06-adaptive-spec",
            r6,
            adaptive_spec
        ),
        suite_artifacts!(
            7,
            "serving-bench",
            "issue-07-serving-bench",
            r7,
            serving_bench
        ),
        suite_artifacts!(
            8,
            "deepseek-spark",
            "issue-08-deepseek-spark",
            r8,
            deepseek_spark
        ),
        suite_artifacts!(
            9,
            "learned-compiler",
            "issue-09-learned-compiler",
            r9,
            learned_compiler
        ),
        suite_artifacts!(
            10,
            "structured-read",
            "issue-10-structured-read",
            r10,
            structured_read
        ),
        suite_artifacts!(11, "lifecycle", "issue-11-lifecycle", r11, lifecycle),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 2,
            issues: &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            summary_title: "# Batch 2 Contract Harness Suite (`#2`–`#11`)",
            hardware_line: "- Physical GPU / Spark / Tenstorrent / RDMA / Darwin / live model executed: `false`",
            footer_note: "> All outputs are deterministic CPU contract verifications or explicit `blocked_on_artifacts` inventories. No external claims are imported as acceptance gates.",
        },
    ))
}
