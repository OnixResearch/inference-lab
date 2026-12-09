//! Batch 8 aggregate orchestrator covering Issues #74–#84 (`batch8-suite`).
//!
//! Pure deterministic builder producing all 11 per-issue artifact bundles, aggregate top-level
//! `inputs.json`/`results.json`/`summary.md`, and exact SHA-256 `manifest.json`.

use crate::batch_common::BatchSpec;
pub use crate::batch_common::{assemble_batch_bundle, BatchBundle, SuiteArtifacts};
use crate::{
    apple_nvidia_sidecar, blink_cpu_free_serving, exl3_longctx_quant, hnet_byte_modeling,
    mimo_hysparse2_kv, pdl_breakable_graphs, qwen35_neuron_steering, saber_dflash2_power,
    silicon_codesign_audit, suite_artifacts, tensorlean_kernel_verify, tkcc_hillclimb_profile,
};

pub type Batch8Bundle = BatchBundle;

pub fn run_all() -> Result<Batch8Bundle, String> {
    let r74 = pdl_breakable_graphs::run_default_harness()?;
    let r75 = tensorlean_kernel_verify::run_default_harness()?;
    let r76 = blink_cpu_free_serving::run_default_harness()?;
    let r77 = qwen35_neuron_steering::run_default_harness()?;
    let r78 = hnet_byte_modeling::run_default_harness()?;
    let r79 = tkcc_hillclimb_profile::run_default_harness()?;
    let r80 = exl3_longctx_quant::run_default_harness()?;
    let r81 = saber_dflash2_power::run_default_harness()?;
    let r82 = mimo_hysparse2_kv::run_default_harness()?;
    let r83 = apple_nvidia_sidecar::run_default_harness()?;
    let r84 = silicon_codesign_audit::run_default_harness()?;

    let suites = vec![
        suite_artifacts!(
            74,
            "pdl-breakable-graphs",
            "issue-74-pdl-breakable-graphs",
            r74,
            pdl_breakable_graphs
        ),
        suite_artifacts!(
            75,
            "tensorlean-kernel-verify",
            "issue-75-tensorlean-kernel-verify",
            r75,
            tensorlean_kernel_verify
        ),
        suite_artifacts!(
            76,
            "blink-cpu-free-serving",
            "issue-76-blink-cpu-free-serving",
            r76,
            blink_cpu_free_serving
        ),
        suite_artifacts!(
            77,
            "qwen35-neuron-steering",
            "issue-77-qwen35-neuron-steering",
            r77,
            qwen35_neuron_steering
        ),
        suite_artifacts!(
            78,
            "hnet-byte-modeling",
            "issue-78-hnet-byte-modeling",
            r78,
            hnet_byte_modeling
        ),
        suite_artifacts!(
            79,
            "tkcc-hillclimb-profile",
            "issue-79-tkcc-hillclimb-profile",
            r79,
            tkcc_hillclimb_profile
        ),
        suite_artifacts!(
            80,
            "exl3-longctx-quant",
            "issue-80-exl3-longctx-quant",
            r80,
            exl3_longctx_quant
        ),
        suite_artifacts!(
            81,
            "saber-dflash2-power",
            "issue-81-saber-dflash2-power",
            r81,
            saber_dflash2_power
        ),
        suite_artifacts!(
            82,
            "mimo-hysparse2-kv",
            "issue-82-mimo-hysparse2-kv",
            r82,
            mimo_hysparse2_kv
        ),
        suite_artifacts!(
            83,
            "apple-nvidia-sidecar",
            "issue-83-apple-nvidia-sidecar",
            r83,
            apple_nvidia_sidecar
        ),
        suite_artifacts!(
            84,
            "silicon-codesign-audit",
            "issue-84-silicon-codesign-audit",
            r84,
            silicon_codesign_audit
        ),
    ];

    Ok(assemble_batch_bundle(
        suites,
        BatchSpec {
            batch_num: 8,
            issues: &[74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84],
            summary_title: "# Batch 8 Contract & Reference-Math Harness Suite (`#74`–`#84`)",
            hardware_line: "- Physical Blackwell/DGX Spark / SmartNIC RDMA / Strix Halo + RX 7900 XTX / Dual R9700 / Mac Studio + RTX 5090 eGPU / custom silicon execution: `false`",
            footer_note: "> All outputs are deterministic pure-Rust CPU contract verifications and numerical references (`default_enabled: false`). Physical accelerators, SmartNIC GPUDirect RDMA clusters, eGPU links, live model serves, fabricated silicon, and unlocated/unverified upstream artifacts remain explicit `unavailable_hardware_runtime` / `blocked_on_artifacts` gates. No external upstream claims are imported as acceptance gates.",
        },
    ))
}
