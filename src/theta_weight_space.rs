//! Weight Space Labs Theta (`weightspacelabs/theta`) Weight-Reconstruction & LoRA-Delta
//! Fidelity Verification Contract.
//!
//! Pure deterministic, dependency-free Rust core (`unsafe_code = "forbid"`, zero `unwrap()`,
//! `expect()`, or `panic!()` in non-test code).
//!
//! Supports BOTH:
//! 1. Deterministic `bounded_contract_harness` self-verification + 8 adversarial negative controls.
//! 2. Fail-closed verification of live GPU probe receipts (`--verify-probe --input <probe.json>`)
//!    captured from `wsl-theta` (`theta-200M`, `theta-1B`, `theta-3B`, MIT) on DGX Spark GB10
//!    under `MemoryMax=48G` custody.
//!
//! Pinned upstream spec (observed 2026-12-09; vendor vision/CIFAR speedup claims are strictly
//! `unverified_non_gating` related work):
//! - `window_size = 2048`, `pad_windows = true`, `signal_dims = {description: 512, lape: 512}`.

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, quote, sha256_hex};
use crate::json_parse::{get_bool, get_f64, get_opt_str, get_str, get_u64, get_usize, parse_json};
use crate::provenance::{DigestRef, ExecutionClass, HardwareGate, OutcomeStatus};

pub const MODULE_SCHEMA: &str = "inference-lab.theta-weight-space.v1";
pub const LINEAGE_SCHEMA: &str = "inference-lab.theta-lineage-screen.v1";
pub const THETA_REPO: &str = "weightspacelabs/theta";
pub const THETA_LICENSE: &str = "MIT";
pub const THETA_WINDOW_SIZE: usize = 2048;
pub const THETA_SIGNAL_DIM: usize = 512;
pub const DEFAULT_CUSTODY_MAX_VRAM_MB: f64 = 49_152.0; // 48 GiB
pub const DEFAULT_MIN_COSINE_FLOOR: f64 = 0.85;
pub const DEFAULT_MAX_REFINEMENT_REGRESSION_TOL: f64 = 1e-4;
pub const DEFAULT_DELTA_FUNC_PRESERVATION_FLOOR: f64 = 0.99;
pub const MAX_PROBE_TARGETS: usize = 64;
pub const MAX_LINEAGE_CHECKPOINTS: usize = 64;
pub const MAX_LINEAGE_PAIRS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThetaBackbone {
    Theta200M,
    Theta1B,
    Theta3B,
}

impl ThetaBackbone {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Theta200M => "weightspacelabs/theta-200M",
            Self::Theta1B => "weightspacelabs/theta-1B",
            Self::Theta3B => "weightspacelabs/theta-3B",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s {
            "weightspacelabs/theta-200M" | "theta-200M" => Ok(Self::Theta200M),
            "weightspacelabs/theta-1B" | "theta-1B" => Ok(Self::Theta1B),
            "weightspacelabs/theta-3B" | "theta-3B" => Ok(Self::Theta3B),
            other => Err(format!("unsupported Theta backbone `{other}`")),
        }
    }

    pub const fn checkpoint_gib_estimate(self) -> f64 {
        match self {
            Self::Theta200M => 0.9,
            Self::Theta1B => 4.8,
            Self::Theta3B => 13.8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThetaWindowPlan {
    pub param_count: u64,
    pub window_size: usize,
    pub pad_windows: bool,
    pub window_count: u64,
    pub padded_elements: u64,
    pub latent_tokens_2x_compressed: u64,
}

/// Exact padded-window calculation matching `WeightSpacePipeline::PIPELINE_CONFIG`.
/// Note: `ThetaTokenizer` packs matrix weight slices (up to 512 floats per weight token)
/// into `window_size = 2048` token windows, so any non-empty model uses at least `1` window.
pub fn compute_theta_window_plan(
    param_count: u64,
    pad_windows: bool,
) -> Result<ThetaWindowPlan, String> {
    if !pad_windows {
        return Err("released Theta checkpoints require pad_windows = true".into());
    }
    if param_count == 0 {
        return Err("param_count must be > 0".into());
    }
    let ws = THETA_WINDOW_SIZE as u64;
    let max_scalars_per_window = ws.saturating_mul(512);
    let window_count = param_count.div_ceil(max_scalars_per_window).max(1);
    let padded_elements = window_count.saturating_mul(ws);
    let latent_tokens_2x_compressed = padded_elements / 2;
    Ok(ThetaWindowPlan {
        param_count,
        window_size: THETA_WINDOW_SIZE,
        pad_windows,
        window_count,
        padded_elements,
        latent_tokens_2x_compressed,
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThetaTargetProbe {
    pub target_name: String,
    pub target_kind: String,
    pub param_count: u64,
    pub window_count: u64,
    pub pad_windows: bool,
    pub lape_keys_total: usize,
    pub lape_keys_matched: usize,
    pub input_sha256: String,
    pub raw_decoded_sha256: String,
    pub refined_decoded_sha256: String,
    pub refine_steps: usize,
    pub raw_weight_cosine: f64,
    pub refined_weight_cosine: f64,
    pub raw_rel_l2_err: f64,
    pub refined_rel_l2_err: f64,
    pub raw_func_cosine: f64,
    pub refined_func_cosine: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub refine_ms: f64,
    pub peak_vram_mb: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThetaProbePayload {
    pub schema: String,
    pub backbone: ThetaBackbone,
    pub device_name: String,
    pub custody_max_vram_mb: f64,
    pub min_cosine_floor: f64,
    pub targets: Vec<ThetaTargetProbe>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThetaProbeVerdict {
    PassFunctionalParity,
    PassReconstructionImproved,
    FailQualityFloor,
    FailRefinementRegression,
    FailCustodyCap,
    FailInvalidPayload,
}

impl ThetaProbeVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PassFunctionalParity => "pass_functional_parity",
            Self::PassReconstructionImproved => "pass_reconstruction_improved",
            Self::FailQualityFloor => "fail_quality_floor",
            Self::FailRefinementRegression => "fail_refinement_regression",
            Self::FailCustodyCap => "fail_custody_cap",
            Self::FailInvalidPayload => "fail_invalid_payload",
        }
    }

    pub const fn is_pass(self) -> bool {
        matches!(
            self,
            Self::PassFunctionalParity | Self::PassReconstructionImproved
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThetaTargetEvaluation {
    pub target_name: String,
    pub target_kind: String,
    pub expected_min_windows: u64,
    pub observed_windows: u64,
    pub lape_coverage_ratio: f64,
    pub cosine_delta: f64,
    pub rel_l2_delta: f64,
    pub verdict: ThetaProbeVerdict,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct ThetaVerificationReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub backbone: ThetaBackbone,
    pub device_name: String,
    pub custody_max_vram_mb: f64,
    pub evaluations: Vec<ThetaTargetEvaluation>,
    pub overall_verdict: ThetaProbeVerdict,
    pub report_digest: DigestRef,
}

fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[must_use]
pub fn evaluate_theta_target(
    t: &ThetaTargetProbe,
    custody_max_vram_mb: f64,
    min_cosine_floor: f64,
) -> ThetaTargetEvaluation {
    let invalid = |msg: String| ThetaTargetEvaluation {
        target_name: t.target_name.clone(),
        target_kind: t.target_kind.clone(),
        expected_min_windows: 0,
        observed_windows: t.window_count,
        lape_coverage_ratio: 0.0,
        cosine_delta: 0.0,
        rel_l2_delta: 0.0,
        verdict: ThetaProbeVerdict::FailInvalidPayload,
        detail: msg,
    };

    let plan = match compute_theta_window_plan(t.param_count, t.pad_windows) {
        Ok(p) => p,
        Err(e) => return invalid(e),
    };
    if t.window_count < plan.window_count {
        return invalid(format!(
            "window_count {} < minimum padded windows {}",
            t.window_count, plan.window_count
        ));
    }
    if t.lape_keys_total == 0 || t.lape_keys_matched > t.lape_keys_total {
        return invalid("invalid LAPE key coverage counts".into());
    }
    if !is_valid_sha256(&t.input_sha256)
        || !is_valid_sha256(&t.raw_decoded_sha256)
        || !is_valid_sha256(&t.refined_decoded_sha256)
    {
        return invalid("invalid 64-hex SHA-256 digest in probe payload".into());
    }
    let floats = [
        t.raw_weight_cosine,
        t.refined_weight_cosine,
        t.raw_rel_l2_err,
        t.refined_rel_l2_err,
        t.raw_func_cosine,
        t.refined_func_cosine,
        t.encode_ms,
        t.decode_ms,
        t.refine_ms,
        t.peak_vram_mb,
        custody_max_vram_mb,
        min_cosine_floor,
    ];
    if floats.iter().any(|v| !v.is_finite())
        || t.raw_rel_l2_err < 0.0
        || t.refined_rel_l2_err < 0.0
        || t.encode_ms < 0.0
        || t.decode_ms < 0.0
        || t.refine_ms < 0.0
        || t.peak_vram_mb < 0.0
    {
        return invalid("non-finite or negative metric in probe payload".into());
    }

    let lape_coverage = (t.lape_keys_matched as f64) / (t.lape_keys_total as f64);
    let cosine_delta = t.refined_weight_cosine - t.raw_weight_cosine;
    let rel_l2_delta = t.refined_rel_l2_err - t.raw_rel_l2_err;

    if t.peak_vram_mb > custody_max_vram_mb {
        return ThetaTargetEvaluation {
            target_name: t.target_name.clone(),
            target_kind: t.target_kind.clone(),
            expected_min_windows: plan.window_count,
            observed_windows: t.window_count,
            lape_coverage_ratio: lape_coverage,
            cosine_delta,
            rel_l2_delta,
            verdict: ThetaProbeVerdict::FailCustodyCap,
            detail: format!(
                "peak_vram_mb {:.1} exceeds custody cap {:.1}",
                t.peak_vram_mb, custody_max_vram_mb
            ),
        };
    }

    if t.refine_steps > 0
        && t.refined_rel_l2_err > t.raw_rel_l2_err + DEFAULT_MAX_REFINEMENT_REGRESSION_TOL
    {
        return ThetaTargetEvaluation {
            target_name: t.target_name.clone(),
            target_kind: t.target_kind.clone(),
            expected_min_windows: plan.window_count,
            observed_windows: t.window_count,
            lape_coverage_ratio: lape_coverage,
            cosine_delta,
            rel_l2_delta,
            verdict: ThetaProbeVerdict::FailRefinementRegression,
            detail: format!(
                "refinement increased rel_l2 from {:.4} to {:.4}",
                t.raw_rel_l2_err, t.refined_rel_l2_err
            ),
        };
    }

    let (verdict, detail) = if t.refined_weight_cosine >= min_cosine_floor
        && t.refined_func_cosine >= min_cosine_floor
    {
        (
            ThetaProbeVerdict::PassFunctionalParity,
            format!(
                "weight_cos {:.4} -> {:.4}, func_cos {:.4} -> {:.4}, rel_l2 {:.4} -> {:.4}",
                t.raw_weight_cosine,
                t.refined_weight_cosine,
                t.raw_func_cosine,
                t.refined_func_cosine,
                t.raw_rel_l2_err,
                t.refined_rel_l2_err
            ),
        )
    } else if t.refine_steps > 0 && t.refined_rel_l2_err < t.raw_rel_l2_err {
        (
            ThetaProbeVerdict::PassReconstructionImproved,
            format!(
                "improved rel_l2 {:.4} -> {:.4} (below strict {:.2} functional parity floor; weight_cos {:.4}, func_cos {:.4})",
                t.raw_rel_l2_err,
                t.refined_rel_l2_err,
                min_cosine_floor,
                t.refined_weight_cosine,
                t.refined_func_cosine
            ),
        )
    } else {
        (
            ThetaProbeVerdict::FailQualityFloor,
            format!(
                "refined_weight_cos {:.4}, refined_func_cos {:.4} below floor {:.2} without L2 improvement",
                t.refined_weight_cosine, t.refined_func_cosine, min_cosine_floor
            ),
        )
    };

    ThetaTargetEvaluation {
        target_name: t.target_name.clone(),
        target_kind: t.target_kind.clone(),
        expected_min_windows: plan.window_count,
        observed_windows: t.window_count,
        lape_coverage_ratio: lape_coverage,
        cosine_delta,
        rel_l2_delta,
        verdict,
        detail,
    }
}

#[must_use]
pub fn verify_theta_probe(
    payload: &ThetaProbePayload,
    live_hardware: bool,
) -> ThetaVerificationReport {
    let mut evaluations = Vec::with_capacity(payload.targets.len());
    let mut overall = ThetaProbeVerdict::PassFunctionalParity;

    if payload.targets.is_empty() || payload.targets.len() > MAX_PROBE_TARGETS {
        overall = ThetaProbeVerdict::FailInvalidPayload;
    } else {
        for t in &payload.targets {
            let ev =
                evaluate_theta_target(t, payload.custody_max_vram_mb, payload.min_cosine_floor);
            if !ev.verdict.is_pass() {
                overall = ev.verdict;
            } else if ev.verdict == ThetaProbeVerdict::PassReconstructionImproved
                && overall == ThetaProbeVerdict::PassFunctionalParity
            {
                overall = ThetaProbeVerdict::PassReconstructionImproved;
            }
            evaluations.push(ev);
        }
    }

    let digest_src = format!(
        "{}:{}:{}:{}:{}",
        payload.schema,
        payload.backbone.as_str(),
        payload.device_name,
        evaluations.len(),
        overall.as_str()
    );
    ThetaVerificationReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        hardware_gate: if live_hardware {
            HardwareGate {
                target_hardware: payload.device_name.clone(),
                status: ExecutionClass::BoundedContractHarness,
                reason: "Verified live GPU probe receipt against fail-closed Theta fidelity & custody contract".into(),
            }
        } else {
            HardwareGate::unavailable(
                "dgx_spark_gb10_theta",
                "Bounded CPU contract suite; pass --verify-probe --input <gb10_probe.json> to verify live GPU telemetry",
            )
        },
        backbone: payload.backbone,
        device_name: payload.device_name.clone(),
        custody_max_vram_mb: payload.custody_max_vram_mb,
        evaluations,
        overall_verdict: overall,
        report_digest: DigestRef::sha256(digest_src.as_bytes()),
    }
}

pub fn parse_theta_probe_json(raw: &str) -> Result<ThetaProbePayload, String> {
    let root_val = parse_json(raw)?;
    let root = root_val.as_object()?;
    let schema = get_opt_str(root, "schema")?
        .map(str::to_string)
        .unwrap_or_else(|| MODULE_SCHEMA.to_string());
    let backbone_str = get_str(root, "backbone")?;
    let backbone = ThetaBackbone::parse_str(backbone_str)?;
    let device_name = get_str(root, "device_name")?.to_string();
    let custody_max_vram_mb = get_f64(root, "custody_max_vram_mb")?;
    let min_cosine_floor = get_f64(root, "min_cosine_floor")?;
    let targets_val = root
        .get("targets")
        .ok_or_else(|| "missing `targets` array".to_string())?;
    let arr = targets_val.as_array()?;
    if arr.is_empty() || arr.len() > MAX_PROBE_TARGETS {
        return Err(format!(
            "`targets` length {} outside 1..={MAX_PROBE_TARGETS}",
            arr.len()
        ));
    }
    let mut targets = Vec::with_capacity(arr.len());
    for item_val in arr {
        let item = item_val.as_object()?;
        targets.push(ThetaTargetProbe {
            target_name: get_str(item, "target_name")?.to_string(),
            target_kind: get_str(item, "target_kind")?.to_string(),
            param_count: get_u64(item, "param_count")?,
            window_count: get_u64(item, "window_count")?,
            pad_windows: get_bool(item, "pad_windows")?,
            lape_keys_total: get_usize(item, "lape_keys_total")?,
            lape_keys_matched: get_usize(item, "lape_keys_matched")?,
            input_sha256: get_str(item, "input_sha256")?.to_string(),
            raw_decoded_sha256: get_str(item, "raw_decoded_sha256")?.to_string(),
            refined_decoded_sha256: get_str(item, "refined_decoded_sha256")?.to_string(),
            refine_steps: get_usize(item, "refine_steps")?,
            raw_weight_cosine: get_f64(item, "raw_weight_cosine")?,
            refined_weight_cosine: get_f64(item, "refined_weight_cosine")?,
            raw_rel_l2_err: get_f64(item, "raw_rel_l2_err")?,
            refined_rel_l2_err: get_f64(item, "refined_rel_l2_err")?,
            raw_func_cosine: get_f64(item, "raw_func_cosine")?,
            refined_func_cosine: get_f64(item, "refined_func_cosine")?,
            encode_ms: get_f64(item, "encode_ms")?,
            decode_ms: get_f64(item, "decode_ms")?,
            refine_ms: get_f64(item, "refine_ms")?,
            peak_vram_mb: get_f64(item, "peak_vram_mb")?,
        });
    }
    Ok(ThetaProbePayload {
        schema,
        backbone,
        device_name,
        custody_max_vram_mb,
        min_cosine_floor,
        targets,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThetaNegativeControl {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct ThetaContractSuiteReport {
    pub report: ThetaVerificationReport,
    pub negative_controls: Vec<ThetaNegativeControl>,
    pub status: OutcomeStatus,
}

fn synthetic_target() -> ThetaTargetProbe {
    ThetaTargetProbe {
        target_name: "rsi_lora_r16_qkv_synthetic".into(),
        target_kind: "lora_r16_adapter".into(),
        param_count: 131_072,
        window_count: 64,
        pad_windows: true,
        lape_keys_total: 4,
        lape_keys_matched: 4,
        input_sha256: sha256_hex(b"theta_synthetic_input_v1"),
        raw_decoded_sha256: sha256_hex(b"theta_synthetic_raw_v1"),
        refined_decoded_sha256: sha256_hex(b"theta_synthetic_refined_v1"),
        refine_steps: 10,
        raw_weight_cosine: 0.78,
        refined_weight_cosine: 0.94,
        raw_rel_l2_err: 0.62,
        refined_rel_l2_err: 0.31,
        raw_func_cosine: 0.81,
        refined_func_cosine: 0.96,
        encode_ms: 42.5,
        decode_ms: 38.2,
        refine_ms: 195.0,
        peak_vram_mb: 3_200.0,
    }
}

#[must_use]
pub fn run_default_contract_suite() -> ThetaContractSuiteReport {
    let base = synthetic_target();
    let payload = ThetaProbePayload {
        schema: MODULE_SCHEMA.into(),
        backbone: ThetaBackbone::Theta200M,
        device_name: "bounded_cpu_contract_fixture".into(),
        custody_max_vram_mb: DEFAULT_CUSTODY_MAX_VRAM_MB,
        min_cosine_floor: DEFAULT_MIN_COSINE_FLOOR,
        targets: vec![base.clone()],
    };
    let report = verify_theta_probe(&payload, false);

    let mut controls = Vec::with_capacity(8);

    // 1. Unpadded window rejected.
    let mut c1 = base.clone();
    c1.pad_windows = false;
    let e1 = evaluate_theta_target(&c1, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_unpadded_windows",
        passed: e1.verdict == ThetaProbeVerdict::FailInvalidPayload,
        detail: e1.detail,
    });

    // 2. Zero param count rejected.
    let mut c2 = base.clone();
    c2.param_count = 0;
    let e2 = evaluate_theta_target(&c2, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_zero_param_count",
        passed: e2.verdict == ThetaProbeVerdict::FailInvalidPayload,
        detail: e2.detail,
    });

    // 3. Zero/under-reported window count rejected.
    let mut c3 = base.clone();
    c3.window_count = 0;
    let e3 = evaluate_theta_target(&c3, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_underreported_window_count",
        passed: e3.verdict == ThetaProbeVerdict::FailInvalidPayload,
        detail: e3.detail,
    });

    // 4. NaN cosine rejected.
    let mut c4 = base.clone();
    c4.refined_weight_cosine = f64::NAN;
    let e4 = evaluate_theta_target(&c4, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_nan_metric",
        passed: e4.verdict == ThetaProbeVerdict::FailInvalidPayload,
        detail: e4.detail,
    });

    // 5. Invalid SHA-256 digest rejected.
    let mut c5 = base.clone();
    c5.input_sha256 = "not_a_sha256".into();
    let e5 = evaluate_theta_target(&c5, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_invalid_sha256_digest",
        passed: e5.verdict == ThetaProbeVerdict::FailInvalidPayload,
        detail: e5.detail,
    });

    // 6. VRAM exceeding 48 GiB custody cap rejected.
    let mut c6 = base.clone();
    c6.peak_vram_mb = 52_000.0;
    let e6 = evaluate_theta_target(&c6, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_vram_custody_breach",
        passed: e6.verdict == ThetaProbeVerdict::FailCustodyCap,
        detail: e6.detail,
    });

    // 7. Refinement L2 regression rejected.
    let mut c7 = base.clone();
    c7.refined_rel_l2_err = c7.raw_rel_l2_err + 0.15;
    let e7 = evaluate_theta_target(&c7, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_refinement_l2_regression",
        passed: e7.verdict == ThetaProbeVerdict::FailRefinementRegression,
        detail: e7.detail,
    });

    // 8. Quality below floor without refinement improvement rejected.
    let mut c8 = base.clone();
    c8.refine_steps = 0;
    c8.refined_weight_cosine = 0.25;
    c8.refined_func_cosine = 0.20;
    let e8 = evaluate_theta_target(&c8, DEFAULT_CUSTODY_MAX_VRAM_MB, DEFAULT_MIN_COSINE_FLOOR);
    controls.push(ThetaNegativeControl {
        name: "reject_below_quality_floor",
        passed: e8.verdict == ThetaProbeVerdict::FailQualityFloor,
        detail: e8.detail,
    });

    let all_pass = report.overall_verdict.is_pass() && controls.iter().all(|c| c.passed);
    ThetaContractSuiteReport {
        report,
        negative_controls: controls,
        status: if all_pass {
            OutcomeStatus::Accepted
        } else {
            OutcomeStatus::Invalid
        },
    }
}

#[must_use]
pub fn inputs_json(backbone: ThetaBackbone, live_mode: bool) -> String {
    format!(
        "{{\n  \"schema\": {},\n  \"theta_repo\": {},\n  \"theta_license\": {},\n  \"backbone\": {},\n  \"window_size\": {},\n  \"signal_dim\": {},\n  \"live_probe_mode\": {}\n}}\n",
        quote(MODULE_SCHEMA),
        quote(THETA_REPO),
        quote(THETA_LICENSE),
        quote(backbone.as_str()),
        THETA_WINDOW_SIZE,
        THETA_SIGNAL_DIM,
        live_mode,
    )
}

#[must_use]
pub fn report_to_json(
    report: &ThetaVerificationReport,
    nc: Option<&[ThetaNegativeControl]>,
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"schema\": {},", quote(MODULE_SCHEMA));
    let _ = writeln!(
        out,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    );
    let _ = writeln!(
        out,
        "  \"hardware_gate\": {},",
        report.hardware_gate.to_json()
    );
    let _ = writeln!(out, "  \"backbone\": {},", quote(report.backbone.as_str()));
    let _ = writeln!(out, "  \"device_name\": {},", quote(&report.device_name));
    let _ = writeln!(
        out,
        "  \"custody_max_vram_mb\": {},",
        finite_f64(report.custody_max_vram_mb)
    );
    let _ = writeln!(
        out,
        "  \"overall_verdict\": {},",
        quote(report.overall_verdict.as_str())
    );
    let _ = writeln!(out, "  \"evaluations\": [");
    for (idx, ev) in report.evaluations.iter().enumerate() {
        let comma = if idx + 1 == report.evaluations.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"target_name\": {}, \"target_kind\": {}, \"expected_min_windows\": {}, \"observed_windows\": {}, \"lape_coverage_ratio\": {}, \"cosine_delta\": {}, \"rel_l2_delta\": {}, \"verdict\": {}, \"detail\": {}}}{}",
            quote(&ev.target_name),
            quote(&ev.target_kind),
            ev.expected_min_windows,
            ev.observed_windows,
            finite_f64(ev.lape_coverage_ratio),
            finite_f64(ev.cosine_delta),
            finite_f64(ev.rel_l2_delta),
            quote(ev.verdict.as_str()),
            quote(&ev.detail),
            comma,
        );
    }
    let _ = writeln!(out, "  ],");
    if let Some(controls) = nc {
        let passed = controls.iter().filter(|c| c.passed).count();
        let _ = writeln!(
            out,
            "  \"negative_controls_passed\": {},\n  \"negative_controls_total\": {},",
            passed,
            controls.len()
        );
    }
    let _ = writeln!(
        out,
        "  \"report_digest\": {}",
        quote(&report.report_digest.hex)
    );
    let _ = writeln!(out, "}}");
    out
}

#[must_use]
pub fn report_to_summary_md(
    report: &ThetaVerificationReport,
    nc: Option<&[ThetaNegativeControl]>,
) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Weight Space Labs Theta Reconstruction & LoRA Fidelity Report\n"
    );
    let _ = writeln!(s, "- **Backbone:** `{}`", report.backbone.as_str());
    let _ = writeln!(s, "- **Device:** `{}`", report.device_name);
    let _ = writeln!(
        s,
        "- **Overall verdict:** `{}`",
        report.overall_verdict.as_str()
    );
    let _ = writeln!(
        s,
        "- **Hardware gate:** `{}` (`{}`)",
        report.hardware_gate.status.as_str(),
        report.hardware_gate.target_hardware
    );
    if let Some(controls) = nc {
        let passed = controls.iter().filter(|c| c.passed).count();
        let _ = writeln!(
            s,
            "- **Adversarial negative controls:** `{}/{}` PASS",
            passed,
            controls.len()
        );
    }
    let _ = writeln!(
        s,
        "\n| Target | Kind | Windows | Cosine Δ | Rel-L2 Δ | Verdict | Detail |"
    );
    let _ = writeln!(s, "| --- | --- | ---: | ---: | ---: | --- | --- |");
    for ev in &report.evaluations {
        let _ = writeln!(
            s,
            "| `{}` | `{}` | {} | {:+.4} | {:+.4} | `{}` | {} |",
            ev.target_name,
            ev.target_kind,
            ev.observed_windows,
            ev.cosine_delta,
            ev.rel_l2_delta,
            ev.verdict.as_str(),
            ev.detail
        );
    }
    s
}

// ============================================================================
// Delta-Space Composition & Latent Lineage / Placebo Screening
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineageRole {
    RealSibling,
    PlaceboShuffled,
}

impl LineageRole {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s {
            "real_sibling" => Ok(Self::RealSibling),
            "placebo_shuffled" => Ok(Self::PlaceboShuffled),
            other => Err(format!("unsupported lineage role `{other}`")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RealSibling => "real_sibling",
            Self::PlaceboShuffled => "placebo_shuffled",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineagePairKind {
    SiblingVsSibling,
    SiblingVsPlacebo,
    PlaceboVsPlacebo,
}

impl LineagePairKind {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s {
            "sibling_vs_sibling" => Ok(Self::SiblingVsSibling),
            "sibling_vs_placebo" => Ok(Self::SiblingVsPlacebo),
            "placebo_vs_placebo" => Ok(Self::PlaceboVsPlacebo),
            other => Err(format!("unsupported lineage pair kind `{other}`")),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SiblingVsSibling => "sibling_vs_sibling",
            Self::SiblingVsPlacebo => "sibling_vs_placebo",
            Self::PlaceboVsPlacebo => "placebo_vs_placebo",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeltaCompositionRecord {
    pub base_sha256: String,
    pub child_sha256: String,
    pub true_edit_rel_l2: f64,
    pub full_weight_vae_rel_l2: f64,
    pub delta_composed_rel_l2: f64,
    pub delta_composed_func_cos: f64,
    pub delta_only_refined_cos: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LineageCheckpointEntry {
    pub checkpoint_id: String,
    pub role: LineageRole,
    pub weight_sha256: String,
    pub latent_norm: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LineagePairEntry {
    pub left_id: String,
    pub right_id: String,
    pub pair_kind: LineagePairKind,
    pub latent_cosine: f64,
    pub latent_rel_l2: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ThetaLineagePayload {
    pub schema: String,
    pub backbone: ThetaBackbone,
    pub device_name: String,
    pub min_separation_margin: f64,
    pub delta_composition: DeltaCompositionRecord,
    pub checkpoints: Vec<LineageCheckpointEntry>,
    pub pairs: Vec<LineagePairEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineageScreenVerdict {
    PassGenuineLineageAndDelta,
    FailPlaceboCollision,
    FailDeltaComposition,
    FailInvalidPayload,
}

impl LineageScreenVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PassGenuineLineageAndDelta => "pass_genuine_lineage_and_delta",
            Self::FailPlaceboCollision => "fail_placebo_collision",
            Self::FailDeltaComposition => "fail_delta_composition",
            Self::FailInvalidPayload => "fail_invalid_payload",
        }
    }

    pub const fn is_pass(self) -> bool {
        matches!(self, Self::PassGenuineLineageAndDelta)
    }
}

#[derive(Debug, Clone)]
pub struct ThetaLineageReport {
    pub execution_class: ExecutionClass,
    pub backbone: ThetaBackbone,
    pub device_name: String,
    pub sibling_count: usize,
    pub placebo_count: usize,
    pub sibling_pair_count: usize,
    pub placebo_pair_count: usize,
    pub min_sibling_cos: f64,
    pub mean_sibling_cos: f64,
    pub max_placebo_cos: f64,
    pub mean_placebo_cos: f64,
    pub separation_margin: f64,
    pub min_separation_margin: f64,
    pub delta_error_reduction_x: f64,
    pub delta_composition_ok: bool,
    pub verdict: LineageScreenVerdict,
    pub detail: String,
    pub report_digest: DigestRef,
}

#[must_use]
pub fn evaluate_theta_lineage_screen(payload: &ThetaLineagePayload) -> ThetaLineageReport {
    let invalid = |msg: String| {
        let dig = DigestRef::sha256(format!("{}:{}:invalid", payload.schema, msg).as_bytes());
        ThetaLineageReport {
            execution_class: ExecutionClass::BoundedContractHarness,
            backbone: payload.backbone,
            device_name: payload.device_name.clone(),
            sibling_count: 0,
            placebo_count: 0,
            sibling_pair_count: 0,
            placebo_pair_count: 0,
            min_sibling_cos: 0.0,
            mean_sibling_cos: 0.0,
            max_placebo_cos: 0.0,
            mean_placebo_cos: 0.0,
            separation_margin: 0.0,
            min_separation_margin: payload.min_separation_margin,
            delta_error_reduction_x: 0.0,
            delta_composition_ok: false,
            verdict: LineageScreenVerdict::FailInvalidPayload,
            detail: msg,
            report_digest: dig,
        }
    };

    if !payload.min_separation_margin.is_finite() || payload.min_separation_margin <= 0.0 {
        return invalid("min_separation_margin must be finite and > 0".into());
    }
    if payload.checkpoints.len() < 3 || payload.checkpoints.len() > MAX_LINEAGE_CHECKPOINTS {
        return invalid(format!(
            "checkpoints length {} outside 3..={MAX_LINEAGE_CHECKPOINTS}",
            payload.checkpoints.len()
        ));
    }
    if payload.pairs.is_empty() || payload.pairs.len() > MAX_LINEAGE_PAIRS {
        return invalid(format!(
            "pairs length {} outside 1..={MAX_LINEAGE_PAIRS}",
            payload.pairs.len()
        ));
    }

    let dc = &payload.delta_composition;
    if !is_valid_sha256(&dc.base_sha256)
        || !is_valid_sha256(&dc.child_sha256)
        || dc.base_sha256 == dc.child_sha256
    {
        return invalid(
            "delta_composition requires distinct valid 64-hex base/child SHA-256".into(),
        );
    }
    let dc_floats = [
        dc.true_edit_rel_l2,
        dc.full_weight_vae_rel_l2,
        dc.delta_composed_rel_l2,
        dc.delta_composed_func_cos,
        dc.delta_only_refined_cos,
    ];
    if dc_floats.iter().any(|v| !v.is_finite())
        || dc.true_edit_rel_l2 <= 0.0
        || dc.full_weight_vae_rel_l2 <= 0.0
        || dc.delta_composed_rel_l2 <= 0.0
    {
        return invalid("non-finite or non-positive delta_composition metric".into());
    }

    let mut sibling_count = 0usize;
    let mut placebo_count = 0usize;
    for ckpt in &payload.checkpoints {
        if !is_valid_sha256(&ckpt.weight_sha256)
            || !ckpt.latent_norm.is_finite()
            || ckpt.latent_norm <= 0.0
        {
            return invalid(format!(
                "invalid digest or non-positive latent_norm on checkpoint `{}`",
                ckpt.checkpoint_id
            ));
        }
        match ckpt.role {
            LineageRole::RealSibling => sibling_count += 1,
            LineageRole::PlaceboShuffled => placebo_count += 1,
        }
    }
    if sibling_count < 2 || placebo_count < 1 {
        return invalid(
            "lineage screen requires >= 2 real_sibling and >= 1 placebo_shuffled".into(),
        );
    }

    let mut sib_sum = 0.0_f64;
    let mut sib_min = f64::INFINITY;
    let mut sib_pairs = 0usize;
    let mut pl_sum = 0.0_f64;
    let mut pl_max = f64::NEG_INFINITY;
    let mut pl_pairs = 0usize;

    for pair in &payload.pairs {
        if !pair.latent_cosine.is_finite()
            || !pair.latent_rel_l2.is_finite()
            || pair.latent_rel_l2 < 0.0
        {
            return invalid(format!(
                "non-finite or negative pair metric for `{}` vs `{}`",
                pair.left_id, pair.right_id
            ));
        }
        match pair.pair_kind {
            LineagePairKind::SiblingVsSibling => {
                sib_pairs += 1;
                sib_sum += pair.latent_cosine;
                if pair.latent_cosine < sib_min {
                    sib_min = pair.latent_cosine;
                }
            }
            LineagePairKind::SiblingVsPlacebo => {
                pl_pairs += 1;
                pl_sum += pair.latent_cosine;
                if pair.latent_cosine > pl_max {
                    pl_max = pair.latent_cosine;
                }
            }
            LineagePairKind::PlaceboVsPlacebo => {}
        }
    }
    if sib_pairs == 0 || pl_pairs == 0 {
        return invalid("missing sibling_vs_sibling or sibling_vs_placebo pairs".into());
    }

    let mean_sibling_cos = sib_sum / (sib_pairs as f64);
    let mean_placebo_cos = pl_sum / (pl_pairs as f64);
    let separation_margin = sib_min - pl_max;
    let delta_error_reduction_x = dc.full_weight_vae_rel_l2 / dc.delta_composed_rel_l2;
    let delta_composition_ok = dc.delta_composed_rel_l2 < dc.full_weight_vae_rel_l2
        && dc.delta_composed_rel_l2 < dc.true_edit_rel_l2
        && dc.delta_composed_func_cos >= DEFAULT_DELTA_FUNC_PRESERVATION_FLOOR
        && dc.delta_only_refined_cos > 0.5;

    let (verdict, detail) = if separation_margin < payload.min_separation_margin {
        (
            LineageScreenVerdict::FailPlaceboCollision,
            format!(
                "separation margin {:.4} < min {:.4} (min_sib={:.4}, max_placebo={:.4})",
                separation_margin, payload.min_separation_margin, sib_min, pl_max
            ),
        )
    } else if !delta_composition_ok {
        (
            LineageScreenVerdict::FailDeltaComposition,
            format!(
                "delta composition failed (composed_l2={:.5}, true_edit_l2={:.5}, full_vae_l2={:.5}, func_cos={:.5})",
                dc.delta_composed_rel_l2,
                dc.true_edit_rel_l2,
                dc.full_weight_vae_rel_l2,
                dc.delta_composed_func_cos
            ),
        )
    } else {
        (
            LineageScreenVerdict::PassGenuineLineageAndDelta,
            format!(
                "margin={:.4} (sib_min={:.4} vs placebo_max={:.4}); delta_composed_l2={:.5} ({:.1}x lower than full-weight VAE {:.5}), func_cos={:.6}",
                separation_margin,
                sib_min,
                pl_max,
                dc.delta_composed_rel_l2,
                delta_error_reduction_x,
                dc.full_weight_vae_rel_l2,
                dc.delta_composed_func_cos
            ),
        )
    };

    let dig_src = format!(
        "{}:{}:{}:{}:{}:{}",
        payload.schema,
        payload.backbone.as_str(),
        sib_pairs,
        pl_pairs,
        verdict.as_str(),
        finite_f64(separation_margin)
    );
    ThetaLineageReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        backbone: payload.backbone,
        device_name: payload.device_name.clone(),
        sibling_count,
        placebo_count,
        sibling_pair_count: sib_pairs,
        placebo_pair_count: pl_pairs,
        min_sibling_cos: sib_min,
        mean_sibling_cos,
        max_placebo_cos: pl_max,
        mean_placebo_cos,
        separation_margin,
        min_separation_margin: payload.min_separation_margin,
        delta_error_reduction_x,
        delta_composition_ok,
        verdict,
        detail,
        report_digest: DigestRef::sha256(dig_src.as_bytes()),
    }
}

pub fn parse_theta_lineage_json(raw: &str) -> Result<ThetaLineagePayload, String> {
    let root_val = parse_json(raw)?;
    let root = root_val.as_object()?;
    let schema = get_opt_str(root, "schema")?
        .map(str::to_string)
        .unwrap_or_else(|| LINEAGE_SCHEMA.to_string());
    let backbone = ThetaBackbone::parse_str(get_str(root, "backbone")?)?;
    let device_name = get_str(root, "device_name")?.to_string();
    let min_separation_margin = get_f64(root, "min_separation_margin")?;

    let dc_obj = root
        .get("delta_composition")
        .ok_or_else(|| "missing `delta_composition` object".to_string())?
        .as_object()?;
    let delta_composition = DeltaCompositionRecord {
        base_sha256: get_str(dc_obj, "base_sha256")?.to_string(),
        child_sha256: get_str(dc_obj, "child_sha256")?.to_string(),
        true_edit_rel_l2: get_f64(dc_obj, "true_edit_rel_l2")?,
        full_weight_vae_rel_l2: get_f64(dc_obj, "full_weight_vae_rel_l2")?,
        delta_composed_rel_l2: get_f64(dc_obj, "delta_composed_rel_l2")?,
        delta_composed_func_cos: get_f64(dc_obj, "delta_composed_func_cos")?,
        delta_only_refined_cos: get_f64(dc_obj, "delta_only_refined_cos")?,
    };

    let ckpt_arr = root
        .get("checkpoints")
        .ok_or_else(|| "missing `checkpoints` array".to_string())?
        .as_array()?;
    let mut checkpoints = Vec::with_capacity(ckpt_arr.len());
    for item_val in ckpt_arr {
        let item = item_val.as_object()?;
        checkpoints.push(LineageCheckpointEntry {
            checkpoint_id: get_str(item, "checkpoint_id")?.to_string(),
            role: LineageRole::parse_str(get_str(item, "role")?)?,
            weight_sha256: get_str(item, "weight_sha256")?.to_string(),
            latent_norm: get_f64(item, "latent_norm")?,
        });
    }

    let pair_arr = root
        .get("pairs")
        .ok_or_else(|| "missing `pairs` array".to_string())?
        .as_array()?;
    let mut pairs = Vec::with_capacity(pair_arr.len());
    for item_val in pair_arr {
        let item = item_val.as_object()?;
        pairs.push(LineagePairEntry {
            left_id: get_str(item, "left_id")?.to_string(),
            right_id: get_str(item, "right_id")?.to_string(),
            pair_kind: LineagePairKind::parse_str(get_str(item, "pair_kind")?)?,
            latent_cosine: get_f64(item, "latent_cosine")?,
            latent_rel_l2: get_f64(item, "latent_rel_l2")?,
        });
    }

    Ok(ThetaLineagePayload {
        schema,
        backbone,
        device_name,
        min_separation_margin,
        delta_composition,
        checkpoints,
        pairs,
    })
}

#[must_use]
pub fn lineage_inputs_json(backbone: ThetaBackbone, raw: &str) -> String {
    format!(
        "{{\n  \"schema\": {},\n  \"backbone\": {},\n  \"input_sha256\": {},\n  \"input_bytes\": {}\n}}\n",
        quote(LINEAGE_SCHEMA),
        quote(backbone.as_str()),
        quote(&sha256_hex(raw.as_bytes())),
        raw.len()
    )
}

#[must_use]
pub fn lineage_report_to_json(report: &ThetaLineageReport) -> String {
    format!(
        concat!(
            "{{\n",
            "  \"schema\": {},\n",
            "  \"execution_class\": {},\n",
            "  \"backbone\": {},\n",
            "  \"device_name\": {},\n",
            "  \"sibling_count\": {},\n",
            "  \"placebo_count\": {},\n",
            "  \"sibling_pair_count\": {},\n",
            "  \"placebo_pair_count\": {},\n",
            "  \"min_sibling_cos\": {},\n",
            "  \"mean_sibling_cos\": {},\n",
            "  \"max_placebo_cos\": {},\n",
            "  \"mean_placebo_cos\": {},\n",
            "  \"separation_margin\": {},\n",
            "  \"min_separation_margin\": {},\n",
            "  \"delta_error_reduction_x\": {},\n",
            "  \"delta_composition_ok\": {},\n",
            "  \"verdict\": {},\n",
            "  \"detail\": {},\n",
            "  \"report_digest\": {}\n",
            "}}\n"
        ),
        quote(LINEAGE_SCHEMA),
        quote(report.execution_class.as_str()),
        quote(report.backbone.as_str()),
        quote(&report.device_name),
        report.sibling_count,
        report.placebo_count,
        report.sibling_pair_count,
        report.placebo_pair_count,
        finite_f64(report.min_sibling_cos),
        finite_f64(report.mean_sibling_cos),
        finite_f64(report.max_placebo_cos),
        finite_f64(report.mean_placebo_cos),
        finite_f64(report.separation_margin),
        finite_f64(report.min_separation_margin),
        finite_f64(report.delta_error_reduction_x),
        report.delta_composition_ok,
        quote(report.verdict.as_str()),
        quote(&report.detail),
        quote(&report.report_digest.hex),
    )
}

#[must_use]
pub fn lineage_report_to_summary_md(report: &ThetaLineageReport) -> String {
    format!(
        concat!(
            "# Theta Latent Lineage & Delta-Space Composition Screen\n\n",
            "- **Backbone:** `{}`\n",
            "- **Device:** `{}`\n",
            "- **Verdict:** `{}`\n",
            "- **Checkpoints:** `{}` real siblings, `{}` shuffled placebos (`{}` sibling pairs, `{}` placebo pairs)\n",
            "- **Latent separation:** `min_sibling_cos = {:.4}` vs `max_placebo_cos = {:.4}` -> **margin `{:+.4}`** (floor `{:.2}`)\n",
            "- **Delta-space composition vs full-weight VAE:** `{:.1}x` error reduction (`delta_composition_ok = {}`)\n",
            "- **Detail:** {}\n"
        ),
        report.backbone.as_str(),
        report.device_name,
        report.verdict.as_str(),
        report.sibling_count,
        report.placebo_count,
        report.sibling_pair_count,
        report.placebo_pair_count,
        report.min_sibling_cos,
        report.max_placebo_cos,
        report.separation_margin,
        report.min_separation_margin,
        report.delta_error_reduction_x,
        report.delta_composition_ok,
        report.detail,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_contract_suite_passes_all_8_negative_controls() {
        let suite = run_default_contract_suite();
        assert_eq!(suite.status, OutcomeStatus::Accepted);
        assert_eq!(suite.negative_controls.len(), 8);
        for c in &suite.negative_controls {
            assert!(
                c.passed,
                "negative control failed: {} ({})",
                c.name, c.detail
            );
        }
    }

    #[test]
    fn json_parser_accepts_live_probe_payload_and_rejects_malformed() {
        let raw = format!(
            "{{\"schema\":\"{MODULE_SCHEMA}\",\"backbone\":\"weightspacelabs/theta-200M\",\"device_name\":\"NVIDIA GB10\",\"custody_max_vram_mb\":49152.0,\"min_cosine_floor\":0.85,\"targets\":[{{\"target_name\":\"proj_head\",\"target_kind\":\"projection_head\",\"param_count\":4096,\"window_count\":2,\"pad_windows\":true,\"lape_keys_total\":2,\"lape_keys_matched\":2,\"input_sha256\":\"{}\",\"raw_decoded_sha256\":\"{}\",\"refined_decoded_sha256\":\"{}\",\"refine_steps\":10,\"raw_weight_cosine\":0.65,\"refined_weight_cosine\":0.91,\"raw_rel_l2_err\":0.75,\"refined_rel_l2_err\":0.38,\"raw_func_cosine\":0.70,\"refined_func_cosine\":0.93,\"encode_ms\":15.0,\"decode_ms\":12.0,\"refine_ms\":90.0,\"peak_vram_mb\":2400.0}}]}}",
            sha256_hex(b"a"),
            sha256_hex(b"b"),
            sha256_hex(b"c")
        );
        let parsed = parse_theta_probe_json(&raw).expect("valid payload");
        let rep = verify_theta_probe(&parsed, true);
        assert_eq!(rep.overall_verdict, ThetaProbeVerdict::PassFunctionalParity);
        assert_eq!(rep.hardware_gate.target_hardware, "NVIDIA GB10");

        assert!(parse_theta_probe_json("{}").is_err());
    }
}
