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
pub const THETA_REPO: &str = "weightspacelabs/theta";
pub const THETA_LICENSE: &str = "MIT";
pub const THETA_WINDOW_SIZE: usize = 2048;
pub const THETA_SIGNAL_DIM: usize = 512;
pub const DEFAULT_CUSTODY_MAX_VRAM_MB: f64 = 49_152.0; // 48 GiB
pub const DEFAULT_MIN_COSINE_FLOOR: f64 = 0.85;
pub const DEFAULT_MAX_REFINEMENT_REGRESSION_TOL: f64 = 1e-4;
pub const MAX_PROBE_TARGETS: usize = 64;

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
