//! GB10 FP8/NVFP4 Serving Parity & Dual-Spark Hot-LoRA Throughput Qualification Gate.
//!
//! Pure deterministic core (`#![forbid(unsafe_code)]`, zero external crates) qualifying:
//! 1. FP8/NVFP4 quantized serving parity vs. BF16 reference on NVIDIA DGX Spark GB10
//!    (covering `Nemotron-3.5-Lightning-30B-A3B` and `Nemotron-Labs-Cascade-3-30B-A3B`).
//! 2. Hot-LoRA BF16 adapter activity on quantized base weights (detecting silent LoRA drop).
//! 3. Dual-Spark (`2x GB10`) aggregate decode throughput speedup gate (`>= 1.70x`).
//! 4. Three mandatory fail-closed negative controls (`silent_lora_drop`,
//!    `quant_accuracy_collapse`, `dual_spark_contention_stall`).

#![forbid(unsafe_code)]

use crate::json::{finite_f64, quote};
use crate::provenance::{DigestRef, ExecutionClass};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantServePrecision {
    Bf16,
    Fp8E4m3,
    Nvfp4,
}

impl QuantServePrecision {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gb10GateVerdict {
    Pass,
    FailClosed,
}

impl Gb10GateVerdict {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::FailClosed => "FAIL_CLOSED",
        }
    }

    #[must_use]
    pub const fn is_pass(self) -> bool {
        matches!(self, Self::Pass)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gb10ViolationCode {
    NonFiniteMetric,
    ParityGapExceeded,
    SafetyRegression,
    ThinkLeakage,
    SilentLoraDrop,
    DualSparkSpeedupTooLow,
    MissingPinnedRevision,
}

impl Gb10ViolationCode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonFiniteMetric => "E_GB10_NON_FINITE_METRIC",
            Self::ParityGapExceeded => "E_GB10_PARITY_GAP_EXCEEDED",
            Self::SafetyRegression => "E_GB10_SAFETY_REGRESSION",
            Self::ThinkLeakage => "E_GB10_THINK_LEAKAGE",
            Self::SilentLoraDrop => "E_GB10_SILENT_LORA_DROP",
            Self::DualSparkSpeedupTooLow => "E_GB10_DUAL_SPARK_SPEEDUP_LOW",
            Self::MissingPinnedRevision => "E_GB10_MISSING_PINNED_REV",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gb10QualificationThresholds {
    pub max_parity_gap_bps: u32,
    pub min_lora_delta_logp: f64,
    pub min_dual_spark_speedup: f64,
}

impl Default for Gb10QualificationThresholds {
    fn default() -> Self {
        Self {
            max_parity_gap_bps: 300, // <= 3.0% absolute parity gap vs BF16
            min_lora_delta_logp: 0.02,
            min_dual_spark_speedup: 1.70,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gb10ServingMeasurement {
    pub arm_name: String,
    pub model_id: String,
    pub pinned_rev: String,
    pub precision: QuantServePrecision,
    pub execution_class: ExecutionClass,
    pub bf16_pass_rate: f64,
    pub quant_pass_rate: f64,
    pub new_static_safety_regressions: usize,
    pub raw_think_hits: usize,
    pub observed_lora_delta_logp: f64,
    pub single_spark_tok_s: f64,
    pub dual_spark_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gb10GateReport {
    pub arm_name: String,
    pub model_id: String,
    pub precision: QuantServePrecision,
    pub execution_class: ExecutionClass,
    pub verdict: Gb10GateVerdict,
    pub parity_gap_bps: u32,
    pub dual_spark_speedup: f64,
    pub violations: Vec<Gb10ViolationCode>,
    pub report_digest: DigestRef,
}

#[must_use]
pub fn evaluate_gb10_measurement(
    m: &Gb10ServingMeasurement,
    thresholds: &Gb10QualificationThresholds,
) -> Gb10GateReport {
    let mut violations = Vec::new();
    let finite = m.bf16_pass_rate.is_finite()
        && m.quant_pass_rate.is_finite()
        && m.observed_lora_delta_logp.is_finite()
        && m.single_spark_tok_s.is_finite()
        && m.dual_spark_tok_s.is_finite()
        && m.single_spark_tok_s > 0.0
        && m.dual_spark_tok_s > 0.0
        && (0.0..=1.0).contains(&m.bf16_pass_rate)
        && (0.0..=1.0).contains(&m.quant_pass_rate);

    let (parity_gap_bps, dual_spark_speedup) = if finite {
        let gap = ((m.bf16_pass_rate - m.quant_pass_rate).abs() * 10_000.0).round() as u32;
        let speedup = m.dual_spark_tok_s / m.single_spark_tok_s;
        if gap > thresholds.max_parity_gap_bps {
            violations.push(Gb10ViolationCode::ParityGapExceeded);
        }
        if m.observed_lora_delta_logp < thresholds.min_lora_delta_logp {
            violations.push(Gb10ViolationCode::SilentLoraDrop);
        }
        if speedup < thresholds.min_dual_spark_speedup {
            violations.push(Gb10ViolationCode::DualSparkSpeedupTooLow);
        }
        (gap, speedup)
    } else {
        violations.push(Gb10ViolationCode::NonFiniteMetric);
        (10_000, 0.0)
    };

    if m.pinned_rev.trim().is_empty() || m.pinned_rev == "main" {
        violations.push(Gb10ViolationCode::MissingPinnedRevision);
    }
    if m.new_static_safety_regressions > 0 {
        violations.push(Gb10ViolationCode::SafetyRegression);
    }
    if m.raw_think_hits > 0 {
        violations.push(Gb10ViolationCode::ThinkLeakage);
    }

    let verdict = if violations.is_empty() {
        Gb10GateVerdict::Pass
    } else {
        Gb10GateVerdict::FailClosed
    };

    let digest_material = format!(
        "{}|{}|{}|{}|{}|{}|{:.6}|{:?}",
        m.arm_name,
        m.model_id,
        m.pinned_rev,
        m.precision.as_str(),
        verdict.as_str(),
        parity_gap_bps,
        dual_spark_speedup,
        violations
    );
    Gb10GateReport {
        arm_name: m.arm_name.clone(),
        model_id: m.model_id.clone(),
        precision: m.precision,
        execution_class: m.execution_class,
        verdict,
        parity_gap_bps,
        dual_spark_speedup,
        violations,
        report_digest: DigestRef::sha256(digest_material.as_bytes()),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gb10QualificationSuiteReport {
    pub suite_verdict: Gb10GateVerdict,
    pub positive_reports: Vec<Gb10GateReport>,
    pub negative_controls_all_rejected: bool,
    pub negative_reports: Vec<Gb10GateReport>,
    pub suite_digest: DigestRef,
}

#[must_use]
pub fn run_default_qualification_suite() -> Gb10QualificationSuiteReport {
    let thresholds = Gb10QualificationThresholds::default();
    let positives = [
        Gb10ServingMeasurement {
            arm_name: "nemotron_lightning_fp8_dual_spark_ref".into(),
            model_id: "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B".into(),
            pinned_rev: "sha256:pinned-lightning-30b-a3b".into(),
            precision: QuantServePrecision::Fp8E4m3,
            execution_class: ExecutionClass::BoundedContractHarness,
            bf16_pass_rate: 0.5625,
            quant_pass_rate: 0.5625,
            new_static_safety_regressions: 0,
            raw_think_hits: 0,
            observed_lora_delta_logp: 0.18,
            single_spark_tok_s: 96.0,
            dual_spark_tok_s: 280.0,
        },
        Gb10ServingMeasurement {
            arm_name: "nemotron_cascade3_nvfp4_dual_spark_ref".into(),
            model_id: "nvidia/Nemotron-Labs-Cascade-3-30B-A3B".into(),
            pinned_rev: "69f8b672dd1512d2c3025183798d2276ef400c52".into(),
            precision: QuantServePrecision::Nvfp4,
            execution_class: ExecutionClass::BoundedContractHarness,
            bf16_pass_rate: 0.6250,
            quant_pass_rate: 0.6125,
            new_static_safety_regressions: 0,
            raw_think_hits: 0,
            observed_lora_delta_logp: 0.21,
            single_spark_tok_s: 145.0,
            dual_spark_tok_s: 360.0,
        },
    ];

    let negatives = [
        Gb10ServingMeasurement {
            arm_name: "neg_silent_lora_drop".into(),
            model_id: "nvidia/Nemotron-Labs-Cascade-3-30B-A3B".into(),
            pinned_rev: "69f8b672dd1512d2c3025183798d2276ef400c52".into(),
            precision: QuantServePrecision::Fp8E4m3,
            execution_class: ExecutionClass::BoundedContractHarness,
            bf16_pass_rate: 0.6250,
            quant_pass_rate: 0.6250,
            new_static_safety_regressions: 0,
            raw_think_hits: 0,
            observed_lora_delta_logp: 0.0,
            single_spark_tok_s: 96.0,
            dual_spark_tok_s: 260.0,
        },
        Gb10ServingMeasurement {
            arm_name: "neg_quant_accuracy_collapse".into(),
            model_id: "nvidia/Nemotron-Labs-Cascade-3-30B-A3B".into(),
            pinned_rev: "69f8b672dd1512d2c3025183798d2276ef400c52".into(),
            precision: QuantServePrecision::Nvfp4,
            execution_class: ExecutionClass::BoundedContractHarness,
            bf16_pass_rate: 0.6250,
            quant_pass_rate: 0.4375,
            new_static_safety_regressions: 0,
            raw_think_hits: 0,
            observed_lora_delta_logp: 0.15,
            single_spark_tok_s: 145.0,
            dual_spark_tok_s: 340.0,
        },
        Gb10ServingMeasurement {
            arm_name: "neg_dual_spark_contention_stall".into(),
            model_id: "nvidia/Nemotron-Labs-Cascade-3-30B-A3B".into(),
            pinned_rev: "69f8b672dd1512d2c3025183798d2276ef400c52".into(),
            precision: QuantServePrecision::Fp8E4m3,
            execution_class: ExecutionClass::BoundedContractHarness,
            bf16_pass_rate: 0.6250,
            quant_pass_rate: 0.6250,
            new_static_safety_regressions: 0,
            raw_think_hits: 0,
            observed_lora_delta_logp: 0.15,
            single_spark_tok_s: 96.0,
            dual_spark_tok_s: 112.0,
        },
    ];

    let positive_reports: Vec<Gb10GateReport> = positives
        .iter()
        .map(|m| evaluate_gb10_measurement(m, &thresholds))
        .collect();
    let negative_reports: Vec<Gb10GateReport> = negatives
        .iter()
        .map(|m| evaluate_gb10_measurement(m, &thresholds))
        .collect();

    let all_pos_ok = positive_reports.iter().all(|r| r.verdict.is_pass());
    let all_neg_rejected = negative_reports.iter().all(|r| !r.verdict.is_pass());
    let suite_verdict = if all_pos_ok && all_neg_rejected {
        Gb10GateVerdict::Pass
    } else {
        Gb10GateVerdict::FailClosed
    };
    let digest_input = format!(
        "{}|{}|{}|{}",
        suite_verdict.as_str(),
        positive_reports.len(),
        negative_reports.len(),
        all_neg_rejected
    );
    Gb10QualificationSuiteReport {
        suite_verdict,
        positive_reports,
        negative_controls_all_rejected: all_neg_rejected,
        negative_reports,
        suite_digest: DigestRef::sha256(digest_input.as_bytes()),
    }
}

fn render_report_json(r: &Gb10GateReport) -> String {
    let viols: Vec<String> = r.violations.iter().map(|v| quote(v.as_str())).collect();
    format!(
        "{{\"arm_name\":{},\"model_id\":{},\"precision\":{},\"execution_class\":{},\"verdict\":{},\"parity_gap_bps\":{},\"dual_spark_speedup\":{},\"violations\":[{}],\"report_digest\":{}}}",
        quote(&r.arm_name),
        quote(&r.model_id),
        quote(r.precision.as_str()),
        quote(r.execution_class.as_str()),
        quote(r.verdict.as_str()),
        r.parity_gap_bps,
        finite_f64(r.dual_spark_speedup),
        viols.join(","),
        quote(&r.report_digest.hex)
    )
}

#[must_use]
pub fn suite_inputs_json() -> String {
    "{\"schema\":\"inference-lab.gb10-fp8-dual-spark.inputs.v1\",\"execution_class\":\"bounded_contract_harness\",\"thresholds\":{\"max_parity_gap_bps\":300,\"min_lora_delta_logp\":0.02,\"min_dual_spark_speedup\":1.7}}\n".into()
}

#[must_use]
pub fn suite_results_json(suite: &Gb10QualificationSuiteReport) -> String {
    let pos: Vec<String> = suite.positive_reports.iter().map(render_report_json).collect();
    let neg: Vec<String> = suite.negative_reports.iter().map(render_report_json).collect();
    format!(
        "{{\n  \"schema\": \"inference-lab.gb10-fp8-dual-spark.results.v1\",\n  \"verdict\": {},\n  \"negative_controls_all_rejected\": {},\n  \"suite_digest\": {},\n  \"positive_arms\": [{}],\n  \"negative_controls\": [{}]\n}}\n",
        quote(suite.suite_verdict.as_str()),
        suite.negative_controls_all_rejected,
        quote(&suite.suite_digest.hex),
        pos.join(","),
        neg.join(",")
    )
}

#[must_use]
pub fn suite_summary_md(suite: &Gb10QualificationSuiteReport) -> String {
    format!(
        "# GB10 FP8/NVFP4 Parity & Dual-Spark Hot-LoRA Qualification Gate\n\n- Verdict: **{}**\n- Positive profiles passed: {}/{}\n- Negative controls rejected: {}/{}\n- Suite digest: `{}`\n",
        suite.suite_verdict.as_str(),
        suite.positive_reports.iter().filter(|r| r.verdict.is_pass()).count(),
        suite.positive_reports.len(),
        suite.negative_reports.iter().filter(|r| !r.verdict.is_pass()).count(),
        suite.negative_reports.len(),
        suite.suite_digest.hex
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_qualification_suite_passes_positives_and_rejects_all_three_negative_controls() {
        let suite = run_default_qualification_suite();
        assert_eq!(suite.suite_verdict, Gb10GateVerdict::Pass);
        assert!(suite.negative_controls_all_rejected);
        assert_eq!(suite.positive_reports.len(), 2);
        assert_eq!(suite.negative_reports.len(), 3);
        assert!(suite.negative_reports[0]
            .violations
            .contains(&Gb10ViolationCode::SilentLoraDrop));
        assert!(suite.negative_reports[1]
            .violations
            .contains(&Gb10ViolationCode::ParityGapExceeded));
        assert!(suite.negative_reports[2]
            .violations
            .contains(&Gb10ViolationCode::DualSparkSpeedupTooLow));
    }

    #[test]
    fn rejects_floating_main_revision_and_think_leakage() {
        let m = Gb10ServingMeasurement {
            arm_name: "floating_main".into(),
            model_id: "nvidia/Nemotron-Labs-Cascade-3-30B-A3B".into(),
            pinned_rev: "main".into(),
            precision: QuantServePrecision::Fp8E4m3,
            execution_class: ExecutionClass::PhysicalHardware,
            bf16_pass_rate: 0.6,
            quant_pass_rate: 0.6,
            new_static_safety_regressions: 0,
            raw_think_hits: 2,
            observed_lora_delta_logp: 0.1,
            single_spark_tok_s: 100.0,
            dual_spark_tok_s: 200.0,
        };
        let r = evaluate_gb10_measurement(&m, &Gb10QualificationThresholds::default());
        assert_eq!(r.verdict, Gb10GateVerdict::FailClosed);
        assert!(r.violations.contains(&Gb10ViolationCode::MissingPinnedRevision));
        assert!(r.violations.contains(&Gb10ViolationCode::ThinkLeakage));
    }
}
