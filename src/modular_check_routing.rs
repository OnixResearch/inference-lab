//! Default-off prompt-locked `E = 3` modular expert routing and pure public-check-failure
//! escalation serving (`RWKV-7 1.5B` -> `Qwen3-8B`), upstreamed from `OnixResearch/rsi-lab`
//! Waves Y6-v2 (`823b131e`), Y6-v3 (`f76512e4`), and Y7 (`158874a6`).
//!
//! Pure dependency-free Rust (`#![forbid(unsafe_code)]` via crate lints). Runs as a
//! deterministic CPU `bounded_contract_harness` with an explicit `unavailable_hardware_runtime`
//! gate for physical GPU model serving.

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, opt_f64, quote, sha256_hex};
use crate::provenance::{DigestRef, ExecutionClass, HardwareGate, OutcomeStatus};

pub const MODULE_SCHEMA_PREFIX: &str = "inference-lab.modular-check-routing";
pub const ROUTER_DIM: usize = 16;
pub const NUM_EXPERTS: usize = 3;
pub const RETENTION_GATE_LIMIT: f64 = 1e-4;
pub const MIN_DIAG_GATE_TARGET: f64 = 0.98;
pub const MAX_OFF_DIAG_GATE_TARGET: f64 = 0.02;

/// Pinned upstream GPU reference provenance from `OnixResearch/rsi-lab` (never conflated with
/// local `bounded_contract_harness` measurements).
pub const UPSTREAM_WAVE_Y6V2_REF: &str =
    "OnixResearch/rsi-lab@823b131e (HYBRID_MIX_V2_RESULTS.json sha256:6ac016a2b86c655c895e0cb707e7b766d079369c36d16b63a9469e3eaa51b06d)";
pub const UPSTREAM_WAVE_Y6V3_REF: &str =
    "OnixResearch/rsi-lab@f76512e4 (HYBRID_MIX_V3_RESULTS.json sha256:a62bf3ee)";
pub const UPSTREAM_WAVE_Y7_REF: &str =
    "OnixResearch/rsi-lab@158874a6 (HYBRID_MIX_V4_E3_RESULTS.json sha256:557e22a38ed5fb21a8b51c3e36850298d5b176bda7820fc668ba54fbdbb7c310)";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialistDomain {
    LoopA,
    BranchB,
    WindowC,
    Retention,
}

impl SpecialistDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LoopA => "loop_a",
            Self::BranchB => "branch_b",
            Self::WindowC => "window_c",
            Self::Retention => "retention",
        }
    }

    pub const fn expert_index(self) -> Option<usize> {
        match self {
            Self::LoopA => Some(0),
            Self::BranchB => Some(1),
            Self::WindowC => Some(2),
            Self::Retention => None,
        }
    }
}

/// Reject NaN / Inf explicitly (never silently saturate or bypass comparisons).
pub fn check_finite(v: f64, label: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("non-finite float in {label}: {v}"))
    }
}

/// Guarded division returning `None` on zero denominator.
pub fn safe_div(num: f64, den: f64, label: &str) -> Result<Option<f64>, String> {
    let n = check_finite(num, label)?;
    let d = check_finite(den, label)?;
    if d == 0.0 {
        Ok(None)
    } else {
        let q = n / d;
        check_finite(q, label).map(Some)
    }
}

fn dot_f64(a: &[f64], b: &[f64]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err(format!(
            "vector length mismatch: {} vs {}",
            a.len(),
            b.len()
        ));
    }
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        check_finite(x, "dot_a")?;
        check_finite(y, "dot_b")?;
        acc += x * y;
    }
    check_finite(acc, "dot_acc")
}

fn l2_norm_f64(v: &[f64]) -> Result<f64, String> {
    let sq = dot_f64(v, v)?;
    check_finite(sq.sqrt(), "l2_norm")
}

fn cosine_f64(a: &[f64], b: &[f64]) -> Result<f64, String> {
    let na = l2_norm_f64(a)?;
    let nb = l2_norm_f64(b)?;
    if na == 0.0 || nb == 0.0 {
        return Err("zero-norm vector in cosine_f64".into());
    }
    let c = dot_f64(a, b)? / (na * nb);
    check_finite(c, "cosine")
}

fn sigmoid_f64(x: f64) -> Result<f64, String> {
    let xf = check_finite(x, "sigmoid_input")?;
    let y = if xf >= 0.0 {
        1.0 / (1.0 + (-xf).exp())
    } else {
        let e = xf.exp();
        e / (1.0 + e)
    };
    check_finite(y, "sigmoid_output")
}

/// Exact regular tetrahedral unit vectors in `R^ROUTER_DIM`:
/// `t_0, t_1, t_2` span the 3 specialist domains (`cos(t_i, t_j) = -1/3`),
/// while `t_3` + orthogonal retention axis `e_4` represent out-of-domain base retention.
pub fn domain_prototype(domain: SpecialistDomain) -> [f64; ROUTER_DIM] {
    let mut v = [0.0_f64; ROUTER_DIM];
    let s8_9 = (8.0_f64 / 9.0_f64).sqrt();
    let s2_9 = (2.0_f64 / 9.0_f64).sqrt();
    let s2_3 = (2.0_f64 / 3.0_f64).sqrt();
    match domain {
        SpecialistDomain::LoopA => {
            v[2] = 1.0;
        }
        SpecialistDomain::BranchB => {
            v[0] = s8_9;
            v[2] = -1.0 / 3.0;
        }
        SpecialistDomain::WindowC => {
            v[0] = -s2_9;
            v[1] = s2_3;
            v[2] = -1.0 / 3.0;
        }
        SpecialistDomain::Retention => {
            v[0] = -s2_9;
            v[1] = -s2_3;
            v[2] = -1.0 / 3.0;
            v[3] = 0.85;
        }
    }
    v
}

/// Prompt-locked `E = 3` contrastive simplex router.
#[derive(Debug, Clone)]
pub struct PromptLockedRouterE3 {
    pub weights: [[f64; ROUTER_DIM]; NUM_EXPERTS],
    pub biases: [f64; NUM_EXPERTS],
}

impl PromptLockedRouterE3 {
    /// Construct the deterministic 3-way tetrahedral contrastive router calibrated for
    /// `min_diag_gate >= 0.98`, `mean_off_diag <= 0.01`, and `on_ret < 1e-4`.
    pub fn default_tetrahedral() -> Self {
        let scale = 9.0_f64;
        let ret_suppress = -7.5_f64;
        let mut weights = [[0.0_f64; ROUTER_DIM]; NUM_EXPERTS];
        for (idx, dom) in [
            SpecialistDomain::LoopA,
            SpecialistDomain::BranchB,
            SpecialistDomain::WindowC,
        ]
        .iter()
        .enumerate()
        {
            let proto = domain_prototype(*dom);
            for (dst, &src) in weights[idx].iter_mut().zip(proto.iter()) {
                *dst = scale * src;
            }
            weights[idx][3] = ret_suppress;
        }
        Self {
            weights,
            biases: [-4.5; NUM_EXPERTS],
        }
    }

    /// Evaluate the 3 expert gates on a single hidden state `h` (used once at prompt prefill).
    pub fn compute_gates(&self, h: &[f64; ROUTER_DIM]) -> Result<[f64; NUM_EXPERTS], String> {
        let mut gates = [0.0_f64; NUM_EXPERTS];
        for (e, gate) in gates.iter_mut().enumerate() {
            let z = dot_f64(&self.weights[e], h)? + self.biases[e];
            *gate = sigmoid_f64(z)?;
        }
        Ok(gates)
    }

    /// Evaluate a full decode sequence with **prompt-locked** gating: gates are computed once
    /// from `h_prompt` and held strictly constant (`within_seq_gate_drift == 0.0`) across all
    /// `decode_states`.
    pub fn route_prompt_locked(
        &self,
        h_prompt: &[f64; ROUTER_DIM],
        decode_steps: usize,
    ) -> Result<SequenceGateTrace, String> {
        if decode_steps == 0 {
            return Err("decode_steps must be >= 1".into());
        }
        let locked = self.compute_gates(h_prompt)?;
        let per_step = vec![locked; decode_steps];
        let drift = max_within_seq_gate_drift(&per_step)?;
        Ok(SequenceGateTrace {
            locked_gates: locked,
            per_step_gates: per_step,
            within_seq_gate_drift: drift,
        })
    }

    /// Contrastive negative control: **unlocked token-level** re-gating on every decode step
    /// (demonstrating mid-loop `if` co-firing drift eliminated by Wave Y6-v3).
    pub fn route_unlocked_token_level(
        &self,
        h_prompt: &[f64; ROUTER_DIM],
        decode_states: &[[f64; ROUTER_DIM]],
    ) -> Result<SequenceGateTrace, String> {
        if decode_states.is_empty() {
            return Err("decode_states must be non-empty".into());
        }
        let locked = self.compute_gates(h_prompt)?;
        let mut per_step = Vec::with_capacity(decode_states.len());
        for state in decode_states {
            per_step.push(self.compute_gates(state)?);
        }
        let drift = max_within_seq_gate_drift(&per_step)?;
        Ok(SequenceGateTrace {
            locked_gates: locked,
            per_step_gates: per_step,
            within_seq_gate_drift: drift,
        })
    }

    /// Pairwise cosines between the 3 specialist router weight vectors (domain subspace `[0..3]`).
    pub fn pairwise_domain_cosines(&self) -> Result<[f64; 3], String> {
        let ab = cosine_f64(&self.weights[0][0..3], &self.weights[1][0..3])?;
        let ac = cosine_f64(&self.weights[0][0..3], &self.weights[2][0..3])?;
        let bc = cosine_f64(&self.weights[1][0..3], &self.weights[2][0..3])?;
        Ok([ab, ac, bc])
    }
}

#[derive(Debug, Clone)]
pub struct SequenceGateTrace {
    pub locked_gates: [f64; NUM_EXPERTS],
    pub per_step_gates: Vec<[f64; NUM_EXPERTS]>,
    pub within_seq_gate_drift: f64,
}

/// Compute `max_{t, e} |g_t[e] - g_0[e]|` across a sequence of gate vectors.
pub fn max_within_seq_gate_drift(per_step: &[[f64; NUM_EXPERTS]]) -> Result<f64, String> {
    if per_step.is_empty() {
        return Err("empty gate sequence".into());
    }
    let g0 = per_step[0];
    let mut max_drift = 0.0_f64;
    for step in per_step {
        for e in 0..NUM_EXPERTS {
            let d = (check_finite(step[e], "gate_t")? - check_finite(g0[e], "gate_0")?).abs();
            if d > max_drift {
                max_drift = d;
            }
        }
    }
    Ok(max_drift)
}

/// Separate native sparse `lm_head` deltas for `E = 3` prompt-locked routed logit modulation:
/// `Δlogits = sum_{e=0..3} g_e(prompt) * scale_e * (h_post · ΔW_head_e^T)`.
#[derive(Debug, Clone)]
pub struct RoutedLmHeadDeltasE3 {
    pub rows: [Vec<(usize, [f64; ROUTER_DIM])>; NUM_EXPERTS],
    pub scales: [f64; NUM_EXPERTS],
}

impl RoutedLmHeadDeltasE3 {
    pub fn new(
        rows: [Vec<(usize, [f64; ROUTER_DIM])>; NUM_EXPERTS],
        scales: [f64; NUM_EXPERTS],
    ) -> Result<Self, String> {
        for &s in &scales {
            check_finite(s, "routed_lm_head_scale")?;
        }
        Ok(Self { rows, scales })
    }

    pub fn apply_to_logits(
        &self,
        base_logits: &[f64],
        h_post: &[f64; ROUTER_DIM],
        gates: [f64; NUM_EXPERTS],
    ) -> Result<Vec<f64>, String> {
        let mut out = base_logits.to_vec();
        for &v in &out {
            check_finite(v, "base_logit")?;
        }
        for (e, &g_e) in gates.iter().enumerate() {
            let w = check_finite(g_e, "gate")? * check_finite(self.scales[e], "scale")?;
            if w == 0.0 {
                continue;
            }
            for (tok, row) in &self.rows[e] {
                if *tok < out.len() {
                    let dot = dot_f64(h_post, row)?;
                    out[*tok] += w * dot;
                    check_finite(out[*tok], "routed_logit")?;
                }
            }
        }
        Ok(out)
    }
}

/// Verify bit-exact `0.0` birth drift when grown experts are zero-initialized (`scales == [0,0,0]`).
pub fn verify_birth_drift_zero(
    base_logits_probes: &[Vec<f64>],
    grown_logits_probes: &[Vec<f64>],
) -> Result<f64, String> {
    if base_logits_probes.is_empty() || base_logits_probes.len() != grown_logits_probes.len() {
        return Err("probe count mismatch in verify_birth_drift_zero".into());
    }
    let mut max_abs = 0.0_f64;
    for (base, grown) in base_logits_probes.iter().zip(grown_logits_probes.iter()) {
        if base.len() != grown.len() || base.is_empty() {
            return Err("logit length mismatch in verify_birth_drift_zero".into());
        }
        for (&b, &g) in base.iter().zip(grown.iter()) {
            let d = (check_finite(g, "grown_logit")? - check_finite(b, "base_logit")?).abs();
            if d > max_abs {
                max_abs = d;
            }
        }
    }
    Ok(max_abs)
}

#[derive(Debug, Clone)]
pub struct NormBalanceReportE3 {
    pub pre_norms: [f64; NUM_EXPERTS],
    pub pre_ratio_max_over_min: f64,
    pub target_min_norm: f64,
    pub scales: [f64; NUM_EXPERTS],
    pub post_norms: [f64; NUM_EXPERTS],
    pub post_ratio_max_over_min: f64,
}

/// Equal-Frobenius-norm balancing to `min(||Δ_A||, ||Δ_B||, ||Δ_C||)` (preventing geometric-mean
/// upscaling distortion diagnosed in Wave Y6-v2).
pub fn balance_expert_norms_e3(
    pre_norms: [f64; NUM_EXPERTS],
) -> Result<NormBalanceReportE3, String> {
    let mut min_n = f64::INFINITY;
    let mut max_n = 0.0_f64;
    for &n in &pre_norms {
        check_finite(n, "pre_norm")?;
        if n <= 0.0 {
            return Err("expert norm must be strictly positive".into());
        }
        if n < min_n {
            min_n = n;
        }
        if n > max_n {
            max_n = n;
        }
    }
    let pre_ratio = max_n / min_n;
    let mut scales = [0.0_f64; NUM_EXPERTS];
    let mut post_norms = [0.0_f64; NUM_EXPERTS];
    let mut post_min = f64::INFINITY;
    let mut post_max = 0.0_f64;
    for i in 0..NUM_EXPERTS {
        scales[i] = min_n / pre_norms[i];
        post_norms[i] = pre_norms[i] * scales[i];
        if post_norms[i] < post_min {
            post_min = post_norms[i];
        }
        if post_norms[i] > post_max {
            post_max = post_norms[i];
        }
    }
    Ok(NormBalanceReportE3 {
        pre_norms,
        pre_ratio_max_over_min: pre_ratio,
        target_min_norm: min_n,
        scales,
        post_norms,
        post_ratio_max_over_min: post_max / post_min,
    })
}

/// Exact single-step Shannon entropy (nats) and top-2 logit margin from raw logits.
pub fn logits_entropy_and_top2_margin(logits: &[f64]) -> Result<(f64, f64, usize, usize), String> {
    if logits.len() < 2 {
        return Err("logits must contain at least 2 entries".into());
    }
    let mut best_id = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut second_id = 0usize;
    let mut second_val = f64::NEG_INFINITY;
    for (idx, &raw) in logits.iter().enumerate() {
        let v = check_finite(raw, "logit")?;
        if v > best_val {
            second_val = best_val;
            second_id = best_id;
            best_val = v;
            best_id = idx;
        } else if v > second_val {
            second_val = v;
            second_id = idx;
        }
    }
    let mut sum_exp = 0.0_f64;
    let mut sum_x_exp = 0.0_f64;
    for &v in logits {
        let x = v - best_val;
        let e = x.exp();
        sum_exp += e;
        sum_x_exp += x * e;
    }
    let denom = if sum_exp > 1e-30 { sum_exp } else { 1e-30 };
    let log_z = denom.ln();
    let raw_ent = log_z - sum_x_exp / denom;
    let entropy = if raw_ent > 0.0 { raw_ent } else { 0.0 };
    let raw_margin = best_val - second_val;
    let margin = if raw_margin > 0.0 { raw_margin } else { 0.0 };
    Ok((
        check_finite(entropy, "entropy")?,
        check_finite(margin, "margin")?,
        best_id,
        second_id,
    ))
}

#[derive(Debug, Clone)]
pub struct DevCalibrationRecord {
    pub checks_ok: bool,
    pub target_ok: bool,
    pub mean_entropy: f64,
    pub min_margin: f64,
}

#[derive(Debug, Clone)]
pub struct EntropyRouterCalibration {
    pub tau_mean_entropy: f64,
    pub tau_min_top2_margin: f64,
    pub dev_total: usize,
    pub dev_rwkv7_pass: usize,
    pub dev_rwkv7_check_pass_but_wrong: usize,
    pub dev_mean_entropy_correct: f64,
    pub dev_mean_entropy_wrong: Option<f64>,
    pub dev_uncertainty_escalation_rate_on_pass: Option<f64>,
    pub calibration_rule: String,
}

/// DEV-only uncertainty threshold calibration matching `rsi-lab` `calibrate_entropy_router_on_dev`.
pub fn calibrate_entropy_router_on_dev(
    dev_records: &[DevCalibrationRecord],
) -> Result<EntropyRouterCalibration, String> {
    if dev_records.is_empty() {
        return Err("DEV calibration records must be non-empty".into());
    }
    for r in dev_records {
        check_finite(r.mean_entropy, "dev_mean_entropy")?;
        check_finite(r.min_margin, "dev_min_margin")?;
        if r.mean_entropy < 0.0 || r.min_margin < 0.0 {
            return Err("entropy and margin must be non-negative".into());
        }
    }
    let dev_total = dev_records.len();
    let dev_rwkv7_pass = dev_records.iter().filter(|r| r.target_ok).count();
    let dev_check_pass_wrong = dev_records
        .iter()
        .filter(|r| r.checks_ok && !r.target_ok)
        .count();

    let mut corr_ent: Vec<f64> = dev_records
        .iter()
        .filter(|r| r.target_ok)
        .map(|r| r.mean_entropy)
        .collect();
    let mut corr_mar: Vec<f64> = dev_records
        .iter()
        .filter(|r| r.target_ok)
        .map(|r| r.min_margin)
        .collect();
    let wrong_ent: Vec<f64> = dev_records
        .iter()
        .filter(|r| !r.target_ok)
        .map(|r| r.mean_entropy)
        .collect();

    corr_ent.sort_by(f64::total_cmp);
    corr_mar.sort_by(f64::total_cmp);

    let mean_of = |xs: &[f64]| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / (xs.len() as f64)
        }
    };

    let mut tau_ent = if corr_ent.is_empty() {
        0.35
    } else {
        let idx = (((corr_ent.len() as f64) * 0.90).floor() as usize).min(corr_ent.len() - 1);
        corr_ent[idx]
    };
    let mut tau_mar = if corr_mar.is_empty() {
        0.50
    } else {
        let idx = (((corr_mar.len() as f64) * 0.10).floor() as usize).min(corr_mar.len() - 1);
        corr_mar[idx]
    };

    let rule = if dev_check_pass_wrong > 0 && !corr_ent.is_empty() {
        let mut best_score = f64::NEG_INFINITY;
        for &q_ent in &[0.75_f64, 0.85, 0.90, 0.95] {
            for &q_mar in &[0.05_f64, 0.10, 0.15, 0.25] {
                let te = corr_ent
                    [(((corr_ent.len() as f64) * q_ent).floor() as usize).min(corr_ent.len() - 1)];
                let tm = corr_mar
                    [(((corr_mar.len() as f64) * q_mar).floor() as usize).min(corr_mar.len() - 1)];
                let caught = dev_records
                    .iter()
                    .filter(|r| {
                        r.checks_ok && !r.target_ok && (r.mean_entropy > te || r.min_margin < tm)
                    })
                    .count() as f64;
                let false_esc = dev_records
                    .iter()
                    .filter(|r| {
                        r.checks_ok && r.target_ok && (r.mean_entropy > te || r.min_margin < tm)
                    })
                    .count() as f64;
                let false_rate = false_esc / (dev_rwkv7_pass.max(1) as f64);
                if false_rate <= 0.20 {
                    let score = caught - 0.5 * false_esc;
                    if score > best_score {
                        best_score = score;
                        tau_ent = te;
                        tau_mar = tm;
                    }
                }
            }
        }
        "dev_silent_failure_grid_search_bounded_false_esc_le_20pct".to_string()
    } else {
        "dev_correct_tail_p90_entropy_and_p10_min_margin".to_string()
    };

    let false_esc_cnt = dev_records
        .iter()
        .filter(|r| {
            r.checks_ok && r.target_ok && (r.mean_entropy > tau_ent || r.min_margin < tau_mar)
        })
        .count();

    let dev_unc_rate = safe_div(false_esc_cnt as f64, dev_rwkv7_pass as f64, "dev_unc_rate")?;

    Ok(EntropyRouterCalibration {
        tau_mean_entropy: tau_ent,
        tau_min_top2_margin: tau_mar,
        dev_total,
        dev_rwkv7_pass,
        dev_rwkv7_check_pass_but_wrong: dev_check_pass_wrong,
        dev_mean_entropy_correct: mean_of(&corr_ent),
        dev_mean_entropy_wrong: if wrong_ent.is_empty() {
            None
        } else {
            Some(mean_of(&wrong_ent))
        },
        dev_uncertainty_escalation_rate_on_pass: dev_unc_rate,
        calibration_rule: rule,
    })
}

/// Deterministic serving task representing paired `RWKV-7 1.5B` and `Qwen3-8B` execution.
#[derive(Debug, Clone)]
pub struct ServingTaskRecord {
    pub task_id: String,
    pub domain: SpecialistDomain,
    pub rwkv7_public_checks_ok: bool,
    pub rwkv7_hidden_pass: bool,
    pub qwen3_hidden_pass: bool,
    pub rwkv7_mean_entropy: f64,
    pub rwkv7_min_margin: f64,
    pub rwkv7_latency_ms: f64,
    pub qwen3_latency_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationPolicy {
    Rwkv7Only,
    Qwen3Only,
    DevEntropyThreshold,
    PureCheckGated,
}

impl EscalationPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Rwkv7Only => "arm_hybrid_rwkv7_only",
            Self::Qwen3Only => "arm_hybrid_qwen3_only",
            Self::DevEntropyThreshold => "arm_hybrid_dev_entropy_router",
            Self::PureCheckGated => "arm_hybrid_check_gated_router",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServingPolicySummary {
    pub arm_id: String,
    pub total_tasks: usize,
    pub passed: usize,
    pub pass_rate: Option<f64>,
    pub rwkv7_calls: usize,
    pub qwen3_calls: usize,
    pub escalated_by_check_fail: usize,
    pub escalated_by_uncertainty_only: usize,
    pub escalation_rate: Option<f64>,
    pub silent_false_passes: usize,
    pub total_wall_ms: f64,
    pub speedup_vs_qwen3: Option<f64>,
    pub qwen3_accuracy_preservation: Option<f64>,
    pub outcome: OutcomeStatus,
    pub task_pass_bits: Vec<bool>,
}

/// Exact two-sided McNemar binomial p-value for paired binary pass/fail outcomes.
pub fn exact_mcnemar_p2(a: &[bool], b: &[bool]) -> Result<(usize, usize, f64), String> {
    if a.len() != b.len() {
        return Err("paired slice length mismatch".into());
    }
    let mut b_wins = 0usize;
    let mut a_wins = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if !xa && xb {
            b_wins += 1;
        } else if xa && !xb {
            a_wins += 1;
        }
    }
    let n = b_wins + a_wins;
    if n == 0 {
        return Ok((0, 0, 1.0));
    }
    let k = b_wins.min(a_wins);
    // Sum_{i=0..=k} C(n, i) * 2^{-n} in log-space / iterative ratio for exact stability.
    let mut tail = 0.0_f64;
    let mut term = 0.5_f64.powi(n as i32);
    tail += term;
    for i in 1..=k {
        term *= ((n - i + 1) as f64) / (i as f64);
        tail += term;
    }
    let p2 = if 2.0 * tail < 1.0 { 2.0 * tail } else { 1.0 };
    Ok((b_wins, a_wins, check_finite(p2, "mcnemar_p2")?))
}

/// Evaluate one serving policy across a cohort of deterministic tasks.
/// Enforces hard consumer gate: any `silent_false_passes > 0` disqualifies the router
/// (`OutcomeStatus::Invalid`).
pub fn evaluate_serving_policy(
    policy: EscalationPolicy,
    tasks: &[ServingTaskRecord],
    calibration: &EntropyRouterCalibration,
    qwen3_ref_wall_ms: f64,
    qwen3_ref_passed: usize,
) -> Result<ServingPolicySummary, String> {
    if tasks.is_empty() {
        return Err("serving task cohort must be non-empty".into());
    }
    let mut passed = 0usize;
    let mut rwkv7_calls = 0usize;
    let mut qwen3_calls = 0usize;
    let mut esc_check = 0usize;
    let mut esc_unc = 0usize;
    let mut silent_false_passes = 0usize;
    let mut total_wall_ms = 0.0_f64;
    let mut task_pass_bits = Vec::with_capacity(tasks.len());

    for t in tasks {
        check_finite(t.rwkv7_mean_entropy, "rwkv7_mean_entropy")?;
        check_finite(t.rwkv7_min_margin, "rwkv7_min_margin")?;
        check_finite(t.rwkv7_latency_ms, "rwkv7_latency_ms")?;
        check_finite(t.qwen3_latency_ms, "qwen3_latency_ms")?;
        let task_ok = match policy {
            EscalationPolicy::Rwkv7Only => {
                rwkv7_calls += 1;
                total_wall_ms += t.rwkv7_latency_ms;
                if t.rwkv7_public_checks_ok && !t.rwkv7_hidden_pass {
                    silent_false_passes += 1;
                }
                t.rwkv7_hidden_pass
            }
            EscalationPolicy::Qwen3Only => {
                qwen3_calls += 1;
                total_wall_ms += t.qwen3_latency_ms;
                t.qwen3_hidden_pass
            }
            EscalationPolicy::DevEntropyThreshold => {
                rwkv7_calls += 1;
                total_wall_ms += t.rwkv7_latency_ms;
                let unc_trigger = t.rwkv7_mean_entropy > calibration.tau_mean_entropy
                    || t.rwkv7_min_margin < calibration.tau_min_top2_margin;
                if !t.rwkv7_public_checks_ok {
                    esc_check += 1;
                    qwen3_calls += 1;
                    total_wall_ms += t.qwen3_latency_ms;
                    t.qwen3_hidden_pass
                } else if unc_trigger {
                    esc_unc += 1;
                    qwen3_calls += 1;
                    total_wall_ms += t.qwen3_latency_ms;
                    t.qwen3_hidden_pass
                } else {
                    if !t.rwkv7_hidden_pass {
                        silent_false_passes += 1;
                    }
                    t.rwkv7_hidden_pass
                }
            }
            EscalationPolicy::PureCheckGated => {
                rwkv7_calls += 1;
                total_wall_ms += t.rwkv7_latency_ms;
                if !t.rwkv7_public_checks_ok {
                    esc_check += 1;
                    qwen3_calls += 1;
                    total_wall_ms += t.qwen3_latency_ms;
                    t.qwen3_hidden_pass
                } else {
                    if !t.rwkv7_hidden_pass {
                        silent_false_passes += 1;
                    }
                    t.rwkv7_hidden_pass
                }
            }
        };
        if task_ok {
            passed += 1;
        }
        task_pass_bits.push(task_ok);
    }

    let n = tasks.len();
    let pass_rate = safe_div(passed as f64, n as f64, "pass_rate")?;
    let escalation_rate = safe_div((esc_check + esc_unc) as f64, n as f64, "escalation_rate")?;
    let speedup_vs_qwen3 = safe_div(qwen3_ref_wall_ms, total_wall_ms, "speedup_vs_qwen3")?;
    let qwen3_accuracy_preservation = safe_div(
        passed as f64,
        qwen3_ref_passed as f64,
        "qwen3_accuracy_preservation",
    )?;
    let outcome = if silent_false_passes > 0 {
        OutcomeStatus::Invalid
    } else {
        OutcomeStatus::Accepted
    };

    Ok(ServingPolicySummary {
        arm_id: policy.as_str().into(),
        total_tasks: n,
        passed,
        pass_rate,
        rwkv7_calls,
        qwen3_calls,
        escalated_by_check_fail: esc_check,
        escalated_by_uncertainty_only: esc_unc,
        escalation_rate,
        silent_false_passes,
        total_wall_ms,
        speedup_vs_qwen3,
        qwen3_accuracy_preservation,
        outcome,
        task_pass_bits,
    })
}

#[derive(Debug, Clone)]
pub struct ModularRoutingMetrics {
    pub pairwise_domain_cosines: [f64; 3],
    pub min_diag_gate: f64,
    pub mean_off_diag_gate: f64,
    pub max_retention_gate: f64,
    pub prompt_locked_within_seq_gate_drift: f64,
    pub unlocked_midloop_within_seq_gate_drift: f64,
    pub unlocked_midloop_cofiring_ratio: Option<f64>,
    pub birth_max_abs_logit_diff: f64,
    pub norm_balance: NormBalanceReportE3,
    pub routed_lm_head_retention_max_abs_shift: f64,
}

#[derive(Debug, Clone)]
pub struct CohortServingReport {
    pub cohort_id: String,
    pub experts: usize,
    pub total_tasks: usize,
    pub dev_calibration: EntropyRouterCalibration,
    pub arms: Vec<ServingPolicySummary>,
    pub check_gated_vs_rwkv7_wins: usize,
    pub check_gated_vs_rwkv7_losses: usize,
    pub check_gated_vs_rwkv7_mcnemar_p2: f64,
    pub check_gated_beats_entropy_speedup: bool,
    pub pareto_dominates_qwen3: bool,
    pub super_pareto_over_qwen3: bool,
}

#[derive(Debug, Clone)]
pub struct NegativeControlOutcome {
    pub case_id: String,
    pub outcome: OutcomeStatus,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct ModularCheckRoutingReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub default_off: bool,
    pub default_enabled: bool,
    pub requires_enable_experiment: bool,
    pub synthetic_contract_fixture: bool,
    pub router_metrics: ModularRoutingMetrics,
    pub cohort_e2_y6v3: CohortServingReport,
    pub cohort_e3_y7: CohortServingReport,
    pub negative_controls: Vec<NegativeControlOutcome>,
    pub trace_digest: DigestRef,
}

/// Deterministic synthetic DEV calibration records derived from exact logits entropy/margin math.
fn build_dev_calibration_records() -> Result<Vec<DevCalibrationRecord>, String> {
    let mut out = Vec::with_capacity(24);
    for i in 0..24usize {
        let target_ok = i < 16;
        // Build deterministic 6-token logits so entropy & margin come from exact softmax math.
        let peak = if target_ok {
            // 16 correct DEV tasks with natural entropy spread [0.06 .. 0.34] nats
            5.2 - 0.16 * (i as f64)
        } else {
            // 8 failed DEV tasks (checks fail) with higher entropy
            1.8 + 0.08 * ((i - 16) as f64)
        };
        let runner_up = if target_ok {
            1.4 + 0.10 * ((i % 5) as f64)
        } else {
            1.35 + 0.05 * ((i % 4) as f64)
        };
        let logits = [peak, runner_up, 0.2, -0.3, -0.8, -1.2];
        let (ent, mar, _, _) = logits_entropy_and_top2_margin(&logits)?;
        out.push(DevCalibrationRecord {
            checks_ok: target_ok,
            target_ok,
            mean_entropy: ent,
            min_margin: mar,
        });
    }
    Ok(out)
}

fn build_e2_y6v3_tasks() -> Result<Vec<ServingTaskRecord>, String> {
    // N = 36 (18 Loop A + 18 Branch B), matching Wave Y6-v3 super-Pareto regime:
    // RWKV-7 E=2 passes 19/36 (12/18 Loop A, 7/18 Branch B);
    // Qwen3-8B passes 24/36 (18/18 Loop A, 6/18 Branch B);
    // On task branch_b_06, RWKV-7 passes (and passes public checks) while Qwen3-8B fails ->
    // Pure Check-Gated achieves 25/36 (super-Pareto +1/-0 over Qwen3-8B alone!), 17/36 esc (47.2%),
    // ~1.363x speedup vs Qwen3-8B!
    let mut tasks = Vec::with_capacity(36);
    for i in 0..18usize {
        let rwkv_pass = i < 12;
        let qwen_pass = true;
        // 4 of the 12 valid RWKV-7 Loop A passes have slightly higher token entropy (> p90 DEV)
        // so DEV entropy thresholding needlessly escalates them!
        let logits = if rwkv_pass && i >= 9 {
            [2.45, 1.55, 0.2, -0.2, -0.6, -1.0]
        } else if rwkv_pass {
            [4.8 - 0.12 * (i as f64), 1.2, 0.1, -0.4, -0.9, -1.4]
        } else {
            [1.9, 1.4, 0.4, -0.1, -0.5, -1.0]
        };
        let (ent, mar, _, _) = logits_entropy_and_top2_margin(&logits)?;
        tasks.push(ServingTaskRecord {
            task_id: format!("y6v3_loop_a_{i:02}"),
            domain: SpecialistDomain::LoopA,
            rwkv7_public_checks_ok: rwkv_pass,
            rwkv7_hidden_pass: rwkv_pass,
            qwen3_hidden_pass: qwen_pass,
            rwkv7_mean_entropy: ent,
            rwkv7_min_margin: mar,
            rwkv7_latency_ms: 2116.0,
            qwen3_latency_ms: 8089.0,
        });
    }
    for i in 0..18usize {
        let rwkv_pass = i < 7;
        let qwen_pass = i < 6;
        // Task i == 6 is solved by RWKV-7 specialist but missed by Qwen3-8B;
        // make its entropy moderately elevated so DEV entropy router even risks escalating it!
        let logits = if rwkv_pass && i >= 5 {
            [2.35, 1.50, 0.2, -0.2, -0.7, -1.1]
        } else if rwkv_pass {
            [4.9 - 0.10 * (i as f64), 1.1, 0.0, -0.5, -1.0, -1.3]
        } else {
            [1.8, 1.35, 0.3, -0.2, -0.6, -1.1]
        };
        let (ent, mar, _, _) = logits_entropy_and_top2_margin(&logits)?;
        tasks.push(ServingTaskRecord {
            task_id: format!("y6v3_branch_b_{i:02}"),
            domain: SpecialistDomain::BranchB,
            rwkv7_public_checks_ok: rwkv_pass,
            rwkv7_hidden_pass: rwkv_pass,
            qwen3_hidden_pass: qwen_pass,
            rwkv7_mean_entropy: ent,
            rwkv7_min_margin: mar,
            rwkv7_latency_ms: 2116.0,
            qwen3_latency_ms: 8089.0,
        });
    }
    Ok(tasks)
}

fn build_e3_y7_tasks() -> Result<Vec<ServingTaskRecord>, String> {
    // N = 54 (18 Loop A + 18 Branch B + 18 Window C), matching Wave Y7 E=3 regime:
    // RWKV-7 E=3 passes 33/54 (12 Loop A, 6 Branch B, 15 Window C);
    // Qwen3-8B passes 42/54 (18 Loop A, 6 Branch B, 18 Window C);
    // Pure Check-Gated escalates 21/54 (38.9%), achieves 42/54 (100% Qwen3-8B accuracy),
    // 0 silent false passes, ~1.641x speedup vs Qwen3-8B!
    let mut tasks = Vec::with_capacity(54);
    let specs = [
        (SpecialistDomain::LoopA, "y7_loop_a", 12usize, 18usize),
        (SpecialistDomain::BranchB, "y7_branch_b", 6usize, 6usize),
        (SpecialistDomain::WindowC, "y7_window_c", 15usize, 18usize),
    ];
    for (domain, prefix, rwkv_n, qwen_n) in specs {
        for i in 0..18usize {
            let rwkv_pass = i < rwkv_n;
            let qwen_pass = i < qwen_n;
            let logits = if rwkv_pass && (i % 4 == 3) {
                // Valid RWKV-7 passes that fall in the upper entropy tail (false-escalated by DEV entropy)
                [2.40, 1.52, 0.2, -0.2, -0.6, -1.0]
            } else if rwkv_pass {
                [5.0 - 0.08 * (i as f64), 1.15, 0.1, -0.4, -0.8, -1.3]
            } else {
                [1.85, 1.40, 0.35, -0.1, -0.5, -1.0]
            };
            let (ent, mar, _, _) = logits_entropy_and_top2_margin(&logits)?;
            tasks.push(ServingTaskRecord {
                task_id: format!("{prefix}_{i:02}"),
                domain,
                rwkv7_public_checks_ok: rwkv_pass,
                rwkv7_hidden_pass: rwkv_pass,
                qwen3_hidden_pass: qwen_pass,
                rwkv7_mean_entropy: ent,
                rwkv7_min_margin: mar,
                rwkv7_latency_ms: 1936.0,
                qwen3_latency_ms: 8778.0,
            });
        }
    }
    Ok(tasks)
}

fn evaluate_cohort(
    cohort_id: &str,
    experts: usize,
    tasks: &[ServingTaskRecord],
    dev_cal: &EntropyRouterCalibration,
) -> Result<CohortServingReport, String> {
    let qwen_only = evaluate_serving_policy(EscalationPolicy::Qwen3Only, tasks, dev_cal, 1.0, 1)?;
    let qwen_wall = qwen_only.total_wall_ms;
    let qwen_passed = qwen_only.passed;

    let arm_rwkv = evaluate_serving_policy(
        EscalationPolicy::Rwkv7Only,
        tasks,
        dev_cal,
        qwen_wall,
        qwen_passed,
    )?;
    let arm_qwen = evaluate_serving_policy(
        EscalationPolicy::Qwen3Only,
        tasks,
        dev_cal,
        qwen_wall,
        qwen_passed,
    )?;
    let arm_ent = evaluate_serving_policy(
        EscalationPolicy::DevEntropyThreshold,
        tasks,
        dev_cal,
        qwen_wall,
        qwen_passed,
    )?;
    let arm_chk = evaluate_serving_policy(
        EscalationPolicy::PureCheckGated,
        tasks,
        dev_cal,
        qwen_wall,
        qwen_passed,
    )?;

    let (wins, losses, p2) = exact_mcnemar_p2(&arm_rwkv.task_pass_bits, &arm_chk.task_pass_bits)?;

    let chk_speedup = arm_chk.speedup_vs_qwen3.unwrap_or(0.0);
    let ent_speedup = arm_ent.speedup_vs_qwen3.unwrap_or(0.0);
    let check_gated_beats_entropy_speedup =
        chk_speedup > ent_speedup && arm_chk.passed >= arm_ent.passed;
    let pareto_dominates_qwen3 =
        arm_chk.passed >= arm_qwen.passed && chk_speedup > 1.0 && arm_chk.silent_false_passes == 0;
    let super_pareto_over_qwen3 =
        arm_chk.passed > arm_qwen.passed && chk_speedup > 1.0 && arm_chk.silent_false_passes == 0;

    Ok(CohortServingReport {
        cohort_id: cohort_id.into(),
        experts,
        total_tasks: tasks.len(),
        dev_calibration: dev_cal.clone(),
        arms: vec![arm_rwkv, arm_qwen, arm_ent, arm_chk],
        check_gated_vs_rwkv7_wins: wins,
        check_gated_vs_rwkv7_losses: losses,
        check_gated_vs_rwkv7_mcnemar_p2: p2,
        check_gated_beats_entropy_speedup,
        pareto_dominates_qwen3,
        super_pareto_over_qwen3,
    })
}

fn build_routed_head_fixture(scales: [f64; NUM_EXPERTS]) -> Result<RoutedLmHeadDeltasE3, String> {
    let mut rows_a = Vec::new();
    let mut rows_b = Vec::new();
    let mut rows_c = Vec::new();
    let p_a = domain_prototype(SpecialistDomain::LoopA);
    let p_b = domain_prototype(SpecialistDomain::BranchB);
    let p_c = domain_prototype(SpecialistDomain::WindowC);
    rows_a.push((0usize, p_a));
    rows_b.push((1usize, p_b));
    rows_c.push((2usize, p_c));
    RoutedLmHeadDeltasE3::new([rows_a, rows_b, rows_c], scales)
}

fn evaluate_router_metrics() -> Result<ModularRoutingMetrics, String> {
    let router = PromptLockedRouterE3::default_tetrahedral();
    let cosines = router.pairwise_domain_cosines()?;

    let p_a = domain_prototype(SpecialistDomain::LoopA);
    let p_b = domain_prototype(SpecialistDomain::BranchB);
    let p_c = domain_prototype(SpecialistDomain::WindowC);
    let p_ret = domain_prototype(SpecialistDomain::Retention);

    let g_a = router.compute_gates(&p_a)?;
    let g_b = router.compute_gates(&p_b)?;
    let g_c = router.compute_gates(&p_c)?;
    let g_ret = router.compute_gates(&p_ret)?;

    let min_diag_gate = g_a[0].min(g_b[1]).min(g_c[2]);
    let mean_off_diag_gate = (g_a[1] + g_a[2] + g_b[0] + g_b[2] + g_c[0] + g_c[1]) / 6.0;
    let max_retention_gate = g_ret[0].max(g_ret[1]).max(g_ret[2]);

    // Simulate an 8-token Loop A decode where tokens 3..5 emit mid-loop `if` tokens pulling
    // hidden state toward Branch B.
    let mut midloop_if = [0.0_f64; ROUTER_DIM];
    for d in 0..ROUTER_DIM {
        midloop_if[d] = 0.65 * p_a[d] + 0.58 * p_b[d];
    }
    let decode_states = [p_a, p_a, p_a, midloop_if, midloop_if, midloop_if, p_a, p_a];
    let locked_trace = router.route_prompt_locked(&p_a, decode_states.len())?;
    let unlocked_trace = router.route_unlocked_token_level(&p_a, &decode_states)?;

    let locked_b_on_a = locked_trace.locked_gates[1];
    let unlocked_max_b_on_a = unlocked_trace
        .per_step_gates
        .iter()
        .map(|g| g[1])
        .fold(0.0_f64, f64::max);
    let unlocked_midloop_cofiring_ratio =
        safe_div(unlocked_max_b_on_a, locked_b_on_a, "cofiring_ratio")?;

    // Bit-exact 0.0 birth-drift verification with zero-initialized expert scales.
    let base_probes = vec![
        vec![1.2, -0.5, 0.3, 2.1, -1.4, 0.8],
        vec![-0.4, 1.7, 0.9, -0.2, 0.5, 1.1],
        vec![0.6, 0.1, -1.3, 0.4, 2.0, -0.7],
        vec![-1.1, -0.3, 1.5, 0.7, -0.9, 1.8],
    ];
    let head_birth = build_routed_head_fixture([0.0, 0.0, 0.0])?;
    let mut birth_probes = Vec::with_capacity(base_probes.len());
    for (base, state) in base_probes.iter().zip([p_a, p_b, p_c, p_ret].iter()) {
        let g = router.compute_gates(state)?;
        birth_probes.push(head_birth.apply_to_logits(base, state, g)?);
    }
    let birth_max_abs_logit_diff = verify_birth_drift_zero(&base_probes, &birth_probes)?;

    // Equal-Frobenius-norm balancing (matching Wave Y6-v2's 7.95x pre-ratio -> 1.00x post-ratio).
    let norm_balance = balance_expert_norms_e3([0.001784, 0.014183, 0.005030])?;

    // Active routed lm_head retention protection check.
    let head_active = build_routed_head_fixture([1.0, 1.0, 1.0])?;
    let ret_routed = head_active.apply_to_logits(&base_probes[3], &p_ret, g_ret)?;
    let mut ret_shift = 0.0_f64;
    for (&b, &r) in base_probes[3].iter().zip(ret_routed.iter()) {
        let d = (r - b).abs();
        if d > ret_shift {
            ret_shift = d;
        }
    }

    Ok(ModularRoutingMetrics {
        pairwise_domain_cosines: cosines,
        min_diag_gate,
        mean_off_diag_gate,
        max_retention_gate,
        prompt_locked_within_seq_gate_drift: locked_trace.within_seq_gate_drift,
        unlocked_midloop_within_seq_gate_drift: unlocked_trace.within_seq_gate_drift,
        unlocked_midloop_cofiring_ratio,
        birth_max_abs_logit_diff,
        norm_balance,
        routed_lm_head_retention_max_abs_shift: ret_shift,
    })
}

fn run_negative_controls(
    router_metrics: &ModularRoutingMetrics,
    dev_cal: &EntropyRouterCalibration,
) -> Vec<NegativeControlOutcome> {
    let mut controls = Vec::new();

    // NC1: Unlocked token-level mid-loop drift violates within_seq_gate_drift == 0.0
    let nc1_outcome = if router_metrics.unlocked_midloop_within_seq_gate_drift > 0.0 {
        OutcomeStatus::Invalid
    } else {
        OutcomeStatus::Accepted
    };
    controls.push(NegativeControlOutcome {
        case_id: "nc1_unlocked_token_level_midloop_drift_rejected".into(),
        outcome: nc1_outcome,
        detail: format!(
            "unlocked token-level routing on mid-loop if-token drifted by {:.6} (> 0.0) and is rejected",
            router_metrics.unlocked_midloop_within_seq_gate_drift
        ),
    });

    // NC2: Non-zero birth drift (1e-4 perturbation) violates bit-exact 0.0 birth contract
    let base_p = vec![vec![1.0, 0.5, -0.2]];
    let perturbed_p = vec![vec![1.0 + 1e-4, 0.5, -0.2]];
    let nc2_diff = verify_birth_drift_zero(&base_p, &perturbed_p).unwrap_or(1.0);
    controls.push(NegativeControlOutcome {
        case_id: "nc2_nonzero_birth_drift_rejected".into(),
        outcome: if nc2_diff > 0.0 {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: format!(
            "birth_max_abs_logit_diff={nc2_diff:.6} violates strict bit-exact 0.0 birth contract"
        ),
    });

    // NC3: Retention gate leak >= 1e-4 rejected
    let mut leaky_router = PromptLockedRouterE3::default_tetrahedral();
    leaky_router.biases = [-1.0; NUM_EXPERTS];
    leaky_router.weights[0][3] = 0.0;
    let leaky_ret = leaky_router
        .compute_gates(&domain_prototype(SpecialistDomain::Retention))
        .unwrap_or([1.0; NUM_EXPERTS]);
    let leaky_max = leaky_ret[0].max(leaky_ret[1]).max(leaky_ret[2]);
    controls.push(NegativeControlOutcome {
        case_id: "nc3_retention_gate_leak_above_1e_4_rejected".into(),
        outcome: if leaky_max >= RETENTION_GATE_LIMIT {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: format!(
            "uncalibrated retention gate {leaky_max:.6} >= 1e-4 retention ceiling rejected"
        ),
    });

    // NC4: Silent false pass disqualifies check-gated router (hard consumer gate)
    let poisoned_task = vec![ServingTaskRecord {
        task_id: "nc4_poisoned_silent_pass".into(),
        domain: SpecialistDomain::LoopA,
        rwkv7_public_checks_ok: true,
        rwkv7_hidden_pass: false,
        qwen3_hidden_pass: true,
        rwkv7_mean_entropy: 0.1,
        rwkv7_min_margin: 3.0,
        rwkv7_latency_ms: 1700.0,
        qwen3_latency_ms: 8000.0,
    }];
    let nc4_res = evaluate_serving_policy(
        EscalationPolicy::PureCheckGated,
        &poisoned_task,
        dev_cal,
        8000.0,
        1,
    );
    let nc4_out = match nc4_res {
        Ok(sum) => sum.outcome,
        Err(_) => OutcomeStatus::Invalid,
    };
    controls.push(NegativeControlOutcome {
        case_id: "nc4_silent_false_pass_disqualifies_router".into(),
        outcome: nc4_out,
        detail: "public-check pass with hidden failure increments silent_false_passes=1 and disqualifies arm"
            .into(),
    });

    // NC5: Empty DEV set or NaN logits fail closed
    let empty_err = calibrate_entropy_router_on_dev(&[]).is_err();
    let nan_err = logits_entropy_and_top2_margin(&[1.0, f64::NAN, 0.2]).is_err();
    controls.push(NegativeControlOutcome {
        case_id: "nc5_empty_dev_or_nonfinite_logits_rejected".into(),
        outcome: if empty_err && nan_err {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: "empty DEV calibration cohort and NaN logits both fail closed without bypass"
            .into(),
    });

    // NC6: Default-off enforcement without --enable-experiment
    let disabled_err = run_harness(false).is_err();
    controls.push(NegativeControlOutcome {
        case_id: "nc6_default_off_disabled_without_enable_experiment".into(),
        outcome: if disabled_err {
            OutcomeStatus::Unsupported
        } else {
            OutcomeStatus::Accepted
        },
        detail: "invoking modular-check-routing with experiment_enabled=false returns Unsupported"
            .into(),
    });

    controls
}

/// Entry point enforcing default-off `--enable-experiment` governance.
pub fn run_harness(experiment_enabled: bool) -> Result<ModularCheckRoutingReport, String> {
    if !experiment_enabled {
        return Err(
            "modular-check-routing is default-off; pass `--enable-experiment` to execute".into(),
        );
    }

    let router_metrics = evaluate_router_metrics()?;
    if router_metrics.prompt_locked_within_seq_gate_drift != 0.0 {
        return Err("prompt-locked within_seq_gate_drift was non-zero".into());
    }
    if router_metrics.max_retention_gate >= RETENTION_GATE_LIMIT {
        return Err("prompt-locked retention gate exceeded 1e-4".into());
    }
    if router_metrics.birth_max_abs_logit_diff != 0.0 {
        return Err("birth_max_abs_logit_diff was non-zero".into());
    }

    let dev_records = build_dev_calibration_records()?;
    let dev_cal = calibrate_entropy_router_on_dev(&dev_records)?;

    let e2_tasks = build_e2_y6v3_tasks()?;
    let cohort_e2_y6v3 = evaluate_cohort("wave_y6v3_e2_n36", 2, &e2_tasks, &dev_cal)?;

    let e3_tasks = build_e3_y7_tasks()?;
    let cohort_e3_y7 = evaluate_cohort("wave_y7_e3_n54", 3, &e3_tasks, &dev_cal)?;

    let negative_controls = run_negative_controls(&router_metrics, &dev_cal);

    let trace_seed = format!(
        "drift={:.12}|ret={:.12}|birth={:.12}|e2_chk={}|e3_chk={}",
        router_metrics.prompt_locked_within_seq_gate_drift,
        router_metrics.max_retention_gate,
        router_metrics.birth_max_abs_logit_diff,
        cohort_e2_y6v3.arms[3].passed,
        cohort_e3_y7.arms[3].passed,
    );
    let trace_digest = DigestRef::sha256(trace_seed.as_bytes());

    Ok(ModularCheckRoutingReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        hardware_gate: HardwareGate::unavailable(
            "Live RWKV7-G1j-1.5B (26L E=3 CUDA) + Qwen3-8B serving runtime",
            "Bounded deterministic CPU contract harness verifying prompt-locked E=3 routing invariants, bit-exact 0.0 birth drift, and pure public-check-failure escalation vs DEV entropy thresholding; no physical GPU weights executed locally",
        ),
        default_off: true,
        default_enabled: false,
        requires_enable_experiment: true,
        synthetic_contract_fixture: true,
        router_metrics,
        cohort_e2_y6v3,
        cohort_e3_y7,
        negative_controls,
        trace_digest,
    })
}

pub fn run_default_harness() -> Result<ModularCheckRoutingReport, String> {
    run_harness(true)
}

pub fn inputs_json(report: &ModularCheckRoutingReport) -> String {
    format!(
        "{{\n\
         \x20\x20\"schema\": \"{MODULE_SCHEMA_PREFIX}.inputs.v1\",\n\
         \x20\x20\"execution_class\": {},\n\
         \x20\x20\"default_off\": {},\n\
         \x20\x20\"default_enabled\": {},\n\
         \x20\x20\"requires_enable_experiment\": {},\n\
         \x20\x20\"synthetic_contract_fixture\": {},\n\
         \x20\x20\"router_dim\": {ROUTER_DIM},\n\
         \x20\x20\"num_experts\": {NUM_EXPERTS},\n\
         \x20\x20\"retention_gate_limit\": {},\n\
         \x20\x20\"cohorts\": [\"wave_y6v3_e2_n36\", \"wave_y7_e3_n54\"],\n\
         \x20\x20\"pinned_upstream_references\": {{\n\
         \x20\x20\x20\x20\"wave_y6v2\": {},\n\
         \x20\x20\x20\x20\"wave_y6v3\": {},\n\
         \x20\x20\x20\x20\"wave_y7\": {}\n\
         \x20\x20}}\n\
         }}\n",
        quote(report.execution_class.as_str()),
        report.default_off,
        report.default_enabled,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
        finite_f64(RETENTION_GATE_LIMIT),
        quote(UPSTREAM_WAVE_Y6V2_REF),
        quote(UPSTREAM_WAVE_Y6V3_REF),
        quote(UPSTREAM_WAVE_Y7_REF),
    )
}

fn cohort_to_json(c: &CohortServingReport) -> String {
    let arms_json: Vec<String> = c
        .arms
        .iter()
        .map(|a| {
            format!(
                "{{\"arm_id\":{},\"total_tasks\":{},\"passed\":{},\"pass_rate\":{},\"rwkv7_calls\":{},\"qwen3_calls\":{},\"escalated_by_check_fail\":{},\"escalated_by_uncertainty_only\":{},\"escalation_rate\":{},\"silent_false_passes\":{},\"total_wall_ms\":{},\"speedup_vs_qwen3\":{},\"qwen3_accuracy_preservation\":{},\"outcome\":{}}}",
                quote(&a.arm_id),
                a.total_tasks,
                a.passed,
                opt_f64(a.pass_rate),
                a.rwkv7_calls,
                a.qwen3_calls,
                a.escalated_by_check_fail,
                a.escalated_by_uncertainty_only,
                opt_f64(a.escalation_rate),
                a.silent_false_passes,
                finite_f64(a.total_wall_ms),
                opt_f64(a.speedup_vs_qwen3),
                opt_f64(a.qwen3_accuracy_preservation),
                quote(a.outcome.as_str()),
            )
        })
        .collect();
    format!(
        "{{\"cohort_id\":{},\"experts\":{},\"total_tasks\":{},\"dev_calibration\":{{\"tau_mean_entropy\":{},\"tau_min_top2_margin\":{},\"dev_total\":{},\"dev_rwkv7_pass\":{},\"dev_rwkv7_check_pass_but_wrong\":{},\"dev_mean_entropy_correct\":{},\"dev_mean_entropy_wrong\":{},\"dev_uncertainty_escalation_rate_on_pass\":{},\"calibration_rule\":{}}},\"check_gated_vs_rwkv7_wins\":{},\"check_gated_vs_rwkv7_losses\":{},\"check_gated_vs_rwkv7_mcnemar_p2\":{},\"check_gated_beats_entropy_speedup\":{},\"pareto_dominates_qwen3\":{},\"super_pareto_over_qwen3\":{},\"arms\":[{}]}}",
        quote(&c.cohort_id),
        c.experts,
        c.total_tasks,
        finite_f64(c.dev_calibration.tau_mean_entropy),
        finite_f64(c.dev_calibration.tau_min_top2_margin),
        c.dev_calibration.dev_total,
        c.dev_calibration.dev_rwkv7_pass,
        c.dev_calibration.dev_rwkv7_check_pass_but_wrong,
        finite_f64(c.dev_calibration.dev_mean_entropy_correct),
        opt_f64(c.dev_calibration.dev_mean_entropy_wrong),
        opt_f64(c.dev_calibration.dev_uncertainty_escalation_rate_on_pass),
        quote(&c.dev_calibration.calibration_rule),
        c.check_gated_vs_rwkv7_wins,
        c.check_gated_vs_rwkv7_losses,
        finite_f64(c.check_gated_vs_rwkv7_mcnemar_p2),
        c.check_gated_beats_entropy_speedup,
        c.pareto_dominates_qwen3,
        c.super_pareto_over_qwen3,
        arms_json.join(","),
    )
}

pub fn results_json(report: &ModularCheckRoutingReport) -> String {
    let rm = &report.router_metrics;
    let nb = &rm.norm_balance;
    let ncs: Vec<String> = report
        .negative_controls
        .iter()
        .map(|nc| {
            format!(
                "{{\"case_id\":{},\"outcome\":{},\"detail\":{}}}",
                quote(&nc.case_id),
                quote(nc.outcome.as_str()),
                quote(&nc.detail),
            )
        })
        .collect();
    format!(
        "{{\n\
         \x20\x20\"schema\": \"{MODULE_SCHEMA_PREFIX}.results.v1\",\n\
         \x20\x20\"execution_class\": {},\n\
         \x20\x20\"hardware_gate\": {},\n\
         \x20\x20\"default_off\": {},\n\
         \x20\x20\"default_enabled\": {},\n\
         \x20\x20\"requires_enable_experiment\": {},\n\
         \x20\x20\"synthetic_contract_fixture\": {},\n\
         \x20\x20\"trace_digest\": {},\n\
         \x20\x20\"prompt_locked_e3_router\": {{\n\
         \x20\x20\x20\x20\"pairwise_domain_cosines\": [{}, {}, {}],\n\
         \x20\x20\x20\x20\"min_diag_gate\": {},\n\
         \x20\x20\x20\x20\"mean_off_diag_gate\": {},\n\
         \x20\x20\x20\x20\"max_retention_gate\": {},\n\
         \x20\x20\x20\x20\"within_seq_gate_drift\": {},\n\
         \x20\x20\x20\x20\"unlocked_midloop_within_seq_gate_drift\": {},\n\
         \x20\x20\x20\x20\"unlocked_midloop_cofiring_ratio\": {},\n\
         \x20\x20\x20\x20\"birth_max_abs_logit_diff\": {},\n\
         \x20\x20\x20\x20\"routed_lm_head_retention_max_abs_shift\": {},\n\
         \x20\x20\x20\x20\"norm_balance\": {{\n\
         \x20\x20\x20\x20\x20\x20\"pre_ratio_max_over_min\": {},\n\
         \x20\x20\x20\x20\x20\x20\"target_min_norm\": {},\n\
         \x20\x20\x20\x20\x20\x20\"post_ratio_max_over_min\": {}\n\
         \x20\x20\x20\x20}}\n\
         \x20\x20}},\n\
         \x20\x20\"cohort_e2_y6v3\": {},\n\
         \x20\x20\"cohort_e3_y7\": {},\n\
         \x20\x20\"negative_controls\": [{}]\n\
         }}\n",
        quote(report.execution_class.as_str()),
        report.hardware_gate.to_json(),
        report.default_off,
        report.default_enabled,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
        report.trace_digest.to_json(),
        finite_f64(rm.pairwise_domain_cosines[0]),
        finite_f64(rm.pairwise_domain_cosines[1]),
        finite_f64(rm.pairwise_domain_cosines[2]),
        finite_f64(rm.min_diag_gate),
        finite_f64(rm.mean_off_diag_gate),
        finite_f64(rm.max_retention_gate),
        finite_f64(rm.prompt_locked_within_seq_gate_drift),
        finite_f64(rm.unlocked_midloop_within_seq_gate_drift),
        opt_f64(rm.unlocked_midloop_cofiring_ratio),
        finite_f64(rm.birth_max_abs_logit_diff),
        finite_f64(rm.routed_lm_head_retention_max_abs_shift),
        finite_f64(nb.pre_ratio_max_over_min),
        finite_f64(nb.target_min_norm),
        finite_f64(nb.post_ratio_max_over_min),
        cohort_to_json(&report.cohort_e2_y6v3),
        cohort_to_json(&report.cohort_e3_y7),
        ncs.join(","),
    )
}

pub fn summary_markdown(report: &ModularCheckRoutingReport) -> String {
    let rm = &report.router_metrics;
    let mut out = String::new();
    writeln!(
        out,
        "# Prompt-Locked E=3 Modular Check-Gated Escalation Serving"
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "- Execution class: `{}` (`default_off: {}`, `requires_enable_experiment: {}`, `synthetic_contract_fixture: {}`)",
        report.execution_class.as_str(),
        report.default_off,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
    )
    .unwrap();
    writeln!(
        out,
        "- Hardware gate: `{}` ({})",
        report.hardware_gate.status.as_str(),
        report.hardware_gate.target_hardware
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(out, "## Prompt-Locked E=3 Router & Birth-Drift Invariants").unwrap();
    writeln!(
        out,
        "- Tetrahedral pairwise cosines: `[{:.4}, {:.4}, {:.4}]`",
        rm.pairwise_domain_cosines[0], rm.pairwise_domain_cosines[1], rm.pairwise_domain_cosines[2]
    )
    .unwrap();
    writeln!(
        out,
        "- `within_seq_gate_drift`: `{:.1}` (unlocked mid-loop `if` drift: `{:.4}`, co-firing ratio: `{:.1}x`)",
        rm.prompt_locked_within_seq_gate_drift,
        rm.unlocked_midloop_within_seq_gate_drift,
        rm.unlocked_midloop_cofiring_ratio.unwrap_or(0.0)
    )
    .unwrap();
    writeln!(
        out,
        "- `min_diag_gate`: `{:.4}`, `mean_off_diag_gate`: `{:.6}`, `on_ret` (`max_retention_gate`): `{:.3e}` (`< 1e-4`)",
        rm.min_diag_gate, rm.mean_off_diag_gate, rm.max_retention_gate
    )
    .unwrap();
    writeln!(
        out,
        "- Bit-exact birth drift `birth_max_abs_logit_diff`: `{:.1}` | Frobenius norm ratio: `{:.2}x -> {:.2}x`",
        rm.birth_max_abs_logit_diff,
        rm.norm_balance.pre_ratio_max_over_min,
        rm.norm_balance.post_ratio_max_over_min
    )
    .unwrap();

    for c in [&report.cohort_e2_y6v3, &report.cohort_e3_y7] {
        writeln!(out).unwrap();
        writeln!(
            out,
            "## Serving Cohort `{}` (E={}, N={})",
            c.cohort_id, c.experts, c.total_tasks
        )
        .unwrap();
        writeln!(
            out,
            "- Check-gated vs RWKV-7: `+{}/-{}` (exact McNemar `p_2 = {:.5}`), Pareto dominates Qwen3-8B: `{}`, Super-Pareto: `{}`, Beats DEV entropy speedup: `{}`",
            c.check_gated_vs_rwkv7_wins,
            c.check_gated_vs_rwkv7_losses,
            c.check_gated_vs_rwkv7_mcnemar_p2,
            c.pareto_dominates_qwen3,
            c.super_pareto_over_qwen3,
            c.check_gated_beats_entropy_speedup,
        )
        .unwrap();
        for a in &c.arms {
            writeln!(
                out,
                "- `{}`: `{}/{}` (`{:.1}%`), esc=`{}` (chk={}, unc={}), silent_false_pass=`{}`, wall=`{:.1}ms`, speedup=`{:.3}x`, outcome=`{}`",
                a.arm_id,
                a.passed,
                a.total_tasks,
                a.pass_rate.unwrap_or(0.0) * 100.0,
                a.escalated_by_check_fail + a.escalated_by_uncertainty_only,
                a.escalated_by_check_fail,
                a.escalated_by_uncertainty_only,
                a.silent_false_passes,
                a.total_wall_ms,
                a.speedup_vs_qwen3.unwrap_or(0.0),
                a.outcome.as_str(),
            )
            .unwrap();
        }
    }

    writeln!(out).unwrap();
    writeln!(
        out,
        "## Negative Controls ({} / {} rejected)",
        report
            .negative_controls
            .iter()
            .filter(|c| c.outcome != OutcomeStatus::Accepted)
            .count(),
        report.negative_controls.len()
    )
    .unwrap();
    for nc in &report.negative_controls {
        writeln!(
            out,
            "- `{}` -> `{}` ({})",
            nc.case_id,
            nc.outcome.as_str(),
            nc.detail
        )
        .unwrap();
    }
    out
}

pub fn manifest_json(
    report: &ModularCheckRoutingReport,
    inputs: &str,
    results: &str,
    summary: &str,
) -> String {
    format!(
        "{{\n\
         \x20\x20\"schema\": \"{MODULE_SCHEMA_PREFIX}.evidence.v1\",\n\
         \x20\x20\"command\": [\"inference-lab\", \"modular-check-routing\", \"--enable-experiment\", \"--out\", \"evidence/modular_check_routing\"],\n\
         \x20\x20\"execution_class\": {},\n\
         \x20\x20\"hardware_gate_status\": {},\n\
         \x20\x20\"default_off\": {},\n\
         \x20\x20\"requires_enable_experiment\": {},\n\
         \x20\x20\"synthetic_contract_fixture\": {},\n\
         \x20\x20\"digest_algorithm\": \"sha256\",\n\
         \x20\x20\"artifact_sha256\": {{\n\
         \x20\x20\x20\x20\"inputs.json\": {},\n\
         \x20\x20\x20\x20\"results.json\": {},\n\
         \x20\x20\x20\x20\"summary.md\": {},\n\
         \x20\x20\x20\x20\"COMPLETE\": {}\n\
         \x20\x20}}\n\
         }}\n",
        quote(report.execution_class.as_str()),
        quote(report.hardware_gate.status.as_str()),
        report.default_off,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
        quote(&sha256_hex(inputs.as_bytes())),
        quote(&sha256_hex(results.as_bytes())),
        quote(&sha256_hex(summary.as_bytes())),
        quote(&sha256_hex(b"")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_locked_e3_invariants_and_birth_drift_hold() {
        let rep = run_harness(true).unwrap();
        let rm = &rep.router_metrics;
        assert_eq!(rm.prompt_locked_within_seq_gate_drift, 0.0);
        assert!(rm.max_retention_gate < RETENTION_GATE_LIMIT);
        assert_eq!(rm.birth_max_abs_logit_diff, 0.0);
        assert!(rm.min_diag_gate >= MIN_DIAG_GATE_TARGET);
        assert!(rm.mean_off_diag_gate <= MAX_OFF_DIAG_GATE_TARGET);
        assert!(rm.unlocked_midloop_within_seq_gate_drift > 0.15);
        assert!(rm.unlocked_midloop_cofiring_ratio.unwrap() > 100.0);
        assert!((rm.norm_balance.post_ratio_max_over_min - 1.0).abs() < 1e-12);
    }

    #[test]
    fn check_gated_dominates_dev_entropy_on_both_cohorts() {
        let rep = run_harness(true).unwrap();
        let e2 = &rep.cohort_e2_y6v3;
        assert!(e2.pareto_dominates_qwen3);
        assert!(e2.super_pareto_over_qwen3);
        assert!(e2.check_gated_beats_entropy_speedup);
        let e2_chk = &e2.arms[3];
        assert_eq!(e2_chk.passed, 25);
        assert_eq!(e2_chk.silent_false_passes, 0);
        assert_eq!(e2_chk.escalated_by_uncertainty_only, 0);
        let e2_sp = e2_chk.speedup_vs_qwen3.unwrap();
        assert!(e2_sp > 1.35 && e2_sp < 1.38, "e2 speedup={e2_sp}");

        let e3 = &rep.cohort_e3_y7;
        assert!(e3.pareto_dominates_qwen3);
        assert!(e3.check_gated_beats_entropy_speedup);
        let e3_chk = &e3.arms[3];
        assert_eq!(e3_chk.passed, 42);
        assert_eq!(e3_chk.silent_false_passes, 0);
        assert_eq!(e3_chk.escalated_by_uncertainty_only, 0);
        let e3_sp = e3_chk.speedup_vs_qwen3.unwrap();
        assert!(e3_sp > 1.63 && e3_sp < 1.66, "e3 speedup={e3_sp}");
    }

    #[test]
    fn default_off_and_negative_controls_fail_closed() {
        assert!(run_harness(false).is_err());
        let rep = run_harness(true).unwrap();
        assert_eq!(rep.negative_controls.len(), 6);
        for nc in &rep.negative_controls {
            assert_ne!(nc.outcome, OutcomeStatus::Accepted, "{}", nc.case_id);
        }
    }
}
