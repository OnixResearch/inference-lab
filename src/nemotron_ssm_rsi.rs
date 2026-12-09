//! Dual-Spark Nemotron-3.5-Lightning RSI & `Nemotron-Latent-v1` Hybrid Mamba-2 SSM Contracts.
//!
//! Pure dependency-free deterministic Rust core (`#![forbid(unsafe_code)]` via crate lints,
//! zero `unwrap()`/`expect()`/`panic!()` in non-test code).
//!
//! Implements three bounded, fail-closed inference primitives directly grounded in
//! `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (52 layers: 23 Mamba-2, 6 Attention,
//! 23 MoE) and Dual-Spark RSI / `Nemotron-Latent-v1` workflows:
//!
//! 1. **Deterministic Batch-Jitter Audit (`audit_batch_jitter`)**:
//!    Measures and gates output/pass-rate/logit divergence across batch sizes `1, 4, 8`,
//!    directly capturing and preventing Mamba-2 continuous-batching regressions such as the
//!    Spark vLLM `8x` concurrency shift where `r32` Solo dropped from `14/24` to `9/24`.
//! 2. **Delta Hot-Reload Latency Benchmark Contract (`evaluate_hot_reload_benchmark`)**:
//!    Measures delta-swap latency against cold reload targeting `< 10.0s` (`10,000 ms`),
//!    retaining all failed/timed-out attempts in population denominators and enforcing weight
//!    digest parity plus endpoint incarnation freshness.
//! 3. **Mamba-2 SSM-State Snapshot/Inject Contract (`execute_ssm_injection`)**:
//!    Typed schema and fail-closed validator for capturing, L2 norm-matching, deterministic
//!    placebo-shuffling, counterfactual-swapping (strict derangement), and bounded-gain
//!    injecting Mamba-2 recurrent states across sender -> receiver for `Nemotron-Latent-v1`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, opt_f64, opt_str, opt_u64, quote, sha256_hex};
use crate::json_parse::{
    get_bool, get_f64, get_opt_bool, get_opt_f64, get_opt_str, get_opt_usize, get_required,
    get_str, get_u64, get_usize, parse_json, JsonValue,
};
use crate::latent_soft_codec::SplitMix64;
use crate::provenance::{DigestRef, ExecutionClass, HardwareGate, OutcomeStatus};

pub const MODULE_SCHEMA_PREFIX: &str = "inference-lab.nemotron-ssm-rsi";

/// Exact Nemotron-3.5-Lightning-30B-A3B-BF16 hybrid layout (`52` layers total).
pub const NEMOTRON_LIGHTNING_NUM_LAYERS: usize = 52;
pub const NEMOTRON_LIGHTNING_SHARD_COUNT: usize = 14;
pub const NEMOTRON_MAMBA2_LAYERS: [usize; 23] = [
    0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50,
];
pub const NEMOTRON_ATTN_LAYERS: [usize; 6] = [5, 12, 19, 26, 33, 42];

/// Hard bounded capacities preventing unbounded allocation or DoS.
pub const MAX_JITTER_TASKS: usize = 4096;
pub const MAX_JITTER_OUTPUT_TOKENS: usize = 65_536;
pub const MAX_RELOAD_TRIALS: usize = 1024;
pub const MAX_SSM_LAYERS: usize = 23;
pub const MAX_SSM_LAYER_ELEMENTS: usize = 16_384;
/// Bounded maximum tensor elements per layer when validating full-scale Nemotron-3.5
/// Mamba-2 `(H, P, N)` snapshots via per-head norm summaries + raw tensor SHA-256 digest
/// (easily covers `64x64x128 = 524,288` and `128x64x128 = 1,048,576`).
pub const MAX_SSM_SUMMARY_LAYER_ELEMENTS: usize = 4_194_304;
/// Maximum supported Mamba-2 heads per layer for per-head L2 norm checks.
pub const MAX_SSM_HEADS: usize = 512;
/// Nemotron-3.5-Lightning causal 1D conv kernel width (`conv_state` retains `d_conv - 1 = 3` steps).
pub const NEMOTRON_MAMBA2_DEFAULT_D_CONV: usize = 4;

/// Default gate thresholds.
pub const DEFAULT_HOT_RELOAD_TARGET_MS: f64 = 10_000.0;
pub const DEFAULT_MAX_TOKEN_DIVERGENCE_RATE: f64 = 0.05;
pub const DEFAULT_MAX_PASS_RATE_DROP: f64 = 0.02;
pub const DEFAULT_MAX_ABS_LOGIT_DIFF: f64 = 1e-2;
pub const SSM_NORM_MATCH_TOL: f64 = 1e-4;
pub const SSM_NORM_EPS: f64 = 1e-12;
/// Calibrated relative L2 norm-matching tolerances for post-cast Mamba-2 tensor precisions.
pub const SSM_NORM_REL_TOL_FP32: f64 = 1e-4;
pub const SSM_NORM_REL_TOL_FP16: f64 = 2e-3;
pub const SSM_NORM_REL_TOL_BF16: f64 = 1e-2;
pub const SSM_MAX_ALPHA: f64 = 1.0;

/// Returns `true` iff `layer_idx` is one of the 23 Mamba-2 layers in Nemotron-3.5-Lightning.
pub const fn is_nemotron_mamba2_layer(layer_idx: usize) -> bool {
    let mut i = 0;
    while i < NEMOTRON_MAMBA2_LAYERS.len() {
        if NEMOTRON_MAMBA2_LAYERS[i] == layer_idx {
            return true;
        }
        i += 1;
    }
    false
}

/// Returns `true` iff `layer_idx` is one of the 6 Attention layers in Nemotron-3.5-Lightning.
pub const fn is_nemotron_attn_layer(layer_idx: usize) -> bool {
    let mut i = 0;
    while i < NEMOTRON_ATTN_LAYERS.len() {
        if NEMOTRON_ATTN_LAYERS[i] == layer_idx {
            return true;
        }
        i += 1;
    }
    false
}

// ============================================================================
// 1. Deterministic Batch-Jitter Audit (Batch sizes 1, 4, 8)
// ============================================================================

/// Exhaustive concurrency tiers evaluated for Mamba-2 continuous-batching jitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchConcurrencyTier {
    B1,
    B4,
    B8,
}

impl BatchConcurrencyTier {
    pub const ALL: [Self; 3] = [Self::B1, Self::B4, Self::B8];

    pub const fn batch_size(self) -> usize {
        match self {
            Self::B1 => 1,
            Self::B4 => 4,
            Self::B8 => 8,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::B1 => "batch_1",
            Self::B4 => "batch_4",
            Self::B8 => "batch_8",
        }
    }

    pub fn from_tier_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "b1" | "batch_1" | "1" => Ok(Self::B1),
            "b4" | "batch_4" | "4" => Ok(Self::B4),
            "b8" | "batch_8" | "8" => Ok(Self::B8),
            other => Err(format!(
                "unsupported tier `{other}`: expected one of b1/batch_1, b4/batch_4, b8/batch_8"
            )),
        }
    }

    pub fn from_batch_size(batch_size: usize) -> Result<Self, String> {
        match batch_size {
            1 => Ok(Self::B1),
            4 => Ok(Self::B4),
            8 => Ok(Self::B8),
            other => Err(format!(
                "unsupported batch_size `{other}`: expected one of 1, 4, 8"
            )),
        }
    }
}

/// Machine-checkable fail-closed error codes for batch-jitter auditing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BatchJitterErrorCode {
    SchemaInvalid,
    EmptySamples,
    CapacityExceeded,
    MissingB1Reference,
    DuplicateTaskTier,
    TaskSetMismatch,
    NonFiniteMetric,
    TokenDivergence,
    PassRateDrop,
    LogitMaxAbsExceeded,
}

impl BatchJitterErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SchemaInvalid => "E_JITTER_SCHEMA_INVALID",
            Self::EmptySamples => "E_JITTER_EMPTY_SAMPLES",
            Self::CapacityExceeded => "E_JITTER_CAPACITY_EXCEEDED",
            Self::MissingB1Reference => "E_JITTER_MISSING_B1_REFERENCE",
            Self::DuplicateTaskTier => "E_JITTER_DUPLICATE_TASK_TIER",
            Self::TaskSetMismatch => "E_JITTER_TASK_SET_MISMATCH",
            Self::NonFiniteMetric => "E_JITTER_NON_FINITE_METRIC",
            Self::TokenDivergence => "E_JITTER_TOKEN_DIVERGENCE",
            Self::PassRateDrop => "E_JITTER_PASS_RATE_DROP",
            Self::LogitMaxAbsExceeded => "E_JITTER_LOGIT_MAX_ABS_EXCEEDED",
        }
    }
}

/// Exhaustive verdict for batch-jitter audit gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchJitterVerdict {
    PassDeterministic,
    FailBatchJitterDivergence,
    InvalidInput,
}

impl BatchJitterVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PassDeterministic => "PASS_DETERMINISTIC",
            Self::FailBatchJitterDivergence => "FAIL_BATCH_JITTER_DIVERGENCE",
            Self::InvalidInput => "INVALID_INPUT",
        }
    }

    pub const fn is_pass(self) -> bool {
        match self {
            Self::PassDeterministic => true,
            Self::FailBatchJitterDivergence | Self::InvalidInput => false,
        }
    }
}

/// Configurable numeric thresholds governing the batch-jitter gate.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchJitterGatePolicy {
    pub max_token_divergence_rate: f64,
    pub max_pass_rate_drop: f64,
    pub max_abs_logit_diff: f64,
    pub require_all_tiers: bool,
}

impl Default for BatchJitterGatePolicy {
    fn default() -> Self {
        Self {
            max_token_divergence_rate: DEFAULT_MAX_TOKEN_DIVERGENCE_RATE,
            max_pass_rate_drop: DEFAULT_MAX_PASS_RATE_DROP,
            max_abs_logit_diff: DEFAULT_MAX_ABS_LOGIT_DIFF,
            require_all_tiers: true,
        }
    }
}

/// Single task execution observed at a given batch concurrency tier.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchObservation {
    pub task_id: String,
    pub tier: BatchConcurrencyTier,
    pub output_sha256: String,
    pub passed: bool,
    pub max_abs_logit_diff_vs_b1: f64,
    pub first_divergent_token_idx: Option<usize>,
}

/// Complete batch-jitter audit request payload.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchJitterAuditInput {
    pub run_id: String,
    pub model_digest: String,
    pub mamba_backend: String,
    pub mamba_ssm_cache_dtype: String,
    pub policy: BatchJitterGatePolicy,
    pub observations: Vec<BatchObservation>,
}

/// Per-tier summary comparing a batch concurrency tier against `B1` reference.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchTierSummary {
    pub tier: BatchConcurrencyTier,
    pub total_tasks: usize,
    pub passed_tasks: usize,
    pub pass_rate: f64,
    pub pass_rate_delta_vs_b1: f64,
    pub exact_match_vs_b1: usize,
    pub divergent_tasks: usize,
    pub divergence_rate: f64,
    pub b1_pass_tier_fail_regressions: usize,
    pub b1_fail_tier_pass_flips: usize,
    pub max_abs_logit_diff: f64,
    pub mean_abs_logit_diff: f64,
    pub tier_passed_gate: bool,
    pub tier_error_codes: Vec<BatchJitterErrorCode>,
}

/// Deterministic batch-jitter audit output receipt.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchJitterAuditReport {
    pub run_id: String,
    pub model_digest: String,
    pub mamba_backend: String,
    pub mamba_ssm_cache_dtype: String,
    pub verdict: BatchJitterVerdict,
    pub recommended_max_concurrency: BatchConcurrencyTier,
    pub b1_pass_count: usize,
    pub b1_total_tasks: usize,
    pub tiers: Vec<BatchTierSummary>,
    pub error_codes: Vec<BatchJitterErrorCode>,
    pub detail: String,
    pub audit_digest: DigestRef,
}

fn push_unique<T: PartialEq>(vec: &mut Vec<T>, item: T) {
    if !vec.contains(&item) {
        vec.push(item);
    }
}

fn compute_jitter_digest(
    input: &BatchJitterAuditInput,
    verdict: BatchJitterVerdict,
    recommended: BatchConcurrencyTier,
    error_codes: &[BatchJitterErrorCode],
) -> DigestRef {
    let mut s = format!(
        "{}|{}|{}|{}|{}|{}|{}",
        input.run_id,
        input.model_digest,
        input.mamba_backend,
        input.mamba_ssm_cache_dtype,
        verdict.as_str(),
        recommended.batch_size(),
        input.observations.len()
    );
    for code in error_codes {
        s.push('|');
        s.push_str(code.as_str());
    }
    DigestRef::sha256(s.as_bytes())
}

/// Execute the deterministic batch-jitter audit across batch sizes `1, 4, 8`.
pub fn audit_batch_jitter(input: &BatchJitterAuditInput) -> BatchJitterAuditReport {
    let mut errors = Vec::new();
    let policy = &input.policy;

    if !policy.max_token_divergence_rate.is_finite()
        || !policy.max_pass_rate_drop.is_finite()
        || !policy.max_abs_logit_diff.is_finite()
        || policy.max_token_divergence_rate < 0.0
        || policy.max_pass_rate_drop < 0.0
        || policy.max_abs_logit_diff < 0.0
    {
        errors.push(BatchJitterErrorCode::NonFiniteMetric);
        let verdict = BatchJitterVerdict::InvalidInput;
        let recommended = BatchConcurrencyTier::B1;
        return BatchJitterAuditReport {
            run_id: input.run_id.clone(),
            model_digest: input.model_digest.clone(),
            mamba_backend: input.mamba_backend.clone(),
            mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
            verdict,
            recommended_max_concurrency: recommended,
            b1_pass_count: 0,
            b1_total_tasks: 0,
            tiers: Vec::new(),
            audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
            error_codes: errors,
            detail: "policy thresholds must be finite and non-negative".into(),
        };
    }

    if input.observations.is_empty() {
        errors.push(BatchJitterErrorCode::EmptySamples);
        let verdict = BatchJitterVerdict::InvalidInput;
        let recommended = BatchConcurrencyTier::B1;
        return BatchJitterAuditReport {
            run_id: input.run_id.clone(),
            model_digest: input.model_digest.clone(),
            mamba_backend: input.mamba_backend.clone(),
            mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
            verdict,
            recommended_max_concurrency: recommended,
            b1_pass_count: 0,
            b1_total_tasks: 0,
            tiers: Vec::new(),
            audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
            error_codes: errors,
            detail: "batch jitter audit requires at least one observation".into(),
        };
    }

    let max_obs = MAX_JITTER_TASKS.saturating_mul(BatchConcurrencyTier::ALL.len());
    if input.observations.len() > max_obs {
        errors.push(BatchJitterErrorCode::CapacityExceeded);
        let verdict = BatchJitterVerdict::InvalidInput;
        let recommended = BatchConcurrencyTier::B1;
        return BatchJitterAuditReport {
            run_id: input.run_id.clone(),
            model_digest: input.model_digest.clone(),
            mamba_backend: input.mamba_backend.clone(),
            mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
            verdict,
            recommended_max_concurrency: recommended,
            b1_pass_count: 0,
            b1_total_tasks: 0,
            tiers: Vec::new(),
            audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
            error_codes: errors,
            detail: format!("observation count exceeds bound {max_obs}"),
        };
    }

    let mut by_tier: BTreeMap<BatchConcurrencyTier, BTreeMap<String, &BatchObservation>> =
        BTreeMap::new();
    for obs in &input.observations {
        if !obs.max_abs_logit_diff_vs_b1.is_finite() || obs.max_abs_logit_diff_vs_b1 < 0.0 {
            push_unique(&mut errors, BatchJitterErrorCode::NonFiniteMetric);
        }
        let tier_map = by_tier.entry(obs.tier).or_default();
        if tier_map.insert(obs.task_id.clone(), obs).is_some() {
            push_unique(&mut errors, BatchJitterErrorCode::DuplicateTaskTier);
        }
    }

    if !errors.is_empty() {
        let verdict = BatchJitterVerdict::InvalidInput;
        let recommended = BatchConcurrencyTier::B1;
        return BatchJitterAuditReport {
            run_id: input.run_id.clone(),
            model_digest: input.model_digest.clone(),
            mamba_backend: input.mamba_backend.clone(),
            mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
            verdict,
            recommended_max_concurrency: recommended,
            b1_pass_count: 0,
            b1_total_tasks: 0,
            tiers: Vec::new(),
            audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
            error_codes: errors,
            detail: "invalid observation metrics or duplicate (task_id, tier) entries".into(),
        };
    }

    let Some(b1_map) = by_tier.get(&BatchConcurrencyTier::B1) else {
        errors.push(BatchJitterErrorCode::MissingB1Reference);
        let verdict = BatchJitterVerdict::InvalidInput;
        let recommended = BatchConcurrencyTier::B1;
        return BatchJitterAuditReport {
            run_id: input.run_id.clone(),
            model_digest: input.model_digest.clone(),
            mamba_backend: input.mamba_backend.clone(),
            mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
            verdict,
            recommended_max_concurrency: recommended,
            b1_pass_count: 0,
            b1_total_tasks: 0,
            tiers: Vec::new(),
            audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
            error_codes: errors,
            detail: "missing batch_size=1 reference observations".into(),
        };
    };

    if b1_map.is_empty() || b1_map.len() > MAX_JITTER_TASKS {
        errors.push(BatchJitterErrorCode::CapacityExceeded);
        let verdict = BatchJitterVerdict::InvalidInput;
        let recommended = BatchConcurrencyTier::B1;
        return BatchJitterAuditReport {
            run_id: input.run_id.clone(),
            model_digest: input.model_digest.clone(),
            mamba_backend: input.mamba_backend.clone(),
            mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
            verdict,
            recommended_max_concurrency: recommended,
            b1_pass_count: 0,
            b1_total_tasks: 0,
            tiers: Vec::new(),
            audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
            error_codes: errors,
            detail: "B1 task set empty or exceeds MAX_JITTER_TASKS".into(),
        };
    }

    let b1_keys: BTreeSet<&String> = b1_map.keys().collect();
    let b1_total = b1_map.len();
    let b1_pass = b1_map.values().filter(|obs| obs.passed).count();
    let b1_pass_rate = (b1_pass as f64) / (b1_total as f64);

    let mut tier_summaries = Vec::new();
    let mut recommended = BatchConcurrencyTier::B1;

    for tier in BatchConcurrencyTier::ALL {
        let Some(tmap) = by_tier.get(&tier) else {
            if policy.require_all_tiers {
                push_unique(&mut errors, BatchJitterErrorCode::TaskSetMismatch);
            }
            continue;
        };

        let tkeys: BTreeSet<&String> = tmap.keys().collect();
        if tkeys != b1_keys {
            push_unique(&mut errors, BatchJitterErrorCode::TaskSetMismatch);
            let verdict = BatchJitterVerdict::InvalidInput;
            return BatchJitterAuditReport {
                run_id: input.run_id.clone(),
                model_digest: input.model_digest.clone(),
                mamba_backend: input.mamba_backend.clone(),
                mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
                verdict,
                recommended_max_concurrency: BatchConcurrencyTier::B1,
                b1_pass_count: b1_pass,
                b1_total_tasks: b1_total,
                tiers: tier_summaries,
                audit_digest: compute_jitter_digest(
                    input,
                    verdict,
                    BatchConcurrencyTier::B1,
                    &errors,
                ),
                error_codes: errors,
                detail: format!(
                    "task_id set in {} does not match batch_1 reference",
                    tier.as_str()
                ),
            };
        }

        let mut passed = 0usize;
        let mut exact_match = 0usize;
        let mut regressions = 0usize;
        let mut flips = 0usize;
        let mut max_logit = 0.0_f64;
        let mut sum_logit = 0.0_f64;

        for (task_id, b1_obs) in b1_map {
            if let Some(obs) = tmap.get(task_id) {
                if obs.passed {
                    passed += 1;
                }
                if obs.output_sha256 == b1_obs.output_sha256
                    && obs.first_divergent_token_idx.is_none()
                {
                    exact_match += 1;
                }
                if b1_obs.passed && !obs.passed {
                    regressions += 1;
                } else if !b1_obs.passed && obs.passed {
                    flips += 1;
                }
                if obs.max_abs_logit_diff_vs_b1 > max_logit {
                    max_logit = obs.max_abs_logit_diff_vs_b1;
                }
                sum_logit += obs.max_abs_logit_diff_vs_b1;
            }
        }

        let pass_rate = (passed as f64) / (b1_total as f64);
        let pass_rate_delta = pass_rate - b1_pass_rate;
        let divergent_tasks = b1_total.saturating_sub(exact_match);
        let divergence_rate = (divergent_tasks as f64) / (b1_total as f64);
        let mean_logit = sum_logit / (b1_total as f64);

        let mut tier_errors = Vec::new();
        if tier != BatchConcurrencyTier::B1 {
            if divergence_rate > policy.max_token_divergence_rate {
                push_unique(&mut tier_errors, BatchJitterErrorCode::TokenDivergence);
                push_unique(&mut errors, BatchJitterErrorCode::TokenDivergence);
            }
            if -pass_rate_delta > policy.max_pass_rate_drop {
                push_unique(&mut tier_errors, BatchJitterErrorCode::PassRateDrop);
                push_unique(&mut errors, BatchJitterErrorCode::PassRateDrop);
            }
            if max_logit > policy.max_abs_logit_diff {
                push_unique(&mut tier_errors, BatchJitterErrorCode::LogitMaxAbsExceeded);
                push_unique(&mut errors, BatchJitterErrorCode::LogitMaxAbsExceeded);
            }
        }

        let tier_ok = tier_errors.is_empty();
        if tier_ok && tier > recommended {
            // Only promote recommendation if lower tiers also passed.
            let all_prior_ok = tier_summaries
                .iter()
                .all(|s: &BatchTierSummary| s.tier_passed_gate);
            if all_prior_ok {
                recommended = tier;
            }
        }

        tier_summaries.push(BatchTierSummary {
            tier,
            total_tasks: b1_total,
            passed_tasks: passed,
            pass_rate,
            pass_rate_delta_vs_b1: pass_rate_delta,
            exact_match_vs_b1: exact_match,
            divergent_tasks,
            divergence_rate,
            b1_pass_tier_fail_regressions: regressions,
            b1_fail_tier_pass_flips: flips,
            max_abs_logit_diff: max_logit,
            mean_abs_logit_diff: mean_logit,
            tier_passed_gate: tier_ok,
            tier_error_codes: tier_errors,
        });
    }

    let verdict = if errors.is_empty() {
        BatchJitterVerdict::PassDeterministic
    } else if errors.contains(&BatchJitterErrorCode::TaskSetMismatch) {
        BatchJitterVerdict::InvalidInput
    } else {
        BatchJitterVerdict::FailBatchJitterDivergence
    };

    let detail = match verdict {
        BatchJitterVerdict::PassDeterministic => format!(
            "all evaluated batch tiers cleared determinism gate (recommended_max_concurrency={})",
            recommended.batch_size()
        ),
        BatchJitterVerdict::FailBatchJitterDivergence => format!(
            "batch-jitter gate failed closed; cap serving concurrency at batch_size={}",
            recommended.batch_size()
        ),
        BatchJitterVerdict::InvalidInput => {
            "missing required batch tier (1, 4, 8) or mismatched task population".into()
        }
    };

    BatchJitterAuditReport {
        run_id: input.run_id.clone(),
        model_digest: input.model_digest.clone(),
        mamba_backend: input.mamba_backend.clone(),
        mamba_ssm_cache_dtype: input.mamba_ssm_cache_dtype.clone(),
        verdict,
        recommended_max_concurrency: recommended,
        b1_pass_count: b1_pass,
        b1_total_tasks: b1_total,
        tiers: tier_summaries,
        audit_digest: compute_jitter_digest(input, verdict, recommended, &errors),
        error_codes: errors,
        detail,
    }
}

// ============================================================================
// 2. Delta Hot-Reload Latency Benchmark Contract (< 10s target)
// ============================================================================

/// Exhaustive serving reload modes compared by the hot-reload latency contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReloadMode {
    ColdContainerReload,
    HardlinkShardRestart,
    InProcessDeltaSwap,
}

impl ReloadMode {
    pub const ALL: [Self; 3] = [
        Self::ColdContainerReload,
        Self::HardlinkShardRestart,
        Self::InProcessDeltaSwap,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ColdContainerReload => "cold_container_reload",
            Self::HardlinkShardRestart => "hardlink_shard_restart",
            Self::InProcessDeltaSwap => "in_process_delta_swap",
        }
    }

    pub fn from_str_strict(raw: &str) -> Result<Self, String> {
        match raw {
            "cold_container_reload" => Ok(Self::ColdContainerReload),
            "hardlink_shard_restart" => Ok(Self::HardlinkShardRestart),
            "in_process_delta_swap" => Ok(Self::InProcessDeltaSwap),
            other => Err(format!("unknown reload mode `{other}`")),
        }
    }
}

/// Machine-checkable error codes for delta hot-reload benchmarking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReloadErrorCode {
    EmptyTrials,
    CapacityExceeded,
    MissingColdBaseline,
    MissingDeltaCandidate,
    InvalidTiming,
    ExceedsTargetLatency,
    NoSpeedupOverCold,
    WeightDigestMismatch,
    StaleIncarnation,
    HealthProbeFailed,
}

impl ReloadErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptyTrials => "E_RELOAD_EMPTY_TRIALS",
            Self::CapacityExceeded => "E_RELOAD_CAPACITY_EXCEEDED",
            Self::MissingColdBaseline => "E_RELOAD_MISSING_COLD_BASELINE",
            Self::MissingDeltaCandidate => "E_RELOAD_MISSING_DELTA_CANDIDATE",
            Self::InvalidTiming => "E_RELOAD_INVALID_TIMING",
            Self::ExceedsTargetLatency => "E_RELOAD_EXCEEDS_10S_TARGET",
            Self::NoSpeedupOverCold => "E_RELOAD_NO_SPEEDUP_OVER_COLD",
            Self::WeightDigestMismatch => "E_RELOAD_WEIGHT_DIGEST_MISMATCH",
            Self::StaleIncarnation => "E_RELOAD_STALE_INCARNATION",
            Self::HealthProbeFailed => "E_RELOAD_HEALTH_PROBE_FAILED",
        }
    }
}

/// Exhaustive verdict for the delta hot-reload latency contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReloadVerdict {
    PassUnderTarget,
    FailExceedsTarget,
    FailParityOrCustody,
    InvalidInput,
}

impl ReloadVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PassUnderTarget => "PASS_UNDER_TARGET",
            Self::FailExceedsTarget => "FAIL_EXCEEDS_TARGET",
            Self::FailParityOrCustody => "FAIL_PARITY_OR_CUSTODY",
            Self::InvalidInput => "INVALID_INPUT",
        }
    }

    pub const fn is_pass(self) -> bool {
        match self {
            Self::PassUnderTarget => true,
            Self::FailExceedsTarget | Self::FailParityOrCustody | Self::InvalidInput => false,
        }
    }
}

/// Gate policy for delta hot-reload contract.
#[derive(Debug, Clone, PartialEq)]
pub struct HotReloadGatePolicy {
    pub target_max_p95_ms: f64,
    pub min_speedup_vs_cold: f64,
    pub require_incarnation_bump_on_delta: bool,
}

impl Default for HotReloadGatePolicy {
    fn default() -> Self {
        Self {
            target_max_p95_ms: DEFAULT_HOT_RELOAD_TARGET_MS,
            min_speedup_vs_cold: 2.0,
            require_incarnation_bump_on_delta: true,
        }
    }
}

/// Single measured reload attempt (retains failed/timed-out/OOM attempts!).
#[derive(Debug, Clone, PartialEq)]
pub struct ReloadTrialRecord {
    pub trial_id: String,
    pub mode: ReloadMode,
    pub outcome: OutcomeStatus,
    pub delta_bytes: u64,
    pub edited_shard_count: usize,
    pub total_shard_count: usize,
    pub sync_ms: f64,
    pub apply_ms: f64,
    pub health_probe_ms: f64,
    pub total_wall_ms: f64,
    pub expected_weight_digest: String,
    pub observed_weight_digest: String,
    pub incarnation_changed: bool,
    pub post_swap_probe_ok: bool,
}

/// Complete hot-reload benchmark input payload.
#[derive(Debug, Clone, PartialEq)]
pub struct HotReloadBenchmarkInput {
    pub run_id: String,
    pub policy: HotReloadGatePolicy,
    pub trials: Vec<ReloadTrialRecord>,
}

/// Per-mode latency & failure-retaining summary.
#[derive(Debug, Clone, PartialEq)]
pub struct ReloadModeSummary {
    pub mode: ReloadMode,
    pub planned_trials: usize,
    pub accepted_trials: usize,
    pub failed_trials: usize,
    pub p50_wall_ms: Option<f64>,
    pub p95_wall_ms: Option<f64>,
    pub max_wall_ms: Option<f64>,
    pub mean_wall_ms: Option<f64>,
    pub parity_mismatch_count: usize,
    pub stale_incarnation_count: usize,
}

/// Deterministic delta hot-reload benchmark report.
#[derive(Debug, Clone, PartialEq)]
pub struct HotReloadBenchmarkReport {
    pub run_id: String,
    pub verdict: ReloadVerdict,
    pub target_max_p95_ms: f64,
    pub cold_p50_ms: Option<f64>,
    pub delta_swap_p50_ms: Option<f64>,
    pub delta_swap_p95_ms: Option<f64>,
    pub speedup_vs_cold: Option<f64>,
    pub mode_summaries: Vec<ReloadModeSummary>,
    pub error_codes: Vec<ReloadErrorCode>,
    pub detail: String,
    pub benchmark_digest: DigestRef,
}

fn nearest_rank_percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() as f64) * p).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted.get(clamped).copied()
}

fn compute_reload_digest(
    input: &HotReloadBenchmarkInput,
    verdict: ReloadVerdict,
    error_codes: &[ReloadErrorCode],
) -> DigestRef {
    let mut s = format!(
        "{}|{}|{}|{}",
        input.run_id,
        verdict.as_str(),
        finite_f64(input.policy.target_max_p95_ms),
        input.trials.len()
    );
    for code in error_codes {
        s.push('|');
        s.push_str(code.as_str());
    }
    DigestRef::sha256(s.as_bytes())
}

/// Evaluate delta hot-reload trials against cold baseline and `< 10s` SLA.
pub fn evaluate_hot_reload_benchmark(input: &HotReloadBenchmarkInput) -> HotReloadBenchmarkReport {
    let mut errors = Vec::new();
    let policy = &input.policy;

    if !policy.target_max_p95_ms.is_finite()
        || policy.target_max_p95_ms <= 0.0
        || !policy.min_speedup_vs_cold.is_finite()
        || policy.min_speedup_vs_cold <= 0.0
    {
        errors.push(ReloadErrorCode::InvalidTiming);
        let verdict = ReloadVerdict::InvalidInput;
        return HotReloadBenchmarkReport {
            run_id: input.run_id.clone(),
            verdict,
            target_max_p95_ms: policy.target_max_p95_ms,
            cold_p50_ms: None,
            delta_swap_p50_ms: None,
            delta_swap_p95_ms: None,
            speedup_vs_cold: None,
            mode_summaries: Vec::new(),
            benchmark_digest: compute_reload_digest(input, verdict, &errors),
            error_codes: errors,
            detail: "invalid hot-reload policy thresholds".into(),
        };
    }

    if input.trials.is_empty() {
        errors.push(ReloadErrorCode::EmptyTrials);
        let verdict = ReloadVerdict::InvalidInput;
        return HotReloadBenchmarkReport {
            run_id: input.run_id.clone(),
            verdict,
            target_max_p95_ms: policy.target_max_p95_ms,
            cold_p50_ms: None,
            delta_swap_p50_ms: None,
            delta_swap_p95_ms: None,
            speedup_vs_cold: None,
            mode_summaries: Vec::new(),
            benchmark_digest: compute_reload_digest(input, verdict, &errors),
            error_codes: errors,
            detail: "hot-reload benchmark requires at least one trial".into(),
        };
    }

    if input.trials.len() > MAX_RELOAD_TRIALS {
        errors.push(ReloadErrorCode::CapacityExceeded);
        let verdict = ReloadVerdict::InvalidInput;
        return HotReloadBenchmarkReport {
            run_id: input.run_id.clone(),
            verdict,
            target_max_p95_ms: policy.target_max_p95_ms,
            cold_p50_ms: None,
            delta_swap_p50_ms: None,
            delta_swap_p95_ms: None,
            speedup_vs_cold: None,
            mode_summaries: Vec::new(),
            benchmark_digest: compute_reload_digest(input, verdict, &errors),
            error_codes: errors,
            detail: format!("trial count exceeds bound {MAX_RELOAD_TRIALS}"),
        };
    }

    let mut parity_or_custody_failed = false;

    for t in &input.trials {
        let components_ok = t.sync_ms.is_finite()
            && t.apply_ms.is_finite()
            && t.health_probe_ms.is_finite()
            && t.total_wall_ms.is_finite()
            && t.sync_ms >= 0.0
            && t.apply_ms >= 0.0
            && t.health_probe_ms >= 0.0
            && t.total_wall_ms >= 0.0
            && (t.total_wall_ms + 1e-6) >= (t.sync_ms + t.apply_ms + t.health_probe_ms)
            && t.edited_shard_count <= t.total_shard_count;
        if !components_ok {
            push_unique(&mut errors, ReloadErrorCode::InvalidTiming);
        }
    }

    if errors.contains(&ReloadErrorCode::InvalidTiming) {
        let verdict = ReloadVerdict::InvalidInput;
        return HotReloadBenchmarkReport {
            run_id: input.run_id.clone(),
            verdict,
            target_max_p95_ms: policy.target_max_p95_ms,
            cold_p50_ms: None,
            delta_swap_p50_ms: None,
            delta_swap_p95_ms: None,
            speedup_vs_cold: None,
            mode_summaries: Vec::new(),
            benchmark_digest: compute_reload_digest(input, verdict, &errors),
            error_codes: errors,
            detail: "non-finite, negative, or inconsistent trial timing/shard counts".into(),
        };
    }

    let mut mode_summaries = Vec::new();
    let mut cold_p50_ms = None;
    let mut delta_p50_ms = None;
    let mut delta_p95_ms = None;

    for mode in ReloadMode::ALL {
        let subset: Vec<&ReloadTrialRecord> =
            input.trials.iter().filter(|t| t.mode == mode).collect();
        if subset.is_empty() {
            continue;
        }
        let mut accepted_walls = Vec::new();
        let mut accepted_count = 0usize;
        let mut failed_count = 0usize;
        let mut parity_mismatches = 0usize;
        let mut stale_incarnations = 0usize;

        for t in &subset {
            let digest_ok = !t.expected_weight_digest.is_empty()
                && t.expected_weight_digest == t.observed_weight_digest;
            let inc_ok = if policy.require_incarnation_bump_on_delta && t.delta_bytes > 0 {
                t.incarnation_changed
            } else {
                true
            };
            if t.outcome == OutcomeStatus::Accepted {
                if !digest_ok {
                    parity_mismatches += 1;
                    parity_or_custody_failed = true;
                    push_unique(&mut errors, ReloadErrorCode::WeightDigestMismatch);
                }
                if !inc_ok {
                    stale_incarnations += 1;
                    parity_or_custody_failed = true;
                    push_unique(&mut errors, ReloadErrorCode::StaleIncarnation);
                }
                if !t.post_swap_probe_ok {
                    parity_or_custody_failed = true;
                    push_unique(&mut errors, ReloadErrorCode::HealthProbeFailed);
                }
                if digest_ok && inc_ok && t.post_swap_probe_ok {
                    accepted_count += 1;
                    accepted_walls.push(t.total_wall_ms);
                } else {
                    failed_count += 1;
                }
            } else {
                failed_count += 1;
            }
        }

        accepted_walls.sort_by(|a, b| a.total_cmp(b));
        let p50 = nearest_rank_percentile(&accepted_walls, 0.50);
        let p95 = nearest_rank_percentile(&accepted_walls, 0.95);
        let max_w = accepted_walls.last().copied();
        let mean_w = if accepted_walls.is_empty() {
            None
        } else {
            Some(accepted_walls.iter().sum::<f64>() / (accepted_walls.len() as f64))
        };

        match mode {
            ReloadMode::ColdContainerReload => {
                cold_p50_ms = p50;
            }
            ReloadMode::InProcessDeltaSwap => {
                delta_p50_ms = p50;
                delta_p95_ms = p95;
            }
            ReloadMode::HardlinkShardRestart => {}
        }

        mode_summaries.push(ReloadModeSummary {
            mode,
            planned_trials: subset.len(),
            accepted_trials: accepted_count,
            failed_trials: failed_count,
            p50_wall_ms: p50,
            p95_wall_ms: p95,
            max_wall_ms: max_w,
            mean_wall_ms: mean_w,
            parity_mismatch_count: parity_mismatches,
            stale_incarnation_count: stale_incarnations,
        });
    }

    if cold_p50_ms.is_none() {
        push_unique(&mut errors, ReloadErrorCode::MissingColdBaseline);
    }
    if delta_p95_ms.is_none() {
        push_unique(&mut errors, ReloadErrorCode::MissingDeltaCandidate);
    }

    let speedup_vs_cold = match (cold_p50_ms, delta_p50_ms) {
        (Some(c), Some(d)) if d > 0.0 => Some(c / d),
        _ => None,
    };

    if let Some(p95) = delta_p95_ms {
        if p95 >= policy.target_max_p95_ms {
            push_unique(&mut errors, ReloadErrorCode::ExceedsTargetLatency);
        }
    }
    if let Some(sp) = speedup_vs_cold {
        if sp < policy.min_speedup_vs_cold {
            push_unique(&mut errors, ReloadErrorCode::NoSpeedupOverCold);
        }
    }

    let verdict = if errors.is_empty() {
        ReloadVerdict::PassUnderTarget
    } else if parity_or_custody_failed {
        ReloadVerdict::FailParityOrCustody
    } else if errors.contains(&ReloadErrorCode::MissingColdBaseline)
        || errors.contains(&ReloadErrorCode::MissingDeltaCandidate)
    {
        ReloadVerdict::InvalidInput
    } else {
        ReloadVerdict::FailExceedsTarget
    };

    let detail = match verdict {
        ReloadVerdict::PassUnderTarget => format!(
            "in_process_delta_swap p95={} ms < {} ms target (speedup={}x vs cold)",
            opt_f64(delta_p95_ms),
            finite_f64(policy.target_max_p95_ms),
            opt_f64(speedup_vs_cold),
        ),
        ReloadVerdict::FailExceedsTarget => format!(
            "in_process_delta_swap failed <{} ms SLA or speedup gate",
            finite_f64(policy.target_max_p95_ms)
        ),
        ReloadVerdict::FailParityOrCustody => {
            "weight digest mismatch, stale incarnation, or failed post-swap health probe".into()
        }
        ReloadVerdict::InvalidInput => {
            "missing accepted cold baseline or in_process_delta_swap trials".into()
        }
    };

    HotReloadBenchmarkReport {
        run_id: input.run_id.clone(),
        verdict,
        target_max_p95_ms: policy.target_max_p95_ms,
        cold_p50_ms,
        delta_swap_p50_ms: delta_p50_ms,
        delta_swap_p95_ms: delta_p95_ms,
        speedup_vs_cold,
        mode_summaries,
        benchmark_digest: compute_reload_digest(input, verdict, &errors),
        error_codes: errors,
        detail,
    }
}

// ============================================================================
// 3. Mamba-2 SSM-State Snapshot / Inject Contract (Nemotron-Latent-v1)
// ============================================================================

/// Exhaustive experimental control arms required by `AGENTS.md` latent-telepathy governance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SsmInjectionArm {
    None,
    ActiveTransfer,
    PlaceboNormMatched,
    CounterfactualSwap,
    EqualBandwidthText,
    BlendWithZeros,
}

impl SsmInjectionArm {
    pub const ALL: [Self; 6] = [
        Self::None,
        Self::ActiveTransfer,
        Self::PlaceboNormMatched,
        Self::CounterfactualSwap,
        Self::EqualBandwidthText,
        Self::BlendWithZeros,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ActiveTransfer => "active_transfer",
            Self::PlaceboNormMatched => "placebo_norm_matched",
            Self::CounterfactualSwap => "counterfactual_swap",
            Self::EqualBandwidthText => "equal_bandwidth_text",
            Self::BlendWithZeros => "blend_with_zeros",
        }
    }

    pub fn from_str_strict(raw: &str) -> Result<Self, String> {
        match raw {
            "none" => Ok(Self::None),
            "active_transfer" => Ok(Self::ActiveTransfer),
            "placebo_norm_matched" => Ok(Self::PlaceboNormMatched),
            "counterfactual_swap" => Ok(Self::CounterfactualSwap),
            "equal_bandwidth_text" => Ok(Self::EqualBandwidthText),
            "blend_with_zeros" => Ok(Self::BlendWithZeros),
            other => Err(format!("unknown SSM injection arm `{other}`")),
        }
    }
}

/// Explicit policy governing Mamba-2 causal 1D `conv_state` (`d_conv - 1 = 3` tokens)
/// so Scout's final tokens cannot silently leak outside the recurrent SSM state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum ConvStatePolicy {
    /// Zero/reset Scout's `conv_state` in every arm (only `ssm_state` moves).
    #[default]
    ZeroScoutLeak,
    /// Carry and audit `conv_state` identically across all arms (including placebo and swap).
    MatchedAllArms,
}

impl ConvStatePolicy {
    pub const ALL: [Self; 2] = [Self::ZeroScoutLeak, Self::MatchedAllArms];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZeroScoutLeak => "zero_scout_leak",
            Self::MatchedAllArms => "matched_all_arms",
        }
    }

    pub fn from_str_strict(raw: &str) -> Result<Self, String> {
        match raw {
            "zero_scout_leak" => Ok(Self::ZeroScoutLeak),
            "matched_all_arms" => Ok(Self::MatchedAllArms),
            other => Err(format!("unknown conv_state_policy `{other}`")),
        }
    }
}

/// Explicit temporal point where the incoming Mamba-2 SSM state is injected into the receiver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum SsmInjectionPoint {
    /// Inject at `t = 0` before Patcher prefill; a zero-norm initial receiver state is legal.
    PrePrefillT0,
    /// Convexly blend `(1 - alpha) * S_recv + alpha * S_inc` after receiver prefill.
    #[default]
    PostPrefillBlend,
}

impl SsmInjectionPoint {
    pub const ALL: [Self; 2] = [Self::PrePrefillT0, Self::PostPrefillBlend];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrePrefillT0 => "pre_prefill_t0",
            Self::PostPrefillBlend => "post_prefill_blend",
        }
    }

    pub fn from_str_strict(raw: &str) -> Result<Self, String> {
        match raw {
            "pre_prefill_t0" => Ok(Self::PrePrefillT0),
            "post_prefill_blend" => Ok(Self::PostPrefillBlend),
            other => Err(format!("unknown injection_point `{other}`")),
        }
    }
}

/// Supported Mamba-2 recurrent state storage precisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsmDtype {
    Fp32,
    Fp16,
    Bf16,
}

impl SsmDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp32 => "float32",
            Self::Fp16 => "float16",
            Self::Bf16 => "bfloat16",
        }
    }

    pub const fn bytes_per_element(self) -> usize {
        match self {
            Self::Fp32 => 4,
            Self::Fp16 | Self::Bf16 => 2,
        }
    }

    /// Calibrated post-cast relative L2 norm tolerance for this storage precision.
    pub const fn default_rel_norm_tol(self) -> f64 {
        match self {
            Self::Fp32 => SSM_NORM_REL_TOL_FP32,
            Self::Fp16 => SSM_NORM_REL_TOL_FP16,
            Self::Bf16 => SSM_NORM_REL_TOL_BF16,
        }
    }

    pub fn from_str_strict(raw: &str) -> Result<Self, String> {
        match raw {
            "float32" | "fp32" => Ok(Self::Fp32),
            "float16" | "fp16" => Ok(Self::Fp16),
            "bfloat16" | "bf16" => Ok(Self::Bf16),
            other => Err(format!("unknown SSM dtype `{other}`")),
        }
    }
}

/// Machine-checkable error codes for Mamba-2 SSM-state snapshot/inject validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SsmErrorCode {
    EmptySnapshot,
    CapacityExceeded,
    NonMambaLayer,
    DuplicateLayer,
    ShapeMismatch,
    NonFiniteValue,
    ZeroNormState,
    NormMismatch,
    CounterfactualFixedPoint,
    CounterfactualNotPermutation,
    CounterfactualFamilyMismatch,
    LayerSetMismatch,
    ExcessiveInjectionGain,
    InvalidDigest,
    WireBudgetExceeded,
}

impl SsmErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmptySnapshot => "E_SSM_EMPTY_SNAPSHOT",
            Self::CapacityExceeded => "E_SSM_CAPACITY_EXCEEDED",
            Self::NonMambaLayer => "E_SSM_NON_MAMBA_LAYER",
            Self::DuplicateLayer => "E_SSM_DUPLICATE_LAYER",
            Self::ShapeMismatch => "E_SSM_SHAPE_MISMATCH",
            Self::NonFiniteValue => "E_SSM_NON_FINITE_VALUE",
            Self::ZeroNormState => "E_SSM_ZERO_NORM_STATE",
            Self::NormMismatch => "E_SSM_NORM_MISMATCH",
            Self::CounterfactualFixedPoint => "E_SSM_COUNTERFACTUAL_FIXED_POINT",
            Self::CounterfactualNotPermutation => "E_SSM_COUNTERFACTUAL_NOT_PERMUTATION",
            Self::CounterfactualFamilyMismatch => "E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH",
            Self::LayerSetMismatch => "E_SSM_LAYER_SET_MISMATCH",
            Self::ExcessiveInjectionGain => "E_SSM_EXCESSIVE_INJECTION_GAIN",
            Self::InvalidDigest => "E_SSM_INVALID_DIGEST",
            Self::WireBudgetExceeded => "E_SSM_WIRE_BUDGET_EXCEEDED",
        }
    }
}

/// Exhaustive contract verdict for Mamba-2 SSM state transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsmContractVerdict {
    Valid,
    Rejected,
}

impl SsmContractVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Valid => "VALID",
            Self::Rejected => "REJECTED",
        }
    }

    pub const fn is_valid(self) -> bool {
        match self {
            Self::Valid => true,
            Self::Rejected => false,
        }
    }
}

/// Validate a strict 64-lowercase-hex non-placeholder SHA-256 digest string.
///
/// Rejects malformed strings, placeholder labels (e.g. `"sha256:unspecified"` or
/// `"sha256:nemotron-3.5-lightning-30b-a3b-bf16"`), and degenerate all-same-char hex
/// strings such as `"0000...0000"` or `"ffff...ffff"`.
pub fn is_valid_strict_sha256_digest(raw: &str, allow_sha256_prefix: bool) -> bool {
    let hex = if allow_sha256_prefix {
        raw.strip_prefix("sha256:").unwrap_or(raw)
    } else {
        raw
    };
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return false;
    }
    let Some(&first) = bytes.first() else {
        return false;
    };
    let mut all_same = true;
    for &b in bytes {
        if !matches!(b, b'0'..=b'9' | b'a'..=b'f') {
            return false;
        }
        if b != first {
            all_same = false;
        }
    }
    !all_same
}

/// Relative L2 norm error `|actual - target| / max(|target|, SSM_NORM_EPS)`.
pub fn relative_l2_err(actual: f64, target: f64) -> f64 {
    (actual - target).abs() / target.abs().max(SSM_NORM_EPS)
}

/// Deterministically derive a per-task placebo shuffle seed from `(base_seed, episode_id)`
/// so distinct episodes never share an identical permutation even under a shared base seed.
pub fn derive_task_placebo_seed(base_seed: u64, episode_id: &str) -> u64 {
    let digest = sha256_hex(format!("nemotron-placebo-seed:{base_seed}:{episode_id}").as_bytes());
    digest
        .get(..16)
        .and_then(|prefix| u64::from_str_radix(prefix, 16).ok())
        .unwrap_or(base_seed ^ 0x517C_C1B7_2722_0A95)
}

/// Single Mamba-2 layer recurrent state tensor `(num_heads, head_dim, state_dim)`.
///
/// Supports both:
/// - **Dense inline mode** (`!values.is_empty()`, bounded by `MAX_SSM_LAYER_ELEMENTS`), and
/// - **Full-scale summary mode** (`values.is_empty()` + `per_head_l2_norms` + 64-hex
///   `raw_tensor_sha256`), enabling validation of live Nemotron-3.5 `(64, 64, 128)` /
///   `(128, 64, 128)` tensors without blowing JSON limits.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2LayerStateSpec {
    pub layer_idx: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub state_dim: usize,
    pub dtype: SsmDtype,
    pub values: Vec<f64>,
    pub per_head_l2_norms: Option<Vec<f64>>,
    pub raw_tensor_sha256: Option<String>,
}

impl Mamba2LayerStateSpec {
    pub fn expected_elements(&self) -> Option<usize> {
        self.num_heads
            .checked_mul(self.head_dim)?
            .checked_mul(self.state_dim)
    }

    pub fn elements_per_head(&self) -> Option<usize> {
        self.head_dim.checked_mul(self.state_dim)
    }

    pub fn is_summary_mode(&self) -> bool {
        self.values.is_empty() && self.per_head_l2_norms.is_some()
    }

    pub fn wire_bytes(&self) -> usize {
        self.expected_elements()
            .unwrap_or(self.values.len())
            .saturating_mul(self.dtype.bytes_per_element())
    }

    /// Compute or return validated per-head L2 norms (length == `num_heads`).
    pub fn head_l2_norms(&self) -> Result<Vec<f64>, SsmErrorCode> {
        if self.num_heads == 0 || self.num_heads > MAX_SSM_HEADS {
            return Err(if self.num_heads == 0 {
                SsmErrorCode::ShapeMismatch
            } else {
                SsmErrorCode::CapacityExceeded
            });
        }
        if !self.values.is_empty() {
            let Some(head_elems) = self.elements_per_head() else {
                return Err(SsmErrorCode::CapacityExceeded);
            };
            let Some(expected) = self.expected_elements() else {
                return Err(SsmErrorCode::CapacityExceeded);
            };
            if head_elems == 0 || self.values.len() != expected {
                return Err(SsmErrorCode::ShapeMismatch);
            }
            let mut out = Vec::with_capacity(self.num_heads);
            for h in 0..self.num_heads {
                let start = h.saturating_mul(head_elems);
                let end = start.saturating_add(head_elems);
                let Some(slice) = self.values.get(start..end) else {
                    return Err(SsmErrorCode::ShapeMismatch);
                };
                out.push(l2_norm_f64(slice)?);
            }
            Ok(out)
        } else if let Some(norms) = &self.per_head_l2_norms {
            if norms.len() != self.num_heads {
                return Err(SsmErrorCode::ShapeMismatch);
            }
            for &n in norms {
                if !n.is_finite() || n < 0.0 {
                    return Err(SsmErrorCode::NonFiniteValue);
                }
            }
            Ok(norms.clone())
        } else {
            Err(SsmErrorCode::ShapeMismatch)
        }
    }

    /// Compute full-layer L2 norm from dense `values` or `per_head_l2_norms`.
    pub fn layer_l2_norm(&self) -> Result<f64, SsmErrorCode> {
        if !self.values.is_empty() {
            l2_norm_f64(&self.values)
        } else {
            let head_norms = self.head_l2_norms()?;
            l2_norm_f64(&head_norms)
        }
    }
}

/// Snapshot of one or more Nemotron-3.5-Lightning Mamba-2 recurrent states.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2StateSnapshot {
    pub snapshot_id: String,
    pub episode_id: String,
    pub family_id: Option<String>,
    pub model_digest: String,
    pub filler_tokens: usize,
    pub filler_corpus_sha256: Option<String>,
    pub raw_tensor_sha256: Option<String>,
    pub conv_state_sha256: Option<String>,
    pub layers: Vec<Mamba2LayerStateSpec>,
}

/// Options controlling fail-closed validation of a [`Mamba2StateSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SnapshotValidationOptions {
    /// Permit zero-norm layers (legal ONLY for receiver snapshots at `SsmInjectionPoint::PrePrefillT0`).
    pub allow_zero_norm: bool,
    /// Require strict 64-hex non-placeholder `model_digest` (and `filler_corpus_sha256` when `filler_tokens > 0`).
    pub strict_digest: bool,
}

/// Request to validate & apply a sender->receiver Mamba-2 SSM-state injection.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmInjectionRequest {
    pub request_id: String,
    pub arm: SsmInjectionArm,
    pub alpha: f64,
    pub placebo_seed: u64,
    pub target_norm_override: Option<f64>,
    pub norm_rel_tol_override: Option<f64>,
    pub conv_state_policy: ConvStatePolicy,
    pub injection_point: SsmInjectionPoint,
    pub max_wire_bytes: Option<usize>,
    pub wire_bytes_override: Option<usize>,
    pub strict_digest: bool,
    pub require_same_family_counterfactual: bool,
    pub sender_snapshot: Mamba2StateSnapshot,
    pub receiver_snapshot: Mamba2StateSnapshot,
    pub injected_snapshot: Option<Mamba2StateSnapshot>,
}

/// Per-layer quantitative metrics emitted after validating/injecting a Mamba-2 state.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmLayerInjectionMetrics {
    pub layer_idx: usize,
    pub element_count: usize,
    pub wire_bytes: usize,
    pub sender_l2_norm: f64,
    pub injected_l2_norm: f64,
    pub receiver_pre_l2_norm: f64,
    pub receiver_post_l2_norm: f64,
    pub norm_match_abs_err: f64,
    pub norm_match_rel_err: f64,
    pub max_head_norm_match_rel_err: f64,
    pub sender_vs_injected_cosine: f64,
    pub raw_tensor_sha256: Option<String>,
    pub injected_state_digest: DigestRef,
}

/// Tamper-evident receipt from Mamba-2 SSM-state snapshot/inject validation.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmInjectionReceipt {
    pub request_id: String,
    pub arm: SsmInjectionArm,
    pub alpha: f64,
    pub conv_state_policy: ConvStatePolicy,
    pub injection_point: SsmInjectionPoint,
    pub filler_tokens: usize,
    pub filler_corpus_sha256: Option<String>,
    pub raw_tensor_sha256: Option<String>,
    pub verdict: SsmContractVerdict,
    pub total_wire_bytes: usize,
    pub max_wire_bytes: Option<usize>,
    pub max_norm_match_abs_err: f64,
    pub max_norm_match_rel_err: f64,
    pub max_head_norm_match_rel_err: f64,
    pub mean_sender_vs_injected_cosine: f64,
    pub layer_metrics: Vec<SsmLayerInjectionMetrics>,
    pub error_codes: Vec<SsmErrorCode>,
    pub detail: String,
    pub receipt_digest: DigestRef,
}

pub fn l2_norm_f64(values: &[f64]) -> Result<f64, SsmErrorCode> {
    let mut sum_sq = 0.0_f64;
    for &v in values {
        if !v.is_finite() {
            return Err(SsmErrorCode::NonFiniteValue);
        }
        sum_sq += v * v;
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() {
        return Err(SsmErrorCode::NonFiniteValue);
    }
    Ok(norm)
}

pub fn cosine_f64(a: &[f64], b: &[f64]) -> Result<f64, SsmErrorCode> {
    if a.len() != b.len() {
        return Err(SsmErrorCode::ShapeMismatch);
    }
    let na = l2_norm_f64(a)?;
    let nb = l2_norm_f64(b)?;
    if na <= SSM_NORM_EPS || nb <= SSM_NORM_EPS {
        return Ok(0.0);
    }
    let mut dot = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
    }
    Ok((dot / (na * nb)).clamp(-1.0, 1.0))
}

fn layer_values_digest(layer_idx: usize, dtype: SsmDtype, values: &[f64]) -> DigestRef {
    let mut buf = format!(
        "layer={layer_idx}|dtype={}|n={}",
        dtype.as_str(),
        values.len()
    );
    for &v in values {
        buf.push('|');
        buf.push_str(&finite_f64(v));
    }
    DigestRef::sha256(buf.as_bytes())
}

fn layer_summary_digest(
    layer_idx: usize,
    dtype: SsmDtype,
    element_count: usize,
    head_norms: &[f64],
    raw_sha: Option<&str>,
) -> DigestRef {
    let mut buf = format!(
        "summary|layer={layer_idx}|dtype={}|n={element_count}|raw={}",
        dtype.as_str(),
        raw_sha.unwrap_or("")
    );
    for &hn in head_norms {
        buf.push('|');
        buf.push_str(&finite_f64(hn));
    }
    DigestRef::sha256(buf.as_bytes())
}

fn resolve_snapshot_raw_sha256(snapshot: &Mamba2StateSnapshot) -> Option<String> {
    if let Some(sha) = &snapshot.raw_tensor_sha256 {
        return Some(sha.clone());
    }
    if snapshot.layers.is_empty() {
        return None;
    }
    let mut sorted: Vec<(usize, &str)> = Vec::with_capacity(snapshot.layers.len());
    for layer in &snapshot.layers {
        let sha = layer.raw_tensor_sha256.as_deref()?;
        sorted.push((layer.layer_idx, sha));
    }
    sorted.sort_by_key(|(idx, _)| *idx);
    let mut buf = String::from("composite-raw-tensor-sha256");
    for (idx, sha) in sorted {
        buf.push('|');
        let _ = write!(buf, "{idx}:{sha}");
    }
    Some(sha256_hex(buf.as_bytes()))
}

/// Validate a snapshot with explicit zero-norm and strict-digest options.
pub fn validate_ssm_snapshot_with_options(
    snapshot: &Mamba2StateSnapshot,
    opts: SnapshotValidationOptions,
) -> Result<(), Vec<SsmErrorCode>> {
    let mut errors = Vec::new();
    if opts.strict_digest && !is_valid_strict_sha256_digest(&snapshot.model_digest, true) {
        push_unique(&mut errors, SsmErrorCode::InvalidDigest);
    }
    if let Some(sha) = &snapshot.filler_corpus_sha256 {
        if !is_valid_strict_sha256_digest(sha, false) {
            push_unique(&mut errors, SsmErrorCode::InvalidDigest);
        }
    } else if opts.strict_digest && snapshot.filler_tokens > 0 {
        push_unique(&mut errors, SsmErrorCode::InvalidDigest);
    }
    if let Some(sha) = &snapshot.raw_tensor_sha256 {
        if !is_valid_strict_sha256_digest(sha, false) {
            push_unique(&mut errors, SsmErrorCode::InvalidDigest);
        }
    }
    if let Some(sha) = &snapshot.conv_state_sha256 {
        if !is_valid_strict_sha256_digest(sha, false) {
            push_unique(&mut errors, SsmErrorCode::InvalidDigest);
        }
    }

    if snapshot.layers.is_empty() {
        push_unique(&mut errors, SsmErrorCode::EmptySnapshot);
        return Err(errors);
    }
    if snapshot.layers.len() > MAX_SSM_LAYERS {
        push_unique(&mut errors, SsmErrorCode::CapacityExceeded);
    }

    let mut seen = BTreeSet::new();
    for layer in &snapshot.layers {
        if !is_nemotron_mamba2_layer(layer.layer_idx) {
            push_unique(&mut errors, SsmErrorCode::NonMambaLayer);
        }
        if !seen.insert(layer.layer_idx) {
            push_unique(&mut errors, SsmErrorCode::DuplicateLayer);
        }
        if let Some(sha) = &layer.raw_tensor_sha256 {
            if !is_valid_strict_sha256_digest(sha, false) {
                push_unique(&mut errors, SsmErrorCode::InvalidDigest);
            }
        }
        if layer.num_heads == 0 {
            push_unique(&mut errors, SsmErrorCode::ShapeMismatch);
        } else if layer.num_heads > MAX_SSM_HEADS {
            push_unique(&mut errors, SsmErrorCode::CapacityExceeded);
        }

        let expected = layer.expected_elements();
        if !layer.values.is_empty() {
            // Dense inline tensor mode.
            match expected {
                None => push_unique(&mut errors, SsmErrorCode::CapacityExceeded),
                Some(0) => push_unique(&mut errors, SsmErrorCode::ShapeMismatch),
                Some(n) if n > MAX_SSM_LAYER_ELEMENTS => {
                    push_unique(&mut errors, SsmErrorCode::CapacityExceeded);
                }
                Some(n) if n != layer.values.len() => {
                    push_unique(&mut errors, SsmErrorCode::ShapeMismatch);
                }
                Some(_) => {}
            }
            match l2_norm_f64(&layer.values) {
                Err(code) => push_unique(&mut errors, code),
                Ok(norm) if !opts.allow_zero_norm && norm <= SSM_NORM_EPS => {
                    push_unique(&mut errors, SsmErrorCode::ZeroNormState);
                }
                Ok(_) => {}
            }
            // If per_head_l2_norms was ALSO supplied alongside dense values, verify consistency.
            if let Some(reported) = &layer.per_head_l2_norms {
                match layer.head_l2_norms() {
                    Err(code) => push_unique(&mut errors, code),
                    Ok(computed) => {
                        if reported.len() != computed.len() {
                            push_unique(&mut errors, SsmErrorCode::ShapeMismatch);
                        } else {
                            let tol = layer.dtype.default_rel_norm_tol();
                            for (&rep_n, &comp_n) in reported.iter().zip(computed.iter()) {
                                if !rep_n.is_finite() || rep_n < 0.0 {
                                    push_unique(&mut errors, SsmErrorCode::NonFiniteValue);
                                } else if relative_l2_err(rep_n, comp_n) > tol {
                                    push_unique(&mut errors, SsmErrorCode::NormMismatch);
                                }
                            }
                        }
                    }
                }
            }
        } else if layer.per_head_l2_norms.is_some() {
            // Full-scale summary mode (supports live Nemotron-3.5 `(64,64,128)` / `(128,64,128)`).
            match expected {
                None => push_unique(&mut errors, SsmErrorCode::CapacityExceeded),
                Some(0) => push_unique(&mut errors, SsmErrorCode::ShapeMismatch),
                Some(n) if n > MAX_SSM_SUMMARY_LAYER_ELEMENTS => {
                    push_unique(&mut errors, SsmErrorCode::CapacityExceeded);
                }
                Some(_) => {}
            }
            if layer.raw_tensor_sha256.is_none() && snapshot.raw_tensor_sha256.is_none() {
                push_unique(&mut errors, SsmErrorCode::InvalidDigest);
            }
            match layer.layer_l2_norm() {
                Err(code) => push_unique(&mut errors, code),
                Ok(norm) if !opts.allow_zero_norm && norm <= SSM_NORM_EPS => {
                    push_unique(&mut errors, SsmErrorCode::ZeroNormState);
                }
                Ok(_) => {}
            }
        } else {
            // Neither dense values nor per-head summary provided.
            push_unique(&mut errors, SsmErrorCode::ShapeMismatch);
        }
    }

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Validate that a snapshot targets only Nemotron-3.5-Lightning Mamba-2 layers with finite,
/// non-zero-norm, properly shaped tensors within hard capacity bounds.
pub fn validate_ssm_snapshot(snapshot: &Mamba2StateSnapshot) -> Result<(), Vec<SsmErrorCode>> {
    validate_ssm_snapshot_with_options(
        snapshot,
        SnapshotValidationOptions {
            allow_zero_norm: false,
            strict_digest: false,
        },
    )
}

/// Rescale a layer proportionally to match `target_l2_norm` (preserving relative per-head
/// proportions) and verify relative L2 norm tolerance.
pub fn norm_match_layer(
    layer: &Mamba2LayerStateSpec,
    target_l2_norm: f64,
) -> Result<Mamba2LayerStateSpec, SsmErrorCode> {
    if !target_l2_norm.is_finite() || target_l2_norm <= 0.0 {
        return Err(SsmErrorCode::NormMismatch);
    }
    let norm = layer.layer_l2_norm()?;
    if norm <= SSM_NORM_EPS {
        return Err(SsmErrorCode::ZeroNormState);
    }
    let scale = target_l2_norm / norm;
    let rel_tol = layer.dtype.default_rel_norm_tol();

    if !layer.values.is_empty() {
        let scaled: Vec<f64> = layer.values.iter().map(|&v| v * scale).collect();
        let new_norm = l2_norm_f64(&scaled)?;
        if relative_l2_err(new_norm, target_l2_norm) > rel_tol {
            return Err(SsmErrorCode::NormMismatch);
        }
        let scaled_head_norms = layer
            .per_head_l2_norms
            .as_ref()
            .map(|norms| norms.iter().map(|&n| n * scale).collect());
        Ok(Mamba2LayerStateSpec {
            layer_idx: layer.layer_idx,
            num_heads: layer.num_heads,
            head_dim: layer.head_dim,
            state_dim: layer.state_dim,
            dtype: layer.dtype,
            values: scaled,
            per_head_l2_norms: scaled_head_norms,
            raw_tensor_sha256: if (scale - 1.0).abs() <= SSM_NORM_EPS {
                layer.raw_tensor_sha256.clone()
            } else {
                None
            },
        })
    } else if let Some(head_norms) = &layer.per_head_l2_norms {
        let scaled_head_norms: Vec<f64> = head_norms.iter().map(|&n| n * scale).collect();
        let new_norm = l2_norm_f64(&scaled_head_norms)?;
        if relative_l2_err(new_norm, target_l2_norm) > rel_tol {
            return Err(SsmErrorCode::NormMismatch);
        }
        Ok(Mamba2LayerStateSpec {
            layer_idx: layer.layer_idx,
            num_heads: layer.num_heads,
            head_dim: layer.head_dim,
            state_dim: layer.state_dim,
            dtype: layer.dtype,
            values: Vec::new(),
            per_head_l2_norms: Some(scaled_head_norms),
            raw_tensor_sha256: layer.raw_tensor_sha256.clone(),
        })
    } else {
        Err(SsmErrorCode::ShapeMismatch)
    }
}

/// Construct a deterministic, **per-head `(h)` norm-preserving** placebo control by applying
/// a per-task seeded SplitMix64 within-head Fisher-Yates permutation + balanced sign-flip.
///
/// Shuffling strictly within each Mamba-2 head `(h)` breaks semantic alignment while
/// preserving every head's decay-timescale L2 norm `‖S_p[h]‖_2 == ‖S_a[h]‖_2` as well as
/// the full layer L2 norm.
pub fn placebo_shuffle_snapshot(
    snapshot: &Mamba2StateSnapshot,
    seed: u64,
) -> Result<Mamba2StateSnapshot, Vec<SsmErrorCode>> {
    validate_ssm_snapshot(snapshot)?;
    let task_seed = derive_task_placebo_seed(seed, &snapshot.episode_id);
    let mut rng = SplitMix64::new(task_seed);
    let mut shuffled_layers = Vec::with_capacity(snapshot.layers.len());

    for layer in &snapshot.layers {
        if !layer.values.is_empty() {
            let Some(head_elems) = layer.elements_per_head() else {
                return Err(vec![SsmErrorCode::CapacityExceeded]);
            };
            let mut vals = layer.values.clone();
            let mut preserved_head_norms = Vec::with_capacity(layer.num_heads);

            for h in 0..layer.num_heads {
                let start = h.saturating_mul(head_elems);
                let end = start.saturating_add(head_elems);
                let Some(head_slice) = vals.get_mut(start..end) else {
                    return Err(vec![SsmErrorCode::ShapeMismatch]);
                };
                let orig_head_norm = l2_norm_f64(head_slice).map_err(|e| vec![e])?;
                let n = head_slice.len();
                if n > 1 {
                    for i in (1..n).rev() {
                        let j = (rng.next_u64() as usize) % (i + 1);
                        head_slice.swap(i, j);
                    }
                }
                for (idx, v) in head_slice.iter_mut().enumerate() {
                    let bit = (rng.next_u64() ^ (idx as u64)) & 1;
                    if bit == 1 {
                        *v = -*v;
                    }
                }
                if orig_head_norm > SSM_NORM_EPS {
                    let new_head_norm = l2_norm_f64(head_slice).map_err(|e| vec![e])?;
                    if new_head_norm <= SSM_NORM_EPS {
                        return Err(vec![SsmErrorCode::NormMismatch]);
                    }
                    let scale = orig_head_norm / new_head_norm;
                    for v in head_slice.iter_mut() {
                        *v *= scale;
                    }
                    let final_head_norm = l2_norm_f64(head_slice).map_err(|e| vec![e])?;
                    if relative_l2_err(final_head_norm, orig_head_norm) > SSM_NORM_MATCH_TOL {
                        return Err(vec![SsmErrorCode::NormMismatch]);
                    }
                    preserved_head_norms.push(final_head_norm);
                } else {
                    preserved_head_norms.push(0.0);
                }
            }

            shuffled_layers.push(Mamba2LayerStateSpec {
                layer_idx: layer.layer_idx,
                num_heads: layer.num_heads,
                head_dim: layer.head_dim,
                state_dim: layer.state_dim,
                dtype: layer.dtype,
                values: vals,
                per_head_l2_norms: if layer.per_head_l2_norms.is_some() {
                    Some(preserved_head_norms)
                } else {
                    None
                },
                raw_tensor_sha256: None,
            });
        } else {
            // Summary mode: per-head L2 norms are invariant under within-head permutation+sign-flip.
            shuffled_layers.push(layer.clone());
        }
    }

    Ok(Mamba2StateSnapshot {
        snapshot_id: format!("{}-placebo-s{seed}", snapshot.snapshot_id),
        episode_id: snapshot.episode_id.clone(),
        family_id: snapshot.family_id.clone(),
        model_digest: snapshot.model_digest.clone(),
        filler_tokens: snapshot.filler_tokens,
        filler_corpus_sha256: snapshot.filler_corpus_sha256.clone(),
        raw_tensor_sha256: None,
        conv_state_sha256: snapshot.conv_state_sha256.clone(),
        layers: shuffled_layers,
    })
}

/// Validate a batch counterfactual swap schedule is BOTH fixed-point-free (`orig[k] != swapped[k]`)
/// AND an exact multiset bijection/permutation of `orig_episode_ids`.
pub fn validate_counterfactual_derangement(
    orig_episode_ids: &[String],
    swapped_episode_ids: &[String],
) -> Result<(), SsmErrorCode> {
    if orig_episode_ids.is_empty() || orig_episode_ids.len() != swapped_episode_ids.len() {
        return Err(SsmErrorCode::ShapeMismatch);
    }
    for (orig, swapped) in orig_episode_ids.iter().zip(swapped_episode_ids.iter()) {
        if orig == swapped {
            return Err(SsmErrorCode::CounterfactualFixedPoint);
        }
    }
    let mut orig_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for id in orig_episode_ids {
        *orig_counts.entry(id.as_str()).or_insert(0) += 1;
    }
    let mut swapped_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for id in swapped_episode_ids {
        *swapped_counts.entry(id.as_str()).or_insert(0) += 1;
    }
    if orig_counts != swapped_counts {
        return Err(SsmErrorCode::CounterfactualNotPermutation);
    }
    Ok(())
}

/// Validate a counterfactual derangement with optional within-family stratification.
///
/// When `orig_family_ids` and `swapped_family_ids` are supplied, enforces:
/// 1. Fixed-point-free (`orig_episode[k] != swapped_episode[k]`),
/// 2. Exact episode multiset bijection (`E_SSM_COUNTERFACTUAL_NOT_PERMUTATION`),
/// 3. Pairwise same-family stratification (`orig_family[k] == swapped_family[k]`,
///    else `E_SSM_COUNTERFACTUAL_FAMILY_MISMATCH`),
/// 4. Exact `(episode_id, family_id)` pair multiset bijection so swapped episodes cannot
///    spoof family membership.
pub fn validate_stratified_counterfactual_derangement(
    orig_episode_ids: &[String],
    swapped_episode_ids: &[String],
    orig_family_ids: Option<&[String]>,
    swapped_family_ids: Option<&[String]>,
) -> Result<(), SsmErrorCode> {
    validate_counterfactual_derangement(orig_episode_ids, swapped_episode_ids)?;
    match (orig_family_ids, swapped_family_ids) {
        (None, None) => Ok(()),
        (Some(_), None) | (None, Some(_)) => Err(SsmErrorCode::ShapeMismatch),
        (Some(orig_fams), Some(swapped_fams)) => {
            if orig_fams.len() != orig_episode_ids.len()
                || swapped_fams.len() != swapped_episode_ids.len()
            {
                return Err(SsmErrorCode::ShapeMismatch);
            }
            for (of, sf) in orig_fams.iter().zip(swapped_fams.iter()) {
                if of.is_empty() || sf.is_empty() || of != sf {
                    return Err(SsmErrorCode::CounterfactualFamilyMismatch);
                }
            }
            let mut orig_pairs: BTreeMap<(&str, &str), usize> = BTreeMap::new();
            for (ep, fam) in orig_episode_ids.iter().zip(orig_fams.iter()) {
                *orig_pairs.entry((ep.as_str(), fam.as_str())).or_insert(0) += 1;
            }
            let mut swapped_pairs: BTreeMap<(&str, &str), usize> = BTreeMap::new();
            for (ep, fam) in swapped_episode_ids.iter().zip(swapped_fams.iter()) {
                *swapped_pairs
                    .entry((ep.as_str(), fam.as_str()))
                    .or_insert(0) += 1;
            }
            if orig_pairs != swapped_pairs {
                return Err(SsmErrorCode::CounterfactualNotPermutation);
            }
            Ok(())
        }
    }
}

fn compute_ssm_receipt_digest(
    req: &SsmInjectionRequest,
    verdict: SsmContractVerdict,
    error_codes: &[SsmErrorCode],
    total_wire_bytes: usize,
    raw_tensor_sha256: Option<&str>,
) -> DigestRef {
    let mut s = format!(
        "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}",
        req.request_id,
        req.arm.as_str(),
        finite_f64(req.alpha),
        req.conv_state_policy.as_str(),
        req.injection_point.as_str(),
        req.receiver_snapshot.filler_tokens,
        req.receiver_snapshot
            .filler_corpus_sha256
            .as_deref()
            .unwrap_or(""),
        req.sender_snapshot.episode_id,
        req.receiver_snapshot.episode_id,
        req.sender_snapshot.family_id.as_deref().unwrap_or(""),
        req.receiver_snapshot.family_id.as_deref().unwrap_or(""),
        raw_tensor_sha256.unwrap_or(""),
        req.sender_snapshot
            .conv_state_sha256
            .as_deref()
            .unwrap_or(""),
        req.receiver_snapshot
            .conv_state_sha256
            .as_deref()
            .unwrap_or(""),
        verdict.as_str(),
        total_wire_bytes,
    );
    for c in error_codes {
        s.push('|');
        s.push_str(c.as_str());
    }
    DigestRef::sha256(s.as_bytes())
}

fn resolve_request_raw_tensor_sha256(req: &SsmInjectionRequest) -> Option<String> {
    if let Some(inj) = &req.injected_snapshot {
        return resolve_snapshot_raw_sha256(inj);
    }
    match req.arm {
        SsmInjectionArm::None => resolve_snapshot_raw_sha256(&req.receiver_snapshot),
        SsmInjectionArm::ActiveTransfer
        | SsmInjectionArm::PlaceboNormMatched
        | SsmInjectionArm::CounterfactualSwap
        | SsmInjectionArm::EqualBandwidthText
        | SsmInjectionArm::BlendWithZeros => resolve_snapshot_raw_sha256(&req.sender_snapshot),
    }
}

fn check_snapshot_layer_compatibility(
    sender_by_layer: &BTreeMap<usize, &Mamba2LayerStateSpec>,
    other_by_layer: &BTreeMap<usize, &Mamba2LayerStateSpec>,
    errors: &mut Vec<SsmErrorCode>,
) {
    if sender_by_layer.len() != other_by_layer.len() {
        push_unique(errors, SsmErrorCode::LayerSetMismatch);
        return;
    }
    for (idx, sl) in sender_by_layer {
        match other_by_layer.get(idx) {
            None => push_unique(errors, SsmErrorCode::LayerSetMismatch),
            Some(ol) => {
                if sl.num_heads != ol.num_heads
                    || sl.head_dim != ol.head_dim
                    || sl.state_dim != ol.state_dim
                {
                    push_unique(errors, SsmErrorCode::ShapeMismatch);
                }
                // If both are dense, lengths must also match.
                if !sl.values.is_empty()
                    && !ol.values.is_empty()
                    && sl.values.len() != ol.values.len()
                {
                    push_unique(errors, SsmErrorCode::ShapeMismatch);
                }
            }
        }
    }
}

fn build_rejected_ssm_receipt(
    req: &SsmInjectionRequest,
    errors: Vec<SsmErrorCode>,
    total_wire_bytes: usize,
    raw_tensor_sha256: Option<String>,
    detail: &str,
) -> SsmInjectionReceipt {
    let verdict = SsmContractVerdict::Rejected;
    let receipt_digest = compute_ssm_receipt_digest(
        req,
        verdict,
        &errors,
        total_wire_bytes,
        raw_tensor_sha256.as_deref(),
    );
    SsmInjectionReceipt {
        request_id: req.request_id.clone(),
        arm: req.arm,
        alpha: req.alpha,
        conv_state_policy: req.conv_state_policy,
        injection_point: req.injection_point,
        filler_tokens: req.receiver_snapshot.filler_tokens,
        filler_corpus_sha256: req.receiver_snapshot.filler_corpus_sha256.clone(),
        raw_tensor_sha256,
        verdict,
        total_wire_bytes,
        max_wire_bytes: req.max_wire_bytes,
        max_norm_match_abs_err: 0.0,
        max_norm_match_rel_err: 0.0,
        max_head_norm_match_rel_err: 0.0,
        mean_sender_vs_injected_cosine: 0.0,
        layer_metrics: Vec::new(),
        error_codes: errors,
        detail: detail.into(),
        receipt_digest,
    }
}

/// Validate and execute a Mamba-2 SSM-state transfer under the specified control arm.
pub fn execute_ssm_injection(req: &SsmInjectionRequest) -> SsmInjectionReceipt {
    let mut errors = Vec::new();
    let effective_raw_sha = resolve_request_raw_tensor_sha256(req);

    if !req.alpha.is_finite() || req.alpha < 0.0 || req.alpha > SSM_MAX_ALPHA {
        push_unique(&mut errors, SsmErrorCode::ExcessiveInjectionGain);
    }
    if let Some(target_norm) = req.target_norm_override {
        if !target_norm.is_finite() || target_norm <= 0.0 {
            push_unique(&mut errors, SsmErrorCode::NormMismatch);
        }
    }
    if let Some(rel_tol) = req.norm_rel_tol_override {
        if !rel_tol.is_finite() || rel_tol <= 0.0 {
            push_unique(&mut errors, SsmErrorCode::NormMismatch);
        }
    }

    // Incoming Scout sender state MUST NEVER be zero-norm (even at t=0).
    let sender_opts = SnapshotValidationOptions {
        allow_zero_norm: false,
        strict_digest: req.strict_digest,
    };
    if let Err(sender_errs) = validate_ssm_snapshot_with_options(&req.sender_snapshot, sender_opts)
    {
        for e in sender_errs {
            push_unique(&mut errors, e);
        }
    }

    // Receiver initial state MAY be zero-norm iff injection_point == PrePrefillT0.
    let recv_opts = SnapshotValidationOptions {
        allow_zero_norm: req.injection_point == SsmInjectionPoint::PrePrefillT0,
        strict_digest: req.strict_digest,
    };
    if let Err(recv_errs) = validate_ssm_snapshot_with_options(&req.receiver_snapshot, recv_opts) {
        for e in recv_errs {
            push_unique(&mut errors, e);
        }
    }

    if let Some(inj) = &req.injected_snapshot {
        let inj_opts = SnapshotValidationOptions {
            allow_zero_norm: matches!(
                req.arm,
                SsmInjectionArm::None
                    | SsmInjectionArm::BlendWithZeros
                    | SsmInjectionArm::EqualBandwidthText
            ),
            strict_digest: req.strict_digest,
        };
        if let Err(inj_errs) = validate_ssm_snapshot_with_options(inj, inj_opts) {
            for e in inj_errs {
                push_unique(&mut errors, e);
            }
        }
        // In placebo mode with raw engine tensor digests, reject unshuffled identical bytes.
        if req.arm == SsmInjectionArm::PlaceboNormMatched {
            if let (Some(s_sha), Some(i_sha)) = (
                resolve_snapshot_raw_sha256(&req.sender_snapshot),
                resolve_snapshot_raw_sha256(inj),
            ) {
                if s_sha == i_sha {
                    push_unique(&mut errors, SsmErrorCode::InvalidDigest);
                }
            }
        }
    }

    if req.arm == SsmInjectionArm::CounterfactualSwap {
        if req.sender_snapshot.episode_id == req.receiver_snapshot.episode_id {
            push_unique(&mut errors, SsmErrorCode::CounterfactualFixedPoint);
        }
        match (
            req.sender_snapshot.family_id.as_deref(),
            req.receiver_snapshot.family_id.as_deref(),
        ) {
            (Some(sf), Some(rf)) => {
                if sf.is_empty() || rf.is_empty() || sf != rf {
                    push_unique(&mut errors, SsmErrorCode::CounterfactualFamilyMismatch);
                }
            }
            _ => {
                if req.require_same_family_counterfactual {
                    push_unique(&mut errors, SsmErrorCode::CounterfactualFamilyMismatch);
                }
            }
        }
    }

    // Verify exact matching layer sets and tensor shapes between sender, receiver, and optional injected snapshot.
    let mut sender_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
    for l in &req.sender_snapshot.layers {
        sender_by_layer.insert(l.layer_idx, l);
    }
    let mut recv_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
    for l in &req.receiver_snapshot.layers {
        recv_by_layer.insert(l.layer_idx, l);
    }
    check_snapshot_layer_compatibility(&sender_by_layer, &recv_by_layer, &mut errors);

    if let Some(inj) = &req.injected_snapshot {
        let mut inj_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
        for l in &inj.layers {
            inj_by_layer.insert(l.layer_idx, l);
        }
        check_snapshot_layer_compatibility(&sender_by_layer, &inj_by_layer, &mut errors);
    }

    if !errors.is_empty() {
        return build_rejected_ssm_receipt(
            req,
            errors,
            0,
            effective_raw_sha,
            "Mamba-2 SSM-state injection rejected by fail-closed contract checks",
        );
    }

    // Prepare effective incoming state according to the exhaustive SsmInjectionArm enum.
    let has_external_injected = req.injected_snapshot.is_some();
    let prepared_incoming: Mamba2StateSnapshot = if let Some(inj) = &req.injected_snapshot {
        inj.clone()
    } else {
        match req.arm {
            SsmInjectionArm::None
            | SsmInjectionArm::EqualBandwidthText
            | SsmInjectionArm::BlendWithZeros => req.receiver_snapshot.clone(),
            SsmInjectionArm::ActiveTransfer | SsmInjectionArm::CounterfactualSwap => {
                req.sender_snapshot.clone()
            }
            SsmInjectionArm::PlaceboNormMatched => {
                match placebo_shuffle_snapshot(&req.sender_snapshot, req.placebo_seed) {
                    Ok(snap) => snap,
                    Err(errs) => {
                        return build_rejected_ssm_receipt(
                            req,
                            errs,
                            0,
                            effective_raw_sha,
                            "failed to construct per-head norm-matched placebo snapshot",
                        );
                    }
                }
            }
        }
    };

    let mut incoming_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
    for l in &prepared_incoming.layers {
        incoming_by_layer.insert(l.layer_idx, l);
    }

    let mut metrics = Vec::with_capacity(sender_by_layer.len());
    let mut sum_layer_wire_bytes = 0usize;
    let mut max_norm_abs_err = 0.0_f64;
    let mut max_norm_rel_err = 0.0_f64;
    let mut max_head_norm_rel_err = 0.0_f64;
    let mut sum_cos = 0.0_f64;

    for (layer_idx, sender_l) in &sender_by_layer {
        let (Some(recv_l), Some(inc_raw)) = (
            recv_by_layer.get(layer_idx),
            incoming_by_layer.get(layer_idx),
        ) else {
            push_unique(&mut errors, SsmErrorCode::LayerSetMismatch);
            break;
        };

        let sender_head_norms = match sender_l.head_l2_norms() {
            Ok(h) => h,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };
        let sender_norm = match sender_l.layer_l2_norm() {
            Ok(n) => n,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };
        let recv_pre_norm = match recv_l.layer_l2_norm() {
            Ok(n) => n,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };

        let target_norm = req.target_norm_override.unwrap_or(sender_norm);
        let head_scale = if sender_norm > SSM_NORM_EPS {
            target_norm / sender_norm
        } else {
            1.0
        };
        let target_head_norms: Vec<f64> = sender_head_norms
            .iter()
            .map(|&hn| hn * head_scale)
            .collect();
        let rel_tol = req
            .norm_rel_tol_override
            .unwrap_or_else(|| inc_raw.dtype.default_rel_norm_tol());

        let inc_matched = match req.arm {
            SsmInjectionArm::None
            | SsmInjectionArm::EqualBandwidthText
            | SsmInjectionArm::BlendWithZeros => (*recv_l).clone(),
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => {
                if has_external_injected {
                    // Validate engine-produced post-cast tensor as-is without rescaling away drift.
                    (*inc_raw).clone()
                } else {
                    match norm_match_layer(inc_raw, target_norm) {
                        Ok(m) => m,
                        Err(e) => {
                            push_unique(&mut errors, e);
                            break;
                        }
                    }
                }
            }
        };

        let elem_count = inc_matched
            .expected_elements()
            .unwrap_or(inc_matched.values.len());

        let (inc_norm, norm_abs_err, norm_rel_err, layer_max_head_rel_err) = match req.arm {
            SsmInjectionArm::None => (recv_pre_norm, 0.0, 0.0, 0.0),
            SsmInjectionArm::EqualBandwidthText | SsmInjectionArm::BlendWithZeros => {
                (0.0, 0.0, 0.0, 0.0)
            }
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => {
                let inc_n = match inc_matched.layer_l2_norm() {
                    Ok(n) => n,
                    Err(e) => {
                        push_unique(&mut errors, e);
                        break;
                    }
                };
                let inc_heads = match inc_matched.head_l2_norms() {
                    Ok(h) => h,
                    Err(e) => {
                        push_unique(&mut errors, e);
                        break;
                    }
                };
                if inc_heads.len() != target_head_norms.len() {
                    push_unique(&mut errors, SsmErrorCode::ShapeMismatch);
                    break;
                }
                let abs_e = (inc_n - target_norm).abs();
                let rel_e = relative_l2_err(inc_n, target_norm);
                let mut head_rel_e = 0.0_f64;
                for (&ih, &th) in inc_heads.iter().zip(target_head_norms.iter()) {
                    let e = relative_l2_err(ih, th);
                    if e > head_rel_e {
                        head_rel_e = e;
                    }
                }
                if rel_e > rel_tol || head_rel_e > rel_tol {
                    push_unique(&mut errors, SsmErrorCode::NormMismatch);
                    break;
                }
                (inc_n, abs_e, rel_e, head_rel_e)
            }
        };

        if norm_abs_err > max_norm_abs_err {
            max_norm_abs_err = norm_abs_err;
        }
        if norm_rel_err > max_norm_rel_err {
            max_norm_rel_err = norm_rel_err;
        }
        if layer_max_head_rel_err > max_head_norm_rel_err {
            max_head_norm_rel_err = layer_max_head_rel_err;
        }

        let recv_post_norm = match req.arm {
            SsmInjectionArm::None | SsmInjectionArm::EqualBandwidthText => recv_pre_norm,
            SsmInjectionArm::BlendWithZeros => {
                if !recv_l.values.is_empty() {
                    let scaled: Vec<f64> = recv_l
                        .values
                        .iter()
                        .map(|&r| (1.0 - req.alpha) * r)
                        .collect();
                    match l2_norm_f64(&scaled) {
                        Ok(n) => n,
                        Err(e) => {
                            push_unique(&mut errors, e);
                            break;
                        }
                    }
                } else {
                    (1.0 - req.alpha) * recv_pre_norm
                }
            }
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => {
                if !recv_l.values.is_empty() && !inc_matched.values.is_empty() {
                    let blended: Vec<f64> = recv_l
                        .values
                        .iter()
                        .zip(inc_matched.values.iter())
                        .map(|(&r, &i)| (1.0 - req.alpha) * r + req.alpha * i)
                        .collect();
                    match l2_norm_f64(&blended) {
                        Ok(n) => n,
                        Err(e) => {
                            push_unique(&mut errors, e);
                            break;
                        }
                    }
                } else if req.injection_point == SsmInjectionPoint::PrePrefillT0
                    && recv_pre_norm <= SSM_NORM_EPS
                {
                    req.alpha * inc_norm
                } else {
                    ((1.0 - req.alpha) * recv_pre_norm).hypot(req.alpha * inc_norm)
                }
            }
        };

        let cos = match req.arm {
            SsmInjectionArm::EqualBandwidthText | SsmInjectionArm::BlendWithZeros => 0.0,
            SsmInjectionArm::None
            | SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => {
                if !sender_l.values.is_empty() && !inc_matched.values.is_empty() {
                    match cosine_f64(&sender_l.values, &inc_matched.values) {
                        Ok(c) => c,
                        Err(e) => {
                            push_unique(&mut errors, e);
                            break;
                        }
                    }
                } else if req.arm == SsmInjectionArm::ActiveTransfer && !has_external_injected {
                    1.0
                } else {
                    0.0
                }
            }
        };
        sum_cos += cos;

        let layer_wire_bytes = match req.arm {
            SsmInjectionArm::None
            | SsmInjectionArm::EqualBandwidthText
            | SsmInjectionArm::BlendWithZeros => 0,
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => inc_matched.wire_bytes(),
        };
        sum_layer_wire_bytes = sum_layer_wire_bytes.saturating_add(layer_wire_bytes);

        let layer_raw_sha = match req.arm {
            SsmInjectionArm::None => recv_l.raw_tensor_sha256.clone(),
            SsmInjectionArm::EqualBandwidthText | SsmInjectionArm::BlendWithZeros => None,
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => inc_matched.raw_tensor_sha256.clone(),
        };

        let injected_state_digest = match req.arm {
            SsmInjectionArm::BlendWithZeros => DigestRef::sha256(
                format!(
                    "blend-with-zeros|layer={layer_idx}|dtype={}|n={elem_count}|alpha={}",
                    inc_matched.dtype.as_str(),
                    finite_f64(req.alpha)
                )
                .as_bytes(),
            ),
            SsmInjectionArm::EqualBandwidthText => DigestRef::sha256(
                format!(
                    "equal-bandwidth-text|layer={layer_idx}|dtype={}|n={elem_count}",
                    inc_matched.dtype.as_str()
                )
                .as_bytes(),
            ),
            SsmInjectionArm::None
            | SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => {
                if !inc_matched.values.is_empty() {
                    layer_values_digest(*layer_idx, inc_matched.dtype, &inc_matched.values)
                } else {
                    let hnorms = inc_matched.head_l2_norms().unwrap_or_default();
                    layer_summary_digest(
                        *layer_idx,
                        inc_matched.dtype,
                        elem_count,
                        &hnorms,
                        layer_raw_sha.as_deref(),
                    )
                }
            }
        };

        metrics.push(SsmLayerInjectionMetrics {
            layer_idx: *layer_idx,
            element_count: elem_count,
            wire_bytes: layer_wire_bytes,
            sender_l2_norm: sender_norm,
            injected_l2_norm: inc_norm,
            receiver_pre_l2_norm: recv_pre_norm,
            receiver_post_l2_norm: recv_post_norm,
            norm_match_abs_err: norm_abs_err,
            norm_match_rel_err: norm_rel_err,
            max_head_norm_match_rel_err: layer_max_head_rel_err,
            sender_vs_injected_cosine: cos,
            raw_tensor_sha256: layer_raw_sha,
            injected_state_digest,
        });
    }

    let total_wire_bytes = req.wire_bytes_override.unwrap_or(sum_layer_wire_bytes);
    if let Some(max_bytes) = req.max_wire_bytes {
        if total_wire_bytes > max_bytes {
            push_unique(&mut errors, SsmErrorCode::WireBudgetExceeded);
        }
    }

    let verdict = if errors.is_empty() {
        SsmContractVerdict::Valid
    } else {
        SsmContractVerdict::Rejected
    };
    let mean_cos = if metrics.is_empty() {
        0.0
    } else {
        sum_cos / (metrics.len() as f64)
    };
    let detail = match verdict {
        SsmContractVerdict::Valid => format!(
            "validated {} Mamba-2 layer(s) under arm={} (conv_policy={}, point={}, wire_bytes={}, max_rel_err={}, max_head_rel_err={})",
            metrics.len(),
            req.arm.as_str(),
            req.conv_state_policy.as_str(),
            req.injection_point.as_str(),
            total_wire_bytes,
            finite_f64(max_norm_rel_err),
            finite_f64(max_head_norm_rel_err)
        ),
        SsmContractVerdict::Rejected => {
            "SSM-state norm-matching, wire-budget, digest, or injection check failed".into()
        }
    };

    let receipt_digest = compute_ssm_receipt_digest(
        req,
        verdict,
        &errors,
        total_wire_bytes,
        effective_raw_sha.as_deref(),
    );

    SsmInjectionReceipt {
        request_id: req.request_id.clone(),
        arm: req.arm,
        alpha: req.alpha,
        conv_state_policy: req.conv_state_policy,
        injection_point: req.injection_point,
        filler_tokens: req.receiver_snapshot.filler_tokens,
        filler_corpus_sha256: req.receiver_snapshot.filler_corpus_sha256.clone(),
        raw_tensor_sha256: effective_raw_sha,
        verdict,
        total_wire_bytes,
        max_wire_bytes: req.max_wire_bytes,
        max_norm_match_abs_err: max_norm_abs_err,
        max_norm_match_rel_err: max_norm_rel_err,
        max_head_norm_match_rel_err: max_head_norm_rel_err,
        mean_sender_vs_injected_cosine: mean_cos,
        layer_metrics: metrics,
        error_codes: errors,
        detail,
        receipt_digest,
    }
}

// ============================================================================
// 4. Combined Bounded Contract Harness + Negative Controls
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct NegativeControlResult {
    pub case_id: String,
    pub expected_error_code: String,
    pub observed_error_codes: Vec<String>,
    pub outcome: OutcomeStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NemotronSsmRsiReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub synthetic_contract_fixture: bool,
    pub jitter_pass_report: BatchJitterAuditReport,
    pub jitter_spark_r32_regression_report: BatchJitterAuditReport,
    pub hot_reload_report: HotReloadBenchmarkReport,
    pub ssm_arm_receipts: Vec<SsmInjectionReceipt>,
    pub filler_survival_receipts: Vec<SsmInjectionReceipt>,
    pub negative_controls: Vec<NegativeControlResult>,
}

fn synthetic_mamba_layer(layer_idx: usize, seed: u64) -> Mamba2LayerStateSpec {
    let mut rng = SplitMix64::new(seed ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    let num_heads = 4;
    let head_dim = 4;
    let state_dim = 4;
    let mut values = Vec::with_capacity(num_heads * head_dim * state_dim);
    for h in 0..num_heads {
        // Deliberately give Mamba-2 heads heterogeneous scales (matching real slow/fast decay heads).
        let head_scale = 0.25 + (h as f64) * 1.25;
        for _ in 0..(head_dim * state_dim) {
            values.push(rng.next_f64_signed() * head_scale);
        }
    }
    Mamba2LayerStateSpec {
        layer_idx,
        num_heads,
        head_dim,
        state_dim,
        dtype: SsmDtype::Fp16,
        values,
        per_head_l2_norms: None,
        raw_tensor_sha256: None,
    }
}

fn synthetic_snapshot(
    snapshot_id: &str,
    episode_id: &str,
    layers: &[usize],
    filler_tokens: usize,
    seed: u64,
) -> Mamba2StateSnapshot {
    let filler_corpus_sha256 = if filler_tokens > 0 {
        Some(sha256_hex(
            format!("nemotron-filler-corpus:v1:f={filler_tokens}").as_bytes(),
        ))
    } else {
        None
    };
    Mamba2StateSnapshot {
        snapshot_id: snapshot_id.into(),
        episode_id: episode_id.into(),
        family_id: Some("p3_arith_norm".into()),
        model_digest: format!(
            "sha256:{}",
            sha256_hex(b"nemotron-3.5-lightning-30b-a3b-bf16-fixture")
        ),
        filler_tokens,
        filler_corpus_sha256,
        raw_tensor_sha256: Some(sha256_hex(
            format!("raw-ssm-tensor:{snapshot_id}:{episode_id}:{seed}").as_bytes(),
        )),
        conv_state_sha256: Some(sha256_hex(b"conv-state-zeroed-v1")),
        layers: layers
            .iter()
            .map(|&idx| synthetic_mamba_layer(idx, seed))
            .collect(),
    }
}

/// Build the exact 24-task Spark `r32` Solo regression fixture (`14/24` at B1 -> `9/24` at B8).
fn build_spark_r32_regression_input() -> BatchJitterAuditInput {
    let mut observations = Vec::with_capacity(24 * 3);
    for i in 0..24usize {
        let task_id = format!("r32-solo-{i:02}");
        let b1_pass = i < 14; // 14/24 at batch_1
        let b4_pass = i < 14; // 14/24 at batch_4 (clean)
        let b8_pass = i < 9; // 9/24 at batch_8 (5 regressions under 8x continuous batching!)
        let base_hash = sha256_hex(format!("b1:{task_id}:{b1_pass}").as_bytes());
        let b8_hash = if b8_pass == b1_pass {
            base_hash.clone()
        } else {
            sha256_hex(format!("b8-jitter:{task_id}:{b8_pass}").as_bytes())
        };
        observations.push(BatchObservation {
            task_id: task_id.clone(),
            tier: BatchConcurrencyTier::B1,
            output_sha256: base_hash.clone(),
            passed: b1_pass,
            max_abs_logit_diff_vs_b1: 0.0,
            first_divergent_token_idx: None,
        });
        observations.push(BatchObservation {
            task_id: task_id.clone(),
            tier: BatchConcurrencyTier::B4,
            output_sha256: base_hash.clone(),
            passed: b4_pass,
            max_abs_logit_diff_vs_b1: 0.002,
            first_divergent_token_idx: None,
        });
        observations.push(BatchObservation {
            task_id,
            tier: BatchConcurrencyTier::B8,
            output_sha256: b8_hash,
            passed: b8_pass,
            max_abs_logit_diff_vs_b1: if b8_pass == b1_pass { 0.004 } else { 0.085 },
            first_divergent_token_idx: if b8_pass == b1_pass { None } else { Some(47) },
        });
    }
    BatchJitterAuditInput {
        run_id: "spark-vllm-r32-mamba2-8x-regression".into(),
        model_digest: "sha256:nemotron-3.5-lightning-r32-bf16".into(),
        mamba_backend: "flashinfer".into(),
        mamba_ssm_cache_dtype: "float16".into(),
        policy: BatchJitterGatePolicy::default(),
        observations,
    }
}

fn build_clean_jitter_input() -> BatchJitterAuditInput {
    let mut observations = Vec::with_capacity(24 * 3);
    for i in 0..24usize {
        let task_id = format!("r32-clean-{i:02}");
        let passed = i < 14;
        let digest = sha256_hex(format!("clean:{task_id}:{passed}").as_bytes());
        for (tier, diff) in [
            (BatchConcurrencyTier::B1, 0.0),
            (BatchConcurrencyTier::B4, 0.0012),
            (BatchConcurrencyTier::B8, 0.0028),
        ] {
            observations.push(BatchObservation {
                task_id: task_id.clone(),
                tier,
                output_sha256: digest.clone(),
                passed,
                max_abs_logit_diff_vs_b1: diff,
                first_divergent_token_idx: None,
            });
        }
    }
    BatchJitterAuditInput {
        run_id: "nemotron-mamba2-batch-parity-pass".into(),
        model_digest: "sha256:nemotron-3.5-lightning-r32-bf16".into(),
        mamba_backend: "flashinfer".into(),
        mamba_ssm_cache_dtype: "float32".into(),
        policy: BatchJitterGatePolicy::default(),
        observations,
    }
}

fn build_hot_reload_input() -> HotReloadBenchmarkInput {
    let target_digest = "sha256:child-g1-edited-upper-mamba-out-v1";
    HotReloadBenchmarkInput {
        run_id: "dual-spark-delta-hot-reload-contract".into(),
        policy: HotReloadGatePolicy::default(),
        trials: vec![
            ReloadTrialRecord {
                trial_id: "cold-1".into(),
                mode: ReloadMode::ColdContainerReload,
                outcome: OutcomeStatus::Accepted,
                delta_bytes: 60_000_000_000,
                edited_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                total_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                sync_ms: 0.0,
                apply_ms: 68_400.0,
                health_probe_ms: 9_800.0,
                total_wall_ms: 78_200.0,
                expected_weight_digest: target_digest.into(),
                observed_weight_digest: target_digest.into(),
                incarnation_changed: true,
                post_swap_probe_ok: true,
            },
            ReloadTrialRecord {
                trial_id: "cold-2".into(),
                mode: ReloadMode::ColdContainerReload,
                outcome: OutcomeStatus::Accepted,
                delta_bytes: 60_000_000_000,
                edited_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                total_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                sync_ms: 0.0,
                apply_ms: 70_100.0,
                health_probe_ms: 10_200.0,
                total_wall_ms: 80_300.0,
                expected_weight_digest: target_digest.into(),
                observed_weight_digest: target_digest.into(),
                incarnation_changed: true,
                post_swap_probe_ok: true,
            },
            ReloadTrialRecord {
                trial_id: "hardlink-1".into(),
                mode: ReloadMode::HardlinkShardRestart,
                outcome: OutcomeStatus::Accepted,
                delta_bytes: 4_200_000_000,
                edited_shard_count: 2,
                total_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                sync_ms: 4_800.0,
                apply_ms: 18_200.0,
                health_probe_ms: 4_100.0,
                total_wall_ms: 27_100.0,
                expected_weight_digest: target_digest.into(),
                observed_weight_digest: target_digest.into(),
                incarnation_changed: true,
                post_swap_probe_ok: true,
            },
            ReloadTrialRecord {
                trial_id: "delta-swap-1".into(),
                mode: ReloadMode::InProcessDeltaSwap,
                outcome: OutcomeStatus::Accepted,
                delta_bytes: 67_108_864,
                edited_shard_count: 2,
                total_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                sync_ms: 420.0,
                apply_ms: 1_850.0,
                health_probe_ms: 680.0,
                total_wall_ms: 2_950.0,
                expected_weight_digest: target_digest.into(),
                observed_weight_digest: target_digest.into(),
                incarnation_changed: true,
                post_swap_probe_ok: true,
            },
            ReloadTrialRecord {
                trial_id: "delta-swap-2".into(),
                mode: ReloadMode::InProcessDeltaSwap,
                outcome: OutcomeStatus::Accepted,
                delta_bytes: 67_108_864,
                edited_shard_count: 2,
                total_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                sync_ms: 460.0,
                apply_ms: 2_140.0,
                health_probe_ms: 720.0,
                total_wall_ms: 3_320.0,
                expected_weight_digest: target_digest.into(),
                observed_weight_digest: target_digest.into(),
                incarnation_changed: true,
                post_swap_probe_ok: true,
            },
            ReloadTrialRecord {
                trial_id: "delta-swap-timeout-retained".into(),
                mode: ReloadMode::InProcessDeltaSwap,
                outcome: OutcomeStatus::Timeout,
                delta_bytes: 67_108_864,
                edited_shard_count: 2,
                total_shard_count: NEMOTRON_LIGHTNING_SHARD_COUNT,
                sync_ms: 900.0,
                apply_ms: 12_000.0,
                health_probe_ms: 0.0,
                total_wall_ms: 12_900.0,
                expected_weight_digest: target_digest.into(),
                observed_weight_digest: target_digest.into(),
                incarnation_changed: false,
                post_swap_probe_ok: false,
            },
        ],
    }
}

/// Run the full deterministic bounded contract harness for `nemotron-ssm-rsi`.
pub fn run_default_harness() -> NemotronSsmRsiReport {
    let jitter_pass_report = audit_batch_jitter(&build_clean_jitter_input());
    let jitter_spark_r32_regression_report =
        audit_batch_jitter(&build_spark_r32_regression_input());
    let hot_reload_report = evaluate_hot_reload_benchmark(&build_hot_reload_input());

    let upper_mamba = [41, 44, 46, 48, 50];
    let sender_ep1 = synthetic_snapshot("snap-sender-ep1", "ep-001", &upper_mamba, 0, 101);
    let sender_ep2 = synthetic_snapshot("snap-sender-ep2", "ep-002", &upper_mamba, 0, 202);
    let recv_ep1 = synthetic_snapshot("snap-recv-ep1", "ep-001", &upper_mamba, 0, 303);

    let ssm_arm_receipts = vec![
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-none".into(),
            arm: SsmInjectionArm::None,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-active".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-placebo-norm-matched".into(),
            arm: SsmInjectionArm::PlaceboNormMatched,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-counterfactual-swap".into(),
            arm: SsmInjectionArm::CounterfactualSwap,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: true,
            sender_snapshot: sender_ep2.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-equal-bandwidth-text".into(),
            arm: SsmInjectionArm::EqualBandwidthText,
            alpha: 0.0,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: Some(256),
            wire_bytes_override: Some(192),
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-blend-with-zeros".into(),
            arm: SsmInjectionArm::BlendWithZeros,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        }),
    ];

    let mut filler_survival_receipts = Vec::new();
    for filler in [0usize, 32, 128] {
        let recv_f = synthetic_snapshot(
            &format!("snap-recv-f{filler}"),
            "ep-001",
            &upper_mamba,
            filler,
            404 + (filler as u64),
        );
        filler_survival_receipts.push(execute_ssm_injection(&SsmInjectionRequest {
            request_id: format!("ssm-active-filler-f{filler}"),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.35,
            placebo_seed: 77,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_f,
            injected_snapshot: None,
        }));
    }

    // 15 executable fail-closed negative controls verifying exact E_* error codes.
    let mut negative_controls = Vec::new();

    // NC1: Spark r32 8x continuous batching regression (14/24 -> 9/24) rejected with E_JITTER_PASS_RATE_DROP
    {
        let codes: Vec<String> = jitter_spark_r32_regression_report
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        let ok_rejected = !jitter_spark_r32_regression_report.verdict.is_pass()
            && codes
                .iter()
                .any(|c| c == BatchJitterErrorCode::PassRateDrop.as_str());
        negative_controls.push(NegativeControlResult {
            case_id: "nc1_spark_r32_8x_pass_rate_drop_rejected".into(),
            expected_error_code: BatchJitterErrorCode::PassRateDrop.as_str().into(),
            observed_error_codes: codes,
            outcome: if ok_rejected {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "Spark vLLM 8x concurrency shift (14/24 -> 9/24) fails batch-jitter gate and drops recommendation to batch_4".into(),
        });
    }

    // NC2: Missing batch_1 reference rejected
    {
        let mut bad = build_clean_jitter_input();
        bad.observations
            .retain(|o| o.tier != BatchConcurrencyTier::B1);
        let rep = audit_batch_jitter(&bad);
        let codes: Vec<String> = rep
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc2_jitter_missing_b1_reference".into(),
            expected_error_code: BatchJitterErrorCode::MissingB1Reference.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rep.verdict.is_pass() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "missing batch_size=1 reference fails closed".into(),
        });
    }

    // NC3: Non-finite logit diff rejected
    {
        let mut bad = build_clean_jitter_input();
        if let Some(first) = bad.observations.first_mut() {
            first.max_abs_logit_diff_vs_b1 = f64::NAN;
        }
        let rep = audit_batch_jitter(&bad);
        let codes: Vec<String> = rep
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc3_jitter_nan_logit_diff".into(),
            expected_error_code: BatchJitterErrorCode::NonFiniteMetric.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rep.verdict.is_pass() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "NaN logit divergence rejected before aggregation".into(),
        });
    }

    // NC4: Delta hot-reload exceeding 10s SLA rejected
    {
        let mut bad = build_hot_reload_input();
        for t in &mut bad.trials {
            if t.mode == ReloadMode::InProcessDeltaSwap && t.outcome == OutcomeStatus::Accepted {
                t.apply_ms = 11_400.0;
                t.total_wall_ms = 12_600.0;
            }
        }
        let rep = evaluate_hot_reload_benchmark(&bad);
        let codes: Vec<String> = rep
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc4_hot_reload_exceeds_10s_sla".into(),
            expected_error_code: ReloadErrorCode::ExceedsTargetLatency.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rep.verdict.is_pass() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "delta swap p95 >= 10,000 ms fails hot-reload contract".into(),
        });
    }

    // NC5: Hot-reload weight digest mismatch rejected
    {
        let mut bad = build_hot_reload_input();
        if let Some(t) = bad.trials.iter_mut().find(|t| {
            t.mode == ReloadMode::InProcessDeltaSwap && t.outcome == OutcomeStatus::Accepted
        }) {
            t.observed_weight_digest = "sha256:stale-parent-weights".into();
        }
        let rep = evaluate_hot_reload_benchmark(&bad);
        let codes: Vec<String> = rep
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc5_hot_reload_weight_digest_mismatch".into(),
            expected_error_code: ReloadErrorCode::WeightDigestMismatch.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rep.verdict.is_pass() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "observed weight digest != expected child digest fails closed".into(),
        });
    }

    // NC6: Hot-reload stale incarnation on non-zero delta rejected
    {
        let mut bad = build_hot_reload_input();
        if let Some(t) = bad.trials.iter_mut().find(|t| {
            t.mode == ReloadMode::InProcessDeltaSwap && t.outcome == OutcomeStatus::Accepted
        }) {
            t.incarnation_changed = false;
        }
        let rep = evaluate_hot_reload_benchmark(&bad);
        let codes: Vec<String> = rep
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc6_hot_reload_stale_incarnation".into(),
            expected_error_code: ReloadErrorCode::StaleIncarnation.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rep.verdict.is_pass() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "non-zero weight delta without incarnation bump fails closed".into(),
        });
    }

    // NC7: Attempting SSM snapshot on Attention layer (layer 5) rejected
    {
        let bad_snap = synthetic_snapshot("snap-attn-invalid", "ep-001", &[5, 44], 0, 505);
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc7-attn-layer".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: false,
            require_same_family_counterfactual: false,
            sender_snapshot: bad_snap.clone(),
            receiver_snapshot: bad_snap,
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc7_ssm_attention_layer_rejected".into(),
            expected_error_code: SsmErrorCode::NonMambaLayer.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "Attention layer index 5 rejected by 23-layer Nemotron Mamba-2 topology guard"
                .into(),
        });
    }

    // NC8: Counterfactual swap with fixed point (same episode_id) rejected
    {
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc8-cf-fixed-point".into(),
            arm: SsmInjectionArm::CounterfactualSwap,
            alpha: 0.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: false,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc8_ssm_counterfactual_fixed_point".into(),
            expected_error_code: SsmErrorCode::CounterfactualFixedPoint.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "counterfactual_swap with sender.episode_id == receiver.episode_id rejected"
                .into(),
        });
    }

    // NC9: Excessive injection gain (alpha > 1.0) rejected
    {
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc9-alpha-oob".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 1.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: false,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc9_ssm_excessive_alpha_gain".into(),
            expected_error_code: SsmErrorCode::ExcessiveInjectionGain.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "SSM injection gain alpha=1.5 > 1.0 fails closed".into(),
        });
    }

    // NC10: Non-finite (NaN) SSM state rejected
    {
        let mut bad_sender = sender_ep1.clone();
        if let Some(first_layer) = bad_sender.layers.first_mut() {
            if let Some(v0) = first_layer.values.first_mut() {
                *v0 = f64::NAN;
            }
        }
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc10-nan-state".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: false,
            require_same_family_counterfactual: false,
            sender_snapshot: bad_sender,
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc10_ssm_nan_state_rejected".into(),
            expected_error_code: SsmErrorCode::NonFiniteValue.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "NaN element in sender Mamba-2 state fails closed".into(),
        });
    }

    // NC11: Fixed-point-free counterfactual schedule that is NOT a bijection rejected
    {
        let err = validate_counterfactual_derangement(
            &["e1".into(), "e2".into(), "e3".into()],
            &["e2".into(), "e3".into(), "e2".into()],
        );
        let codes: Vec<String> = match err {
            Err(c) => vec![c.as_str().to_string()],
            Ok(()) => Vec::new(),
        };
        negative_controls.push(NegativeControlResult {
            case_id: "nc11_ssm_counterfactual_not_permutation".into(),
            expected_error_code: SsmErrorCode::CounterfactualNotPermutation.as_str().into(),
            observed_error_codes: codes,
            outcome: if err.is_err() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail:
                "non-bijective counterfactual donor schedule rejected even with zero fixed points"
                    .into(),
        });
    }

    // NC12: Cross-family counterfactual swap rejected when family_id differs
    {
        let mut other_fam_sender = sender_ep2;
        other_fam_sender.family_id = Some("p3_bit_mask".into());
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc12-cf-family-mismatch".into(),
            arm: SsmInjectionArm::CounterfactualSwap,
            alpha: 0.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: true,
            sender_snapshot: other_fam_sender,
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc12_ssm_counterfactual_family_mismatch".into(),
            expected_error_code: SsmErrorCode::CounterfactualFamilyMismatch.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail:
                "cross-family counterfactual swap fails closed under same-family stratification"
                    .into(),
        });
    }

    // NC13: Placeholder model_digest rejected in strict_digest mode
    {
        let mut bad_digest_sender = sender_ep1.clone();
        bad_digest_sender.model_digest = "sha256:nemotron-3.5-lightning-30b-a3b-bf16".into();
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc13-placeholder-model-digest".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: bad_digest_sender,
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc13_ssm_placeholder_model_digest_strict".into(),
            expected_error_code: SsmErrorCode::InvalidDigest.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "placeholder model_digest rejected in strict_digest mode".into(),
        });
    }

    // NC14: Wire-budget parity cap exceeded rejected
    {
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc14-wire-budget-exceeded".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: Some(256),
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc14_ssm_wire_budget_exceeded".into(),
            expected_error_code: SsmErrorCode::WireBudgetExceeded.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "uncompressed SSM transfer exceeding 256-byte wire parity budget fails closed"
                .into(),
        });
    }

    // NC15: Zero-norm incoming Scout sender still rejected even at PrePrefillT0
    {
        let mut zero_sender = sender_ep1;
        for layer in &mut zero_sender.layers {
            for v in &mut layer.values {
                *v = 0.0;
            }
        }
        let mut zero_recv = recv_ep1;
        for layer in &mut zero_recv.layers {
            for v in &mut layer.values {
                *v = 0.0;
            }
        }
        let rec = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "nc15-zero-scout-at-t0".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 1.0,
            placebo_seed: 1,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: zero_sender,
            receiver_snapshot: zero_recv,
            injected_snapshot: None,
        });
        let codes: Vec<String> = rec
            .error_codes
            .iter()
            .map(|c| c.as_str().to_string())
            .collect();
        negative_controls.push(NegativeControlResult {
            case_id: "nc15_ssm_zero_norm_scout_rejected_at_t0".into(),
            expected_error_code: SsmErrorCode::ZeroNormState.as_str().into(),
            observed_error_codes: codes,
            outcome: if !rec.verdict.is_valid() {
                OutcomeStatus::Invalid
            } else {
                OutcomeStatus::Accepted
            },
            detail: "zero-norm incoming Scout state rejected even when receiver is PrePrefillT0"
                .into(),
        });
    }

    NemotronSsmRsiReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        hardware_gate: HardwareGate::unavailable(
            "Dual-Spark DGX GB10 live Nemotron-3.5-Lightning-30B-A3B-BF16 vLLM & Mamba-2 SSM injection",
            "Bounded contract math, batch-jitter audit, <10s hot-reload SLA, and Mamba-2 SSM-state contracts verified on CPU; physical Spark GPUs did not run locally",
        ),
        synthetic_contract_fixture: true,
        jitter_pass_report,
        jitter_spark_r32_regression_report,
        hot_reload_report,
        ssm_arm_receipts,
        filler_survival_receipts,
        negative_controls,
    }
}

// ============================================================================
// 5. Strict JSON Input Parsers (for live CLI / rsi-lab bridge invocations)
// ============================================================================

fn parse_outcome_status(raw: &str) -> Result<OutcomeStatus, String> {
    match raw {
        "accepted" => Ok(OutcomeStatus::Accepted),
        "invalid" => Ok(OutcomeStatus::Invalid),
        "unsupported" => Ok(OutcomeStatus::Unsupported),
        "exhausted" => Ok(OutcomeStatus::Exhausted),
        "timeout" => Ok(OutcomeStatus::Timeout),
        "oom" => Ok(OutcomeStatus::Oom),
        "cancelled" => Ok(OutcomeStatus::Cancelled),
        "internal_failure" => Ok(OutcomeStatus::InternalFailure),
        "unavailable_hardware_runtime" => Ok(OutcomeStatus::UnavailableHardwareRuntime),
        "blocked_on_artifacts" => Ok(OutcomeStatus::BlockedOnArtifacts),
        other => Err(format!("unknown outcome status `{other}`")),
    }
}

/// Constructs a deterministic fail-closed `BatchJitterAuditReport` when JSON input
/// parsing or schema validation fails, ensuring callers always receive a manifest-verified
/// receipt with typed `E_JITTER_SCHEMA_INVALID` error code rather than an empty error.
pub fn invalid_batch_jitter_schema_report(detail: String) -> BatchJitterAuditReport {
    let errors = vec![BatchJitterErrorCode::SchemaInvalid];
    let verdict = BatchJitterVerdict::InvalidInput;
    let recommended = BatchConcurrencyTier::B1;
    let payload = format!("schema_invalid|{detail}");
    BatchJitterAuditReport {
        run_id: "invalid-schema".into(),
        model_digest: "sha256:unspecified".into(),
        mamba_backend: "unknown".into(),
        mamba_ssm_cache_dtype: "unknown".into(),
        verdict,
        recommended_max_concurrency: recommended,
        b1_pass_count: 0,
        b1_total_tasks: 0,
        tiers: Vec::new(),
        audit_digest: DigestRef::sha256(payload.as_bytes()),
        error_codes: errors,
        detail,
    }
}

fn sha256_token_ids(tokens: &[u64]) -> String {
    let mut canonical = String::with_capacity(8 + tokens.len().saturating_mul(6));
    canonical.push_str("tokens:");
    for (i, tok) in tokens.iter().enumerate() {
        if i > 0 {
            canonical.push(',');
        }
        let _ = write!(canonical, "{tok}");
    }
    sha256_hex(canonical.as_bytes())
}

pub fn parse_batch_jitter_input_json(raw: &str) -> Result<BatchJitterAuditInput, String> {
    let val = parse_json(raw)?;
    let obj = val.as_object()?;
    let run_id = get_opt_str(obj, "run_id")?
        .unwrap_or("bridge-batch-jitter")
        .to_string();
    let model_digest = get_opt_str(obj, "model_digest")?
        .unwrap_or("sha256:unspecified")
        .to_string();
    let mamba_backend = get_opt_str(obj, "mamba_backend")?
        .unwrap_or("flashinfer")
        .to_string();
    let mamba_ssm_cache_dtype = get_opt_str(obj, "mamba_ssm_cache_dtype")?
        .unwrap_or("float16")
        .to_string();

    let mut policy = BatchJitterGatePolicy::default();
    if let Some(pol_val) = obj.get("policy") {
        let pol = pol_val.as_object()?;
        if let Some(v) = get_opt_f64(pol, "max_token_divergence_rate")? {
            policy.max_token_divergence_rate = v;
        }
        if let Some(v) = get_opt_f64(pol, "max_pass_rate_drop")? {
            policy.max_pass_rate_drop = v;
        }
        if let Some(v) = get_opt_f64(pol, "max_abs_logit_diff")? {
            policy.max_abs_logit_diff = v;
        }
        if let Some(v) = get_opt_bool(pol, "require_all_tiers")? {
            policy.require_all_tiers = v;
        }
    }

    let obs_arr = get_required(obj, "observations")?.as_array()?;
    let mut observations = Vec::with_capacity(obs_arr.len());
    for (idx, item) in obs_arr.iter().enumerate() {
        let o = item
            .as_object()
            .map_err(|e| format!("observations[{idx}]: {e}"))?;
        let task_id = get_str(o, "task_id")
            .map_err(|e| format!("observations[{idx}]: {e}"))?
            .to_string();
        let batch_size_opt =
            get_opt_usize(o, "batch_size").map_err(|e| format!("observations[{idx}]: {e}"))?;
        let tier_str_opt =
            get_opt_str(o, "tier").map_err(|e| format!("observations[{idx}]: {e}"))?;
        let tier = match (batch_size_opt, tier_str_opt) {
            (Some(bs), Some(ts)) => {
                let from_bs = BatchConcurrencyTier::from_batch_size(bs)
                    .map_err(|e| format!("observations[{idx}]: {e}"))?;
                let from_ts = BatchConcurrencyTier::from_tier_str(ts)
                    .map_err(|e| format!("observations[{idx}]: {e}"))?;
                if from_bs != from_ts {
                    return Err(format!(
                        "observations[{idx}]: conflicting batch_size `{bs}` and tier `{ts}`"
                    ));
                }
                from_bs
            }
            (Some(bs), None) => BatchConcurrencyTier::from_batch_size(bs)
                .map_err(|e| format!("observations[{idx}]: {e}"))?,
            (None, Some(ts)) => BatchConcurrencyTier::from_tier_str(ts)
                .map_err(|e| format!("observations[{idx}]: {e}"))?,
            (None, None) => {
                return Err(format!(
                    "observations[{idx}]: missing required `batch_size` (or `tier`)"
                ));
            }
        };
        let output_sha256 = if let Some(s) =
            get_opt_str(o, "output_sha256").map_err(|e| format!("observations[{idx}]: {e}"))?
        {
            if s.is_empty() {
                return Err(format!(
                    "observations[{idx}]: `output_sha256` must not be empty"
                ));
            }
            s.to_string()
        } else if let Some(tok_val) = o.get("output_token_ids") {
            let tok_arr = tok_val
                .as_array()
                .map_err(|e| format!("observations[{idx}].output_token_ids: {e}"))?;
            if tok_arr.len() > MAX_JITTER_OUTPUT_TOKENS {
                return Err(format!(
                    "observations[{idx}].output_token_ids: length {} exceeds MAX_JITTER_OUTPUT_TOKENS ({MAX_JITTER_OUTPUT_TOKENS})",
                    tok_arr.len()
                ));
            }
            let mut token_ids = Vec::with_capacity(tok_arr.len());
            for (t_idx, tv) in tok_arr.iter().enumerate() {
                let tid = tv
                    .as_u64()
                    .map_err(|e| format!("observations[{idx}].output_token_ids[{t_idx}]: {e}"))?;
                token_ids.push(tid);
            }
            sha256_token_ids(&token_ids)
        } else {
            return Err(format!(
                "observations[{idx}]: missing required `output_sha256` or `output_token_ids`"
            ));
        };
        let passed = get_bool(o, "passed").map_err(|e| format!("observations[{idx}]: {e}"))?;
        let max_abs_logit_diff_vs_b1 = match get_opt_f64(o, "max_abs_logit_diff_vs_b1")
            .map_err(|e| format!("observations[{idx}]: {e}"))?
        {
            Some(v) => v,
            None => get_opt_f64(o, "max_abs_logit_diff")
                .map_err(|e| format!("observations[{idx}]: {e}"))?
                .unwrap_or(0.0),
        };
        let first_divergent_token_idx = get_opt_usize(o, "first_divergent_token_idx")
            .map_err(|e| format!("observations[{idx}]: {e}"))?;
        observations.push(BatchObservation {
            task_id,
            tier,
            output_sha256,
            passed,
            max_abs_logit_diff_vs_b1,
            first_divergent_token_idx,
        });
    }

    Ok(BatchJitterAuditInput {
        run_id,
        model_digest,
        mamba_backend,
        mamba_ssm_cache_dtype,
        policy,
        observations,
    })
}

pub fn parse_hot_reload_input_json(raw: &str) -> Result<HotReloadBenchmarkInput, String> {
    let val = parse_json(raw)?;
    let obj = val.as_object()?;
    let run_id = get_opt_str(obj, "run_id")?
        .unwrap_or("bridge-hot-reload")
        .to_string();

    let mut policy = HotReloadGatePolicy::default();
    if let Some(pol_val) = obj.get("policy") {
        let pol = pol_val.as_object()?;
        if let Some(v) = get_opt_f64(pol, "target_max_p95_ms")? {
            policy.target_max_p95_ms = v;
        }
        if let Some(v) = get_opt_f64(pol, "min_speedup_vs_cold")? {
            policy.min_speedup_vs_cold = v;
        }
        if let Some(v) = get_opt_bool(pol, "require_incarnation_bump_on_delta")? {
            policy.require_incarnation_bump_on_delta = v;
        }
    }

    let trials_arr = get_required(obj, "trials")?.as_array()?;
    let mut trials = Vec::with_capacity(trials_arr.len());
    for (idx, item) in trials_arr.iter().enumerate() {
        let t = item
            .as_object()
            .map_err(|e| format!("trials[{idx}]: {e}"))?;
        let trial_id = get_str(t, "trial_id")?.to_string();
        let mode = ReloadMode::from_str_strict(get_str(t, "mode")?)?;
        let outcome = parse_outcome_status(get_opt_str(t, "outcome")?.unwrap_or("accepted"))?;
        let delta_bytes = get_u64(t, "delta_bytes")?;
        let edited_shard_count = get_usize(t, "edited_shard_count")?;
        let total_shard_count = get_usize(t, "total_shard_count")?;
        let sync_ms = get_f64(t, "sync_ms")?;
        let apply_ms = get_f64(t, "apply_ms")?;
        let health_probe_ms = get_f64(t, "health_probe_ms")?;
        let total_wall_ms = get_f64(t, "total_wall_ms")?;
        let expected_weight_digest = get_str(t, "expected_weight_digest")?.to_string();
        let observed_weight_digest = get_str(t, "observed_weight_digest")?.to_string();
        let incarnation_changed = get_bool(t, "incarnation_changed")?;
        let post_swap_probe_ok = get_bool(t, "post_swap_probe_ok")?;
        trials.push(ReloadTrialRecord {
            trial_id,
            mode,
            outcome,
            delta_bytes,
            edited_shard_count,
            total_shard_count,
            sync_ms,
            apply_ms,
            health_probe_ms,
            total_wall_ms,
            expected_weight_digest,
            observed_weight_digest,
            incarnation_changed,
            post_swap_probe_ok,
        });
    }

    Ok(HotReloadBenchmarkInput {
        run_id,
        policy,
        trials,
    })
}

fn parse_snapshot_value(val: &JsonValue, label: &str) -> Result<Mamba2StateSnapshot, String> {
    let obj = val.as_object().map_err(|e| format!("{label}: {e}"))?;
    let snapshot_id = get_str(obj, "snapshot_id")?.to_string();
    let episode_id = get_str(obj, "episode_id")?.to_string();
    let family_id = get_opt_str(obj, "family_id")?.map(String::from);
    let model_digest = get_opt_str(obj, "model_digest")?
        .unwrap_or("sha256:unspecified")
        .to_string();
    let filler_tokens = get_opt_usize(obj, "filler_tokens")?.unwrap_or(0);
    let filler_corpus_sha256 = get_opt_str(obj, "filler_corpus_sha256")?.map(String::from);
    let raw_tensor_sha256 = get_opt_str(obj, "raw_tensor_sha256")?.map(String::from);
    let conv_state_sha256 = get_opt_str(obj, "conv_state_sha256")?.map(String::from);
    let layers_arr = get_required(obj, "layers")?.as_array()?;
    let mut layers = Vec::with_capacity(layers_arr.len());
    for (idx, item) in layers_arr.iter().enumerate() {
        let l = item
            .as_object()
            .map_err(|e| format!("{label}.layers[{idx}]: {e}"))?;
        let layer_idx = get_usize(l, "layer_idx")?;
        let num_heads = get_usize(l, "num_heads")?;
        let head_dim = get_usize(l, "head_dim")?;
        let state_dim = get_usize(l, "state_dim")?;
        let dtype = SsmDtype::from_str_strict(get_opt_str(l, "dtype")?.unwrap_or("float16"))?;
        let values = match l.get("values") {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(v) => {
                let vals_arr = v
                    .as_array()
                    .map_err(|e| format!("{label}.layers[{idx}].values: {e}"))?;
                let mut out = Vec::with_capacity(vals_arr.len());
                for (vi, vv) in vals_arr.iter().enumerate() {
                    out.push(
                        vv.as_f64()
                            .map_err(|e| format!("{label}.layers[{idx}].values[{vi}]: {e}"))?,
                    );
                }
                out
            }
        };
        let per_head_l2_norms = match l.get("per_head_l2_norms") {
            None | Some(JsonValue::Null) => None,
            Some(v) => {
                let norms_arr = v
                    .as_array()
                    .map_err(|e| format!("{label}.layers[{idx}].per_head_l2_norms: {e}"))?;
                let mut out = Vec::with_capacity(norms_arr.len());
                for (ni, nv) in norms_arr.iter().enumerate() {
                    out.push(nv.as_f64().map_err(|e| {
                        format!("{label}.layers[{idx}].per_head_l2_norms[{ni}]: {e}")
                    })?);
                }
                Some(out)
            }
        };
        let layer_raw_tensor_sha256 = get_opt_str(l, "raw_tensor_sha256")?.map(String::from);
        layers.push(Mamba2LayerStateSpec {
            layer_idx,
            num_heads,
            head_dim,
            state_dim,
            dtype,
            values,
            per_head_l2_norms,
            raw_tensor_sha256: layer_raw_tensor_sha256,
        });
    }
    Ok(Mamba2StateSnapshot {
        snapshot_id,
        episode_id,
        family_id,
        model_digest,
        filler_tokens,
        filler_corpus_sha256,
        raw_tensor_sha256,
        conv_state_sha256,
        layers,
    })
}

pub fn parse_ssm_injection_input_json(raw: &str) -> Result<SsmInjectionRequest, String> {
    let val = parse_json(raw)?;
    let obj = val.as_object()?;
    let request_id = get_opt_str(obj, "request_id")?
        .unwrap_or("bridge-ssm-inject")
        .to_string();
    let arm = SsmInjectionArm::from_str_strict(get_str(obj, "arm")?)?;
    let alpha = get_f64(obj, "alpha")?;
    let placebo_seed = match obj.get("placebo_seed") {
        None | Some(JsonValue::Null) => 42u64,
        Some(v) => v
            .as_u64()
            .map_err(|e| format!("field `placebo_seed`: {e}"))?,
    };
    let target_norm_override = get_opt_f64(obj, "target_norm_override")?;
    let norm_rel_tol_override = get_opt_f64(obj, "norm_rel_tol_override")?;
    let conv_state_policy = match get_opt_str(obj, "conv_state_policy")? {
        None => ConvStatePolicy::ZeroScoutLeak,
        Some(s) => ConvStatePolicy::from_str_strict(s)?,
    };
    let injection_point = match get_opt_str(obj, "injection_point")? {
        None => SsmInjectionPoint::PostPrefillBlend,
        Some(s) => SsmInjectionPoint::from_str_strict(s)?,
    };
    let max_wire_bytes = get_opt_usize(obj, "max_wire_bytes")?;
    let wire_bytes_override = get_opt_usize(obj, "wire_bytes_override")?;
    let strict_digest = get_opt_bool(obj, "strict_digest")?.unwrap_or(false);
    let require_same_family_counterfactual =
        get_opt_bool(obj, "require_same_family_counterfactual")?.unwrap_or(false);
    let sender_snapshot =
        parse_snapshot_value(get_required(obj, "sender_snapshot")?, "sender_snapshot")?;
    let receiver_snapshot =
        parse_snapshot_value(get_required(obj, "receiver_snapshot")?, "receiver_snapshot")?;
    let injected_snapshot = match obj.get("injected_snapshot") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(parse_snapshot_value(v, "injected_snapshot")?),
    };
    Ok(SsmInjectionRequest {
        request_id,
        arm,
        alpha,
        placebo_seed,
        target_norm_override,
        norm_rel_tol_override,
        conv_state_policy,
        injection_point,
        max_wire_bytes,
        wire_bytes_override,
        strict_digest,
        require_same_family_counterfactual,
        sender_snapshot,
        receiver_snapshot,
        injected_snapshot,
    })
}

// ============================================================================
// 6. Deterministic JSON, Markdown, and SHA-256 Manifest Serialization
// ============================================================================

pub fn batch_jitter_report_to_json(rep: &BatchJitterAuditReport) -> String {
    let tiers_json: Vec<String> = rep
        .tiers
        .iter()
        .map(|t| {
            let codes: Vec<String> = t
                .tier_error_codes
                .iter()
                .map(|c| quote(c.as_str()))
                .collect();
            format!(
                concat!(
                    "{{\"tier\":{},\"batch_size\":{},\"total_tasks\":{},\"passed_tasks\":{},",
                    "\"pass_rate\":{},\"pass_rate_delta_vs_b1\":{},\"exact_match_vs_b1\":{},",
                    "\"divergent_tasks\":{},\"divergence_rate\":{},",
                    "\"b1_pass_tier_fail_regressions\":{},\"b1_fail_tier_pass_flips\":{},",
                    "\"max_abs_logit_diff\":{},\"mean_abs_logit_diff\":{},",
                    "\"tier_passed_gate\":{},\"tier_error_codes\":[{}]}}"
                ),
                quote(t.tier.as_str()),
                t.tier.batch_size(),
                t.total_tasks,
                t.passed_tasks,
                finite_f64(t.pass_rate),
                finite_f64(t.pass_rate_delta_vs_b1),
                t.exact_match_vs_b1,
                t.divergent_tasks,
                finite_f64(t.divergence_rate),
                t.b1_pass_tier_fail_regressions,
                t.b1_fail_tier_pass_flips,
                finite_f64(t.max_abs_logit_diff),
                finite_f64(t.mean_abs_logit_diff),
                t.tier_passed_gate,
                codes.join(",")
            )
        })
        .collect();
    let codes: Vec<String> = rep.error_codes.iter().map(|c| quote(c.as_str())).collect();
    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{}.batch-jitter.v1\",\n",
            "  \"run_id\": {},\n",
            "  \"model_digest\": {},\n",
            "  \"mamba_backend\": {},\n",
            "  \"mamba_ssm_cache_dtype\": {},\n",
            "  \"verdict\": {},\n",
            "  \"passed\": {},\n",
            "  \"recommended_max_concurrency\": {},\n",
            "  \"b1_pass_count\": {},\n",
            "  \"b1_total_tasks\": {},\n",
            "  \"error_codes\": [{}],\n",
            "  \"detail\": {},\n",
            "  \"audit_digest\": {},\n",
            "  \"tiers\": [{}]\n",
            "}}\n"
        ),
        MODULE_SCHEMA_PREFIX,
        quote(&rep.run_id),
        quote(&rep.model_digest),
        quote(&rep.mamba_backend),
        quote(&rep.mamba_ssm_cache_dtype),
        quote(rep.verdict.as_str()),
        rep.verdict.is_pass(),
        rep.recommended_max_concurrency.batch_size(),
        rep.b1_pass_count,
        rep.b1_total_tasks,
        codes.join(","),
        quote(&rep.detail),
        rep.audit_digest.to_json(),
        tiers_json.join(",")
    )
}

pub fn hot_reload_report_to_json(rep: &HotReloadBenchmarkReport) -> String {
    let modes_json: Vec<String> = rep
        .mode_summaries
        .iter()
        .map(|m| {
            format!(
                concat!(
                    "{{\"mode\":{},\"planned_trials\":{},\"accepted_trials\":{},\"failed_trials\":{},",
                    "\"p50_wall_ms\":{},\"p95_wall_ms\":{},\"max_wall_ms\":{},\"mean_wall_ms\":{},",
                    "\"parity_mismatch_count\":{},\"stale_incarnation_count\":{}}}"
                ),
                quote(m.mode.as_str()),
                m.planned_trials,
                m.accepted_trials,
                m.failed_trials,
                opt_f64(m.p50_wall_ms),
                opt_f64(m.p95_wall_ms),
                opt_f64(m.max_wall_ms),
                opt_f64(m.mean_wall_ms),
                m.parity_mismatch_count,
                m.stale_incarnation_count
            )
        })
        .collect();
    let codes: Vec<String> = rep.error_codes.iter().map(|c| quote(c.as_str())).collect();
    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{}.hot-reload.v1\",\n",
            "  \"run_id\": {},\n",
            "  \"verdict\": {},\n",
            "  \"passed\": {},\n",
            "  \"target_max_p95_ms\": {},\n",
            "  \"cold_p50_ms\": {},\n",
            "  \"delta_swap_p50_ms\": {},\n",
            "  \"delta_swap_p95_ms\": {},\n",
            "  \"speedup_vs_cold\": {},\n",
            "  \"error_codes\": [{}],\n",
            "  \"detail\": {},\n",
            "  \"benchmark_digest\": {},\n",
            "  \"mode_summaries\": [{}]\n",
            "}}\n"
        ),
        MODULE_SCHEMA_PREFIX,
        quote(&rep.run_id),
        quote(rep.verdict.as_str()),
        rep.verdict.is_pass(),
        finite_f64(rep.target_max_p95_ms),
        opt_f64(rep.cold_p50_ms),
        opt_f64(rep.delta_swap_p50_ms),
        opt_f64(rep.delta_swap_p95_ms),
        opt_f64(rep.speedup_vs_cold),
        codes.join(","),
        quote(&rep.detail),
        rep.benchmark_digest.to_json(),
        modes_json.join(",")
    )
}

pub fn ssm_receipt_to_json(rec: &SsmInjectionReceipt) -> String {
    let layers_json: Vec<String> = rec
        .layer_metrics
        .iter()
        .map(|l| {
            format!(
                concat!(
                    "{{\"layer_idx\":{},\"element_count\":{},\"wire_bytes\":{},",
                    "\"sender_l2_norm\":{},\"injected_l2_norm\":{},",
                    "\"receiver_pre_l2_norm\":{},\"receiver_post_l2_norm\":{},",
                    "\"norm_match_abs_err\":{},\"norm_match_rel_err\":{},",
                    "\"max_head_norm_match_rel_err\":{},\"sender_vs_injected_cosine\":{},",
                    "\"raw_tensor_sha256\":{},\"injected_state_digest\":{}}}"
                ),
                l.layer_idx,
                l.element_count,
                l.wire_bytes,
                finite_f64(l.sender_l2_norm),
                finite_f64(l.injected_l2_norm),
                finite_f64(l.receiver_pre_l2_norm),
                finite_f64(l.receiver_post_l2_norm),
                finite_f64(l.norm_match_abs_err),
                finite_f64(l.norm_match_rel_err),
                finite_f64(l.max_head_norm_match_rel_err),
                finite_f64(l.sender_vs_injected_cosine),
                opt_str(l.raw_tensor_sha256.as_deref()),
                l.injected_state_digest.to_json()
            )
        })
        .collect();
    let codes: Vec<String> = rec.error_codes.iter().map(|c| quote(c.as_str())).collect();
    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{}.ssm-state.v1\",\n",
            "  \"request_id\": {},\n",
            "  \"arm\": {},\n",
            "  \"alpha\": {},\n",
            "  \"conv_state_policy\": {},\n",
            "  \"injection_point\": {},\n",
            "  \"filler_tokens\": {},\n",
            "  \"filler_corpus_sha256\": {},\n",
            "  \"raw_tensor_sha256\": {},\n",
            "  \"verdict\": {},\n",
            "  \"valid\": {},\n",
            "  \"total_wire_bytes\": {},\n",
            "  \"max_wire_bytes\": {},\n",
            "  \"max_norm_match_abs_err\": {},\n",
            "  \"max_norm_match_rel_err\": {},\n",
            "  \"max_head_norm_match_rel_err\": {},\n",
            "  \"mean_sender_vs_injected_cosine\": {},\n",
            "  \"error_codes\": [{}],\n",
            "  \"detail\": {},\n",
            "  \"receipt_digest\": {},\n",
            "  \"layer_metrics\": [{}]\n",
            "}}\n"
        ),
        MODULE_SCHEMA_PREFIX,
        quote(&rec.request_id),
        quote(rec.arm.as_str()),
        finite_f64(rec.alpha),
        quote(rec.conv_state_policy.as_str()),
        quote(rec.injection_point.as_str()),
        rec.filler_tokens,
        opt_str(rec.filler_corpus_sha256.as_deref()),
        opt_str(rec.raw_tensor_sha256.as_deref()),
        quote(rec.verdict.as_str()),
        rec.verdict.is_valid(),
        rec.total_wire_bytes,
        opt_u64(rec.max_wire_bytes.map(|v| v as u64)),
        finite_f64(rec.max_norm_match_abs_err),
        finite_f64(rec.max_norm_match_rel_err),
        finite_f64(rec.max_head_norm_match_rel_err),
        finite_f64(rec.mean_sender_vs_injected_cosine),
        codes.join(","),
        quote(&rec.detail),
        rec.receipt_digest.to_json(),
        layers_json.join(",")
    )
}

pub fn inputs_json(report: &NemotronSsmRsiReport) -> String {
    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{}.inputs.v1\",\n",
            "  \"execution_class\": {},\n",
            "  \"synthetic_contract_fixture\": {},\n",
            "  \"nemotron_lightning_layers\": {},\n",
            "  \"nemotron_mamba2_layer_count\": {},\n",
            "  \"nemotron_attn_layer_count\": {},\n",
            "  \"batch_tiers\": [1, 4, 8],\n",
            "  \"hot_reload_target_p95_ms\": {},\n",
            "  \"ssm_norm_match_tol\": {}\n",
            "}}\n"
        ),
        MODULE_SCHEMA_PREFIX,
        quote(report.execution_class.as_str()),
        report.synthetic_contract_fixture,
        NEMOTRON_LIGHTNING_NUM_LAYERS,
        NEMOTRON_MAMBA2_LAYERS.len(),
        NEMOTRON_ATTN_LAYERS.len(),
        finite_f64(DEFAULT_HOT_RELOAD_TARGET_MS),
        finite_f64(SSM_NORM_MATCH_TOL),
    )
}

pub fn results_json(report: &NemotronSsmRsiReport) -> String {
    let ssm_arms: Vec<String> = report
        .ssm_arm_receipts
        .iter()
        .map(|r| ssm_receipt_to_json(r).trim().to_string())
        .collect();
    let filler_recs: Vec<String> = report
        .filler_survival_receipts
        .iter()
        .map(|r| ssm_receipt_to_json(r).trim().to_string())
        .collect();
    let controls: Vec<String> = report
        .negative_controls
        .iter()
        .map(|nc| {
            let obs: Vec<String> = nc.observed_error_codes.iter().map(|s| quote(s)).collect();
            format!(
                "{{\"case_id\":{},\"expected_error_code\":{},\"observed_error_codes\":[{}],\"outcome\":{},\"detail\":{}}}",
                quote(&nc.case_id),
                quote(&nc.expected_error_code),
                obs.join(","),
                quote(nc.outcome.as_str()),
                quote(&nc.detail)
            )
        })
        .collect();

    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{}.results.v1\",\n",
            "  \"execution_class\": {},\n",
            "  \"hardware_gate\": {},\n",
            "  \"synthetic_contract_fixture\": {},\n",
            "  \"batch_jitter_pass\": {},\n",
            "  \"batch_jitter_spark_r32_regression\": {},\n",
            "  \"hot_reload_benchmark\": {},\n",
            "  \"ssm_arm_receipts\": [{}],\n",
            "  \"filler_survival_receipts\": [{}],\n",
            "  \"negative_controls\": [{}]\n",
            "}}\n"
        ),
        MODULE_SCHEMA_PREFIX,
        quote(report.execution_class.as_str()),
        report.hardware_gate.to_json(),
        report.synthetic_contract_fixture,
        batch_jitter_report_to_json(&report.jitter_pass_report).trim(),
        batch_jitter_report_to_json(&report.jitter_spark_r32_regression_report).trim(),
        hot_reload_report_to_json(&report.hot_reload_report).trim(),
        ssm_arms.join(","),
        filler_recs.join(","),
        controls.join(","),
    )
}

pub fn summary_markdown(report: &NemotronSsmRsiReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# Nemotron-3.5-Lightning Hybrid Mamba-2 SSM & Dual-Spark RSI Contracts"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Execution class:** `{}`",
        report.execution_class.as_str()
    );
    let _ = writeln!(
        out,
        "- **Hardware gate:** `{}` (`{}`)",
        report.hardware_gate.status.as_str(),
        report.hardware_gate.target_hardware
    );
    let _ = writeln!(
        out,
        "- **Batch-jitter clean pass:** `{}` (recommended max concurrency: `batch_{}`)",
        report.jitter_pass_report.verdict.as_str(),
        report
            .jitter_pass_report
            .recommended_max_concurrency
            .batch_size()
    );
    let _ = writeln!(
        out,
        "- **Batch-jitter Spark r32 8x regression (`14/24 -> 9/24`):** `{}` (recommended max concurrency capped at `batch_{}`)",
        report.jitter_spark_r32_regression_report.verdict.as_str(),
        report
            .jitter_spark_r32_regression_report
            .recommended_max_concurrency
            .batch_size()
    );
    let _ = writeln!(
        out,
        "- **Delta hot-reload contract:** `{}` (delta p95=`{}` ms vs cold p50=`{}` ms, speedup=`{}`x)",
        report.hot_reload_report.verdict.as_str(),
        opt_f64(report.hot_reload_report.delta_swap_p95_ms),
        opt_f64(report.hot_reload_report.cold_p50_ms),
        opt_f64(report.hot_reload_report.speedup_vs_cold)
    );
    let _ = writeln!(
        out,
        "- **Mamba-2 SSM-state arms validated:** `{}/{}` (plus `{}` filler-survival receipts F in {{0, 32, 128}})",
        report
            .ssm_arm_receipts
            .iter()
            .filter(|r| r.verdict.is_valid())
            .count(),
        report.ssm_arm_receipts.len(),
        report.filler_survival_receipts.len()
    );
    let _ = writeln!(
        out,
        "- **Negative controls fail-closed:** `{}/{}`",
        report
            .negative_controls
            .iter()
            .filter(|c| c.outcome != OutcomeStatus::Accepted)
            .count(),
        report.negative_controls.len()
    );
    out
}

pub fn manifest_json(
    schema_tag: &str,
    inputs: &str,
    results: &str,
    summary: &str,
    extra_digest_label: Option<&str>,
    extra_digest_hex: Option<&str>,
) -> String {
    format!(
        concat!(
            "{{\n",
            "  \"schema\": \"{}.manifest.v1\",\n",
            "  \"mode\": {},\n",
            "  \"extra_digest_label\": {},\n",
            "  \"extra_digest_sha256\": {},\n",
            "  \"files\": [\n",
            "    {{\"name\": \"inputs.json\", \"sha256\": {}, \"bytes\": {}}},\n",
            "    {{\"name\": \"results.json\", \"sha256\": {}, \"bytes\": {}}},\n",
            "    {{\"name\": \"summary.md\", \"sha256\": {}, \"bytes\": {}}}\n",
            "  ]\n",
            "}}\n"
        ),
        MODULE_SCHEMA_PREFIX,
        quote(schema_tag),
        opt_str(extra_digest_label),
        opt_str(extra_digest_hex),
        quote(&sha256_hex(inputs.as_bytes())),
        inputs.len(),
        quote(&sha256_hex(results.as_bytes())),
        results.len(),
        quote(&sha256_hex(summary.as_bytes())),
        summary.len(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemotron_layer_topology_matches_52_layer_spec() {
        assert_eq!(NEMOTRON_MAMBA2_LAYERS.len(), 23);
        assert_eq!(NEMOTRON_ATTN_LAYERS.len(), 6);
        for l in NEMOTRON_MAMBA2_LAYERS {
            assert!(is_nemotron_mamba2_layer(l));
            assert!(!is_nemotron_attn_layer(l));
        }
        for l in NEMOTRON_ATTN_LAYERS {
            assert!(!is_nemotron_mamba2_layer(l));
            assert!(is_nemotron_attn_layer(l));
        }
        // MoE layer 1 is neither Mamba-2 nor Attention
        assert!(!is_nemotron_mamba2_layer(1));
        assert!(!is_nemotron_attn_layer(1));
        // Out of range layer rejected
        assert!(!is_nemotron_mamba2_layer(52));
    }

    #[test]
    fn default_harness_passes_and_rejects_all_negative_controls() {
        let rep = run_default_harness();
        assert_eq!(
            rep.jitter_pass_report.verdict,
            BatchJitterVerdict::PassDeterministic
        );
        assert_eq!(
            rep.jitter_pass_report.recommended_max_concurrency,
            BatchConcurrencyTier::B8
        );
        assert_eq!(
            rep.jitter_spark_r32_regression_report.verdict,
            BatchJitterVerdict::FailBatchJitterDivergence
        );
        assert_eq!(
            rep.jitter_spark_r32_regression_report
                .recommended_max_concurrency,
            BatchConcurrencyTier::B4
        );
        assert_eq!(
            rep.hot_reload_report.verdict,
            ReloadVerdict::PassUnderTarget
        );
        assert!(rep.hot_reload_report.delta_swap_p95_ms.unwrap_or(99_999.0) < 10_000.0);
        assert_eq!(rep.ssm_arm_receipts.len(), 6);
        for rec in &rep.ssm_arm_receipts {
            assert_eq!(rec.verdict, SsmContractVerdict::Valid, "{}", rec.request_id);
        }
        assert_eq!(rep.negative_controls.len(), 15);
        for nc in &rep.negative_controls {
            assert_ne!(nc.outcome, OutcomeStatus::Accepted, "{}", nc.case_id);
            assert!(
                nc.observed_error_codes
                    .iter()
                    .any(|c| c == &nc.expected_error_code),
                "case {} missing expected error {}",
                nc.case_id,
                nc.expected_error_code
            );
        }
    }

    #[test]
    fn per_head_placebo_preserves_heterogeneous_head_norms_and_varies_by_task() {
        let mut snap = synthetic_snapshot("s-het", "ep-alpha", &[44, 46], 0, 707);
        // Amplify head scales across 3 orders of magnitude (0.1, 1.0, 10.0, 100.0).
        for layer in &mut snap.layers {
            let head_elems = layer.head_dim * layer.state_dim;
            let scales = [0.1_f64, 1.0, 10.0, 100.0];
            for (h, &s) in scales.iter().enumerate() {
                for v in &mut layer.values[h * head_elems..(h + 1) * head_elems] {
                    *v *= s;
                }
            }
        }
        let placebo_a = placebo_shuffle_snapshot(&snap, 42).expect("placebo a");
        let mut snap_b = snap.clone();
        snap_b.episode_id = "ep-beta".into();
        let placebo_b = placebo_shuffle_snapshot(&snap_b, 42).expect("placebo b");

        // Same base seed on distinct episodes must produce distinct permutations!
        assert_ne!(placebo_a.layers[0].values, placebo_b.layers[0].values);

        for (orig_l, plac_l) in snap.layers.iter().zip(placebo_a.layers.iter()) {
            let orig_heads = orig_l.head_l2_norms().expect("orig heads");
            let plac_heads = plac_l.head_l2_norms().expect("plac heads");
            assert_eq!(orig_heads.len(), plac_heads.len());
            for (&oh, &ph) in orig_heads.iter().zip(plac_heads.iter()) {
                assert!(
                    relative_l2_err(ph, oh) <= 1e-12,
                    "per-head L2 norm drifted: orig={oh}, placebo={ph}"
                );
            }
            let cos = cosine_f64(&orig_l.values, &plac_l.values).expect("cos");
            assert!(cos.abs() < 0.5, "placebo should decorrelate: cos={cos}");
        }
    }

    #[test]
    fn conv_state_policy_and_pre_prefill_t0_zero_receiver_vs_zero_scout() {
        let sender = synthetic_snapshot("s-t0", "ep-1", &[44, 48], 0, 111);
        let mut zero_recv = synthetic_snapshot("r-t0", "ep-1", &[44, 48], 0, 222);
        for l in &mut zero_recv.layers {
            for v in &mut l.values {
                *v = 0.0;
            }
        }

        // Legal at PrePrefillT0
        let rec_t0 = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "t0-ok".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 1.0,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender.clone(),
            receiver_snapshot: zero_recv.clone(),
            injected_snapshot: None,
        });
        assert_eq!(rec_t0.verdict, SsmContractVerdict::Valid);
        assert_eq!(rec_t0.conv_state_policy, ConvStatePolicy::ZeroScoutLeak);
        assert_eq!(rec_t0.injection_point, SsmInjectionPoint::PrePrefillT0);
        assert_eq!(rec_t0.layer_metrics[0].receiver_pre_l2_norm, 0.0);
        assert!(
            relative_l2_err(
                rec_t0.layer_metrics[0].receiver_post_l2_norm,
                rec_t0.layer_metrics[0].sender_l2_norm
            ) <= 1e-12
        );

        // Illegal at PostPrefillBlend
        let rec_post = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "post-zero-reject".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::MatchedAllArms,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender,
            receiver_snapshot: zero_recv.clone(),
            injected_snapshot: None,
        });
        assert_eq!(rec_post.verdict, SsmContractVerdict::Rejected);
        assert!(rec_post.error_codes.contains(&SsmErrorCode::ZeroNormState));

        // Zero-norm incoming Scout sender is STILL rejected at PrePrefillT0
        let rec_zero_scout = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "t0-zero-scout-reject".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 1.0,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: zero_recv.clone(),
            receiver_snapshot: zero_recv,
            injected_snapshot: None,
        });
        assert_eq!(rec_zero_scout.verdict, SsmContractVerdict::Rejected);
        assert!(rec_zero_scout
            .error_codes
            .contains(&SsmErrorCode::ZeroNormState));
    }

    #[test]
    fn counterfactual_derangement_enforces_bijection_and_same_family_stratification() {
        let orig = vec!["e1".into(), "e2".into(), "e3".into(), "e4".into()];
        let good = vec!["e2".into(), "e1".into(), "e4".into(), "e3".into()];
        let fams = vec!["fA".into(), "fA".into(), "fB".into(), "fB".into()];

        assert!(validate_counterfactual_derangement(&orig, &good).is_ok());
        assert!(validate_stratified_counterfactual_derangement(
            &orig,
            &good,
            Some(&fams),
            Some(&fams)
        )
        .is_ok());

        // Fixed-point-free but all collapsed to one donor -> NOT a permutation!
        let collapsed = vec!["e2".into(), "e1".into(), "e1".into(), "e1".into()];
        assert_eq!(
            validate_counterfactual_derangement(&orig, &collapsed),
            Err(SsmErrorCode::CounterfactualNotPermutation)
        );

        // Cross-family bijection -> family mismatch!
        let cross_swap = vec!["e3".into(), "e4".into(), "e1".into(), "e2".into()];
        let cross_fams = vec!["fB".into(), "fB".into(), "fA".into(), "fA".into()];
        assert_eq!(
            validate_stratified_counterfactual_derangement(
                &orig,
                &cross_swap,
                Some(&fams),
                Some(&cross_fams)
            ),
            Err(SsmErrorCode::CounterfactualFamilyMismatch)
        );
    }

    #[test]
    fn full_scale_nemotron_35_summary_mode_and_strict_digest_guards() {
        let model_sha = format!("sha256:{}", sha256_hex(b"nemotron-3.5-real-pinned-weights"));
        let sender_raw_sha = sha256_hex(b"scout-23-layer-bf16-raw-bytes");
        let placebo_raw_sha = sha256_hex(b"placebo-23-layer-bf16-raw-bytes");
        let zero_recv_raw_sha = sha256_hex(b"patcher-t0-zero-bf16-raw-bytes");

        // All 23 Mamba-2 layers at live Nemotron-3.5 scale (64 x 64 x 128 = 524,288 elems/layer)
        let mut sender_layers = Vec::with_capacity(NEMOTRON_MAMBA2_LAYERS.len());
        let mut recv_layers = Vec::with_capacity(NEMOTRON_MAMBA2_LAYERS.len());
        let mut placebo_ok_layers = Vec::with_capacity(NEMOTRON_MAMBA2_LAYERS.len());
        let mut placebo_drift_layers = Vec::with_capacity(NEMOTRON_MAMBA2_LAYERS.len());

        for &layer_idx in &NEMOTRON_MAMBA2_LAYERS {
            let head_norms: Vec<f64> = (0..64)
                .map(|h| 1.5 + (h as f64) * 0.75 + (layer_idx as f64) * 0.1)
                .collect();
            let bf16_jitter_ok: Vec<f64> = head_norms.iter().map(|&n| n * 1.004).collect();
            let bf16_jitter_bad: Vec<f64> = head_norms.iter().map(|&n| n * 1.025).collect();
            sender_layers.push(Mamba2LayerStateSpec {
                layer_idx,
                num_heads: 64,
                head_dim: 64,
                state_dim: 128,
                dtype: SsmDtype::Bf16,
                values: Vec::new(),
                per_head_l2_norms: Some(head_norms),
                raw_tensor_sha256: Some(sha256_hex(format!("s-layer-{layer_idx}").as_bytes())),
            });
            recv_layers.push(Mamba2LayerStateSpec {
                layer_idx,
                num_heads: 64,
                head_dim: 64,
                state_dim: 128,
                dtype: SsmDtype::Bf16,
                values: Vec::new(),
                per_head_l2_norms: Some(vec![0.0; 64]),
                raw_tensor_sha256: Some(sha256_hex(format!("r-layer-{layer_idx}").as_bytes())),
            });
            placebo_ok_layers.push(Mamba2LayerStateSpec {
                layer_idx,
                num_heads: 64,
                head_dim: 64,
                state_dim: 128,
                dtype: SsmDtype::Bf16,
                values: Vec::new(),
                per_head_l2_norms: Some(bf16_jitter_ok),
                raw_tensor_sha256: Some(sha256_hex(format!("p-ok-layer-{layer_idx}").as_bytes())),
            });
            placebo_drift_layers.push(Mamba2LayerStateSpec {
                layer_idx,
                num_heads: 64,
                head_dim: 64,
                state_dim: 128,
                dtype: SsmDtype::Bf16,
                values: Vec::new(),
                per_head_l2_norms: Some(bf16_jitter_bad),
                raw_tensor_sha256: Some(sha256_hex(format!("p-bad-layer-{layer_idx}").as_bytes())),
            });
        }

        let sender = Mamba2StateSnapshot {
            snapshot_id: "live-scout-23l".into(),
            episode_id: "ep-live-1".into(),
            family_id: Some("p3_arith".into()),
            model_digest: model_sha.clone(),
            filler_tokens: 0,
            filler_corpus_sha256: None,
            raw_tensor_sha256: Some(sender_raw_sha.clone()),
            conv_state_sha256: Some(sha256_hex(b"zero-conv")),
            layers: sender_layers,
        };
        let recv = Mamba2StateSnapshot {
            snapshot_id: "live-recv-t0".into(),
            episode_id: "ep-live-1".into(),
            family_id: Some("p3_arith".into()),
            model_digest: model_sha.clone(),
            filler_tokens: 32,
            filler_corpus_sha256: Some(sha256_hex(b"filler-corpus-f32")),
            raw_tensor_sha256: Some(zero_recv_raw_sha),
            conv_state_sha256: Some(sha256_hex(b"zero-conv")),
            layers: recv_layers,
        };
        let placebo_ok = Mamba2StateSnapshot {
            snapshot_id: "live-placebo-bf16-ok".into(),
            episode_id: "ep-live-1".into(),
            family_id: Some("p3_arith".into()),
            model_digest: model_sha.clone(),
            filler_tokens: 0,
            filler_corpus_sha256: None,
            raw_tensor_sha256: Some(placebo_raw_sha),
            conv_state_sha256: Some(sha256_hex(b"zero-conv")),
            layers: placebo_ok_layers,
        };
        let placebo_bad = Mamba2StateSnapshot {
            snapshot_id: "live-placebo-bf16-drift".into(),
            episode_id: "ep-live-1".into(),
            family_id: Some("p3_arith".into()),
            model_digest: model_sha,
            filler_tokens: 0,
            filler_corpus_sha256: None,
            raw_tensor_sha256: Some(sha256_hex(b"placebo-bad-raw")),
            conv_state_sha256: Some(sha256_hex(b"zero-conv")),
            layers: placebo_drift_layers,
        };

        // 0.4% BF16 post-cast jitter passes BF16 relative tol (1e-2) across all 23 layers!
        let rec_ok = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "live-23l-bf16-placebo-ok".into(),
            arm: SsmInjectionArm::PlaceboNormMatched,
            alpha: 1.0,
            placebo_seed: 99,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender.clone(),
            receiver_snapshot: recv.clone(),
            injected_snapshot: Some(placebo_ok.clone()),
        });
        assert_eq!(rec_ok.verdict, SsmContractVerdict::Valid);
        assert_eq!(rec_ok.layer_metrics.len(), 23);
        assert_eq!(rec_ok.total_wire_bytes, 23 * 64 * 64 * 128 * 2);
        assert!(rec_ok.max_head_norm_match_rel_err > 0.003);
        assert!(rec_ok.max_head_norm_match_rel_err <= SSM_NORM_REL_TOL_BF16);

        // 2.5% drift exceeds BF16 relative tol -> E_SSM_NORM_MISMATCH
        let rec_drift = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "live-23l-bf16-placebo-drift".into(),
            arm: SsmInjectionArm::PlaceboNormMatched,
            alpha: 1.0,
            placebo_seed: 99,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender.clone(),
            receiver_snapshot: recv.clone(),
            injected_snapshot: Some(placebo_bad),
        });
        assert_eq!(rec_drift.verdict, SsmContractVerdict::Rejected);
        assert!(rec_drift.error_codes.contains(&SsmErrorCode::NormMismatch));

        // Identical raw_tensor_sha256 on placebo vs sender fails closed!
        let mut spoofed_placebo = placebo_ok;
        spoofed_placebo.raw_tensor_sha256 = Some(sender_raw_sha);
        let rec_spoof = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "live-placebo-spoof".into(),
            arm: SsmInjectionArm::PlaceboNormMatched,
            alpha: 1.0,
            placebo_seed: 99,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: None,
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender,
            receiver_snapshot: recv,
            injected_snapshot: Some(spoofed_placebo),
        });
        assert_eq!(rec_spoof.verdict, SsmContractVerdict::Rejected);
        assert!(rec_spoof.error_codes.contains(&SsmErrorCode::InvalidDigest));
    }

    #[test]
    fn signed_receipt_digest_binds_all_six_required_fields() {
        let sender = synthetic_snapshot("s-dig", "ep-1", &[44], 0, 10);
        let recv = synthetic_snapshot("r-dig", "ep-1", &[44], 32, 20);
        let base_req = SsmInjectionRequest {
            request_id: "digest-check".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: None,
            wire_bytes_override: Some(256),
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender,
            receiver_snapshot: recv,
            injected_snapshot: None,
        };
        let base_hex = execute_ssm_injection(&base_req).receipt_digest.hex;

        // 1. filler_tokens
        let mut r1 = base_req.clone();
        r1.receiver_snapshot.filler_tokens = 128;
        assert_ne!(execute_ssm_injection(&r1).receipt_digest.hex, base_hex);

        // 2. filler_corpus_sha256
        let mut r2 = base_req.clone();
        r2.receiver_snapshot.filler_corpus_sha256 = Some(sha256_hex(b"other-filler-corpus"));
        assert_ne!(execute_ssm_injection(&r2).receipt_digest.hex, base_hex);

        // 3. conv_state_policy
        let mut r3 = base_req.clone();
        r3.conv_state_policy = ConvStatePolicy::MatchedAllArms;
        assert_ne!(execute_ssm_injection(&r3).receipt_digest.hex, base_hex);

        // 4. injection_point
        let mut r4 = base_req.clone();
        r4.injection_point = SsmInjectionPoint::PrePrefillT0;
        assert_ne!(execute_ssm_injection(&r4).receipt_digest.hex, base_hex);

        // 5. wire_bytes
        let mut r5 = base_req.clone();
        r5.wire_bytes_override = Some(128);
        assert_ne!(execute_ssm_injection(&r5).receipt_digest.hex, base_hex);

        // 6. raw_tensor_sha256
        let mut r6 = base_req;
        r6.sender_snapshot.raw_tensor_sha256 = Some(sha256_hex(b"different-raw-tensor"));
        assert_ne!(execute_ssm_injection(&r6).receipt_digest.hex, base_hex);
    }

    #[test]
    fn equal_bandwidth_text_blend_with_zeros_and_wire_budget_parity() {
        let sender = synthetic_snapshot("s-arm", "ep-1", &[44, 48], 0, 51);
        let recv = synthetic_snapshot("r-arm", "ep-1", &[44, 48], 0, 52);

        // EqualBandwidthText within 256 B cap passes
        let ebt_ok = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ebt-ok".into(),
            arm: SsmInjectionArm::EqualBandwidthText,
            alpha: 0.0,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: Some(256),
            wire_bytes_override: Some(256),
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender.clone(),
            receiver_snapshot: recv.clone(),
            injected_snapshot: None,
        });
        assert_eq!(ebt_ok.verdict, SsmContractVerdict::Valid);
        assert_eq!(ebt_ok.total_wire_bytes, 256);

        // EqualBandwidthText exceeding 256 B cap fails closed with E_SSM_WIRE_BUDGET_EXCEEDED
        let ebt_over = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ebt-over".into(),
            arm: SsmInjectionArm::EqualBandwidthText,
            alpha: 0.0,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PrePrefillT0,
            max_wire_bytes: Some(256),
            wire_bytes_override: Some(257),
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender.clone(),
            receiver_snapshot: recv.clone(),
            injected_snapshot: None,
        });
        assert_eq!(ebt_over.verdict, SsmContractVerdict::Rejected);
        assert!(ebt_over
            .error_codes
            .contains(&SsmErrorCode::WireBudgetExceeded));

        // BlendWithZeros halves receiver norm at alpha=0.5 with zero wire bytes
        let bwz = execute_ssm_injection(&SsmInjectionRequest {
            request_id: "bwz-half".into(),
            arm: SsmInjectionArm::BlendWithZeros,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            norm_rel_tol_override: None,
            conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
            injection_point: SsmInjectionPoint::PostPrefillBlend,
            max_wire_bytes: Some(0),
            wire_bytes_override: None,
            strict_digest: true,
            require_same_family_counterfactual: false,
            sender_snapshot: sender,
            receiver_snapshot: recv,
            injected_snapshot: None,
        });
        assert_eq!(bwz.verdict, SsmContractVerdict::Valid);
        assert_eq!(bwz.total_wire_bytes, 0);
        for m in &bwz.layer_metrics {
            assert_eq!(m.injected_l2_norm, 0.0);
            assert!(
                relative_l2_err(m.receiver_post_l2_norm, 0.5 * m.receiver_pre_l2_norm) <= 1e-12
            );
        }
    }

    #[test]
    fn batch_jitter_accepts_output_token_ids_and_emits_typed_schema_error() {
        // 1. Clean B=1 vs B=4 observations using output_token_ids + max_abs_logit_diff + tier
        let clean_json = r#"{
            "run_id": "wave3-b1-b4-clean",
            "policy": {"require_all_tiers": false, "max_abs_logit_diff": 0.05},
            "observations": [
                {"task_id": "t0", "batch_size": 1, "tier": "b1", "output_token_ids": [28117, 99518, 1049], "passed": true, "max_abs_logit_diff": 0.0},
                {"task_id": "t1", "batch_size": 1, "tier": "b1", "output_token_ids": [1097, 1058, 1623], "passed": false, "max_abs_logit_diff": 0.0},
                {"task_id": "t0", "batch_size": 4, "tier": "b4", "output_token_ids": [28117, 99518, 1049], "passed": true, "max_abs_logit_diff": 0.01},
                {"task_id": "t1", "batch_size": 4, "tier": "b4", "output_token_ids": [1097, 1058, 1623], "passed": false, "max_abs_logit_diff": 0.02}
            ]
        }"#;
        let parsed = parse_batch_jitter_input_json(clean_json).expect("valid token-id payload");
        let rep = audit_batch_jitter(&parsed);
        assert_eq!(rep.verdict, BatchJitterVerdict::PassDeterministic);
        assert_eq!(rep.recommended_max_concurrency, BatchConcurrencyTier::B4);
        assert!(rep.error_codes.is_empty());

        // 2. Divergent B=4 observation using output_token_ids + max_abs_logit_diff
        let div_json = r#"{
            "run_id": "wave3-b1-b4-div",
            "policy": {"require_all_tiers": false},
            "observations": [
                {"task_id": "t0", "batch_size": 1, "tier": "b1", "output_token_ids": [1, 2, 3], "passed": true, "max_abs_logit_diff": 0.0},
                {"task_id": "t0", "batch_size": 4, "tier": "b4", "output_token_ids": [1, 2, 9], "passed": true, "max_abs_logit_diff": 1.375}
            ]
        }"#;
        let div_parsed = parse_batch_jitter_input_json(div_json).expect("valid divergent payload");
        let div_rep = audit_batch_jitter(&div_parsed);
        assert_eq!(
            div_rep.verdict,
            BatchJitterVerdict::FailBatchJitterDivergence
        );
        assert!(div_rep
            .error_codes
            .contains(&BatchJitterErrorCode::TokenDivergence));
        assert!(div_rep
            .error_codes
            .contains(&BatchJitterErrorCode::LogitMaxAbsExceeded));

        // 3. Schema failure emits typed E_JITTER_SCHEMA_INVALID receipt
        let bad_missing =
            r#"{"observations": [{"task_id": "t0", "batch_size": 1, "passed": true}]}"#;
        let err =
            parse_batch_jitter_input_json(bad_missing).expect_err("missing output digest/tokens");
        let err_rep = invalid_batch_jitter_schema_report(err);
        assert_eq!(err_rep.verdict, BatchJitterVerdict::InvalidInput);
        assert_eq!(
            err_rep.error_codes,
            vec![BatchJitterErrorCode::SchemaInvalid]
        );
        assert!(batch_jitter_report_to_json(&err_rep).contains("E_JITTER_SCHEMA_INVALID"));

        // 4. Conflicting batch_size vs tier fails closed
        let bad_conflict = r#"{"observations": [{"task_id": "t0", "batch_size": 1, "tier": "b4", "output_token_ids": [1], "passed": true}]}"#;
        let conflict_err = parse_batch_jitter_input_json(bad_conflict).expect_err("tier mismatch");
        assert!(conflict_err.contains("conflicting batch_size"));
    }
}
