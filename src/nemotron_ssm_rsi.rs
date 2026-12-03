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

use crate::json::{finite_f64, opt_f64, opt_str, quote, sha256_hex};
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
pub const MAX_RELOAD_TRIALS: usize = 1024;
pub const MAX_SSM_LAYERS: usize = 23;
pub const MAX_SSM_LAYER_ELEMENTS: usize = 16_384;

/// Default gate thresholds.
pub const DEFAULT_HOT_RELOAD_TARGET_MS: f64 = 10_000.0;
pub const DEFAULT_MAX_TOKEN_DIVERGENCE_RATE: f64 = 0.05;
pub const DEFAULT_MAX_PASS_RATE_DROP: f64 = 0.02;
pub const DEFAULT_MAX_ABS_LOGIT_DIFF: f64 = 1e-2;
pub const SSM_NORM_MATCH_TOL: f64 = 1e-4;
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
}

impl SsmInjectionArm {
    pub const ALL: [Self; 4] = [
        Self::None,
        Self::ActiveTransfer,
        Self::PlaceboNormMatched,
        Self::CounterfactualSwap,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ActiveTransfer => "active_transfer",
            Self::PlaceboNormMatched => "placebo_norm_matched",
            Self::CounterfactualSwap => "counterfactual_swap",
        }
    }

    pub fn from_str_strict(raw: &str) -> Result<Self, String> {
        match raw {
            "none" => Ok(Self::None),
            "active_transfer" => Ok(Self::ActiveTransfer),
            "placebo_norm_matched" => Ok(Self::PlaceboNormMatched),
            "counterfactual_swap" => Ok(Self::CounterfactualSwap),
            other => Err(format!("unknown SSM injection arm `{other}`")),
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
    LayerSetMismatch,
    ExcessiveInjectionGain,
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
            Self::LayerSetMismatch => "E_SSM_LAYER_SET_MISMATCH",
            Self::ExcessiveInjectionGain => "E_SSM_EXCESSIVE_INJECTION_GAIN",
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

/// Single Mamba-2 layer recurrent state tensor `(num_heads, head_dim, state_dim)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2LayerStateSpec {
    pub layer_idx: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub state_dim: usize,
    pub dtype: SsmDtype,
    pub values: Vec<f64>,
}

impl Mamba2LayerStateSpec {
    pub fn expected_elements(&self) -> Option<usize> {
        self.num_heads
            .checked_mul(self.head_dim)?
            .checked_mul(self.state_dim)
    }

    pub fn wire_bytes(&self) -> usize {
        self.values
            .len()
            .saturating_mul(self.dtype.bytes_per_element())
    }
}

/// Snapshot of one or more Nemotron-3.5-Lightning Mamba-2 recurrent states.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2StateSnapshot {
    pub snapshot_id: String,
    pub episode_id: String,
    pub model_digest: String,
    pub filler_tokens: usize,
    pub layers: Vec<Mamba2LayerStateSpec>,
}

/// Request to validate & apply a sender->receiver Mamba-2 SSM-state injection.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmInjectionRequest {
    pub request_id: String,
    pub arm: SsmInjectionArm,
    pub alpha: f64,
    pub placebo_seed: u64,
    pub target_norm_override: Option<f64>,
    pub sender_snapshot: Mamba2StateSnapshot,
    pub receiver_snapshot: Mamba2StateSnapshot,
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
    pub sender_vs_injected_cosine: f64,
    pub injected_state_digest: DigestRef,
}

/// Tamper-evident receipt from Mamba-2 SSM-state snapshot/inject validation.
#[derive(Debug, Clone, PartialEq)]
pub struct SsmInjectionReceipt {
    pub request_id: String,
    pub arm: SsmInjectionArm,
    pub alpha: f64,
    pub filler_tokens: usize,
    pub verdict: SsmContractVerdict,
    pub total_wire_bytes: usize,
    pub max_norm_match_abs_err: f64,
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
    if na <= 1e-12 || nb <= 1e-12 {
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

/// Validate that a snapshot targets only Nemotron-3.5-Lightning Mamba-2 layers with finite,
/// non-zero-norm, properly shaped tensors within hard capacity bounds.
pub fn validate_ssm_snapshot(snapshot: &Mamba2StateSnapshot) -> Result<(), Vec<SsmErrorCode>> {
    let mut errors = Vec::new();
    if snapshot.layers.is_empty() {
        errors.push(SsmErrorCode::EmptySnapshot);
        return Err(errors);
    }
    if snapshot.layers.len() > MAX_SSM_LAYERS {
        errors.push(SsmErrorCode::CapacityExceeded);
    }
    let mut seen = BTreeSet::new();
    for layer in &snapshot.layers {
        if !is_nemotron_mamba2_layer(layer.layer_idx) {
            push_unique(&mut errors, SsmErrorCode::NonMambaLayer);
        }
        if !seen.insert(layer.layer_idx) {
            push_unique(&mut errors, SsmErrorCode::DuplicateLayer);
        }
        let expected = layer.expected_elements();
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
            Ok(norm) if norm <= 1e-12 => push_unique(&mut errors, SsmErrorCode::ZeroNormState),
            Ok(_) => {}
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

/// Rescale a layer's values deterministically to match `target_l2_norm`.
pub fn norm_match_layer(
    layer: &Mamba2LayerStateSpec,
    target_l2_norm: f64,
) -> Result<Mamba2LayerStateSpec, SsmErrorCode> {
    if !target_l2_norm.is_finite() || target_l2_norm <= 0.0 {
        return Err(SsmErrorCode::NormMismatch);
    }
    let norm = l2_norm_f64(&layer.values)?;
    if norm <= 1e-12 {
        return Err(SsmErrorCode::ZeroNormState);
    }
    let scale = target_l2_norm / norm;
    let scaled: Vec<f64> = layer.values.iter().map(|&v| v * scale).collect();
    let new_norm = l2_norm_f64(&scaled)?;
    if (new_norm - target_l2_norm).abs() > SSM_NORM_MATCH_TOL {
        return Err(SsmErrorCode::NormMismatch);
    }
    Ok(Mamba2LayerStateSpec {
        layer_idx: layer.layer_idx,
        num_heads: layer.num_heads,
        head_dim: layer.head_dim,
        state_dim: layer.state_dim,
        dtype: layer.dtype,
        values: scaled,
    })
}

/// Construct a deterministic, per-layer norm-matched placebo control by applying a seeded
/// SplitMix64 Fisher-Yates shuffle + deterministic sign flip to break semantic alignment
/// while preserving exact per-layer L2 norm (`|norm(placebo) - norm(active)| <= 1e-4`).
pub fn placebo_shuffle_snapshot(
    snapshot: &Mamba2StateSnapshot,
    seed: u64,
) -> Result<Mamba2StateSnapshot, Vec<SsmErrorCode>> {
    validate_ssm_snapshot(snapshot)?;
    let mut rng = SplitMix64::new(seed ^ 0x517C_C1B7_2722_0A95);
    let mut shuffled_layers = Vec::with_capacity(snapshot.layers.len());
    for layer in &snapshot.layers {
        let orig_norm = l2_norm_f64(&layer.values).map_err(|e| vec![e])?;
        let mut vals = layer.values.clone();
        let n = vals.len();
        if n > 1 {
            for i in (1..n).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                vals.swap(i, j);
            }
        }
        // Apply deterministic balanced sign flip so constant/uniform states also decorrelate.
        for (idx, v) in vals.iter_mut().enumerate() {
            let bit = (rng.next_u64() ^ (idx as u64)) & 1;
            if bit == 1 {
                *v = -*v;
            }
        }
        let candidate = Mamba2LayerStateSpec {
            layer_idx: layer.layer_idx,
            num_heads: layer.num_heads,
            head_dim: layer.head_dim,
            state_dim: layer.state_dim,
            dtype: layer.dtype,
            values: vals,
        };
        let matched = norm_match_layer(&candidate, orig_norm).map_err(|e| vec![e])?;
        shuffled_layers.push(matched);
    }
    Ok(Mamba2StateSnapshot {
        snapshot_id: format!("{}-placebo-s{seed}", snapshot.snapshot_id),
        episode_id: snapshot.episode_id.clone(),
        model_digest: snapshot.model_digest.clone(),
        filler_tokens: snapshot.filler_tokens,
        layers: shuffled_layers,
    })
}

/// Validate a batch counterfactual swap schedule is a strict derangement (zero fixed points).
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
    Ok(())
}

fn compute_ssm_receipt_digest(
    req: &SsmInjectionRequest,
    verdict: SsmContractVerdict,
    error_codes: &[SsmErrorCode],
    total_wire_bytes: usize,
) -> DigestRef {
    let mut s = format!(
        "{}|{}|{}|{}|{}|{}|{}",
        req.request_id,
        req.arm.as_str(),
        finite_f64(req.alpha),
        req.sender_snapshot.episode_id,
        req.receiver_snapshot.episode_id,
        verdict.as_str(),
        total_wire_bytes,
    );
    for c in error_codes {
        s.push('|');
        s.push_str(c.as_str());
    }
    DigestRef::sha256(s.as_bytes())
}

/// Validate and execute a Mamba-2 SSM-state transfer under the specified control arm.
pub fn execute_ssm_injection(req: &SsmInjectionRequest) -> SsmInjectionReceipt {
    let mut errors = Vec::new();

    if !req.alpha.is_finite() || req.alpha < 0.0 || req.alpha > SSM_MAX_ALPHA {
        push_unique(&mut errors, SsmErrorCode::ExcessiveInjectionGain);
    }
    if let Some(target_norm) = req.target_norm_override {
        if !target_norm.is_finite() || target_norm <= 0.0 {
            push_unique(&mut errors, SsmErrorCode::NormMismatch);
        }
    }
    if let Err(sender_errs) = validate_ssm_snapshot(&req.sender_snapshot) {
        for e in sender_errs {
            push_unique(&mut errors, e);
        }
    }
    if let Err(recv_errs) = validate_ssm_snapshot(&req.receiver_snapshot) {
        for e in recv_errs {
            push_unique(&mut errors, e);
        }
    }
    if req.arm == SsmInjectionArm::CounterfactualSwap
        && req.sender_snapshot.episode_id == req.receiver_snapshot.episode_id
    {
        push_unique(&mut errors, SsmErrorCode::CounterfactualFixedPoint);
    }

    // Verify exact matching layer sets and tensor shapes between sender and receiver.
    let mut sender_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
    for l in &req.sender_snapshot.layers {
        sender_by_layer.insert(l.layer_idx, l);
    }
    let mut recv_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
    for l in &req.receiver_snapshot.layers {
        recv_by_layer.insert(l.layer_idx, l);
    }

    if sender_by_layer.len() != recv_by_layer.len() {
        push_unique(&mut errors, SsmErrorCode::LayerSetMismatch);
    } else {
        for (idx, sl) in &sender_by_layer {
            match recv_by_layer.get(idx) {
                None => push_unique(&mut errors, SsmErrorCode::LayerSetMismatch),
                Some(rl) => {
                    if sl.num_heads != rl.num_heads
                        || sl.head_dim != rl.head_dim
                        || sl.state_dim != rl.state_dim
                        || sl.values.len() != rl.values.len()
                    {
                        push_unique(&mut errors, SsmErrorCode::ShapeMismatch);
                    }
                }
            }
        }
    }

    if !errors.is_empty() {
        let verdict = SsmContractVerdict::Rejected;
        return SsmInjectionReceipt {
            request_id: req.request_id.clone(),
            arm: req.arm,
            alpha: req.alpha,
            filler_tokens: req.receiver_snapshot.filler_tokens,
            verdict,
            total_wire_bytes: 0,
            max_norm_match_abs_err: 0.0,
            mean_sender_vs_injected_cosine: 0.0,
            layer_metrics: Vec::new(),
            receipt_digest: compute_ssm_receipt_digest(req, verdict, &errors, 0),
            error_codes: errors,
            detail: "Mamba-2 SSM-state injection rejected by fail-closed contract checks".into(),
        };
    }

    // Prepare effective incoming state according to the exhaustive SsmInjectionArm enum.
    let prepared_incoming: Mamba2StateSnapshot = match req.arm {
        SsmInjectionArm::None => req.receiver_snapshot.clone(),
        SsmInjectionArm::ActiveTransfer | SsmInjectionArm::CounterfactualSwap => {
            req.sender_snapshot.clone()
        }
        SsmInjectionArm::PlaceboNormMatched => {
            match placebo_shuffle_snapshot(&req.sender_snapshot, req.placebo_seed) {
                Ok(snap) => snap,
                Err(errs) => {
                    let verdict = SsmContractVerdict::Rejected;
                    return SsmInjectionReceipt {
                        request_id: req.request_id.clone(),
                        arm: req.arm,
                        alpha: req.alpha,
                        filler_tokens: req.receiver_snapshot.filler_tokens,
                        verdict,
                        total_wire_bytes: 0,
                        max_norm_match_abs_err: 0.0,
                        mean_sender_vs_injected_cosine: 0.0,
                        layer_metrics: Vec::new(),
                        receipt_digest: compute_ssm_receipt_digest(req, verdict, &errs, 0),
                        error_codes: errs,
                        detail: "failed to construct norm-matched placebo snapshot".into(),
                    };
                }
            }
        }
    };

    let mut incoming_by_layer: BTreeMap<usize, &Mamba2LayerStateSpec> = BTreeMap::new();
    for l in &prepared_incoming.layers {
        incoming_by_layer.insert(l.layer_idx, l);
    }

    let mut metrics = Vec::with_capacity(sender_by_layer.len());
    let mut total_wire_bytes = 0usize;
    let mut max_norm_err = 0.0_f64;
    let mut sum_cos = 0.0_f64;

    for (layer_idx, sender_l) in &sender_by_layer {
        let (Some(recv_l), Some(inc_raw)) = (
            recv_by_layer.get(layer_idx),
            incoming_by_layer.get(layer_idx),
        ) else {
            push_unique(&mut errors, SsmErrorCode::LayerSetMismatch);
            break;
        };

        let sender_norm = match l2_norm_f64(&sender_l.values) {
            Ok(n) => n,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };
        let recv_pre_norm = match l2_norm_f64(&recv_l.values) {
            Ok(n) => n,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };

        let target_norm = req.target_norm_override.unwrap_or(sender_norm);
        let inc_matched = match req.arm {
            SsmInjectionArm::None => (*recv_l).clone(),
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => match norm_match_layer(inc_raw, target_norm) {
                Ok(m) => m,
                Err(e) => {
                    push_unique(&mut errors, e);
                    break;
                }
            },
        };

        let inc_norm = match l2_norm_f64(&inc_matched.values) {
            Ok(n) => n,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };

        let norm_err = match req.arm {
            SsmInjectionArm::None => 0.0,
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => (inc_norm - target_norm).abs(),
        };
        if norm_err > SSM_NORM_MATCH_TOL {
            push_unique(&mut errors, SsmErrorCode::NormMismatch);
            break;
        }
        if norm_err > max_norm_err {
            max_norm_err = norm_err;
        }

        let effective_alpha = match req.arm {
            SsmInjectionArm::None => 0.0,
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => req.alpha,
        };
        let blended: Vec<f64> = recv_l
            .values
            .iter()
            .zip(inc_matched.values.iter())
            .map(|(&r, &i)| (1.0 - effective_alpha) * r + effective_alpha * i)
            .collect();
        let recv_post_norm = match l2_norm_f64(&blended) {
            Ok(n) => n,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };

        let cos = match cosine_f64(&sender_l.values, &inc_matched.values) {
            Ok(c) => c,
            Err(e) => {
                push_unique(&mut errors, e);
                break;
            }
        };
        sum_cos += cos;

        let wire_bytes = match req.arm {
            SsmInjectionArm::None => 0,
            SsmInjectionArm::ActiveTransfer
            | SsmInjectionArm::PlaceboNormMatched
            | SsmInjectionArm::CounterfactualSwap => inc_matched.wire_bytes(),
        };
        total_wire_bytes = total_wire_bytes.saturating_add(wire_bytes);

        metrics.push(SsmLayerInjectionMetrics {
            layer_idx: *layer_idx,
            element_count: inc_matched.values.len(),
            wire_bytes,
            sender_l2_norm: sender_norm,
            injected_l2_norm: inc_norm,
            receiver_pre_l2_norm: recv_pre_norm,
            receiver_post_l2_norm: recv_post_norm,
            norm_match_abs_err: norm_err,
            sender_vs_injected_cosine: cos,
            injected_state_digest: layer_values_digest(
                *layer_idx,
                inc_matched.dtype,
                &inc_matched.values,
            ),
        });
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
            "validated {} Mamba-2 layer(s) under arm={} (wire_bytes={}, max_norm_err={})",
            metrics.len(),
            req.arm.as_str(),
            total_wire_bytes,
            finite_f64(max_norm_err)
        ),
        SsmContractVerdict::Rejected => "SSM-state norm-matching or injection failed".into(),
    };

    SsmInjectionReceipt {
        request_id: req.request_id.clone(),
        arm: req.arm,
        alpha: req.alpha,
        filler_tokens: req.receiver_snapshot.filler_tokens,
        verdict,
        total_wire_bytes,
        max_norm_match_abs_err: max_norm_err,
        mean_sender_vs_injected_cosine: mean_cos,
        layer_metrics: metrics,
        receipt_digest: compute_ssm_receipt_digest(req, verdict, &errors, total_wire_bytes),
        error_codes: errors,
        detail,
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
    for _ in 0..(num_heads * head_dim * state_dim) {
        values.push(rng.next_f64_signed());
    }
    Mamba2LayerStateSpec {
        layer_idx,
        num_heads,
        head_dim,
        state_dim,
        dtype: SsmDtype::Fp16,
        values,
    }
}

fn synthetic_snapshot(
    snapshot_id: &str,
    episode_id: &str,
    layers: &[usize],
    filler_tokens: usize,
    seed: u64,
) -> Mamba2StateSnapshot {
    Mamba2StateSnapshot {
        snapshot_id: snapshot_id.into(),
        episode_id: episode_id.into(),
        model_digest: "sha256:nemotron-3.5-lightning-30b-a3b-bf16-pinned".into(),
        filler_tokens,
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
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-active".into(),
            arm: SsmInjectionArm::ActiveTransfer,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-placebo-norm-matched".into(),
            arm: SsmInjectionArm::PlaceboNormMatched,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
        }),
        execute_ssm_injection(&SsmInjectionRequest {
            request_id: "ssm-arm-counterfactual-swap".into(),
            arm: SsmInjectionArm::CounterfactualSwap,
            alpha: 0.5,
            placebo_seed: 42,
            target_norm_override: None,
            sender_snapshot: sender_ep2.clone(),
            receiver_snapshot: recv_ep1.clone(),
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
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_f,
        }));
    }

    // 10 executable fail-closed negative controls verifying exact E_* error codes.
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
            sender_snapshot: bad_snap.clone(),
            receiver_snapshot: bad_snap,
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
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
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
            sender_snapshot: sender_ep1.clone(),
            receiver_snapshot: recv_ep1.clone(),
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
        let mut bad_sender = sender_ep1;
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
            sender_snapshot: bad_sender,
            receiver_snapshot: recv_ep1,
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
        let task_id = get_str(o, "task_id")?.to_string();
        let batch_size = get_usize(o, "batch_size")?;
        let tier = BatchConcurrencyTier::from_batch_size(batch_size)?;
        let output_sha256 = get_str(o, "output_sha256")?.to_string();
        let passed = get_bool(o, "passed")?;
        let max_abs_logit_diff_vs_b1 = get_opt_f64(o, "max_abs_logit_diff_vs_b1")?.unwrap_or(0.0);
        let first_divergent_token_idx = get_opt_usize(o, "first_divergent_token_idx")?;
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
    let model_digest = get_opt_str(obj, "model_digest")?
        .unwrap_or("sha256:unspecified")
        .to_string();
    let filler_tokens = get_opt_usize(obj, "filler_tokens")?.unwrap_or(0);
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
        let vals_arr = get_required(l, "values")?.as_array()?;
        let mut values = Vec::with_capacity(vals_arr.len());
        for (vi, vv) in vals_arr.iter().enumerate() {
            values.push(
                vv.as_f64()
                    .map_err(|e| format!("{label}.layers[{idx}].values[{vi}]: {e}"))?,
            );
        }
        layers.push(Mamba2LayerStateSpec {
            layer_idx,
            num_heads,
            head_dim,
            state_dim,
            dtype,
            values,
        });
    }
    Ok(Mamba2StateSnapshot {
        snapshot_id,
        episode_id,
        model_digest,
        filler_tokens,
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
    let placebo_seed = get_opt_usize(obj, "placebo_seed")?.unwrap_or(42) as u64;
    let target_norm_override = get_opt_f64(obj, "target_norm_override")?;
    let sender_snapshot =
        parse_snapshot_value(get_required(obj, "sender_snapshot")?, "sender_snapshot")?;
    let receiver_snapshot =
        parse_snapshot_value(get_required(obj, "receiver_snapshot")?, "receiver_snapshot")?;
    Ok(SsmInjectionRequest {
        request_id,
        arm,
        alpha,
        placebo_seed,
        target_norm_override,
        sender_snapshot,
        receiver_snapshot,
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
                    "\"norm_match_abs_err\":{},\"sender_vs_injected_cosine\":{},",
                    "\"injected_state_digest\":{}}}"
                ),
                l.layer_idx,
                l.element_count,
                l.wire_bytes,
                finite_f64(l.sender_l2_norm),
                finite_f64(l.injected_l2_norm),
                finite_f64(l.receiver_pre_l2_norm),
                finite_f64(l.receiver_post_l2_norm),
                finite_f64(l.norm_match_abs_err),
                finite_f64(l.sender_vs_injected_cosine),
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
            "  \"filler_tokens\": {},\n",
            "  \"verdict\": {},\n",
            "  \"valid\": {},\n",
            "  \"total_wire_bytes\": {},\n",
            "  \"max_norm_match_abs_err\": {},\n",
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
        rec.filler_tokens,
        quote(rec.verdict.as_str()),
        rec.verdict.is_valid(),
        rec.total_wire_bytes,
        finite_f64(rec.max_norm_match_abs_err),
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
        assert_eq!(rep.ssm_arm_receipts.len(), 4);
        for rec in &rep.ssm_arm_receipts {
            assert_eq!(rec.verdict, SsmContractVerdict::Valid);
        }
        assert_eq!(rep.negative_controls.len(), 10);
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
}
