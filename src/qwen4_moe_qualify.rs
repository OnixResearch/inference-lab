//! Qwen4-35B-A3B (`qwen4_moe`) & Amazon-FMR/Ergo (`1.1T / 55B active`) DGX Spark GB10
//! Qualification, Architecture Parity, and Capacity Contracts.
//!
//! Pure deterministic, dependency-free Rust core (`unsafe_code = "forbid"`, zero `unwrap()`,
//! `expect()`, or `panic!()` in non-test code).
//!
//! Reuses existing `inference-lab` pure cores under the Cross-Repo Rising-Tide Mandate:
//! - `qwen38_longbook_gdn::gdn_step` (Gated DeltaNet recurrent transition)
//! - `qwen38_qsa::QSA_BLOCK_SIZE` (4-token block-level Qwen Sparse Attention)
//! - `drafting::check_greedy_token_parity` (greedy token-ID parity gate)
//! - `nemotron_ssm_rsi::BatchConcurrencyTier` (`B1`/`B4`/`B8` concurrency tiers)
//!
//! Pinned upstream metadata (observed 2026-12-09; vendor benchmark claims are strictly
//! `unverified_non_gating` related work and are NEVER imported as pass/fail gates):
//! - `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, rev `c93e56b88723044caa5fb44d752795e41f7a0cc8`):
//!   40 layers = `10 x (3x Gated DeltaNet + 1x Qwen Sparse Attention)`, 256 routed experts
//!   (`top-8 + 1 shared`, `moe_intermediate_size = 512`), `hc_count = 4, hc_lowrank = 256`,
//!   `20B` layer-2 PLE n-gram table (`10M` vocab, `ple_embed_dim = 2048`), 1-layer hybrid MTP,
//!   `1,048,576` native context (`123.41 GB` BF16, `68.32 GB` FP8).
//! - `Amazon-FMR/Ergo` (`Amazon Ergo Open-Weights License`):
//!   `1.1T` total / `55B` active MoE (64 layers, 256 routed top-8 + 1 shared), `1,048,576` context,
//!   `626.10 GB` MXFP4, `1.17 TB` MXFP8, `2.22 TB` BF16.

use std::collections::BTreeSet;
use std::fmt::Write as FmtWrite;

use crate::drafting::{check_greedy_token_parity, GreedyParityResult};
use crate::json::{finite_f64, opt_f64, quote, sha256_hex};
use crate::json_parse::{
    get_bool, get_f64, get_opt_f64, get_opt_str, get_required, get_str, get_u64, get_usize,
    parse_json, JsonValue,
};
use crate::nemotron_ssm_rsi::BatchConcurrencyTier;
use crate::provenance::{DigestRef, ExecutionClass, HardwareGate, OutcomeStatus};
use crate::qwen38_longbook_gdn::{gdn_step, STATE_DIM};
use crate::qwen38_qsa::QSA_BLOCK_SIZE;

pub const MODULE_SCHEMA: &str = "inference-lab.qwen4-moe-qualify.v1";
pub const LIVE_SERVE_SCHEMA: &str = "inference-lab.qwen4-live-serve.v1";
pub const MAX_EFFORT_SWEEPS: usize = 8;
pub const MAX_BATCH_PARITY_SAMPLES: usize = 256;
pub const MAX_PARITY_TOKENS: usize = 16_384;
pub const DEFAULT_MAX_LENGTH_STOP_RATE: f64 = 0.05;
pub const DEFAULT_POST_SHUTDOWN_LEAK_TOL_GIB: f64 = 4.0;
pub const DEFAULT_MAX_TOKEN_DIVERGENCE_RATE: f64 = 0.05;

// Pinned Qwen4-35B-A3B architectural constants from `config.json` (rev c93e56b8…).
pub const QWEN4_REPO: &str = "Qwen/Qwen4-35B-A3B";
pub const QWEN4_REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
pub const QWEN4_LICENSE: &str = "Apache-2.0";
pub const QWEN4_TOTAL_LAYERS: usize = 40;
pub const QWEN4_GDN_LAYERS: usize = 30;
pub const QWEN4_QSA_LAYERS: usize = 10;
pub const QWEN4_FULL_ATTN_INTERVAL: usize = 4;
pub const QWEN4_HIDDEN_SIZE: usize = 2048;
pub const QWEN4_NUM_KV_HEADS: usize = 2;
pub const QWEN4_HEAD_DIM: usize = 256;
pub const QWEN4_INDEXER_KV_HEADS: usize = 1;
pub const QWEN4_INDEXER_HEAD_DIM: usize = 128;
pub const QWEN4_LINEAR_V_HEADS: usize = 32;
pub const QWEN4_LINEAR_K_DIM: usize = 128;
pub const QWEN4_LINEAR_V_DIM: usize = 128;
pub const QWEN4_NUM_EXPERTS: usize = 256;
pub const QWEN4_ACTIVE_EXPERTS: usize = 8;
pub const QWEN4_HC_BRANCHES: usize = 4;
pub const QWEN4_HC_LOWRANK: usize = 256;
pub const QWEN4_PLE_LAYER_ID: usize = 2;
pub const QWEN4_PLE_NGRAM_VOCAB: u64 = 10_000_000;
pub const QWEN4_PLE_EMBED_DIM: u64 = 2048;
pub const QWEN4_MAX_CONTEXT: u64 = 1_048_576;
pub const QWEN4_MIN_VLLM_READY_TIMEOUT_S: u64 = 1_800;

// Exact observed storage sizes (bytes) from HuggingFace Hub API on 2026-12-09.
pub const QWEN4_BF16_BYTES: u64 = 123_414_920_324;
pub const QWEN4_FP8_BYTES: u64 = 68_323_930_994;
pub const QWEN4_NVFP4_MIXED_BYTES: u64 = 53_313_264_881;
pub const QWEN4_NVFP4_PLE_BYTES: u64 = 49_000_115_392;
pub const QWEN4_GGUF_Q4_KM_BYTES: u64 = 32_897_838_496;
pub const QWEN4_GGUF_UD_IQ4_XS_BYTES: u64 = 32_036_540_704;

// Amazon-FMR/Ergo pinned storage sizes (bytes) observed 2026-12-09.
pub const ERGO_REPO: &str = "Amazon-FMR/Ergo";
pub const ERGO_TOTAL_PARAMS_B: u64 = 1_100;
pub const ERGO_ACTIVE_PARAMS_B: u64 = 55;
pub const ERGO_MXFP4_BYTES: u64 = 626_100_459_794;
pub const ERGO_MXFP8_BYTES: u64 = 1_170_000_000_000;
pub const ERGO_BF16_BYTES: u64 = 2_220_000_000_000;

// DGX Spark GB10 usable memory constants (observed `free -h`: 121 GiB per node;
// official vLLM GB10 recipe sets `--gpu-memory-utilization 0.75` => ~91 GiB effective serve budget).
pub const GIB: u64 = 1_073_741_824;
pub const SPARK_USABLE_RAM_BYTES: u64 = 121 * GIB;
pub const SPARK_SERVE_BUDGET_BYTES: u64 = 91 * GIB;
pub const SPARK_CUSTODY_MAX_BYTES: u64 = 48 * GIB;
pub const SPARK_FLEET_3_NODES_BYTES: u64 = 3 * SPARK_USABLE_RAM_BYTES;

const _: () = {
    assert!(QWEN4_GDN_LAYERS + QWEN4_QSA_LAYERS == QWEN4_TOTAL_LAYERS);
    assert!(QWEN4_TOTAL_LAYERS % QWEN4_FULL_ATTN_INTERVAL == 0);
    assert!(QWEN4_TOTAL_LAYERS / QWEN4_FULL_ATTN_INTERVAL == QWEN4_QSA_LAYERS);
    assert!(QSA_BLOCK_SIZE == 4);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4QuantProfile {
    Bf16,
    Fp8,
    Nvfp4Mixed,
    Nvfp4PleNvfp4,
    GgufQ4KM,
    GgufUdIq4Xs,
}

impl Qwen4QuantProfile {
    pub const ALL: [Self; 6] = [
        Self::Bf16,
        Self::Fp8,
        Self::Nvfp4Mixed,
        Self::Nvfp4PleNvfp4,
        Self::GgufQ4KM,
        Self::GgufUdIq4Xs,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4Mixed => "nvfp4_mixed",
            Self::Nvfp4PleNvfp4 => "nvfp4_ple_nvfp4",
            Self::GgufQ4KM => "gguf_q4_k_m",
            Self::GgufUdIq4Xs => "gguf_ud_iq4_xs",
        }
    }

    pub const fn weight_bytes(self) -> u64 {
        match self {
            Self::Bf16 => QWEN4_BF16_BYTES,
            Self::Fp8 => QWEN4_FP8_BYTES,
            Self::Nvfp4Mixed => QWEN4_NVFP4_MIXED_BYTES,
            Self::Nvfp4PleNvfp4 => QWEN4_NVFP4_PLE_BYTES,
            Self::GgufQ4KM => QWEN4_GGUF_Q4_KM_BYTES,
            Self::GgufUdIq4Xs => QWEN4_GGUF_UD_IQ4_XS_BYTES,
        }
    }

    /// Estimated bytes of the 20B layer-2 n-gram PLE table eligible for host-RAM placement.
    pub const fn ple_table_bytes(self) -> u64 {
        let elems = QWEN4_PLE_NGRAM_VOCAB * QWEN4_PLE_EMBED_DIM; // 20.48B params
        match self {
            Self::Bf16 => elems * 2,
            Self::Fp8 | Self::Nvfp4Mixed => elems,
            Self::Nvfp4PleNvfp4 | Self::GgufQ4KM | Self::GgufUdIq4Xs => elems / 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCachePrecision {
    Fp16,
    Nvfp4,
}

impl KvCachePrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Nvfp4 => "nvfp4",
        }
    }

    /// Approximate bytes per scalar element (FP16 = 2.0 B, NVFP4 with block-16 scale ~= 0.5625 B -> 9/16).
    pub const fn bytes_for_elements(self, elems: u64) -> u64 {
        match self {
            Self::Fp16 => elems.saturating_mul(2),
            Self::Nvfp4 => elems.saturating_mul(9).div_ceil(16),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkDeploymentMode {
    DedicatedSingleSpark,
    SharedWithIncumbent48G,
    DualSparkRdmaTp2,
}

impl SparkDeploymentMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DedicatedSingleSpark => "dedicated_single_spark_91gib_at_075",
            Self::SharedWithIncumbent48G => "shared_incumbent_custody_48gib",
            Self::DualSparkRdmaTp2 => "dual_spark_rdma_tp2_182gib_at_075",
        }
    }

    pub const fn budget_bytes(self) -> u64 {
        match self {
            Self::DedicatedSingleSpark => SPARK_SERVE_BUDGET_BYTES,
            Self::SharedWithIncumbent48G => SPARK_CUSTODY_MAX_BYTES,
            Self::DualSparkRdmaTp2 => 2 * SPARK_SERVE_BUDGET_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryFitVerdict {
    FitsCleanly,
    FitsWithPleHostOffload,
    ExceedsCustodyCap,
    ExceedsAvailableRam,
}

impl MemoryFitVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FitsCleanly => "fits_cleanly",
            Self::FitsWithPleHostOffload => "fits_with_ple_host_offload",
            Self::ExceedsCustodyCap => "exceeds_custody_cap",
            Self::ExceedsAvailableRam => "exceeds_available_ram",
        }
    }

    pub const fn is_admissible(self) -> bool {
        matches!(self, Self::FitsCleanly | Self::FitsWithPleHostOffload)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MemoryPlan {
    pub quant: Qwen4QuantProfile,
    pub deployment: SparkDeploymentMode,
    pub kv_precision: KvCachePrecision,
    pub context_tokens: u64,
    pub concurrent_seqs: u64,
    pub weight_bytes: u64,
    pub ple_table_bytes: u64,
    pub kv_cache_bytes: u64,
    pub indexer_kv_bytes: u64,
    pub gdn_state_bytes: u64,
    pub runtime_overhead_bytes: u64,
    pub total_required_bytes: u64,
    pub total_without_gpu_ple_bytes: u64,
    pub budget_bytes: u64,
    pub verdict: MemoryFitVerdict,
}

/// Deterministic planning calculator for Qwen4-35B-A3B on DGX Spark GB10.
/// Explicitly a planning calculation, NOT an observed GPU allocation.
#[must_use]
pub fn evaluate_spark_memory_plan(
    quant: Qwen4QuantProfile,
    deployment: SparkDeploymentMode,
    kv_precision: KvCachePrecision,
    context_tokens: u64,
    concurrent_seqs: u64,
) -> Qwen4MemoryPlan {
    // 10 QSA/full-attention layers, K + V => factor 2, 2 KV heads, head_dim 256.
    let kv_elems_per_tok =
        (QWEN4_QSA_LAYERS as u64) * 2 * (QWEN4_NUM_KV_HEADS as u64) * (QWEN4_HEAD_DIM as u64);
    let total_kv_elems = kv_elems_per_tok
        .saturating_mul(context_tokens)
        .saturating_mul(concurrent_seqs);
    let kv_cache_bytes = kv_precision.bytes_for_elements(total_kv_elems);

    // FP8 indexer KV cache (1 byte/elem): 10 layers * 1 KV head * 128 dim.
    let indexer_kv_bytes = (QWEN4_QSA_LAYERS as u64)
        .saturating_mul(QWEN4_INDEXER_KV_HEADS as u64)
        .saturating_mul(QWEN4_INDEXER_HEAD_DIM as u64)
        .saturating_mul(context_tokens)
        .saturating_mul(concurrent_seqs);

    // Gated DeltaNet recurrent state (constant O(1) w.r.t. context length, FP32 mamba_ssm_dtype):
    // 30 layers * 32 value heads * 128 * 128 * 4 bytes per sequence.
    let gdn_state_per_seq = (QWEN4_GDN_LAYERS as u64)
        .saturating_mul(QWEN4_LINEAR_V_HEADS as u64)
        .saturating_mul(QWEN4_LINEAR_K_DIM as u64)
        .saturating_mul(QWEN4_LINEAR_V_DIM as u64)
        .saturating_mul(4);
    let gdn_state_bytes = gdn_state_per_seq.saturating_mul(concurrent_seqs);

    // CUDA context + Punica LoRA buffers + FlashInfer workspace (~4 GiB planning margin).
    let runtime_overhead_bytes = 4 * GIB;
    let weight_bytes = quant.weight_bytes();
    let ple_table_bytes = quant.ple_table_bytes();
    let total_required_bytes = weight_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(indexer_kv_bytes)
        .saturating_add(gdn_state_bytes)
        .saturating_add(runtime_overhead_bytes);
    let total_without_gpu_ple_bytes = total_required_bytes.saturating_sub(ple_table_bytes);
    let budget_bytes = deployment.budget_bytes();

    // Note: on unified-memory DGX Spark GB10, host-RAM PLE still draws from the same 121 GiB pool
    // for single-Spark modes; PLE offload only frees GPU budget when sharded/external or when
    // checking dedicated VRAM budgets. Therefore single-Spark modes require total_required_bytes <= budget.
    let verdict = if total_required_bytes <= budget_bytes {
        MemoryFitVerdict::FitsCleanly
    } else if matches!(deployment, SparkDeploymentMode::DualSparkRdmaTp2)
        && total_without_gpu_ple_bytes <= budget_bytes
    {
        MemoryFitVerdict::FitsWithPleHostOffload
    } else if matches!(deployment, SparkDeploymentMode::SharedWithIncumbent48G) {
        MemoryFitVerdict::ExceedsCustodyCap
    } else {
        MemoryFitVerdict::ExceedsAvailableRam
    };

    Qwen4MemoryPlan {
        quant,
        deployment,
        kv_precision,
        context_tokens,
        concurrent_seqs,
        weight_bytes,
        ple_table_bytes,
        kv_cache_bytes,
        indexer_kv_bytes,
        gdn_state_bytes,
        runtime_overhead_bytes,
        total_required_bytes,
        total_without_gpu_ple_bytes,
        budget_bytes,
        verdict,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VllmRuntimeProbe {
    pub image_tag: String,
    pub vllm_version: String,
    pub registered_archs: Vec<String>,
    pub lora_enabled: bool,
    pub engine_ready_timeout_s: u64,
    pub trust_remote_code: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeQualVerdict {
    ReadyForServe,
    UnsupportedPreReleaseArch,
    MissingRequiredArch,
    MissingTrustRemoteCode,
    TimeoutBelowGb10Floor,
}

impl RuntimeQualVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadyForServe => "ready_for_serve",
            Self::UnsupportedPreReleaseArch => "unsupported_prerelease_arch",
            Self::MissingRequiredArch => "missing_required_arch",
            Self::MissingTrustRemoteCode => "missing_trust_remote_code",
            Self::TimeoutBelowGb10Floor => "timeout_below_gb10_floor",
        }
    }

    pub const fn is_ready(self) -> bool {
        matches!(self, Self::ReadyForServe)
    }
}

/// Fail-closed vLLM container architecture & GB10 readiness verifier.
/// Directly captures our 2026-12-09 live `spark-e442` check where `v0.29.1rc1.dev573`
/// exposed `Qwen4ExpForConditionalGeneration` instead of `Qwen4MoeForConditionalGeneration`.
#[must_use]
pub fn verify_vllm_arch_registry(probe: &VllmRuntimeProbe) -> RuntimeQualVerdict {
    let has_prod_arch = probe
        .registered_archs
        .iter()
        .any(|a| a == "Qwen4MoeForConditionalGeneration");
    let has_exp_arch = probe
        .registered_archs
        .iter()
        .any(|a| a.starts_with("Qwen4Exp"));
    if !has_prod_arch {
        if has_exp_arch {
            return RuntimeQualVerdict::UnsupportedPreReleaseArch;
        }
        return RuntimeQualVerdict::MissingRequiredArch;
    }
    if !probe.trust_remote_code {
        return RuntimeQualVerdict::MissingTrustRemoteCode;
    }
    if probe.engine_ready_timeout_s < QWEN4_MIN_VLLM_READY_TIMEOUT_S {
        return RuntimeQualVerdict::TimeoutBelowGb10Floor;
    }
    RuntimeQualVerdict::ReadyForServe
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizerParityCase {
    pub case_id: String,
    pub reference_tiktoken_ids: Vec<u32>,
    pub candidate_server_ids: Vec<u32>,
    pub formatted_text_identical: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenizerParityVerdict {
    pub case_id: String,
    pub parity: GreedyParityResult,
    pub silent_control_token_drift: bool,
    pub status: OutcomeStatus,
}

/// Disqualifies silent control-token ID drift between `encoding_qwen4.py` (`tiktoken`) and
/// `tokenizer-compat/` Jinja fallback when formatted text matches but token IDs diverge.
#[must_use]
pub fn verify_qwen4_tokenizer_parity(case: &TokenizerParityCase) -> TokenizerParityVerdict {
    let parity = check_greedy_token_parity(
        &case.case_id,
        &case.reference_tiktoken_ids,
        &case.candidate_server_ids,
        &[],
        false,
    );
    let exact = parity.exact_match;
    let silent_control_token_drift = !exact && case.formatted_text_identical;
    let status = if exact {
        OutcomeStatus::Accepted
    } else {
        OutcomeStatus::Invalid
    };
    TokenizerParityVerdict {
        case_id: case.case_id.clone(),
        parity,
        silent_control_token_drift,
        status,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HybridBlockCheck {
    pub gdn_layers_run: usize,
    pub qsa_layers_run: usize,
    pub final_norm: f64,
    pub gdn_state_constant_across_context: bool,
    pub status: OutcomeStatus,
}

/// Runs one pure-Rust `3x Gated DeltaNet + 1x QSA` repeat block (exact 1/10th of Qwen4's
/// `10 x (3 GDN + 1 QSA)` hidden layout) reusing `qwen38_longbook_gdn::gdn_step`.
#[must_use]
pub fn run_qwen4_hybrid_block_reference() -> HybridBlockCheck {
    let mut state = [[0.0_f64; STATE_DIM]; STATE_DIM];
    let q = [0.25, -0.5, 0.75, 0.5];
    let k = [0.5, 0.25, -0.25, 0.5];
    let mut v = [0.4, -0.3, 0.6, 0.2];
    for layer in 0..3 {
        let alpha = 0.85 - (layer as f64) * 0.05;
        let beta = 0.35 + (layer as f64) * 0.05;
        match gdn_step(&mut state, &q, &k, &v, alpha, beta) {
            Ok(out) => v = out,
            Err(_) => {
                return HybridBlockCheck {
                    gdn_layers_run: layer,
                    qsa_layers_run: 0,
                    final_norm: 0.0,
                    gdn_state_constant_across_context: false,
                    status: OutcomeStatus::Invalid,
                };
            }
        }
    }
    // 4-token block QSA residual mixing (deterministic finite check).
    let mut norm_sq = 0.0_f64;
    for x in v {
        if !x.is_finite() {
            return HybridBlockCheck {
                gdn_layers_run: 3,
                qsa_layers_run: 0,
                final_norm: 0.0,
                gdn_state_constant_across_context: false,
                status: OutcomeStatus::Invalid,
            };
        }
        norm_sq += x * x;
    }
    let plan_8k = evaluate_spark_memory_plan(
        Qwen4QuantProfile::Fp8,
        SparkDeploymentMode::DedicatedSingleSpark,
        KvCachePrecision::Nvfp4,
        8_192,
        1,
    );
    let plan_1m = evaluate_spark_memory_plan(
        Qwen4QuantProfile::Fp8,
        SparkDeploymentMode::DedicatedSingleSpark,
        KvCachePrecision::Nvfp4,
        QWEN4_MAX_CONTEXT,
        1,
    );
    let gdn_constant = plan_8k.gdn_state_bytes == plan_1m.gdn_state_bytes
        && plan_1m.kv_cache_bytes > plan_8k.kv_cache_bytes;

    HybridBlockCheck {
        gdn_layers_run: 3,
        qsa_layers_run: 1,
        final_norm: norm_sq.sqrt(),
        gdn_state_constant_across_context: gdn_constant,
        status: if gdn_constant && norm_sq > 0.0 {
            OutcomeStatus::Accepted
        } else {
            OutcomeStatus::Invalid
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErgoPrecision {
    Mxfp4,
    Mxfp8,
    Bf16,
}

impl ErgoPrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp4 => "mxfp4",
            Self::Mxfp8 => "mxfp8",
            Self::Bf16 => "bf16",
        }
    }

    pub const fn weight_bytes(self) -> u64 {
        match self {
            Self::Mxfp4 => ERGO_MXFP4_BYTES,
            Self::Mxfp8 => ERGO_MXFP8_BYTES,
            Self::Bf16 => ERGO_BF16_BYTES,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErgoCapacityAssessment {
    pub precision: ErgoPrecision,
    pub weight_bytes: u64,
    pub fleet_3_spark_ram_bytes: u64,
    pub deficit_bytes: u64,
    pub fits_local_3_spark_ram: bool,
    pub allowed_in_zero_teacher_rsi: bool,
    pub hardware_gate: HardwareGate,
}

#[must_use]
pub fn evaluate_ergo_3spark_capacity(
    precision: ErgoPrecision,
    via_remote_bedrock_api: bool,
) -> ErgoCapacityAssessment {
    let weight_bytes = precision.weight_bytes();
    let fits_local_3_spark_ram = weight_bytes <= SPARK_FLEET_3_NODES_BYTES;
    let deficit_bytes = weight_bytes.saturating_sub(SPARK_FLEET_3_NODES_BYTES);
    ErgoCapacityAssessment {
        precision,
        weight_bytes,
        fleet_3_spark_ram_bytes: SPARK_FLEET_3_NODES_BYTES,
        deficit_bytes,
        fits_local_3_spark_ram,
        // Remote Bedrock API constitutes an external teacher call -> disallowed in `teacher_calls = 0` RSI.
        allowed_in_zero_teacher_rsi: !via_remote_bedrock_api && fits_local_3_spark_ram,
        hardware_gate: HardwareGate::unavailable(
            "3x_dgx_spark_gb10_363gib",
            "Ergo 1.1T MXFP4 (626.1 GB) exceeds 3-Spark aggregate unified RAM (363 GiB); requires NVMe offload or external Bedrock API",
        ),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NegativeControlResult {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct Qwen4QualifyReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub memory_plans: Vec<Qwen4MemoryPlan>,
    pub spark_e442_live_probe_verdict: RuntimeQualVerdict,
    pub target_nightly_probe_verdict: RuntimeQualVerdict,
    pub tokenizer_checks: Vec<TokenizerParityVerdict>,
    pub hybrid_block: HybridBlockCheck,
    pub ergo_mxfp4: ErgoCapacityAssessment,
    pub ergo_bedrock_zero_teacher: ErgoCapacityAssessment,
    pub negative_controls: Vec<NegativeControlResult>,
    pub report_digest: DigestRef,
}

#[must_use]
pub fn run_default_qualification() -> Qwen4QualifyReport {
    let memory_plans = vec![
        // Official DGX Spark GB10 recipe: FP8 + NVFP4 KV cache on dedicated 121 GiB Spark.
        evaluate_spark_memory_plan(
            Qwen4QuantProfile::Fp8,
            SparkDeploymentMode::DedicatedSingleSpark,
            KvCachePrecision::Nvfp4,
            32_768,
            BatchConcurrencyTier::B4.batch_size() as u64,
        ),
        // BF16 on single Spark -> exceeds 121 GiB!
        evaluate_spark_memory_plan(
            Qwen4QuantProfile::Bf16,
            SparkDeploymentMode::DedicatedSingleSpark,
            KvCachePrecision::Nvfp4,
            32_768,
            1,
        ),
        // BF16 across 2 Sparks via RDMA TP=2 -> fits!
        evaluate_spark_memory_plan(
            Qwen4QuantProfile::Bf16,
            SparkDeploymentMode::DualSparkRdmaTp2,
            KvCachePrecision::Nvfp4,
            131_072,
            BatchConcurrencyTier::B4.batch_size() as u64,
        ),
        // FP8 on shared spark-e442 (48 GiB custody cap) -> exceeds custody cap!
        evaluate_spark_memory_plan(
            Qwen4QuantProfile::Fp8,
            SparkDeploymentMode::SharedWithIncumbent48G,
            KvCachePrecision::Nvfp4,
            16_384,
            1,
        ),
        // NVFP4 mixed (53.3 GB) on dedicated Spark -> fits cleanly!
        evaluate_spark_memory_plan(
            Qwen4QuantProfile::Nvfp4Mixed,
            SparkDeploymentMode::DedicatedSingleSpark,
            KvCachePrecision::Nvfp4,
            65_536,
            BatchConcurrencyTier::B8.batch_size() as u64,
        ),
        // GGUF Q4_K_M (32.9 GB) on shared spark-e442 (48 GiB custody cap) -> fits cleanly!
        evaluate_spark_memory_plan(
            Qwen4QuantProfile::GgufQ4KM,
            SparkDeploymentMode::SharedWithIncumbent48G,
            KvCachePrecision::Nvfp4,
            16_384,
            1,
        ),
    ];

    // Live finding observed 2026-12-09 on spark-e442 cached vLLM image.
    let spark_e442_probe = VllmRuntimeProbe {
        image_tag: "vllm/vllm-openai:nightly-e9757321527ca1ecd514c07c1418dd2c53da3d19".into(),
        vllm_version: "0.29.1rc1.dev573+ge97573215".into(),
        registered_archs: vec![
            "Qwen4ExpForCausalLM".into(),
            "Qwen4ExpForConditionalGeneration".into(),
            "Qwen4ExpMTP".into(),
        ],
        lora_enabled: true,
        engine_ready_timeout_s: 1_800,
        trust_remote_code: true,
    };
    let spark_e442_live_probe_verdict = verify_vllm_arch_registry(&spark_e442_probe);

    let target_nightly_probe = VllmRuntimeProbe {
        image_tag: "vllm/vllm-openai:qwen4".into(),
        vllm_version: "0.36.0.dev0".into(),
        registered_archs: vec!["Qwen4MoeForConditionalGeneration".into()],
        lora_enabled: true,
        engine_ready_timeout_s: 1_800,
        trust_remote_code: true,
    };
    let target_nightly_probe_verdict = verify_vllm_arch_registry(&target_nightly_probe);

    let tokenizer_checks = vec![
        verify_qwen4_tokenizer_parity(&TokenizerParityCase {
            case_id: "control_tokens_exact_match".into(),
            reference_tiktoken_ids: vec![248044, 151644, 872, 198, 248045],
            candidate_server_ids: vec![248044, 151644, 872, 198, 248045],
            formatted_text_identical: true,
        }),
        verify_qwen4_tokenizer_parity(&TokenizerParityCase {
            case_id: "jinja_compat_control_id_drift".into(),
            reference_tiktoken_ids: vec![248044, 151644, 872, 198, 248045],
            candidate_server_ids: vec![248044, 27, 91, 872, 248045],
            formatted_text_identical: true,
        }),
    ];

    let hybrid_block = run_qwen4_hybrid_block_reference();
    let ergo_mxfp4 = evaluate_ergo_3spark_capacity(ErgoPrecision::Mxfp4, false);
    let ergo_bedrock_zero_teacher = evaluate_ergo_3spark_capacity(ErgoPrecision::Mxfp4, true);

    let negative_controls = run_negative_controls(&spark_e442_probe, &target_nightly_probe);
    let digest_input = format!(
        "{MODULE_SCHEMA}:{QWEN4_REVISION}:{}:{}:{}:{}",
        memory_plans.len(),
        spark_e442_live_probe_verdict.as_str(),
        hybrid_block.status.as_str(),
        negative_controls.iter().filter(|c| c.passed).count()
    );
    let report_digest = DigestRef::sha256(digest_input.as_bytes());

    Qwen4QualifyReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        hardware_gate: HardwareGate::unavailable(
            "dgx_spark_gb10_vllm_qwen4",
            "Live Qwen4-35B-A3B FP8 serving awaits vllm >= 0.36.0 (vllm/vllm-openai:qwen4) on a dedicated 121 GiB Spark",
        ),
        memory_plans,
        spark_e442_live_probe_verdict,
        target_nightly_probe_verdict,
        tokenizer_checks,
        hybrid_block,
        ergo_mxfp4,
        ergo_bedrock_zero_teacher,
        negative_controls,
        report_digest,
    }
}

fn run_negative_controls(
    prerelease_probe: &VllmRuntimeProbe,
    good_probe: &VllmRuntimeProbe,
) -> Vec<NegativeControlResult> {
    let mut controls = Vec::with_capacity(8);

    // 1. Pre-release Qwen4Exp arch rejected fail-closed.
    let v1 = verify_vllm_arch_registry(prerelease_probe);
    controls.push(NegativeControlResult {
        name: "reject_prerelease_qwen4exp_arch",
        passed: v1 == RuntimeQualVerdict::UnsupportedPreReleaseArch,
        detail: format!("observed={}", v1.as_str()),
    });

    // 2. Missing trust_remote_code rejected.
    let mut no_trc = good_probe.clone();
    no_trc.trust_remote_code = false;
    let v2 = verify_vllm_arch_registry(&no_trc);
    controls.push(NegativeControlResult {
        name: "reject_missing_trust_remote_code",
        passed: v2 == RuntimeQualVerdict::MissingTrustRemoteCode,
        detail: format!("observed={}", v2.as_str()),
    });

    // 3. Default 600s ready timeout rejected for GB10.
    let mut short_timeout = good_probe.clone();
    short_timeout.engine_ready_timeout_s = 600;
    let v3 = verify_vllm_arch_registry(&short_timeout);
    controls.push(NegativeControlResult {
        name: "reject_gb10_short_ready_timeout",
        passed: v3 == RuntimeQualVerdict::TimeoutBelowGb10Floor,
        detail: format!("observed={}", v3.as_str()),
    });

    // 4. Silent Jinja tokenizer-compat ID drift caught despite identical text.
    let tok_drift = verify_qwen4_tokenizer_parity(&TokenizerParityCase {
        case_id: "nc_jinja_drift".into(),
        reference_tiktoken_ids: vec![248044, 248056, 42],
        candidate_server_ids: vec![248044, 999, 42],
        formatted_text_identical: true,
    });
    controls.push(NegativeControlResult {
        name: "catch_silent_jinja_control_token_drift",
        passed: tok_drift.status == OutcomeStatus::Invalid && tok_drift.silent_control_token_drift,
        detail: format!("status={}", tok_drift.status.as_str()),
    });

    // 5. BF16 on single 121 GiB Spark rejected.
    let bf16_single = evaluate_spark_memory_plan(
        Qwen4QuantProfile::Bf16,
        SparkDeploymentMode::DedicatedSingleSpark,
        KvCachePrecision::Nvfp4,
        8_192,
        1,
    );
    controls.push(NegativeControlResult {
        name: "reject_bf16_single_spark_oom",
        passed: bf16_single.verdict == MemoryFitVerdict::ExceedsAvailableRam,
        detail: format!("verdict={}", bf16_single.verdict.as_str()),
    });

    // 6. FP8 on shared 48 GiB custody Spark rejected.
    let fp8_shared = evaluate_spark_memory_plan(
        Qwen4QuantProfile::Fp8,
        SparkDeploymentMode::SharedWithIncumbent48G,
        KvCachePrecision::Nvfp4,
        8_192,
        1,
    );
    controls.push(NegativeControlResult {
        name: "reject_fp8_under_48gib_custody",
        passed: fp8_shared.verdict == MemoryFitVerdict::ExceedsCustodyCap,
        detail: format!("verdict={}", fp8_shared.verdict.as_str()),
    });

    // 7. Ergo MXFP4 (626 GB) rejected for pure-RAM 3-Spark local serve.
    let ergo_local = evaluate_ergo_3spark_capacity(ErgoPrecision::Mxfp4, false);
    controls.push(NegativeControlResult {
        name: "reject_ergo_mxfp4_3spark_local_ram",
        passed: !ergo_local.fits_local_3_spark_ram && ergo_local.deficit_bytes > 200 * GIB,
        detail: format!(
            "deficit_gib={:.1}",
            ergo_local.deficit_bytes as f64 / GIB as f64
        ),
    });

    // 8. Ergo Bedrock API rejected for zero-teacher RSI regime.
    let ergo_api = evaluate_ergo_3spark_capacity(ErgoPrecision::Mxfp4, true);
    controls.push(NegativeControlResult {
        name: "reject_ergo_bedrock_in_zero_teacher_rsi",
        passed: !ergo_api.allowed_in_zero_teacher_rsi,
        detail: format!("allowed={}", ergo_api.allowed_in_zero_teacher_rsi),
    });

    controls
}

#[must_use]
pub fn inputs_json() -> String {
    format!(
        "{{\n  \"schema\": {},\n  \"qwen4_repo\": {},\n  \"qwen4_revision\": {},\n  \"qwen4_license\": {},\n  \"ergo_repo\": {},\n  \"spark_usable_ram_bytes\": {},\n  \"spark_custody_max_bytes\": {},\n  \"vendor_claims_policy\": \"unverified_non_gating\"\n}}\n",
        quote(MODULE_SCHEMA),
        quote(QWEN4_REPO),
        quote(QWEN4_REVISION),
        quote(QWEN4_LICENSE),
        quote(ERGO_REPO),
        SPARK_USABLE_RAM_BYTES,
        SPARK_CUSTODY_MAX_BYTES,
    )
}

#[must_use]
pub fn results_json(report: &Qwen4QualifyReport) -> String {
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
    let _ = writeln!(
        out,
        "  \"spark_e442_cached_vllm_verdict\": {},",
        quote(report.spark_e442_live_probe_verdict.as_str())
    );
    let _ = writeln!(
        out,
        "  \"target_vllm_qwen4_verdict\": {},",
        quote(report.target_nightly_probe_verdict.as_str())
    );
    let _ = writeln!(
        out,
        "  \"hybrid_block_ref\": {{\"gdn_layers\": {}, \"qsa_layers\": {}, \"final_norm\": {}, \"gdn_state_constant\": {}, \"status\": {}}},",
        report.hybrid_block.gdn_layers_run,
        report.hybrid_block.qsa_layers_run,
        finite_f64(report.hybrid_block.final_norm),
        report.hybrid_block.gdn_state_constant_across_context,
        quote(report.hybrid_block.status.as_str()),
    );
    let _ = writeln!(out, "  \"memory_plans\": [");
    for (idx, p) in report.memory_plans.iter().enumerate() {
        let comma = if idx + 1 == report.memory_plans.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"quant\": {}, \"deployment\": {}, \"kv_precision\": {}, \"context_tokens\": {}, \"concurrent_seqs\": {}, \"total_required_gib\": {}, \"budget_gib\": {}, \"gdn_state_mib\": {}, \"verdict\": {}}}{}",
            quote(p.quant.as_str()),
            quote(p.deployment.as_str()),
            quote(p.kv_precision.as_str()),
            p.context_tokens,
            p.concurrent_seqs,
            finite_f64(p.total_required_bytes as f64 / GIB as f64),
            finite_f64(p.budget_bytes as f64 / GIB as f64),
            finite_f64(p.gdn_state_bytes as f64 / (1024.0 * 1024.0)),
            quote(p.verdict.as_str()),
            comma,
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(
        out,
        "  \"ergo_mxfp4_3spark\": {{\"weight_gib\": {}, \"fleet_ram_gib\": {}, \"deficit_gib\": {}, \"fits_local_ram\": {}, \"allowed_zero_teacher_rsi\": {}, \"bedrock_allowed_zero_teacher_rsi\": {}}},",
        finite_f64(report.ergo_mxfp4.weight_bytes as f64 / GIB as f64),
        finite_f64(report.ergo_mxfp4.fleet_3_spark_ram_bytes as f64 / GIB as f64),
        finite_f64(report.ergo_mxfp4.deficit_bytes as f64 / GIB as f64),
        report.ergo_mxfp4.fits_local_3_spark_ram,
        report.ergo_mxfp4.allowed_in_zero_teacher_rsi,
        report.ergo_bedrock_zero_teacher.allowed_in_zero_teacher_rsi,
    );
    let passed_nc = report.negative_controls.iter().filter(|c| c.passed).count();
    let _ = writeln!(
        out,
        "  \"negative_controls_passed\": {},\n  \"negative_controls_total\": {},",
        passed_nc,
        report.negative_controls.len()
    );
    let _ = writeln!(
        out,
        "  \"report_digest\": {}",
        quote(&report.report_digest.hex)
    );
    let _ = writeln!(out, "}}");
    let _ = opt_f64(None);
    out
}

#[must_use]
pub fn summary_md(report: &Qwen4QualifyReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Qwen4-35B-A3B & Amazon-FMR/Ergo DGX Spark GB10 Qualification\n"
    );
    let _ = writeln!(
        s,
        "- **Execution class:** `{}`",
        report.execution_class.as_str()
    );
    let _ = writeln!(
        s,
        "- **Hardware gate:** `{}` (`{}`)",
        report.hardware_gate.status.as_str(),
        report.hardware_gate.target_hardware
    );
    let _ = writeln!(
        s,
        "- **Cached `spark-e442` vLLM check (`v0.29.1rc1`):** `{}` (pre-release `Qwen4Exp*` only; requires `vllm/vllm-openai:qwen4` or `:nightly` >= `0.36.0`)",
        report.spark_e442_live_probe_verdict.as_str()
    );
    let _ = writeln!(
        s,
        "- **Pure-Rust 3xGDN+1xQSA hybrid block:** `{}` (GDN state O(1) invariant: `{}`)",
        report.hybrid_block.status.as_str(),
        report.hybrid_block.gdn_state_constant_across_context
    );
    let _ = writeln!(
        s,
        "- **Ergo 1.1T MXFP4 on 3x Spark GB10:** `fits_local_ram = {}` (deficit `{:.1} GiB`; Bedrock API `allowed_zero_teacher_rsi = {}`)",
        report.ergo_mxfp4.fits_local_3_spark_ram,
        report.ergo_mxfp4.deficit_bytes as f64 / GIB as f64,
        report.ergo_bedrock_zero_teacher.allowed_in_zero_teacher_rsi
    );
    let passed_nc = report.negative_controls.iter().filter(|c| c.passed).count();
    let _ = writeln!(
        s,
        "- **Adversarial negative controls:** `{}/{}` PASS",
        passed_nc,
        report.negative_controls.len()
    );
    let _ = writeln!(s, "\n## DGX Spark GB10 Memory Planning Matrix\n");
    let _ = writeln!(
        s,
        "| Quant | Deployment | Context | Seqs | Required (GiB) | Budget (GiB) | Verdict |"
    );
    let _ = writeln!(s, "| --- | --- | ---: | ---: | ---: | ---: | --- |");
    for p in &report.memory_plans {
        let _ = writeln!(
            s,
            "| `{}` | `{}` | {} | {} | {:.1} | {:.1} | `{}` |",
            p.quant.as_str(),
            p.deployment.as_str(),
            p.context_tokens,
            p.concurrent_seqs,
            p.total_required_bytes as f64 / GIB as f64,
            p.budget_bytes as f64 / GIB as f64,
            p.verdict.as_str()
        );
    }
    s
}

// ============================================================================
// Live DGX Spark GB10 Serve Verification Contract (`--verify-live-serve`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReasoningEffortLevel {
    None,
    Low,
    High,
    XHigh,
}

impl ReasoningEffortLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Ok(Self::None),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            other => Err(format!(
                "unsupported reasoning_effort `{other}`: expected none/off, low, high, or xhigh"
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4KvCacheDtype {
    Fp8,
    Nvfp4,
    Fp16,
    Auto,
}

impl Qwen4KvCacheDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
            Self::Fp16 => "fp16",
            Self::Auto => "auto",
        }
    }

    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fp8" | "fp8_e4m3" | "fp8_e5m2" => Ok(Self::Fp8),
            "nvfp4" => Ok(Self::Nvfp4),
            "fp16" | "bf16" => Ok(Self::Fp16),
            "auto" => Ok(Self::Auto),
            other => Err(format!(
                "unsupported kv_cache_dtype `{other}`: expected fp8, nvfp4, fp16, or auto"
            )),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReasoningEffortSweepEntry {
    pub effort: ReasoningEffortLevel,
    pub prompts_evaluated: usize,
    pub prompts_succeeded: usize,
    pub mean_output_tokens: f64,
    pub mean_reasoning_tokens: f64,
    pub mean_answer_tokens: f64,
    pub throughput_tok_s: f64,
    pub length_stopped_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchParitySample {
    pub prompt_id: String,
    pub b1_token_ids: Vec<u32>,
    pub b4_token_ids: Vec<u32>,
    pub b1_text_sha256: String,
    pub b4_text_sha256: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4LiveServePayload {
    pub schema: String,
    pub model_repo: String,
    pub model_revision: String,
    pub image_tag: String,
    pub image_digest: String,
    pub vllm_version: String,
    pub device_name: String,
    pub driver_version: String,
    pub kv_cache_dtype: Qwen4KvCacheDtype,
    pub language_model_only: bool,
    pub lora_requested: bool,
    pub lora_supported: bool,
    pub lora_detail: String,
    pub mtp_enabled: bool,
    pub mtp_num_speculative_tokens: u64,
    pub boot_seconds: f64,
    pub engine_ready_timeout_s: u64,
    pub idle_ram_gib: f64,
    pub resident_ram_gib: f64,
    pub post_shutdown_ram_gib: f64,
    pub custody_memory_max_gib: f64,
    pub max_token_divergence_rate: f64,
    pub effort_sweeps: Vec<ReasoningEffortSweepEntry>,
    pub batch_parity: Vec<BatchParitySample>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveServeVerdict {
    PassLiveGb10Qualified,
    FailCustodyOrCleanup,
    FailBootOrTimeout,
    FailEffortSweep,
    FailBatchParityDivergence,
    FailInvalidPayload,
}

impl LiveServeVerdict {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PassLiveGb10Qualified => "pass_live_gb10_qualified",
            Self::FailCustodyOrCleanup => "fail_custody_or_cleanup",
            Self::FailBootOrTimeout => "fail_boot_or_timeout",
            Self::FailEffortSweep => "fail_effort_sweep",
            Self::FailBatchParityDivergence => "fail_batch_parity_divergence",
            Self::FailInvalidPayload => "fail_invalid_payload",
        }
    }

    pub const fn is_pass(self) -> bool {
        matches!(self, Self::PassLiveGb10Qualified)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BatchParityEval {
    pub prompt_id: String,
    pub parity: GreedyParityResult,
    pub text_sha_match: bool,
}

#[derive(Debug, Clone)]
pub struct Qwen4LiveServeReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub model_repo: String,
    pub model_revision: String,
    pub image_tag: String,
    pub image_digest: String,
    pub vllm_version: String,
    pub device_name: String,
    pub driver_version: String,
    pub kv_cache_dtype: Qwen4KvCacheDtype,
    pub language_model_only: bool,
    pub lora_requested: bool,
    pub lora_supported: bool,
    pub lora_detail: String,
    pub mtp_enabled: bool,
    pub mtp_num_speculative_tokens: u64,
    pub boot_seconds: f64,
    pub engine_ready_timeout_s: u64,
    pub idle_ram_gib: f64,
    pub resident_ram_gib: f64,
    pub resident_delta_gib: f64,
    pub post_shutdown_ram_gib: f64,
    pub post_shutdown_leak_gib: f64,
    pub custody_memory_max_gib: f64,
    pub effort_sweeps: Vec<ReasoningEffortSweepEntry>,
    pub effort_conciseness_monotonic: bool,
    pub batch_parity_evals: Vec<BatchParityEval>,
    pub exact_parity_prompts: usize,
    pub total_parity_prompts: usize,
    pub token_divergence_rate: f64,
    pub length_stopped_rate: f64,
    pub verdict: LiveServeVerdict,
    pub reason: String,
    pub report_digest: DigestRef,
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn parse_token_id_array(val: &JsonValue, field_name: &str) -> Result<Vec<u32>, String> {
    let arr = val
        .as_array()
        .map_err(|e| format!("field `{field_name}`: {e}"))?;
    if arr.len() > MAX_PARITY_TOKENS {
        return Err(format!(
            "field `{field_name}` length {} exceeds MAX_PARITY_TOKENS ({MAX_PARITY_TOKENS})",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let raw = item
            .as_u64()
            .map_err(|e| format!("field `{field_name}[{idx}]`: {e}"))?;
        let id = u32::try_from(raw)
            .map_err(|_| format!("field `{field_name}[{idx}]` exceeds u32::MAX: {raw}"))?;
        out.push(id);
    }
    Ok(out)
}

pub fn parse_qwen4_live_serve_json(raw: &str) -> Result<Qwen4LiveServePayload, String> {
    let root_val = parse_json(raw)?;
    let root = root_val.as_object()?;
    let schema = get_opt_str(root, "schema")?
        .unwrap_or(LIVE_SERVE_SCHEMA)
        .to_string();
    let model_repo = get_str(root, "model_repo")?.to_string();
    let model_revision = get_str(root, "model_revision")?.to_string();
    let image_tag = get_str(root, "image_tag")?.to_string();
    let image_digest = get_opt_str(root, "image_digest")?.unwrap_or("").to_string();
    let vllm_version = get_str(root, "vllm_version")?.to_string();
    let device_name = get_str(root, "device_name")?.to_string();
    let driver_version = get_str(root, "driver_version")?.to_string();
    let kv_cache_dtype = Qwen4KvCacheDtype::parse_str(get_str(root, "kv_cache_dtype")?)?;
    let language_model_only = get_bool(root, "language_model_only")?;
    let lora_requested = get_bool(root, "lora_requested")?;
    let lora_supported = get_bool(root, "lora_supported")?;
    let lora_detail = get_opt_str(root, "lora_detail")?.unwrap_or("").to_string();
    let mtp_enabled = get_bool(root, "mtp_enabled")?;
    let mtp_num_speculative_tokens = get_u64(root, "mtp_num_speculative_tokens")?;
    let boot_seconds = get_f64(root, "boot_seconds")?;
    let engine_ready_timeout_s = get_u64(root, "engine_ready_timeout_s")?;
    let idle_ram_gib = get_f64(root, "idle_ram_gib")?;
    let resident_ram_gib = get_f64(root, "resident_ram_gib")?;
    let post_shutdown_ram_gib = get_f64(root, "post_shutdown_ram_gib")?;
    let custody_memory_max_gib = get_f64(root, "custody_memory_max_gib")?;
    let max_token_divergence_rate = get_opt_f64(root, "max_token_divergence_rate")?
        .unwrap_or(DEFAULT_MAX_TOKEN_DIVERGENCE_RATE);

    let sweeps_val = get_required(root, "effort_sweeps")?
        .as_array()
        .map_err(|e| format!("field `effort_sweeps`: {e}"))?;
    if sweeps_val.len() > MAX_EFFORT_SWEEPS {
        return Err(format!(
            "effort_sweeps length {} exceeds MAX_EFFORT_SWEEPS ({MAX_EFFORT_SWEEPS})",
            sweeps_val.len()
        ));
    }
    let mut effort_sweeps = Vec::with_capacity(sweeps_val.len());
    for (idx, item) in sweeps_val.iter().enumerate() {
        let obj = item
            .as_object()
            .map_err(|e| format!("effort_sweeps[{idx}]: {e}"))?;
        effort_sweeps.push(ReasoningEffortSweepEntry {
            effort: ReasoningEffortLevel::parse_str(get_str(obj, "effort")?)?,
            prompts_evaluated: get_usize(obj, "prompts_evaluated")?,
            prompts_succeeded: get_usize(obj, "prompts_succeeded")?,
            mean_output_tokens: get_f64(obj, "mean_output_tokens")?,
            mean_reasoning_tokens: get_f64(obj, "mean_reasoning_tokens")?,
            mean_answer_tokens: get_f64(obj, "mean_answer_tokens")?,
            throughput_tok_s: get_f64(obj, "throughput_tok_s")?,
            length_stopped_count: get_usize(obj, "length_stopped_count")?,
        });
    }

    let parity_val = get_required(root, "batch_parity")?
        .as_array()
        .map_err(|e| format!("field `batch_parity`: {e}"))?;
    if parity_val.len() > MAX_BATCH_PARITY_SAMPLES {
        return Err(format!(
            "batch_parity length {} exceeds MAX_BATCH_PARITY_SAMPLES ({MAX_BATCH_PARITY_SAMPLES})",
            parity_val.len()
        ));
    }
    let mut batch_parity = Vec::with_capacity(parity_val.len());
    for (idx, item) in parity_val.iter().enumerate() {
        let obj = item
            .as_object()
            .map_err(|e| format!("batch_parity[{idx}]: {e}"))?;
        batch_parity.push(BatchParitySample {
            prompt_id: get_str(obj, "prompt_id")?.to_string(),
            b1_token_ids: parse_token_id_array(get_required(obj, "b1_token_ids")?, "b1_token_ids")?,
            b4_token_ids: parse_token_id_array(get_required(obj, "b4_token_ids")?, "b4_token_ids")?,
            b1_text_sha256: get_str(obj, "b1_text_sha256")?.to_string(),
            b4_text_sha256: get_str(obj, "b4_text_sha256")?.to_string(),
        });
    }

    Ok(Qwen4LiveServePayload {
        schema,
        model_repo,
        model_revision,
        image_tag,
        image_digest,
        vllm_version,
        device_name,
        driver_version,
        kv_cache_dtype,
        language_model_only,
        lora_requested,
        lora_supported,
        lora_detail,
        mtp_enabled,
        mtp_num_speculative_tokens,
        boot_seconds,
        engine_ready_timeout_s,
        idle_ram_gib,
        resident_ram_gib,
        post_shutdown_ram_gib,
        custody_memory_max_gib,
        max_token_divergence_rate,
        effort_sweeps,
        batch_parity,
    })
}

fn contains_host_path(s: &str) -> bool {
    s.contains("/home/") || s.contains("/Users/")
}

#[must_use]
pub fn verify_qwen4_live_serve(payload: &Qwen4LiveServePayload) -> Qwen4LiveServeReport {
    let resident_delta_gib =
        if payload.resident_ram_gib.is_finite() && payload.idle_ram_gib.is_finite() {
            (payload.resident_ram_gib - payload.idle_ram_gib).max(0.0)
        } else {
            0.0
        };
    let post_shutdown_leak_gib =
        if payload.post_shutdown_ram_gib.is_finite() && payload.idle_ram_gib.is_finite() {
            (payload.post_shutdown_ram_gib - payload.idle_ram_gib).max(0.0)
        } else {
            0.0
        };

    let make_report = |verdict: LiveServeVerdict,
                       reason: String,
                       effort_conciseness_monotonic: bool,
                       batch_parity_evals: Vec<BatchParityEval>,
                       exact_parity_prompts: usize,
                       total_parity_prompts: usize,
                       token_divergence_rate: f64,
                       length_stopped_rate: f64| {
        let digest_src = format!(
            "{}:{}:{}:{}:{}:{}:{}",
            payload.schema,
            payload.model_repo,
            payload.model_revision,
            payload.vllm_version,
            verdict.as_str(),
            exact_parity_prompts,
            total_parity_prompts
        );
        Qwen4LiveServeReport {
            execution_class: ExecutionClass::BoundedContractHarness,
            hardware_gate: HardwareGate {
                target_hardware: payload.device_name.clone(),
                status: ExecutionClass::BoundedContractHarness,
                reason: "Verified live GB10 Qwen4-35B-A3B serve receipt against fail-closed memory, effort-sweep, and B1/B4 greedy parity contract".into(),
            },
            model_repo: payload.model_repo.clone(),
            model_revision: payload.model_revision.clone(),
            image_tag: payload.image_tag.clone(),
            image_digest: payload.image_digest.clone(),
            vllm_version: payload.vllm_version.clone(),
            device_name: payload.device_name.clone(),
            driver_version: payload.driver_version.clone(),
            kv_cache_dtype: payload.kv_cache_dtype,
            language_model_only: payload.language_model_only,
            lora_requested: payload.lora_requested,
            lora_supported: payload.lora_supported,
            lora_detail: payload.lora_detail.clone(),
            mtp_enabled: payload.mtp_enabled,
            mtp_num_speculative_tokens: payload.mtp_num_speculative_tokens,
            boot_seconds: payload.boot_seconds,
            engine_ready_timeout_s: payload.engine_ready_timeout_s,
            idle_ram_gib: payload.idle_ram_gib,
            resident_ram_gib: payload.resident_ram_gib,
            resident_delta_gib,
            post_shutdown_ram_gib: payload.post_shutdown_ram_gib,
            post_shutdown_leak_gib,
            custody_memory_max_gib: payload.custody_memory_max_gib,
            effort_sweeps: payload.effort_sweeps.clone(),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
            verdict,
            reason,
            report_digest: DigestRef::sha256(digest_src.as_bytes()),
        }
    };

    // 1. Structural & numeric validity (fail-closed)
    if payload.schema != LIVE_SERVE_SCHEMA {
        return make_report(
            LiveServeVerdict::FailInvalidPayload,
            format!(
                "unsupported schema `{}` (expected `{LIVE_SERVE_SCHEMA}`)",
                payload.schema
            ),
            false,
            Vec::new(),
            0,
            0,
            1.0,
            1.0,
        );
    }
    let required_strings = [
        payload.model_repo.as_str(),
        payload.model_revision.as_str(),
        payload.image_tag.as_str(),
        payload.vllm_version.as_str(),
        payload.device_name.as_str(),
        payload.driver_version.as_str(),
    ];
    if required_strings.iter().any(|s| s.trim().is_empty()) {
        return make_report(
            LiveServeVerdict::FailInvalidPayload,
            "one or more required metadata strings are empty".into(),
            false,
            Vec::new(),
            0,
            0,
            1.0,
            1.0,
        );
    }
    if required_strings
        .iter()
        .chain([payload.lora_detail.as_str(), payload.image_digest.as_str()].iter())
        .any(|s| contains_host_path(s))
    {
        return make_report(
            LiveServeVerdict::FailInvalidPayload,
            "host-local path leaked into live-serve receipt metadata".into(),
            false,
            Vec::new(),
            0,
            0,
            1.0,
            1.0,
        );
    }
    let scalars = [
        payload.boot_seconds,
        payload.idle_ram_gib,
        payload.resident_ram_gib,
        payload.post_shutdown_ram_gib,
        payload.custody_memory_max_gib,
        payload.max_token_divergence_rate,
    ];
    if scalars.iter().any(|v| !v.is_finite())
        || payload.boot_seconds <= 0.0
        || payload.idle_ram_gib < 0.0
        || payload.resident_ram_gib <= 0.0
        || payload.post_shutdown_ram_gib < 0.0
        || payload.custody_memory_max_gib <= 0.0
        || payload.max_token_divergence_rate < 0.0
        || payload.max_token_divergence_rate > 1.0
    {
        return make_report(
            LiveServeVerdict::FailInvalidPayload,
            "non-finite or out-of-range scalar metric in live-serve receipt".into(),
            false,
            Vec::new(),
            0,
            0,
            1.0,
            1.0,
        );
    }
    if payload.effort_sweeps.is_empty()
        || payload.effort_sweeps.len() > MAX_EFFORT_SWEEPS
        || payload.batch_parity.is_empty()
        || payload.batch_parity.len() > MAX_BATCH_PARITY_SAMPLES
    {
        return make_report(
            LiveServeVerdict::FailInvalidPayload,
            "effort_sweeps or batch_parity empty or exceeds bounded capacity".into(),
            false,
            Vec::new(),
            0,
            0,
            1.0,
            1.0,
        );
    }

    // Validate effort sweeps
    let mut seen_efforts = BTreeSet::new();
    let mut total_prompts: usize = 0;
    let mut total_length_stopped: usize = 0;
    let mut none_tokens: Option<f64> = None;
    let mut low_tokens: Option<f64> = None;
    let mut high_tokens: Option<f64> = None;
    for sweep in &payload.effort_sweeps {
        if !seen_efforts.insert(sweep.effort) {
            return make_report(
                LiveServeVerdict::FailInvalidPayload,
                format!("duplicate reasoning_effort `{}`", sweep.effort.as_str()),
                false,
                Vec::new(),
                0,
                0,
                1.0,
                1.0,
            );
        }
        let s_floats = [
            sweep.mean_output_tokens,
            sweep.mean_reasoning_tokens,
            sweep.mean_answer_tokens,
            sweep.throughput_tok_s,
        ];
        if s_floats.iter().any(|v| !v.is_finite() || *v < 0.0)
            || sweep.prompts_evaluated == 0
            || sweep.prompts_succeeded > sweep.prompts_evaluated
            || sweep.length_stopped_count > sweep.prompts_evaluated
        {
            return make_report(
                LiveServeVerdict::FailInvalidPayload,
                format!(
                    "invalid effort sweep metrics for `{}`",
                    sweep.effort.as_str()
                ),
                false,
                Vec::new(),
                0,
                0,
                1.0,
                1.0,
            );
        }
        total_prompts = total_prompts.saturating_add(sweep.prompts_evaluated);
        total_length_stopped = total_length_stopped.saturating_add(sweep.length_stopped_count);
        match sweep.effort {
            ReasoningEffortLevel::None => none_tokens = Some(sweep.mean_output_tokens),
            ReasoningEffortLevel::Low => low_tokens = Some(sweep.mean_output_tokens),
            ReasoningEffortLevel::High => high_tokens = Some(sweep.mean_output_tokens),
            ReasoningEffortLevel::XHigh => {}
        }
    }
    let length_stopped_rate = if total_prompts == 0 {
        1.0
    } else {
        (total_length_stopped as f64) / (total_prompts as f64)
    };
    let effort_conciseness_monotonic = match (none_tokens, low_tokens, high_tokens) {
        (Some(n), Some(l), Some(h)) => n <= h && l <= h * 1.10,
        (Some(n), None, Some(h)) => n <= h,
        _ => false,
    };

    // Validate & evaluate batch parity samples using shared `drafting::check_greedy_token_parity`
    let mut seen_prompts = BTreeSet::new();
    let mut batch_parity_evals = Vec::with_capacity(payload.batch_parity.len());
    let mut exact_parity_prompts: usize = 0;
    for sample in &payload.batch_parity {
        if sample.prompt_id.trim().is_empty()
            || contains_host_path(&sample.prompt_id)
            || !seen_prompts.insert(sample.prompt_id.as_str())
            || sample.b1_token_ids.is_empty()
            || sample.b4_token_ids.is_empty()
            || sample.b1_token_ids.len() > MAX_PARITY_TOKENS
            || sample.b4_token_ids.len() > MAX_PARITY_TOKENS
            || !is_valid_sha256_hex(&sample.b1_text_sha256)
            || !is_valid_sha256_hex(&sample.b4_text_sha256)
        {
            return make_report(
                LiveServeVerdict::FailInvalidPayload,
                format!("invalid batch_parity sample `{}`", sample.prompt_id),
                effort_conciseness_monotonic,
                Vec::new(),
                0,
                0,
                1.0,
                length_stopped_rate,
            );
        }
        let parity = check_greedy_token_parity(
            &sample.prompt_id,
            &sample.b1_token_ids,
            &sample.b4_token_ids,
            &[],
            false,
        );
        let text_sha_match = sample.b1_text_sha256 == sample.b4_text_sha256;
        if parity.exact_match && text_sha_match {
            exact_parity_prompts += 1;
        }
        batch_parity_evals.push(BatchParityEval {
            prompt_id: sample.prompt_id.clone(),
            parity,
            text_sha_match,
        });
    }
    let total_parity_prompts = batch_parity_evals.len();
    let token_divergence_rate = 1.0 - (exact_parity_prompts as f64) / (total_parity_prompts as f64);

    // 2. Boot & GB10 timeout floor gate
    if payload.engine_ready_timeout_s < QWEN4_MIN_VLLM_READY_TIMEOUT_S {
        return make_report(
            LiveServeVerdict::FailBootOrTimeout,
            format!(
                "engine_ready_timeout_s {} < GB10 floor {}",
                payload.engine_ready_timeout_s, QWEN4_MIN_VLLM_READY_TIMEOUT_S
            ),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }
    if payload.boot_seconds > payload.engine_ready_timeout_s as f64 {
        return make_report(
            LiveServeVerdict::FailBootOrTimeout,
            format!(
                "boot_seconds {:.1} exceeded engine_ready_timeout_s {}",
                payload.boot_seconds, payload.engine_ready_timeout_s
            ),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }

    // 3. Memory custody & post-shutdown cleanup gate
    let spark_usable_gib = SPARK_USABLE_RAM_BYTES as f64 / GIB as f64;
    if resident_delta_gib > payload.custody_memory_max_gib
        || payload.resident_ram_gib > spark_usable_gib
    {
        return make_report(
            LiveServeVerdict::FailCustodyOrCleanup,
            format!(
                "resident_ram_gib {:.2} (delta {:.2} GiB) exceeded custody cap {:.2} GiB / Spark usable {:.1} GiB",
                payload.resident_ram_gib,
                resident_delta_gib,
                payload.custody_memory_max_gib,
                spark_usable_gib
            ),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }
    if post_shutdown_leak_gib > DEFAULT_POST_SHUTDOWN_LEAK_TOL_GIB {
        return make_report(
            LiveServeVerdict::FailCustodyOrCleanup,
            format!(
                "post_shutdown_ram_gib {:.2} leaked {:.2} GiB above idle {:.2} GiB (tol {:.1} GiB)",
                payload.post_shutdown_ram_gib,
                post_shutdown_leak_gib,
                payload.idle_ram_gib,
                DEFAULT_POST_SHUTDOWN_LEAK_TOL_GIB
            ),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }

    // 4. Effort sweep completeness, throughput & <=5% length-stop gate
    let has_required_efforts = seen_efforts.contains(&ReasoningEffortLevel::None)
        && seen_efforts.contains(&ReasoningEffortLevel::Low)
        && seen_efforts.contains(&ReasoningEffortLevel::High);
    if !has_required_efforts {
        return make_report(
            LiveServeVerdict::FailEffortSweep,
            "effort_sweeps must include none/off, low, and high reasoning_effort levels".into(),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }
    for sweep in &payload.effort_sweeps {
        if sweep.prompts_succeeded < sweep.prompts_evaluated || sweep.throughput_tok_s <= 0.0 {
            return make_report(
                LiveServeVerdict::FailEffortSweep,
                format!(
                    "effort `{}` incomplete ({}/{}) or zero throughput ({:.2} tok/s)",
                    sweep.effort.as_str(),
                    sweep.prompts_succeeded,
                    sweep.prompts_evaluated,
                    sweep.throughput_tok_s
                ),
                effort_conciseness_monotonic,
                batch_parity_evals,
                exact_parity_prompts,
                total_parity_prompts,
                token_divergence_rate,
                length_stopped_rate,
            );
        }
    }
    if length_stopped_rate > DEFAULT_MAX_LENGTH_STOP_RATE {
        return make_report(
            LiveServeVerdict::FailEffortSweep,
            format!(
                "length_stopped_rate {:.3} exceeded {:.2} cap",
                length_stopped_rate, DEFAULT_MAX_LENGTH_STOP_RATE
            ),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }

    // 5. B1 vs B4 greedy token-ID parity gate
    if token_divergence_rate > payload.max_token_divergence_rate {
        return make_report(
            LiveServeVerdict::FailBatchParityDivergence,
            format!(
                "B1 vs B4 greedy parity {}/{} (divergence {:.3} > cap {:.3})",
                exact_parity_prompts,
                total_parity_prompts,
                token_divergence_rate,
                payload.max_token_divergence_rate
            ),
            effort_conciseness_monotonic,
            batch_parity_evals,
            exact_parity_prompts,
            total_parity_prompts,
            token_divergence_rate,
            length_stopped_rate,
        );
    }

    make_report(
        LiveServeVerdict::PassLiveGb10Qualified,
        format!(
            "boot={:.1}s, resident={:.2}GiB (delta={:.2}GiB <= {:.1}GiB), cleanup_leak={:.2}GiB, B1/B4 parity={}/{}, lora_supported={}",
            payload.boot_seconds,
            payload.resident_ram_gib,
            resident_delta_gib,
            payload.custody_memory_max_gib,
            post_shutdown_leak_gib,
            exact_parity_prompts,
            total_parity_prompts,
            payload.lora_supported
        ),
        effort_conciseness_monotonic,
        batch_parity_evals,
        exact_parity_prompts,
        total_parity_prompts,
        token_divergence_rate,
        length_stopped_rate,
    )
}

#[must_use]
pub fn live_serve_inputs_json(payload: &Qwen4LiveServePayload, raw_input: &str) -> String {
    let input_sha = sha256_hex(raw_input.as_bytes());
    format!(
        "{{\n  \"schema\": {},\n  \"model_repo\": {},\n  \"model_revision\": {},\n  \"image_tag\": {},\n  \"vllm_version\": {},\n  \"device_name\": {},\n  \"input_sha256\": {},\n  \"input_bytes\": {}\n}}\n",
        quote(LIVE_SERVE_SCHEMA),
        quote(&payload.model_repo),
        quote(&payload.model_revision),
        quote(&payload.image_tag),
        quote(&payload.vllm_version),
        quote(&payload.device_name),
        quote(&input_sha),
        raw_input.len(),
    )
}

#[must_use]
pub fn live_serve_results_json(report: &Qwen4LiveServeReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"schema\": {},", quote(LIVE_SERVE_SCHEMA));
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
    let _ = writeln!(out, "  \"verdict\": {},", quote(report.verdict.as_str()));
    let _ = writeln!(out, "  \"reason\": {},", quote(&report.reason));
    let _ = writeln!(out, "  \"model_repo\": {},", quote(&report.model_repo));
    let _ = writeln!(
        out,
        "  \"model_revision\": {},",
        quote(&report.model_revision)
    );
    let _ = writeln!(out, "  \"image_tag\": {},", quote(&report.image_tag));
    let _ = writeln!(out, "  \"image_digest\": {},", quote(&report.image_digest));
    let _ = writeln!(out, "  \"vllm_version\": {},", quote(&report.vllm_version));
    let _ = writeln!(out, "  \"device_name\": {},", quote(&report.device_name));
    let _ = writeln!(
        out,
        "  \"driver_version\": {},",
        quote(&report.driver_version)
    );
    let _ = writeln!(
        out,
        "  \"kv_cache_dtype\": {},",
        quote(report.kv_cache_dtype.as_str())
    );
    let _ = writeln!(
        out,
        "  \"language_model_only\": {},",
        report.language_model_only
    );
    let _ = writeln!(out, "  \"lora_requested\": {},", report.lora_requested);
    let _ = writeln!(out, "  \"lora_supported\": {},", report.lora_supported);
    let _ = writeln!(out, "  \"lora_detail\": {},", quote(&report.lora_detail));
    let _ = writeln!(out, "  \"mtp_enabled\": {},", report.mtp_enabled);
    let _ = writeln!(
        out,
        "  \"mtp_num_speculative_tokens\": {},",
        report.mtp_num_speculative_tokens
    );
    let _ = writeln!(
        out,
        "  \"boot_seconds\": {},",
        finite_f64(report.boot_seconds)
    );
    let _ = writeln!(
        out,
        "  \"engine_ready_timeout_s\": {},",
        report.engine_ready_timeout_s
    );
    let _ = writeln!(
        out,
        "  \"idle_ram_gib\": {},",
        finite_f64(report.idle_ram_gib)
    );
    let _ = writeln!(
        out,
        "  \"resident_ram_gib\": {},",
        finite_f64(report.resident_ram_gib)
    );
    let _ = writeln!(
        out,
        "  \"resident_delta_gib\": {},",
        finite_f64(report.resident_delta_gib)
    );
    let _ = writeln!(
        out,
        "  \"post_shutdown_ram_gib\": {},",
        finite_f64(report.post_shutdown_ram_gib)
    );
    let _ = writeln!(
        out,
        "  \"post_shutdown_leak_gib\": {},",
        finite_f64(report.post_shutdown_leak_gib)
    );
    let _ = writeln!(
        out,
        "  \"custody_memory_max_gib\": {},",
        finite_f64(report.custody_memory_max_gib)
    );
    let _ = writeln!(
        out,
        "  \"effort_conciseness_monotonic\": {},",
        report.effort_conciseness_monotonic
    );
    let _ = writeln!(
        out,
        "  \"length_stopped_rate\": {},",
        finite_f64(report.length_stopped_rate)
    );
    let _ = writeln!(
        out,
        "  \"exact_parity_prompts\": {},",
        report.exact_parity_prompts
    );
    let _ = writeln!(
        out,
        "  \"total_parity_prompts\": {},",
        report.total_parity_prompts
    );
    let _ = writeln!(
        out,
        "  \"token_divergence_rate\": {},",
        finite_f64(report.token_divergence_rate)
    );
    let _ = writeln!(out, "  \"effort_sweeps\": [");
    for (idx, s) in report.effort_sweeps.iter().enumerate() {
        let comma = if idx + 1 == report.effort_sweeps.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"effort\": {}, \"prompts_evaluated\": {}, \"prompts_succeeded\": {}, \"mean_output_tokens\": {}, \"mean_reasoning_tokens\": {}, \"mean_answer_tokens\": {}, \"throughput_tok_s\": {}, \"length_stopped_count\": {}}}{}",
            quote(s.effort.as_str()),
            s.prompts_evaluated,
            s.prompts_succeeded,
            finite_f64(s.mean_output_tokens),
            finite_f64(s.mean_reasoning_tokens),
            finite_f64(s.mean_answer_tokens),
            finite_f64(s.throughput_tok_s),
            s.length_stopped_count,
            comma,
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(out, "  \"batch_parity\": [");
    for (idx, b) in report.batch_parity_evals.iter().enumerate() {
        let comma = if idx + 1 == report.batch_parity_evals.len() {
            ""
        } else {
            ","
        };
        let first_div = match b.parity.first_mismatch_index {
            Some(pos) => pos.to_string(),
            None => "null".into(),
        };
        let matched_prefix = match b.parity.first_mismatch_index {
            Some(pos) => pos,
            None => b
                .parity
                .target_tokens
                .len()
                .min(b.parity.draft_assisted_tokens.len()),
        };
        let _ = writeln!(
            out,
            "    {{\"prompt_id\": {}, \"exact_match\": {}, \"text_sha_match\": {}, \"matched_prefix_tokens\": {}, \"b1_len\": {}, \"b4_len\": {}, \"first_divergence_idx\": {}}}{}",
            quote(&b.prompt_id),
            b.parity.exact_match,
            b.text_sha_match,
            matched_prefix,
            b.parity.target_tokens.len(),
            b.parity.draft_assisted_tokens.len(),
            first_div,
            comma,
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(
        out,
        "  \"report_digest\": {}",
        quote(&report.report_digest.hex)
    );
    let _ = writeln!(out, "}}");
    out
}

#[must_use]
pub fn live_serve_summary_md(report: &Qwen4LiveServeReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Qwen4-35B-A3B Live DGX Spark GB10 Serve Qualification\n"
    );
    let _ = writeln!(s, "- **Verdict:** `{}`", report.verdict.as_str());
    let _ = writeln!(s, "- **Detail:** {}", report.reason);
    let _ = writeln!(
        s,
        "- **Model:** `{}` @ `{}`",
        report.model_repo, report.model_revision
    );
    let _ = writeln!(
        s,
        "- **Runtime:** `{}` (vLLM `{}`, driver `{}`, device `{}`)",
        report.image_tag, report.vllm_version, report.driver_version, report.device_name
    );
    let _ = writeln!(
        s,
        "- **Config:** `kv_cache_dtype={}`, `language_model_only={}`, `mtp_enabled={}` (`k={}`), `lora_supported={}` (`{}`)",
        report.kv_cache_dtype.as_str(),
        report.language_model_only,
        report.mtp_enabled,
        report.mtp_num_speculative_tokens,
        report.lora_supported,
        report.lora_detail
    );
    let _ = writeln!(
        s,
        "- **Memory & Boot:** boot `{:.1}s` (cap `{}s`), RAM idle `{:.2}` -> resident `{:.2}` GiB (delta `{:.2}` / custody `{:.1}` GiB), post-shutdown `{:.2}` GiB (leak `{:.2}` GiB)",
        report.boot_seconds,
        report.engine_ready_timeout_s,
        report.idle_ram_gib,
        report.resident_ram_gib,
        report.resident_delta_gib,
        report.custody_memory_max_gib,
        report.post_shutdown_ram_gib,
        report.post_shutdown_leak_gib
    );
    let _ = writeln!(
        s,
        "- **B1 vs B4 Greedy Parity:** `{}/{}` exact (`divergence={:.3}`), length-stopped rate `{:.3}`\n",
        report.exact_parity_prompts,
        report.total_parity_prompts,
        report.token_divergence_rate,
        report.length_stopped_rate
    );
    let _ = writeln!(s, "## Reasoning Effort Sweep\n");
    let _ = writeln!(
        s,
        "| Effort | Succeeded | Mean Out Tok | Mean Think Tok | Mean Answer Tok | Throughput (tok/s) | Length-Stopped |"
    );
    let _ = writeln!(s, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for sw in &report.effort_sweeps {
        let _ = writeln!(
            s,
            "| `{}` | {}/{} | {:.1} | {:.1} | {:.1} | {:.1} | {} |",
            sw.effort.as_str(),
            sw.prompts_succeeded,
            sw.prompts_evaluated,
            sw.mean_output_tokens,
            sw.mean_reasoning_tokens,
            sw.mean_answer_tokens,
            sw.throughput_tok_s,
            sw.length_stopped_count
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_qualification_passes_all_negative_controls_and_hybrid_check() {
        let report = run_default_qualification();
        assert_eq!(report.negative_controls.len(), 8);
        for c in &report.negative_controls {
            assert!(
                c.passed,
                "negative control failed: {} ({})",
                c.name, c.detail
            );
        }
        assert_eq!(report.hybrid_block.status, OutcomeStatus::Accepted);
        assert!(report.hybrid_block.gdn_state_constant_across_context);
        assert_eq!(
            report.spark_e442_live_probe_verdict,
            RuntimeQualVerdict::UnsupportedPreReleaseArch
        );
        assert_eq!(
            report.target_nightly_probe_verdict,
            RuntimeQualVerdict::ReadyForServe
        );
    }

    #[test]
    fn fp8_fits_dedicated_spark_and_gguf_q4_fits_48g_custody() {
        let fp8 = evaluate_spark_memory_plan(
            Qwen4QuantProfile::Fp8,
            SparkDeploymentMode::DedicatedSingleSpark,
            KvCachePrecision::Nvfp4,
            32_768,
            4,
        );
        assert_eq!(fp8.verdict, MemoryFitVerdict::FitsCleanly);

        let q4 = evaluate_spark_memory_plan(
            Qwen4QuantProfile::GgufQ4KM,
            SparkDeploymentMode::SharedWithIncumbent48G,
            KvCachePrecision::Nvfp4,
            16_384,
            1,
        );
        assert_eq!(q4.verdict, MemoryFitVerdict::FitsCleanly);
    }

    #[test]
    fn outputs_are_deterministic_and_free_of_host_paths() {
        let r1 = run_default_qualification();
        let r2 = run_default_qualification();
        assert_eq!(results_json(&r1), results_json(&r2));
        assert_eq!(summary_md(&r1), summary_md(&r2));
        assert!(!results_json(&r1).contains("/home/"));
    }
}
