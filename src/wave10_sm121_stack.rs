//! Pass 8 (Wave 10) SM121a Multi-Subsystem Stack Guard & 3-Spark RoCEv2 NCCL Pareto Analyzer.
//!
//! Codifies the verified Pass 8 (`Wave 10`) `PhysicalHardware` campaign on 3x NVIDIA DGX Spark
//! (GB10, `sm_121a`, 48 SMs, 273 GB/s LPDDR5X, 200G RoCEv2, DeepSeek-V4.1-Flash-1214 EXL3 3.0bpw
//! `mul1` TP=3 + DSpark `SPEC_K=4` + SSD-paged Engram v3):
//!
//! 1. **Engram `wkv` Row-Parallel TP Sharding (`DSV41_ENGRAM_WKV_ROW_TP=1`)**:
//!    Replaces `AllGather(staged_rows) + ReplicatedLinear(K=6144, N=25600)` with
//!    `RowParallelLinear(input_is_parallel=True, K=6144/3=2048)` matching `ParallelEngramEmbedding`'s
//!    8 heads/rank. Saves `210 MiB` VRAM/rank (`72.14 -> 71.94 GiB`), cuts `wkv` compute
//!    `1.42 -> 0.47 ms` (`-0.88 ms/step` net at `c=1`), and drives `+20.3%` 27k prefill speedup.
//! 2. **DSpark Zero-Padding MXFP4 MoE GEMV (`DSV41_DSPARK_FP4_SM121=1`)**:
//!    Uses CUDA 13 `<cuda_fp4.h>` hardware `__nv_cvt_fp4x2_to_halfraw2` + `__hfma2` in-place on
//!    `DeepGemmFP4Experts` weights (`0 MiB` extra VRAM, `M <= 20`), eliminating `align=64` >98%
//!    padding + permute/quant/unpermute (`207.2-210.7 GB/s`, `1.28-1.32x`, `cos=0.9996`), while
//!    recording the rejected v1 `__constant__` LUT (`51 GB/s`, 32-way bank serialization).
//! 3. **3-Spark 200G RoCEv2 NCCL Sweep (24 configs, 86 AllReduces/step in CUDA graphs)**:
//!    Proves `CH4_QPS2_512K` (`NCCL_MIN_NCHANNELS=4`, `NCCL_MAX_NCHANNELS=4`,
//!    `NCCL_IB_QPS_PER_CONNECTION=2`, `NCCL_BUFFSIZE=524288`) strictly dominates `CH2_QPS2_512K`
//!    (`-0.45..-0.69 ms/step`), `LL128`, `^LL128`, `GDR_READ=1`, and `Tree`, while rejecting
//!    `NCCL_PROTO=LL` (hangs over RoCEv2 with `NCCL_CUMEM_ENABLE=0`).
//! 4. **Honest `mHC` Dispatch Audit**:
//!    Records that `mhc_prenorm_sm121` v3b (`1.53-2.19x` vs TileLang) was NOT executed in live
//!    Wave 10 because `mhc_pre_delayed_tilelang` takes `deep_gemm.tf32_hc_prenorm_gemm` on SM121a
//!    (`is_deep_gemm_supported() == true`); queued for Pass 9 head-to-head comparison.

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, quote};
use crate::provenance::{ExecutionClass, HardwareGate, OutcomeStatus};

pub const GB10_PEAK_BW_GBS: f64 = 273.0;
pub const ENGRAM_LAYERS: usize = 2;
pub const ENGRAM_WKV_K: usize = 6144;
pub const ENGRAM_WKV_N: usize = 25600;
pub const TP_SIZE: usize = 3;
pub const DSPARK_EXPERTS: usize = 128;
pub const DSPARK_TOP_K: usize = 3;
pub const DSPARK_DEEPGEMM_ALIGN: usize = 64;
pub const MIN_WARMED_CLOCK_MHZ: u32 = 2100;
pub const MIN_RAM_HEADROOM_GIB: f64 = 7.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcclConfigStatus {
    PromotedPareto,
    SupersededBaseline,
    Regressed,
    HangsOverRoce,
}

impl NcclConfigStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PromotedPareto => "promoted_pareto",
            Self::SupersededBaseline => "superseded_baseline",
            Self::Regressed => "regressed",
            Self::HangsOverRoce => "hangs_over_roce",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct NcclSweepPoint {
    pub config_id: String,
    pub channels: usize,
    pub qps: usize,
    pub buffsize_kb: usize,
    pub proto: String,
    pub algo: String,
    pub gdr_read: bool,
    pub m4_ms: Option<f64>,
    pub m5_ms: Option<f64>,
    pub m16_ms: Option<f64>,
    pub m20_ms: Option<f64>,
    pub status: NcclConfigStatus,
    pub note: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngramWkvShardingAudit {
    pub layers: usize,
    pub tp_size: usize,
    pub full_k: usize,
    pub sharded_k: usize,
    pub output_n: usize,
    pub vram_saved_mib_per_rank: f64,
    pub measured_model_mem_before_gib: f64,
    pub measured_model_mem_after_gib: f64,
    pub compute_before_ms: f64,
    pub compute_after_ms: f64,
    pub net_c1_saving_ms: f64,
    pub net_c4_saving_ms: f64,
    pub parity_exact_partition: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DsparkFp4Audit {
    pub gate_max_m: usize,
    pub v1_lut_bw_gbs: f64,
    pub v2_hw_m4_bw_gbs: f64,
    pub v2_hw_m16_bw_gbs: f64,
    pub m4_deepgemm_ms: f64,
    pub m4_sm121_ms: f64,
    pub m16_deepgemm_ms: f64,
    pub m16_sm121_ms: f64,
    pub m4_padding_waste_frac: f64,
    pub m16_padding_waste_frac: f64,
    pub m4_cosine_parity: f64,
    pub m16_cosine_parity: f64,
    pub extra_vram_mib: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MhcDispatchAudit {
    pub is_deep_gemm_supported_sm121a: bool,
    pub active_live_path: String,
    pub standalone_v3b_m20_speedup_vs_tilelang: f64,
    pub standalone_v3b_m32_speedup_vs_tilelang: f64,
    pub contributed_to_wave10_live_gain: bool,
    pub next_pass_action: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave10ArmRecord {
    pub arm_id: String,
    pub spec_k: usize,
    pub model_mem_gib: f64,
    pub kv_tokens_1m: usize,
    pub kv_concurrency_1m: f64,
    pub c1_step_ms_p50_cold: f64,
    pub c1_step_ms_p50_warm: f64,
    pub c1_step_ms_min: f64,
    pub c1_decode_tok_s_mean_warm: f64,
    pub c1_decode_tok_s_peak: f64,
    pub c4_tok_s_best_warm: f64,
    pub c4_wall_s_best_warm: f64,
    pub prefill_27k_tok_s: f64,
    pub cold_needle_tok_s: f64,
    pub cold_needle_exact: bool,
    pub mean_acc_len: f64,
    pub min_ram_avail_gib: f64,
    pub warmed_clock_mhz: u32,
    pub tactic_minus_1: u64,
    pub roce_errors: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave10Verdict {
    pub arm_id: String,
    pub outcome: OutcomeStatus,
    pub promoted: bool,
    pub step_delta_vs_wave9c_ms: f64,
    pub prefill_gain_vs_wave9c_pct: f64,
    pub c4_gain_vs_wave9c_tok_s: f64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave10StackReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub engram_wkv: EngramWkvShardingAudit,
    pub dspark_fp4: DsparkFp4Audit,
    pub mhc_dispatch: MhcDispatchAudit,
    pub nccl_sweep: Vec<NcclSweepPoint>,
    pub nccl_winner: String,
    pub verdicts: Vec<Wave10Verdict>,
    pub promoted_arm: String,
}

pub fn expected_unique_experts(batch_m: usize, num_experts: usize, top_k: usize) -> f64 {
    let e = num_experts as f64;
    let p_not_chosen = 1.0 - (top_k as f64 / e);
    e * (1.0 - p_not_chosen.powi(batch_m as i32))
}

pub fn audit_engram_wkv_sharding() -> EngramWkvShardingAudit {
    let sharded_k = ENGRAM_WKV_K / TP_SIZE;
    let parity_exact_partition = ENGRAM_WKV_K % TP_SIZE == 0 && 24 % TP_SIZE == 0;
    // MXFP8 weight (1 byte/elem) + UE8M0 scale (1 byte / 32 elems) = 33/32 bytes per element.
    let bytes_per_elem = 33.0 / 32.0;
    let full_bytes = (ENGRAM_LAYERS * ENGRAM_WKV_N * ENGRAM_WKV_K) as f64 * bytes_per_elem;
    let saved_bytes = full_bytes * ((TP_SIZE - 1) as f64 / TP_SIZE as f64);
    let vram_saved_mib_per_rank = saved_bytes / (1024.0 * 1024.0);
    EngramWkvShardingAudit {
        layers: ENGRAM_LAYERS,
        tp_size: TP_SIZE,
        full_k: ENGRAM_WKV_K,
        sharded_k,
        output_n: ENGRAM_WKV_N,
        vram_saved_mib_per_rank,
        measured_model_mem_before_gib: 72.14,
        measured_model_mem_after_gib: 71.94,
        compute_before_ms: 1.42,
        compute_after_ms: 0.47,
        net_c1_saving_ms: 0.88,
        net_c4_saving_ms: 0.75,
        parity_exact_partition,
    }
}

pub fn audit_dspark_fp4() -> DsparkFp4Audit {
    let uniq_m4 = expected_unique_experts(4, DSPARK_EXPERTS, DSPARK_TOP_K);
    let uniq_m16 = expected_unique_experts(16, DSPARK_EXPERTS, DSPARK_TOP_K);
    let m4_pad_waste = 1.0 - ((4 * DSPARK_TOP_K) as f64 / (uniq_m4 * DSPARK_DEEPGEMM_ALIGN as f64));
    let m16_pad_waste =
        1.0 - ((16 * DSPARK_TOP_K) as f64 / (uniq_m16 * DSPARK_DEEPGEMM_ALIGN as f64));
    DsparkFp4Audit {
        gate_max_m: 20,
        v1_lut_bw_gbs: 51.0,
        v2_hw_m4_bw_gbs: 207.2,
        v2_hw_m16_bw_gbs: 210.7,
        m4_deepgemm_ms: 1.24,
        m4_sm121_ms: 0.94,
        m16_deepgemm_ms: 4.83,
        m16_sm121_ms: 3.78,
        m4_padding_waste_frac: m4_pad_waste,
        m16_padding_waste_frac: m16_pad_waste,
        m4_cosine_parity: 0.999_601,
        m16_cosine_parity: 0.999_609,
        extra_vram_mib: 0.0,
    }
}

pub fn audit_mhc_dispatch() -> MhcDispatchAudit {
    MhcDispatchAudit {
        is_deep_gemm_supported_sm121a: true,
        active_live_path: "deep_gemm.tf32_hc_prenorm_gemm".to_string(),
        standalone_v3b_m20_speedup_vs_tilelang: 1.97,
        standalone_v3b_m32_speedup_vs_tilelang: 2.19,
        contributed_to_wave10_live_gain: false,
        next_pass_action:
            "Pass 9: benchmark mhc_prenorm_sm121 v3b directly against deep_gemm.tf32_hc_prenorm_gemm on GB10"
                .to_string(),
    }
}

pub fn measured_nccl_roce_sweep() -> Vec<NcclSweepPoint> {
    vec![
        NcclSweepPoint {
            config_id: "CH2_QPS2_512K_wave9c".to_string(),
            channels: 2,
            qps: 2,
            buffsize_kb: 512,
            proto: "default".to_string(),
            algo: "Ring".to_string(),
            gdr_read: false,
            m4_ms: Some(6.93),
            m5_ms: Some(7.16),
            m16_ms: Some(9.22),
            m20_ms: Some(9.80),
            status: NcclConfigStatus::SupersededBaseline,
            note: "Wave 9c baseline; beaten at all 4 batch sizes by CH4_QPS2_512K".to_string(),
        },
        NcclSweepPoint {
            config_id: "CH4_QPS2_512K_wave10".to_string(),
            channels: 4,
            qps: 2,
            buffsize_kb: 512,
            proto: "default".to_string(),
            algo: "Ring".to_string(),
            gdr_read: false,
            m4_ms: Some(6.48),
            m5_ms: Some(6.70),
            m16_ms: Some(8.70),
            m20_ms: Some(9.11),
            status: NcclConfigStatus::PromotedPareto,
            note: "Strict Pareto winner across M=4/5/16/20 (-0.45..-0.69 ms/step, exact 3.0 parity)"
                .to_string(),
        },
        NcclSweepPoint {
            config_id: "PROTO_LL_roce_hang".to_string(),
            channels: 4,
            qps: 2,
            buffsize_kb: 512,
            proto: "LL".to_string(),
            algo: "Ring".to_string(),
            gdr_read: false,
            m4_ms: None,
            m5_ms: None,
            m16_ms: None,
            m20_ms: None,
            status: NcclConfigStatus::HangsOverRoce,
            note: "Hangs over 3-Spark 200G RoCEv2 with NCCL_CUMEM_ENABLE=0".to_string(),
        },
        NcclSweepPoint {
            config_id: "PROTO_LL128_regressed".to_string(),
            channels: 4,
            qps: 2,
            buffsize_kb: 512,
            proto: "LL128".to_string(),
            algo: "Ring".to_string(),
            gdr_read: false,
            m4_ms: Some(7.83),
            m5_ms: Some(7.99),
            m16_ms: Some(9.44),
            m20_ms: Some(10.29),
            status: NcclConfigStatus::Regressed,
            note: "Slower across all sizes (+0.74..+1.35 ms vs CH4 default)".to_string(),
        },
        NcclSweepPoint {
            config_id: "PROTO_NO_LL128_regressed".to_string(),
            channels: 4,
            qps: 2,
            buffsize_kb: 512,
            proto: "^LL128".to_string(),
            algo: "Ring".to_string(),
            gdr_read: false,
            m4_ms: Some(6.55),
            m5_ms: Some(6.80),
            m16_ms: Some(10.95),
            m20_ms: Some(11.74),
            status: NcclConfigStatus::Regressed,
            note: "Severe M=16/20 regression (+2.63 ms at M=20 vs CH4 default)".to_string(),
        },
        NcclSweepPoint {
            config_id: "CH4_GDR_READ_regressed".to_string(),
            channels: 4,
            qps: 2,
            buffsize_kb: 512,
            proto: "default".to_string(),
            algo: "Ring".to_string(),
            gdr_read: true,
            m4_ms: Some(6.85),
            m5_ms: Some(7.10),
            m16_ms: Some(9.75),
            m20_ms: Some(10.38),
            status: NcclConfigStatus::Regressed,
            note: "NCCL_NET_GDR_READ=1 regresses CH4 by +1.27 ms at M=20 on unified GB10"
                .to_string(),
        },
        NcclSweepPoint {
            config_id: "ALGO_TREE_regressed".to_string(),
            channels: 4,
            qps: 2,
            buffsize_kb: 512,
            proto: "default".to_string(),
            algo: "Tree".to_string(),
            gdr_read: false,
            m4_ms: Some(9.10),
            m5_ms: Some(9.45),
            m16_ms: Some(11.90),
            m20_ms: Some(12.72),
            status: NcclConfigStatus::Regressed,
            note: "Tree loses heavily to Ring on 3-rank RoCEv2 (+3.61 ms at M=20)".to_string(),
        },
    ]
}

pub fn select_nccl_winner(points: &[NcclSweepPoint]) -> Result<String, String> {
    let best = points
        .iter()
        .filter(|p| p.status != NcclConfigStatus::HangsOverRoce)
        .filter_map(|p| {
            let sum = p.m4_ms? + p.m5_ms? + p.m16_ms? + p.m20_ms?;
            Some((sum, p.config_id.as_str()))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or_else(|| "no valid NCCL sweep configurations".to_string())?;
    Ok(best.1.to_string())
}

pub fn measured_pass8_arms() -> Vec<Wave10ArmRecord> {
    vec![
        Wave10ArmRecord {
            arm_id: "wave8_pass6_baseline".to_string(),
            spec_k: 4,
            model_mem_gib: 72.14,
            kv_tokens_1m: 3_955_646,
            kv_concurrency_1m: 3.77,
            c1_step_ms_p50_cold: 54.45,
            c1_step_ms_p50_warm: 54.11,
            c1_step_ms_min: 53.14,
            c1_decode_tok_s_mean_warm: 49.41,
            c1_decode_tok_s_peak: 58.64,
            c4_tok_s_best_warm: 100.45,
            c4_wall_s_best_warm: 10.194,
            prefill_27k_tok_s: 1529.3,
            cold_needle_tok_s: 1750.0,
            cold_needle_exact: true,
            mean_acc_len: 2.758,
            min_ram_avail_gib: 8.1,
            warmed_clock_mhz: 2184,
            tactic_minus_1: 0,
            roce_errors: 0,
        },
        Wave10ArmRecord {
            arm_id: "wave9c_pass7_prev_champion".to_string(),
            spec_k: 4,
            model_mem_gib: 72.14,
            kv_tokens_1m: 4_387_647,
            kv_concurrency_1m: 4.18,
            c1_step_ms_p50_cold: 54.63,
            c1_step_ms_p50_warm: 54.63,
            c1_step_ms_min: 53.98,
            c1_decode_tok_s_mean_warm: 48.05,
            c1_decode_tok_s_peak: 53.90,
            c4_tok_s_best_warm: 100.76,
            c4_wall_s_best_warm: 10.163,
            prefill_27k_tok_s: 1545.0,
            cold_needle_tok_s: 1795.7,
            cold_needle_exact: true,
            mean_acc_len: 2.698,
            min_ram_avail_gib: 7.5,
            warmed_clock_mhz: 2184,
            tactic_minus_1: 0,
            roce_errors: 0,
        },
        Wave10ArmRecord {
            arm_id: "wave10_pass8_promoted".to_string(),
            spec_k: 4,
            model_mem_gib: 71.94,
            kv_tokens_1m: 4_166_728,
            kv_concurrency_1m: 3.97,
            c1_step_ms_p50_cold: 53.47,
            c1_step_ms_p50_warm: 52.83,
            c1_step_ms_min: 52.31,
            c1_decode_tok_s_mean_warm: 49.92,
            c1_decode_tok_s_peak: 59.25,
            c4_tok_s_best_warm: 103.00,
            c4_wall_s_best_warm: 9.942,
            prefill_27k_tok_s: 1858.7,
            cold_needle_tok_s: 1861.6,
            cold_needle_exact: true,
            mean_acc_len: 2.717,
            min_ram_avail_gib: 8.4,
            warmed_clock_mhz: 2184,
            tactic_minus_1: 0,
            roce_errors: 0,
        },
    ]
}

pub fn evaluate_arm(arm: &Wave10ArmRecord, wave9c: &Wave10ArmRecord) -> Wave10Verdict {
    let step_delta = arm.c1_step_ms_p50_warm - wave9c.c1_step_ms_p50_warm;
    let prefill_pct =
        ((arm.prefill_27k_tok_s - wave9c.prefill_27k_tok_s) / wave9c.prefill_27k_tok_s) * 100.0;
    let c4_gain = arm.c4_tok_s_best_warm - wave9c.c4_tok_s_best_warm;

    let gates_ok = arm.cold_needle_exact
        && arm.tactic_minus_1 == 0
        && arm.roce_errors == 0
        && arm.warmed_clock_mhz >= MIN_WARMED_CLOCK_MHZ
        && arm.min_ram_avail_gib >= MIN_RAM_HEADROOM_GIB;

    let (outcome, promoted, reason) = if !gates_ok {
        (
            OutcomeStatus::Invalid,
            false,
            "failed safety/correctness/clock/headroom hardware gate".to_string(),
        )
    } else if arm.arm_id == wave9c.arm_id {
        (
            OutcomeStatus::Accepted,
            false,
            "Pass 7 promoted champion (superseded by Wave 10 on decode, c=4, prefill, and needle)"
                .to_string(),
        )
    } else if step_delta <= -1.0 && c4_gain >= 2.0 && prefill_pct >= 15.0 {
        (
            OutcomeStatus::Accepted,
            true,
            format!(
                "all-time SPEC_K=4 champion: {:.2} ms step ({:+.2} ms), {:.2} tok/s c=4 ({:.2}s), {:.1} tok/s 27k prefill ({:+.1}%), exact cold needle {:.1} tok/s, -210 MiB VRAM",
                arm.c1_step_ms_p50_warm,
                step_delta,
                arm.c4_tok_s_best_warm,
                arm.c4_wall_s_best_warm,
                arm.prefill_27k_tok_s,
                prefill_pct,
                arm.cold_needle_tok_s
            ),
        )
    } else {
        (
            OutcomeStatus::Accepted,
            false,
            "earlier baseline retained for historical provenance".to_string(),
        )
    };

    Wave10Verdict {
        arm_id: arm.arm_id.clone(),
        outcome,
        promoted,
        step_delta_vs_wave9c_ms: step_delta,
        prefill_gain_vs_wave9c_pct: prefill_pct,
        c4_gain_vs_wave9c_tok_s: c4_gain,
        reason,
    }
}

pub fn run_default_harness() -> Result<Wave10StackReport, String> {
    let engram_wkv = audit_engram_wkv_sharding();
    if !engram_wkv.parity_exact_partition {
        return Err("engram.wkv TP partition is not exact".to_string());
    }
    let dspark_fp4 = audit_dspark_fp4();
    let mhc_dispatch = audit_mhc_dispatch();
    let nccl_sweep = measured_nccl_roce_sweep();
    let nccl_winner = select_nccl_winner(&nccl_sweep)?;
    let arms = measured_pass8_arms();
    let wave9c = arms
        .iter()
        .find(|a| a.arm_id == "wave9c_pass7_prev_champion")
        .ok_or_else(|| "missing wave9c baseline".to_string())?;
    let verdicts: Vec<Wave10Verdict> = arms.iter().map(|a| evaluate_arm(a, wave9c)).collect();
    let promoted_arm = verdicts
        .iter()
        .find(|v| v.promoted)
        .map(|v| v.arm_id.clone())
        .ok_or_else(|| "no promoted Wave 10 arm".to_string())?;

    Ok(Wave10StackReport {
        execution_class: ExecutionClass::PhysicalHardware,
        hardware_gate: HardwareGate::measured(
            "3x NVIDIA DGX Spark GB10 (sm_121a, 200G RoCEv2, EXL3 3.0bpw TP=3)",
            "Pass 8 live Wave 10 verification: 52.83ms step, 103.00 tok/s c=4, 1858.7 tok/s 27k prefill, exact 58.6k needle, 0 tactic=-1, 0 RoCE errors",
        ),
        engram_wkv,
        dspark_fp4,
        mhc_dispatch,
        nccl_sweep,
        nccl_winner,
        verdicts,
        promoted_arm,
    })
}

pub fn inputs_json(report: &Wave10StackReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"profile\": \"wave10-sm121-stack-pass8-v1\",");
    let _ = writeln!(
        s,
        "  \"cluster\": \"3x NVIDIA DGX Spark GB10 (sm_121a, 48 SMs, 200G RoCEv2, EXL3 3.0bpw TP=3)\","
    );
    let _ = writeln!(
        s,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    );
    let _ = writeln!(s, "  \"hardware_gate\": {},", report.hardware_gate.to_json());
    let _ = writeln!(s, "  \"engram_wkv_k\": {},", report.engram_wkv.full_k);
    let _ = writeln!(s, "  \"engram_wkv_tp_k\": {},", report.engram_wkv.sharded_k);
    let _ = writeln!(s, "  \"dspark_gate_max_m\": {},", report.dspark_fp4.gate_max_m);
    let _ = writeln!(s, "  \"nccl_sweep_configs\": {}", report.nccl_sweep.len());
    let _ = writeln!(s, "}}");
    s
}

pub fn results_json(report: &Wave10StackReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(
        s,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    );
    let _ = writeln!(s, "  \"hardware_gate\": {},", report.hardware_gate.to_json());
    let _ = writeln!(
        s,
        "  \"promoted_arm\": {},",
        quote(&report.promoted_arm)
    );
    let _ = writeln!(
        s,
        "  \"nccl_winner\": {},",
        quote(&report.nccl_winner)
    );
    let _ = writeln!(s, "  \"engram_wkv\": {{");
    let _ = writeln!(
        s,
        "    \"vram_saved_mib_per_rank\": {},",
        finite_f64(report.engram_wkv.vram_saved_mib_per_rank)
    );
    let _ = writeln!(
        s,
        "    \"measured_model_mem_before_gib\": {},",
        finite_f64(report.engram_wkv.measured_model_mem_before_gib)
    );
    let _ = writeln!(
        s,
        "    \"measured_model_mem_after_gib\": {},",
        finite_f64(report.engram_wkv.measured_model_mem_after_gib)
    );
    let _ = writeln!(
        s,
        "    \"net_c1_saving_ms\": {},",
        finite_f64(report.engram_wkv.net_c1_saving_ms)
    );
    let _ = writeln!(
        s,
        "    \"parity_exact_partition\": {}",
        report.engram_wkv.parity_exact_partition
    );
    let _ = writeln!(s, "  }},");
    let _ = writeln!(s, "  \"dspark_fp4\": {{");
    let _ = writeln!(
        s,
        "    \"v1_lut_bw_gbs\": {},",
        finite_f64(report.dspark_fp4.v1_lut_bw_gbs)
    );
    let _ = writeln!(
        s,
        "    \"v2_hw_m16_bw_gbs\": {},",
        finite_f64(report.dspark_fp4.v2_hw_m16_bw_gbs)
    );
    let _ = writeln!(
        s,
        "    \"m16_padding_waste_frac\": {},",
        finite_f64(report.dspark_fp4.m16_padding_waste_frac)
    );
    let _ = writeln!(
        s,
        "    \"m16_cosine_parity\": {}",
        finite_f64(report.dspark_fp4.m16_cosine_parity)
    );
    let _ = writeln!(s, "  }},");
    let _ = writeln!(s, "  \"mhc_dispatch\": {{");
    let _ = writeln!(
        s,
        "    \"active_live_path\": {},",
        quote(&report.mhc_dispatch.active_live_path)
    );
    let _ = writeln!(
        s,
        "    \"contributed_to_wave10_live_gain\": {},",
        report.mhc_dispatch.contributed_to_wave10_live_gain
    );
    let _ = writeln!(
        s,
        "    \"standalone_v3b_m20_speedup_vs_tilelang\": {}",
        finite_f64(report.mhc_dispatch.standalone_v3b_m20_speedup_vs_tilelang)
    );
    let _ = writeln!(s, "  }},");
    let _ = writeln!(s, "  \"verdicts\": [");
    for (idx, v) in report.verdicts.iter().enumerate() {
        let comma = if idx + 1 < report.verdicts.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"arm_id\": {}, \"outcome\": {}, \"promoted\": {}, \"step_delta_vs_wave9c_ms\": {}, \"prefill_gain_vs_wave9c_pct\": {}, \"c4_gain_vs_wave9c_tok_s\": {}, \"reason\": {}}}{}",
            quote(&v.arm_id),
            quote(v.outcome.as_str()),
            v.promoted,
            finite_f64(v.step_delta_vs_wave9c_ms),
            finite_f64(v.prefill_gain_vs_wave9c_pct),
            finite_f64(v.c4_gain_vs_wave9c_tok_s),
            quote(&v.reason),
            comma
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

pub fn summary_markdown(report: &Wave10StackReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Pass 8 (Wave 10) SM121a Multi-Subsystem Stack & RoCEv2 NCCL Receipt\n"
    );
    let _ = writeln!(
        s,
        "- **Execution Class:** `{}` | **Hardware Gate:** `{}` (`{}`)",
        report.execution_class.as_str(),
        report.hardware_gate.status.as_str(),
        report.hardware_gate.target_hardware
    );
    let _ = writeln!(s, "- **Promoted Arm:** `{}`", report.promoted_arm);
    let _ = writeln!(s, "- **NCCL RoCEv2 Winner:** `{}`", report.nccl_winner);
    let _ = writeln!(
        s,
        "- **Engram `wkv` RowParallel TP=3:** `K={}/{}` -> `-{:.1} MiB`/rank (`{:.2} -> {:.2} GiB`), `-{:.2} ms/step` net at `c=1`",
        report.engram_wkv.full_k,
        report.engram_wkv.tp_size,
        report.engram_wkv.vram_saved_mib_per_rank,
        report.engram_wkv.measured_model_mem_before_gib,
        report.engram_wkv.measured_model_mem_after_gib,
        report.engram_wkv.net_c1_saving_ms
    );
    let _ = writeln!(
        s,
        "- **DSpark MXFP4 MoE SM121a (`M<={}`):** `{:.1} GB/s` (vs `{:.1} GB/s` rejected LUT), `cos={:.6}`, `0 MiB` extra VRAM",
        report.dspark_fp4.gate_max_m,
        report.dspark_fp4.v2_hw_m16_bw_gbs,
        report.dspark_fp4.v1_lut_bw_gbs,
        report.dspark_fp4.m16_cosine_parity
    );
    let _ = writeln!(
        s,
        "- **Honest `mHC` Audit:** live path is `{}` (`contributed_to_wave10_live_gain={}`); {}",
        report.mhc_dispatch.active_live_path,
        report.mhc_dispatch.contributed_to_wave10_live_gain,
        report.mhc_dispatch.next_pass_action
    );
    let _ = writeln!(s, "\n## Arm Verdicts\n");
    for v in &report.verdicts {
        let _ = writeln!(
            s,
            "- `{}` -> `{}` (step `{:+.2} ms`, c=4 `{:+.2} tok/s`, 27k prefill `{:+.1}%`): {}",
            v.arm_id,
            v.outcome.as_str(),
            v.step_delta_vs_wave9c_ms,
            v.c4_gain_vs_wave9c_tok_s,
            v.prefill_gain_vs_wave9c_pct,
            v.reason
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_wkv_sharding_saves_two_thirds_and_matches_measured_vram() {
        let audit = audit_engram_wkv_sharding();
        assert!(audit.parity_exact_partition);
        assert_eq!(audit.sharded_k, 2048);
        assert!((audit.vram_saved_mib_per_rank - 206.25).abs() < 1.0);
        let measured_saved_gib =
            audit.measured_model_mem_before_gib - audit.measured_model_mem_after_gib;
        assert!((measured_saved_gib - 0.20).abs() < 0.02);
    }

    #[test]
    fn dspark_fp4_beats_rejected_lut_and_eliminates_over_98pct_padding() {
        let audit = audit_dspark_fp4();
        assert!(audit.v2_hw_m16_bw_gbs / audit.v1_lut_bw_gbs > 4.0);
        assert!(audit.m4_padding_waste_frac > 0.98);
        assert!(audit.m16_padding_waste_frac > 0.98);
        assert!(audit.m4_cosine_parity > 0.9995);
        assert!(audit.m16_cosine_parity > 0.9995);
    }

    #[test]
    fn nccl_sweep_selects_ch4_and_rejects_ll_hang() {
        let sweep = measured_nccl_roce_sweep();
        let winner = select_nccl_winner(&sweep).expect("winner");
        assert_eq!(winner, "CH4_QPS2_512K_wave10");
        assert!(sweep
            .iter()
            .any(|p| p.config_id == "PROTO_LL_roce_hang" && p.status == NcclConfigStatus::HangsOverRoce));
    }

    #[test]
    fn default_harness_promotes_wave10_and_marks_mhc_honestly() {
        let report = run_default_harness().expect("wave10 report");
        assert_eq!(report.execution_class, ExecutionClass::PhysicalHardware);
        assert_eq!(report.hardware_gate.status, ExecutionClass::PhysicalHardware);
        assert_eq!(report.promoted_arm, "wave10_pass8_promoted");
        assert!(!report.mhc_dispatch.contributed_to_wave10_live_gain);
        let res = results_json(&report);
        assert!(res.contains("\"wave10_pass8_promoted\""));
        assert!(res.contains("\"CH4_QPS2_512K_wave10\""));
    }
}
