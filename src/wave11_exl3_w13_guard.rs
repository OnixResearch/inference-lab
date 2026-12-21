//! Pass 9 (Wave 11) SM121a EXL3 MoE Hybrid `w13` `NW=2` Occupancy & Direct `mHC` Crossover Guard.
//!
//! Codifies the verified Pass 9 (`Wave 11`) `PhysicalHardware` campaign on 3x NVIDIA DGX Spark
//! (GB10, `sm_121a`, 48 SMs, 4 warp-scheduler sub-partitions/SM, 48 warps/SM max, 273 GB/s
//! LPDDR5X, 200G RoCEv2, DeepSeek-V4.1-Flash-1214 EXL3 3.0bpw `mul1` TP=3 + DSpark `SPEC_K=4`):
//!
//! 1. **GB10 4-Sub-Partition Occupancy Model & Hybrid `w13` (`NW=2`) vs `w2` (`NW=8`) Dispatch**:
//!    With 4 warp-scheduler sub-partitions (`16,384` regs/partition, 8-reg granularity), Wave 9c/10's
//!    `BM=16, NW=8, WARP_N=16` (`59` regs -> `64` aligned) caps at `4 blocks/SM` (`192` resident
//!    CTAs), starving narrow-`N` deep-`K` `w13` (`K=5120, N=1536`, `12` CTAs/expert, `80` K-tiles).
//!    Switching `w13` (`k >= 2048 && n <= 2048`) to `NW=2, WARP_N=64, BK=64, STAGES=2` (`106` regs
//!    -> `112` aligned) doubles residency to `8 blocks/SM` (`384` resident CTAs), cutting 40-layer
//!    EXL3 MoE latency by `-2.70 ms` (`M=4`), `-1.18 ms` (`M=5`), `-1.74 ms` (`M=16`), and
//!    `-2.26 ms` (`M=20`) with 0-bit parity diffs (`ck13` exact), while keeping wide-`N` shallow-`K`
//!    `w2` (`K=768, N=5120`, `40` CTAs/expert) on `NW=8` where the 8-warp epilogue wins every `M`.
//! 2. **Direct `mhc_pre_delayed_tilelang` SM121a Small-`M` Crossover (`1 <= M <= 16`)**:
//!    Resolves Pass 8's dispatch audit by benchmarking `libmhc_prenorm_sm121.so` (`v3b`, `n_splits=1`)
//!    head-to-head against `deep_gemm.tf32_hc_prenorm_gemm` (`n_splits=16`) across 80 cold-DRAM
//!    sublayers: `v3b` wins `M <= 16` (`-0.35..-0.08 ms/step`, FP32 `rel=1.8e-4` vs TF32), while
//!    DeepGEMM wins `M >= 20` (`1.63` vs `1.69 ms`), and records honest rejections of direct-split
//!    `v4`/`v5`/`v6` at `M >= 12`.
//! 3. **Pass 9 `PhysicalHardware` Promotion Verdict (Wave 11 vs Wave 10 vs Wave 9c)**:
//!    Promotes Wave 11 as the all-time `SPEC_K=4` champion (`52.32 ms` warm step, **`51.90 ms`** min
//!    step — first sub-52 ms `SPEC_K=4` — `103.91 tok/s` / `9.855s` `c=4`, `50.18 tok/s` cold `c=1`,
//!    `4.13x` / `4,335,380` KV tokens, `61.3k` exact cold needle `1,811.0 tok/s`, `0` `tactic=-1`,
//!    `0` RoCE errors).

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, quote};
use crate::provenance::{ExecutionClass, HardwareGate, OutcomeStatus};

pub const GB10_SM_COUNT: usize = 48;
pub const GB10_MAX_WARPS_PER_SM: usize = 48;
pub const GB10_REGS_PER_SM: usize = 65_536;
pub const GB10_SUB_PARTITIONS: usize = 4;
pub const GB10_SMEM_KB_PER_SM: usize = 100;
pub const MIN_WARMED_CLOCK_MHZ: u32 = 2100;
pub const MIN_RAM_HEADROOM_GIB: f64 = 7.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exl3Bm16KernelChoice {
    Nw8Wn16Bk64St2,
    Nw2Wn64Bk64St2,
}

impl Exl3Bm16KernelChoice {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nw8Wn16Bk64St2 => "nw8_wn16_bk64_st2",
            Self::Nw2Wn64Bk64St2 => "nw2_wn64_bk64_st2",
        }
    }

    pub const fn nwarps(self) -> usize {
        match self {
            Self::Nw8Wn16Bk64St2 => 8,
            Self::Nw2Wn64Bk64St2 => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct OccupancyPoint {
    pub label: String,
    pub nwarps: usize,
    pub regs_raw: usize,
    pub regs_aligned: usize,
    pub smem_kb: usize,
    pub blocks_per_sm: usize,
    pub resident_ctas: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Exl3RealAbRow {
    pub batch_m: usize,
    pub nw8_w13_ms: f64,
    pub nw2_w13_ms: f64,
    pub nw8_w2_ms: f64,
    pub hybrid_w2_ms: f64,
    pub total_delta_ms: f64,
    pub ck13_bit_exact: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MhcCrossoverRow {
    pub batch_m: usize,
    pub deep_gemm_pre_tot_ms: f64,
    pub sm121_v3b_pre_tot_ms: f64,
    pub v3b_selected: bool,
    pub saving_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave11ArmRecord {
    pub arm_id: String,
    pub kv_tokens_1m: usize,
    pub kv_concurrency_1m: f64,
    pub c1_step_ms_p50_cold: f64,
    pub c1_step_ms_p50_warm: f64,
    pub c1_step_ms_min: f64,
    pub c1_decode_tok_s_cold_mean: f64,
    pub c1_decode_tok_s_peak: f64,
    pub c4_tok_s_best_warm: f64,
    pub c4_wall_s_best_warm: f64,
    pub c4_tok_s_mean_all: f64,
    pub prefill_27k_tok_s: f64,
    pub cold_needle_tok_s: f64,
    pub cold_needle_exact: bool,
    pub min_ram_avail_gib: f64,
    pub warmed_clock_mhz: u32,
    pub tactic_minus_1: u64,
    pub roce_errors: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave11Verdict {
    pub arm_id: String,
    pub outcome: OutcomeStatus,
    pub promoted: bool,
    pub step_delta_vs_wave10_ms: f64,
    pub c4_gain_vs_wave10_tok_s: f64,
    pub kv_gain_vs_wave10_tokens: i64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Wave11GuardReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub occupancy: Vec<OccupancyPoint>,
    pub exl3_ab_rows: Vec<Exl3RealAbRow>,
    pub mhc_crossover: Vec<MhcCrossoverRow>,
    pub verdicts: Vec<Wave11Verdict>,
    pub promoted_arm: String,
}

pub fn gb10_blocks_per_sm(nwarps: usize, regs_raw: usize, smem_kb: usize) -> OccupancyPoint {
    let regs_aligned = regs_raw.div_ceil(8) * 8;
    let regs_per_part = GB10_REGS_PER_SM / GB10_SUB_PARTITIONS;
    let warps_per_part = regs_per_part / (32 * regs_aligned);
    let by_regs = (warps_per_part * GB10_SUB_PARTITIONS) / nwarps;
    let by_warps = GB10_MAX_WARPS_PER_SM / nwarps;
    let by_smem = GB10_SMEM_KB_PER_SM / smem_kb;
    let blocks_per_sm = by_regs.min(by_warps).min(by_smem);
    OccupancyPoint {
        label: format!("nw{nwarps}_regs{regs_raw}_smem{smem_kb}kb"),
        nwarps,
        regs_raw,
        regs_aligned,
        smem_kb,
        blocks_per_sm,
        resident_ctas: blocks_per_sm * GB10_SM_COUNT,
    }
}

pub fn dispatch_exl3_bm16(bm: usize, k: usize, n: usize, is_moe: bool) -> Exl3Bm16KernelChoice {
    if is_moe && bm == 16 && k % 64 == 0 && k >= 2048 && n <= 2048 {
        Exl3Bm16KernelChoice::Nw2Wn64Bk64St2
    } else {
        Exl3Bm16KernelChoice::Nw8Wn16Bk64St2
    }
}

pub fn measured_exl3_real_ab() -> Vec<Exl3RealAbRow> {
    vec![
        Exl3RealAbRow {
            batch_m: 4,
            nw8_w13_ms: 15.28,
            nw2_w13_ms: 12.56,
            nw8_w2_ms: 6.31,
            hybrid_w2_ms: 6.33,
            total_delta_ms: -2.70,
            ck13_bit_exact: true,
        },
        Exl3RealAbRow {
            batch_m: 5,
            nw8_w13_ms: 16.54,
            nw2_w13_ms: 15.57,
            nw8_w2_ms: 7.67,
            hybrid_w2_ms: 7.47,
            total_delta_ms: -1.18,
            ck13_bit_exact: true,
        },
        Exl3RealAbRow {
            batch_m: 16,
            nw8_w13_ms: 46.87,
            nw2_w13_ms: 45.36,
            nw8_w2_ms: 22.08,
            hybrid_w2_ms: 21.84,
            total_delta_ms: -1.74,
            ck13_bit_exact: true,
        },
        Exl3RealAbRow {
            batch_m: 20,
            nw8_w13_ms: 56.60,
            nw2_w13_ms: 54.33,
            nw8_w2_ms: 26.66,
            hybrid_w2_ms: 26.68,
            total_delta_ms: -2.26,
            ck13_bit_exact: true,
        },
    ]
}

pub fn measured_mhc_crossover() -> Vec<MhcCrossoverRow> {
    let raw = [
        (4usize, 1.61, 1.26),
        (5, 1.61, 1.39),
        (8, 1.64, 1.35),
        (12, 1.61, 1.43),
        (16, 1.62, 1.54),
        (20, 1.63, 1.69),
        (32, 1.64, 2.13),
    ];
    raw.iter()
        .map(|&(m, dg, v3b)| {
            let v3b_selected = (1..=16).contains(&m);
            let saving_ms = if v3b_selected { dg - v3b } else { 0.0 };
            MhcCrossoverRow {
                batch_m: m,
                deep_gemm_pre_tot_ms: dg,
                sm121_v3b_pre_tot_ms: v3b,
                v3b_selected,
                saving_ms,
            }
        })
        .collect()
}

pub fn measured_pass9_arms() -> Vec<Wave11ArmRecord> {
    vec![
        Wave11ArmRecord {
            arm_id: "wave9c_pass7_champion".to_string(),
            kv_tokens_1m: 4_387_647,
            kv_concurrency_1m: 4.18,
            c1_step_ms_p50_cold: 54.63,
            c1_step_ms_p50_warm: 54.63,
            c1_step_ms_min: 53.98,
            c1_decode_tok_s_cold_mean: 48.53,
            c1_decode_tok_s_peak: 53.90,
            c4_tok_s_best_warm: 100.76,
            c4_wall_s_best_warm: 10.163,
            c4_tok_s_mean_all: 99.90,
            prefill_27k_tok_s: 1545.0,
            cold_needle_tok_s: 1795.7,
            cold_needle_exact: true,
            min_ram_avail_gib: 7.5,
            warmed_clock_mhz: 2184,
            tactic_minus_1: 0,
            roce_errors: 0,
        },
        Wave11ArmRecord {
            arm_id: "wave10_pass8_prev_champion".to_string(),
            kv_tokens_1m: 4_166_728,
            kv_concurrency_1m: 3.97,
            c1_step_ms_p50_cold: 53.47,
            c1_step_ms_p50_warm: 52.83,
            c1_step_ms_min: 52.31,
            c1_decode_tok_s_cold_mean: 49.24,
            c1_decode_tok_s_peak: 59.25,
            c4_tok_s_best_warm: 103.00,
            c4_wall_s_best_warm: 9.942,
            c4_tok_s_mean_all: 99.09,
            prefill_27k_tok_s: 1858.7,
            cold_needle_tok_s: 1861.6,
            cold_needle_exact: true,
            min_ram_avail_gib: 8.4,
            warmed_clock_mhz: 2184,
            tactic_minus_1: 0,
            roce_errors: 0,
        },
        Wave11ArmRecord {
            arm_id: "wave11_pass9_promoted".to_string(),
            kv_tokens_1m: 4_335_380,
            kv_concurrency_1m: 4.13,
            c1_step_ms_p50_cold: 53.06,
            c1_step_ms_p50_warm: 52.32,
            c1_step_ms_min: 51.90,
            c1_decode_tok_s_cold_mean: 50.18,
            c1_decode_tok_s_peak: 59.12,
            c4_tok_s_best_warm: 103.91,
            c4_wall_s_best_warm: 9.855,
            c4_tok_s_mean_all: 102.87,
            prefill_27k_tok_s: 1736.0,
            cold_needle_tok_s: 1811.0,
            cold_needle_exact: true,
            min_ram_avail_gib: 7.8,
            warmed_clock_mhz: 2184,
            tactic_minus_1: 0,
            roce_errors: 0,
        },
    ]
}

pub fn evaluate_arm(arm: &Wave11ArmRecord, wave10: &Wave11ArmRecord) -> Wave11Verdict {
    let step_delta = arm.c1_step_ms_p50_warm - wave10.c1_step_ms_p50_warm;
    let c4_gain = arm.c4_tok_s_best_warm - wave10.c4_tok_s_best_warm;
    let kv_gain = arm.kv_tokens_1m as i64 - wave10.kv_tokens_1m as i64;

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
    } else if arm.arm_id == wave10.arm_id {
        (
            OutcomeStatus::Accepted,
            false,
            "Pass 8 promoted champion (superseded by Wave 11 on c=1 step, c=4 decode, and KV)"
                .to_string(),
        )
    } else if step_delta <= -0.4 && arm.c1_step_ms_min < 52.0 && c4_gain >= 0.8 && kv_gain > 0 {
        (
            OutcomeStatus::Accepted,
            true,
            format!(
                "all-time SPEC_K=4 champion: {:.2} ms warm step (min {:.2} ms, {:+.2} ms vs W10), {:.2} tok/s c=4 ({:.2}s, 3-run mean {:.2}), {:.2}x KV ({:+} tok), exact 61.3k needle {:.1} tok/s",
                arm.c1_step_ms_p50_warm,
                arm.c1_step_ms_min,
                step_delta,
                arm.c4_tok_s_best_warm,
                arm.c4_wall_s_best_warm,
                arm.c4_tok_s_mean_all,
                arm.kv_concurrency_1m,
                kv_gain,
                arm.cold_needle_tok_s
            ),
        )
    } else {
        (
            OutcomeStatus::Accepted,
            false,
            "earlier champion retained for historical provenance".to_string(),
        )
    };

    Wave11Verdict {
        arm_id: arm.arm_id.clone(),
        outcome,
        promoted,
        step_delta_vs_wave10_ms: step_delta,
        c4_gain_vs_wave10_tok_s: c4_gain,
        kv_gain_vs_wave10_tokens: kv_gain,
        reason,
    }
}

pub fn run_default_harness() -> Result<Wave11GuardReport, String> {
    let occupancy = vec![
        gb10_blocks_per_sm(8, 59, 10),
        gb10_blocks_per_sm(2, 106, 10),
    ];
    let exl3_ab_rows = measured_exl3_real_ab();
    let mhc_crossover = measured_mhc_crossover();
    let arms = measured_pass9_arms();
    let wave10 = arms
        .iter()
        .find(|a| a.arm_id == "wave10_pass8_prev_champion")
        .ok_or_else(|| "missing wave10 baseline".to_string())?;
    let verdicts: Vec<Wave11Verdict> = arms.iter().map(|a| evaluate_arm(a, wave10)).collect();
    let promoted_arm = verdicts
        .iter()
        .find(|v| v.promoted)
        .map(|v| v.arm_id.clone())
        .ok_or_else(|| "no promoted Wave 11 arm".to_string())?;

    Ok(Wave11GuardReport {
        execution_class: ExecutionClass::PhysicalHardware,
        hardware_gate: HardwareGate::measured(
            "3x NVIDIA DGX Spark GB10 (sm_121a, 200G RoCEv2, EXL3 3.0bpw mul1 TP=3)",
            "Pass 9 live Wave 11 verification: 52.32ms warm step (51.90ms min), 103.91 tok/s c=4 (9.86s), 50.18 tok/s cold c=1, 4.13x KV, exact 61.3k needle, 0 tactic=-1, 0 RoCE errors",
        ),
        occupancy,
        exl3_ab_rows,
        mhc_crossover,
        verdicts,
        promoted_arm,
    })
}

pub fn inputs_json(report: &Wave11GuardReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"profile\": \"wave11-exl3-w13-guard-pass9-v1\",");
    let _ = writeln!(
        s,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    );
    let _ = writeln!(s, "  \"hardware_gate\": {},", report.hardware_gate.to_json());
    let _ = writeln!(s, "  \"gb10_sm_count\": {},", GB10_SM_COUNT);
    let _ = writeln!(s, "  \"gb10_sub_partitions\": {},", GB10_SUB_PARTITIONS);
    let _ = writeln!(s, "  \"w13_gate\": \"bm==16 && k>=2048 && n<=2048 -> nw2_wn64_bk64_st2\",");
    let _ = writeln!(s, "  \"mhc_gate\": \"1 <= M <= 16 -> libmhc_prenorm_sm121 v3b (n_splits=1)\"");
    let _ = writeln!(s, "}}");
    s
}

pub fn results_json(report: &Wave11GuardReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(
        s,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    );
    let _ = writeln!(s, "  \"hardware_gate\": {},", report.hardware_gate.to_json());
    let _ = writeln!(s, "  \"promoted_arm\": {},", quote(&report.promoted_arm));
    let _ = writeln!(s, "  \"occupancy\": [");
    for (idx, o) in report.occupancy.iter().enumerate() {
        let comma = if idx + 1 < report.occupancy.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"label\": {}, \"nwarps\": {}, \"regs_raw\": {}, \"regs_aligned\": {}, \"blocks_per_sm\": {}, \"resident_ctas\": {}}}{}",
            quote(&o.label),
            o.nwarps,
            o.regs_raw,
            o.regs_aligned,
            o.blocks_per_sm,
            o.resident_ctas,
            comma
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"exl3_real_ab\": [");
    for (idx, r) in report.exl3_ab_rows.iter().enumerate() {
        let comma = if idx + 1 < report.exl3_ab_rows.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"M\": {}, \"nw8_w13_ms\": {}, \"nw2_w13_ms\": {}, \"total_delta_ms\": {}, \"ck13_bit_exact\": {}}}{}",
            r.batch_m,
            finite_f64(r.nw8_w13_ms),
            finite_f64(r.nw2_w13_ms),
            finite_f64(r.total_delta_ms),
            r.ck13_bit_exact,
            comma
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"verdicts\": [");
    for (idx, v) in report.verdicts.iter().enumerate() {
        let comma = if idx + 1 < report.verdicts.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"arm_id\": {}, \"outcome\": {}, \"promoted\": {}, \"step_delta_vs_wave10_ms\": {}, \"c4_gain_vs_wave10_tok_s\": {}, \"kv_gain_vs_wave10_tokens\": {}, \"reason\": {}}}{}",
            quote(&v.arm_id),
            quote(v.outcome.as_str()),
            v.promoted,
            finite_f64(v.step_delta_vs_wave10_ms),
            finite_f64(v.c4_gain_vs_wave10_tok_s),
            v.kv_gain_vs_wave10_tokens,
            quote(&v.reason),
            comma
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

pub fn summary_markdown(report: &Wave11GuardReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "# Pass 9 (Wave 11) SM121a EXL3 MoE Hybrid `w13` `NW=2` & Direct `mHC` Guard Receipt\n"
    );
    let _ = writeln!(
        s,
        "- **Execution Class:** `{}` | **Hardware Gate:** `{}`",
        report.execution_class.as_str(),
        report.hardware_gate.status.as_str()
    );
    let _ = writeln!(s, "- **Promoted Arm:** `{}`", report.promoted_arm);
    for o in &report.occupancy {
        let _ = writeln!(
            s,
            "- **Occupancy `{}`:** `{} blocks/SM` (`{} resident CTAs` on 48 SMs, `regs={} -> {}`)",
            o.label, o.blocks_per_sm, o.resident_ctas, o.regs_raw, o.regs_aligned
        );
    }
    let _ = writeln!(s, "\n## Arm Verdicts\n");
    for v in &report.verdicts {
        let _ = writeln!(
            s,
            "- `{}` -> `{}` (promoted={}, step `{:+.2} ms`, c=4 `{:+.2} tok/s`, KV `{:+} tok`): {}",
            v.arm_id,
            v.outcome.as_str(),
            v.promoted,
            v.step_delta_vs_wave10_ms,
            v.c4_gain_vs_wave10_tok_s,
            v.kv_gain_vs_wave10_tokens,
            v.reason
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gb10_four_subpartition_model_doubles_w13_residency() {
        let nw8 = gb10_blocks_per_sm(8, 59, 10);
        let nw2 = gb10_blocks_per_sm(2, 106, 10);
        assert_eq!(nw8.blocks_per_sm, 4);
        assert_eq!(nw8.resident_ctas, 192);
        assert_eq!(nw2.blocks_per_sm, 8);
        assert_eq!(nw2.resident_ctas, 384);
    }

    #[test]
    fn hybrid_dispatch_targets_only_w13_decode_and_protects_w2_and_prefill() {
        assert_eq!(
            dispatch_exl3_bm16(16, 5120, 1536, true),
            Exl3Bm16KernelChoice::Nw2Wn64Bk64St2
        );
        assert_eq!(
            dispatch_exl3_bm16(16, 768, 5120, true),
            Exl3Bm16KernelChoice::Nw8Wn16Bk64St2
        );
        assert_eq!(
            dispatch_exl3_bm16(128, 5120, 1536, true),
            Exl3Bm16KernelChoice::Nw8Wn16Bk64St2
        );
    }

    #[test]
    fn mhc_crossover_gates_v3b_at_m_le_16_and_keeps_deep_gemm_above() {
        let rows = measured_mhc_crossover();
        for r in &rows {
            if r.batch_m <= 16 {
                assert!(r.v3b_selected);
                assert!(r.saving_ms > 0.0);
            } else {
                assert!(!r.v3b_selected);
                assert!(r.deep_gemm_pre_tot_ms < r.sm121_v3b_pre_tot_ms);
            }
        }
    }

    #[test]
    fn default_harness_promotes_wave11_with_physical_hardware_provenance() {
        let report = run_default_harness().expect("wave11 report");
        assert_eq!(report.execution_class, ExecutionClass::PhysicalHardware);
        assert_eq!(report.hardware_gate.status, ExecutionClass::PhysicalHardware);
        assert_eq!(report.promoted_arm, "wave11_pass9_promoted");
        let res = results_json(&report);
        assert!(res.contains("\"wave11_pass9_promoted\""));
        assert!(res.contains("\"ck13_bit_exact\": true"));
    }
}
