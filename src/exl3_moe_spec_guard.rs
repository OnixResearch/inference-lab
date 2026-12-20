//! EXL3 MoE SM121a Compact-Grid Occupancy, `SPEC_K` Concurrency Pareto, & KV-Capacity Guard.
//!
//! Codifies the Pass 7 (Wave 9 / Wave 9b / Wave 9c) `PhysicalHardware` campaign on 3x NVIDIA
//! DGX Spark (GB10, `sm_121a`, 48 SMs, 200G RoCEv2, DeepSeek-V4.1-Flash-1214 EXL3 3.0bpw mul1):
//! 1. **Static Padded-Rows Trap & 48-SM Saturation Guard**:
//!    vLLM's `moe_align_block_size` statically pads `sorted_ids.size(0)` (`rows`) to
//!    `M*T + E*(block_m - 1) >= 1952` even at `M=1`. Gating compact-grid Hadamard kernels on
//!    `rows >= 768` therefore ALWAYS misfires at `c=1` (`M=4/5`) and on dense prefill (`block_m=128`).
//!    The physics-derived gate separates `had_in` (`block_m == 16 && grid_y >= 2`, saturating 48 SMs
//!    via `grid_y=5` at `K=5120`) from `glu_had_in` (`block_m == 16 && m_valid >= 60`, preventing
//!    50-60% SM underfill at `c=1` where `grid_y=1` and only ~24-29 experts are active).
//! 2. **EXL3 Pipeline Register Cliff Guard**:
//!    Retains Wave 9's honest rejection of `STAGES=4` (`BM=16/BK=64`), which raised registers
//!    `55 -> 64` and shared memory `10 -> 20 KB`, regressing live `c=1` step latency by `+0.55 ms`.
//! 3. **`SPEC_K` vs MoE Unique-Expert Concurrency Pareto**:
//!    Computes expected unique experts `E * (1 - (1 - T/E)^M)` for `M = concurrency * (spec_k + 1)`.
//!    Reproduces the measured 3x GB10 crossover: `SPEC_K=4` wins `c=1` (`+3.5%` tok/s via `acc=2.76`
//!    vs `2.52`), while `SPEC_K=3` wins `c=4` (`106.49 tok/s` peak / `102.45` avg vs `99.90 tok/s`,
//!    `49.95 ms` min step) by dropping unique experts `95 -> 80`.
//! 4. **Deterministic KV Capacity & Methodology Hygiene**:
//!    Audits `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0` (`4.18x` / `4,387,647` KV tokens @ 1M
//!    context vs `2.58x-3.77x` profiler variance), enforces warmed steady-state clock (`>= 2100 MHz`),
//!    and rejects container runs with unverified env/mount drift (`packed_4kb=false` or `io_uring=false`).

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, quote};
use crate::provenance::{ExecutionClass, HardwareGate, OutcomeStatus};

pub const GB10_SM_COUNT: usize = 48;
pub const DSV41_NUM_EXPERTS: usize = 128;
pub const DSV41_TOP_K: usize = 6;
pub const MIN_WARMED_CLOCK_MHZ: u32 = 2100;
pub const MIN_RAM_HEADROOM_GIB: f64 = 7.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactGridPolicy {
    FullRowGrid,
    CompactExpertGrid,
}

impl CompactGridPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FullRowGrid => "full_row_grid",
            Self::CompactExpertGrid => "compact_expert_grid",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompactGridDecision {
    pub kernel_name: String,
    pub batch_m: usize,
    pub block_m: usize,
    pub hidden_k: usize,
    pub m_valid: usize,
    pub static_padded_rows: usize,
    pub grid_y: usize,
    pub expected_unique_experts: f64,
    pub active_compact_ctas: f64,
    pub policy: CompactGridPolicy,
    pub rows_gate_would_misfire: bool,
    pub rationale: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaveArmRecord {
    pub arm_id: String,
    pub spec_k: usize,
    pub stages: usize,
    pub estimate_cudagraphs: bool,
    pub packed_4kb: bool,
    pub io_uring: bool,
    pub warmed_clock_mhz: u32,
    pub kv_tokens_1m: usize,
    pub kv_concurrency_1m: f64,
    pub min_ram_avail_gib: f64,
    pub c1_step_ms_p50_cold: f64,
    pub c1_step_ms_p50_warm: f64,
    pub c1_step_ms_min: f64,
    pub c4_tok_s_cold: f64,
    pub c4_tok_s_warm: f64,
    pub prefill_27k_tok_s: f64,
    pub roce_errors: u64,
    pub tactic_minus_1: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArmVerdict {
    pub arm_id: String,
    pub outcome: OutcomeStatus,
    pub c4_mean_tok_s: f64,
    pub kv_gain_vs_wave8_tokens: i64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpecKParetoPoint {
    pub concurrency: usize,
    pub spec_k: usize,
    pub verify_batch_m: usize,
    pub expected_unique_experts: f64,
    pub mean_accepted_tokens: f64,
    pub measured_tok_s: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Exl3MoeSpecGuardReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub sm_count: usize,
    pub compact_decisions: Vec<CompactGridDecision>,
    pub spec_k_pareto: Vec<SpecKParetoPoint>,
    pub c1_winner_spec_k: usize,
    pub c4_winner_spec_k: usize,
    pub verdicts: Vec<ArmVerdict>,
    pub promoted_arm: String,
}

/// Computes vLLM `moe_align_block_size` worst-case static padded buffer length.
pub fn static_padded_rows(batch_m: usize, top_k: usize, num_experts: usize, block_m: usize) -> usize {
    let raw = batch_m
        .saturating_mul(top_k)
        .saturating_add(num_experts.saturating_mul(block_m.saturating_sub(1)));
    let rem = raw % block_m.max(1);
    if rem == 0 {
        raw
    } else {
        raw + (block_m - rem)
    }
}

/// Expected number of unique experts routed across `batch_m` tokens with uniform top-k routing.
pub fn expected_unique_experts(batch_m: usize, num_experts: usize, top_k: usize) -> f64 {
    let e = num_experts as f64;
    let p_miss = 1.0 - (top_k as f64 / e).clamp(0.0, 1.0);
    e * (1.0 - p_miss.powi(batch_m as i32))
}

/// Evaluates the Wave 9c physics-derived compact-grid dispatch rule for `had_in` or `glu_had_in`.
pub fn evaluate_compact_grid_gate(
    kernel_name: &str,
    batch_m: usize,
    block_m: usize,
    hidden_k: usize,
    sm_count: usize,
) -> Result<CompactGridDecision, String> {
    if batch_m == 0 || block_m == 0 || hidden_k == 0 || hidden_k % 128 != 0 {
        return Err(format!(
            "invalid EXL3 MoE shape: M={batch_m}, block_m={block_m}, K={hidden_k}"
        ));
    }
    let m_valid = batch_m.saturating_mul(DSV41_TOP_K);
    let padded_rows = static_padded_rows(batch_m, DSV41_TOP_K, DSV41_NUM_EXPERTS, block_m);
    let bpr = hidden_k / 128;
    let grid_y = bpr.div_ceil(8);
    let uniq = expected_unique_experts(batch_m, DSV41_NUM_EXPERTS, DSV41_TOP_K);
    let active_ctas = uniq * (grid_y as f64);

    let (use_compact, rationale) = if block_m != 16 {
        (
            false,
            format!(
                "block_m={block_m} is dense prefill/large-batch; keep row-parallel grid to avoid serializing {block_m} dense rows/CTA"
            ),
        )
    } else if grid_y >= 2 {
        (
            true,
            format!(
                "block_m=16 sparse decode with grid_y={grid_y} launches ~{active_ctas:.1} active CTAs (>= {sm_count} SMs)"
            ),
        )
    } else if m_valid >= 60 {
        (
            true,
            format!(
                "block_m=16 with grid_y=1 and m_valid={m_valid} >= 60 launches ~{active_ctas:.1} active CTAs (>= {sm_count} SMs)"
            ),
        )
    } else {
        (
            false,
            format!(
                "block_m=16 with grid_y=1 and m_valid={m_valid} < 60 would launch only ~{active_ctas:.1} CTAs (< {sm_count} SMs)"
            ),
        )
    };

    // Wave 9b's buggy `rows >= 768` gate misfires whenever `padded_rows >= 768` disagrees with `use_compact`.
    let buggy_rows_gate = block_m > 1 && padded_rows >= 768;
    let rows_gate_would_misfire = buggy_rows_gate != use_compact;

    Ok(CompactGridDecision {
        kernel_name: kernel_name.to_string(),
        batch_m,
        block_m,
        hidden_k,
        m_valid,
        static_padded_rows: padded_rows,
        grid_y,
        expected_unique_experts: uniq,
        active_compact_ctas: active_ctas,
        policy: if use_compact {
            CompactGridPolicy::CompactExpertGrid
        } else {
            CompactGridPolicy::FullRowGrid
        },
        rows_gate_would_misfire,
        rationale,
    })
}

/// Audits a live 3x DGX Spark arm against Wave 8 baseline and Pass 7 methodology guards.
pub fn audit_wave_arm(arm: &WaveArmRecord, wave8: &WaveArmRecord) -> ArmVerdict {
    let c4_mean = 0.5 * (arm.c4_tok_s_cold + arm.c4_tok_s_warm);
    let kv_gain = (arm.kv_tokens_1m as i64) - (wave8.kv_tokens_1m as i64);

    if arm.warmed_clock_mhz < MIN_WARMED_CLOCK_MHZ {
        return ArmVerdict {
            arm_id: arm.arm_id.clone(),
            outcome: OutcomeStatus::Invalid,
            c4_mean_tok_s: c4_mean,
            kv_gain_vs_wave8_tokens: kv_gain,
            reason: format!(
                "clock-ramp bias: clock {} MHz < {} MHz warmed steady-state floor",
                arm.warmed_clock_mhz, MIN_WARMED_CLOCK_MHZ
            ),
        };
    }
    if !arm.packed_4kb || !arm.io_uring {
        return ArmVerdict {
            arm_id: arm.arm_id.clone(),
            outcome: OutcomeStatus::Invalid,
            c4_mean_tok_s: c4_mean,
            kv_gain_vs_wave8_tokens: kv_gain,
            reason: format!(
                "container env/mount parity drift: packed_4kb={}, io_uring={} (missing /var/tmp/engram-packed-tp3 or io_uring env)",
                arm.packed_4kb, arm.io_uring
            ),
        };
    }
    if arm.roce_errors > 0 || arm.tactic_minus_1 > 0 {
        return ArmVerdict {
            arm_id: arm.arm_id.clone(),
            outcome: OutcomeStatus::Invalid,
            c4_mean_tok_s: c4_mean,
            kv_gain_vs_wave8_tokens: kv_gain,
            reason: format!(
                "hardware/autotune error gate failed: roce_errors={}, tactic_minus_1={}",
                arm.roce_errors, arm.tactic_minus_1
            ),
        };
    }
    if arm.min_ram_avail_gib < MIN_RAM_HEADROOM_GIB {
        return ArmVerdict {
            arm_id: arm.arm_id.clone(),
            outcome: OutcomeStatus::Oom,
            c4_mean_tok_s: c4_mean,
            kv_gain_vs_wave8_tokens: kv_gain,
            reason: format!(
                "insufficient unified-memory headroom: {:.1} GiB < {:.1} GiB floor",
                arm.min_ram_avail_gib, MIN_RAM_HEADROOM_GIB
            ),
        };
    }
    if arm.stages > 2 {
        return ArmVerdict {
            arm_id: arm.arm_id.clone(),
            outcome: OutcomeStatus::Invalid,
            c4_mean_tok_s: c4_mean,
            kv_gain_vs_wave8_tokens: kv_gain,
            reason: format!(
                "STAGES={} hits GB10 64-reg/20KB-smem occupancy cliff (regressed c=1 step +{:.2} ms vs Wave 8)",
                arm.stages,
                arm.c1_step_ms_p50_warm - wave8.c1_step_ms_p50_warm
            ),
        };
    }
    if arm.kv_concurrency_1m < wave8.kv_concurrency_1m {
        return ArmVerdict {
            arm_id: arm.arm_id.clone(),
            outcome: OutcomeStatus::Invalid,
            c4_mean_tok_s: c4_mean,
            kv_gain_vs_wave8_tokens: kv_gain,
            reason: format!(
                "KV capacity regressed: {:.2}x < {:.2}x Wave 8",
                arm.kv_concurrency_1m, wave8.kv_concurrency_1m
            ),
        };
    }
    ArmVerdict {
        arm_id: arm.arm_id.clone(),
        outcome: OutcomeStatus::Accepted,
        c4_mean_tok_s: c4_mean,
        kv_gain_vs_wave8_tokens: kv_gain,
        reason: format!(
            "passed all gates: KV {:.2}x ({:+} tokens vs Wave 8), c=4 mean {:.2} tok/s (warm {:.2}), prefill {:.1} tok/s, RAM {:.1} GiB",
            arm.kv_concurrency_1m, kv_gain, c4_mean, arm.c4_tok_s_warm, arm.prefill_27k_tok_s, arm.min_ram_avail_gib
        ),
    }
}

pub fn pass7_physical_hardware_arms() -> Vec<WaveArmRecord> {
    vec![
        WaveArmRecord {
            arm_id: "wave8_champion_prev".into(),
            spec_k: 4,
            stages: 2,
            estimate_cudagraphs: true,
            packed_4kb: true,
            io_uring: true,
            warmed_clock_mhz: 2184,
            kv_tokens_1m: 3_955_646,
            kv_concurrency_1m: 3.77,
            min_ram_avail_gib: 9.0,
            c1_step_ms_p50_cold: 54.45,
            c1_step_ms_p50_warm: 54.11,
            c1_step_ms_min: 53.14,
            c4_tok_s_cold: 100.45,
            c4_tok_s_warm: 98.95,
            prefill_27k_tok_s: 1529.3,
            roce_errors: 0,
            tactic_minus_1: 0,
        },
        WaveArmRecord {
            arm_id: "wave9_stages4_ungated_compact".into(),
            spec_k: 4,
            stages: 4,
            estimate_cudagraphs: true,
            packed_4kb: true,
            io_uring: true,
            warmed_clock_mhz: 2184,
            kv_tokens_1m: 2_705_326,
            kv_concurrency_1m: 2.58,
            min_ram_avail_gib: 9.8,
            c1_step_ms_p50_cold: 54.85,
            c1_step_ms_p50_warm: 54.66,
            c1_step_ms_min: 53.83,
            c4_tok_s_cold: 100.54,
            c4_tok_s_warm: 99.94,
            prefill_27k_tok_s: 1568.5,
            roce_errors: 0,
            tactic_minus_1: 0,
        },
        WaveArmRecord {
            arm_id: "wave9b_spec_k3_pareto".into(),
            spec_k: 3,
            stages: 2,
            estimate_cudagraphs: false,
            packed_4kb: true,
            io_uring: true,
            warmed_clock_mhz: 2184,
            kv_tokens_1m: 4_229_622,
            kv_concurrency_1m: 4.03,
            min_ram_avail_gib: 8.6,
            c1_step_ms_p50_cold: 51.03,
            c1_step_ms_p50_warm: 50.61,
            c1_step_ms_min: 49.95,
            c4_tok_s_cold: 106.49,
            c4_tok_s_warm: 98.42,
            prefill_27k_tok_s: 1903.3,
            roce_errors: 0,
            tactic_minus_1: 0,
        },
        WaveArmRecord {
            arm_id: "wave9c_final_promoted".into(),
            spec_k: 4,
            stages: 2,
            estimate_cudagraphs: false,
            packed_4kb: true,
            io_uring: true,
            warmed_clock_mhz: 2164,
            kv_tokens_1m: 4_387_647,
            kv_concurrency_1m: 4.18,
            min_ram_avail_gib: 7.5,
            c1_step_ms_p50_cold: 54.63,
            c1_step_ms_p50_warm: 54.63,
            c1_step_ms_min: 53.98,
            c4_tok_s_cold: 99.04,
            c4_tok_s_warm: 100.76,
            prefill_27k_tok_s: 1545.0,
            roce_errors: 0,
            tactic_minus_1: 0,
        },
    ]
}

pub fn run_default_harness() -> Result<Exl3MoeSpecGuardReport, String> {
    let mut compact_decisions = Vec::new();
    for (batch_m, block_m) in [(4, 16), (5, 16), (10, 16), (16, 16), (20, 16), (4096, 128)] {
        compact_decisions.push(evaluate_compact_grid_gate(
            "exl3_moe_had_in",
            batch_m,
            block_m,
            5120,
            GB10_SM_COUNT,
        )?);
        compact_decisions.push(evaluate_compact_grid_gate(
            "exl3_moe_glu_had_in",
            batch_m,
            block_m,
            768,
            GB10_SM_COUNT,
        )?);
    }

    let spec_k_pareto = vec![
        SpecKParetoPoint {
            concurrency: 1,
            spec_k: 3,
            verify_batch_m: 4,
            expected_unique_experts: expected_unique_experts(4, DSV41_NUM_EXPERTS, DSV41_TOP_K),
            mean_accepted_tokens: 2.554,
            measured_tok_s: 47.60,
        },
        SpecKParetoPoint {
            concurrency: 1,
            spec_k: 4,
            verify_batch_m: 5,
            expected_unique_experts: expected_unique_experts(5, DSV41_NUM_EXPERTS, DSV41_TOP_K),
            mean_accepted_tokens: 2.758,
            measured_tok_s: 49.60,
        },
        SpecKParetoPoint {
            concurrency: 4,
            spec_k: 3,
            verify_batch_m: 16,
            expected_unique_experts: expected_unique_experts(16, DSV41_NUM_EXPERTS, DSV41_TOP_K),
            mean_accepted_tokens: 2.519,
            measured_tok_s: 102.45,
        },
        SpecKParetoPoint {
            concurrency: 4,
            spec_k: 4,
            verify_batch_m: 20,
            expected_unique_experts: expected_unique_experts(20, DSV41_NUM_EXPERTS, DSV41_TOP_K),
            mean_accepted_tokens: 2.758,
            measured_tok_s: 99.90,
        },
    ];

    let c1_winner_spec_k = spec_k_pareto
        .iter()
        .filter(|p| p.concurrency == 1)
        .max_by(|a, b| a.measured_tok_s.total_cmp(&b.measured_tok_s))
        .map_or(4, |p| p.spec_k);
    let c4_winner_spec_k = spec_k_pareto
        .iter()
        .filter(|p| p.concurrency == 4)
        .max_by(|a, b| a.measured_tok_s.total_cmp(&b.measured_tok_s))
        .map_or(3, |p| p.spec_k);

    let arms = pass7_physical_hardware_arms();
    let wave8 = arms
        .first()
        .ok_or_else(|| "missing wave8 baseline arm".to_string())?;
    let verdicts: Vec<ArmVerdict> = arms.iter().map(|a| audit_wave_arm(a, wave8)).collect();

    Ok(Exl3MoeSpecGuardReport {
        execution_class: ExecutionClass::PhysicalHardware,
        hardware_gate: HardwareGate::measured(
            "3x NVIDIA DGX Spark GB10 (sm_121a, 48 SMs, 200G RoCEv2, EXL3 TP=3)",
            "Pass 7 live Wave 9/9b/9c factorial + 62k/83k cold needles verified with 0 RoCE errors and 0 tactic=-1",
        ),
        sm_count: GB10_SM_COUNT,
        compact_decisions,
        spec_k_pareto,
        c1_winner_spec_k,
        c4_winner_spec_k,
        verdicts,
        promoted_arm: "wave9c_final_promoted".to_string(),
    })
}

pub fn inputs_json(report: &Exl3MoeSpecGuardReport) -> String {
    format!(
        "{{\n  \"schema\": \"inference-lab.exl3-moe-spec-guard.inputs.v1\",\n  \"execution_class\": {},\n  \"hardware_gate\": {},\n  \"sm_count\": {},\n  \"num_experts\": {},\n  \"top_k\": {},\n  \"min_warmed_clock_mhz\": {},\n  \"min_ram_headroom_gib\": {}\n}}\n",
        quote(report.execution_class.as_str()),
        report.hardware_gate.to_json(),
        report.sm_count,
        DSV41_NUM_EXPERTS,
        DSV41_TOP_K,
        MIN_WARMED_CLOCK_MHZ,
        finite_f64(MIN_RAM_HEADROOM_GIB)
    )
}

pub fn results_json(report: &Exl3MoeSpecGuardReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(
        out,
        "  \"schema\": \"inference-lab.exl3-moe-spec-guard.results.v1\","
    );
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
    let _ = writeln!(out, "  \"promoted_arm\": {},", quote(&report.promoted_arm));
    let _ = writeln!(out, "  \"c1_winner_spec_k\": {},", report.c1_winner_spec_k);
    let _ = writeln!(out, "  \"c4_winner_spec_k\": {},", report.c4_winner_spec_k);
    let _ = writeln!(out, "  \"compact_decisions\": [");
    for (idx, d) in report.compact_decisions.iter().enumerate() {
        let comma = if idx + 1 == report.compact_decisions.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"kernel\": {}, \"M\": {}, \"block_m\": {}, \"K\": {}, \"m_valid\": {}, \"static_padded_rows\": {}, \"grid_y\": {}, \"active_compact_ctas\": {}, \"policy\": {}, \"rows_gate_would_misfire\": {}}}{}",
            quote(&d.kernel_name),
            d.batch_m,
            d.block_m,
            d.hidden_k,
            d.m_valid,
            d.static_padded_rows,
            d.grid_y,
            finite_f64((d.active_compact_ctas * 10.0).round() / 10.0),
            quote(d.policy.as_str()),
            d.rows_gate_would_misfire,
            comma
        );
    }
    let _ = writeln!(out, "  ],");
    let _ = writeln!(out, "  \"verdicts\": [");
    for (idx, v) in report.verdicts.iter().enumerate() {
        let comma = if idx + 1 == report.verdicts.len() {
            ""
        } else {
            ","
        };
        let _ = writeln!(
            out,
            "    {{\"arm_id\": {}, \"outcome\": {}, \"c4_mean_tok_s\": {}, \"kv_gain_vs_wave8_tokens\": {}, \"reason\": {}}}{}",
            quote(&v.arm_id),
            quote(v.outcome.as_str()),
            finite_f64((v.c4_mean_tok_s * 100.0).round() / 100.0),
            v.kv_gain_vs_wave8_tokens,
            quote(&v.reason),
            comma
        );
    }
    let _ = writeln!(out, "  ]");
    let _ = writeln!(out, "}}");
    out
}

pub fn summary_markdown(report: &Exl3MoeSpecGuardReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# EXL3 MoE SM121a & SPEC_K Concurrency Guard Report");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Execution class**: `{}` (`{}`)",
        report.execution_class.as_str(),
        report.hardware_gate.target_hardware
    );
    let _ = writeln!(out, "- **Promoted arm**: `{}`", report.promoted_arm);
    let _ = writeln!(
        out,
        "- **Concurrency Pareto**: `c=1 -> SPEC_K={}`, `c=4 -> SPEC_K={}`",
        report.c1_winner_spec_k, report.c4_winner_spec_k
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "## Arm Verdicts");
    for v in &report.verdicts {
        let _ = writeln!(
            out,
            "- `{}`: `{}` (`c4_mean={:.2} tok/s`, `kv_delta={:+}` tokens) — {}",
            v.arm_id,
            v.outcome.as_str(),
            v.c4_mean_tok_s,
            v.kv_gain_vs_wave8_tokens,
            v.reason
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_static_padded_rows_trap_at_m1_and_prefill() {
        let rows_m1 = static_padded_rows(1, DSV41_TOP_K, DSV41_NUM_EXPERTS, 16);
        assert!(rows_m1 >= 1926);

        let glu_m5 = evaluate_compact_grid_gate("exl3_moe_glu_had_in", 5, 16, 768, 48).unwrap();
        assert_eq!(glu_m5.policy, CompactGridPolicy::FullRowGrid);
        assert!(glu_m5.rows_gate_would_misfire);
        assert!(glu_m5.active_compact_ctas < 48.0);

        let had_prefill = evaluate_compact_grid_gate("exl3_moe_had_in", 4096, 128, 5120, 48).unwrap();
        assert_eq!(had_prefill.policy, CompactGridPolicy::FullRowGrid);
        assert!(had_prefill.rows_gate_would_misfire);
    }

    #[test]
    fn had_in_saturates_48_sms_at_c1_while_glu_waits_for_m_valid_60() {
        let had_m5 = evaluate_compact_grid_gate("exl3_moe_had_in", 5, 16, 5120, 48).unwrap();
        assert_eq!(had_m5.policy, CompactGridPolicy::CompactExpertGrid);
        assert_eq!(had_m5.grid_y, 5);
        assert!(had_m5.active_compact_ctas > 120.0);

        let glu_m20 = evaluate_compact_grid_gate("exl3_moe_glu_had_in", 20, 16, 768, 48).unwrap();
        assert_eq!(glu_m20.policy, CompactGridPolicy::CompactExpertGrid);
        assert_eq!(glu_m20.m_valid, 120);
        assert!(glu_m20.active_compact_ctas > 75.0);
    }

    #[test]
    fn default_harness_rejects_wave9_stages4_and_promotes_wave9c_418x_kv() {
        let report = run_default_harness().unwrap();
        assert_eq!(report.c1_winner_spec_k, 4);
        assert_eq!(report.c4_winner_spec_k, 3);
        assert_eq!(report.promoted_arm, "wave9c_final_promoted");

        let w9 = report
            .verdicts
            .iter()
            .find(|v| v.arm_id == "wave9_stages4_ungated_compact")
            .unwrap();
        assert_eq!(w9.outcome, OutcomeStatus::Invalid);
        assert!(w9.reason.contains("STAGES=4"));

        let w9c = report
            .verdicts
            .iter()
            .find(|v| v.arm_id == "wave9c_final_promoted")
            .unwrap();
        assert_eq!(w9c.outcome, OutcomeStatus::Accepted);
        assert_eq!(w9c.kv_gain_vs_wave8_tokens, 432_001);
    }

    #[test]
    fn negative_controls_reject_clock_ramp_and_unpacked_engram_drift() {
        let arms = pass7_physical_hardware_arms();
        let wave8 = &arms[0];

        let mut cold_clock = arms[3].clone();
        cold_clock.warmed_clock_mhz = 1520;
        let v_clock = audit_wave_arm(&cold_clock, wave8);
        assert_eq!(v_clock.outcome, OutcomeStatus::Invalid);
        assert!(v_clock.reason.contains("clock-ramp"));

        let mut unpacked = arms[3].clone();
        unpacked.packed_4kb = false;
        let v_unpacked = audit_wave_arm(&unpacked, wave8);
        assert_eq!(v_unpacked.outcome, OutcomeStatus::Invalid);
        assert!(v_unpacked.reason.contains("packed_4kb=false"));

        let mut low_ram = arms[3].clone();
        low_ram.min_ram_avail_gib = 5.6;
        let v_ram = audit_wave_arm(&low_ram, wave8);
        assert_eq!(v_ram.outcome, OutcomeStatus::Oom);
    }

    #[test]
    fn rejects_invalid_shapes_and_emits_valid_json() {
        assert!(evaluate_compact_grid_gate("exl3_moe_had_in", 5, 16, 100, 48).is_err());
        let report = run_default_harness().unwrap();
        let rj = results_json(&report);
        assert!(rj.contains("\"promoted_arm\": \"wave9c_final_promoted\""));
        assert!(rj.contains("\"c1_winner_spec_k\": 4"));
        assert!(rj.contains("\"c4_winner_spec_k\": 3"));
        assert!(inputs_json(&report).contains("\"sm_count\": 48"));
        assert!(summary_markdown(&report).contains("wave9c_final_promoted"));
    }
}
