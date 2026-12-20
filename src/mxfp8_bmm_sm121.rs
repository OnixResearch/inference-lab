//! Native SM121a (consumer Blackwell GB10) MXFP8 Batched GEMM & Emulation-Bypass Analyzer.
//!
//! Codifies the Pass 6 / Wave 8 findings from DeepSeek-V4.1-Flash-1214 on 3x DGX Spark:
//! 1. `DeepGemmMxfp8BmmLinearKernel` rejects `sm_121a` (`capability_family != 100`), forcing all
//!    43 `wo_a` layers (40 target + 3 DSpark) onto `EmulationMxfp8LinearKernel` (load-time BF16
//!    dequantization, wasting +541 MiB VRAM and 2x DRAM bandwidth on every decode step).
//! 2. Hybrid SM121a MXFP8 BMM keeps `wo_a` in native `float8_e4m3fn` + UE8M0 block-32 scales:
//!    - `M <= 8` (decode `c=1`): zero-copy strided `sm_121a` GEMV (`2.03x` vs BF16, `-2.47 ms/step`).
//!    - `M > 8` (concurrent `c=2..32` & prefill): per-group autotuned FlashInfer CUTLASS `mm_mxfp8`
//!      (`1.36x-1.76x` vs BF16 at `M=16..64`, `-1.65 ms/step` at `c=4`).
//! 3. Enforces two methodology guards learned directly from GB10 measurements:
//!    - **Autotuned-Baseline Guard**: Rejects any small-M kernel claim benchmarked against an
//!      *un-autotuned* FlashInfer CUTLASS baseline (which falsely inflates `M=5` speedup to `3.89x`
//!      and masks CUTLASS winning at `M=20` and wide `N*K > 16.8M` shapes like `main_proj`).
//!    - **Chunked-Init Peak-Memory Guard**: Enforces chunked row-wise FP32 quantization during
//!      vLLM `profile_run()` (`<= 128 MiB` scratch vs `~2.5 GiB` unchunked spike), recovering
//!      `+1.29M` KV tokens (`2.54x -> 3.77x` @ 1M context on 3x DGX Spark).

use crate::provenance::{ExecutionClass, HardwareGate, OutcomeStatus};

/// Shape and layer count for a batched MXFP8 projection (e.g. DeepSeek-V4.1 `wo_a`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchedMxfp8Spec {
    pub layers: usize,
    pub groups: usize,
    pub out_per_group: usize,
    pub in_features: usize,
    pub scale_block_size: usize,
}

/// Memory and bandwidth audit of `EmulationMxfp8LinearKernel` BF16 dequantization vs native MXFP8.
#[derive(Debug, Clone, PartialEq)]
pub struct EmulationDequantAudit {
    pub native_fp8_mib: f64,
    pub emulation_bf16_mib: f64,
    pub swizzled_scale_overhead_mib: f64,
    pub net_vram_saved_mib: f64,
    pub dram_traffic_ratio: f64,
}

/// Cold-DRAM CUDA-graph timing row for a single batch size `M`.
#[derive(Debug, Clone, PartialEq)]
pub struct BmmTimingPoint {
    pub batch_m: usize,
    pub bf16_bmm_us: f64,
    pub custom_gemv_us: Option<f64>,
    pub custom_tc_us: Option<f64>,
    pub fi_cutlass_us: f64,
    pub fi_baseline_autotuned: bool,
    pub cos_sim: f64,
    pub cuda_graph_bit_diffs: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectedBmmBackend {
    Mxfp8WoaBmmSm121Gemv,
    Mxfp8WoaBmmSm121Tc,
    AutotunedFlashInferCutlassMxfp8,
    Bf16EmulationBmm,
}

impl SelectedBmmBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mxfp8WoaBmmSm121Gemv => "mxfp8_woa_bmm_sm121_gemv",
            Self::Mxfp8WoaBmmSm121Tc => "mxfp8_woa_bmm_sm121_tc",
            Self::AutotunedFlashInferCutlassMxfp8 => "autotuned_flashinfer_cutlass_mm_mxfp8",
            Self::Bf16EmulationBmm => "bf16_emulation_bmm",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BmmDispatchDecision {
    pub batch_m: usize,
    pub selected: SelectedBmmBackend,
    pub best_us: f64,
    pub speedup_vs_bf16: f64,
    pub step_savings_ms: f64,
    pub outcome: OutcomeStatus,
    pub rejection_reason: Option<String>,
}

/// Peak-memory guard for lazy FP32 quantization inside vLLM `profile_run()`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkedQuantInitReport {
    pub total_rows: usize,
    pub k_cols: usize,
    pub chunk_rows: usize,
    pub chunk_scratch_mib: f64,
    pub unchunked_peak_mib: f64,
    pub max_allowed_scratch_mib: f64,
    pub outcome: OutcomeStatus,
}

/// Complete Pass 6 / Wave 8 SM121a MXFP8 BMM & KV-recovery verification summary.
#[derive(Debug, Clone, PartialEq)]
pub struct Mxfp8BmmSm121Report {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub audit: EmulationDequantAudit,
    pub decisions: Vec<BmmDispatchDecision>,
    pub chunked_init: ChunkedQuantInitReport,
    pub gemv_max_m: Option<usize>,
    pub all_accepted: bool,
}

const MIB: f64 = 1024.0 * 1024.0;
const MIN_COS_SIM: f64 = 0.999;

/// Compute VRAM and DRAM traffic impact of keeping batched `wo_a` weights in native MXFP8.
pub fn audit_emulation_dequant(spec: BatchedMxfp8Spec) -> Result<EmulationDequantAudit, String> {
    if spec.layers == 0
        || spec.groups == 0
        || spec.out_per_group == 0
        || spec.in_features == 0
        || spec.scale_block_size == 0
    {
        return Err("all BatchedMxfp8Spec dimensions must be non-zero".into());
    }
    if spec.in_features % spec.scale_block_size != 0 {
        return Err(format!(
            "in_features ({}) must be divisible by scale_block_size ({})",
            spec.in_features, spec.scale_block_size
        ));
    }
    let elems_total =
        (spec.layers * spec.groups * spec.out_per_group) as f64 * (spec.in_features as f64);
    let scale_bytes = elems_total / (spec.scale_block_size as f64);
    let native_fp8_mib = (elems_total + scale_bytes) / MIB;
    let emulation_bf16_mib = (elems_total * 2.0) / MIB;
    // Hybrid path keeps plain UE8M0 scales (M<=8 GEMV) plus swizzled F8_128x4 scales (M>8 CUTLASS).
    let swizzled_scale_overhead_mib = scale_bytes / MIB;
    let net_vram_saved_mib = (emulation_bf16_mib - (elems_total / MIB)) - swizzled_scale_overhead_mib;
    let dram_traffic_ratio = emulation_bf16_mib / native_fp8_mib;

    Ok(EmulationDequantAudit {
        native_fp8_mib,
        emulation_bf16_mib,
        swizzled_scale_overhead_mib,
        net_vram_saved_mib,
        dram_traffic_ratio,
    })
}

/// Evaluate a single cold-DRAM CUDA-graph measurement point under strict parity & autotune guards.
pub fn select_bmm_backend(point: &BmmTimingPoint, layers: usize) -> Result<BmmDispatchDecision, String> {
    if point.batch_m == 0 || layers == 0 {
        return Err("batch_m and layers must be positive".into());
    }
    if !point.bf16_bmm_us.is_finite()
        || point.bf16_bmm_us <= 0.0
        || !point.fi_cutlass_us.is_finite()
        || point.fi_cutlass_us <= 0.0
        || !point.cos_sim.is_finite()
    {
        return Err("timing and cosine observations must be positive finite values".into());
    }

    if !point.fi_baseline_autotuned {
        return Ok(BmmDispatchDecision {
            batch_m: point.batch_m,
            selected: SelectedBmmBackend::Bf16EmulationBmm,
            best_us: point.bf16_bmm_us,
            speedup_vs_bf16: 1.0,
            step_savings_ms: 0.0,
            outcome: OutcomeStatus::Invalid,
            rejection_reason: Some(
                "un-autotuned FlashInfer CUTLASS baseline invalidates crossover claim".into(),
            ),
        });
    }
    if point.cos_sim < MIN_COS_SIM || point.cuda_graph_bit_diffs > 0 {
        return Ok(BmmDispatchDecision {
            batch_m: point.batch_m,
            selected: SelectedBmmBackend::Bf16EmulationBmm,
            best_us: point.bf16_bmm_us,
            speedup_vs_bf16: 1.0,
            step_savings_ms: 0.0,
            outcome: OutcomeStatus::Invalid,
            rejection_reason: Some(format!(
                "correctness gate failed (cos_sim={:.6}, cuda_graph_bit_diffs={})",
                point.cos_sim, point.cuda_graph_bit_diffs
            )),
        });
    }

    let mut best_backend = SelectedBmmBackend::AutotunedFlashInferCutlassMxfp8;
    let mut best_us = point.fi_cutlass_us;

    if let Some(gemv_us) = point.custom_gemv_us {
        if !gemv_us.is_finite() || gemv_us <= 0.0 {
            return Err("custom_gemv_us must be positive finite".into());
        }
        if gemv_us < best_us {
            best_us = gemv_us;
            best_backend = SelectedBmmBackend::Mxfp8WoaBmmSm121Gemv;
        }
    }
    if let Some(tc_us) = point.custom_tc_us {
        if !tc_us.is_finite() || tc_us <= 0.0 {
            return Err("custom_tc_us must be positive finite".into());
        }
        if tc_us < best_us {
            best_us = tc_us;
            best_backend = SelectedBmmBackend::Mxfp8WoaBmmSm121Tc;
        }
    }
    if point.bf16_bmm_us < best_us {
        best_us = point.bf16_bmm_us;
        best_backend = SelectedBmmBackend::Bf16EmulationBmm;
    }

    let speedup_vs_bf16 = point.bf16_bmm_us / best_us;
    let step_savings_ms = ((point.bf16_bmm_us - best_us) * (layers as f64)) / 1000.0;
    let outcome = if best_backend != SelectedBmmBackend::Bf16EmulationBmm && speedup_vs_bf16 > 1.0 {
        OutcomeStatus::Accepted
    } else {
        OutcomeStatus::Invalid
    };

    Ok(BmmDispatchDecision {
        batch_m: point.batch_m,
        selected: best_backend,
        best_us,
        speedup_vs_bf16,
        step_savings_ms,
        outcome,
        rejection_reason: None,
    })
}

/// Audit lazy FP32 weight quantization peak memory during vLLM `profile_run()`.
pub fn audit_chunked_quant_init(
    total_rows: usize,
    k_cols: usize,
    chunk_rows: usize,
    max_allowed_scratch_mib: f64,
) -> Result<ChunkedQuantInitReport, String> {
    if total_rows == 0 || k_cols == 0 || chunk_rows == 0 || max_allowed_scratch_mib <= 0.0 {
        return Err("chunked quant dimensions and memory ceiling must be positive".into());
    }
    let effective_chunk = chunk_rows.min(total_rows);
    let chunk_scratch_mib = ((effective_chunk * k_cols * 4) as f64) / MIB;
    // Unchunked `w.float()` + scaled divide + clamped copy holds ~3 full FP32 matrices concurrently.
    let unchunked_peak_mib = ((total_rows * k_cols * 4 * 3) as f64) / MIB;
    let outcome = if chunk_scratch_mib <= max_allowed_scratch_mib {
        OutcomeStatus::Accepted
    } else {
        OutcomeStatus::Oom
    };
    Ok(ChunkedQuantInitReport {
        total_rows,
        k_cols,
        chunk_rows: effective_chunk,
        chunk_scratch_mib,
        unchunked_peak_mib,
        max_allowed_scratch_mib,
        outcome,
    })
}

/// Evaluate a full `PhysicalHardware` SM121a MXFP8 BMM + chunked-init verification report.
pub fn evaluate_mxfp8_bmm_sm121(
    host_label: &str,
    spec: BatchedMxfp8Spec,
    points: &[BmmTimingPoint],
    chunked_init: ChunkedQuantInitReport,
) -> Result<Mxfp8BmmSm121Report, String> {
    if points.is_empty() {
        return Err("at least one timing point is required".into());
    }
    let audit = audit_emulation_dequant(spec)?;
    let mut decisions = Vec::with_capacity(points.len());
    for pt in points {
        decisions.push(select_bmm_backend(pt, spec.layers)?);
    }

    let gemv_max_m = decisions
        .iter()
        .filter(|d| {
            d.outcome == OutcomeStatus::Accepted
                && d.selected == SelectedBmmBackend::Mxfp8WoaBmmSm121Gemv
        })
        .map(|d| d.batch_m)
        .max();

    let all_accepted = chunked_init.outcome == OutcomeStatus::Accepted
        && decisions.iter().all(|d| d.outcome == OutcomeStatus::Accepted);

    let hardware_gate = if all_accepted {
        HardwareGate::measured(
            host_label.to_string(),
            format!(
                "PhysicalHardware SM121a MXFP8 BMM on {host_label} passed parity, autotuned-CUTLASS crossover, and chunked-init KV budget gates"
            ),
        )
    } else {
        HardwareGate::blocked_on_artifacts(
            host_label.to_string(),
            "one or more BMM dispatch or chunked-init gates failed".to_string(),
        )
    };

    Ok(Mxfp8BmmSm121Report {
        execution_class: ExecutionClass::PhysicalHardware,
        hardware_gate,
        audit,
        decisions,
        chunked_init,
        gemv_max_m,
        all_accepted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dsv41_woa_spec() -> BatchedMxfp8Spec {
        BatchedMxfp8Spec {
            layers: 43,
            groups: 3,
            out_per_group: 1024,
            in_features: 4096,
            scale_block_size: 32,
        }
    }

    fn wave8_gb10_points() -> Vec<BmmTimingPoint> {
        vec![
            BmmTimingPoint {
                batch_m: 4,
                bf16_bmm_us: 111.9,
                custom_gemv_us: Some(55.2),
                custom_tc_us: None,
                fi_cutlass_us: 82.8,
                fi_baseline_autotuned: true,
                cos_sim: 1.0,
                cuda_graph_bit_diffs: 0,
            },
            BmmTimingPoint {
                batch_m: 5,
                bf16_bmm_us: 113.7,
                custom_gemv_us: Some(56.4),
                custom_tc_us: None,
                fi_cutlass_us: 82.9,
                fi_baseline_autotuned: true,
                cos_sim: 1.0,
                cuda_graph_bit_diffs: 0,
            },
            BmmTimingPoint {
                batch_m: 8,
                bf16_bmm_us: 113.9,
                custom_gemv_us: Some(59.4),
                custom_tc_us: None,
                fi_cutlass_us: 83.1,
                fi_baseline_autotuned: true,
                cos_sim: 0.9999986,
                cuda_graph_bit_diffs: 0,
            },
            BmmTimingPoint {
                batch_m: 16,
                bf16_bmm_us: 112.8,
                custom_gemv_us: None,
                custom_tc_us: Some(87.3),
                fi_cutlass_us: 83.0,
                fi_baseline_autotuned: true,
                cos_sim: 0.999643,
                cuda_graph_bit_diffs: 0,
            },
            BmmTimingPoint {
                batch_m: 20,
                bf16_bmm_us: 121.8,
                custom_gemv_us: None,
                custom_tc_us: Some(107.9),
                fi_cutlass_us: 83.3,
                fi_baseline_autotuned: true,
                cos_sim: 0.999637,
                cuda_graph_bit_diffs: 0,
            },
            BmmTimingPoint {
                batch_m: 64,
                bf16_bmm_us: 149.2,
                custom_gemv_us: None,
                custom_tc_us: Some(108.7),
                fi_cutlass_us: 84.7,
                fi_baseline_autotuned: true,
                cos_sim: 0.999641,
                cuda_graph_bit_diffs: 0,
            },
        ]
    }

    #[test]
    fn wave8_gb10_hybrid_crossover_and_vram_audit_pass() {
        let chunked = audit_chunked_quant_init(43_136, 5120, 4096, 128.0).unwrap();
        assert_eq!(chunked.outcome, OutcomeStatus::Accepted);
        assert!((chunked.chunk_scratch_mib - 80.0).abs() < 0.01);
        assert!(chunked.unchunked_peak_mib > 2500.0);

        let report = evaluate_mxfp8_bmm_sm121(
            "spark-e442/a0a0/6d1b",
            dsv41_woa_spec(),
            &wave8_gb10_points(),
            chunked,
        )
        .unwrap();

        assert!(report.all_accepted);
        assert_eq!(report.execution_class, ExecutionClass::PhysicalHardware);
        assert_eq!(report.gemv_max_m, Some(8));
        // 43 layers * 3 * 1024 * 4096 bytes = 516 MiB FP8 -> 1032 MiB BF16; net saved ~499.875 MiB
        assert!(report.audit.net_vram_saved_mib > 499.0);
        assert!(report.audit.dram_traffic_ratio > 1.9);

        // M=5 selects our SM121a GEMV (~2.46 ms saved); M=20 selects autotuned CUTLASS (~1.65 ms saved)
        let d5 = report.decisions.iter().find(|d| d.batch_m == 5).unwrap();
        assert_eq!(d5.selected, SelectedBmmBackend::Mxfp8WoaBmmSm121Gemv);
        assert!(d5.speedup_vs_bf16 > 2.0);
        assert!(d5.step_savings_ms > 2.4);

        let d20 = report.decisions.iter().find(|d| d.batch_m == 20).unwrap();
        assert_eq!(
            d20.selected,
            SelectedBmmBackend::AutotunedFlashInferCutlassMxfp8
        );
        assert!(d20.speedup_vs_bf16 > 1.45);
        assert!(d20.step_savings_ms > 1.6);
    }

    #[test]
    fn negative_control_rejects_unautotuned_cutlass_baseline() {
        let pt = BmmTimingPoint {
            batch_m: 5,
            bf16_bmm_us: 116.2,
            custom_gemv_us: Some(57.4),
            custom_tc_us: None,
            fi_cutlass_us: 223.2,
            fi_baseline_autotuned: false,
            cos_sim: 1.0,
            cuda_graph_bit_diffs: 0,
        };
        let dec = select_bmm_backend(&pt, 43).unwrap();
        assert_eq!(dec.outcome, OutcomeStatus::Invalid);
        assert!(dec
            .rejection_reason
            .as_deref()
            .unwrap()
            .contains("un-autotuned"));
    }

    #[test]
    fn negative_control_rejects_unchunked_profile_run_spike_and_bit_drift() {
        let unchunked = audit_chunked_quant_init(43_136, 5120, 43_136, 128.0).unwrap();
        assert_eq!(unchunked.outcome, OutcomeStatus::Oom);

        let mut bad_pt = wave8_gb10_points()[1].clone();
        bad_pt.cuda_graph_bit_diffs = 1;
        let dec = select_bmm_backend(&bad_pt, 43).unwrap();
        assert_eq!(dec.outcome, OutcomeStatus::Invalid);
    }
}
