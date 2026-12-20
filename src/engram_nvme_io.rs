//! Engram SSD-paged embedding I/O backend analyzer (`pread` vs `io_uring` vs `O_DIRECT` vs packed 4KB).
//!
//! Models and ingests real `PhysicalHardware` NVMe measurements for large disk-backed
//! embedding tables (e.g. DeepSeek-V4.1-Flash's 203 GB Engram shards on unified-memory
//! 121 GiB DGX Spark nodes), enforcing:
//! - Bit-exact parity BEFORE timing (`bit_mismatches == 0`).
//! - Disjoint-range uncached measurement hygiene (`disjoint_ranges == true`) to prevent
//!   page-cache bleed between compared buffered backends.
//! - Unified-memory page-cache isolation (`O_DIRECT`) so 200+ GB disk tables never evict
//!   GPU/KV working sets on unified-memory accelerators.
//! - Zero-crossing 4KB page packing invariants (`rows_per_page * (dim + sb) <= 4096`).

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, opt_f64, quote, sha256_hex};
use crate::json_parse::{
    get_bool, get_f64, get_opt_f64, get_opt_usize, get_required, get_str, get_usize, parse_json,
};
use crate::provenance::{ExecutionClass, HardwareGate, OutcomeStatus};

pub const PAGE_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq)]
pub struct PackedLayoutSpec {
    pub dim: usize,
    pub block_size: usize,
    pub row_stride: usize,
    pub rows_per_page: usize,
    pub bytes_used_per_page: usize,
    pub iops_reduction_factor: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredScenario {
    pub scenario: String,
    pub n_tokens: usize,
    pub misses: usize,
    pub pread32_buf_p50_us: f64,
    pub pread32_buf_p90_us: f64,
    pub uring_buf_p50_us: f64,
    pub uring_odirect_p50_us: f64,
    pub uring_odirect_p90_us: f64,
    pub uring_odirect_packed_p50_us: Option<f64>,
    pub uring_odirect_packed_p90_us: Option<f64>,
    pub speedup_uring_odirect_p50: f64,
    pub speedup_uring_odirect_p90: f64,
    pub speedup_packed_vs_split_p50: Option<f64>,
    pub saved_ms_p50: f64,
    pub outcome: OutcomeStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NegativeControlResult {
    pub case_id: String,
    pub outcome: OutcomeStatus,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngramNvmeIoReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub synthetic_contract_fixture: bool,
    pub host_label: String,
    pub unified_memory_host: bool,
    pub disjoint_ranges: bool,
    pub bit_mismatches: usize,
    pub packed_layout: PackedLayoutSpec,
    pub scenarios: Vec<MeasuredScenario>,
    pub selected_backend: Option<String>,
    pub decode_c1_saved_ms: f64,
    pub decode_c4_saved_ms: f64,
    pub max_p50_speedup: f64,
    pub max_p90_speedup: f64,
    pub negative_controls: Vec<NegativeControlResult>,
    pub all_controls_rejected: bool,
}

/// Compute zero-crossing 4KB page packing geometry for interleaved `[weight | scale]` rows.
pub fn compute_packed_layout(dim: usize, block_size: usize) -> Result<PackedLayoutSpec, String> {
    if dim == 0 || block_size == 0 || dim % block_size != 0 {
        return Err(format!(
            "invalid Engram row geometry dim={dim}, block_size={block_size}"
        ));
    }
    let sb = dim / block_size;
    let row_stride = dim + sb;
    if row_stride > PAGE_BYTES {
        return Err(format!(
            "row_stride={row_stride} exceeds single 4KB page ({PAGE_BYTES} bytes)"
        ));
    }
    let rows_per_page = PAGE_BYTES / row_stride;
    let bytes_used_per_page = rows_per_page * row_stride;
    Ok(PackedLayoutSpec {
        dim,
        block_size,
        row_stride,
        rows_per_page,
        bytes_used_per_page,
        iops_reduction_factor: 2.0,
    })
}

/// Evaluate backend admission under unified-memory and bit-exactness gates.
pub fn evaluate_backend_admission(
    unified_memory_host: bool,
    uses_odirect: bool,
    disjoint_ranges: bool,
    bit_mismatches: usize,
) -> OutcomeStatus {
    if bit_mismatches > 0 || !disjoint_ranges {
        return OutcomeStatus::Invalid;
    }
    if unified_memory_host && !uses_odirect {
        return OutcomeStatus::Unsupported;
    }
    OutcomeStatus::Accepted
}

fn build_negative_controls() -> Vec<NegativeControlResult> {
    let nc1 = evaluate_backend_admission(true, false, true, 0);
    let nc2 = evaluate_backend_admission(true, true, false, 0);
    let nc3 = match compute_packed_layout(4096, 32) {
        Ok(_) => OutcomeStatus::Accepted,
        Err(_) => OutcomeStatus::Invalid,
    };
    let nc4 = evaluate_backend_admission(true, true, true, 1);

    vec![
        NegativeControlResult {
            case_id: "unified_memory_buffered_page_cache_pollution".into(),
            outcome: nc1,
            detail: "buffered I/O without O_DIRECT rejected on unified-memory host".into(),
        },
        NegativeControlResult {
            case_id: "non_disjoint_page_cache_contaminated_bench".into(),
            outcome: nc2,
            detail: "shared-offset cross-mode benchmark rejected as cache-contaminated".into(),
        },
        NegativeControlResult {
            case_id: "packed_record_overflows_4kb_page".into(),
            outcome: nc3,
            detail: "row_stride > 4096 bytes rejected for single-page packing".into(),
        },
        NegativeControlResult {
            case_id: "bit_exact_parity_mismatch".into(),
            outcome: nc4,
            detail: "non-zero BF16 bit_mismatches invalidates timing candidate".into(),
        },
    ]
}

fn check_pos_finite(v: f64, ctx: &str) -> Result<f64, String> {
    if v.is_finite() && v > 0.0 {
        Ok(v)
    } else {
        Err(format!("expected positive finite float for {ctx}, got {v}"))
    }
}

pub fn run_default_harness() -> Result<EngramNvmeIoReport, String> {
    let packed_layout = compute_packed_layout(256, 32)?;
    let controls = build_negative_controls();
    let all_controls_rejected = controls
        .iter()
        .all(|c| c.outcome != OutcomeStatus::Accepted);
    if !all_controls_rejected {
        return Err("one or more negative controls unexpectedly accepted".into());
    }
    let scenarios = vec![
        MeasuredScenario {
            scenario: "synthetic_c1_30misses".into(),
            n_tokens: 5,
            misses: 30,
            pread32_buf_p50_us: 1500.0,
            pread32_buf_p90_us: 1950.0,
            uring_buf_p50_us: 600.0,
            uring_odirect_p50_us: 420.0,
            uring_odirect_p90_us: 510.0,
            uring_odirect_packed_p50_us: None,
            uring_odirect_packed_p90_us: None,
            speedup_uring_odirect_p50: 1500.0 / 420.0,
            speedup_uring_odirect_p90: 1950.0 / 510.0,
            speedup_packed_vs_split_p50: None,
            saved_ms_p50: (1500.0 - 420.0) / 1000.0,
            outcome: OutcomeStatus::Accepted,
        },
        MeasuredScenario {
            scenario: "synthetic_c4_120misses".into(),
            n_tokens: 20,
            misses: 120,
            pread32_buf_p50_us: 4000.0,
            pread32_buf_p90_us: 4900.0,
            uring_buf_p50_us: 1350.0,
            uring_odirect_p50_us: 780.0,
            uring_odirect_p90_us: 860.0,
            uring_odirect_packed_p50_us: None,
            uring_odirect_packed_p90_us: None,
            speedup_uring_odirect_p50: 4000.0 / 780.0,
            speedup_uring_odirect_p90: 4900.0 / 860.0,
            speedup_packed_vs_split_p50: None,
            saved_ms_p50: (4000.0 - 780.0) / 1000.0,
            outcome: OutcomeStatus::Accepted,
        },
    ];
    Ok(EngramNvmeIoReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        hardware_gate: HardwareGate::unavailable(
            "dgx-spark-gb10-nvme",
            "synthetic default fixture; pass --input <real-nvme-json> for PhysicalHardware admission",
        ),
        synthetic_contract_fixture: true,
        host_label: "synthetic-unified-memory-nvme".into(),
        unified_memory_host: true,
        disjoint_ranges: true,
        bit_mismatches: 0,
        packed_layout,
        scenarios,
        selected_backend: None,
        decode_c1_saved_ms: 1.08,
        decode_c4_saved_ms: 3.22,
        max_p50_speedup: 4000.0 / 780.0,
        max_p90_speedup: 4900.0 / 860.0,
        negative_controls: controls,
        all_controls_rejected,
    })
}

pub fn run_measured_json(raw: &str) -> Result<EngramNvmeIoReport, String> {
    let root_val = parse_json(raw)?;
    let root = root_val.as_object()?;
    let host_label = get_str(root, "host_label")
        .unwrap_or("dgx-spark-nvme")
        .to_string();
    let unified_memory_host = get_bool(root, "unified_memory_host").unwrap_or(true);
    let disjoint_ranges = get_bool(root, "disjoint_ranges").unwrap_or(false);
    let bit_mismatches = get_opt_usize(root, "bit_mismatches")?.unwrap_or(1);
    let dim = get_opt_usize(root, "dim")?.unwrap_or(256);
    let block_size = get_opt_usize(root, "block_size")?.unwrap_or(32);
    let packed_layout = compute_packed_layout(dim, block_size)?;

    let sc_arr = get_required(root, "scenarios")?.as_array()?;
    if sc_arr.is_empty() {
        return Err("`scenarios` array must be non-empty".into());
    }

    let admission =
        evaluate_backend_admission(unified_memory_host, true, disjoint_ranges, bit_mismatches);

    let mut scenarios = Vec::with_capacity(sc_arr.len());
    let mut decode_c1_saved_ms = 0.0_f64;
    let mut decode_c4_saved_ms = 0.0_f64;
    let mut max_p50_speedup = 0.0_f64;
    let mut max_p90_speedup = 0.0_f64;

    for item_val in sc_arr {
        let item = item_val.as_object()?;
        let name = get_str(item, "scenario")?.to_string();
        let n_tokens = get_usize(item, "n_tokens")?;
        let misses = get_usize(item, "misses")?;
        let pre50 = check_pos_finite(
            get_f64(item, "W4_pread32_buf_p50_us")?,
            "W4_pread32_buf_p50_us",
        )?;
        let pre90 = check_pos_finite(
            get_f64(item, "W4_pread32_buf_p90_us")?,
            "W4_pread32_buf_p90_us",
        )?;
        let ur_buf50 = check_pos_finite(
            get_opt_f64(item, "v3_uring_buf_p50_us")?.unwrap_or(pre50),
            "v3_uring_buf_p50_us",
        )?;
        let ur_dir50 = check_pos_finite(
            get_f64(item, "v3_uring_odirect_p50_us")
                .or_else(|_| get_f64(item, "W6_uring_odirect_split_p50_us"))?,
            "v3_uring_odirect_p50_us",
        )?;
        let ur_dir90 = check_pos_finite(
            get_f64(item, "v3_uring_odirect_p90_us")
                .or_else(|_| get_f64(item, "W6_uring_odirect_split_p90_us"))?,
            "v3_uring_odirect_p90_us",
        )?;
        let packed50 = match get_opt_f64(item, "v3_uring_odirect_packed_p50_us")?
            .or(get_opt_f64(item, "W7_uring_odirect_packed_p50_us")?)
        {
            Some(v) => Some(check_pos_finite(v, "v3_uring_odirect_packed_p50_us")?),
            None => None,
        };
        let packed90 = match get_opt_f64(item, "v3_uring_odirect_packed_p90_us")?
            .or(get_opt_f64(item, "W7_uring_odirect_packed_p90_us")?)
        {
            Some(v) => Some(check_pos_finite(v, "v3_uring_odirect_packed_p90_us")?),
            None => None,
        };

        let best50 = packed50.unwrap_or(ur_dir50);
        let best90 = packed90.unwrap_or(ur_dir90);
        let sp50 = pre50 / best50;
        let sp90 = pre90 / best90;
        let sp_packed_vs_split = packed50.map(|p| ur_dir50 / p);
        let saved_ms = (pre50 - best50) / 1000.0;
        if sp50 > max_p50_speedup {
            max_p50_speedup = sp50;
        }
        if sp90 > max_p90_speedup {
            max_p90_speedup = sp90;
        }
        if n_tokens == 5 {
            decode_c1_saved_ms = saved_ms;
        }
        if n_tokens == 20 {
            decode_c4_saved_ms = saved_ms;
        }
        let sc_outcome = if admission == OutcomeStatus::Accepted && sp50 > 1.0 && sp90 > 1.0 {
            OutcomeStatus::Accepted
        } else {
            admission
        };
        scenarios.push(MeasuredScenario {
            scenario: name,
            n_tokens,
            misses,
            pread32_buf_p50_us: pre50,
            pread32_buf_p90_us: pre90,
            uring_buf_p50_us: ur_buf50,
            uring_odirect_p50_us: ur_dir50,
            uring_odirect_p90_us: ur_dir90,
            uring_odirect_packed_p50_us: packed50,
            uring_odirect_packed_p90_us: packed90,
            speedup_uring_odirect_p50: sp50,
            speedup_uring_odirect_p90: sp90,
            speedup_packed_vs_split_p50: sp_packed_vs_split,
            saved_ms_p50: saved_ms,
            outcome: sc_outcome,
        });
    }

    let all_ok = admission == OutcomeStatus::Accepted
        && scenarios
            .iter()
            .all(|s| s.outcome == OutcomeStatus::Accepted);
    let all_packed_win = !scenarios.is_empty()
        && scenarios
            .iter()
            .all(|s| s.speedup_packed_vs_split_p50.is_some_and(|sp| sp >= 1.0));
    let selected_backend = if all_ok {
        if all_packed_win {
            Some("engram_fast_v3_iouring_odirect_packed".into())
        } else {
            Some("engram_fast_v3_iouring_odirect".into())
        }
    } else {
        None
    };
    let hardware_gate = if all_ok {
        HardwareGate::measured(
            host_label.clone(),
            format!(
                "PhysicalHardware NVMe disjoint-range measurement on {host_label} passed bit-exact & O_DIRECT isolation gates"
            ),
        )
    } else {
        HardwareGate::blocked_on_artifacts(
            host_label.clone(),
            format!(
                "measurement failed admission gate (disjoint_ranges={disjoint_ranges}, bit_mismatches={bit_mismatches})"
            ),
        )
    };

    let controls = build_negative_controls();
    let all_controls_rejected = controls
        .iter()
        .all(|c| c.outcome != OutcomeStatus::Accepted);

    Ok(EngramNvmeIoReport {
        execution_class: ExecutionClass::PhysicalHardware,
        hardware_gate,
        synthetic_contract_fixture: false,
        host_label,
        unified_memory_host,
        disjoint_ranges,
        bit_mismatches,
        packed_layout,
        scenarios,
        selected_backend,
        decode_c1_saved_ms,
        decode_c4_saved_ms,
        max_p50_speedup,
        max_p90_speedup,
        negative_controls: controls,
        all_controls_rejected,
    })
}

pub fn inputs_json(report: &EngramNvmeIoReport) -> String {
    format!(
        "{{\n  \"schema\": \"inference-lab.engram-nvme-io.inputs.v1\",\n  \"execution_class\": {},\n  \"synthetic_contract_fixture\": {},\n  \"host_label\": {},\n  \"unified_memory_host\": {},\n  \"disjoint_ranges\": {},\n  \"bit_mismatches\": {},\n  \"packed_layout\": {{\n    \"dim\": {},\n    \"block_size\": {},\n    \"row_stride\": {},\n    \"rows_per_page\": {},\n    \"bytes_used_per_page\": {},\n    \"iops_reduction_factor\": {}\n  }}\n}}\n",
        quote(report.execution_class.as_str()),
        report.synthetic_contract_fixture,
        quote(&report.host_label),
        report.unified_memory_host,
        report.disjoint_ranges,
        report.bit_mismatches,
        report.packed_layout.dim,
        report.packed_layout.block_size,
        report.packed_layout.row_stride,
        report.packed_layout.rows_per_page,
        report.packed_layout.bytes_used_per_page,
        finite_f64(report.packed_layout.iops_reduction_factor),
    )
}

pub fn results_json(report: &EngramNvmeIoReport) -> String {
    let mut out = String::new();
    writeln!(out, "{{").unwrap();
    writeln!(
        out,
        "  \"schema\": \"inference-lab.engram-nvme-io.results.v1\","
    )
    .unwrap();
    writeln!(
        out,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    )
    .unwrap();
    writeln!(
        out,
        "  \"hardware_gate\": {},",
        report.hardware_gate.to_json()
    )
    .unwrap();
    match &report.selected_backend {
        Some(b) => writeln!(out, "  \"selected_backend\": {},", quote(b)).unwrap(),
        None => writeln!(out, "  \"selected_backend\": null,").unwrap(),
    }
    writeln!(
        out,
        "  \"decode_c1_saved_ms\": {},",
        finite_f64(report.decode_c1_saved_ms)
    )
    .unwrap();
    writeln!(
        out,
        "  \"decode_c4_saved_ms\": {},",
        finite_f64(report.decode_c4_saved_ms)
    )
    .unwrap();
    writeln!(
        out,
        "  \"max_p50_speedup\": {},",
        finite_f64(report.max_p50_speedup)
    )
    .unwrap();
    writeln!(
        out,
        "  \"max_p90_speedup\": {},",
        finite_f64(report.max_p90_speedup)
    )
    .unwrap();
    writeln!(
        out,
        "  \"all_controls_rejected\": {},",
        report.all_controls_rejected
    )
    .unwrap();
    writeln!(out, "  \"scenarios\": [").unwrap();
    for (idx, s) in report.scenarios.iter().enumerate() {
        let comma = if idx + 1 < report.scenarios.len() {
            ","
        } else {
            ""
        };
        writeln!(
            out,
            "    {{\"scenario\": {}, \"n_tokens\": {}, \"misses\": {}, \"pread32_buf_p50_us\": {}, \"pread32_buf_p90_us\": {}, \"uring_buf_p50_us\": {}, \"uring_odirect_p50_us\": {}, \"uring_odirect_p90_us\": {}, \"uring_odirect_packed_p50_us\": {}, \"uring_odirect_packed_p90_us\": {}, \"speedup_uring_odirect_p50\": {}, \"speedup_uring_odirect_p90\": {}, \"speedup_packed_vs_split_p50\": {}, \"saved_ms_p50\": {}, \"outcome\": {}}}{comma}",
            quote(&s.scenario),
            s.n_tokens,
            s.misses,
            finite_f64(s.pread32_buf_p50_us),
            finite_f64(s.pread32_buf_p90_us),
            finite_f64(s.uring_buf_p50_us),
            finite_f64(s.uring_odirect_p50_us),
            finite_f64(s.uring_odirect_p90_us),
            opt_f64(s.uring_odirect_packed_p50_us),
            opt_f64(s.uring_odirect_packed_p90_us),
            finite_f64(s.speedup_uring_odirect_p50),
            finite_f64(s.speedup_uring_odirect_p90),
            opt_f64(s.speedup_packed_vs_split_p50),
            finite_f64(s.saved_ms_p50),
            quote(s.outcome.as_str()),
        )
        .unwrap();
    }
    writeln!(out, "  ],").unwrap();
    writeln!(out, "  \"negative_controls\": [").unwrap();
    for (idx, c) in report.negative_controls.iter().enumerate() {
        let comma = if idx + 1 < report.negative_controls.len() {
            ","
        } else {
            ""
        };
        writeln!(
            out,
            "    {{\"case_id\": {}, \"outcome\": {}, \"detail\": {}}}{comma}",
            quote(&c.case_id),
            quote(c.outcome.as_str()),
            quote(&c.detail),
        )
        .unwrap();
    }
    writeln!(out, "  ],").unwrap();
    let digest = sha256_hex(out.as_bytes());
    writeln!(out, "  \"content_sha256\": {}", quote(&digest)).unwrap();
    writeln!(out, "}}").unwrap();
    out
}

pub fn summary_markdown(report: &EngramNvmeIoReport) -> String {
    let mut out = String::new();
    writeln!(out, "# Engram NVMe I/O Backend Report").unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "- **Execution class**: `{}` (`synthetic_contract_fixture={}`)",
        report.execution_class.as_str(),
        report.synthetic_contract_fixture
    )
    .unwrap();
    writeln!(
        out,
        "- **Host**: `{}` (`unified_memory_host={}`, `disjoint_ranges={}`, `bit_mismatches={}`)",
        report.host_label,
        report.unified_memory_host,
        report.disjoint_ranges,
        report.bit_mismatches
    )
    .unwrap();
    writeln!(
        out,
        "- **Selected backend**: `{}`",
        report.selected_backend.as_deref().unwrap_or("none")
    )
    .unwrap();
    writeln!(
        out,
        "- **Packed 4KB layout**: `{} rows/page` (`{} B/row`, `{} B/4096 B`, `{:.1}x` IOPS reduction)",
        report.packed_layout.rows_per_page,
        report.packed_layout.row_stride,
        report.packed_layout.bytes_used_per_page,
        report.packed_layout.iops_reduction_factor
    )
    .unwrap();
    writeln!(
        out,
        "- **Max speedup**: p50 `{:.2}x`, p90 `{:.2}x` (c=1 saves `{:.2} ms/step`, c=4 saves `{:.2} ms/step`)",
        report.max_p50_speedup,
        report.max_p90_speedup,
        report.decode_c1_saved_ms,
        report.decode_c4_saved_ms
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "| Scenario | Misses | W4 pread32 p50 (µs) | v3 uring+O_DIRECT p50 (µs) | p50 Speedup | p90 Speedup | Saved (ms) | Outcome |"
    )
    .unwrap();
    writeln!(out, "|---|---:|---:|---:|---:|---:|---:|---|").unwrap();
    for s in &report.scenarios {
        writeln!(
            out,
            "| `{}` | {} | {:.1} | {:.1} | {:.2}x | {:.2}x | {:+.2} | `{}` |",
            s.scenario,
            s.misses,
            s.pread32_buf_p50_us,
            s.uring_odirect_p50_us,
            s.speedup_uring_odirect_p50,
            s.speedup_uring_odirect_p90,
            s.saved_ms_p50,
            s.outcome.as_str(),
        )
        .unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_harness_validates_packing_and_rejects_all_controls() {
        let report = run_default_harness().unwrap();
        assert_eq!(
            report.execution_class,
            ExecutionClass::BoundedContractHarness
        );
        assert!(report.synthetic_contract_fixture);
        assert!(report.all_controls_rejected);
        assert_eq!(report.packed_layout.rows_per_page, 15);
        assert_eq!(report.packed_layout.row_stride, 264);
        assert!(report.selected_backend.is_none());
    }

    #[test]
    fn physical_hardware_disjoint_nvme_measurement_admits_uring_odirect() {
        let raw = r#"{
            "host_label": "spark-e442-gb10-nvme",
            "unified_memory_host": true,
            "disjoint_ranges": true,
            "bit_mismatches": 0,
            "dim": 256,
            "block_size": 32,
            "scenarios": [
                {"scenario": "c=1_K4_30misses", "n_tokens": 5, "misses": 30, "W4_pread32_buf_p50_us": 1641.56, "W4_pread32_buf_p90_us": 2115.52, "v3_uring_buf_p50_us": 556.63, "v3_uring_odirect_p50_us": 395.06, "v3_uring_odirect_p90_us": 624.69},
                {"scenario": "c=4_K4_120misses", "n_tokens": 20, "misses": 120, "W4_pread32_buf_p50_us": 4004.73, "W4_pread32_buf_p90_us": 4944.02, "v3_uring_buf_p50_us": 1317.46, "v3_uring_odirect_p50_us": 767.35, "v3_uring_odirect_p90_us": 810.57}
            ]
        }"#;
        let report = run_measured_json(raw).unwrap();
        assert_eq!(report.execution_class, ExecutionClass::PhysicalHardware);
        assert!(!report.synthetic_contract_fixture);
        assert_eq!(
            report.hardware_gate.status,
            ExecutionClass::PhysicalHardware
        );
        assert_eq!(
            report.selected_backend.as_deref(),
            Some("engram_fast_v3_iouring_odirect")
        );
        assert!(report.decode_c1_saved_ms > 1.2);
        assert!(report.decode_c4_saved_ms > 3.2);
        assert!(report.max_p90_speedup > 6.0);
    }

    #[test]
    fn packed_4kb_nvme_measurement_selects_packed_backend() {
        let raw = r#"{
            "host_label": "spark-e442-gb10-nvme",
            "unified_memory_host": true,
            "disjoint_ranges": true,
            "bit_mismatches": 0,
            "dim": 256,
            "block_size": 32,
            "scenarios": [
                {"scenario": "c=1_K4_30misses", "n_tokens": 5, "misses": 30, "W4_pread32_buf_p50_us": 1648.24, "W4_pread32_buf_p90_us": 2526.84, "W6_uring_odirect_split_p50_us": 395.83, "W6_uring_odirect_split_p90_us": 640.31, "W7_uring_odirect_packed_p50_us": 295.44, "W7_uring_odirect_packed_p90_us": 298.28},
                {"scenario": "c=4_K4_120misses", "n_tokens": 20, "misses": 120, "W4_pread32_buf_p50_us": 4033.43, "W4_pread32_buf_p90_us": 4432.03, "W6_uring_odirect_split_p50_us": 755.16, "W6_uring_odirect_split_p90_us": 787.94, "W7_uring_odirect_packed_p50_us": 415.09, "W7_uring_odirect_packed_p90_us": 490.40}
            ]
        }"#;
        let report = run_measured_json(raw).unwrap();
        assert_eq!(
            report.selected_backend.as_deref(),
            Some("engram_fast_v3_iouring_odirect_packed")
        );
        assert!(report.max_p50_speedup > 9.7);
        assert!(report.max_p90_speedup > 9.0);
        assert!(report.decode_c4_saved_ms > 3.6);
    }

    #[test]
    fn non_disjoint_or_bit_mismatch_measurement_is_rejected() {
        let raw = r#"{
            "host_label": "spark-e442-gb10-nvme",
            "unified_memory_host": true,
            "disjoint_ranges": false,
            "bit_mismatches": 0,
            "scenarios": [
                {"scenario": "c=1_K4_30misses", "n_tokens": 5, "misses": 30, "W4_pread32_buf_p50_us": 1641.56, "W4_pread32_buf_p90_us": 2115.52, "v3_uring_buf_p50_us": 140.0, "v3_uring_odirect_p50_us": 395.06, "v3_uring_odirect_p90_us": 624.69}
            ]
        }"#;
        let report = run_measured_json(raw).unwrap();
        assert_eq!(
            report.hardware_gate.status,
            ExecutionClass::BlockedOnArtifacts
        );
        assert!(report.selected_backend.is_none());
    }
}
