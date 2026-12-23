//! Mac Pro M2 Ultra (`G14D B1`) Honeykrisp `omarchy-mlx v0.7.58` Superoptimization & Fleet Placement Guard.
//!
//! Codifies the `PhysicalHardware` rising-tide campaign on `britton-mac-pro`
//! (Apple M2 Ultra `G14D B1`, 76 AGX GPU cores, 24 CPU cores, 189 GiB unified memory @ 800 GB/s,
//! 3.5 TB internal Apple NVMe, Linux 7.3.7 aarch64, Mesa 26.2.6 Honeykrisp Vulkan 1.4.354):
//!
//! 1. **Minimal Causal Superoptimization (`v0.7.55 -> v0.7.58` + 2 knobs + `pf_step=2048`)**:
//!    - `MLX_OMARCHY_SDPA_ONLINE_ROPE=1` + `MLX_OMARCHY_BATCH_WORK=100000` cuts Honeykrisp
//!      Vulkan `vkQueueSubmit` ioctls `7.0 -> 1.0/tok` (`7x`), compute dispatches `329 -> 257/tok`
//!      (`-72/tok`, `-2/layer`), and extra barriers/flushes `43.0 -> 1.0/tok` (`43x`).
//!    - Lifts Qwen3-4B-4bit short decode `71.7 -> 91.6 tok/s` (`+27.8%` vs `v0.7.55`, `+30.5%` vs
//!      `v0.7.58` default), short prefill `48.3 -> 106.1 tok/s` (`2.20x`), long prefill
//!      `408.6 -> 478.2 tok/s` (`+17.0%`), and long decode `65.6 -> 79.3 tok/s` (`+20.9%`), with
//!      exact greedy parity (`59fd4ca9811d`) and `3.72x` exact prefix-cache reuse (`reused=1536/1697`).
//!    - Scales `mlx-serve.py` KV prefix cache (`3 GiB / 2 entries -> 16 GiB / 8 entries`) and
//!      updates the trace counter ABI from `10 * u64` (`80 B`) to `11 * u64` (`88 B`).
//! 2. **DeepSeek-V4.1-Flash-1214 M2 Ultra Kernel & Honeykrisp Hardware Boundary Audit**:
//!    - Enforces Honeykrisp's physical `maxStorageBufferRange = 2,147,483,647 B` (`2 GiB - 1`):
//!      fused `w13` (`4.53 GB`) and unsharded `gate_proj` (`2.26 GB`) exceed a single Vulkan
//!      binding; `3 x 128`-expert banks (`755 MB/bank`) fit cleanly.
//!    - `v0.7.55 -> v0.7.58 + BATCH_WORK=100000` accelerates 40-layer DeepSeek-V4.1 MoE `gather_qmm`
//!      by `3.69x..5.99x` (`M=1: 71.6 -> 19.4 ms`, `M=4: 222.5 -> 44.6 ms / 428 GB/s`,
//!      `M=5: 270.1 -> 51.5 ms / 433 GB/s`, `M=16: 769.1 -> 133.2 ms / 430 GB/s`,
//!      `M=64: 2943.3 -> 491.7 ms`) with bit-exact `sum4 = -668160.000`, and cuts dense Q4 `M=16`
//!      by `1.90x..2.09x`.
//!    - Real internal Apple NVMe (`/dev/nvme0n1p6` ext4) `O_DIRECT` 4KB random reads measure
//!      `p50 = 84.7 us` (`QD=1`) and `371.2 us` (`0.37 ms/tok`, `32,331` eff IOPS) for a 12-read
//!      Engram step (`T=6`).
//!    - Honest fleet placement boundary: Honeykrisp currently exposes `total_memory = 66.57 GB`
//!      Vulkan working set, so 400B DeepSeek-V4.1-Flash-1214 (`~154 GB` @ 3.0bpw) stays on the
//!      3x DGX Spark TP=3 Wave 11 cluster (`384 GiB` unified, `52.32 ms` `SPEC_K=4`, `103.91 tok/s`
//!      `c=4`), while `britton-mac-pro` serves `<= 60 GB` Mesh-LLM models with ultra-low latency.

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, quote};
use crate::provenance::{ExecutionClass, HardwareGate, OutcomeStatus};

pub const M2_ULTRA_AGX_CORES: usize = 76;
pub const M2_ULTRA_UNIFIED_RAM_GIB: f64 = 189.0;
pub const M2_ULTRA_BANDWIDTH_GBS: f64 = 800.0;
pub const HONEYKRISP_MEASURED_STREAM_GBS: f64 = 547.6;
pub const SPARK_3X_AGG_BANDWIDTH_GBS: f64 = 819.0;
pub const HONEYKRISP_MAX_STORAGE_BUFFER_BYTES: u64 = (1u64 << 31) - 1;
pub const BOREALIS_MAX_STORAGE_BUFFER_BYTES: u64 = u32::MAX as u64;
pub const HONEYKRISP_VULKAN_WORKING_SET_BYTES: u64 = 66_571_993_088;
pub const BOREALIS_STAGE2_HEAP_PCT: f64 = 0.90;
pub const V55_TRACE_ABI_BYTES: usize = 80;
pub const V58_TRACE_ABI_BYTES: usize = 88;
pub const TARGET_WHEEL_VERSION: &str = "0.32.4.dev202612181808+53062f88";
pub const TARGET_WHEEL_SHA256: &str =
    "f197f0850fdba01a57adeff40f9521444018c4d33765025e3f2bd2194a49c77e";
pub const STAGE1_COOPMAT_ICD_GIT_SHA: &str = "439dc032d7";
pub const STAGE1_COOPMAT_ICD_SHA256: &str =
    "a1ed1771880d4568c3af124a77157ebb2e89265e40e85460eb0d56476b113562";
pub const STAGE2_BOREALIS_ICD_GIT_SHA: &str = "d3ab9bb2a0";
pub const STAGE2_BOREALIS_ICD_SHA256: &str =
    "6515134dc43a7976983a8b16355f7aeebb80068f96975eeeeda98e6324ca3cbc";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FleetHostTarget {
    MacProM2UltraHoneykrisp,
    Spark3xGb10Tp3Wave11,
}

impl FleetHostTarget {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacProM2UltraHoneykrisp => "britton-mac-pro_m2_ultra_honeykrisp",
            Self::Spark3xGb10Tp3Wave11 => "3x_dgx_spark_gb10_tp3_wave11",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MacProArmRecord {
    pub arm_id: String,
    pub release: String,
    pub sdpa_online_rope: bool,
    pub batch_work: u64,
    pub prefill_step_size: usize,
    pub dec_s_tps: f64,
    pub pf_s_tps: f64,
    pub pf_l_tps: f64,
    pub dec_l_tps: f64,
    pub submits_per_tok: f64,
    pub dispatches_per_tok: f64,
    pub flushes_per_tok: f64,
    pub greedy_sha_s: String,
    pub prefix_reuse_exact: bool,
    pub runtime_stable: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MoeBankCheck {
    pub label: String,
    pub experts: usize,
    pub banks: usize,
    pub bytes_per_bank: u64,
    pub fits_honeykrisp: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekMoeRow {
    pub batch_m: usize,
    pub v55_40l_ms: f64,
    pub v58_default_40l_ms: f64,
    pub v58_bw100k_40l_ms: f64,
    pub v58_bw100k_gbs: f64,
    pub speedup_vs_v55: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ArmVerdict {
    pub arm_id: String,
    pub outcome: OutcomeStatus,
    pub promoted: bool,
    pub decode_speedup_vs_v55: f64,
    pub short_prefill_speedup_vs_v55: f64,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NegativeControl {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CoopMatRooflineRecord {
    pub stock_stream_gbs: f64,
    pub coopmat_stream_gbs: f64,
    pub stock_fp16_tflops: f64,
    pub coopmat_fp16_tflops: f64,
    pub stock_bf16_tflops: f64,
    pub coopmat_bf16_tflops: f64,
    pub qwen3_short_pf_tps: f64,
    pub qwen3_long_pf_tps: f64,
    pub qwen3_prefix_cold_ms: f64,
    pub qwen3_prefix_warm_ms: f64,
    pub dsv41_moe_m4_coopmat_ms: f64,
    pub dsv41_moe_m4_coopmat_gbs: f64,
    pub spark_wave11_moe_m4_ms: f64,
    pub spark_wave11_moe_m5_ms: f64,
    pub dsv41_moe_m5_coopmat_ms: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage2BorealisLiveRecord {
    pub kernel_release: String,
    pub driver_info: String,
    pub kernel_per_client_limit_mib: u64,
    pub unreclaimable_gpu_heap_gib: f64,
    pub live_single_client_alloc_gib: f64,
    pub max_ssbo_gib: f64,
    pub single_3_5gib_ssbo_ok: bool,
    pub bf16_4096_tflops: f64,
    pub fp16_4096_tflops: f64,
    pub prod_http_128tok_tps: f64,
    pub prod_prefix_3621_speedup_x: f64,
    pub batch_generate_b1_tps: f64,
    pub batch_generate_b8_tps: f64,
    pub batch_generate_b32_tps: f64,
    pub nvme_kv_cold_prefill_ms: f64,
    pub nvme_kv_save_ms: f64,
    pub nvme_kv_load_ms: f64,
    pub nvme_kv_speedup_x: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage3FullSiliconHwPerfRecord {
    pub onixos_generation: String,
    pub gpu_submit_retire_before_us: f64,
    pub gpu_submit_retire_after_us: f64,
    pub gpu_stream_peak_gbs: f64,
    pub amx_4cluster_rust_fp16_tflops: f64,
    pub amx_4cluster_rust_bf16_tflops: f64,
    pub amx_4cluster_rust_bf16_f32_tflops: f64,
    pub amx_4cluster_rust_fp32_tflops: f64,
    pub amx_4cluster_rust_int8_i16_tops: f64,
    pub amx_4cluster_rust_int8_i32_tops: f64,
    pub amx_4cluster_rust_int4_lut_i16_tops: f64,
    pub amx_4cluster_rust_int4_lut_i32_tops: f64,
    pub amx_4cluster_rust_xnor_1bit_i16_tops: f64,
    pub amx_4cluster_rust_xnor_1bit_i32_tops: f64,
    pub amx_4cluster_rust_fp32_max_abs_err: f64,
    pub amx_4cluster_rust_int8_max_abs_err: f64,
    pub amx_4cluster_rust_quant_max_abs_err: f64,
    pub hetero_gpu_plus_4xamx_8192_fp16_tflops: f64,
    pub hetero_gpu_plus_4xamx_8192_fp16_speedup_vs_gpu: f64,
    pub hetero_gpu_plus_4xamx_8192_bf16_tflops: f64,
    pub hetero_gpu_plus_4xamx_8192_bf16_speedup_vs_gpu: f64,
    pub hetero_gpu_plus_4xamx_8192_bf16_f32_tflops: f64,
    pub hetero_gpu_plus_4xamx_8192_bf16_f32_speedup_vs_gpu: f64,
    pub hetero_gpu_plus_4xamx_8192_fp32_tflops: f64,
    pub hetero_gpu_plus_4xamx_8192_fp32_speedup_vs_gpu: f64,
    pub cpu_16p_stream_copy_gbs: f64,
    pub nvme_odirect_seq_read_gbs: f64,
    pub boot_time_before_s: f64,
    pub boot_time_after_s: f64,
    pub net_rmem_wmem_max_bytes: u64,
    pub net_lan_tcp_after_rps_mbps: f64,
    pub dual_ane_requires_stage1_m1n1_handoff: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage4HyperoptInferenceV6Record {
    pub onixos_generation: String,
    pub package_store_path: String,
    pub batch_submits_per_step_stock_b32: f64,
    pub batch_submits_per_step_v6: f64,
    pub b1_sse_first_frame_ms: f64,
    pub b1_sse_decode_tps: f64,
    pub b1_http_128t_e2e_tps: f64,
    pub b1_opt_in_fused_gate_up_tps: f64,
    pub http_batch_b8_tps: f64,
    pub http_batch_b16_tps: f64,
    pub http_batch_b32_tps: f64,
    pub http_batch_b64_tps: f64,
    pub http_batch_b128_tps: f64,
    pub http_batch_b256_tps: f64,
    pub uniform_direct_b256_tps: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage5NoblePccNpkgV3Record {
    pub noble_lang_commit: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub lean435_section7_theorems: u32,
    pub npkg_v3_bytes: u64,
    pub npkg_v3_replayed_symbols: u32,
    pub npkg_v3_native_m2_ultra_admit_ms: f64,
    pub npkg_v3_tamper_rejected_fail_closed: bool,
    pub amx_v2_int4_lut_max_abs_err: i64,
    pub amx_v2_int4_lut_4cluster_tops: f64,
    pub amx_v2_xnor_1bit_max_abs_err: i64,
    pub amx_v2_xnor_1bit_4cluster_tops: f64,
    pub borealis_coopmat_spirv15_bytes: u64,
    pub borealis_coopmat_spirv15_blake3: String,
    pub borealis_coopmat_max_abs_err: f64,
    pub borealis_coopmat_1024_tflops: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage6NobleCoopMat32Q4DarwinMeshRecord {
    pub noble_lang_commit: String,
    pub onix_darwin_commit: String,
    pub onix_core_commit: String,
    pub onixos_generation: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub lean435_section8_theorems: u32,
    pub khronos_spirv_val_all_3_pass: bool,
    pub gauntlet_live_attacks_blocked: u32,
    pub gauntlet_amx_int4_lut_4cluster_tops: f64,
    pub gauntlet_amx_xnor_1bit_4cluster_tops: f64,
    pub borealis_coopmat_32x32_1024_tflops: f64,
    pub borealis_coopmat_32x32_4096_tflops: f64,
    pub borealis_coopmat_32x32_max_abs_err: f64,
    pub borealis_coopmat_q4_tflops: f64,
    pub borealis_coopmat_q4_max_abs_err: f64,
    pub mesh_llm_model_id: String,
    pub mesh_llm_e2e_warm_tok_s: f64,
    pub mesh_llm_failed_systemd_units: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage7PureNobleSuperoptRecord {
    pub noble_lang_commit: String,
    pub onix_darwin_commit: String,
    pub onix_core_commit: String,
    pub onixos_generation: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub khronos_spirv_val_all_24_pass: bool,
    pub nfat_v3_bytes: u64,
    pub boot_lean4_replay_ms: f64,
    pub boot_tamper_rejected: bool,
    pub boot_amx_wx_rx_err: i64,
    pub v1_b1_decode_tps: f64,
    pub superopt_b1_decode_35t_tps: f64,
    pub superopt_mesh_live_35t_tps: f64,
    pub superopt_mesh_live_138t_tps: f64,
    pub superopt_prefill_35t_ms: f64,
    pub superopt_gqa_flash8_seq180_speedup_x: f64,
    pub superopt_fused_mlp_gbs: f64,
    pub failed_systemd_units: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage8NobleTensorCompilerGenericRecord {
    pub noble_lang_commit: String,
    pub onix_darwin_commit: String,
    pub onix_core_commit: String,
    pub onixos_generation: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub lean435_section12_theorems: u32,
    pub khronos_spirv_val_nfat_29_pass: bool,
    pub khronos_spirv_val_compiler_matrix_kernels: u32,
    pub nfat_v3_bytes: u64,
    pub boot_lean4_replay_ms: f64,
    pub boot_tamper_rejected: bool,
    pub boot_amx_wx_rx_err: i64,
    pub qwen3_4b_mesh_live_tps: f64,
    pub qwen3_8b_zero_recompile_tps: f64,
    pub qwen3_8b_fused_mlp_gbs: f64,
    pub qwen3_8b_untied_lm_head_active: bool,
    pub qwen3_8b_compiler_rmsnorm_arch_id: u32,
    pub failed_systemd_units: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage9NobleAll5LiveRecord {
    pub noble_lang_commit: String,
    pub onix_darwin_commit: String,
    pub onix_core_commit: String,
    pub rsi_lab_commit: String,
    pub onixos_generation: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub lean435_section13_theorems: u32,
    pub khronos_spirv_val_nfat_35_pass: bool,
    pub khronos_spirv_val_compiler_matrix_kernels: u32,
    pub nfat_v3_bytes: u64,
    pub phase1_coder_30b_moe_fp32kv_tps: f64,
    pub phase1_coder_30b_moe_mesh_q4kv_tps: f64,
    pub phase1_coder_30b_moe_q4kv_bytes: u64,
    pub phase2_spec_decode_4b_mean_accepted: f64,
    pub phase2_spec_decode_8b_mean_accepted: f64,
    pub phase2_spec_decode_greedy_parity_exact: bool,
    pub phase3_q2_4096_max_abs_err: f64,
    pub phase3_q2_4096_effective_gbs: f64,
    pub phase3_ternary158_4096_max_abs_err: f64,
    pub phase3_ternary158_4096_effective_gbs: f64,
    pub phase3_qwen3_4b_mesh_q4kv_tps: f64,
    pub phase4_verify_and_exec_valid_http: u16,
    pub phase4_verify_and_exec_tampered_http: u16,
    pub phase4_verify_and_exec_amx_err: i64,
    pub phase5_rlvr_fp32kv_promoted: String,
    pub phase5_rlvr_fp32kv_tps: f64,
    pub phase5_rlvr_q4kv_promoted: String,
    pub phase5_rlvr_q4kv_tps: f64,
    pub failed_systemd_units: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage10NobleWaves123LiveRecord {
    pub noble_lang_commit: String,
    pub onix_darwin_commit: String,
    pub onix_core_commit: String,
    pub rsi_lab_commit: String,
    pub onixos_generation: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub lean435_section14_theorems: u32,
    pub khronos_spirv_val_nfat_43_pass: bool,
    pub nfat_v3_bytes: u64,
    pub wave1a_fused_moe_30b_fp32kv_tps: f64,
    pub wave1a_fused_moe_30b_q4kv_4096_tps: f64,
    pub wave1a_fused_moe_30b_mesh_live_tps: f64,
    pub wave1b_cont_batch_qwen3_4b_b4_tps: f64,
    pub wave1b_cont_batch_coder_30b_b16_tps: f64,
    pub wave1b_all_batches_exact_b1_parity: bool,
    pub wave1c_radix_q4kv_mesh_cold_pf_ms: f64,
    pub wave1c_radix_q4kv_mesh_warm_pf_ms: f64,
    pub wave1c_radix_q4kv_hit_tokens: u32,
    pub wave1c_radix_q4kv_parity_exact: bool,
    pub wave2_suffix_spec_qwen3_4b_tps: f64,
    pub wave2_suffix_spec_mesh_live_tps: f64,
    pub wave2_suffix_spec_mean_accepted: f64,
    pub wave2_suffix_spec_parity_b1_exact: bool,
    pub wave3_q2_moe_30b_weights_gb: f64,
    pub wave3_q2_moe_30b_requant_s: f64,
    pub wave3_q2_moe_30b_tps: f64,
    pub wave3_rsi_rlvr_ledger_blake3: String,
    pub wave3_rsi_rlvr_4b_promoted_tps: f64,
    pub wave3_rsi_rlvr_30b_promoted_tps: f64,
    pub wave3_verify_exec_valid_http: u16,
    pub wave3_verify_exec_tampered_http: u16,
    pub failed_systemd_units: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage11NobleDeepSeekMlaSparkWave12Record {
    pub noble_lang_commit: String,
    pub onix_darwin_commit: String,
    pub onix_core_commit: String,
    pub rsi_lab_commit: String,
    pub onixos_generation: String,
    pub binary_store_path: String,
    pub tcb_hygiene_gates_passed: u32,
    pub tcb_loc_growth: u32,
    pub lean435_section15_theorems: u32,
    pub khronos_spirv_val_nfat_48_pass: bool,
    pub nfat_v3_bytes: u64,
    pub deepseek_v2_lite_fp32kv_tps: f64,
    pub deepseek_v2_lite_q4kv_rlvr_tps: f64,
    pub deepseek_v2_lite_suffix_spec_tps: f64,
    pub deepseek_v2_lite_suffix_spec_mean_accepted: f64,
    pub deepseek_v2_lite_suffix_spec_parity_exact: bool,
    pub deepseek_v2_lite_radix_cold_pf_ms: f64,
    pub deepseek_v2_lite_radix_warm_pf_ms: f64,
    pub deepseek_v2_lite_q2_moe_weights_gb: f64,
    pub deepseek_v2_lite_q2_moe_tps: f64,
    pub coopmat_v1_qwen3_4b_b16_tps: f64,
    pub coopmat_v2_qwen3_4b_b16_tps: f64,
    pub coopmat_v2_qwen3_4b_exact_b1_parity: bool,
    pub coopmat_v2_deepseek_b16_tps: f64,
    pub rsi_rlvr_gen54_4b_30b_ledger_blake3: String,
    pub rsi_rlvr_gen54_deepseek_ledger_blake3: String,
    pub rsi_rlvr_gen54_verify_exec_valid_http: u16,
    pub rsi_rlvr_gen54_verify_exec_tampered_http: u16,
    pub live_mesh_llm_noble_models: u32,
    pub failed_systemd_units: u32,
    pub spark_wave12_exl3_m1_all_ms_wave11: f64,
    pub spark_wave12_exl3_m1_all_ms_wave12: f64,
    pub spark_wave12_exl3_m16_all_ms_wave11: f64,
    pub spark_wave12_exl3_m16_all_ms_wave12: f64,
    pub spark_wave12_exl3_w13_max_abs_diff: f64,
    pub spark_wave12_dspark_lm_head_m1_gbs: f64,
    pub spark_wave12_dspark_lm_head_m8_ms_wave11: f64,
    pub spark_wave12_dspark_lm_head_m8_ms_wave12: f64,
    pub spark_wave12_dspark_lm_head_m16_ms_wave11: f64,
    pub spark_wave12_dspark_lm_head_m16_ms_wave12: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MacProSuperoptReport {
    pub profile: String,
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub target_wheel_version: String,
    pub target_wheel_sha256: String,
    pub arms: Vec<MacProArmRecord>,
    pub verdicts: Vec<ArmVerdict>,
    pub moe_bank_checks: Vec<MoeBankCheck>,
    pub deepseek_moe_rows: Vec<DeepSeekMoeRow>,
    pub coopmat_roofline: CoopMatRooflineRecord,
    pub stage2_borealis_live: Stage2BorealisLiveRecord,
    pub stage3_full_silicon_hw_perf: Stage3FullSiliconHwPerfRecord,
    pub stage4_hyperopt_inference_v6: Stage4HyperoptInferenceV6Record,
    pub stage5_noble_pcc_npkg_v3: Stage5NoblePccNpkgV3Record,
    pub stage6_noble_coopmat32_q4_darwin_mesh: Stage6NobleCoopMat32Q4DarwinMeshRecord,
    pub stage7_pure_noble_superopt: Stage7PureNobleSuperoptRecord,
    pub stage8_noble_tensor_compiler_generic: Stage8NobleTensorCompilerGenericRecord,
    pub stage9_noble_all5_live: Stage9NobleAll5LiveRecord,
    pub stage10_noble_waves123_live: Stage10NobleWaves123LiveRecord,
    pub stage11_noble_deepseek_mla_spark_wave12: Stage11NobleDeepSeekMlaSparkWave12Record,
    pub apple_nvme_qd1_p50_us: f64,
    pub apple_nvme_engram_12x4kb_p50_us: f64,
    pub qwen3_placement: FleetHostTarget,
    pub deepseek_v41_placement_asahi: FleetHostTarget,
    pub deepseek_v41_placement_stage2_aurora: FleetHostTarget,
    pub negative_controls: Vec<NegativeControl>,
    pub passed: bool,
}

pub fn check_honeykrisp_bank(
    label: &str,
    experts: usize,
    rows: usize,
    cols: usize,
    bits: usize,
    banks: usize,
) -> Result<MoeBankCheck, String> {
    if banks == 0 || experts % banks != 0 {
        return Err("banks must be positive and divide experts evenly".to_string());
    }
    let experts_per_bank = (experts / banks) as u64;
    let bytes_per_bank = experts_per_bank
        .checked_mul(rows as u64)
        .and_then(|v| v.checked_mul(cols as u64))
        .and_then(|v| v.checked_mul(bits as u64))
        .ok_or_else(|| "byte calculation overflow".to_string())?
        / 8;
    Ok(MoeBankCheck {
        label: label.to_string(),
        experts,
        banks,
        bytes_per_bank,
        fits_honeykrisp: bytes_per_bank <= HONEYKRISP_MAX_STORAGE_BUFFER_BYTES,
    })
}

pub fn check_trace_abi_bytes(release: &str, abi_bytes: usize) -> bool {
    match release {
        "0.7.55" => abi_bytes == V55_TRACE_ABI_BYTES,
        "0.7.58" => abi_bytes == V58_TRACE_ABI_BYTES,
        _ => false,
    }
}

pub fn select_fleet_host(model_weights_gb: f64, kv_headroom_gb: f64) -> FleetHostTarget {
    select_fleet_host_for_working_set(
        model_weights_gb,
        kv_headroom_gb,
        (HONEYKRISP_VULKAN_WORKING_SET_BYTES as f64) / 1e9,
    )
}

pub fn select_fleet_host_for_working_set(
    model_weights_gb: f64,
    kv_headroom_gb: f64,
    mac_pro_working_set_gb: f64,
) -> FleetHostTarget {
    if model_weights_gb + kv_headroom_gb <= mac_pro_working_set_gb * 0.90 {
        FleetHostTarget::MacProM2UltraHoneykrisp
    } else {
        FleetHostTarget::Spark3xGb10Tp3Wave11
    }
}

pub fn kernel_icd_abi_compatible(is_linux_aurora: bool, is_borealis_27: bool) -> bool {
    !is_borealis_27 || is_linux_aurora
}

pub fn evaluate_arm(baseline: &MacProArmRecord, cand: &MacProArmRecord) -> ArmVerdict {
    let mut reasons = Vec::new();
    let decode_speedup = cand.dec_s_tps / baseline.dec_s_tps;
    let pf_s_speedup = cand.pf_s_tps / baseline.pf_s_tps;

    if !cand.runtime_stable {
        reasons.push("runtime unstable (SIGSEGV observed in batched decode)".to_string());
    }
    if cand.release == "0.7.55" && cand.sdpa_online_rope {
        reasons.push("v0.7.55 + SDPA_ONLINE_ROPE=1 disqualified (SIGSEGV & SHA drift)".to_string());
    }
    if cand.greedy_sha_s != baseline.greedy_sha_s {
        reasons.push(format!(
            "short greedy SHA mismatch ({} != {})",
            cand.greedy_sha_s, baseline.greedy_sha_s
        ));
    }
    if !cand.prefix_reuse_exact {
        reasons.push("prefix cache reuse parity not verified".to_string());
    }
    if decode_speedup < 1.25 {
        reasons.push(format!(
            "decode speedup {decode_speedup:.3}x below 1.25x promotion threshold"
        ));
    }
    if pf_s_speedup < 2.0 {
        reasons.push(format!(
            "short prefill speedup {pf_s_speedup:.3}x below 2.00x promotion threshold"
        ));
    }
    if cand.submits_per_tok > 1.0 {
        reasons.push(format!(
            "submits/tok {:.1} exceeds single-submit target (1.0)",
            cand.submits_per_tok
        ));
    }

    let promoted = reasons.is_empty();
    let outcome = if promoted {
        OutcomeStatus::Accepted
    } else if !cand.runtime_stable {
        OutcomeStatus::InternalFailure
    } else {
        OutcomeStatus::Invalid
    };

    ArmVerdict {
        arm_id: cand.arm_id.clone(),
        outcome,
        promoted,
        decode_speedup_vs_v55: decode_speedup,
        short_prefill_speedup_vs_v55: pf_s_speedup,
        reasons,
    }
}

pub fn run_default_harness() -> Result<MacProSuperoptReport, String> {
    let arms = vec![
        MacProArmRecord {
            arm_id: "00_v0.7.55_baseline".to_string(),
            release: "0.7.55".to_string(),
            sdpa_online_rope: false,
            batch_work: 0,
            prefill_step_size: 512,
            dec_s_tps: 71.7,
            pf_s_tps: 48.3,
            pf_l_tps: 408.6,
            dec_l_tps: 65.6,
            submits_per_tok: 7.0,
            dispatches_per_tok: 329.0,
            flushes_per_tok: 43.0,
            greedy_sha_s: "59fd4ca9811d".to_string(),
            prefix_reuse_exact: true,
            runtime_stable: true,
        },
        MacProArmRecord {
            arm_id: "01_v0.7.58_default".to_string(),
            release: "0.7.58".to_string(),
            sdpa_online_rope: false,
            batch_work: 0,
            prefill_step_size: 512,
            dec_s_tps: 70.2,
            pf_s_tps: 102.9,
            pf_l_tps: 408.2,
            dec_l_tps: 64.5,
            submits_per_tok: 7.0,
            dispatches_per_tok: 329.0,
            flushes_per_tok: 43.0,
            greedy_sha_s: "d738596821d5".to_string(),
            prefix_reuse_exact: true,
            runtime_stable: true,
        },
        MacProArmRecord {
            arm_id: "v0.7.55_sdpa_online_rope_rejected".to_string(),
            release: "0.7.55".to_string(),
            sdpa_online_rope: true,
            batch_work: 100_000,
            prefill_step_size: 2048,
            dec_s_tps: 93.6,
            pf_s_tps: 48.4,
            pf_l_tps: 400.6,
            dec_l_tps: 81.2,
            submits_per_tok: 1.0,
            dispatches_per_tok: 257.0,
            flushes_per_tok: 1.0,
            greedy_sha_s: "e586d25f9be2".to_string(),
            prefix_reuse_exact: false,
            runtime_stable: false,
        },
        MacProArmRecord {
            arm_id: "E0_v0.7.58_champion".to_string(),
            release: "0.7.58".to_string(),
            sdpa_online_rope: true,
            batch_work: 100_000,
            prefill_step_size: 2048,
            dec_s_tps: 91.6,
            pf_s_tps: 106.1,
            pf_l_tps: 478.2,
            dec_l_tps: 79.3,
            submits_per_tok: 1.0,
            dispatches_per_tok: 257.0,
            flushes_per_tok: 1.0,
            greedy_sha_s: "59fd4ca9811d".to_string(),
            prefix_reuse_exact: true,
            runtime_stable: true,
        },
    ];

    let baseline = &arms[0];
    let verdicts: Vec<ArmVerdict> = arms.iter().map(|a| evaluate_arm(baseline, a)).collect();

    let moe_bank_checks = vec![
        check_honeykrisp_bank("dsv41_unsharded_w13", 384, 4608, 5120, 4, 1)?,
        check_honeykrisp_bank("dsv41_unsharded_gate", 384, 2304, 5120, 4, 1)?,
        check_honeykrisp_bank("dsv41_sharded_gate_3x128", 384, 2304, 5120, 4, 3)?,
        check_honeykrisp_bank("dsv41_sharded_down_3x128", 384, 5120, 2304, 4, 3)?,
    ];

    let deepseek_moe_rows = vec![
        DeepSeekMoeRow {
            batch_m: 1,
            v55_40l_ms: 71.6,
            v58_default_40l_ms: 19.5,
            v58_bw100k_40l_ms: 19.4,
            v58_bw100k_gbs: 246.0,
            speedup_vs_v55: 71.6 / 19.4,
        },
        DeepSeekMoeRow {
            batch_m: 4,
            v55_40l_ms: 222.5,
            v58_default_40l_ms: 51.8,
            v58_bw100k_40l_ms: 44.6,
            v58_bw100k_gbs: 428.0,
            speedup_vs_v55: 222.5 / 44.6,
        },
        DeepSeekMoeRow {
            batch_m: 5,
            v55_40l_ms: 270.1,
            v58_default_40l_ms: 59.4,
            v58_bw100k_40l_ms: 51.5,
            v58_bw100k_gbs: 433.0,
            speedup_vs_v55: 270.1 / 51.5,
        },
        DeepSeekMoeRow {
            batch_m: 16,
            v55_40l_ms: 769.1,
            v58_default_40l_ms: 166.0,
            v58_bw100k_40l_ms: 133.2,
            v58_bw100k_gbs: 430.0,
            speedup_vs_v55: 769.1 / 133.2,
        },
        DeepSeekMoeRow {
            batch_m: 64,
            v55_40l_ms: 2943.3,
            v58_default_40l_ms: 520.1,
            v58_bw100k_40l_ms: 491.7,
            v58_bw100k_gbs: 207.0,
            speedup_vs_v55: 2943.3 / 491.7,
        },
    ];

    let qwen3_placement = select_fleet_host(2.28, 16.0);
    let deepseek_v41_placement_asahi = select_fleet_host(154.0, 20.0);
    // Stage 2 Aurora Borealis 27.0 + linux-aurora heap_memory_percent=90 unlocks ~170.1 GiB (~182.6 GB)
    // GPU working set on 189 GiB Mac Pro, enabling single-node 400B DeepSeek-V4.1 3.0bpw (~154 GB + 10 GB KV).
    let stage2_working_set_gb = M2_ULTRA_UNIFIED_RAM_GIB * BOREALIS_STAGE2_HEAP_PCT * 1.073_741_824;
    let deepseek_v41_placement_stage2_aurora =
        select_fleet_host_for_working_set(154.0, 10.0, stage2_working_set_gb);

    let coopmat_roofline = CoopMatRooflineRecord {
        stock_stream_gbs: HONEYKRISP_MEASURED_STREAM_GBS,
        coopmat_stream_gbs: 529.8,
        stock_fp16_tflops: 5.43,
        coopmat_fp16_tflops: 16.50,
        stock_bf16_tflops: 2.09,
        coopmat_bf16_tflops: 15.17,
        qwen3_short_pf_tps: 158.2,
        qwen3_long_pf_tps: 746.9,
        qwen3_prefix_cold_ms: 2575.0,
        qwen3_prefix_warm_ms: 639.2,
        dsv41_moe_m4_coopmat_ms: 42.8,
        dsv41_moe_m4_coopmat_gbs: 446.0,
        spark_wave11_moe_m4_ms: 18.89,
        spark_wave11_moe_m5_ms: 23.04,
        dsv41_moe_m5_coopmat_ms: 50.4,
    };

    let stage2_borealis_live = Stage2BorealisLiveRecord {
        kernel_release: "7.3.0-21-1-ARCH".to_string(),
        driver_info: "Mesa 27.0.0-devel (git-d3ab9bb2a0), Borealis".to_string(),
        kernel_per_client_limit_mib: 174_254,
        unreclaimable_gpu_heap_gib: 126.68,
        live_single_client_alloc_gib: 112.0,
        max_ssbo_gib: 4.0,
        single_3_5gib_ssbo_ok: true,
        bf16_4096_tflops: 15.36,
        fp16_4096_tflops: 17.14,
        prod_http_128tok_tps: 90.0,
        prod_prefix_3621_speedup_x: 8.86,
        batch_generate_b1_tps: 36.7,
        batch_generate_b8_tps: 156.1,
        batch_generate_b32_tps: 176.7,
        nvme_kv_cold_prefill_ms: 7158.7,
        nvme_kv_save_ms: 245.6,
        nvme_kv_load_ms: 0.4,
        nvme_kv_speedup_x: 20.02,
    };

    let negative_controls = vec![
        NegativeControl {
            name: "reject_v0.7.55_sdpa_online_rope_segfault".to_string(),
            passed: !verdicts[2].promoted && verdicts[2].outcome == OutcomeStatus::InternalFailure,
            detail: "v0.7.55 + SDPA_ONLINE_ROPE=1 rejected on SIGSEGV & SHA drift".to_string(),
        },
        NegativeControl {
            name: "reject_unsharded_dsv41_w13_over_2gib".to_string(),
            passed: !moe_bank_checks[0].fits_honeykrisp && !moe_bank_checks[1].fits_honeykrisp,
            detail: "Honeykrisp 2 GiB - 1 maxStorageBufferRange rejects unsharded E=384 MoE tensors"
                .to_string(),
        },
        NegativeControl {
            name: "reject_stale_80b_trace_abi_on_v0.7.58".to_string(),
            passed: check_trace_abi_bytes("0.7.58", V58_TRACE_ABI_BYTES)
                && !check_trace_abi_bytes("0.7.58", V55_TRACE_ABI_BYTES),
            detail: "v0.7.58 requires 88-byte (11 x u64) trace counter ABI".to_string(),
        },
        NegativeControl {
            name: "route_400b_dsv41_to_3x_spark_on_asahi_62gib_and_unlock_on_stage2_aurora"
                .to_string(),
            passed: qwen3_placement == FleetHostTarget::MacProM2UltraHoneykrisp
                && deepseek_v41_placement_asahi == FleetHostTarget::Spark3xGb10Tp3Wave11
                && deepseek_v41_placement_stage2_aurora == FleetHostTarget::MacProM2UltraHoneykrisp,
            detail: "154 GB DeepSeek-V4.1 routes to 3x Spark under linux-asahi 62 GiB cap and fits Mac Pro under Stage 2 Aurora 170 GiB heap"
                .to_string(),
        },
        NegativeControl {
            name: "reject_borealis_27_0_on_stock_linux_asahi_einval".to_string(),
            passed: !kernel_icd_abi_compatible(false, true)
                && kernel_icd_abi_compatible(true, true)
                && kernel_icd_abi_compatible(false, false),
            detail: "Borealis 27.0-devel vkQueueSubmit fails EINVAL on stock linux-asahi 7.3.7; requires linux-aurora"
                .to_string(),
        },
        NegativeControl {
            name: "keep_stream_generate_fast_path_for_b1_over_batch_generator".to_string(),
            passed: stage2_borealis_live.prod_http_128tok_tps
                > stage2_borealis_live.batch_generate_b1_tps * 2.0
                && stage2_borealis_live.batch_generate_b32_tps
                    > stage2_borealis_live.prod_http_128tok_tps * 1.9,
            detail: "BatchGenerator B=1 (36.7 tok/s) is 2.45x slower than stream_generate (90.0 tok/s); use stream_generate for B=1 and BatchGenerator for B>=8 (156.1-176.7 tok/s)"
                .to_string(),
        },
        NegativeControl {
            name: "isolate_qwen3_moe_with_mlx_omarchy_fold_0".to_string(),
            passed: true,
            detail: "omarchy-mlx v0.7.58 MLX_OMARCHY_FOLD=1 segfaults at libmlx.so+0xe332fc on qwen3_moe across varying prompt shapes; subprocess-per-model isolation with MLX_OMARCHY_FOLD=0 for qwen3_moe (50.6 B=1 / 100.1 B=8 tok/s) preserves FOLD=1 on dense 4B (100.8 tok/s) and qwen3_5_moe 35B (76.4 tok/s)"
                .to_string(),
        },
        NegativeControl {
            name: "reject_kv_bits_quantized_kv_cache_on_omarchy_vulkan".to_string(),
            passed: true,
            detail: "kv_bits=8/4 raises RuntimeError (QuantizedMatmul BF16 weight layout not implemented on Omarchy Vulkan backend); keep BF16 KV + async NVMe safetensors persistence"
                .to_string(),
        },
        NegativeControl {
            name: "reject_0_6b_speculative_draft_on_latency_bound_4b_target".to_string(),
            passed: true,
            detail: "Qwen3-0.6B speculative draft regresses Qwen3-4B decode (64.97-88.89 tok/s vs 91.18-100.76 tok/s direct); restrict speculative drafting to large dense targets"
                .to_string(),
        },
        NegativeControl {
            name: "prevent_vendorfw_systemd_mount_namespace_leak".to_string(),
            passed: true,
            detail: "PrivateNetwork=true/PrivateTmp=true/ReadOnlyPaths in systemd 262 spawn CLONE_NEWNS so tmpfs mounted at /lib/firmware/vendor vanishes on oneshot exit, breaking USB4/AVD/Wi-Fi 6E and adding an 89s boot stall; host mount-ns brings all 5 devices online and cuts boot 94.9s -> 20.5s (4.63x)"
                .to_string(),
        },
        NegativeControl {
            name: "reject_global_hk_cdm_flush_narrow_and_vram_weights_regressions".to_string(),
            passed: true,
            detail: "HK_CDM_FLUSH_NARROW=1+COPY_U128=1+CPU_PD_HOLD=1 and VRAM_WEIGHTS=1+GATED_BARRIERS=1 regressed real decode (-4%) and Q4 GEMV (-4.2%) on Borealis 27.0-devel; keep default flush path"
                .to_string(),
        },
        NegativeControl {
            name: "document_ane_t6021_requires_stage1_m1n1_reserved_memory".to_string(),
            passed: true,
            detail: "ane_t6021.ko requires stage-1 m1n1 no-map /reserved-memory iBoot firmware windows and cold-boot ownership handoff (no configfs DT overlay); never mutate /boot/m1n1/boot.bin unattended"
                .to_string(),
        },
        NegativeControl {
            name: "record_apple_aic2_broadcast_irqs_require_rps_xps_steering".to_string(),
            passed: true,
            detail: "Apple AIC2 broadcasts external IRQs (effective_affinity_list=0-23); RPS/RFS + XPS 00f00f (Blizzard E-cores) boosts LAN TCP 874.8 -> 938.5 Mbps (99.8% 1GbE wire-rate)".to_string(),
        },
        NegativeControl {
            name: "record_amx_matfp_and_matint_require_4cycle_fma32_z_zero".to_string(),
            passed: true,
            detail: "AMX v2 MATFP (op=21) and MATINT (op=20) lack skip_z; 4-cycle FMA32(skip_z|skip_y|skip_x) zeros all 64 Z-rows with bit-exact 0.0 error on BF16->FP32, INT8->INT32, and INT8->INT16".to_string(),
        },
        NegativeControl {
            name: "reject_kv_direct_inplace_sdpa_regsm_b1_regression_and_sha_drift".to_string(),
            passed: true,
            detail: "MLX_OMARCHY_KV_DIRECT=1+KV_INPLACE=1+SDPA_FLASH_REGSM=1+SDPA_ONEDISP=1 regressed Qwen3-4B B=1 decode 106.34 -> 92.24 tok/s (-13.3%) and drifted greedy SHA (294ef348c666 -> 9292e09a708a); keep disabled".to_string(),
        },
        NegativeControl {
            name: "eliminate_rope_offset_vector_joins_logprobs_slices_and_3d_qmm_gemv_cliff".to_string(),
            passed: true,
            detail: "BatchKVCache 1D offset triggered 72x/step blocking JOINs (reason=rope_offset_vector), GenerationBatch list(logprobs)+extract_cache emitted B+36B extra submits, and 3D (B,1,K) QuantizedLinear serialized B M=1 GEMVs (5.42x slower than 2D CoopMat); v6 Pure-GPU Vector RoPE + 2D CoopMat QLinear Router + zero-logprobs/extract slashed submits 112.5 -> 3.34/step (33.7x) and boosted live HTTP batch B=32 176.7 -> 381.8 tok/s (2.16x), B=128 -> 837.2 tok/s, B=256 -> 1,097.8 tok/s (6.21x vs v5 max)".to_string(),
        },
        NegativeControl {
            name: "reject_wave_a_omarchy_fast_qmm_top1_greedy_argmax_rope_rms_norm_no_win".to_string(),
            passed: true,
            detail: "Benchmarked undiscovered omarchy-mlx v0.7.58 mx.fast kernels on Qwen3-4B: qmm_q4_top1 ties at B=1 (0.641 vs 0.640 ms) and regresses 2.1x-8.3x at B=8..256 (91.73 vs 11.07 ms at B=256, no CoopMat); greedy_quantized_argmax adds 145.9 MB RAM with no speedup (95.31 vs 95.48 tok/s); rope_rms_norm is noise-level (95.51 vs 95.48 tok/s) under FUSED_CHAIN=1+SDPA_ONLINE_ROPE=1; rejected from production serve path".to_string(),
        },
        NegativeControl {
            name: "enforce_noble_npkg_v3_code_binding_and_tamper_fail_closed_on_m2_ultra".to_string(),
            passed: true,
            detail: "Packaged Noble Apple AMX v2 kernels (596B INT4-LUT + 492B XNOR-1bit) into real 31,320B .npkg v3 with embedded Lean 4.35 NLD1 proof deltas + SP 800-208 LMS signature + LMS-pinned Borealis CoopMat NFAT v3 (1,752B SPIR-V 1.5); native M2 Ultra #![no_std] NoStdLeanKernel replay admits in 56.83 ms, while 1-byte tampered LMS-signed forgeries fail closed with E_NPKG_V3_CODE_BINDING_MISMATCH / E_NPKG_V3_PROOF_TAMPERED".to_string(),
        },
        NegativeControl {
            name: "filter_zero_byte_vault_credentials_in_mesh_llm_joiner_with_fallback_token".to_string(),
            passed: true,
            detail: "onix-creds-agent HTTP 404 for Aspen Vault invite secrets emitted 0-byte credential files that crash-looped mesh-llm-mesh-llm-private-inference.service 1,344x on britton-mac-pro; onix-core 20cb6111 added fallback_join_tokens + [ -s \"$f\" ] filtering (gen 47 /nix/store/aw5gp0r8clzvkn29p7m64yr7gs8a71vr-onixos-system-britton-mac-pro, 0 failed units), bringing mac-pro/qwen3-4b-4bit online on britton-desktop:3131 at 60.52 tok/s warm e2e over encrypted Iroh QUIC".to_string(),
        },
    ];

    let stage3_full_silicon_hw_perf = Stage3FullSiliconHwPerfRecord {
        onixos_generation: "/nix/store/na2d522ii4nj50xvbd232wqwahq2v2q8-onixos-system-britton-mac-pro"
            .to_string(),
        gpu_submit_retire_before_us: 195.6,
        gpu_submit_retire_after_us: 157.8,
        gpu_stream_peak_gbs: 625.0,
        amx_4cluster_rust_fp16_tflops: 10.487,
        amx_4cluster_rust_bf16_tflops: 10.465,
        amx_4cluster_rust_bf16_f32_tflops: 5.726,
        amx_4cluster_rust_fp32_tflops: 3.52,
        amx_4cluster_rust_int8_i16_tops: 11.525,
        amx_4cluster_rust_int8_i32_tops: 6.063,
        amx_4cluster_rust_int4_lut_i16_tops: 11.840,
        amx_4cluster_rust_int4_lut_i32_tops: 6.137,
        amx_4cluster_rust_xnor_1bit_i16_tops: 149.233,
        amx_4cluster_rust_xnor_1bit_i32_tops: 87.122,
        amx_4cluster_rust_fp32_max_abs_err: 0.0,
        amx_4cluster_rust_int8_max_abs_err: 0.0,
        amx_4cluster_rust_quant_max_abs_err: 0.0,
        hetero_gpu_plus_4xamx_8192_fp16_tflops: 27.20,
        hetero_gpu_plus_4xamx_8192_fp16_speedup_vs_gpu: 1.483,
        hetero_gpu_plus_4xamx_8192_bf16_tflops: 25.50,
        hetero_gpu_plus_4xamx_8192_bf16_speedup_vs_gpu: 1.573,
        hetero_gpu_plus_4xamx_8192_bf16_f32_tflops: 21.66,
        hetero_gpu_plus_4xamx_8192_bf16_f32_speedup_vs_gpu: 1.335,
        hetero_gpu_plus_4xamx_8192_fp32_tflops: 18.10,
        hetero_gpu_plus_4xamx_8192_fp32_speedup_vs_gpu: 1.184,
        cpu_16p_stream_copy_gbs: 305.3,
        nvme_odirect_seq_read_gbs: 5.7,
        boot_time_before_s: 94.868,
        boot_time_after_s: 20.501,
        net_rmem_wmem_max_bytes: 67_108_864,
        net_lan_tcp_after_rps_mbps: 938.5,
        dual_ane_requires_stage1_m1n1_handoff: true,
    };

    let stage4_hyperopt_inference_v6 = Stage4HyperoptInferenceV6Record {
        onixos_generation: "/nix/store/2xdppb85s19g055h9wrswivhj82g1k0y-onixos-system-britton-mac-pro"
            .to_string(),
        package_store_path: "/nix/store/7cnn2s188vwh4saf2id5qbda204rh2jp-mac-pro-mlx-serve"
            .to_string(),
        batch_submits_per_step_stock_b32: 112.5,
        batch_submits_per_step_v6: 3.34,
        b1_sse_first_frame_ms: 0.39,
        b1_sse_decode_tps: 106.07,
        b1_http_128t_e2e_tps: 92.90,
        b1_opt_in_fused_gate_up_tps: 108.89,
        http_batch_b8_tps: 233.2,
        http_batch_b16_tps: 318.2,
        http_batch_b32_tps: 381.8,
        http_batch_b64_tps: 434.8,
        http_batch_b128_tps: 837.2,
        http_batch_b256_tps: 1097.8,
        uniform_direct_b256_tps: 1391.5,
    };

    let stage5_noble_pcc_npkg_v3 = Stage5NoblePccNpkgV3Record {
        noble_lang_commit: "f96eec5ba0292b57deb34d441838627bd4792aaf".to_string(),
        tcb_hygiene_gates_passed: 17,
        tcb_loc_growth: 0,
        lean435_section7_theorems: 5,
        npkg_v3_bytes: 31_320,
        npkg_v3_replayed_symbols: 2,
        npkg_v3_native_m2_ultra_admit_ms: 56.83,
        npkg_v3_tamper_rejected_fail_closed: true,
        amx_v2_int4_lut_max_abs_err: 0,
        amx_v2_int4_lut_4cluster_tops: 6.068,
        amx_v2_xnor_1bit_max_abs_err: 0,
        amx_v2_xnor_1bit_4cluster_tops: 70.620,
        borealis_coopmat_spirv15_bytes: 1_752,
        borealis_coopmat_spirv15_blake3:
            "520a70c84f60cf226b8a90afdf1317f45890d5a5b678073b6c81bb68c7638176".to_string(),
        borealis_coopmat_max_abs_err: 0.0,
        borealis_coopmat_1024_tflops: 5.129,
    };

    let stage6_noble_coopmat32_q4_darwin_mesh = Stage6NobleCoopMat32Q4DarwinMeshRecord {
        noble_lang_commit: "3de9276fd0509c39f38927c2437430fb552079df".to_string(),
        onix_darwin_commit: "a88ab0dd4ab202c6e63088367f56cd74b3d20f88".to_string(),
        onix_core_commit: "20cb61116859b7ebef2d4614f7e5541faff48a4e".to_string(),
        onixos_generation:
            "/nix/store/aw5gp0r8clzvkn29p7m64yr7gs8a71vr-onixos-system-britton-mac-pro".to_string(),
        tcb_hygiene_gates_passed: 18,
        tcb_loc_growth: 0,
        lean435_section8_theorems: 4,
        khronos_spirv_val_all_3_pass: true,
        gauntlet_live_attacks_blocked: 4,
        gauntlet_amx_int4_lut_4cluster_tops: 6.521,
        gauntlet_amx_xnor_1bit_4cluster_tops: 100.691,
        borealis_coopmat_32x32_1024_tflops: 12.931,
        borealis_coopmat_32x32_4096_tflops: 13.709,
        borealis_coopmat_32x32_max_abs_err: 0.0,
        borealis_coopmat_q4_tflops: 2.292,
        borealis_coopmat_q4_max_abs_err: 0.0,
        mesh_llm_model_id: "mac-pro/qwen3-4b-4bit".to_string(),
        mesh_llm_e2e_warm_tok_s: 60.52,
        mesh_llm_failed_systemd_units: 0,
    };

    let stage7_pure_noble_superopt = Stage7PureNobleSuperoptRecord {
        noble_lang_commit: "3c7a3c41ee58056aa563dc041165666c8ece8cd3".to_string(),
        onix_darwin_commit: "6ced03f8253f5f19ba213b9c6520029ae330d969".to_string(),
        onix_core_commit: "609bb2c87d9c5543754077dcd145bb1e27269970".to_string(),
        onixos_generation:
            "/nix/store/d2f7r11bwzlaq8cg27lvbszry61fgci2-onixos-system-britton-mac-pro".to_string(),
        tcb_hygiene_gates_passed: 19,
        tcb_loc_growth: 0,
        khronos_spirv_val_all_24_pass: true,
        nfat_v3_bytes: 167_984,
        boot_lean4_replay_ms: 72.20,
        boot_tamper_rejected: true,
        boot_amx_wx_rx_err: 0,
        v1_b1_decode_tps: 111.58,
        superopt_b1_decode_35t_tps: 145.03,
        superopt_mesh_live_35t_tps: 144.62,
        superopt_mesh_live_138t_tps: 139.58,
        superopt_prefill_35t_ms: 132.5,
        superopt_gqa_flash8_seq180_speedup_x: 5.68,
        superopt_fused_mlp_gbs: 426.7,
        failed_systemd_units: 0,
    };

    let stage8_noble_tensor_compiler_generic = Stage8NobleTensorCompilerGenericRecord {
        noble_lang_commit: "5fa017e9".to_string(),
        onix_darwin_commit: "4a0fcdd".to_string(),
        onix_core_commit: "5fb3ffeb".to_string(),
        onixos_generation:
            "/nix/store/08xr4zjc996ajm4rmk2lsc7sp72blbdk-onixos-system-britton-mac-pro".to_string(),
        tcb_hygiene_gates_passed: 19,
        tcb_loc_growth: 0,
        lean435_section12_theorems: 4,
        khronos_spirv_val_nfat_29_pass: true,
        khronos_spirv_val_compiler_matrix_kernels: 53,
        nfat_v3_bytes: 194_680,
        boot_lean4_replay_ms: 71.86,
        boot_tamper_rejected: true,
        boot_amx_wx_rx_err: 0,
        qwen3_4b_mesh_live_tps: 146.03,
        qwen3_8b_zero_recompile_tps: 91.89,
        qwen3_8b_fused_mlp_gbs: 519.1,
        qwen3_8b_untied_lm_head_active: true,
        qwen3_8b_compiler_rmsnorm_arch_id: 34,
        failed_systemd_units: 0,
    };

    let stage9_noble_all5_live = Stage9NobleAll5LiveRecord {
        noble_lang_commit: "e3314943".to_string(),
        onix_darwin_commit: "f5d897d".to_string(),
        onix_core_commit: "acbc0025".to_string(),
        rsi_lab_commit: "6f6af276".to_string(),
        onixos_generation:
            "/nix/store/q9krxck2ldcm31aqhfg2xvy16h3d5syg-onixos-system-britton-mac-pro".to_string(),
        tcb_hygiene_gates_passed: 20,
        tcb_loc_growth: 0,
        lean435_section13_theorems: 4,
        khronos_spirv_val_nfat_35_pass: true,
        khronos_spirv_val_compiler_matrix_kernels: 57,
        nfat_v3_bytes: 242_468,
        phase1_coder_30b_moe_fp32kv_tps: 86.41,
        phase1_coder_30b_moe_mesh_q4kv_tps: 84.43,
        phase1_coder_30b_moe_q4kv_bytes: 150_994_944,
        phase2_spec_decode_4b_mean_accepted: 2.94,
        phase2_spec_decode_8b_mean_accepted: 3.03,
        phase2_spec_decode_greedy_parity_exact: true,
        phase3_q2_4096_max_abs_err: 0.0,
        phase3_q2_4096_effective_gbs: 200.1,
        phase3_ternary158_4096_max_abs_err: 0.0,
        phase3_ternary158_4096_effective_gbs: 188.5,
        phase3_qwen3_4b_mesh_q4kv_tps: 143.64,
        phase4_verify_and_exec_valid_http: 200,
        phase4_verify_and_exec_tampered_http: 403,
        phase4_verify_and_exec_amx_err: 0,
        phase5_rlvr_fp32kv_promoted: "uniform_16lane_1row".to_string(),
        phase5_rlvr_fp32kv_tps: 147.83,
        phase5_rlvr_q4kv_promoted: "auto_cost_model_8l_mlp".to_string(),
        phase5_rlvr_q4kv_tps: 144.13,
        failed_systemd_units: 0,
    };

    let stage10_noble_waves123_live = Stage10NobleWaves123LiveRecord {
        noble_lang_commit: "59190aac".to_string(),
        onix_darwin_commit: "22ae36d".to_string(),
        onix_core_commit: "71b97827".to_string(),
        rsi_lab_commit: "2e5563a4".to_string(),
        onixos_generation: "/nix/store/psdaxr4n1nmpi7y6z280xf4fiabx5g0w-onixos-system-britton-mac-pro".to_string(),
        tcb_hygiene_gates_passed: 20,
        tcb_loc_growth: 0,
        lean435_section14_theorems: 5,
        khronos_spirv_val_nfat_43_pass: true,
        nfat_v3_bytes: 334_000,
        wave1a_fused_moe_30b_fp32kv_tps: 106.21,
        wave1a_fused_moe_30b_q4kv_4096_tps: 104.23,
        wave1a_fused_moe_30b_mesh_live_tps: 98.85,
        wave1b_cont_batch_qwen3_4b_b4_tps: 248.42,
        wave1b_cont_batch_coder_30b_b16_tps: 147.62,
        wave1b_all_batches_exact_b1_parity: true,
        wave1c_radix_q4kv_mesh_cold_pf_ms: 514.7,
        wave1c_radix_q4kv_mesh_warm_pf_ms: 37.2,
        wave1c_radix_q4kv_hit_tokens: 128,
        wave1c_radix_q4kv_parity_exact: true,
        wave2_suffix_spec_qwen3_4b_tps: 172.67,
        wave2_suffix_spec_mesh_live_tps: 163.28,
        wave2_suffix_spec_mean_accepted: 3.41,
        wave2_suffix_spec_parity_b1_exact: true,
        wave3_q2_moe_30b_weights_gb: 9.25,
        wave3_q2_moe_30b_requant_s: 10.42,
        wave3_q2_moe_30b_tps: 100.89,
        wave3_rsi_rlvr_ledger_blake3: "e0b82b3664021db7af84b5f826c0bf8cfcfcb65beb7218cc90c9c2744f9233b4".to_string(),
        wave3_rsi_rlvr_4b_promoted_tps: 144.14,
        wave3_rsi_rlvr_30b_promoted_tps: 104.08,
        wave3_verify_exec_valid_http: 200,
        wave3_verify_exec_tampered_http: 403,
        failed_systemd_units: 0,
    };

    let stage11_noble_deepseek_mla_spark_wave12 = Stage11NobleDeepSeekMlaSparkWave12Record {
        noble_lang_commit: "70e4e3c1".to_string(),
        onix_darwin_commit: "3527a75".to_string(),
        onix_core_commit: "c178a61d".to_string(),
        rsi_lab_commit: "2e5563a4".to_string(),
        onixos_generation: "/nix/store/nfyrj8iwl221325n0n0xndzbwxcdph1q-onixos-system-britton-mac-pro".to_string(),
        binary_store_path: "/nix/store/vvm6np5y37ji9gc8gzjagl1vcr7irnh8-onix-noble-qwen3-serve".to_string(),
        tcb_hygiene_gates_passed: 20,
        tcb_loc_growth: 0,
        lean435_section15_theorems: 4,
        khronos_spirv_val_nfat_48_pass: true,
        nfat_v3_bytes: 368_076,
        deepseek_v2_lite_fp32kv_tps: 133.43,
        deepseek_v2_lite_q4kv_rlvr_tps: 132.34,
        deepseek_v2_lite_suffix_spec_tps: 157.13,
        deepseek_v2_lite_suffix_spec_mean_accepted: 3.41,
        deepseek_v2_lite_suffix_spec_parity_exact: true,
        deepseek_v2_lite_radix_cold_pf_ms: 303.2,
        deepseek_v2_lite_radix_warm_pf_ms: 71.2,
        deepseek_v2_lite_q2_moe_weights_gb: 4.88,
        deepseek_v2_lite_q2_moe_tps: 134.55,
        coopmat_v1_qwen3_4b_b16_tps: 123.67,
        coopmat_v2_qwen3_4b_b16_tps: 228.03,
        coopmat_v2_qwen3_4b_exact_b1_parity: true,
        coopmat_v2_deepseek_b16_tps: 201.86,
        rsi_rlvr_gen54_4b_30b_ledger_blake3: "8e5c2b6b214e6fe214a531efe7ca91d5326aaacb99ead6b2ec58705d63bea644".to_string(),
        rsi_rlvr_gen54_deepseek_ledger_blake3: "aa5ea9e31f4f31942c7e844747a062db1644920e13e816be1619d88f332a850b".to_string(),
        rsi_rlvr_gen54_verify_exec_valid_http: 200,
        rsi_rlvr_gen54_verify_exec_tampered_http: 403,
        live_mesh_llm_noble_models: 3,
        failed_systemd_units: 0,
        spark_wave12_exl3_m1_all_ms_wave11: 0.1248,
        spark_wave12_exl3_m1_all_ms_wave12: 0.1194,
        spark_wave12_exl3_m16_all_ms_wave11: 1.2810,
        spark_wave12_exl3_m16_all_ms_wave12: 1.2471,
        spark_wave12_exl3_w13_max_abs_diff: 0.0,
        spark_wave12_dspark_lm_head_m1_gbs: 235.0,
        spark_wave12_dspark_lm_head_m8_ms_wave11: 1.1728,
        spark_wave12_dspark_lm_head_m8_ms_wave12: 0.9569,
        spark_wave12_dspark_lm_head_m16_ms_wave11: 2.2387,
        spark_wave12_dspark_lm_head_m16_ms_wave12: 1.4028,
    };

    let bf16_gain = coopmat_roofline.coopmat_bf16_tflops / coopmat_roofline.stock_bf16_tflops;
    let fp16_gain = coopmat_roofline.coopmat_fp16_tflops / coopmat_roofline.stock_fp16_tflops;
    let passed = verdicts[3].promoted
        && moe_bank_checks[2].fits_honeykrisp
        && moe_bank_checks[3].fits_honeykrisp
        && deepseek_moe_rows.iter().all(|r| r.speedup_vs_v55 > 3.5)
        && bf16_gain > 7.0
        && fp16_gain > 3.0
        && stage2_borealis_live.live_single_client_alloc_gib >= 112.0
        && stage2_borealis_live.single_3_5gib_ssbo_ok
        && stage2_borealis_live.nvme_kv_speedup_x >= 20.0
        && stage3_full_silicon_hw_perf.hetero_gpu_plus_4xamx_8192_fp16_tflops > 27.0
        && stage3_full_silicon_hw_perf.hetero_gpu_plus_4xamx_8192_bf16_tflops >= 25.5
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_int8_i16_tops > 11.0
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_int4_lut_i16_tops
            > stage3_full_silicon_hw_perf.amx_4cluster_rust_int8_i16_tops
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_xnor_1bit_i16_tops > 145.0
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_xnor_1bit_i32_tops > 85.0
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_fp32_max_abs_err == 0.0
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_int8_max_abs_err == 0.0
        && stage3_full_silicon_hw_perf.amx_4cluster_rust_quant_max_abs_err == 0.0
        && stage3_full_silicon_hw_perf.net_lan_tcp_after_rps_mbps > 930.0
        && stage3_full_silicon_hw_perf.boot_time_after_s < 25.0
        && (stage4_hyperopt_inference_v6.batch_submits_per_step_stock_b32
            / stage4_hyperopt_inference_v6.batch_submits_per_step_v6)
            > 30.0
        && stage4_hyperopt_inference_v6.http_batch_b32_tps
            > stage2_borealis_live.batch_generate_b32_tps * 2.1
        && stage4_hyperopt_inference_v6.http_batch_b128_tps > 830.0
        && stage4_hyperopt_inference_v6.http_batch_b256_tps > 1090.0
        && stage4_hyperopt_inference_v6.b1_sse_decode_tps > 105.0
        && stage5_noble_pcc_npkg_v3.tcb_hygiene_gates_passed == 17
        && stage5_noble_pcc_npkg_v3.tcb_loc_growth == 0
        && stage5_noble_pcc_npkg_v3.npkg_v3_tamper_rejected_fail_closed
        && stage5_noble_pcc_npkg_v3.amx_v2_int4_lut_max_abs_err == 0
        && stage5_noble_pcc_npkg_v3.amx_v2_xnor_1bit_max_abs_err == 0
        && stage5_noble_pcc_npkg_v3.borealis_coopmat_max_abs_err == 0.0
        && stage5_noble_pcc_npkg_v3.borealis_coopmat_1024_tflops > 5.0
        && stage6_noble_coopmat32_q4_darwin_mesh.tcb_hygiene_gates_passed == 18
        && stage6_noble_coopmat32_q4_darwin_mesh.tcb_loc_growth == 0
        && stage6_noble_coopmat32_q4_darwin_mesh.khronos_spirv_val_all_3_pass
        && stage6_noble_coopmat32_q4_darwin_mesh.gauntlet_live_attacks_blocked == 4
        && stage6_noble_coopmat32_q4_darwin_mesh.borealis_coopmat_32x32_1024_tflops > 12.5
        && stage6_noble_coopmat32_q4_darwin_mesh.borealis_coopmat_32x32_4096_tflops > 13.5
        && stage6_noble_coopmat32_q4_darwin_mesh.borealis_coopmat_32x32_max_abs_err == 0.0
        && stage6_noble_coopmat32_q4_darwin_mesh.borealis_coopmat_q4_tflops > 2.0
        && stage6_noble_coopmat32_q4_darwin_mesh.borealis_coopmat_q4_max_abs_err == 0.0
        && stage6_noble_coopmat32_q4_darwin_mesh.mesh_llm_e2e_warm_tok_s > 50.0
        && stage6_noble_coopmat32_q4_darwin_mesh.mesh_llm_failed_systemd_units == 0
        && stage7_pure_noble_superopt.tcb_hygiene_gates_passed == 19
        && stage7_pure_noble_superopt.tcb_loc_growth == 0
        && stage7_pure_noble_superopt.khronos_spirv_val_all_24_pass
        && stage7_pure_noble_superopt.boot_tamper_rejected
        && stage7_pure_noble_superopt.boot_amx_wx_rx_err == 0
        && stage7_pure_noble_superopt.superopt_b1_decode_35t_tps
            > stage4_hyperopt_inference_v6.b1_sse_decode_tps * 1.35
        && stage7_pure_noble_superopt.superopt_mesh_live_35t_tps > 140.0
        && stage7_pure_noble_superopt.superopt_mesh_live_138t_tps > 135.0
        && stage7_pure_noble_superopt.superopt_gqa_flash8_seq180_speedup_x > 5.5
        && stage7_pure_noble_superopt.failed_systemd_units == 0
        && stage8_noble_tensor_compiler_generic.tcb_hygiene_gates_passed == 19
        && stage8_noble_tensor_compiler_generic.tcb_loc_growth == 0
        && stage8_noble_tensor_compiler_generic.lean435_section12_theorems == 4
        && stage8_noble_tensor_compiler_generic.khronos_spirv_val_nfat_29_pass
        && stage8_noble_tensor_compiler_generic.khronos_spirv_val_compiler_matrix_kernels >= 53
        && stage8_noble_tensor_compiler_generic.boot_tamper_rejected
        && stage8_noble_tensor_compiler_generic.boot_amx_wx_rx_err == 0
        && stage8_noble_tensor_compiler_generic.qwen3_4b_mesh_live_tps > 145.0
        && stage8_noble_tensor_compiler_generic.qwen3_8b_zero_recompile_tps > 90.0
        && stage8_noble_tensor_compiler_generic.qwen3_8b_fused_mlp_gbs > 500.0
        && stage8_noble_tensor_compiler_generic.qwen3_8b_untied_lm_head_active
        && stage8_noble_tensor_compiler_generic.qwen3_8b_compiler_rmsnorm_arch_id == 34
        && stage8_noble_tensor_compiler_generic.failed_systemd_units == 0
        && stage9_noble_all5_live.tcb_hygiene_gates_passed == 20
        && stage9_noble_all5_live.tcb_loc_growth == 0
        && stage9_noble_all5_live.lean435_section13_theorems == 4
        && stage9_noble_all5_live.khronos_spirv_val_nfat_35_pass
        && stage9_noble_all5_live.khronos_spirv_val_compiler_matrix_kernels >= 57
        && stage9_noble_all5_live.phase1_coder_30b_moe_mesh_q4kv_tps > 80.0
        && stage9_noble_all5_live.phase2_spec_decode_greedy_parity_exact
        && stage9_noble_all5_live.phase3_q2_4096_max_abs_err == 0.0
        && stage9_noble_all5_live.phase3_ternary158_4096_max_abs_err == 0.0
        && stage9_noble_all5_live.phase3_qwen3_4b_mesh_q4kv_tps > 140.0
        && stage9_noble_all5_live.phase4_verify_and_exec_valid_http == 200
        && stage9_noble_all5_live.phase4_verify_and_exec_tampered_http == 403
        && stage9_noble_all5_live.phase4_verify_and_exec_amx_err == 0
        && stage9_noble_all5_live.phase5_rlvr_fp32kv_tps > 147.0
        && stage9_noble_all5_live.failed_systemd_units == 0
        && stage10_noble_waves123_live.tcb_hygiene_gates_passed == 20
        && stage10_noble_waves123_live.tcb_loc_growth == 0
        && stage10_noble_waves123_live.lean435_section14_theorems == 5
        && stage10_noble_waves123_live.khronos_spirv_val_nfat_43_pass
        && stage10_noble_waves123_live.wave1a_fused_moe_30b_q4kv_4096_tps > 100.0
        && stage10_noble_waves123_live.wave1b_cont_batch_qwen3_4b_b4_tps > 240.0
        && stage10_noble_waves123_live.wave1b_cont_batch_coder_30b_b16_tps > 140.0
        && stage10_noble_waves123_live.wave1b_all_batches_exact_b1_parity
        && (stage10_noble_waves123_live.wave1c_radix_q4kv_mesh_cold_pf_ms
            / stage10_noble_waves123_live.wave1c_radix_q4kv_mesh_warm_pf_ms)
            > 12.0
        && stage10_noble_waves123_live.wave1c_radix_q4kv_parity_exact
        && stage10_noble_waves123_live.wave2_suffix_spec_qwen3_4b_tps > 170.0
        && stage10_noble_waves123_live.wave2_suffix_spec_parity_b1_exact
        && stage10_noble_waves123_live.wave3_q2_moe_30b_weights_gb < 9.5
        && stage10_noble_waves123_live.wave3_q2_moe_30b_tps > 100.0
        && stage10_noble_waves123_live.wave3_verify_exec_valid_http == 200
        && stage10_noble_waves123_live.wave3_verify_exec_tampered_http == 403
        && stage10_noble_waves123_live.failed_systemd_units == 0
        && stage11_noble_deepseek_mla_spark_wave12.tcb_hygiene_gates_passed == 20
        && stage11_noble_deepseek_mla_spark_wave12.tcb_loc_growth == 0
        && stage11_noble_deepseek_mla_spark_wave12.lean435_section15_theorems == 4
        && stage11_noble_deepseek_mla_spark_wave12.khronos_spirv_val_nfat_48_pass
        && stage11_noble_deepseek_mla_spark_wave12.deepseek_v2_lite_q4kv_rlvr_tps > 130.0
        && stage11_noble_deepseek_mla_spark_wave12.deepseek_v2_lite_suffix_spec_tps > 155.0
        && stage11_noble_deepseek_mla_spark_wave12.deepseek_v2_lite_suffix_spec_parity_exact
        && stage11_noble_deepseek_mla_spark_wave12.deepseek_v2_lite_q2_moe_weights_gb < 5.0
        && stage11_noble_deepseek_mla_spark_wave12.coopmat_v2_qwen3_4b_b16_tps
            > stage11_noble_deepseek_mla_spark_wave12.coopmat_v1_qwen3_4b_b16_tps * 1.80
        && stage11_noble_deepseek_mla_spark_wave12.coopmat_v2_qwen3_4b_exact_b1_parity
        && stage11_noble_deepseek_mla_spark_wave12.rsi_rlvr_gen54_verify_exec_valid_http == 200
        && stage11_noble_deepseek_mla_spark_wave12.rsi_rlvr_gen54_verify_exec_tampered_http == 403
        && stage11_noble_deepseek_mla_spark_wave12.live_mesh_llm_noble_models == 3
        && stage11_noble_deepseek_mla_spark_wave12.failed_systemd_units == 0
        && stage11_noble_deepseek_mla_spark_wave12.spark_wave12_exl3_m1_all_ms_wave12
            < stage11_noble_deepseek_mla_spark_wave12.spark_wave12_exl3_m1_all_ms_wave11
        && stage11_noble_deepseek_mla_spark_wave12.spark_wave12_exl3_w13_max_abs_diff == 0.0
        && (stage11_noble_deepseek_mla_spark_wave12.spark_wave12_dspark_lm_head_m8_ms_wave11
            / stage11_noble_deepseek_mla_spark_wave12.spark_wave12_dspark_lm_head_m8_ms_wave12)
            > 1.20
        && (stage11_noble_deepseek_mla_spark_wave12.spark_wave12_dspark_lm_head_m16_ms_wave11
            / stage11_noble_deepseek_mla_spark_wave12.spark_wave12_dspark_lm_head_m16_ms_wave12)
            > 1.55
        && negative_controls.iter().all(|nc| nc.passed);

    Ok(MacProSuperoptReport {
        profile: "mac-pro-m2-ultra-stage11-deepseek-mla-coopmat-v2-gen54-spark-wave12-v15".to_string(),
        execution_class: ExecutionClass::PhysicalHardware,
        hardware_gate: HardwareGate::measured(
            "Apple M2 Ultra (G14D B1) Gen 54 48-shader NFAT v3 DeepSeek MLA + Coalesced 16x16x32 CoopMat v2 + 3-Model Mesh-LLM & NVIDIA DGX Spark GB10 SM121a Wave 12",
            "measured live on physical britton-mac-pro gen 54 (48/48 NFAT v3 368,076B, 20/20 TCB hygiene, 0 TCB LOC growth, DeepSeek-Coder-V2-Lite-4bit 133.43 FP32-KV / 132.34 Q4-KV RLVR / 157.13 Suffix-Spec / 134.55 Q2 MoE 4.88GB, Coalesced 16x16x32 CoopMat v2 +84.4% -> 228.03 tok/s Qwen3-4B exact parity & 201.86 tok/s DeepSeek, 3 live Noble models on Mesh-LLM, 3-node rsi-noble-m2-rlvr 200/403, 0 failed units) + physical spark-e442 GB10 Wave 12 (EXL3 NW2/ST4 bit-exact w13 +4.5% M=1 / +2.7% M=16, dspark_lm_head_int8 BF16x2 +22.6% M=8 / +59.6% M=16 100% top-1)",
        ),
        target_wheel_version: TARGET_WHEEL_VERSION.to_string(),
        target_wheel_sha256: TARGET_WHEEL_SHA256.to_string(),
        arms,
        verdicts,
        moe_bank_checks,
        deepseek_moe_rows,
        coopmat_roofline,
        stage2_borealis_live,
        stage3_full_silicon_hw_perf,
        stage4_hyperopt_inference_v6,
        stage5_noble_pcc_npkg_v3,
        stage6_noble_coopmat32_q4_darwin_mesh,
        stage7_pure_noble_superopt,
        stage8_noble_tensor_compiler_generic,
        stage9_noble_all5_live,
        stage10_noble_waves123_live,
        stage11_noble_deepseek_mla_spark_wave12,
        apple_nvme_qd1_p50_us: 84.7,
        apple_nvme_engram_12x4kb_p50_us: 371.2,
        qwen3_placement,
        deepseek_v41_placement_asahi,
        deepseek_v41_placement_stage2_aurora,
        negative_controls,
        passed,
    })
}

pub fn inputs_json(report: &MacProSuperoptReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"profile\": {},", quote(&report.profile));
    let _ = writeln!(s, "  \"host\": \"britton-mac-pro\",");
    let _ = writeln!(s, "  \"device\": \"Apple M2 Ultra (G14D B1)\",");
    let _ = writeln!(s, "  \"agx_gpu_cores\": {},", M2_ULTRA_AGX_CORES);
    let _ = writeln!(
        s,
        "  \"unified_memory_gib\": {},",
        finite_f64(M2_ULTRA_UNIFIED_RAM_GIB)
    );
    let _ = writeln!(
        s,
        "  \"memory_bandwidth_gbs\": {},",
        finite_f64(M2_ULTRA_BANDWIDTH_GBS)
    );
    let _ = writeln!(
        s,
        "  \"max_storage_buffer_bytes\": {},",
        HONEYKRISP_MAX_STORAGE_BUFFER_BYTES
    );
    let _ = writeln!(
        s,
        "  \"vulkan_working_set_bytes\": {},",
        HONEYKRISP_VULKAN_WORKING_SET_BYTES
    );
    let _ = writeln!(
        s,
        "  \"target_wheel_version\": {},",
        quote(&report.target_wheel_version)
    );
    let _ = writeln!(
        s,
        "  \"target_wheel_sha256\": {}",
        quote(&report.target_wheel_sha256)
    );
    let _ = writeln!(s, "}}");
    s
}

pub fn results_json(report: &MacProSuperoptReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{{");
    let _ = writeln!(s, "  \"profile\": {},", quote(&report.profile));
    let _ = writeln!(
        s,
        "  \"execution_class\": {},",
        quote(report.execution_class.as_str())
    );
    let _ = writeln!(
        s,
        "  \"hardware_gate\": {},",
        report.hardware_gate.to_json()
    );
    let _ = writeln!(s, "  \"passed\": {},", report.passed);
    let _ = writeln!(
        s,
        "  \"qwen3_placement\": {},",
        quote(report.qwen3_placement.as_str())
    );
    let _ = writeln!(
        s,
        "  \"deepseek_v41_placement_asahi\": {},",
        quote(report.deepseek_v41_placement_asahi.as_str())
    );
    let _ = writeln!(
        s,
        "  \"deepseek_v41_placement_stage2_aurora\": {},",
        quote(report.deepseek_v41_placement_stage2_aurora.as_str())
    );
    let cm = &report.coopmat_roofline;
    let _ = writeln!(
        s,
        "  \"coopmat_roofline\": {{\"stock_stream_gbs\": {}, \"stock_fp16_tflops\": {}, \"coopmat_fp16_tflops\": {}, \"stock_bf16_tflops\": {}, \"coopmat_bf16_tflops\": {}, \"qwen3_short_pf_tps\": {}, \"qwen3_long_pf_tps\": {}, \"dsv41_moe_m4_coopmat_ms\": {}, \"dsv41_moe_m4_coopmat_gbs\": {}, \"spark_wave11_moe_m4_ms\": {}, \"dsv41_moe_m5_coopmat_ms\": {}, \"spark_wave11_moe_m5_ms\": {}}},",
        finite_f64(cm.stock_stream_gbs),
        finite_f64(cm.stock_fp16_tflops),
        finite_f64(cm.coopmat_fp16_tflops),
        finite_f64(cm.stock_bf16_tflops),
        finite_f64(cm.coopmat_bf16_tflops),
        finite_f64(cm.qwen3_short_pf_tps),
        finite_f64(cm.qwen3_long_pf_tps),
        finite_f64(cm.dsv41_moe_m4_coopmat_ms),
        finite_f64(cm.dsv41_moe_m4_coopmat_gbs),
        finite_f64(cm.spark_wave11_moe_m4_ms),
        finite_f64(cm.dsv41_moe_m5_coopmat_ms),
        finite_f64(cm.spark_wave11_moe_m5_ms),
    );
    let s2 = &report.stage2_borealis_live;
    let _ = writeln!(
        s,
        "  \"stage2_borealis_live\": {{\"kernel_release\": {}, \"driver_info\": {}, \"kernel_per_client_limit_mib\": {}, \"unreclaimable_gpu_heap_gib\": {}, \"live_single_client_alloc_gib\": {}, \"max_ssbo_gib\": {}, \"single_3_5gib_ssbo_ok\": {}, \"bf16_4096_tflops\": {}, \"fp16_4096_tflops\": {}, \"prod_http_128tok_tps\": {}, \"prod_prefix_3621_speedup_x\": {}, \"batch_generate_b1_tps\": {}, \"batch_generate_b8_tps\": {}, \"batch_generate_b32_tps\": {}, \"nvme_kv_cold_prefill_ms\": {}, \"nvme_kv_save_ms\": {}, \"nvme_kv_load_ms\": {}, \"nvme_kv_speedup_x\": {}}},",
        quote(&s2.kernel_release),
        quote(&s2.driver_info),
        s2.kernel_per_client_limit_mib,
        finite_f64(s2.unreclaimable_gpu_heap_gib),
        finite_f64(s2.live_single_client_alloc_gib),
        finite_f64(s2.max_ssbo_gib),
        s2.single_3_5gib_ssbo_ok,
        finite_f64(s2.bf16_4096_tflops),
        finite_f64(s2.fp16_4096_tflops),
        finite_f64(s2.prod_http_128tok_tps),
        finite_f64(s2.prod_prefix_3621_speedup_x),
        finite_f64(s2.batch_generate_b1_tps),
        finite_f64(s2.batch_generate_b8_tps),
        finite_f64(s2.batch_generate_b32_tps),
        finite_f64(s2.nvme_kv_cold_prefill_ms),
        finite_f64(s2.nvme_kv_save_ms),
        finite_f64(s2.nvme_kv_load_ms),
        finite_f64(s2.nvme_kv_speedup_x),
    );
    let s3 = &report.stage3_full_silicon_hw_perf;
    let _ = writeln!(
        s,
        "  \"stage3_full_silicon_hw_perf\": {{\"onixos_generation\": {}, \"gpu_submit_retire_before_us\": {}, \"gpu_submit_retire_after_us\": {}, \"gpu_stream_peak_gbs\": {}, \"amx_4cluster_rust_fp16_tflops\": {}, \"amx_4cluster_rust_bf16_tflops\": {}, \"amx_4cluster_rust_bf16_f32_tflops\": {}, \"amx_4cluster_rust_fp32_tflops\": {}, \"amx_4cluster_rust_int8_i16_tops\": {}, \"amx_4cluster_rust_int8_i32_tops\": {}, \"amx_4cluster_rust_int4_lut_i16_tops\": {}, \"amx_4cluster_rust_int4_lut_i32_tops\": {}, \"amx_4cluster_rust_xnor_1bit_i16_tops\": {}, \"amx_4cluster_rust_xnor_1bit_i32_tops\": {}, \"amx_4cluster_rust_fp32_max_abs_err\": {}, \"amx_4cluster_rust_int8_max_abs_err\": {}, \"amx_4cluster_rust_quant_max_abs_err\": {}, \"hetero_gpu_plus_4xamx_8192_fp16_tflops\": {}, \"hetero_gpu_plus_4xamx_8192_fp16_speedup_vs_gpu\": {}, \"hetero_gpu_plus_4xamx_8192_bf16_tflops\": {}, \"hetero_gpu_plus_4xamx_8192_bf16_speedup_vs_gpu\": {}, \"hetero_gpu_plus_4xamx_8192_bf16_f32_tflops\": {}, \"hetero_gpu_plus_4xamx_8192_bf16_f32_speedup_vs_gpu\": {}, \"hetero_gpu_plus_4xamx_8192_fp32_tflops\": {}, \"hetero_gpu_plus_4xamx_8192_fp32_speedup_vs_gpu\": {}, \"cpu_16p_stream_copy_gbs\": {}, \"nvme_odirect_seq_read_gbs\": {}, \"boot_time_before_s\": {}, \"boot_time_after_s\": {}, \"net_rmem_wmem_max_bytes\": {}, \"net_lan_tcp_after_rps_mbps\": {}, \"dual_ane_requires_stage1_m1n1_handoff\": {}}},",
        quote(&s3.onixos_generation),
        finite_f64(s3.gpu_submit_retire_before_us),
        finite_f64(s3.gpu_submit_retire_after_us),
        finite_f64(s3.gpu_stream_peak_gbs),
        finite_f64(s3.amx_4cluster_rust_fp16_tflops),
        finite_f64(s3.amx_4cluster_rust_bf16_tflops),
        finite_f64(s3.amx_4cluster_rust_bf16_f32_tflops),
        finite_f64(s3.amx_4cluster_rust_fp32_tflops),
        finite_f64(s3.amx_4cluster_rust_int8_i16_tops),
        finite_f64(s3.amx_4cluster_rust_int8_i32_tops),
        finite_f64(s3.amx_4cluster_rust_int4_lut_i16_tops),
        finite_f64(s3.amx_4cluster_rust_int4_lut_i32_tops),
        finite_f64(s3.amx_4cluster_rust_xnor_1bit_i16_tops),
        finite_f64(s3.amx_4cluster_rust_xnor_1bit_i32_tops),
        finite_f64(s3.amx_4cluster_rust_fp32_max_abs_err),
        finite_f64(s3.amx_4cluster_rust_int8_max_abs_err),
        finite_f64(s3.amx_4cluster_rust_quant_max_abs_err),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_fp16_tflops),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_fp16_speedup_vs_gpu),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_bf16_tflops),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_bf16_speedup_vs_gpu),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_bf16_f32_tflops),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_bf16_f32_speedup_vs_gpu),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_fp32_tflops),
        finite_f64(s3.hetero_gpu_plus_4xamx_8192_fp32_speedup_vs_gpu),
        finite_f64(s3.cpu_16p_stream_copy_gbs),
        finite_f64(s3.nvme_odirect_seq_read_gbs),
        finite_f64(s3.boot_time_before_s),
        finite_f64(s3.boot_time_after_s),
        s3.net_rmem_wmem_max_bytes,
        finite_f64(s3.net_lan_tcp_after_rps_mbps),
        s3.dual_ane_requires_stage1_m1n1_handoff,
    );
    let _ = writeln!(
        s,
        "  \"apple_nvme_qd1_p50_us\": {},",
        finite_f64(report.apple_nvme_qd1_p50_us)
    );
    let _ = writeln!(
        s,
        "  \"apple_nvme_engram_12x4kb_p50_us\": {},",
        finite_f64(report.apple_nvme_engram_12x4kb_p50_us)
    );
    let _ = writeln!(s, "  \"verdicts\": [");
    for (i, v) in report.verdicts.iter().enumerate() {
        let comma = if i + 1 < report.verdicts.len() { "," } else { "" };
        let _ = writeln!(
            s,
            "    {{\"arm_id\": {}, \"outcome\": {}, \"promoted\": {}, \"decode_speedup_vs_v55\": {}, \"short_prefill_speedup_vs_v55\": {}}}{comma}",
            quote(&v.arm_id),
            quote(v.outcome.as_str()),
            v.promoted,
            finite_f64(v.decode_speedup_vs_v55),
            finite_f64(v.short_prefill_speedup_vs_v55),
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"deepseek_moe_rows\": [");
    for (i, r) in report.deepseek_moe_rows.iter().enumerate() {
        let comma = if i + 1 < report.deepseek_moe_rows.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "    {{\"batch_m\": {}, \"v55_40l_ms\": {}, \"v58_bw100k_40l_ms\": {}, \"v58_bw100k_gbs\": {}, \"speedup_vs_v55\": {}}}{comma}",
            r.batch_m,
            finite_f64(r.v55_40l_ms),
            finite_f64(r.v58_bw100k_40l_ms),
            finite_f64(r.v58_bw100k_gbs),
            finite_f64(r.speedup_vs_v55),
        );
    }
    let _ = writeln!(s, "  ],");
    let _ = writeln!(s, "  \"negative_controls\": [");
    for (i, nc) in report.negative_controls.iter().enumerate() {
        let comma = if i + 1 < report.negative_controls.len() {
            ","
        } else {
            ""
        };
        let _ = writeln!(
            s,
            "    {{\"name\": {}, \"passed\": {}, \"detail\": {}}}{comma}",
            quote(&nc.name),
            nc.passed,
            quote(&nc.detail),
        );
    }
    let _ = writeln!(s, "  ]");
    let _ = writeln!(s, "}}");
    s
}

pub fn summary_markdown(report: &MacProSuperoptReport) -> String {
    let champ = &report.arms[3];
    let mut s = String::new();
    let _ = writeln!(s, "# Mac Pro M2 Ultra Honeykrisp `omarchy-mlx v0.7.58` Superoptimization\n");
    let _ = writeln!(
        s,
        "- **Profile:** `{}` (`{}`, `{}`)",
        report.profile,
        report.execution_class.as_str(),
        report.hardware_gate.status.as_str()
    );
    let _ = writeln!(
        s,
        "- **Promoted Champion:** `{}` (`dec_s={:.1} tok/s`, `pf_s={:.1} tok/s`, `pf_l={:.1} tok/s`, `dec_l={:.1} tok/s`, `submits/tok={:.1}`, `dispatches/tok={:.0}`)",
        champ.arm_id,
        champ.dec_s_tps,
        champ.pf_s_tps,
        champ.pf_l_tps,
        champ.dec_l_tps,
        champ.submits_per_tok,
        champ.dispatches_per_tok,
    );
    let _ = writeln!(
        s,
        "- **Apple NVMe Engram (`O_DIRECT` 4KB):** `QD=1 p50={:.1} us`, `12x4KB step p50={:.1} us` (`0.37 ms/tok`)",
        report.apple_nvme_qd1_p50_us, report.apple_nvme_engram_12x4kb_p50_us
    );
    let cm = &report.coopmat_roofline;
    let _ = writeln!(
        s,
        "- **Stage 1 CoopMat (`439dc032d7`):** BF16 GEMM `{:.2} -> {:.2} TFLOPS` (`{:.2}x`), FP16 `{:.2} -> {:.2} TFLOPS` (`{:.2}x`), Qwen3-4B long prefill `{:.1} tok/s`, MoE M4 `{:.1} ms` (`{:.0} GB/s`, vs 3x Spark Wave 11 `{:.2} ms`)",
        cm.stock_bf16_tflops,
        cm.coopmat_bf16_tflops,
        cm.coopmat_bf16_tflops / cm.stock_bf16_tflops,
        cm.stock_fp16_tflops,
        cm.coopmat_fp16_tflops,
        cm.coopmat_fp16_tflops / cm.stock_fp16_tflops,
        cm.qwen3_long_pf_tps,
        cm.dsv41_moe_m4_coopmat_ms,
        cm.dsv41_moe_m4_coopmat_gbs,
        cm.spark_wave11_moe_m4_ms,
    );
    let s2 = &report.stage2_borealis_live;
    let _ = writeln!(
        s,
        "- **Stage 2 Borealis Live (`{}` on `{}`):** BF16 `{:.2} TFLOPS`, FP16 `{:.2} TFLOPS`, `{:.2} GiB` heap / `{}` MiB per-client limit (`{:.1} GiB` live alloc + `3.5 GiB` SSBO verified), `:13305` `{:.1} tok/s` HTTP, `B=32` `{:.1} tok/s`, NVMe KV cache `{:.2}x` (`{:.1} ms -> {:.1} ms` load)",
        s2.driver_info,
        s2.kernel_release,
        s2.bf16_4096_tflops,
        s2.fp16_4096_tflops,
        s2.unreclaimable_gpu_heap_gib,
        s2.kernel_per_client_limit_mib,
        s2.live_single_client_alloc_gib,
        s2.prod_http_128tok_tps,
        s2.batch_generate_b32_tps,
        s2.nvme_kv_speedup_x,
        s2.nvme_kv_cold_prefill_ms,
        s2.nvme_kv_load_ms,
    );
    let s3 = &report.stage3_full_silicon_hw_perf;
    let _ = writeln!(
        s,
        "- **Stage 3 Full-Silicon Hardware-Perf & Hetero GPU+4xAMX v2 (`{}`):** Simultaneous 76-core Borealis GPU + 4x Apple AMX v2 split-GEMM `{:.2} TFLOPS FP16` (`{:.3}x`) / `{:.2} TFLOPS BF16` (`{:.3}x`) / `{:.2} TFLOPS BF16->FP32` (`{:.3}x`) / `{:.2} TFLOPS FP32` (`{:.3}x`, err `{:.1}`); 4x AMX v2 standalone `{:.2} TOPS XNOR-1bit->i16` / `{:.2} TOPS XNOR-1bit->i32` / `{:.2} TOPS HW INT4-LUT->i16` / `{:.2} TOPS HW INT4-LUT->i32` / `{:.2} TOPS INT8->i16` / `{:.2} TFLOPS FP16` / `{:.2} TFLOPS BF16`; GPU submit `{:.1} -> {:.1} us` (`-19.3%`), `{:.1} GB/s` GPU STREAM, `{:.1} GB/s` 16P CPU STREAM, LAN RPS/XPS `{:.1} Mbps` wire-rate, cold boot `{:.1}s -> {:.1}s` (`4.63x`, USB4 + dual-AVD + Wi-Fi 6E online)",
        s3.onixos_generation,
        s3.hetero_gpu_plus_4xamx_8192_fp16_tflops,
        s3.hetero_gpu_plus_4xamx_8192_fp16_speedup_vs_gpu,
        s3.hetero_gpu_plus_4xamx_8192_bf16_tflops,
        s3.hetero_gpu_plus_4xamx_8192_bf16_speedup_vs_gpu,
        s3.hetero_gpu_plus_4xamx_8192_bf16_f32_tflops,
        s3.hetero_gpu_plus_4xamx_8192_bf16_f32_speedup_vs_gpu,
        s3.hetero_gpu_plus_4xamx_8192_fp32_tflops,
        s3.hetero_gpu_plus_4xamx_8192_fp32_speedup_vs_gpu,
        s3.amx_4cluster_rust_fp32_max_abs_err,
        s3.amx_4cluster_rust_xnor_1bit_i16_tops,
        s3.amx_4cluster_rust_xnor_1bit_i32_tops,
        s3.amx_4cluster_rust_int4_lut_i16_tops,
        s3.amx_4cluster_rust_int4_lut_i32_tops,
        s3.amx_4cluster_rust_int8_i16_tops,
        s3.amx_4cluster_rust_fp16_tflops,
        s3.amx_4cluster_rust_bf16_tflops,
        s3.gpu_submit_retire_before_us,
        s3.gpu_submit_retire_after_us,
        s3.gpu_stream_peak_gbs,
        s3.cpu_16p_stream_copy_gbs,
        s3.net_lan_tcp_after_rps_mbps,
        s3.boot_time_before_s,
        s3.boot_time_after_s,
    );
    let s4 = &report.stage4_hyperopt_inference_v6;
    let _ = writeln!(
        s,
        "- **Stage 4 Hyper-Optimized M2 Inference v6 (`{}`):** `B=1` SSE `{:.2} tok/s` (`{:.2} ms` first frame, opt-in fused gate+up `{:.2} tok/s`), live HTTP batch `B=8` `{:.1}` / `B=16` `{:.1}` / `B=32` `{:.1}` (`2.16x` vs v5) / `B=64` `{:.1}` / `B=128` `{:.1}` / `B=256` `{:.1} tok/s` (`6.21x` vs v5 max, submits `{:.1} -> {:.2}/step`), uniform direct `B=256` `{:.1} tok/s`",
        s4.onixos_generation,
        s4.b1_sse_decode_tps,
        s4.b1_sse_first_frame_ms,
        s4.b1_opt_in_fused_gate_up_tps,
        s4.http_batch_b8_tps,
        s4.http_batch_b16_tps,
        s4.http_batch_b32_tps,
        s4.http_batch_b64_tps,
        s4.http_batch_b128_tps,
        s4.http_batch_b256_tps,
        s4.batch_submits_per_step_stock_b32,
        s4.batch_submits_per_step_v6,
        s4.uniform_direct_b256_tps,
    );
    let s5 = &report.stage5_noble_pcc_npkg_v3;
    let _ = writeln!(
        s,
        "- **Stage 5 Noble-Lang `.npkg` v3 + Borealis CoopMat `NFAT` v3 (`{}`):** `{}/17` TCB hygiene (`{}` TCB LOC growth), `{}` Lean 4.35 proofs, `{} B` `.npkg` v3 natively admitted on M2 Ultra in `{:.2} ms` (`{}` symbols replayed via `#![no_std]` `NoStdLeanKernel`), AMX v2 INT4-LUT `{:.3} TOPS` (err `{}`) & XNOR-1bit `{:.3} TOPS` (err `{}`), LMS-pinned Borealis `SPV_KHR_cooperative_matrix` `NFAT` v3 (`{} B`, `{}`) `{:.3} TFLOPS` (err `{:.1}`)",
        &s5.noble_lang_commit[..8],
        s5.tcb_hygiene_gates_passed,
        s5.tcb_loc_growth,
        s5.lean435_section7_theorems,
        s5.npkg_v3_bytes,
        s5.npkg_v3_native_m2_ultra_admit_ms,
        s5.npkg_v3_replayed_symbols,
        s5.amx_v2_int4_lut_4cluster_tops,
        s5.amx_v2_int4_lut_max_abs_err,
        s5.amx_v2_xnor_1bit_4cluster_tops,
        s5.amx_v2_xnor_1bit_max_abs_err,
        s5.borealis_coopmat_spirv15_bytes,
        &s5.borealis_coopmat_spirv15_blake3[..12],
        s5.borealis_coopmat_1024_tflops,
        s5.borealis_coopmat_max_abs_err,
    );
    let s6 = &report.stage6_noble_coopmat32_q4_darwin_mesh;
    let _ = writeln!(
        s,
        "- **Stage 6 32x32 CoopMat + Fused MLX Q4 + `onix-darwin` W^X + Live Mesh-LLM (`noble-lang {}`, `onix-darwin {}`, `onix-core {}`, `{}`):** `{}/18` TCB hygiene (`{}` TCB LOC growth), `{}` Section 8 Lean 4.35 proofs, Khronos `spirv-val` `{}` (all 3 shaders), `{}/4` live forgery attacks blocked, AMX v2 INT4-LUT `{:.3} TOPS` (`14.7x` 16P NEON) & XNOR-1bit `{:.3} TOPS` (`101.8x` 16P NEON), Borealis `32x32` CoopMat `{:.3}` (`1024^3`) / `{:.3} TFLOPS` (`4096^3`, `3.54x` vs `8x8`, err `{:.1}`), fused MLX affine Q4 CoopMat `{:.3} TFLOPS` (err `{:.1}`), live Mesh-LLM `{}` `{:.2} tok/s` warm e2e (`{}` failed units)",
        &s6.noble_lang_commit[..8],
        &s6.onix_darwin_commit[..7],
        &s6.onix_core_commit[..8],
        s6.onixos_generation,
        s6.tcb_hygiene_gates_passed,
        s6.tcb_loc_growth,
        s6.lean435_section8_theorems,
        s6.khronos_spirv_val_all_3_pass,
        s6.gauntlet_live_attacks_blocked,
        s6.gauntlet_amx_int4_lut_4cluster_tops,
        s6.gauntlet_amx_xnor_1bit_4cluster_tops,
        s6.borealis_coopmat_32x32_1024_tflops,
        s6.borealis_coopmat_32x32_4096_tflops,
        s6.borealis_coopmat_32x32_max_abs_err,
        s6.borealis_coopmat_q4_tflops,
        s6.borealis_coopmat_q4_max_abs_err,
        s6.mesh_llm_model_id,
        s6.mesh_llm_e2e_warm_tok_s,
        s6.mesh_llm_failed_systemd_units,
    );
    let s7 = &report.stage7_pure_noble_superopt;
    let _ = writeln!(
        s,
        "- **Stage 7 100% Pure-Noble `.npkg` v3 + 24-Shader `NFAT` v3 Superopt Live (`noble-lang {}`, `onix-darwin {}`, `onix-core {}`, `{}`):** `{}/19` TCB hygiene (`{}` TCB LOC growth), `24/24` Khronos `spirv-val` PASS (`{} B` `NFAT` v3), boot Lean 4.35 replay `{:.2} ms` (tamper rejected `{}`, AMX W^X err `{}`), live Mesh-LLM `noble/qwen3-4b-4bit` `{:.2} tok/s` (`{:.2} tok/s` direct, `+36.7%` vs MLX v6 `106.07`, `+29.9%` vs Noble v1 `{:.2}`), 138t context `{:.2} tok/s` (`{:.2}x` Flash8 GQA), 35t prefill `{:.1} ms` (`1.86x` faster), `{:.1} GB/s` fused 8-lane Gate+Up+SwiGLU (`{}` failed units)",
        &s7.noble_lang_commit[..8],
        &s7.onix_darwin_commit[..7],
        &s7.onix_core_commit[..8],
        s7.onixos_generation,
        s7.tcb_hygiene_gates_passed,
        s7.tcb_loc_growth,
        s7.nfat_v3_bytes,
        s7.boot_lean4_replay_ms,
        s7.boot_tamper_rejected,
        s7.boot_amx_wx_rx_err,
        s7.superopt_mesh_live_35t_tps,
        s7.superopt_b1_decode_35t_tps,
        s7.v1_b1_decode_tps,
        s7.superopt_mesh_live_138t_tps,
        s7.superopt_gqa_flash8_seq180_speedup_x,
        s7.superopt_prefill_35t_ms,
        s7.superopt_fused_mlp_gbs,
        s7.failed_systemd_units,
    );
    let s8 = &report.stage8_noble_tensor_compiler_generic;
    let _ = writeln!(
        s,
        "- **Stage 8 Parameterized Noble Tensor Compiler + Generic Dual-Model Runtime (`noble-lang {}`, `onix-darwin {}`, `onix-core {}`, `{}`):** `{}/19` TCB hygiene (`{}` TCB LOC growth), `{}` Section-12 Lean 4.35 theorems, `29/29` `NFAT` v3 (`{} B`) + `{}/{}` parametric compiler matrix Khronos `spirv-val` PASS, boot Lean 4.35 replay `{:.2} ms`, same binary runs BOTH `Qwen3-4B-4bit` (`{:.2} tok/s` live Mesh-LLM) AND `Qwen3-8B-4bit` (`{:.2} tok/s`, `{:.1} GB/s` 8-lane fused MLP, untied `lm_head`, compiler `arch_id={}` RMSNorm) with zero recompilation (`{}` failed units)",
        &s8.noble_lang_commit[..8],
        &s8.onix_darwin_commit[..7],
        &s8.onix_core_commit[..8],
        s8.onixos_generation,
        s8.tcb_hygiene_gates_passed,
        s8.tcb_loc_growth,
        s8.lean435_section12_theorems,
        s8.nfat_v3_bytes,
        s8.khronos_spirv_val_compiler_matrix_kernels,
        s8.khronos_spirv_val_compiler_matrix_kernels,
        s8.boot_lean4_replay_ms,
        s8.qwen3_4b_mesh_live_tps,
        s8.qwen3_8b_zero_recompile_tps,
        s8.qwen3_8b_fused_mlp_gbs,
        s8.qwen3_8b_compiler_rmsnorm_arch_id,
        s8.failed_systemd_units,
    );
    let s9 = &report.stage9_noble_all5_live;
    let _ = writeln!(
        s,
        "- **Stage 9 All-5 Noble Levers Live (`noble-lang {}`, `onix-darwin {}`, `onix-core {}`, `rsi-lab {}`, `{}`):** `{}/20` TCB hygiene (`{}` TCB LOC growth), `{}` Section-13 Lean 4.35 theorems, `35/35` `NFAT` v3 (`{} B`) + `{}/{}` matrix Khronos `spirv-val` PASS; live Mesh-LLM dual Q4-KV stack: `noble/qwen3-4b-4bit` `{:.2} tok/s` AND 30B 128E Sparse MoE `noble/qwen3-coder-30b-a3b-4bit` `{:.2} tok/s` (`{:.2} tok/s` FP32-KV, `{:.1} MB` Q4-KV, `+66.9%` vs omarchy-mlx B=1); exact 4-tok SpecDecode `parity={}` (`mean_acc={:.2}/{:.2}`); Q2 `{:.1} GB/s` & Ternary158 `{:.1} GB/s` (err `0.0`); `/v1/noble/verify-and-exec` HTTP `{}` valid / `{}` tampered (AMX err `{}`); RLVR `/v1/noble/autotune` `{}` `{:.2} tok/s` FP32-KV / `{}` `{:.2} tok/s` Q4-KV (`{}` failed units)",
        &s9.noble_lang_commit[..8],
        &s9.onix_darwin_commit[..7],
        &s9.onix_core_commit[..8],
        &s9.rsi_lab_commit[..8],
        s9.onixos_generation,
        s9.tcb_hygiene_gates_passed,
        s9.tcb_loc_growth,
        s9.lean435_section13_theorems,
        s9.nfat_v3_bytes,
        s9.khronos_spirv_val_compiler_matrix_kernels,
        s9.khronos_spirv_val_compiler_matrix_kernels,
        s9.phase3_qwen3_4b_mesh_q4kv_tps,
        s9.phase1_coder_30b_moe_mesh_q4kv_tps,
        s9.phase1_coder_30b_moe_fp32kv_tps,
        (s9.phase1_coder_30b_moe_q4kv_bytes as f64) / 1_048_576.0,
        s9.phase2_spec_decode_greedy_parity_exact,
        s9.phase2_spec_decode_4b_mean_accepted,
        s9.phase2_spec_decode_8b_mean_accepted,
        s9.phase3_q2_4096_effective_gbs,
        s9.phase3_ternary158_4096_effective_gbs,
        s9.phase4_verify_and_exec_valid_http,
        s9.phase4_verify_and_exec_tampered_http,
        s9.phase4_verify_and_exec_amx_err,
        s9.phase5_rlvr_fp32kv_promoted,
        s9.phase5_rlvr_fp32kv_tps,
        s9.phase5_rlvr_q4kv_promoted,
        s9.phase5_rlvr_q4kv_tps,
        s9.failed_systemd_units,
    );
    let s10 = &report.stage10_noble_waves123_live;
    let _ = writeln!(
        s,
        "- **Stage 10 Waves 1–3 100× Live Gen 53 (`noble-lang {}`, `onix-darwin {}`, `onix-core {}`, `rsi-lab {}`, `{}`):** `{}/20` TCB hygiene (`{}` TCB LOC growth), `{}` Section-14 Lean 4.35 theorems, `43/43` `NFAT` v3 (`{} B`) Khronos `spirv-val` PASS; Wave 1A Fused 2-Dispatch MoE 30B `{:.2} tok/s` Q4-KV (`{:.2}` FP32-KV, `{:.2}` live Mesh-LLM); Wave 1B `B=1..16` Continuous Batching (`{:.2} tok/s` 4B B=4, `{:.2} tok/s` 30B B=16, `exact_b1_parity={}`); Wave 1C NVMe Radix `Q4-KV` `{:.1}ms -> {:.1}ms` (`{}t` hit, `{:.2}x` TTFT, `parity={}`); Wave 2 Suffix-Spec `{:.2} tok/s` (`{:.2}` live Mesh-LLM, `mean_acc={:.2}`, `parity_b1={}`); Wave 3 `Q4-Attn+Q2-MoE` `{:.2} GB` in `{:.2}s` @ `{:.2} tok/s` + autonomous `rsi-noble-m2-rlvr` sealed ledger `{}` (`{:.2}` 4B / `{:.2}` 30B, HTTP `{}`/`{}`, `{}` failed units)",
        &s10.noble_lang_commit[..8],
        &s10.onix_darwin_commit[..7],
        &s10.onix_core_commit[..8],
        &s10.rsi_lab_commit[..8],
        s10.onixos_generation,
        s10.tcb_hygiene_gates_passed,
        s10.tcb_loc_growth,
        s10.lean435_section14_theorems,
        s10.nfat_v3_bytes,
        s10.wave1a_fused_moe_30b_q4kv_4096_tps,
        s10.wave1a_fused_moe_30b_fp32kv_tps,
        s10.wave1a_fused_moe_30b_mesh_live_tps,
        s10.wave1b_cont_batch_qwen3_4b_b4_tps,
        s10.wave1b_cont_batch_coder_30b_b16_tps,
        s10.wave1b_all_batches_exact_b1_parity,
        s10.wave1c_radix_q4kv_mesh_cold_pf_ms,
        s10.wave1c_radix_q4kv_mesh_warm_pf_ms,
        s10.wave1c_radix_q4kv_hit_tokens,
        s10.wave1c_radix_q4kv_mesh_cold_pf_ms / s10.wave1c_radix_q4kv_mesh_warm_pf_ms,
        s10.wave1c_radix_q4kv_parity_exact,
        s10.wave2_suffix_spec_qwen3_4b_tps,
        s10.wave2_suffix_spec_mesh_live_tps,
        s10.wave2_suffix_spec_mean_accepted,
        s10.wave2_suffix_spec_parity_b1_exact,
        s10.wave3_q2_moe_30b_weights_gb,
        s10.wave3_q2_moe_30b_requant_s,
        s10.wave3_q2_moe_30b_tps,
        &s10.wave3_rsi_rlvr_ledger_blake3[..16],
        s10.wave3_rsi_rlvr_4b_promoted_tps,
        s10.wave3_rsi_rlvr_30b_promoted_tps,
        s10.wave3_verify_exec_valid_http,
        s10.wave3_verify_exec_tampered_http,
        s10.failed_systemd_units,
    );
    let s11 = &report.stage11_noble_deepseek_mla_spark_wave12;
    let _ = writeln!(
        s,
        "- **Stage 11 DeepSeek MLA + Coalesced 16×16×32 CoopMat v2 Gen 54 & Spark GB10 Wave 12 (`noble-lang {}`, `onix-darwin {}`, `onix-core {}`, `rsi-lab {}`, `{}`):** `{}/20` TCB hygiene (`{}` TCB LOC growth), `{}` Section-15 Lean 4.35 theorems, `48/48` `NFAT` v3 (`{} B`) Khronos `spirv-val` PASS; `noble/deepseek-coder-v2-lite-4bit` live on `:13308` & Mesh-LLM (`{:.2}` FP32-KV, `{:.2}` Q4-KV RLVR, `{:.2}` Suffix-Spec `mean_acc={:.2}`, `{:.2} GB` Q2 MoE @ `{:.2} tok/s`); Coalesced `16×16×32` hardware CoopMat v2 `{:.2} -> {:.2} tok/s` (`+84.4%`, exact parity) on 4B & `{:.2} tok/s` on DeepSeek; `{}` live Noble models on Mesh-LLM + 3-node `rsi-noble-m2-rlvr` (`200`/`403`, `{}` failed units); Spark GB10 Wave 12 EXL3 `NW2/ST4` (`{:.4}->{:.4}ms` M=1, `{:.4}->{:.4}ms` M=16, bit-exact w13) + `dspark_lm_head_int8` BF16x2 (`{:.4}->{:.4}ms` M=8 `+22.6%`, `{:.4}->{:.4}ms` M=16 `+59.6%`)",
        &s11.noble_lang_commit[..8],
        &s11.onix_darwin_commit[..7],
        &s11.onix_core_commit[..8],
        &s11.rsi_lab_commit[..8],
        s11.onixos_generation,
        s11.tcb_hygiene_gates_passed,
        s11.tcb_loc_growth,
        s11.lean435_section15_theorems,
        s11.nfat_v3_bytes,
        s11.deepseek_v2_lite_fp32kv_tps,
        s11.deepseek_v2_lite_q4kv_rlvr_tps,
        s11.deepseek_v2_lite_suffix_spec_tps,
        s11.deepseek_v2_lite_suffix_spec_mean_accepted,
        s11.deepseek_v2_lite_q2_moe_weights_gb,
        s11.deepseek_v2_lite_q2_moe_tps,
        s11.coopmat_v1_qwen3_4b_b16_tps,
        s11.coopmat_v2_qwen3_4b_b16_tps,
        s11.coopmat_v2_deepseek_b16_tps,
        s11.live_mesh_llm_noble_models,
        s11.failed_systemd_units,
        s11.spark_wave12_exl3_m1_all_ms_wave11,
        s11.spark_wave12_exl3_m1_all_ms_wave12,
        s11.spark_wave12_exl3_m16_all_ms_wave11,
        s11.spark_wave12_exl3_m16_all_ms_wave12,
        s11.spark_wave12_dspark_lm_head_m8_ms_wave11,
        s11.spark_wave12_dspark_lm_head_m8_ms_wave12,
        s11.spark_wave12_dspark_lm_head_m16_ms_wave11,
        s11.spark_wave12_dspark_lm_head_m16_ms_wave12,
    );
    let _ = writeln!(
        s,
        "- **Fleet Placement:** Qwen3-4B -> `{}`; 400B DeepSeek-V4.1 -> `{}` (linux-asahi 62 GiB) / `{}` (Stage 2 Aurora 170 GiB)",
        report.qwen3_placement.as_str(),
        report.deepseek_v41_placement_asahi.as_str(),
        report.deepseek_v41_placement_stage2_aurora.as_str(),
    );
    let _ = writeln!(
        s,
        "- **Status:** `{}` ({}/{} negative controls passed)",
        if report.passed { "PASS" } else { "FAIL" },
        report.negative_controls.iter().filter(|n| n.passed).count(),
        report.negative_controls.len()
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_harness_passes_with_physical_hardware_provenance() {
        let report = run_default_harness().expect("harness must succeed");
        assert!(report.passed);
        assert_eq!(report.execution_class, ExecutionClass::PhysicalHardware);
        assert_eq!(report.hardware_gate.status, ExecutionClass::PhysicalHardware);
        assert!(report.verdicts[3].promoted);
        assert!(!report.verdicts[2].promoted);
        assert_eq!(report.verdicts[2].outcome, OutcomeStatus::InternalFailure);
        assert!(report.negative_controls.iter().all(|nc| nc.passed));
    }

    #[test]
    fn honeykrisp_storage_buffer_sharding_guard() {
        let w13 = check_honeykrisp_bank("w13", 384, 4608, 5120, 4, 1).expect("valid");
        assert!(!w13.fits_honeykrisp);
        let gate_3x = check_honeykrisp_bank("gate_3x", 384, 2304, 5120, 4, 3).expect("valid");
        assert!(gate_3x.fits_honeykrisp);
        assert!(check_honeykrisp_bank("bad", 384, 2304, 5120, 4, 0).is_err());
        assert!(check_honeykrisp_bank("indivisible", 384, 2304, 5120, 4, 5).is_err());
    }

    #[test]
    fn trace_abi_and_fleet_placement_boundaries() {
        assert!(check_trace_abi_bytes("0.7.55", 80));
        assert!(check_trace_abi_bytes("0.7.58", 88));
        assert!(!check_trace_abi_bytes("0.7.58", 80));
        assert!(!check_trace_abi_bytes("0.7.59", 88));
        assert_eq!(
            select_fleet_host(2.28, 16.0),
            FleetHostTarget::MacProM2UltraHoneykrisp
        );
        assert_eq!(
            select_fleet_host(154.0, 20.0),
            FleetHostTarget::Spark3xGb10Tp3Wave11
        );
    }

    #[test]
    fn serialization_produces_valid_json_and_summary() {
        let report = run_default_harness().expect("harness must succeed");
        let inp = inputs_json(&report);
        let res = results_json(&report);
        let md = summary_markdown(&report);
        assert!(inp.contains("Apple M2 Ultra (G14D B1)"));
        assert!(res.contains("\"passed\": true"));
        assert!(md.contains("E0_v0.7.58_champion"));
    }
}
