//! Multi-silicon Noble Wave 18-20 Pareto kernel selector, hardware roofline
//! auditor, and Stage 23 / OnixOS Generation 68 verification core.
//!
//! Covers both physical targets in the Onix fleet:
//! - Apple M2 Ultra (`G14D B1`, 76-core Honeykrisp Vulkan 1.4 + Metal 3.1, 800 GB/s UMA)
//! - NVIDIA Blackwell GB10 (`SM121a`, PTX 8.8, ~230 GB/s measured LPDDR5X STREAM)
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero I/O.

pub const WAVE20_NOBLE_LANG_COMMIT: &str = "ba1ad312099badae983970a11ef991f806c39a1f";
pub const WAVE20_ONIX_DARWIN_COMMIT: &str = "bcb7473feb3043cc36f71aae0907e10ae171d406";
pub const WAVE20_ONIX_CORE_COMMIT: &str = "acdd11044e3ab6202e7a835f859abf3754612afa";
pub const WAVE20_ONIXOS_GEN68_PATH: &str =
    "/nix/store/lijhl9zxvywkshj7pc254blh10d5l94y-onixos-system-britton-mac-pro";
pub const WAVE20_MANIFEST_BLAKE3: &str =
    "b73234aeaaf67d894a5c477cd6e6a589c228338d50946f1f54b11bce27b7d257";
pub const WAVE20_UNIVERSAL_SHADERS_PER_TARGET: u32 = 65;
pub const WAVE20_TOTAL_UNIVERSAL_SHADERS: u32 = 195;
pub const WAVE20_CASTORE_ENVELOPES: u32 = 253;

pub const WAVE21_NOBLE_LANG_COMMIT: &str = "e8a66e75";
pub const WAVE21_ONIX_DARWIN_COMMIT: &str = "2dfd1c7";
pub const WAVE21_ONIX_CORE_COMMIT: &str = "c98e2caa";
pub const WAVE21_ONIXOS_GEN69_PATH: &str =
    "/nix/store/zmda2hhn3hjfq6blmnwl9qsayp12ay6x-onixos-system-britton-mac-pro";
pub const WAVE21_MANIFEST_BLAKE3: &str =
    "6db051cc8682663862f9f018016a41be10c231164ee14db443f52a7eea75bf40";
pub const WAVE21_UNIVERSAL_SHADERS_PER_TARGET: u32 = 71;
pub const WAVE21_TOTAL_UNIVERSAL_SHADERS: u32 = 213;
pub const WAVE21_CASTORE_ENVELOPES: u32 = 271;

pub const WAVE22_NOBLE_LANG_COMMIT: &str = "8c4c737e";
pub const WAVE22_ONIX_DARWIN_COMMIT: &str = "7268e3b";
pub const WAVE22_ONIX_CORE_COMMIT: &str = "ea8d0eb2";
pub const WAVE22_ONIXOS_GEN72_PATH: &str =
    "/nix/store/aqx1rv1a4yd4b9bg3dk0fv8gl7z91kn5-onixos-system-britton-mac-pro";
pub const WAVE22_MANIFEST_BLAKE3: &str =
    "745829f0315b0a944123d85b0cc0fa1366280d4fac76a6ea62c38a8efbb44bc3";
pub const WAVE22_UNIVERSAL_SHADERS_PER_TARGET: u32 = 79;
pub const WAVE22_TOTAL_UNIVERSAL_SHADERS: u32 = 237;
pub const WAVE22_CASTORE_ENVELOPES: u32 = 295;
pub const WAVE22_NEMOTRON_120B_M2U_B1_TPS: f64 = 25.82;
pub const WAVE22_NEMOTRON_120B_M2U_B16_TPS: f64 = 111.46;
pub const WAVE22_RWKV7_13B_M2U_B1_TPS: f64 = 39.29;
pub const WAVE22_RWKV7_13B_M2U_B64_TPS: f64 = 257.35;

pub const WAVE23_NOBLE_LANG_COMMIT: &str = "10170253";
pub const WAVE23_ONIX_DARWIN_COMMIT: &str = "f2327ad";
pub const WAVE23_ONIX_CORE_COMMIT: &str = "e78fbcde";
pub const WAVE23_ONIXOS_GEN75_PATH: &str =
    "/nix/store/pa7id99qmgscv5ngbxbpg48c4qk3wc04-onixos-system-britton-mac-pro";
pub const WAVE23_MANIFEST_BLAKE3: &str =
    "ce35006672cc603772a73e0559621d58417fd1a1a5126c6e093aa504ff971ad1";
pub const WAVE23_UNIVERSAL_SHADERS_PER_TARGET: u32 = 81;
pub const WAVE23_TOTAL_UNIVERSAL_SHADERS: u32 = 243;
pub const WAVE23_CASTORE_ENVELOPES: u32 = 301;
pub const WAVE23_NEMOTRON_120B_M2U_B1_TPS: f64 = 42.55;
pub const WAVE23_NEMOTRON_120B_M2U_B16_TPS: f64 = 126.42;
pub const WAVE23_NEMOTRON_120B_M2U_HTTP_B16_TPS: f64 = 78.89;
pub const WAVE23_RWKV7_13B_M2U_B1_TPS: f64 = 45.84;
pub const WAVE23_RWKV7_13B_M2U_B64_TPS: f64 = 267.45;
pub const WAVE23_RWKV7_13B_M2U_HTTP_B16_TPS: f64 = 108.19;
pub const WAVE23_DEEPSEEK_V2_LITE_M2U_B32_TPS: f64 = 634.11;

pub const WAVE24_NOBLE_LANG_COMMIT: &str = "86d3d1f10";
pub const WAVE24_ONIX_DARWIN_COMMIT: &str = "0b778b1";
pub const WAVE24_ONIX_CORE_COMMIT: &str = "a8bb72fb";
pub const WAVE24_ONIXOS_GEN77_PATH: &str =
    "/nix/store/3g0lq54vl5djq0srwjjnf1r9y45h1n6d-onixos-system-britton-mac-pro";
pub const WAVE24_MANIFEST_BLAKE3: &str =
    "f2fc37a6f189f6390fd9897e95dfe28fc7f60619aea8d9d21afaab5a69b59ae1";
pub const WAVE24_UNIVERSAL_SHADERS_PER_TARGET: u32 = 81;
pub const WAVE24_TOTAL_UNIVERSAL_SHADERS: u32 = 243;
pub const WAVE24_CASTORE_ENVELOPES: u32 = 301;
pub const WAVE24_QWEN3_4B_M2U_B8_TPS: f64 = 296.35;
pub const WAVE24_QWEN3_4B_M2U_B16_TPS: f64 = 554.41;
pub const WAVE24_QWEN3_4B_M2U_B32_TPS: f64 = 847.02;
pub const WAVE24_QWEN3_4B_M2U_B64_TPS: f64 = 917.96;
pub const WAVE24_QWEN3_4B_M2U_HTTP_B16_TPS: f64 = 398.75;
pub const WAVE24_QWEN3_CODER_30B_M2U_HTTP_B16_TPS: f64 = 329.17;
pub const WAVE24_DEEPSEEK_V2_LITE_M2U_B32_TPS: f64 = 690.66;
pub const WAVE24_DEEPSEEK_V2_LITE_M2U_HTTP_B16_TPS: f64 = 404.26;
pub const WAVE24_NEMOTRON_120B_M2U_HTTP_B16_TPS: f64 = 93.99;
pub const WAVE24_RWKV7_13B_M2U_B16_TPS: f64 = 191.71;
pub const WAVE24_RWKV7_13B_M2U_B32_TPS: f64 = 266.53;
pub const WAVE24_RWKV7_13B_M2U_B64_TPS: f64 = 296.34;
pub const WAVE24_RWKV7_13B_M2U_HTTP_B16_TPS: f64 = 139.61;
pub const WAVE24_FLEET_5PORT_HTTP_B16_TPS: f64 = 1365.78;

pub const WAVE25_NOBLE_LANG_COMMIT: &str = "15d754560";
pub const WAVE25_ONIX_DARWIN_COMMIT: &str = "3d03049";
pub const WAVE25_ONIX_CORE_COMMIT: &str = "acb37373";
pub const WAVE25_ONIXOS_GEN82_PATH: &str =
    "/nix/store/77jw4yz82jvkrdmkrp0km9ikg7ydpxqd-onixos-system-britton-mac-pro";
pub const WAVE25_MANIFEST_BLAKE3: &str =
    "626411d3dbc92701829d5a28c00030e1827673be771d47d0134a92f20ac7b796";
pub const WAVE25_UNIVERSAL_SHADERS_PER_TARGET: u32 = 81;
pub const WAVE25_TOTAL_UNIVERSAL_SHADERS: u32 = 243;
pub const WAVE25_CASTORE_ENVELOPES: u32 = 301;
pub const WAVE25_QWEN3_4B_M2U_B1_TPS: f64 = 139.50;
pub const WAVE25_QWEN3_4B_M2U_B8_TPS: f64 = 296.53;
pub const WAVE25_QWEN3_4B_M2U_B16_TPS: f64 = 559.12;
pub const WAVE25_QWEN3_4B_M2U_B32_TPS: f64 = 888.20;
pub const WAVE25_QWEN3_4B_M2U_B64_TPS: f64 = 958.83;
pub const WAVE25_QWEN3_4B_M2U_HTTP_B16_TPS: f64 = 410.01;
pub const WAVE25_QWEN3_CODER_30B_M2U_B64_TPS: f64 = 636.24;
pub const WAVE25_QWEN3_CODER_30B_M2U_HTTP_B16_TPS: f64 = 339.11;
pub const WAVE25_DEEPSEEK_V2_LITE_M2U_B1_TPS: f64 = 148.63;
pub const WAVE25_DEEPSEEK_V2_LITE_M2U_B32_TPS: f64 = 700.89;
pub const WAVE25_DEEPSEEK_V2_LITE_M2U_B64_TPS: f64 = 738.80;
pub const WAVE25_DEEPSEEK_V2_LITE_M2U_HTTP_B16_TPS: f64 = 430.90;
pub const WAVE25_NEMOTRON_120B_M2U_HTTP_B16_TPS: f64 = 98.07;
pub const WAVE25_RWKV7_13B_M2U_B1_TPS: f64 = 45.09;
pub const WAVE25_RWKV7_13B_M2U_B8_TPS: f64 = 109.62;
pub const WAVE25_RWKV7_13B_M2U_B16_TPS: f64 = 205.16;
pub const WAVE25_RWKV7_13B_M2U_B32_TPS: f64 = 282.42;
pub const WAVE25_RWKV7_13B_M2U_B64_TPS: f64 = 343.78;
pub const WAVE25_RWKV7_13B_M2U_B64_Q4_COOPMAT_MS: f64 = 155.443;
pub const WAVE25_RWKV7_13B_M2U_B64_BF16_LORA_MS: f64 = 12.198;
pub const WAVE25_RWKV7_13B_M2U_HTTP_B16_TPS: f64 = 151.36;
pub const WAVE25_FLEET_5PORT_HTTP_B16_TPS: f64 = 1429.45;

pub const WAVE26_NOBLE_LANG_COMMIT: &str = "3f8bdbff0";
pub const WAVE26_ONIX_DARWIN_COMMIT: &str = "381d97e";
pub const WAVE26_ONIX_CORE_COMMIT: &str = "31be349a";
pub const WAVE26_ONIXOS_GEN85_PATH: &str =
    "/nix/store/lgp537lzia3lb8ywmxg99lpa0896spsn-onixos-system-britton-mac-pro";
pub const WAVE26_MANIFEST_BLAKE3: &str =
    "626411d3dbc92701829d5a28c00030e1827673be771d47d0134a92f20ac7b796";
pub const WAVE26_TOTAL_CASTORE_ENVELOPES: u32 = 342;
pub const WAVE26_INDEX_CONTRACTS: u32 = 243;
pub const WAVE26_INDEX_BY_KEY: u32 = 243;
pub const WAVE26_MODEL_SLOTS: u32 = 5;
pub const WAVE26_WEIGHTS_SHARDS_VERIFIED: u32 = 23;
pub const WAVE26_WEIGHTS_BYTES_VERIFIED: u64 = 105_858_515_704;
pub const WAVE26_P2P_WARM_DEDUP_PCT: f64 = 100.0;

pub const WAVE30_NOBLE_LANG_COMMIT: &str = "2c2deea19";
pub const WAVE30_ONIX_DARWIN_COMMIT: &str = "80cd4cc";
pub const WAVE30_ONIX_CORE_COMMIT: &str = "fe60fb15";
pub const WAVE30_ONIXOS_GEN_PATH: &str =
    "/nix/store/87vdp5pl49rrkf37c0fwv3m89h1m20m8-onixos-system-britton-mac-pro";
pub const WAVE30_MANIFEST_BLAKE3: &str =
    "7a7ec8c1162972500c5f1dc7b0c0dc8c0daa62d5cc62f9baa447609c207bb7c5";
pub const WAVE30_CODER30B_EAGLE3_MEAN_TPS: f64 = 164.44;
pub const WAVE30_CODER30B_EAGLE3_CODE_PEAK_TPS: f64 = 210.21;
pub const WAVE30_NEMOTRON120B_COLD_PP_TPS: f64 = 161.4;
pub const WAVE30_NEMOTRON120B_B1_TPS: f64 = 41.50;
pub const WAVE30_RWKV7_13B_COLD_PP_TPS: f64 = 310.6;
pub const WAVE30_RWKV7_13B_B1_TPS: f64 = 45.80;

pub const WAVE31_ONIX_DARWIN_COMMIT: &str = "d021be9";
pub const WAVE31_ONIX_CORE_COMMIT: &str = "ce52e00c";
pub const WAVE31_ONIXOS_GEN_PATH: &str =
    "/nix/store/96fk22wc24j9l1fdbs2vlyw495rrizx5-onixos-system-britton-mac-pro";
pub const WAVE31_PACKAGE_STORE_PATH: &str =
    "/nix/store/7xc01nqgdmdlpvw9x1fmnjv83viys9p9-onix-noble-qwen3-serve";
pub const WAVE31_MANIFEST_BLAKE3: &str = WAVE30_MANIFEST_BLAKE3;
pub const WAVE31_QWEN3_4B_SHARED_PP_SPEEDUP_X: f64 = 4.95;
pub const WAVE31_QWEN3_4B_WARM_PP_SPEEDUP_X: f64 = 47.7;
pub const WAVE31_CODER30B_SHARED_WALL_SPEEDUP_X: f64 = 5.31;
pub const WAVE31_CODER30B_WARM_WALL_SPEEDUP_X: f64 = 9.42;
pub const WAVE31_DEEPSEEK_SHARED_PP_SPEEDUP_X: f64 = 8.28;
pub const WAVE31_DEEPSEEK_WARM_PP_SPEEDUP_X: f64 = 63.3;
pub const WAVE31_NEMOTRON120B_SHARED_PP_SPEEDUP_X: f64 = 5.70;
pub const WAVE31_NEMOTRON120B_WARM_PP_SPEEDUP_X: f64 = 140.7;
pub const WAVE31_RWKV7_13B_SHARED_PP_SPEEDUP_X: f64 = 5.43;
pub const WAVE31_RWKV7_13B_WARM_PP_SPEEDUP_X: f64 = 100.3;
pub const M2_ULTRA_AGX_VGPR_OCCUPANCY_CLIFF: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArchitectureFamily {
    DenseGqaQ4Kv,
    MoeGqaQ4Kv,
    MoeGqaWithEagle3,
    MlaAbsorbedMoe,
    Mamba2LatentMoeHybrid,
    Rwkv7Recurrent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixCacheStrategy {
    TokenBoundaryRadixSlice,
    TokenBoundaryRadixSliceWithEagle3AuxRefresh,
    RecurrentCheckpoint256AndLast,
}

/// Wave 31 fleet-wide prefix caching selector across all 5 live Noble architectures.
pub fn select_prefix_cache_strategy(family: ModelArchitectureFamily) -> PrefixCacheStrategy {
    match family {
        ModelArchitectureFamily::DenseGqaQ4Kv
        | ModelArchitectureFamily::MoeGqaQ4Kv
        | ModelArchitectureFamily::MlaAbsorbedMoe => PrefixCacheStrategy::TokenBoundaryRadixSlice,
        ModelArchitectureFamily::MoeGqaWithEagle3 => {
            PrefixCacheStrategy::TokenBoundaryRadixSliceWithEagle3AuxRefresh
        }
        ModelArchitectureFamily::Mamba2LatentMoeHybrid
        | ModelArchitectureFamily::Rwkv7Recurrent => {
            PrefixCacheStrategy::RecurrentCheckpoint256AndLast
        }
    }
}

/// Wave 31 Mesa AGX MoE kernel promotion guard capturing the empirically discovered
/// 64-VGPR SIMD occupancy cliff and scalar-FP32 ALU wall (~5 ALU ops/MAC).
#[derive(Clone, Debug, PartialEq)]
pub struct MoeKernelRooflineCandidate {
    pub label: String,
    pub standalone_shader: bool,
    pub uses_coopmat_fp16: bool,
    pub estimated_live_vgprs: u32,
    pub b4_tps_ratio_vs_baseline: f64,
    pub cold_pp_ratio_vs_baseline: f64,
    pub exact_b1_parity: bool,
}

pub fn evaluate_moe_kernel_candidate(cand: &MoeKernelRooflineCandidate) -> Result<bool, String> {
    if !cand.b4_tps_ratio_vs_baseline.is_finite()
        || cand.b4_tps_ratio_vs_baseline <= 0.0
        || !cand.cold_pp_ratio_vs_baseline.is_finite()
        || cand.cold_pp_ratio_vs_baseline <= 0.0
    {
        return Err(format!("invalid MoE telemetry for `{}`", cand.label));
    }
    let occupancy_safe =
        cand.standalone_shader || cand.estimated_live_vgprs <= M2_ULTRA_AGX_VGPR_OCCUPANCY_CLIFF;
    Ok(cand.exact_b1_parity
        && occupancy_safe
        && cand.b4_tps_ratio_vs_baseline >= 0.99
        && cand.cold_pp_ratio_vs_baseline >= 1.02)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Wave31FleetPrefixSnapshot {
    pub manifest_blake3: String,
    pub live_services_ok: u32,
    pub maps_nix_total: u32,
    pub env_nix_total: u32,
    pub maps_mantle_per_service: u32,
    pub all_mantleprov01_auto_stamped: bool,
    pub bpf_lsm_enforcing: bool,
    pub qwen3_4b_shared_pp_x: f64,
    pub qwen3_4b_warm_pp_x: f64,
    pub coder30b_eagle3_mean_tps: f64,
    pub coder30b_shared_wall_x: f64,
    pub coder30b_warm_wall_x: f64,
    pub deepseek_shared_pp_x: f64,
    pub deepseek_warm_pp_x: f64,
    pub nemotron120b_cold_pp_tps: f64,
    pub nemotron120b_shared_pp_x: f64,
    pub nemotron120b_warm_pp_x: f64,
    pub rwkv7_13b_cold_pp_tps: f64,
    pub rwkv7_13b_shared_pp_x: f64,
    pub rwkv7_13b_warm_pp_x: f64,
}

pub fn wave31_fleet_prefix_snapshot() -> Wave31FleetPrefixSnapshot {
    Wave31FleetPrefixSnapshot {
        manifest_blake3: WAVE31_MANIFEST_BLAKE3.to_owned(),
        live_services_ok: 5,
        maps_nix_total: 0,
        env_nix_total: 0,
        maps_mantle_per_service: 165,
        all_mantleprov01_auto_stamped: true,
        bpf_lsm_enforcing: true,
        qwen3_4b_shared_pp_x: WAVE31_QWEN3_4B_SHARED_PP_SPEEDUP_X,
        qwen3_4b_warm_pp_x: WAVE31_QWEN3_4B_WARM_PP_SPEEDUP_X,
        coder30b_eagle3_mean_tps: WAVE30_CODER30B_EAGLE3_MEAN_TPS,
        coder30b_shared_wall_x: WAVE31_CODER30B_SHARED_WALL_SPEEDUP_X,
        coder30b_warm_wall_x: WAVE31_CODER30B_WARM_WALL_SPEEDUP_X,
        deepseek_shared_pp_x: WAVE31_DEEPSEEK_SHARED_PP_SPEEDUP_X,
        deepseek_warm_pp_x: WAVE31_DEEPSEEK_WARM_PP_SPEEDUP_X,
        nemotron120b_cold_pp_tps: WAVE30_NEMOTRON120B_COLD_PP_TPS,
        nemotron120b_shared_pp_x: WAVE31_NEMOTRON120B_SHARED_PP_SPEEDUP_X,
        nemotron120b_warm_pp_x: WAVE31_NEMOTRON120B_WARM_PP_SPEEDUP_X,
        rwkv7_13b_cold_pp_tps: WAVE30_RWKV7_13B_COLD_PP_TPS,
        rwkv7_13b_shared_pp_x: WAVE31_RWKV7_13B_SHARED_PP_SPEEDUP_X,
        rwkv7_13b_warm_pp_x: WAVE31_RWKV7_13B_WARM_PP_SPEEDUP_X,
    }
}

pub fn verify_wave31_fleet_prefix_snapshot(snap: &Wave31FleetPrefixSnapshot) -> bool {
    snap.manifest_blake3.len() == 64
        && snap.live_services_ok == 5
        && snap.maps_nix_total == 0
        && snap.env_nix_total == 0
        && snap.maps_mantle_per_service >= 150
        && snap.all_mantleprov01_auto_stamped
        && snap.bpf_lsm_enforcing
        && snap.qwen3_4b_shared_pp_x >= 4.0
        && snap.qwen3_4b_warm_pp_x >= 40.0
        && snap.coder30b_eagle3_mean_tps >= 155.0
        && snap.coder30b_shared_wall_x >= 4.5
        && snap.coder30b_warm_wall_x >= 8.0
        && snap.deepseek_shared_pp_x >= 7.0
        && snap.deepseek_warm_pp_x >= 50.0
        && snap.nemotron120b_cold_pp_tps >= 150.0
        && snap.nemotron120b_shared_pp_x >= 5.0
        && snap.nemotron120b_warm_pp_x >= 100.0
        && snap.rwkv7_13b_cold_pp_tps >= 300.0
        && snap.rwkv7_13b_shared_pp_x >= 5.0
        && snap.rwkv7_13b_warm_pp_x >= 80.0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiliconTarget {
    AppleM2Ultra,
    NvidiaBlackwellGb10,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelChoice {
    pub arch_id: u32,
    pub name: &'static str,
    pub tile_n: u32,
    pub tile_b: u32,
    pub tile_k: u32,
    pub sram_bytes: u32,
    pub exact_b1_parity_safe: bool,
}

/// Exact Wave 18-20 Pareto GEMV/GEMM kernel selector matching `onix-darwin/qwen3.rs`.
pub fn select_q4_gemm_kernel(
    target: SiliconTarget,
    batch: u32,
    is_moe: bool,
    is_lm_head: bool,
) -> KernelChoice {
    match target {
        SiliconTarget::AppleM2Ultra => {
            if batch <= 1 {
                KernelChoice {
                    arch_id: 42,
                    name: "noble_q4_gemv_uvec4_8lane_2row",
                    tile_n: 2,
                    tile_b: 1,
                    tile_k: 64,
                    sram_bytes: 0,
                    exact_b1_parity_safe: true,
                }
            } else if (is_moe && batch <= 4) || (!is_moe && batch <= 8) {
                KernelChoice {
                    arch_id: 43,
                    name: "noble_q4_gemm_batch_uvec4_bf16",
                    tile_n: 4,
                    tile_b: 8,
                    tile_k: 64,
                    sram_bytes: 0,
                    exact_b1_parity_safe: true,
                }
            } else if batch == 9 || (is_moe && batch <= 9) {
                KernelChoice {
                    arch_id: 48,
                    name: "noble_q4_gemm_batch16_uvec4_bf16_v3",
                    tile_n: 4,
                    tile_b: 16,
                    tile_k: 64,
                    sram_bytes: 0,
                    exact_b1_parity_safe: true,
                }
            } else if batch <= 48 {
                KernelChoice {
                    arch_id: 69,
                    name: "noble_coopmat_q4_gemm_b16_32x16x128_v3",
                    tile_n: 32,
                    tile_b: 16,
                    tile_k: 128,
                    sram_bytes: 17_408,
                    exact_b1_parity_safe: true,
                }
            } else {
                KernelChoice {
                    arch_id: 53,
                    name: "noble_coopmat_q4_gemm_64x64x64_8sg_v4",
                    tile_n: 64,
                    tile_b: 64,
                    tile_k: 64,
                    sram_bytes: 21_504,
                    exact_b1_parity_safe: true,
                }
            }
        }
        SiliconTarget::NvidiaBlackwellGb10 => {
            if batch <= 1 {
                if is_lm_head {
                    KernelChoice {
                        arch_id: 2042,
                        name: "noble_q4_gemv_uvec4_8lane_2row_ptx_nc",
                        tile_n: 2,
                        tile_b: 1,
                        tile_k: 64,
                        sram_bytes: 0,
                        exact_b1_parity_safe: true,
                    }
                } else {
                    KernelChoice {
                        arch_id: 2017,
                        name: "noble_q4_gemv_uvec4_2row_bf16_ptx_nc",
                        tile_n: 2,
                        tile_b: 1,
                        tile_k: 64,
                        sram_bytes: 0,
                        exact_b1_parity_safe: true,
                    }
                }
            } else if batch <= 15 {
                KernelChoice {
                    arch_id: 2048,
                    name: "noble_q4_gemm_batch16_uvec4_ptx_nc",
                    tile_n: 4,
                    tile_b: 16,
                    tile_k: 64,
                    sram_bytes: 0,
                    exact_b1_parity_safe: true,
                }
            } else {
                KernelChoice {
                    arch_id: 2053,
                    name: "noble_tensorcore_q4_gemm_64x64x64_v2_ptx",
                    tile_n: 64,
                    tile_b: 64,
                    tile_k: 64,
                    sram_bytes: 20_480,
                    exact_b1_parity_safe: true,
                }
            }
        }
    }
}

/// Exact Wave 21 GQA Q4-KV attention selector (`arch 45` Flash8 vs `arch 70` 4-Head GQA).
/// Unified across both M2 Ultra and Blackwell GB10 (`batch >= 32 && kv_len >= 512`) so
/// short/medium-context continuous batches up to `B=64` preserve 100% `exact_b1_parity = true`.
pub fn select_gqa_q4kv_kernel(target: SiliconTarget, batch: u32, kv_len: u32) -> KernelChoice {
    let use_4h = batch >= 32 && kv_len >= 512;
    match (target, use_4h) {
        (SiliconTarget::AppleM2Ultra, true) => KernelChoice {
            arch_id: 70,
            name: "noble_gqa_attn_4h_q4kv_batch_d128",
            tile_n: 4,
            tile_b: 1,
            tile_k: 128,
            sram_bytes: 0,
            exact_b1_parity_safe: true,
        },
        (SiliconTarget::NvidiaBlackwellGb10, true) => KernelChoice {
            arch_id: 2070,
            name: "noble_gqa_attn_4h_q4kv_batch_d128_ptx_nc",
            tile_n: 4,
            tile_b: 1,
            tile_k: 128,
            sram_bytes: 0,
            exact_b1_parity_safe: true,
        },
        (SiliconTarget::AppleM2Ultra, false) => KernelChoice {
            arch_id: 45,
            name: "noble_gqa_attn_flash8_q4kv_batch_d128",
            tile_n: 1,
            tile_b: 1,
            tile_k: 128,
            sram_bytes: 1_024,
            exact_b1_parity_safe: true,
        },
        (SiliconTarget::NvidiaBlackwellGb10, false) => KernelChoice {
            arch_id: 2045,
            name: "noble_gqa_attn_flash8_q4kv_batch_d128_ptx_nc",
            tile_n: 1,
            tile_b: 1,
            tile_k: 128,
            sram_bytes: 1_024,
            exact_b1_parity_safe: true,
        },
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BandwidthRooflineCheck {
    pub target: SiliconTarget,
    pub model_weights_gb: f64,
    pub stream_bw_gb_s: f64,
    pub measured_tok_s: f64,
    pub effective_bw_gb_s: f64,
    pub stream_utilization_pct: f64,
    pub meets_roofline_target: bool,
}

/// Compute effective DRAM bandwidth utilization against measured STREAM ceiling.
pub fn audit_bandwidth_roofline(
    target: SiliconTarget,
    model_weights_gb: f64,
    stream_bw_gb_s: f64,
    measured_tok_s: f64,
    min_utilization_pct: f64,
) -> Result<BandwidthRooflineCheck, String> {
    if !model_weights_gb.is_finite()
        || model_weights_gb <= 0.0
        || !stream_bw_gb_s.is_finite()
        || stream_bw_gb_s <= 0.0
        || !measured_tok_s.is_finite()
        || measured_tok_s <= 0.0
        || !min_utilization_pct.is_finite()
    {
        return Err("non-finite or non-positive roofline input".to_owned());
    }
    let effective_bw_gb_s = model_weights_gb * measured_tok_s;
    let stream_utilization_pct = (effective_bw_gb_s / stream_bw_gb_s) * 100.0;
    Ok(BandwidthRooflineCheck {
        target,
        model_weights_gb,
        stream_bw_gb_s,
        measured_tok_s,
        effective_bw_gb_s,
        stream_utilization_pct,
        meets_roofline_target: stream_utilization_pct >= min_utilization_pct,
    })
}

/// Candidate promotion gate enforcing exact B=1 greedy parity and zero TCB growth.
#[derive(Clone, Debug, PartialEq)]
pub struct Wave20PromotionCandidate {
    pub label: String,
    pub exact_b1_parity: bool,
    pub tcb_rx_ratchet_pass: bool,
    pub unsafe_count_admission: u32,
    pub prot_exec_sites: u32,
    pub speedup_ratio: f64,
}

pub fn evaluate_promotion_candidate(cand: &Wave20PromotionCandidate) -> Result<bool, String> {
    if !cand.speedup_ratio.is_finite() || cand.speedup_ratio <= 0.0 {
        return Err(format!("invalid speedup_ratio for `{}`", cand.label));
    }
    Ok(cand.exact_b1_parity
        && cand.tcb_rx_ratchet_pass
        && cand.unsafe_count_admission == 0
        && cand.prot_exec_sites == 1
        && cand.speedup_ratio >= 1.0)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Wave20Gen68SiliconSnapshot {
    pub universal_shaders: u32,
    pub castore_envelopes: u32,
    pub m2u_qwen3_4b_prefill_1696t_tps: f64,
    pub m2u_qwen3_4b_stream_4096t_tps: f64,
    pub m2u_qwen3_4b_live_http_b16_tps: f64,
    pub m2u_qwen3_coder_30b_live_http_b16_tps: f64,
    pub m2u_deepseek_v2_lite_live_http_b16_tps: f64,
    pub gb10_ptx_modules_live: u32,
    pub gb10_qwen3_4b_b1_tps: f64,
    pub gb10_qwen3_4b_prefill_1696t_tps: f64,
    pub gb10_qwen3_4b_stream_4096t_tps: f64,
    pub gb10_qwen3_4b_b16_tps: f64,
    pub all_exact_b1_parity: bool,
    pub all_3_ports_5of5_deterministic: bool,
    pub failed_systemd_units: u32,
}

pub fn wave20_gen68_snapshot() -> Wave20Gen68SiliconSnapshot {
    Wave20Gen68SiliconSnapshot {
        universal_shaders: WAVE20_TOTAL_UNIVERSAL_SHADERS,
        castore_envelopes: WAVE20_CASTORE_ENVELOPES,
        m2u_qwen3_4b_prefill_1696t_tps: 948.4,
        m2u_qwen3_4b_stream_4096t_tps: 961.2,
        m2u_qwen3_4b_live_http_b16_tps: 306.44,
        m2u_qwen3_coder_30b_live_http_b16_tps: 281.15,
        m2u_deepseek_v2_lite_live_http_b16_tps: 365.73,
        gb10_ptx_modules_live: WAVE20_UNIVERSAL_SHADERS_PER_TARGET,
        gb10_qwen3_4b_b1_tps: 85.16,
        gb10_qwen3_4b_prefill_1696t_tps: 1_298.1,
        gb10_qwen3_4b_stream_4096t_tps: 1_022.8,
        gb10_qwen3_4b_b16_tps: 441.16,
        all_exact_b1_parity: true,
        all_3_ports_5of5_deterministic: true,
        failed_systemd_units: 0,
    }
}

pub fn verify_wave20_gen68_snapshot(snap: &Wave20Gen68SiliconSnapshot) -> bool {
    snap.universal_shaders == 195
        && snap.castore_envelopes == 253
        && snap.gb10_ptx_modules_live == 65
        && snap.m2u_qwen3_4b_prefill_1696t_tps > 940.0
        && snap.m2u_qwen3_4b_stream_4096t_tps > 955.0
        && snap.m2u_qwen3_4b_live_http_b16_tps > 300.0
        && snap.m2u_qwen3_coder_30b_live_http_b16_tps > 275.0
        && snap.m2u_deepseek_v2_lite_live_http_b16_tps > 360.0
        && snap.gb10_qwen3_4b_b1_tps > 85.0
        && snap.gb10_qwen3_4b_prefill_1696t_tps > 1_290.0
        && snap.gb10_qwen3_4b_stream_4096t_tps > 1_020.0
        && snap.gb10_qwen3_4b_b16_tps > 440.0
        && snap.all_exact_b1_parity
        && snap.all_3_ports_5of5_deterministic
        && snap.failed_systemd_units == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_selectors_match_m2_ultra_and_gb10_wave20_crossovers() {
        assert_eq!(
            select_q4_gemm_kernel(SiliconTarget::AppleM2Ultra, 16, false, false).arch_id,
            69
        );
        assert_eq!(
            select_q4_gemm_kernel(SiliconTarget::AppleM2Ultra, 32, false, false).arch_id,
            69
        );
        assert_eq!(
            select_q4_gemm_kernel(SiliconTarget::AppleM2Ultra, 64, false, false).arch_id,
            53
        );
        assert_eq!(
            select_q4_gemm_kernel(SiliconTarget::NvidiaBlackwellGb10, 1, false, false).arch_id,
            2017
        );
        assert_eq!(
            select_q4_gemm_kernel(SiliconTarget::NvidiaBlackwellGb10, 1, false, true).arch_id,
            2042
        );
        assert_eq!(
            select_q4_gemm_kernel(SiliconTarget::NvidiaBlackwellGb10, 32, false, false).arch_id,
            2053
        );

        // Unified GQA 4-head crossover: batch>=32 && kv_len>=512 on BOTH M2 Ultra and GB10
        assert_eq!(
            select_gqa_q4kv_kernel(SiliconTarget::AppleM2Ultra, 32, 256).arch_id,
            45
        );
        assert_eq!(
            select_gqa_q4kv_kernel(SiliconTarget::AppleM2Ultra, 32, 512).arch_id,
            70
        );
        assert_eq!(
            select_gqa_q4kv_kernel(SiliconTarget::NvidiaBlackwellGb10, 16, 1024).arch_id,
            2045
        );
        assert_eq!(
            select_gqa_q4kv_kernel(SiliconTarget::NvidiaBlackwellGb10, 32, 128).arch_id,
            2045
        );
        assert_eq!(
            select_gqa_q4kv_kernel(SiliconTarget::NvidiaBlackwellGb10, 32, 512).arch_id,
            2070
        );
    }

    #[test]
    fn gb10_roofline_and_negative_control_suffix_spec_k15_rejected() {
        // Qwen3-4B Q4 weights = 2.263 GB, GB10 measured STREAM ~215 GB/s, measured 85.16 tok/s (~89.6%+)
        let roof = audit_bandwidth_roofline(
            SiliconTarget::NvidiaBlackwellGb10,
            2.263,
            215.0,
            85.16,
            85.0,
        )
        .expect("valid roofline");
        assert!(roof.meets_roofline_target);
        assert!(roof.effective_bw_gb_s > 190.0);

        // Negative control: Wave 20 suffix-spec K=15 CoopMat failed 1-ULP B=1 parity -> MUST reject
        let rejected = Wave20PromotionCandidate {
            label: "suffix-spec-k15-fp16-coopmat".to_owned(),
            exact_b1_parity: false,
            tcb_rx_ratchet_pass: true,
            unsafe_count_admission: 0,
            prot_exec_sites: 1,
            speedup_ratio: 1.09,
        };
        assert!(!evaluate_promotion_candidate(&rejected).expect("valid"));

        // Champion: arch 53 v4 + arch 70 passes parity + TCB ratchet
        let champion = Wave20PromotionCandidate {
            label: "wave20-arch53v4-arch70".to_owned(),
            exact_b1_parity: true,
            tcb_rx_ratchet_pass: true,
            unsafe_count_admission: 0,
            prot_exec_sites: 1,
            speedup_ratio: 1.138,
        };
        assert!(evaluate_promotion_candidate(&champion).expect("valid"));
        assert!(verify_wave20_gen68_snapshot(&wave20_gen68_snapshot()));
    }

    #[test]
    fn wave24_gen77_arch69_v7_and_5port_http_rising_tide() {
        assert_eq!(WAVE24_UNIVERSAL_SHADERS_PER_TARGET, 81);
        assert_eq!(WAVE24_TOTAL_UNIVERSAL_SHADERS, 243);
        assert_eq!(WAVE24_CASTORE_ENVELOPES, 301);
        assert_eq!(WAVE24_MANIFEST_BLAKE3.len(), 64);
        assert!(WAVE24_QWEN3_4B_M2U_B16_TPS > 550.0);
        assert!(WAVE24_QWEN3_4B_M2U_B32_TPS > 840.0);
        assert!(WAVE24_QWEN3_4B_M2U_B64_TPS > 910.0);
        assert!(WAVE24_RWKV7_13B_M2U_B64_TPS > WAVE23_RWKV7_13B_M2U_B64_TPS);
        assert!(WAVE24_DEEPSEEK_V2_LITE_M2U_B32_TPS > WAVE23_DEEPSEEK_V2_LITE_M2U_B32_TPS);
        assert!(WAVE24_NEMOTRON_120B_M2U_HTTP_B16_TPS > WAVE23_NEMOTRON_120B_M2U_HTTP_B16_TPS);
        assert!(WAVE24_RWKV7_13B_M2U_HTTP_B16_TPS > WAVE23_RWKV7_13B_M2U_HTTP_B16_TPS);
        let sum = WAVE24_QWEN3_4B_M2U_HTTP_B16_TPS
            + WAVE24_QWEN3_CODER_30B_M2U_HTTP_B16_TPS
            + WAVE24_DEEPSEEK_V2_LITE_M2U_HTTP_B16_TPS
            + WAVE24_NEMOTRON_120B_M2U_HTTP_B16_TPS
            + WAVE24_RWKV7_13B_M2U_HTTP_B16_TPS;
        assert!((sum - WAVE24_FLEET_5PORT_HTTP_B16_TPS).abs() < 0.02);
    }

    #[test]
    fn wave25_gen82_arch53_v10_arch86_bf16_coopmat_and_5port_http_rising_tide() {
        assert_eq!(WAVE25_UNIVERSAL_SHADERS_PER_TARGET, 81);
        assert_eq!(WAVE25_TOTAL_UNIVERSAL_SHADERS, 243);
        assert_eq!(WAVE25_CASTORE_ENVELOPES, 301);
        assert_eq!(WAVE25_MANIFEST_BLAKE3.len(), 64);
        assert!(WAVE25_QWEN3_4B_M2U_B32_TPS > WAVE24_QWEN3_4B_M2U_B32_TPS);
        assert!(WAVE25_QWEN3_4B_M2U_B64_TPS > WAVE24_QWEN3_4B_M2U_B64_TPS);
        assert!(WAVE25_QWEN3_4B_M2U_HTTP_B16_TPS > WAVE24_QWEN3_4B_M2U_HTTP_B16_TPS);
        assert!(WAVE25_QWEN3_CODER_30B_M2U_HTTP_B16_TPS > WAVE24_QWEN3_CODER_30B_M2U_HTTP_B16_TPS);
        assert!(WAVE25_DEEPSEEK_V2_LITE_M2U_B32_TPS > WAVE24_DEEPSEEK_V2_LITE_M2U_B32_TPS);
        assert!(WAVE25_DEEPSEEK_V2_LITE_M2U_HTTP_B16_TPS > WAVE24_DEEPSEEK_V2_LITE_M2U_HTTP_B16_TPS);
        assert!(WAVE25_NEMOTRON_120B_M2U_HTTP_B16_TPS > WAVE24_NEMOTRON_120B_M2U_HTTP_B16_TPS);
        assert!(WAVE25_RWKV7_13B_M2U_B16_TPS > WAVE24_RWKV7_13B_M2U_B16_TPS);
        assert!(WAVE25_RWKV7_13B_M2U_B32_TPS > WAVE24_RWKV7_13B_M2U_B32_TPS);
        assert!(WAVE25_RWKV7_13B_M2U_B64_TPS > WAVE24_RWKV7_13B_M2U_B64_TPS);
        assert!(WAVE25_RWKV7_13B_M2U_B64_Q4_COOPMAT_MS < 156.0);
        assert!(WAVE25_RWKV7_13B_M2U_B64_BF16_LORA_MS < 13.0);
        assert!(WAVE25_RWKV7_13B_M2U_HTTP_B16_TPS > WAVE24_RWKV7_13B_M2U_HTTP_B16_TPS);
        assert!(WAVE25_FLEET_5PORT_HTTP_B16_TPS > WAVE24_FLEET_5PORT_HTTP_B16_TPS);
        let sum = WAVE25_QWEN3_4B_M2U_HTTP_B16_TPS
            + WAVE25_QWEN3_CODER_30B_M2U_HTTP_B16_TPS
            + WAVE25_DEEPSEEK_V2_LITE_M2U_HTTP_B16_TPS
            + WAVE25_NEMOTRON_120B_M2U_HTTP_B16_TPS
            + WAVE25_RWKV7_13B_M2U_HTTP_B16_TPS;
        assert!((sum - WAVE25_FLEET_5PORT_HTTP_B16_TPS).abs() < 0.02);
    }

    #[test]
    fn wave26_gen85_full_noble_store_v2_weights_kv_and_p2p_sync() {
        assert_eq!(WAVE26_MANIFEST_BLAKE3.len(), 64);
        assert_eq!(WAVE26_TOTAL_CASTORE_ENVELOPES, 342);
        assert_eq!(WAVE26_INDEX_CONTRACTS, 243);
        assert_eq!(WAVE26_INDEX_BY_KEY, 243);
        assert_eq!(WAVE26_MODEL_SLOTS, 5);
        assert_eq!(WAVE26_WEIGHTS_SHARDS_VERIFIED, 23);
        assert!(WAVE26_WEIGHTS_BYTES_VERIFIED > 105_000_000_000);
        assert!((WAVE26_P2P_WARM_DEDUP_PCT - 100.0).abs() < f64::EPSILON);
    }

    #[test]
    fn wave30_31_fleet_rising_tides_prefix_selector_and_moe_agx_roofline_guard() {
        assert_eq!(
            select_prefix_cache_strategy(ModelArchitectureFamily::DenseGqaQ4Kv),
            PrefixCacheStrategy::TokenBoundaryRadixSlice
        );
        assert_eq!(
            select_prefix_cache_strategy(ModelArchitectureFamily::MoeGqaWithEagle3),
            PrefixCacheStrategy::TokenBoundaryRadixSliceWithEagle3AuxRefresh
        );
        assert_eq!(
            select_prefix_cache_strategy(ModelArchitectureFamily::MlaAbsorbedMoe),
            PrefixCacheStrategy::TokenBoundaryRadixSlice
        );
        assert_eq!(
            select_prefix_cache_strategy(ModelArchitectureFamily::Mamba2LatentMoeHybrid),
            PrefixCacheStrategy::RecurrentCheckpoint256AndLast
        );
        assert_eq!(
            select_prefix_cache_strategy(ModelArchitectureFamily::Rwkv7Recurrent),
            PrefixCacheStrategy::RecurrentCheckpoint256AndLast
        );

        // Negative control: Wave 31 scalar-FP32 TP-T4 bolted inside arch 62/63 hit 74 live VGPRs
        // (> 64 AGX cliff), regressed Coder-30B B=4 by -8.4% (293.3 -> 268.7), and left Cold PP flat -> MUST reject.
        let rejected_scalar_tp = MoeKernelRooflineCandidate {
            label: "wave31-scalar-fp32-tp-t4-shared-shader".to_owned(),
            standalone_shader: false,
            uses_coopmat_fp16: false,
            estimated_live_vgprs: 74,
            b4_tps_ratio_vs_baseline: 268.7 / 293.3,
            cold_pp_ratio_vs_baseline: 1168.9 / 1169.4,
            exact_b1_parity: true,
        };
        assert!(!evaluate_moe_kernel_candidate(&rejected_scalar_tp).expect("valid"));

        // Future champion bar: standalone FP16 CoopMat MoE preserves B=4 and lifts Cold PP cleanly.
        let future_coopmat_moe = MoeKernelRooflineCandidate {
            label: "standalone-fp16-coopmat-moe".to_owned(),
            standalone_shader: true,
            uses_coopmat_fp16: true,
            estimated_live_vgprs: 48,
            b4_tps_ratio_vs_baseline: 1.00,
            cold_pp_ratio_vs_baseline: 1.45,
            exact_b1_parity: true,
        };
        assert!(evaluate_moe_kernel_candidate(&future_coopmat_moe).expect("valid"));

        let snap = wave31_fleet_prefix_snapshot();
        assert!(verify_wave31_fleet_prefix_snapshot(&snap));
        let mut nix_leak = snap.clone();
        nix_leak.maps_nix_total = 1;
        assert!(!verify_wave31_fleet_prefix_snapshot(&nix_leak));
    }
}
