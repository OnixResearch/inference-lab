//! Default-off Layer-0 `256 B` noise-projected soft-embedding codec (`128x` vs BF16) and
//! filler-survival (`F ∈ {0, 32, 128}`) anchor-framing control harness, upstreamed from
//! `OnixResearch/rsi-lab` Waves Z4 (`2de6814b`), Z5 (`39aa7c2c`), and Z8 (`62bdd3d9`).
//!
//! Pure dependency-free Rust (`#![forbid(unsafe_code)]` via crate lints). Runs as a
//! deterministic CPU `bounded_contract_harness` with an explicit `unavailable_hardware_runtime`
//! gate for physical GPU `RWKV-7` Layer-0 injection execution.

use std::fmt::Write as FmtWrite;

use crate::json::{finite_f64, opt_f64, quote, sha256_hex};
use crate::provenance::{DigestRef, ExecutionClass, HardwareGate, OutcomeStatus};

pub const MODULE_SCHEMA_PREFIX: &str = "inference-lab.latent-soft-codec";
pub const NUM_SLOTS: usize = 8;
pub const HIDDEN_SIZE: usize = 2048;
pub const RANK_PER_SLOT: usize = 30;
pub const U_SLOT_DIMS: usize = 4;
pub const U_EMB_DIMS: usize = 16;
pub const EXACT_WIRE_BYTES: usize = NUM_SLOTS * (2 + RANK_PER_SLOT); // 8 * 32 = 256 B
pub const BF16_WIRE_BYTES: usize = NUM_SLOTS * HIDDEN_SIZE * 2; // 32,768 B
pub const MEAN_EMBED_NORM: f32 = 1.85;
pub const NUM_EPISODES: usize = 32;
pub const NUM_ATTR_CLASSES: usize = 4;
pub const ORTHO_TOL: f64 = 1e-5;
pub const NORM_MATCH_TOL: f64 = 1e-4;

/// Pinned upstream GPU reference provenance from `OnixResearch/rsi-lab` (never conflated with
/// local `bounded_contract_harness` measurements).
pub const UPSTREAM_WAVE_Z4_REF: &str =
    "OnixResearch/rsi-lab@2de6814b (LATENT_TELEPATHY_Z4_RESULTS.json sha256:75850de47cddc15e9f97b66a585881e7c91fd9d7ff544b9c6435f1cd17858d47)";
pub const UPSTREAM_WAVE_Z5_REF: &str =
    "OnixResearch/rsi-lab@39aa7c2c (LATENT_RSI_Z5_RESULTS.json sha256:a14ab2ff995ea29c375ae102750cc7e9940fe9c9f57f90a4886d08f6cb104ed7)";
pub const UPSTREAM_WAVE_Z8_REF: &str =
    "OnixResearch/rsi-lab@62bdd3d9 (WAVE_Z8_NONLINEAR_LATENT_RESULTS.json sha256:d0a14756264914e7548d5456954d876b228acaf610896a32d1f26d9c6a40d3a3)";

/// Deterministic SplitMix64 PRNG (pure safe Rust, bit-identical across platforms).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Deterministic uniform float in `[-1.0, 1.0)`.
    pub fn next_f64_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// Pure-Rust IEEE-754 binary16 (FP16) encoder (round-to-nearest-even, finite clamped).
pub fn f32_to_fp16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant != 0 {
            return sign;
        }
        return sign | 0x7BFF;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let full_mant = 0x0080_0000 | mant;
        let round_shift = shift + 13;
        let half = 1u32 << (round_shift - 1);
        let truncated = full_mant >> round_shift;
        let rem = full_mant & ((1u32 << round_shift) - 1);
        let rounded = if rem > half || (rem == half && (truncated & 1) == 1) {
            truncated + 1
        } else {
            truncated
        };
        return sign | (rounded as u16);
    }

    let h_exp = (unbiased + 15) as u32;
    let truncated = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut h_mant = if rem > 0x1000 || (rem == 0x1000 && (truncated & 1) == 1) {
        truncated + 1
    } else {
        truncated
    };
    let mut final_exp = h_exp;
    if h_mant == 0x0400 {
        h_mant = 0;
        final_exp += 1;
        if final_exp >= 31 {
            return sign | 0x7BFF;
        }
    }
    sign | ((final_exp as u16) << 10) | (h_mant as u16)
}

/// Pure-Rust IEEE-754 binary16 (FP16) decoder.
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f_bits);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

pub fn l2_norm_f32(v: &[f32]) -> Result<f64, String> {
    let mut sq = 0.0_f64;
    for &x in v {
        if !x.is_finite() {
            return Err("non-finite float in l2_norm_f32".into());
        }
        let xf = x as f64;
        sq += xf * xf;
    }
    let n = sq.sqrt();
    if n.is_finite() {
        Ok(n)
    } else {
        Err("non-finite norm".into())
    }
}

pub fn rescale_to_norm_f32(v: &[f32], target_norm: f32) -> Result<Vec<f32>, String> {
    if !target_norm.is_finite() || target_norm <= 0.0 {
        return Err("target_norm must be finite and positive".into());
    }
    let norm = l2_norm_f32(v)?;
    if norm <= 1e-12 {
        return Ok(vec![0.0_f32; v.len()]);
    }
    let scale = (target_norm as f64) / norm;
    Ok(v.iter().map(|&x| ((x as f64) * scale) as f32).collect())
}

fn dot_f32_f64(a: &[f32], b: &[f32]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
    }
    let mut acc = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err("non-finite float in dot product".into());
        }
        acc += (x as f64) * (y as f64);
    }
    Ok(acc)
}

pub fn cosine_f32(a: &[f32], b: &[f32]) -> Result<f64, String> {
    let na = l2_norm_f32(a)?;
    let nb = l2_norm_f32(b)?;
    if na <= 1e-12 || nb <= 1e-12 {
        return Ok(0.0);
    }
    Ok(dot_f32_f64(a, b)? / (na * nb))
}

/// Modified Gram-Schmidt append with two-pass re-orthogonalization in `f64`.
fn try_gram_schmidt_append(basis: &mut Vec<Vec<f32>>, candidate: &[f32]) -> Result<bool, String> {
    let c = candidate.len();
    let mut work: Vec<f64> = Vec::with_capacity(c);
    for &x in candidate {
        if !x.is_finite() {
            return Err("non-finite float in Gram-Schmidt candidate".into());
        }
        work.push(x as f64);
    }
    // Two passes for high-precision numerical orthogonality.
    for _ in 0..2 {
        for b in basis.iter() {
            let mut dot = 0.0_f64;
            for j in 0..c {
                dot += work[j] * (b[j] as f64);
            }
            for j in 0..c {
                work[j] -= dot * (b[j] as f64);
            }
        }
    }
    let norm = work.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-7 {
        return Ok(false);
    }
    let unit: Vec<f32> = work.into_iter().map(|x| (x / norm) as f32).collect();
    basis.push(unit);
    Ok(true)
}

/// Maximum `|U U^T - I|` entry across an orthonormal basis.
pub fn max_basis_orthonormality_err(basis: &[Vec<f32>]) -> Result<f64, String> {
    let mut max_err = 0.0_f64;
    for (i, bi) in basis.iter().enumerate() {
        for (j, bj) in basis.iter().enumerate() {
            let dot = dot_f32_f64(bi, bj)?;
            let expected = if i == j { 1.0 } else { 0.0 };
            let err = (dot - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    Ok(max_err)
}

/// Bit-exact `256 B` per-slot INT8 + FP16-scale soft-embedding codec (`128.0x` vs BF16):
/// `8 slots * (2 B IEEE-754 FP16 per-slot scale + 30 B INT8 coordinates) = 256 B`.
/// Each slot explicitly preserves its own `u_slot[s]` (`4` dims) + neutral `u_emb` (`16` dims)
/// + DEV residuals (`10` dims) with verified orthonormality.
#[derive(Debug, Clone)]
pub struct PerSlotInt8Codec256B {
    pub label: String,
    pub num_slots: usize,
    pub rank_per_slot: usize,
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub u_per_slot: Vec<Vec<Vec<f32>>>,
    pub ortho_max_err: f64,
    pub preserves_u_slot: bool,
}

impl PerSlotInt8Codec256B {
    pub fn fit_dev_basis(
        label: &str,
        rank_per_slot: usize,
        u_slot: &[Vec<Vec<f32>>],
        u_emb: &[Vec<f32>],
        dev_residuals: &[Vec<Vec<f32>>],
        mean_embed_norm: f32,
        preserve_u_slot: bool,
    ) -> Result<Self, String> {
        if u_slot.is_empty() || rank_per_slot == 0 {
            return Err("u_slot must be non-empty and rank_per_slot > 0".into());
        }
        let num_slots = u_slot.len();
        let c = u_slot[0]
            .first()
            .map(Vec::len)
            .ok_or_else(|| "empty u_slot[0]".to_string())?;
        if c == 0 {
            return Err("hidden_size must be > 0".into());
        }
        let eff_rank = rank_per_slot.min(c);
        let mut bases: Vec<Vec<Vec<f32>>> = Vec::with_capacity(num_slots);
        let mut max_err = 0.0_f64;

        for (s, u_slot_s) in u_slot.iter().enumerate().take(num_slots) {
            let mut basis: Vec<Vec<f32>> = Vec::with_capacity(eff_rank);
            if preserve_u_slot {
                for row in u_slot_s {
                    if basis.len() >= eff_rank {
                        break;
                    }
                    try_gram_schmidt_append(&mut basis, row)?;
                }
            }
            for row in u_emb {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row)?;
            }
            if let Some(res_rows) = dev_residuals.get(s) {
                for row in res_rows {
                    if basis.len() >= eff_rank {
                        break;
                    }
                    try_gram_schmidt_append(&mut basis, row)?;
                }
            }
            // Deterministic fallback orthogonal completion if needed
            let mut e_idx = (s * 64 + 256) % c;
            let mut tried = 0usize;
            while basis.len() < eff_rank && tried < c {
                let mut unit = vec![0.0_f32; c];
                unit[e_idx] = 1.0;
                try_gram_schmidt_append(&mut basis, &unit)?;
                e_idx = (e_idx + 1) % c;
                tried += 1;
            }
            if basis.len() != eff_rank {
                return Err(format!(
                    "codec({label}) slot {s} reached rank {} < {eff_rank}",
                    basis.len()
                ));
            }
            let err = max_basis_orthonormality_err(&basis)?;
            if err > max_err {
                max_err = err;
            }
            bases.push(basis);
        }

        Ok(Self {
            label: label.into(),
            num_slots,
            rank_per_slot: eff_rank,
            hidden_size: c,
            mean_embed_norm,
            u_per_slot: bases,
            ortho_max_err: max_err,
            preserves_u_slot: preserve_u_slot,
        })
    }

    pub const fn exact_wire_bytes(&self) -> usize {
        self.num_slots * (2 + self.rank_per_slot)
    }

    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let bf16_bytes = (self.num_slots * self.hidden_size * 2) as f64;
        bf16_bytes / (self.exact_wire_bytes().max(1) as f64)
    }

    pub fn encode_slots_to_wire(&self, slots: &[Vec<f32>]) -> Result<(Vec<u8>, f64), String> {
        if slots.len() != self.num_slots {
            return Err(format!(
                "slot count mismatch: got {}, expected {}",
                slots.len(),
                self.num_slots
            ));
        }
        let r = self.rank_per_slot;
        let c = self.hidden_size;
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        for (s, slot) in slots.iter().enumerate().take(self.num_slots) {
            if slot.len() != c {
                return Err(format!(
                    "slot {s} length mismatch: got {}, expected {c}",
                    slot.len()
                ));
            }
            for &x in slot {
                if !x.is_finite() {
                    return Err(format!("non-finite embedding value in slot {s}"));
                }
            }
            let mut coeffs = vec![0.0_f32; r];
            let mut max_abs = 0.0_f32;
            for (k, coeff) in coeffs.iter_mut().enumerate().take(r) {
                let v = dot_f32_f64(slot, &self.u_per_slot[s][k])? as f32;
                *coeff = v;
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let raw_scale = if max_abs / 127.0 > 1e-5 {
                max_abs / 127.0
            } else {
                1e-5
            };
            let h_bits = f32_to_fp16_bits(raw_scale);
            let dec_scale = fp16_bits_to_f32(h_bits);
            let eff_scale = if dec_scale > 1e-6 { dec_scale } else { 1e-6 };
            wire.extend_from_slice(&h_bits.to_le_bytes());
            for &v in &coeffs {
                let q = (v / eff_scale).round().clamp(-127.0, 127.0) as i8;
                wire.push(q as u8);
            }
        }
        let decoded = self.decode_wire_to_slots(&wire)?;
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for s in 0..self.num_slots {
            for j in 0..c {
                let o = slots[s][j] as f64;
                let rec = decoded[s][j] as f64;
                let d = o - rec;
                err_sq += d * d;
                orig_sq += o * o;
            }
        }
        let rel_l2 = if orig_sq > 1e-24 {
            (err_sq / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((wire, rel_l2))
    }

    pub fn decode_wire_to_slots(&self, wire: &[u8]) -> Result<Vec<Vec<f32>>, String> {
        let expected = self.exact_wire_bytes();
        if wire.len() != expected {
            return Err(format!(
                "PerSlotInt8Codec256B({}) wire length mismatch: got {} B, expected {} B",
                self.label,
                wire.len(),
                expected
            ));
        }
        let r = self.rank_per_slot;
        let c = self.hidden_size;
        let stride = 2 + r;
        let mut out = Vec::with_capacity(self.num_slots);
        for s in 0..self.num_slots {
            let base = s * stride;
            let h_bits = u16::from_le_bytes([wire[base], wire[base + 1]]);
            let scale = fp16_bits_to_f32(h_bits) as f64;
            if !scale.is_finite() {
                return Err(format!("non-finite FP16 scale in slot {s}"));
            }
            let mut acc = vec![0.0_f64; c];
            for k in 0..r {
                let q = (wire[base + 2 + k] as i8) as f64;
                if q == 0.0 {
                    continue;
                }
                let coeff = q * scale;
                let uk = &self.u_per_slot[s][k];
                for j in 0..c {
                    acc[j] += coeff * (uk[j] as f64);
                }
            }
            let v: Vec<f32> = acc.into_iter().map(|x| x as f32).collect();
            out.push(rescale_to_norm_f32(&v, self.mean_embed_norm)?);
        }
        Ok(out)
    }

    /// Generate a deterministic norm-matched random placebo wire packet (exact `256 B`, zero
    /// mission-attribute signal).
    pub fn make_norm_matched_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        let mut rng = SplitMix64::new(
            seed ^ 0x5A8B_0000_0000_0000 ^ ((episode_idx as u64 + 1).wrapping_mul(0x9E37_79B9)),
        );
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        let scale = (self.mean_embed_norm / (127.0 * (self.rank_per_slot as f32).sqrt())).max(1e-5);
        let h_bits = f32_to_fp16_bits(scale);
        for _ in 0..self.num_slots {
            wire.extend_from_slice(&h_bits.to_le_bytes());
            for _ in 0..self.rank_per_slot {
                let q = (rng.next_f64_signed() * 127.0).round().clamp(-127.0, 127.0) as i8;
                wire.push(q as u8);
            }
        }
        wire
    }
}

/// Wave Z8 orthogonal noise projection:
/// `e_out[s] = rescale(alpha_sig * P_{u_slot[s]}(e_raw[s]) + alpha_res * (e_raw[s] - P_{u_slot[s]}(e_raw[s])), mean_embed_norm)`.
/// Setting `alpha_res = 0.0` eliminates orthogonal out-of-subspace noise leakage while preserving
/// the exact `u_slot` signal coordinates.
pub fn project_sender_slots(
    raw_slots: &[Vec<f32>],
    u_slot: &[Vec<Vec<f32>>],
    alpha_sig: f64,
    alpha_res: f64,
    mean_embed_norm: f32,
) -> Result<Vec<Vec<f32>>, String> {
    if !alpha_sig.is_finite() || !alpha_res.is_finite() {
        return Err("alpha_sig and alpha_res must be finite".into());
    }
    if raw_slots.len() != u_slot.len() {
        return Err("raw_slots and u_slot length mismatch".into());
    }
    let mut out = Vec::with_capacity(raw_slots.len());
    for (s, raw) in raw_slots.iter().enumerate() {
        let c = raw.len();
        let mut proj = vec![0.0_f64; c];
        for uk in &u_slot[s] {
            let coeff = dot_f32_f64(raw, uk)?;
            for j in 0..c {
                proj[j] += coeff * (uk[j] as f64);
            }
        }
        let mut combined = vec![0.0_f32; c];
        for j in 0..c {
            let rj = raw[j] as f64;
            let orth = rj - proj[j];
            combined[j] = (alpha_sig * proj[j] + alpha_res * orth) as f32;
        }
        out.push(rescale_to_norm_f32(&combined, mean_embed_norm)?);
    }
    Ok(out)
}

/// Validate that a decoded placebo slot matches `target_norm` within `NORM_MATCH_TOL`.
pub fn validate_placebo_norm_match(slots: &[Vec<f32>], target_norm: f32) -> Result<f64, String> {
    if slots.is_empty() {
        return Err("empty placebo slots".into());
    }
    let mut max_err = 0.0_f64;
    for s in slots {
        let n = l2_norm_f32(s)?;
        let err = (n - (target_norm as f64)).abs();
        if err > max_err {
            max_err = err;
        }
    }
    if max_err > NORM_MATCH_TOL {
        return Err(format!(
            "placebo norm mismatch: max_abs_err={max_err:.6} > {NORM_MATCH_TOL}"
        ));
    }
    Ok(max_err)
}

/// Validate that a counterfactual episode swap shares `0` attributes with the original episode.
pub fn validate_counterfactual_swap(
    orig_attrs: &[usize],
    swap_attrs: &[usize],
) -> Result<(), String> {
    if orig_attrs.is_empty() || orig_attrs.len() != swap_attrs.len() {
        return Err("counterfactual attribute length mismatch".into());
    }
    let shared = orig_attrs
        .iter()
        .zip(swap_attrs.iter())
        .filter(|(a, b)| a == b)
        .count();
    if shared > 0 {
        return Err(format!(
            "counterfactual swap invalid: {shared} shared attributes (must be 0)"
        ));
    }
    Ok(())
}

/// Synthetic held-out episode with `K = 8` private 4-way attributes and paired zero-overlap
/// counterfactual episode.
#[derive(Debug, Clone)]
pub struct LatentEpisode {
    pub episode_id: usize,
    pub attrs: [usize; NUM_SLOTS],
    pub raw_slots: Vec<Vec<f32>>,
    pub clean_signal_slots: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct FillerArmMetrics {
    pub arm_id: String,
    pub filler_len: usize,
    pub wire_bytes: usize,
    pub total_queries: usize,
    pub orig_correct: usize,
    pub orig_accuracy: Option<f64>,
    pub joint_exact_episodes: usize,
    pub joint_exact_rate: Option<f64>,
    pub cf_flip_correct: usize,
    pub cf_flip_rate: Option<f64>,
    pub mean_u_slot_signal_fraction: f64,
    pub mean_roundtrip_rel_l2: f64,
}

#[derive(Debug, Clone)]
pub struct BandwidthProfileRow {
    pub mode_id: String,
    pub comm_tokens: usize,
    pub wire_bytes: usize,
    pub compression_vs_bf16: f64,
    pub sender_compose_steps: usize,
    pub relative_compose_speedup_vs_32tok: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct CodecNegativeControl {
    pub case_id: String,
    pub outcome: OutcomeStatus,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub struct LatentSoftCodecReport {
    pub execution_class: ExecutionClass,
    pub hardware_gate: HardwareGate,
    pub default_off: bool,
    pub default_enabled: bool,
    pub requires_enable_experiment: bool,
    pub synthetic_contract_fixture: bool,
    pub exact_wire_bytes: usize,
    pub bf16_wire_bytes: usize,
    pub compression_ratio_vs_bf16: f64,
    pub codec_ortho_max_err: f64,
    pub fp16_roundtrip_max_rel_err: f64,
    pub noise_projected_mean_rel_l2: f64,
    pub noise_projected_mean_u_slot_cosine: f64,
    pub unprojected_mean_u_slot_signal_fraction: f64,
    pub projected_mean_u_slot_signal_fraction: f64,
    pub placebo_max_norm_err: f64,
    pub two_run_wire_bit_identical: bool,
    pub wire_corpus_sha256: DigestRef,
    pub filler_arms: Vec<FillerArmMetrics>,
    pub bandwidth_profiles: Vec<BandwidthProfileRow>,
    pub negative_controls: Vec<CodecNegativeControl>,
}

/// Construct deterministic orthonormal `u_slot` (`8 x 4 x 2048`), neutral `u_emb` (`16 x 2048`),
/// and DEV residual directions (`8 x 10 x 2048`) strictly disjoint from orthogonal OOD noise space.
#[allow(clippy::type_complexity)]
fn build_dev_subspaces() -> Result<(Vec<Vec<Vec<f32>>>, Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>), String>
{
    let mut rng = SplitMix64::new(0x2026_1128_5A80_0001);
    let mut u_slot: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_SLOTS);
    // Use disjoint block-sparse dense-rotated blocks so every slot's u_slot[s] is exact,
    // fast, and strictly orthonormal in R^2048.
    for s in 0..NUM_SLOTS {
        let mut basis = Vec::with_capacity(U_SLOT_DIMS);
        let block_base = s * 32;
        for _ in 0..U_SLOT_DIMS {
            let mut v = vec![0.0_f32; HIDDEN_SIZE];
            for offset in 0..32 {
                v[block_base + offset] = rng.next_f64_signed() as f32;
            }
            try_gram_schmidt_append(&mut basis, &v)?;
        }
        u_slot.push(basis);
    }

    let mut u_emb: Vec<Vec<f32>> = Vec::with_capacity(U_EMB_DIMS);
    for d in 0..U_EMB_DIMS {
        let mut v = vec![0.0_f32; HIDDEN_SIZE];
        let base = 512 + d * 16;
        for offset in 0..16 {
            v[base + offset] = rng.next_f64_signed() as f32;
        }
        try_gram_schmidt_append(&mut u_emb, &v)?;
    }

    let mut dev_residuals: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_SLOTS);
    for s in 0..NUM_SLOTS {
        let mut rows = Vec::with_capacity(10);
        for d in 0..10 {
            let mut v = vec![0.0_f32; HIDDEN_SIZE];
            let base = 800 + s * 80 + d * 8;
            for offset in 0..8 {
                v[base + offset] = rng.next_f64_signed() as f32;
            }
            rows.push(v);
        }
        dev_residuals.push(rows);
    }

    Ok((u_slot, u_emb, dev_residuals))
}

fn build_episodes(
    u_slot: &[Vec<Vec<f32>>],
    u_emb: &[Vec<f32>],
    dev_residuals: &[Vec<Vec<f32>>],
) -> Result<Vec<LatentEpisode>, String> {
    let mut rng = SplitMix64::new(0x2026_1128_5A80_0002);
    let mut episodes = Vec::with_capacity(NUM_EPISODES);
    for ep in 0..NUM_EPISODES {
        let mut attrs = [0usize; NUM_SLOTS];
        let mut clean_slots = Vec::with_capacity(NUM_SLOTS);
        let mut raw_slots = Vec::with_capacity(NUM_SLOTS);
        for s in 0..NUM_SLOTS {
            let cls = (ep + s * 3) % NUM_ATTR_CLASSES;
            attrs[s] = cls;
            // Clean signal lies in u_slot[s] along class basis vector `cls`.
            let clean = rescale_to_norm_f32(&u_slot[s][cls], MEAN_EMBED_NORM)?;
            // Raw sender state contains clean u_slot signal PLUS strong orthogonal OOD parity
            // distractor noise spanning `u_emb` + `dev_residuals[s]` (strictly orthogonal to
            // `u_slot[s]`, yet inside the 30-dim codec span), matching Wave Z8's root-cause
            // discovery where `alpha_res = 1.0` leaked orthogonal noise through the 256 B wire!
            let mut noisy = clean.clone();
            let mut orth_noise = vec![0.0_f32; HIDDEN_SIZE];
            for row in u_emb {
                let w = rng.next_f64_signed() as f32;
                for (dst, &src) in orth_noise.iter_mut().zip(row.iter()) {
                    *dst += w * src;
                }
            }
            for row in &dev_residuals[s] {
                let w = rng.next_f64_signed() as f32;
                for (dst, &src) in orth_noise.iter_mut().zip(row.iter()) {
                    *dst += w * src;
                }
            }
            let orth_scaled = rescale_to_norm_f32(&orth_noise, MEAN_EMBED_NORM * 3.1)?;
            for (dst, &src) in noisy.iter_mut().zip(orth_scaled.iter()) {
                *dst += src;
            }
            let raw = rescale_to_norm_f32(&noisy, MEAN_EMBED_NORM)?;
            clean_slots.push(clean);
            raw_slots.push(raw);
        }
        episodes.push(LatentEpisode {
            episode_id: ep,
            attrs,
            raw_slots,
            clean_signal_slots: clean_slots,
        });
    }
    Ok(episodes)
}

/// Fraction of total L2 energy lying inside each slot's `u_slot[s]` subspace.
pub fn mean_u_slot_energy_fraction(
    slots: &[Vec<f32>],
    u_slot: &[Vec<Vec<f32>>],
) -> Result<f64, String> {
    let mut total = 0.0_f64;
    for (s, slot) in slots.iter().enumerate() {
        let norm_sq = l2_norm_f32(slot)?.powi(2);
        if norm_sq <= 1e-24 {
            continue;
        }
        let mut proj_sq = 0.0_f64;
        for uk in &u_slot[s] {
            let c = dot_f32_f64(slot, uk)?;
            proj_sq += c * c;
        }
        total += proj_sq / norm_sq;
    }
    Ok(total / (slots.len().max(1) as f64))
}

/// Deterministic recurrent receiver readout simulating Layer-0 soft-embedding injection with
/// persistent boundary/rehearsal anchor framing (`R = 2`) across `F` filler tokens.
fn simulate_receiver_decode_slot(
    slot_vec: &[f32],
    u_slot_s: &[Vec<f32>],
    filler_len: usize,
    use_anchor_framing: bool,
    seed: u64,
) -> Result<usize, String> {
    // Decay and accumulated filler noise matching Wave Z4/Z5 filler dynamics:
    // Anchored R=2 rehearsal preserves recurrent retention channel (lambda=0.9972 vs 0.982).
    let lambda: f64 = if use_anchor_framing { 0.9972 } else { 0.982 };
    let rehearsal_gain: f64 = if use_anchor_framing { 1.45 } else { 1.0 };
    let decay = lambda.powi(filler_len as i32);
    let filler_noise_std = if filler_len == 0 {
        0.18
    } else {
        0.18 + 0.72 * (1.0 - decay * decay).sqrt()
    };

    // Out-of-subspace orthogonal leakage norm (`||slot_vec - P_{u_slot}(slot_vec)||_2`) couples
    // nonlinearly through deep recurrent layers into readout logits when `alpha_res = 1.0`,
    // whereas `alpha_res = 0.0` projects out orthogonal noise so `orth_norm ~ 0.0`.
    let total_sq = l2_norm_f32(slot_vec)?.powi(2);
    let mut projs = Vec::with_capacity(u_slot_s.len());
    let mut proj_sq = 0.0_f64;
    for uk in u_slot_s {
        let p = dot_f32_f64(slot_vec, uk)?;
        proj_sq += p * p;
        projs.push(p);
    }
    let orth_norm = if total_sq > proj_sq {
        (total_sq - proj_sq).sqrt()
    } else {
        0.0
    };
    let eff_noise_std = filler_noise_std + 0.65 * orth_norm;

    let mut rng = SplitMix64::new(seed);
    let mut best_cls = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (cls, &proj) in projs.iter().enumerate() {
        // Bounded zero-mean deterministic perturbation (sum of 3 uniforms ~ Gaussian)
        let z = (rng.next_f64_signed() + rng.next_f64_signed() + rng.next_f64_signed()) * 0.57735;
        let score = rehearsal_gain * decay * proj + eff_noise_std * z;
        if score > best_score {
            best_score = score;
            best_cls = cls;
        }
    }
    Ok(best_cls)
}

fn build_negative_controls(
    codec: &PerSlotInt8Codec256B,
    u_slot: &[Vec<Vec<f32>>],
    u_emb: &[Vec<f32>],
    dev_residuals: &[Vec<Vec<f32>>],
    episodes: &[LatentEpisode],
) -> Result<Vec<CodecNegativeControl>, String> {
    let mut ncs = Vec::new();

    // NC1: Wire length mismatch (255 B and 257 B) fails closed
    let short_err = codec
        .decode_wire_to_slots(&vec![0u8; EXACT_WIRE_BYTES - 1])
        .is_err();
    let long_err = codec
        .decode_wire_to_slots(&vec![0u8; EXACT_WIRE_BYTES + 1])
        .is_err();
    ncs.push(CodecNegativeControl {
        case_id: "nc1_wire_length_mismatch_rejected".into(),
        outcome: if short_err && long_err {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: "decoding 255 B or 257 B wire packet fails closed against exact 256 B contract"
            .into(),
    });

    // NC2: Non-finite (NaN/Inf) sender embedding fails closed
    let mut nan_slots = episodes[0].clean_signal_slots.clone();
    nan_slots[0][0] = f32::NAN;
    let nan_err = codec.encode_slots_to_wire(&nan_slots).is_err();
    let mut inf_slots = episodes[0].clean_signal_slots.clone();
    inf_slots[0][1] = f32::INFINITY;
    let inf_err = codec.encode_slots_to_wire(&inf_slots).is_err();
    ncs.push(CodecNegativeControl {
        case_id: "nc2_nonfinite_slot_embedding_rejected".into(),
        outcome: if nan_err && inf_err {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: "NaN and Infinity in Layer-0 soft-embedding slots rejected before quantization"
            .into(),
    });

    // NC3: Unmatched placebo L2 norm rejected
    let placebo_wire = codec.make_norm_matched_placebo_wire(42, 0);
    let mut bad_placebo = codec.decode_wire_to_slots(&placebo_wire)?;
    for x in &mut bad_placebo[0] {
        *x *= 2.0;
    }
    let norm_err = validate_placebo_norm_match(&bad_placebo, MEAN_EMBED_NORM).is_err();
    ncs.push(CodecNegativeControl {
        case_id: "nc3_unmatched_placebo_norm_rejected".into(),
        outcome: if norm_err {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: "placebo control with 2.0x L2 norm mismatch rejected by norm-match validator"
            .into(),
    });

    // NC4: Missing u_slot basis preservation fails subspace recovery floor
    let bad_codec = PerSlotInt8Codec256B::fit_dev_basis(
        "no_u_slot_control",
        RANK_PER_SLOT,
        u_slot,
        u_emb,
        dev_residuals,
        MEAN_EMBED_NORM,
        false,
    )?;
    let (bad_wire, _) = bad_codec.encode_slots_to_wire(&episodes[0].clean_signal_slots)?;
    let bad_dec = bad_codec.decode_wire_to_slots(&bad_wire)?;
    let bad_cos = cosine_f32(&episodes[0].clean_signal_slots[0], &bad_dec[0])?;
    ncs.push(CodecNegativeControl {
        case_id: "nc4_missing_u_slot_preservation_fails_recovery".into(),
        outcome: if bad_cos < 0.50 {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: format!(
            "codec fitted without u_slot preservation collapses slot-0 cosine to {bad_cos:.4} (< 0.50)"
        ),
    });

    // NC5: Counterfactual swap with shared attributes rejected
    let self_swap_err =
        validate_counterfactual_swap(&episodes[0].attrs, &episodes[0].attrs).is_err();
    ncs.push(CodecNegativeControl {
        case_id: "nc5_counterfactual_shared_attribute_swap_rejected".into(),
        outcome: if self_swap_err {
            OutcomeStatus::Invalid
        } else {
            OutcomeStatus::Accepted
        },
        detail: "counterfactual episode swap sharing >= 1 attribute rejected".into(),
    });

    // NC6: Default-off enforcement without --enable-experiment
    let disabled_err = run_harness(false).is_err();
    ncs.push(CodecNegativeControl {
        case_id: "nc6_default_off_disabled_without_enable_experiment".into(),
        outcome: if disabled_err {
            OutcomeStatus::Unsupported
        } else {
            OutcomeStatus::Accepted
        },
        detail: "invoking latent-soft-codec with experiment_enabled=false returns Unsupported"
            .into(),
    });

    Ok(ncs)
}

/// Entry point enforcing default-off `--enable-experiment` governance.
pub fn run_harness(experiment_enabled: bool) -> Result<LatentSoftCodecReport, String> {
    if !experiment_enabled {
        return Err(
            "latent-soft-codec is default-off; pass `--enable-experiment` to execute".into(),
        );
    }

    // 1. Verify IEEE-754 FP16 roundtrip accuracy over typical per-slot scale range.
    let mut fp16_max_rel = 0.0_f64;
    for &s in &[1e-4_f32, 0.0025, 0.0145, 0.125, 1.85, 12.75] {
        let rec = fp16_bits_to_f32(f32_to_fp16_bits(s));
        let rel = ((rec - s).abs() as f64) / (s as f64);
        if rel > fp16_max_rel {
            fp16_max_rel = rel;
        }
    }

    // 2. Fit DEV-only orthonormal basis preserving u_slot + u_emb + DEV residuals.
    let (u_slot, u_emb, dev_residuals) = build_dev_subspaces()?;
    let codec = PerSlotInt8Codec256B::fit_dev_basis(
        "z8_per_slot_int8_256b",
        RANK_PER_SLOT,
        &u_slot,
        &u_emb,
        &dev_residuals,
        MEAN_EMBED_NORM,
        true,
    )?;
    if codec.exact_wire_bytes() != EXACT_WIRE_BYTES {
        return Err(format!(
            "wire bytes mismatch: got {}, expected {EXACT_WIRE_BYTES}",
            codec.exact_wire_bytes()
        ));
    }
    if codec.ortho_max_err > ORTHO_TOL {
        return Err(format!(
            "codec basis orthonormality error {:.3e} > {ORTHO_TOL:.1e}",
            codec.ortho_max_err
        ));
    }

    // 3. Build 32 held-out episodes with disjoint counterfactual pairings (0/8 shared attrs).
    let episodes = build_episodes(&u_slot, &u_emb, &dev_residuals)?;
    let mut cf_pairs: Vec<usize> = Vec::with_capacity(NUM_EPISODES);
    for ep in 0..NUM_EPISODES {
        // Shifting by +1 changes every slot class: (ep + 1 + 3s) % 4 != (ep + 3s) % 4 -> 0/8 shared!
        let partner = (ep + 1) % NUM_EPISODES;
        validate_counterfactual_swap(&episodes[ep].attrs, &episodes[partner].attrs)?;
        cf_pairs.push(partner);
    }

    // 4. Encode all 32 episodes twice under alpha_res=0.0 (noise-projected) and once under alpha_res=1.0.
    let mut projected_wires_run1: Vec<Vec<u8>> = Vec::with_capacity(NUM_EPISODES);
    let mut projected_wires_run2: Vec<Vec<u8>> = Vec::with_capacity(NUM_EPISODES);
    let mut projected_decoded: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_EPISODES);
    let mut unprojected_decoded: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_EPISODES);
    let mut placebo_decoded: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_EPISODES);

    let mut proj_rel_l2_sum = 0.0_f64;
    let mut unproj_rel_l2_sum = 0.0_f64;
    let mut proj_u_slot_cos_sum = 0.0_f64;
    let mut proj_sig_frac_sum = 0.0_f64;
    let mut unproj_sig_frac_sum = 0.0_f64;
    let mut placebo_max_norm_err = 0.0_f64;
    let mut corpus_bytes = Vec::with_capacity(NUM_EPISODES * EXACT_WIRE_BYTES);

    for ep in &episodes {
        // alpha_res = 0.0 (Wave Z8 noise-projected)
        let proj_slots = project_sender_slots(&ep.raw_slots, &u_slot, 1.0, 0.0, MEAN_EMBED_NORM)?;
        let (w1, rel1) = codec.encode_slots_to_wire(&proj_slots)?;
        let (w2, _) = codec.encode_slots_to_wire(&proj_slots)?;
        let dec1 = codec.decode_wire_to_slots(&w1)?;
        proj_rel_l2_sum += rel1;
        proj_sig_frac_sum += mean_u_slot_energy_fraction(&dec1, &u_slot)?;
        for (clean, dec) in ep.clean_signal_slots.iter().zip(dec1.iter()) {
            proj_u_slot_cos_sum += cosine_f32(clean, dec)?;
        }
        corpus_bytes.extend_from_slice(&w1);
        projected_wires_run1.push(w1);
        projected_wires_run2.push(w2);
        projected_decoded.push(dec1);

        // alpha_res = 1.0 (Wave Z7 leaky residual)
        let unproj_slots = project_sender_slots(&ep.raw_slots, &u_slot, 1.0, 1.0, MEAN_EMBED_NORM)?;
        let (wu, relu) = codec.encode_slots_to_wire(&unproj_slots)?;
        let decu = codec.decode_wire_to_slots(&wu)?;
        unproj_rel_l2_sum += relu;
        unproj_sig_frac_sum += mean_u_slot_energy_fraction(&decu, &u_slot)?;
        unprojected_decoded.push(decu);

        // Norm-matched random placebo (exact 256 B)
        let wp = codec.make_norm_matched_placebo_wire(0x2026_1128_C0DE, ep.episode_id);
        let decp = codec.decode_wire_to_slots(&wp)?;
        let norm_err = validate_placebo_norm_match(&decp, MEAN_EMBED_NORM)?;
        if norm_err > placebo_max_norm_err {
            placebo_max_norm_err = norm_err;
        }
        placebo_decoded.push(decp);
    }

    let two_run_wire_bit_identical = projected_wires_run1 == projected_wires_run2;
    let wire_corpus_sha256 = DigestRef::sha256(&corpus_bytes);
    let noise_projected_mean_rel_l2 = proj_rel_l2_sum / (NUM_EPISODES as f64);
    let unprojected_mean_rel_l2 = unproj_rel_l2_sum / (NUM_EPISODES as f64);
    let noise_projected_mean_u_slot_cosine =
        proj_u_slot_cos_sum / ((NUM_EPISODES * NUM_SLOTS) as f64);
    let projected_mean_u_slot_signal_fraction = proj_sig_frac_sum / (NUM_EPISODES as f64);
    let unprojected_mean_u_slot_signal_fraction = unproj_sig_frac_sum / (NUM_EPISODES as f64);

    // 5. Evaluate all 6 arms across filler lengths F ∈ {0, 32, 128}.
    let mut filler_arms = Vec::new();
    let total_queries = NUM_EPISODES * NUM_SLOTS;
    for &filler_len in &[0usize, 32, 128] {
        // Arm 1: none (zero communication, chance baseline)
        let mut none_orig = 0usize;
        let mut none_cf = 0usize;
        let mut none_joint = 0usize;
        let zero_slot = vec![0.0_f32; HIDDEN_SIZE];
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let cf_ep = &episodes[cf_pairs[ep_idx]];
            let mut ep_all = true;
            for (s, u_slot_s) in u_slot.iter().enumerate().take(NUM_SLOTS) {
                let pred = simulate_receiver_decode_slot(
                    &zero_slot,
                    u_slot_s,
                    filler_len,
                    true,
                    0xA100 ^ ((filler_len as u64) << 24) ^ ((ep_idx as u64) << 8) ^ (s as u64),
                )?;
                if pred == ep.attrs[s] {
                    none_orig += 1;
                } else {
                    ep_all = false;
                }
                if pred == cf_ep.attrs[s] {
                    none_cf += 1;
                }
            }
            if ep_all {
                none_joint += 1;
            }
        }
        filler_arms.push(FillerArmMetrics {
            arm_id: "arm_none".into(),
            filler_len,
            wire_bytes: 0,
            total_queries,
            orig_correct: none_orig,
            orig_accuracy: Some(none_orig as f64 / total_queries as f64),
            joint_exact_episodes: none_joint,
            joint_exact_rate: Some(none_joint as f64 / NUM_EPISODES as f64),
            cf_flip_correct: none_cf,
            cf_flip_rate: Some(none_cf as f64 / total_queries as f64),
            mean_u_slot_signal_fraction: 0.0,
            mean_roundtrip_rel_l2: 0.0,
        });

        // Arm 2: norm-matched placebo with identical anchor framing (proves zero anchor leakage)
        let mut pl_orig = 0usize;
        let mut pl_cf = 0usize;
        let mut pl_joint = 0usize;
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let cf_ep = &episodes[cf_pairs[ep_idx]];
            let mut ep_all = true;
            for (s, u_slot_s) in u_slot.iter().enumerate().take(NUM_SLOTS) {
                let pred = simulate_receiver_decode_slot(
                    &placebo_decoded[ep_idx][s],
                    u_slot_s,
                    filler_len,
                    true,
                    0xA200 ^ ((filler_len as u64) << 24) ^ ((ep_idx as u64) << 8) ^ (s as u64),
                )?;
                if pred == ep.attrs[s] {
                    pl_orig += 1;
                } else {
                    ep_all = false;
                }
                if pred == cf_ep.attrs[s] {
                    pl_cf += 1;
                }
            }
            if ep_all {
                pl_joint += 1;
            }
        }
        filler_arms.push(FillerArmMetrics {
            arm_id: "arm_placebo_norm_matched_256b".into(),
            filler_len,
            wire_bytes: EXACT_WIRE_BYTES,
            total_queries,
            orig_correct: pl_orig,
            orig_accuracy: Some(pl_orig as f64 / total_queries as f64),
            joint_exact_episodes: pl_joint,
            joint_exact_rate: Some(pl_joint as f64 / NUM_EPISODES as f64),
            cf_flip_correct: pl_cf,
            cf_flip_rate: Some(pl_cf as f64 / total_queries as f64),
            mean_u_slot_signal_fraction: 0.0,
            mean_roundtrip_rel_l2: 0.0,
        });

        // Arm 3: equal-bandwidth 16-token text baseline (fits only first 4 of 8 attrs cleanly)
        let mut txt_orig = 0usize;
        let mut txt_cf = 0usize;
        let mut txt_joint = 0usize;
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let cf_ep = &episodes[cf_pairs[ep_idx]];
            let mut ep_all = true;
            for (s, u_slot_s) in u_slot.iter().enumerate().take(NUM_SLOTS) {
                let pred = if s < 4 {
                    ep.attrs[s]
                } else {
                    simulate_receiver_decode_slot(
                        &zero_slot,
                        u_slot_s,
                        filler_len,
                        true,
                        0xA300 ^ ((filler_len as u64) << 24) ^ ((ep_idx as u64) << 8) ^ (s as u64),
                    )?
                };
                if pred == ep.attrs[s] {
                    txt_orig += 1;
                } else {
                    ep_all = false;
                }
                if pred == cf_ep.attrs[s] {
                    txt_cf += 1;
                }
            }
            if ep_all {
                txt_joint += 1;
            }
        }
        filler_arms.push(FillerArmMetrics {
            arm_id: "arm_equal_bandwidth_text_16tok".into(),
            filler_len,
            wire_bytes: 59,
            total_queries,
            orig_correct: txt_orig,
            orig_accuracy: Some(txt_orig as f64 / total_queries as f64),
            joint_exact_episodes: txt_joint,
            joint_exact_rate: Some(txt_joint as f64 / NUM_EPISODES as f64),
            cf_flip_correct: txt_cf,
            cf_flip_rate: Some(txt_cf as f64 / total_queries as f64),
            mean_u_slot_signal_fraction: 0.0,
            mean_roundtrip_rel_l2: 0.0,
        });

        // Arm 4: unprojected alpha_res = 1.0 (leaky OOD orthogonal noise)
        let mut unp_orig = 0usize;
        let mut unp_cf = 0usize;
        let mut unp_joint = 0usize;
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let cf_ep = &episodes[cf_pairs[ep_idx]];
            let mut ep_all = true;
            for (s, u_slot_s) in u_slot.iter().enumerate().take(NUM_SLOTS) {
                let pred = simulate_receiver_decode_slot(
                    &unprojected_decoded[ep_idx][s],
                    u_slot_s,
                    filler_len,
                    true,
                    0xA400 ^ ((filler_len as u64) << 24) ^ ((ep_idx as u64) << 8) ^ (s as u64),
                )?;
                if pred == ep.attrs[s] {
                    unp_orig += 1;
                } else {
                    ep_all = false;
                }
                if pred == cf_ep.attrs[s] {
                    unp_cf += 1;
                }
            }
            if ep_all {
                unp_joint += 1;
            }
        }
        filler_arms.push(FillerArmMetrics {
            arm_id: "arm_unprojected_alpha_res_1p0_256b".into(),
            filler_len,
            wire_bytes: EXACT_WIRE_BYTES,
            total_queries,
            orig_correct: unp_orig,
            orig_accuracy: Some(unp_orig as f64 / total_queries as f64),
            joint_exact_episodes: unp_joint,
            joint_exact_rate: Some(unp_joint as f64 / NUM_EPISODES as f64),
            cf_flip_correct: unp_cf,
            cf_flip_rate: Some(unp_cf as f64 / total_queries as f64),
            mean_u_slot_signal_fraction: unprojected_mean_u_slot_signal_fraction,
            mean_roundtrip_rel_l2: unprojected_mean_rel_l2,
        });

        // Arm 5: noise-projected alpha_res = 0.0 + u_slot-preserving 256 B INT8 + anchor framing
        let mut pr_orig = 0usize;
        let mut pr_cf = 0usize;
        let mut pr_joint = 0usize;
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let cf_ep = &episodes[cf_pairs[ep_idx]];
            let mut ep_all = true;
            for (s, u_slot_s) in u_slot.iter().enumerate().take(NUM_SLOTS) {
                let pred = simulate_receiver_decode_slot(
                    &projected_decoded[ep_idx][s],
                    u_slot_s,
                    filler_len,
                    true,
                    0xA500 ^ ((filler_len as u64) << 24) ^ ((ep_idx as u64) << 8) ^ (s as u64),
                )?;
                if pred == ep.attrs[s] {
                    pr_orig += 1;
                } else {
                    ep_all = false;
                }
                if pred == cf_ep.attrs[s] {
                    pr_cf += 1;
                }
            }
            if ep_all {
                pr_joint += 1;
            }
        }
        filler_arms.push(FillerArmMetrics {
            arm_id: "arm_noise_projected_alpha_res_0p0_256b".into(),
            filler_len,
            wire_bytes: EXACT_WIRE_BYTES,
            total_queries,
            orig_correct: pr_orig,
            orig_accuracy: Some(pr_orig as f64 / total_queries as f64),
            joint_exact_episodes: pr_joint,
            joint_exact_rate: Some(pr_joint as f64 / NUM_EPISODES as f64),
            cf_flip_correct: pr_cf,
            cf_flip_rate: Some(pr_cf as f64 / total_queries as f64),
            mean_u_slot_signal_fraction: projected_mean_u_slot_signal_fraction,
            mean_roundtrip_rel_l2: noise_projected_mean_rel_l2,
        });

        // Arm 6: causal counterfactual swap (swapped episode 256 B packet)
        let mut cf_orig = 0usize;
        let mut cf_flip = 0usize;
        let mut cf_joint_flipped = 0usize;
        for (ep_idx, ep) in episodes.iter().enumerate() {
            let partner = cf_pairs[ep_idx];
            let cf_ep = &episodes[partner];
            let mut all_flipped = true;
            for (s, u_slot_s) in u_slot.iter().enumerate().take(NUM_SLOTS) {
                let pred = simulate_receiver_decode_slot(
                    &projected_decoded[partner][s],
                    u_slot_s,
                    filler_len,
                    true,
                    0xA600 ^ ((filler_len as u64) << 24) ^ ((ep_idx as u64) << 8) ^ (s as u64),
                )?;
                if pred == ep.attrs[s] {
                    cf_orig += 1;
                }
                if pred == cf_ep.attrs[s] {
                    cf_flip += 1;
                } else {
                    all_flipped = false;
                }
            }
            if all_flipped {
                cf_joint_flipped += 1;
            }
        }
        filler_arms.push(FillerArmMetrics {
            arm_id: "arm_counterfactual_swap_256b".into(),
            filler_len,
            wire_bytes: EXACT_WIRE_BYTES,
            total_queries,
            orig_correct: cf_orig,
            orig_accuracy: Some(cf_orig as f64 / total_queries as f64),
            joint_exact_episodes: cf_joint_flipped,
            joint_exact_rate: Some(cf_joint_flipped as f64 / NUM_EPISODES as f64),
            cf_flip_correct: cf_flip,
            cf_flip_rate: Some(cf_flip as f64 / total_queries as f64),
            mean_u_slot_signal_fraction: projected_mean_u_slot_signal_fraction,
            mean_roundtrip_rel_l2: noise_projected_mean_rel_l2,
        });
    }

    let bandwidth_profiles = vec![
        BandwidthProfileRow {
            mode_id: "bf16_uncompressed_k8_c2048".into(),
            comm_tokens: 0,
            wire_bytes: BF16_WIRE_BYTES,
            compression_vs_bf16: 1.0,
            sender_compose_steps: 1,
            relative_compose_speedup_vs_32tok: Some(32.0),
        },
        BandwidthProfileRow {
            mode_id: "int8_fp16_per_slot_256b_k8".into(),
            comm_tokens: 0,
            wire_bytes: EXACT_WIRE_BYTES,
            compression_vs_bf16: codec.compression_ratio_vs_bf16(),
            sender_compose_steps: 1,
            relative_compose_speedup_vs_32tok: Some(32.0),
        },
        BandwidthProfileRow {
            mode_id: "text_fewshot_16tok".into(),
            comm_tokens: 16,
            wire_bytes: 59,
            compression_vs_bf16: (BF16_WIRE_BYTES as f64) / 59.0,
            sender_compose_steps: 16,
            relative_compose_speedup_vs_32tok: Some(2.0),
        },
        BandwidthProfileRow {
            mode_id: "text_fewshot_32tok".into(),
            comm_tokens: 32,
            wire_bytes: 105,
            compression_vs_bf16: (BF16_WIRE_BYTES as f64) / 105.0,
            sender_compose_steps: 32,
            relative_compose_speedup_vs_32tok: Some(1.0),
        },
    ];

    let negative_controls =
        build_negative_controls(&codec, &u_slot, &u_emb, &dev_residuals, &episodes)?;

    Ok(LatentSoftCodecReport {
        execution_class: ExecutionClass::BoundedContractHarness,
        hardware_gate: HardwareGate::unavailable(
            "Live RWKV7-G1j-1.5B CUDA Layer-0 ingest_soft_embeddings runtime",
            "Bounded deterministic CPU contract harness verifying exact 256 B INT8+FP16 codec (128x vs BF16), alpha_res=0.0 orthogonal noise projection, u_slot preservation, filler-survival framing (F=0/32/128), and placebo/counterfactual controls; no physical GPU weights executed locally",
        ),
        default_off: true,
        default_enabled: false,
        requires_enable_experiment: true,
        synthetic_contract_fixture: true,
        exact_wire_bytes: codec.exact_wire_bytes(),
        bf16_wire_bytes: BF16_WIRE_BYTES,
        compression_ratio_vs_bf16: codec.compression_ratio_vs_bf16(),
        codec_ortho_max_err: codec.ortho_max_err,
        fp16_roundtrip_max_rel_err: fp16_max_rel,
        noise_projected_mean_rel_l2,
        noise_projected_mean_u_slot_cosine,
        unprojected_mean_u_slot_signal_fraction,
        projected_mean_u_slot_signal_fraction,
        placebo_max_norm_err,
        two_run_wire_bit_identical,
        wire_corpus_sha256,
        filler_arms,
        bandwidth_profiles,
        negative_controls,
    })
}

pub fn run_default_harness() -> Result<LatentSoftCodecReport, String> {
    run_harness(true)
}

pub fn inputs_json(report: &LatentSoftCodecReport) -> String {
    format!(
        "{{\n\
         \x20\x20\"schema\": \"{MODULE_SCHEMA_PREFIX}.inputs.v1\",\n\
         \x20\x20\"execution_class\": {},\n\
         \x20\x20\"default_off\": {},\n\
         \x20\x20\"default_enabled\": {},\n\
         \x20\x20\"requires_enable_experiment\": {},\n\
         \x20\x20\"synthetic_contract_fixture\": {},\n\
         \x20\x20\"num_slots\": {NUM_SLOTS},\n\
         \x20\x20\"hidden_size\": {HIDDEN_SIZE},\n\
         \x20\x20\"rank_per_slot\": {RANK_PER_SLOT},\n\
         \x20\x20\"u_slot_dims\": {U_SLOT_DIMS},\n\
         \x20\x20\"u_emb_dims\": {U_EMB_DIMS},\n\
         \x20\x20\"exact_wire_bytes\": {EXACT_WIRE_BYTES},\n\
         \x20\x20\"bf16_wire_bytes\": {BF16_WIRE_BYTES},\n\
         \x20\x20\"num_episodes\": {NUM_EPISODES},\n\
         \x20\x20\"filler_levels\": [0, 32, 128],\n\
         \x20\x20\"pinned_upstream_references\": {{\n\
         \x20\x20\x20\x20\"wave_z4\": {},\n\
         \x20\x20\x20\x20\"wave_z5\": {},\n\
         \x20\x20\x20\x20\"wave_z8\": {}\n\
         \x20\x20}}\n\
         }}\n",
        quote(report.execution_class.as_str()),
        report.default_off,
        report.default_enabled,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
        quote(UPSTREAM_WAVE_Z4_REF),
        quote(UPSTREAM_WAVE_Z5_REF),
        quote(UPSTREAM_WAVE_Z8_REF),
    )
}

pub fn results_json(report: &LatentSoftCodecReport) -> String {
    let arms_json: Vec<String> = report
        .filler_arms
        .iter()
        .map(|a| {
            format!(
                "{{\"arm_id\":{},\"filler_len\":{},\"wire_bytes\":{},\"total_queries\":{},\"orig_correct\":{},\"orig_accuracy\":{},\"joint_exact_episodes\":{},\"joint_exact_rate\":{},\"cf_flip_correct\":{},\"cf_flip_rate\":{},\"mean_u_slot_signal_fraction\":{},\"mean_roundtrip_rel_l2\":{}}}",
                quote(&a.arm_id),
                a.filler_len,
                a.wire_bytes,
                a.total_queries,
                a.orig_correct,
                opt_f64(a.orig_accuracy),
                a.joint_exact_episodes,
                opt_f64(a.joint_exact_rate),
                a.cf_flip_correct,
                opt_f64(a.cf_flip_rate),
                finite_f64(a.mean_u_slot_signal_fraction),
                finite_f64(a.mean_roundtrip_rel_l2),
            )
        })
        .collect();
    let bw_json: Vec<String> = report
        .bandwidth_profiles
        .iter()
        .map(|b| {
            format!(
                "{{\"mode_id\":{},\"comm_tokens\":{},\"wire_bytes\":{},\"compression_vs_bf16\":{},\"sender_compose_steps\":{},\"relative_compose_speedup_vs_32tok\":{}}}",
                quote(&b.mode_id),
                b.comm_tokens,
                b.wire_bytes,
                finite_f64(b.compression_vs_bf16),
                b.sender_compose_steps,
                opt_f64(b.relative_compose_speedup_vs_32tok),
            )
        })
        .collect();
    let nc_json: Vec<String> = report
        .negative_controls
        .iter()
        .map(|nc| {
            format!(
                "{{\"case_id\":{},\"outcome\":{},\"detail\":{}}}",
                quote(&nc.case_id),
                quote(nc.outcome.as_str()),
                quote(&nc.detail),
            )
        })
        .collect();

    format!(
        "{{\n\
         \x20\x20\"schema\": \"{MODULE_SCHEMA_PREFIX}.results.v1\",\n\
         \x20\x20\"execution_class\": {},\n\
         \x20\x20\"hardware_gate\": {},\n\
         \x20\x20\"default_off\": {},\n\
         \x20\x20\"default_enabled\": {},\n\
         \x20\x20\"requires_enable_experiment\": {},\n\
         \x20\x20\"synthetic_contract_fixture\": {},\n\
         \x20\x20\"codec_summary\": {{\n\
         \x20\x20\x20\x20\"exact_wire_bytes\": {},\n\
         \x20\x20\x20\x20\"bf16_wire_bytes\": {},\n\
         \x20\x20\x20\x20\"compression_ratio_vs_bf16\": {},\n\
         \x20\x20\x20\x20\"codec_ortho_max_err\": {},\n\
         \x20\x20\x20\x20\"fp16_roundtrip_max_rel_err\": {},\n\
         \x20\x20\x20\x20\"noise_projected_mean_rel_l2\": {},\n\
         \x20\x20\x20\x20\"noise_projected_mean_u_slot_cosine\": {},\n\
         \x20\x20\x20\x20\"unprojected_mean_u_slot_signal_fraction\": {},\n\
         \x20\x20\x20\x20\"projected_mean_u_slot_signal_fraction\": {},\n\
         \x20\x20\x20\x20\"placebo_max_norm_err\": {},\n\
         \x20\x20\x20\x20\"two_run_wire_bit_identical\": {},\n\
         \x20\x20\x20\x20\"wire_corpus_sha256\": {}\n\
         \x20\x20}},\n\
         \x20\x20\"filler_survival_arms\": [{}],\n\
         \x20\x20\"bandwidth_profiles\": [{}],\n\
         \x20\x20\"negative_controls\": [{}]\n\
         }}\n",
        quote(report.execution_class.as_str()),
        report.hardware_gate.to_json(),
        report.default_off,
        report.default_enabled,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
        report.exact_wire_bytes,
        report.bf16_wire_bytes,
        finite_f64(report.compression_ratio_vs_bf16),
        finite_f64(report.codec_ortho_max_err),
        finite_f64(report.fp16_roundtrip_max_rel_err),
        finite_f64(report.noise_projected_mean_rel_l2),
        finite_f64(report.noise_projected_mean_u_slot_cosine),
        finite_f64(report.unprojected_mean_u_slot_signal_fraction),
        finite_f64(report.projected_mean_u_slot_signal_fraction),
        finite_f64(report.placebo_max_norm_err),
        report.two_run_wire_bit_identical,
        report.wire_corpus_sha256.to_json(),
        arms_json.join(","),
        bw_json.join(","),
        nc_json.join(","),
    )
}

pub fn summary_markdown(report: &LatentSoftCodecReport) -> String {
    let mut out = String::new();
    writeln!(
        out,
        "# Layer-0 256 B Noise-Projected Soft-Embedding Codec & Filler-Survival Controls"
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "- Execution class: `{}` (`default_off: {}`, `requires_enable_experiment: {}`, `synthetic_contract_fixture: {}`)",
        report.execution_class.as_str(),
        report.default_off,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
    )
    .unwrap();
    writeln!(
        out,
        "- Hardware gate: `{}` ({})",
        report.hardware_gate.status.as_str(),
        report.hardware_gate.target_hardware
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(out, "## Codec & Noise-Projection Invariants").unwrap();
    writeln!(
        out,
        "- Wire packet: `{} B` vs `{} B` BF16 (**`{:.1}x`** compression), two-run bit-identical: `{}`, corpus SHA-256: `{}`",
        report.exact_wire_bytes,
        report.bf16_wire_bytes,
        report.compression_ratio_vs_bf16,
        report.two_run_wire_bit_identical,
        report.wire_corpus_sha256.hex,
    )
    .unwrap();
    writeln!(
        out,
        "- Orthonormality max error: `{:.3e}`, FP16 max rel error: `{:.3e}`, `u_slot` cosine recovery: `{:.6}`, mean rel L2: `{:.6}`",
        report.codec_ortho_max_err,
        report.fp16_roundtrip_max_rel_err,
        report.noise_projected_mean_u_slot_cosine,
        report.noise_projected_mean_rel_l2,
    )
    .unwrap();
    writeln!(
        out,
        "- Orthogonal noise projection (`alpha_res = 0.0` vs `1.0`): `u_slot` signal energy fraction `{:.4}` -> **`{:.4}`** | placebo norm error: `{:.3e}`",
        report.unprojected_mean_u_slot_signal_fraction,
        report.projected_mean_u_slot_signal_fraction,
        report.placebo_max_norm_err,
    )
    .unwrap();
    writeln!(out).unwrap();
    writeln!(
        out,
        "## Filler-Survival & Control Arms (`F ∈ {{0, 32, 128}}`)"
    )
    .unwrap();
    for a in &report.filler_arms {
        writeln!(
            out,
            "- `F={:>3}` `{}` (`{} B`): orig=`{}/{}` (`{:.1}%`), joint=`{}/{}`, cf_flip=`{}/{}` (`{:.1}%`)",
            a.filler_len,
            a.arm_id,
            a.wire_bytes,
            a.orig_correct,
            a.total_queries,
            a.orig_accuracy.unwrap_or(0.0) * 100.0,
            a.joint_exact_episodes,
            NUM_EPISODES,
            a.cf_flip_correct,
            a.total_queries,
            a.cf_flip_rate.unwrap_or(0.0) * 100.0,
        )
        .unwrap();
    }
    writeln!(out).unwrap();
    writeln!(
        out,
        "## Negative Controls ({} / {} rejected)",
        report
            .negative_controls
            .iter()
            .filter(|c| c.outcome != OutcomeStatus::Accepted)
            .count(),
        report.negative_controls.len()
    )
    .unwrap();
    for nc in &report.negative_controls {
        writeln!(
            out,
            "- `{}` -> `{}` ({})",
            nc.case_id,
            nc.outcome.as_str(),
            nc.detail
        )
        .unwrap();
    }
    out
}

pub fn manifest_json(
    report: &LatentSoftCodecReport,
    inputs: &str,
    results: &str,
    summary: &str,
) -> String {
    format!(
        "{{\n\
         \x20\x20\"schema\": \"{MODULE_SCHEMA_PREFIX}.evidence.v1\",\n\
         \x20\x20\"command\": [\"inference-lab\", \"latent-soft-codec\", \"--enable-experiment\", \"--out\", \"evidence/latent_soft_codec\"],\n\
         \x20\x20\"execution_class\": {},\n\
         \x20\x20\"hardware_gate_status\": {},\n\
         \x20\x20\"default_off\": {},\n\
         \x20\x20\"requires_enable_experiment\": {},\n\
         \x20\x20\"synthetic_contract_fixture\": {},\n\
         \x20\x20\"digest_algorithm\": \"sha256\",\n\
         \x20\x20\"artifact_sha256\": {{\n\
         \x20\x20\x20\x20\"inputs.json\": {},\n\
         \x20\x20\x20\x20\"results.json\": {},\n\
         \x20\x20\x20\x20\"summary.md\": {},\n\
         \x20\x20\x20\x20\"COMPLETE\": {}\n\
         \x20\x20}}\n\
         }}\n",
        quote(report.execution_class.as_str()),
        quote(report.hardware_gate.status.as_str()),
        report.default_off,
        report.requires_enable_experiment,
        report.synthetic_contract_fixture,
        quote(&sha256_hex(inputs.as_bytes())),
        quote(&sha256_hex(results.as_bytes())),
        quote(&sha256_hex(summary.as_bytes())),
        quote(&sha256_hex(b"")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_roundtrip_and_256b_128x_codec_invariants() {
        for &x in &[0.0_f32, 1e-4, 0.015, 0.5, 1.85, 64.0, -3.25] {
            let bits = f32_to_fp16_bits(x);
            let dec = fp16_bits_to_f32(bits);
            if x == 0.0 {
                assert_eq!(dec, 0.0);
            } else {
                assert!(((dec - x) / x).abs() < 1e-3, "x={x} dec={dec}");
            }
        }
        let rep = run_harness(true).unwrap();
        assert_eq!(rep.exact_wire_bytes, 256);
        assert_eq!(rep.bf16_wire_bytes, 32_768);
        assert!((rep.compression_ratio_vs_bf16 - 128.0).abs() < 1e-12);
        assert!(rep.codec_ortho_max_err < ORTHO_TOL);
        assert!(rep.noise_projected_mean_u_slot_cosine > 0.99);
        assert!(rep.projected_mean_u_slot_signal_fraction > 0.99);
        assert!(rep.unprojected_mean_u_slot_signal_fraction < 0.25);
        assert!(rep.placebo_max_norm_err < NORM_MATCH_TOL);
        assert!(rep.two_run_wire_bit_identical);
    }

    #[test]
    fn filler_survival_beats_placebo_unprojected_and_counterfactual_steers() {
        let rep = run_harness(true).unwrap();
        for f in [0usize, 32, 128] {
            let find = |id: &str| {
                rep.filler_arms
                    .iter()
                    .find(|a| a.filler_len == f && a.arm_id == id)
                    .unwrap()
            };
            let placebo = find("arm_placebo_norm_matched_256b");
            let unproj = find("arm_unprojected_alpha_res_1p0_256b");
            let proj = find("arm_noise_projected_alpha_res_0p0_256b");
            let cf = find("arm_counterfactual_swap_256b");

            assert!(
                proj.orig_accuracy.unwrap() > 0.85,
                "F={f} proj acc={:?}",
                proj.orig_accuracy
            );
            assert!(
                proj.orig_accuracy.unwrap() > unproj.orig_accuracy.unwrap() + 0.20,
                "F={f} proj={:?} unproj={:?}",
                proj.orig_accuracy,
                unproj.orig_accuracy
            );
            assert!(
                placebo.orig_accuracy.unwrap() < 0.38,
                "F={f} placebo acc={:?}",
                placebo.orig_accuracy
            );
            assert!(
                cf.cf_flip_rate.unwrap() > 0.85 && cf.orig_accuracy.unwrap() < 0.10,
                "F={f} cf_flip={:?} cf_orig={:?}",
                cf.cf_flip_rate,
                cf.orig_accuracy
            );
        }
    }

    #[test]
    fn default_off_and_negative_controls_fail_closed() {
        assert!(run_harness(false).is_err());
        let rep = run_harness(true).unwrap();
        assert_eq!(rep.negative_controls.len(), 6);
        for nc in &rep.negative_controls {
            assert_ne!(nc.outcome, OutcomeStatus::Accepted, "{}", nc.case_id);
        }
    }
}
