//! Fixed-Output Inference Derivation (FOD) `--re-infer` envelope contract.
//!
//! Models `jj rebase --re-infer` over content-addressed FOD envelopes pinning:
//! `(parent_tree_id, prompt_digest, model_weights_blake3, sampler_params, seed, expected_tree_id) -> drv_id`.
//!
//! Pure deterministic Rust (`unsafe_code = "forbid"`, zero external dependencies,
//! zero filesystem/clock/network/accelerator I/O). Re-inferring against a new
//! `parent_tree_id` (`ParentTreeRebase`) or upgraded `model_weights_blake3`
//! (`ModelWeightsUpgrade`) ALWAYS emits a brand-new `drv_id` and `expected_tree_id`
//! linked via immutable provenance to the prior `drv_id`, and fails closed on any
//! attempted in-place mutation of historical FOD hashes, malformed 64-hex digests,
//! or output hash mismatch.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::json::{quote, sha256_hex};

pub const FOD_RE_INFER_SCHEMA: &str = "inference-lab.fod-re-infer-envelope.v1";
pub const FOD_PROVENANCE_SCHEMA: &str = "inference-lab.fod-re-infer-provenance.v1";

/// Reason a historical FOD envelope is re-inferred into a new immutable derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FodReInferTrigger {
    ParentTreeRebase,
    ModelWeightsUpgrade,
}

impl FodReInferTrigger {
    pub const fn name(self) -> &'static str {
        match self {
            Self::ParentTreeRebase => "parent_tree_rebase",
            Self::ModelWeightsUpgrade => "model_weights_upgrade",
        }
    }
}

/// Deterministic integer-scaled sampler parameters pinned in the FOD envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FodSamplerParams {
    /// Sampling temperature in thousandths (`0` = greedy argmax).
    pub temperature_milli: u32,
    /// Nucleus top-p cutoff in thousandths (`1..=1000`).
    pub top_p_milli: u32,
    /// Hard upper bound on emitted tokens.
    pub max_tokens: u32,
}

impl Default for FodSamplerParams {
    fn default() -> Self {
        Self {
            temperature_milli: 0,
            top_p_milli: 1_000,
            max_tokens: 4_096,
        }
    }
}

/// Immutable Fixed-Output Inference Derivation envelope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FodReInferEnvelopeV1 {
    pub drv_id: String,
    pub parent_tree_id: String,
    pub prompt_digest: String,
    pub model_weights_blake3: String,
    pub sampler_params: FodSamplerParams,
    pub seed: u64,
    pub expected_tree_id: String,
}

/// Immutable provenance edge linking a historical FOD `drv_id` to its `--re-infer` successor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FodProvenanceLink {
    pub prior_drv_id: String,
    pub new_drv_id: String,
    pub trigger: FodReInferTrigger,
    pub prior_parent_tree_id: String,
    pub new_parent_tree_id: String,
    pub prior_model_weights_blake3: String,
    pub new_model_weights_blake3: String,
    pub prior_expected_tree_id: String,
    pub new_expected_tree_id: String,
    pub link_digest: String,
}

/// Input tuple dispatched by `re_infer_fod_envelope` to the inference adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FodInferenceInput {
    pub parent_tree_id: String,
    pub prompt_digest: String,
    pub model_weights_blake3: String,
    pub sampler_params: FodSamplerParams,
    pub seed: u64,
}

/// Request payload for `re_infer_fod_envelope`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FodReInferRequest {
    pub trigger: FodReInferTrigger,
    /// Required for `ParentTreeRebase`; must match prior (or be `None`) for `ModelWeightsUpgrade`.
    pub new_parent_tree_id: Option<String>,
    /// Required for `ModelWeightsUpgrade`; must match prior (or be `None`) for `ParentTreeRebase`.
    pub new_model_weights_blake3: Option<String>,
    /// Optional updated seed; defaults to preserving the prior envelope's seed.
    pub seed: Option<u64>,
    /// Optional pinned expected output hash; if provided, inference output MUST match exactly.
    pub expected_tree_id: Option<String>,
}

/// Return value emitted by `re_infer_fod_envelope`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FodReInferOutcome {
    pub prior_drv_id: String,
    pub new_envelope: FodReInferEnvelopeV1,
    pub provenance_link: FodProvenanceLink,
}

/// Fail-closed error taxonomy for FOD envelope validation, re-inference, and ledger invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FodReInferError {
    InvalidHexDigest {
        field: &'static str,
        value: String,
    },
    InvalidSamplerParams(String),
    DrvIdMismatch {
        expected: String,
        actual: String,
    },
    OutputHashMismatch {
        drv_id: String,
        expected_tree_id: String,
        observed_tree_id: String,
    },
    UnknownPriorDrvId(String),
    ImmutableHistoricalFodMutation {
        drv_id: String,
    },
    MissingTriggerTarget {
        trigger: FodReInferTrigger,
        field: &'static str,
    },
    TriggerInputUnchanged {
        trigger: FodReInferTrigger,
        field: &'static str,
    },
    UnexpectedFieldChangeForTrigger {
        trigger: FodReInferTrigger,
        field: &'static str,
    },
    InferenceAdapterFailed(String),
    ProvenanceIntegrityViolation(String),
    ProvenanceCycleDetected(String),
}

impl fmt::Display for FodReInferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHexDigest { field, value } => write!(
                f,
                "field `{field}` must be a 64-character lowercase hex digest, got {value:?}"
            ),
            Self::InvalidSamplerParams(msg) => write!(f, "invalid sampler params: {msg}"),
            Self::DrvIdMismatch { expected, actual } => write!(
                f,
                "FOD drv_id mismatch: expected deterministic {expected}, got {actual}"
            ),
            Self::OutputHashMismatch {
                drv_id,
                expected_tree_id,
                observed_tree_id,
            } => write!(
                f,
                "FOD output mismatch for drv_id {drv_id}: expected_tree_id={expected_tree_id}, observed_tree_id={observed_tree_id}"
            ),
            Self::UnknownPriorDrvId(id) => write!(f, "unknown prior FOD drv_id {id:?}"),
            Self::ImmutableHistoricalFodMutation { drv_id } => write!(
                f,
                "refusing in-place mutation of historical immutable FOD drv_id {drv_id}"
            ),
            Self::MissingTriggerTarget { trigger, field } => write!(
                f,
                "re-infer trigger `{}` requires `{field}`",
                trigger.name()
            ),
            Self::TriggerInputUnchanged { trigger, field } => write!(
                f,
                "re-infer trigger `{}` requires `{field}` to differ from prior envelope",
                trigger.name()
            ),
            Self::UnexpectedFieldChangeForTrigger { trigger, field } => write!(
                f,
                "re-infer trigger `{}` does not permit changing `{field}` in the same step",
                trigger.name()
            ),
            Self::InferenceAdapterFailed(msg) => write!(f, "inference adapter failed: {msg}"),
            Self::ProvenanceIntegrityViolation(msg) => {
                write!(f, "FOD provenance integrity violation: {msg}")
            }
            Self::ProvenanceCycleDetected(id) => {
                write!(f, "cycle detected in FOD provenance chain at drv_id {id}")
            }
        }
    }
}

/// Validates a strict 64-character lowercase hexadecimal digest.
pub fn is_valid_hex64(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn require_hex64(field: &'static str, value: &str) -> Result<(), FodReInferError> {
    if is_valid_hex64(value) {
        Ok(())
    } else {
        Err(FodReInferError::InvalidHexDigest {
            field,
            value: value.into(),
        })
    }
}

fn validate_sampler_params(params: FodSamplerParams) -> Result<(), FodReInferError> {
    if params.top_p_milli == 0 || params.top_p_milli > 1_000 {
        return Err(FodReInferError::InvalidSamplerParams(format!(
            "top_p_milli {} must be in 1..=1000",
            params.top_p_milli
        )));
    }
    if params.max_tokens == 0 {
        return Err(FodReInferError::InvalidSamplerParams(
            "max_tokens must be > 0".into(),
        ));
    }
    Ok(())
}

/// Computes the deterministic FOD `drv_id` from the pinned envelope tuple.
pub fn compute_fod_drv_id(
    parent_tree_id: &str,
    prompt_digest: &str,
    model_weights_blake3: &str,
    sampler_params: FodSamplerParams,
    seed: u64,
    expected_tree_id: &str,
) -> String {
    let mut buf = Vec::with_capacity(320);
    push_tag(&mut buf, FOD_RE_INFER_SCHEMA);
    push_str(&mut buf, parent_tree_id);
    push_str(&mut buf, prompt_digest);
    push_str(&mut buf, model_weights_blake3);
    buf.extend_from_slice(&sampler_params.temperature_milli.to_le_bytes());
    buf.extend_from_slice(&sampler_params.top_p_milli.to_le_bytes());
    buf.extend_from_slice(&sampler_params.max_tokens.to_le_bytes());
    buf.extend_from_slice(&seed.to_le_bytes());
    push_str(&mut buf, expected_tree_id);
    sha256_hex(&buf)
}

impl FodReInferEnvelopeV1 {
    /// Constructs and seals a verified `FodReInferEnvelopeV1` with deterministic `drv_id`.
    pub fn seal(
        parent_tree_id: impl Into<String>,
        prompt_digest: impl Into<String>,
        model_weights_blake3: impl Into<String>,
        sampler_params: FodSamplerParams,
        seed: u64,
        expected_tree_id: impl Into<String>,
    ) -> Result<Self, FodReInferError> {
        let parent_tree_id = parent_tree_id.into();
        let prompt_digest = prompt_digest.into();
        let model_weights_blake3 = model_weights_blake3.into();
        let expected_tree_id = expected_tree_id.into();

        require_hex64("parent_tree_id", &parent_tree_id)?;
        require_hex64("prompt_digest", &prompt_digest)?;
        require_hex64("model_weights_blake3", &model_weights_blake3)?;
        require_hex64("expected_tree_id", &expected_tree_id)?;
        validate_sampler_params(sampler_params)?;

        let drv_id = compute_fod_drv_id(
            &parent_tree_id,
            &prompt_digest,
            &model_weights_blake3,
            sampler_params,
            seed,
            &expected_tree_id,
        );

        Ok(Self {
            drv_id,
            parent_tree_id,
            prompt_digest,
            model_weights_blake3,
            sampler_params,
            seed,
            expected_tree_id,
        })
    }

    /// Fail-closed integrity check of every 64-hex digest, sampler bounds, and `drv_id`.
    pub fn verify_integrity(&self) -> Result<(), FodReInferError> {
        require_hex64("drv_id", &self.drv_id)?;
        require_hex64("parent_tree_id", &self.parent_tree_id)?;
        require_hex64("prompt_digest", &self.prompt_digest)?;
        require_hex64("model_weights_blake3", &self.model_weights_blake3)?;
        require_hex64("expected_tree_id", &self.expected_tree_id)?;
        validate_sampler_params(self.sampler_params)?;

        let expected = compute_fod_drv_id(
            &self.parent_tree_id,
            &self.prompt_digest,
            &self.model_weights_blake3,
            self.sampler_params,
            self.seed,
            &self.expected_tree_id,
        );
        if expected != self.drv_id {
            return Err(FodReInferError::DrvIdMismatch {
                expected,
                actual: self.drv_id.clone(),
            });
        }
        Ok(())
    }

    /// Fail-closed check verifying that an observed inference output matches `expected_tree_id`.
    pub fn verify_observed_output(&self, observed_tree_id: &str) -> Result<(), FodReInferError> {
        self.verify_integrity()?;
        require_hex64("observed_tree_id", observed_tree_id)?;
        if observed_tree_id != self.expected_tree_id {
            return Err(FodReInferError::OutputHashMismatch {
                drv_id: self.drv_id.clone(),
                expected_tree_id: self.expected_tree_id.clone(),
                observed_tree_id: observed_tree_id.into(),
            });
        }
        Ok(())
    }

    pub fn to_canonical_json(&self) -> String {
        format!(
            "{{\"schema\":{},\"drv_id\":{},\"parent_tree_id\":{},\"prompt_digest\":{},\"model_weights_blake3\":{},\"sampler_params\":{{\"temperature_milli\":{},\"top_p_milli\":{},\"max_tokens\":{}}},\"seed\":{},\"expected_tree_id\":{}}}",
            quote(FOD_RE_INFER_SCHEMA),
            quote(&self.drv_id),
            quote(&self.parent_tree_id),
            quote(&self.prompt_digest),
            quote(&self.model_weights_blake3),
            self.sampler_params.temperature_milli,
            self.sampler_params.top_p_milli,
            self.sampler_params.max_tokens,
            self.seed,
            quote(&self.expected_tree_id),
        )
    }
}

impl FodProvenanceLink {
    pub fn seal(
        prior: &FodReInferEnvelopeV1,
        next: &FodReInferEnvelopeV1,
        trigger: FodReInferTrigger,
    ) -> Result<Self, FodReInferError> {
        prior.verify_integrity()?;
        next.verify_integrity()?;
        if prior.drv_id == next.drv_id {
            return Err(FodReInferError::ImmutableHistoricalFodMutation {
                drv_id: prior.drv_id.clone(),
            });
        }
        let link_digest = compute_provenance_link_digest(
            &prior.drv_id,
            &next.drv_id,
            trigger,
            &prior.parent_tree_id,
            &next.parent_tree_id,
            &prior.model_weights_blake3,
            &next.model_weights_blake3,
            &prior.expected_tree_id,
            &next.expected_tree_id,
        );
        Ok(Self {
            prior_drv_id: prior.drv_id.clone(),
            new_drv_id: next.drv_id.clone(),
            trigger,
            prior_parent_tree_id: prior.parent_tree_id.clone(),
            new_parent_tree_id: next.parent_tree_id.clone(),
            prior_model_weights_blake3: prior.model_weights_blake3.clone(),
            new_model_weights_blake3: next.model_weights_blake3.clone(),
            prior_expected_tree_id: prior.expected_tree_id.clone(),
            new_expected_tree_id: next.expected_tree_id.clone(),
            link_digest,
        })
    }

    pub fn verify_integrity(&self) -> Result<(), FodReInferError> {
        require_hex64("prior_drv_id", &self.prior_drv_id)?;
        require_hex64("new_drv_id", &self.new_drv_id)?;
        require_hex64("prior_parent_tree_id", &self.prior_parent_tree_id)?;
        require_hex64("new_parent_tree_id", &self.new_parent_tree_id)?;
        require_hex64(
            "prior_model_weights_blake3",
            &self.prior_model_weights_blake3,
        )?;
        require_hex64("new_model_weights_blake3", &self.new_model_weights_blake3)?;
        require_hex64("prior_expected_tree_id", &self.prior_expected_tree_id)?;
        require_hex64("new_expected_tree_id", &self.new_expected_tree_id)?;
        require_hex64("link_digest", &self.link_digest)?;

        if self.prior_drv_id == self.new_drv_id {
            return Err(FodReInferError::ProvenanceCycleDetected(
                self.new_drv_id.clone(),
            ));
        }

        let recomputed = compute_provenance_link_digest(
            &self.prior_drv_id,
            &self.new_drv_id,
            self.trigger,
            &self.prior_parent_tree_id,
            &self.new_parent_tree_id,
            &self.prior_model_weights_blake3,
            &self.new_model_weights_blake3,
            &self.prior_expected_tree_id,
            &self.new_expected_tree_id,
        );
        if recomputed != self.link_digest {
            return Err(FodReInferError::ProvenanceIntegrityViolation(format!(
                "link_digest mismatch for {} -> {}: expected {recomputed}, got {}",
                self.prior_drv_id, self.new_drv_id, self.link_digest
            )));
        }
        Ok(())
    }
}

/// Append-only ledger of immutable FOD envelopes and `--re-infer` provenance links.
///
/// Guarantees historical FOD envelopes can NEVER be mutated in place.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FodReInferLedger {
    envelopes: BTreeMap<String, FodReInferEnvelopeV1>,
    provenance_by_child: BTreeMap<String, FodProvenanceLink>,
}

impl FodReInferLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.envelopes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.envelopes.is_empty()
    }

    pub fn get_envelope(&self, drv_id: &str) -> Option<&FodReInferEnvelopeV1> {
        self.envelopes.get(drv_id)
    }

    pub fn get_provenance_link(&self, child_drv_id: &str) -> Option<&FodProvenanceLink> {
        self.provenance_by_child.get(child_drv_id)
    }

    /// Registers a verified root or derived FOD envelope in the append-only ledger.
    ///
    /// Fails closed with `ImmutableHistoricalFodMutation` if `envelope.drv_id` already
    /// exists in the ledger with any differing field (even before recomputing `drv_id`),
    /// and fails closed on malformed digests or tampered `drv_id`.
    pub fn register_envelope(
        &mut self,
        envelope: FodReInferEnvelopeV1,
    ) -> Result<(), FodReInferError> {
        require_hex64("drv_id", &envelope.drv_id)?;
        if let Some(existing) = self.envelopes.get(&envelope.drv_id) {
            if existing != &envelope {
                return Err(FodReInferError::ImmutableHistoricalFodMutation {
                    drv_id: envelope.drv_id,
                });
            }
            existing.verify_integrity()?;
            return Ok(());
        }
        envelope.verify_integrity()?;
        self.envelopes.insert(envelope.drv_id.clone(), envelope);
        Ok(())
    }

    /// Explicitly rejects any attempt to overwrite an existing historical FOD entry in place.
    pub fn replace_envelope_in_place(
        &mut self,
        existing_drv_id: &str,
        _replacement: FodReInferEnvelopeV1,
    ) -> Result<(), FodReInferError> {
        require_hex64("drv_id", existing_drv_id)?;
        if self.envelopes.contains_key(existing_drv_id) {
            return Err(FodReInferError::ImmutableHistoricalFodMutation {
                drv_id: existing_drv_id.into(),
            });
        }
        Err(FodReInferError::UnknownPriorDrvId(existing_drv_id.into()))
    }

    /// Walks and verifies the full immutable provenance chain from root to `tip_drv_id`.
    pub fn provenance_chain(
        &self,
        tip_drv_id: &str,
    ) -> Result<Vec<FodProvenanceLink>, FodReInferError> {
        require_hex64("drv_id", tip_drv_id)?;
        let tip = self
            .envelopes
            .get(tip_drv_id)
            .ok_or_else(|| FodReInferError::UnknownPriorDrvId(tip_drv_id.into()))?;
        tip.verify_integrity()?;

        let mut chain_rev = Vec::new();
        let mut visited = BTreeSet::new();
        let mut current_id = tip_drv_id.to_string();

        while let Some(link) = self.provenance_by_child.get(&current_id) {
            if !visited.insert(current_id.clone()) {
                return Err(FodReInferError::ProvenanceCycleDetected(current_id));
            }
            link.verify_integrity()?;
            let child = self.envelopes.get(&link.new_drv_id).ok_or_else(|| {
                FodReInferError::ProvenanceIntegrityViolation(format!(
                    "missing child envelope {}",
                    link.new_drv_id
                ))
            })?;
            let prior = self.envelopes.get(&link.prior_drv_id).ok_or_else(|| {
                FodReInferError::ProvenanceIntegrityViolation(format!(
                    "missing prior envelope {}",
                    link.prior_drv_id
                ))
            })?;
            child.verify_integrity()?;
            prior.verify_integrity()?;

            if link.prior_parent_tree_id != prior.parent_tree_id
                || link.new_parent_tree_id != child.parent_tree_id
                || link.prior_model_weights_blake3 != prior.model_weights_blake3
                || link.new_model_weights_blake3 != child.model_weights_blake3
                || link.prior_expected_tree_id != prior.expected_tree_id
                || link.new_expected_tree_id != child.expected_tree_id
            {
                return Err(FodReInferError::ProvenanceIntegrityViolation(format!(
                    "provenance link {} -> {} disagrees with stored envelopes",
                    link.prior_drv_id, link.new_drv_id
                )));
            }

            current_id = link.prior_drv_id.clone();
            chain_rev.push(link.clone());
        }

        if !visited.insert(current_id.clone()) {
            return Err(FodReInferError::ProvenanceCycleDetected(current_id));
        }

        chain_rev.reverse();
        Ok(chain_rev)
    }

    /// Verifies every envelope and every provenance chain stored in the ledger.
    pub fn verify_all(&self) -> Result<(), FodReInferError> {
        for (drv_id, env) in &self.envelopes {
            if drv_id != &env.drv_id {
                return Err(FodReInferError::ImmutableHistoricalFodMutation {
                    drv_id: drv_id.clone(),
                });
            }
            env.verify_integrity()?;
        }
        for child_drv_id in self.provenance_by_child.keys() {
            let _ = self.provenance_chain(child_drv_id)?;
        }
        Ok(())
    }

    fn record_re_infer(
        &mut self,
        new_envelope: FodReInferEnvelopeV1,
        link: FodProvenanceLink,
    ) -> Result<(), FodReInferError> {
        if self.envelopes.contains_key(&new_envelope.drv_id) {
            if self.envelopes.get(&new_envelope.drv_id) != Some(&new_envelope) {
                return Err(FodReInferError::ImmutableHistoricalFodMutation {
                    drv_id: new_envelope.drv_id,
                });
            }
        } else {
            new_envelope.verify_integrity()?;
            self.envelopes
                .insert(new_envelope.drv_id.clone(), new_envelope);
        }
        if let Some(existing_link) = self.provenance_by_child.get(&link.new_drv_id) {
            if existing_link != &link {
                return Err(FodReInferError::ImmutableHistoricalFodMutation {
                    drv_id: link.new_drv_id,
                });
            }
        } else {
            link.verify_integrity()?;
            self.provenance_by_child
                .insert(link.new_drv_id.clone(), link);
        }
        Ok(())
    }
}

/// Executes `jj rebase --re-infer` against a historical FOD `prior_drv_id`.
///
/// Invokes `infer_adapter` on the updated `(parent_tree_id, prompt_digest, model_weights_blake3,
/// sampler_params, seed)` tuple, verifies the observed output tree hash (failing closed on
/// malformed digests or `expected_tree_id` mismatch), and appends a brand-new immutable
/// `FodReInferEnvelopeV1` + `FodProvenanceLink` to `ledger` while leaving `prior_drv_id` untouched.
pub fn re_infer_fod_envelope<F>(
    ledger: &mut FodReInferLedger,
    prior_drv_id: &str,
    request: &FodReInferRequest,
    infer_adapter: F,
) -> Result<FodReInferOutcome, FodReInferError>
where
    F: FnOnce(&FodInferenceInput) -> Result<String, String>,
{
    require_hex64("prior_drv_id", prior_drv_id)?;
    let prior = ledger
        .get_envelope(prior_drv_id)
        .cloned()
        .ok_or_else(|| FodReInferError::UnknownPriorDrvId(prior_drv_id.into()))?;
    prior.verify_integrity()?;

    let (target_parent_tree_id, target_weights_blake3) = match request.trigger {
        FodReInferTrigger::ParentTreeRebase => {
            let new_parent = request.new_parent_tree_id.as_deref().ok_or(
                FodReInferError::MissingTriggerTarget {
                    trigger: FodReInferTrigger::ParentTreeRebase,
                    field: "new_parent_tree_id",
                },
            )?;
            require_hex64("new_parent_tree_id", new_parent)?;
            if new_parent == prior.parent_tree_id {
                return Err(FodReInferError::TriggerInputUnchanged {
                    trigger: FodReInferTrigger::ParentTreeRebase,
                    field: "new_parent_tree_id",
                });
            }
            if let Some(weights) = request.new_model_weights_blake3.as_deref() {
                require_hex64("new_model_weights_blake3", weights)?;
                if weights != prior.model_weights_blake3 {
                    return Err(FodReInferError::UnexpectedFieldChangeForTrigger {
                        trigger: FodReInferTrigger::ParentTreeRebase,
                        field: "new_model_weights_blake3",
                    });
                }
            }
            (new_parent.to_string(), prior.model_weights_blake3.clone())
        }
        FodReInferTrigger::ModelWeightsUpgrade => {
            let new_weights = request.new_model_weights_blake3.as_deref().ok_or(
                FodReInferError::MissingTriggerTarget {
                    trigger: FodReInferTrigger::ModelWeightsUpgrade,
                    field: "new_model_weights_blake3",
                },
            )?;
            require_hex64("new_model_weights_blake3", new_weights)?;
            if new_weights == prior.model_weights_blake3 {
                return Err(FodReInferError::TriggerInputUnchanged {
                    trigger: FodReInferTrigger::ModelWeightsUpgrade,
                    field: "new_model_weights_blake3",
                });
            }
            if let Some(parent) = request.new_parent_tree_id.as_deref() {
                require_hex64("new_parent_tree_id", parent)?;
                if parent != prior.parent_tree_id {
                    return Err(FodReInferError::UnexpectedFieldChangeForTrigger {
                        trigger: FodReInferTrigger::ModelWeightsUpgrade,
                        field: "new_parent_tree_id",
                    });
                }
            }
            (prior.parent_tree_id.clone(), new_weights.to_string())
        }
    };

    if let Some(ref pinned_expected) = request.expected_tree_id {
        require_hex64("expected_tree_id", pinned_expected)?;
    }

    let seed = request.seed.unwrap_or(prior.seed);
    let input = FodInferenceInput {
        parent_tree_id: target_parent_tree_id,
        prompt_digest: prior.prompt_digest.clone(),
        model_weights_blake3: target_weights_blake3,
        sampler_params: prior.sampler_params,
        seed,
    };

    let observed_tree_id =
        infer_adapter(&input).map_err(FodReInferError::InferenceAdapterFailed)?;
    require_hex64("observed_tree_id", &observed_tree_id)?;

    let final_expected_tree_id = match &request.expected_tree_id {
        Some(expected) => {
            if observed_tree_id != *expected {
                let candidate_drv_id = compute_fod_drv_id(
                    &input.parent_tree_id,
                    &input.prompt_digest,
                    &input.model_weights_blake3,
                    input.sampler_params,
                    input.seed,
                    expected,
                );
                return Err(FodReInferError::OutputHashMismatch {
                    drv_id: candidate_drv_id,
                    expected_tree_id: expected.clone(),
                    observed_tree_id,
                });
            }
            expected.clone()
        }
        None => observed_tree_id,
    };

    let new_envelope = FodReInferEnvelopeV1::seal(
        input.parent_tree_id,
        input.prompt_digest,
        input.model_weights_blake3,
        input.sampler_params,
        input.seed,
        final_expected_tree_id,
    )?;

    if new_envelope.drv_id == prior.drv_id {
        return Err(FodReInferError::ImmutableHistoricalFodMutation {
            drv_id: prior.drv_id,
        });
    }

    let provenance_link = FodProvenanceLink::seal(&prior, &new_envelope, request.trigger)?;
    ledger.record_re_infer(new_envelope.clone(), provenance_link.clone())?;

    Ok(FodReInferOutcome {
        prior_drv_id: prior.drv_id,
        new_envelope,
        provenance_link,
    })
}

#[allow(clippy::too_many_arguments)]
fn compute_provenance_link_digest(
    prior_drv_id: &str,
    new_drv_id: &str,
    trigger: FodReInferTrigger,
    prior_parent_tree_id: &str,
    new_parent_tree_id: &str,
    prior_model_weights_blake3: &str,
    new_model_weights_blake3: &str,
    prior_expected_tree_id: &str,
    new_expected_tree_id: &str,
) -> String {
    let mut buf = Vec::with_capacity(600);
    push_tag(&mut buf, FOD_PROVENANCE_SCHEMA);
    push_str(&mut buf, prior_drv_id);
    push_str(&mut buf, new_drv_id);
    push_str(&mut buf, trigger.name());
    push_str(&mut buf, prior_parent_tree_id);
    push_str(&mut buf, new_parent_tree_id);
    push_str(&mut buf, prior_model_weights_blake3);
    push_str(&mut buf, new_model_weights_blake3);
    push_str(&mut buf, prior_expected_tree_id);
    push_str(&mut buf, new_expected_tree_id);
    sha256_hex(&buf)
}

fn push_tag(buf: &mut Vec<u8>, tag: &str) {
    buf.extend_from_slice(tag.as_bytes());
    buf.push(0);
}

fn push_str(buf: &mut Vec<u8>, value: &str) {
    buf.extend_from_slice(&(value.len() as u64).to_le_bytes());
    buf.extend_from_slice(value.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_tag(label: &str) -> String {
        sha256_hex(label.as_bytes())
    }

    fn deterministic_mock_adapter(input: &FodInferenceInput) -> Result<String, String> {
        let payload = format!(
            "fod-out|{}|{}|{}|{}|{}|{}|{}",
            input.parent_tree_id,
            input.prompt_digest,
            input.model_weights_blake3,
            input.sampler_params.temperature_milli,
            input.sampler_params.top_p_milli,
            input.sampler_params.max_tokens,
            input.seed
        );
        Ok(sha256_hex(payload.as_bytes()))
    }

    fn seed_ledger() -> (FodReInferLedger, FodReInferEnvelopeV1) {
        let parent_0 = hex_tag("parent-tree-0");
        let prompt = hex_tag("prompt-refactor-frontier-v1");
        let weights_0 = hex_tag("qwen4-weights-blake3-v0");
        let sampler = FodSamplerParams::default();
        let input_0 = FodInferenceInput {
            parent_tree_id: parent_0.clone(),
            prompt_digest: prompt.clone(),
            model_weights_blake3: weights_0.clone(),
            sampler_params: sampler,
            seed: 42,
        };
        let tree_0 = deterministic_mock_adapter(&input_0).expect("mock adapter");
        let env_0 = FodReInferEnvelopeV1::seal(parent_0, prompt, weights_0, sampler, 42, tree_0)
            .expect("initial FOD envelope should seal");
        let mut ledger = FodReInferLedger::new();
        ledger
            .register_envelope(env_0.clone())
            .expect("registering root FOD succeeds");
        (ledger, env_0)
    }

    #[test]
    fn parent_tree_rebase_re_infer_emits_new_drv_id_and_preserves_prior_fod() {
        let (mut ledger, env_0) = seed_ledger();
        let parent_1 = hex_tag("parent-tree-1-rebased");

        let outcome = re_infer_fod_envelope(
            &mut ledger,
            &env_0.drv_id,
            &FodReInferRequest {
                trigger: FodReInferTrigger::ParentTreeRebase,
                new_parent_tree_id: Some(parent_1.clone()),
                new_model_weights_blake3: None,
                seed: None,
                expected_tree_id: None,
            },
            deterministic_mock_adapter,
        )
        .expect("parent-tree rebase re-infer should succeed");

        assert_ne!(outcome.new_envelope.drv_id, env_0.drv_id);
        assert_ne!(
            outcome.new_envelope.expected_tree_id,
            env_0.expected_tree_id
        );
        assert_eq!(outcome.new_envelope.parent_tree_id, parent_1);
        assert_eq!(
            outcome.new_envelope.model_weights_blake3,
            env_0.model_weights_blake3
        );
        assert_eq!(outcome.provenance_link.prior_drv_id, env_0.drv_id);
        assert_eq!(
            outcome.provenance_link.new_drv_id,
            outcome.new_envelope.drv_id
        );
        assert_eq!(
            outcome.provenance_link.trigger,
            FodReInferTrigger::ParentTreeRebase
        );

        // Historical FOD entry MUST remain bit-exact and untouched in ledger.
        assert_eq!(ledger.get_envelope(&env_0.drv_id), Some(&env_0));
        assert_eq!(ledger.len(), 2);
        ledger.verify_all().expect("ledger integrity must pass");
    }

    #[test]
    fn model_weights_upgrade_re_infer_and_multihop_provenance_chain_verify() {
        let (mut ledger, env_0) = seed_ledger();
        let parent_1 = hex_tag("parent-tree-1");
        let weights_1 = hex_tag("qwen4-weights-blake3-v1-upgraded");

        let hop1 = re_infer_fod_envelope(
            &mut ledger,
            &env_0.drv_id,
            &FodReInferRequest {
                trigger: FodReInferTrigger::ParentTreeRebase,
                new_parent_tree_id: Some(parent_1),
                new_model_weights_blake3: None,
                seed: None,
                expected_tree_id: None,
            },
            deterministic_mock_adapter,
        )
        .expect("hop1 parent rebase should succeed");

        let hop2 = re_infer_fod_envelope(
            &mut ledger,
            &hop1.new_envelope.drv_id,
            &FodReInferRequest {
                trigger: FodReInferTrigger::ModelWeightsUpgrade,
                new_parent_tree_id: None,
                new_model_weights_blake3: Some(weights_1.clone()),
                seed: None,
                expected_tree_id: None,
            },
            deterministic_mock_adapter,
        )
        .expect("hop2 weights upgrade should succeed");

        assert_ne!(hop2.new_envelope.drv_id, hop1.new_envelope.drv_id);
        assert_ne!(hop2.new_envelope.drv_id, env_0.drv_id);
        assert_eq!(hop2.new_envelope.model_weights_blake3, weights_1);
        assert_eq!(
            hop2.new_envelope.parent_tree_id,
            hop1.new_envelope.parent_tree_id
        );
        assert_eq!(
            hop2.provenance_link.trigger,
            FodReInferTrigger::ModelWeightsUpgrade
        );

        let chain = ledger
            .provenance_chain(&hop2.new_envelope.drv_id)
            .expect("provenance chain must verify");
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].prior_drv_id, env_0.drv_id);
        assert_eq!(chain[0].new_drv_id, hop1.new_envelope.drv_id);
        assert_eq!(chain[0].trigger, FodReInferTrigger::ParentTreeRebase);
        assert_eq!(chain[1].prior_drv_id, hop1.new_envelope.drv_id);
        assert_eq!(chain[1].new_drv_id, hop2.new_envelope.drv_id);
        assert_eq!(chain[1].trigger, FodReInferTrigger::ModelWeightsUpgrade);

        // Both historical entries remain untouched.
        assert_eq!(ledger.get_envelope(&env_0.drv_id), Some(&env_0));
        assert_eq!(
            ledger.get_envelope(&hop1.new_envelope.drv_id),
            Some(&hop1.new_envelope)
        );
        ledger.verify_all().expect("full ledger verifies");
    }

    #[test]
    fn fails_closed_on_in_place_historical_fod_mutation() {
        let (mut ledger, env_0) = seed_ledger();

        let mut mutated = env_0.clone();
        mutated.expected_tree_id = hex_tag("tampered-output-tree");

        let err_register = ledger
            .register_envelope(mutated.clone())
            .expect_err("registering mutated envelope under historical drv_id must fail closed");
        assert_eq!(
            err_register,
            FodReInferError::ImmutableHistoricalFodMutation {
                drv_id: env_0.drv_id.clone()
            }
        );

        let err_replace = ledger
            .replace_envelope_in_place(&env_0.drv_id, mutated)
            .expect_err("in-place historical FOD replacement must fail closed");
        assert_eq!(
            err_replace,
            FodReInferError::ImmutableHistoricalFodMutation {
                drv_id: env_0.drv_id.clone()
            }
        );

        // Verify original historical record is completely intact.
        assert_eq!(ledger.get_envelope(&env_0.drv_id), Some(&env_0));
    }

    #[test]
    fn fails_closed_on_output_hash_mismatch_and_malformed_hex64_digests() {
        let (mut ledger, env_0) = seed_ledger();
        let parent_1 = hex_tag("parent-tree-mismatch");
        let wrong_expected = hex_tag("wrong-pinned-expected-tree");

        // Pinned expected_tree_id disagrees with observed adapter output -> fail closed.
        let mismatch_err = re_infer_fod_envelope(
            &mut ledger,
            &env_0.drv_id,
            &FodReInferRequest {
                trigger: FodReInferTrigger::ParentTreeRebase,
                new_parent_tree_id: Some(parent_1.clone()),
                new_model_weights_blake3: None,
                seed: None,
                expected_tree_id: Some(wrong_expected.clone()),
            },
            deterministic_mock_adapter,
        )
        .expect_err("mismatched expected_tree_id must fail closed");
        assert!(matches!(
            mismatch_err,
            FodReInferError::OutputHashMismatch {
                ref expected_tree_id,
                ..
            } if expected_tree_id == &wrong_expected
        ));
        assert_eq!(ledger.len(), 1);

        // Direct verify_observed_output also fails closed on mismatch.
        let verify_err = env_0
            .verify_observed_output(&wrong_expected)
            .expect_err("observed output mismatch must fail closed");
        assert!(matches!(
            verify_err,
            FodReInferError::OutputHashMismatch { .. }
        ));

        // Malformed / short / uppercase hex digests fail closed.
        let short_err = FodReInferEnvelopeV1::seal(
            "deadbeef",
            hex_tag("prompt"),
            hex_tag("weights"),
            FodSamplerParams::default(),
            1,
            hex_tag("out"),
        )
        .expect_err("short hex digest must fail closed");
        assert!(matches!(
            short_err,
            FodReInferError::InvalidHexDigest {
                field: "parent_tree_id",
                ..
            }
        ));

        let uppercase_digest = "A".repeat(64);
        let upper_err = re_infer_fod_envelope(
            &mut ledger,
            &env_0.drv_id,
            &FodReInferRequest {
                trigger: FodReInferTrigger::ModelWeightsUpgrade,
                new_parent_tree_id: None,
                new_model_weights_blake3: Some(uppercase_digest),
                seed: None,
                expected_tree_id: None,
            },
            deterministic_mock_adapter,
        )
        .expect_err("uppercase non-canonical digest must fail closed");
        assert!(matches!(
            upper_err,
            FodReInferError::InvalidHexDigest {
                field: "new_model_weights_blake3",
                ..
            }
        ));

        // Unchanged trigger target fails closed.
        let unchanged_err = re_infer_fod_envelope(
            &mut ledger,
            &env_0.drv_id,
            &FodReInferRequest {
                trigger: FodReInferTrigger::ParentTreeRebase,
                new_parent_tree_id: Some(env_0.parent_tree_id.clone()),
                new_model_weights_blake3: None,
                seed: None,
                expected_tree_id: None,
            },
            deterministic_mock_adapter,
        )
        .expect_err("unchanged parent_tree_id on ParentTreeRebase must fail closed");
        assert_eq!(
            unchanged_err,
            FodReInferError::TriggerInputUnchanged {
                trigger: FodReInferTrigger::ParentTreeRebase,
                field: "new_parent_tree_id",
            }
        );
    }
}
