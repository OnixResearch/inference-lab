use inference_lab::json::sha256_hex;
use inference_lab::{qwen4_moe_qualify, theta_weight_space};

#[test]
fn qwen4_and_ergo_contracts_are_deterministic_and_fail_closed() {
    let r1 = qwen4_moe_qualify::run_default_qualification();
    let r2 = qwen4_moe_qualify::run_default_qualification();
    assert_eq!(
        qwen4_moe_qualify::results_json(&r1),
        qwen4_moe_qualify::results_json(&r2)
    );
    assert_eq!(r1.negative_controls.iter().filter(|c| c.passed).count(), 8);
    assert!(!r1.ergo_mxfp4.fits_local_3_spark_ram);
    assert!(!r1.ergo_bedrock_zero_teacher.allowed_in_zero_teacher_rsi);
}

#[test]
fn theta_contract_suite_and_gb10_probe_schema_roundtrip() {
    let suite = theta_weight_space::run_default_contract_suite();
    assert_eq!(
        suite.negative_controls.iter().filter(|c| c.passed).count(),
        8
    );
    let json1 = theta_weight_space::report_to_json(&suite.report, Some(&suite.negative_controls));
    let json2 = theta_weight_space::report_to_json(&suite.report, Some(&suite.negative_controls));
    assert_eq!(json1, json2);
    assert!(!json1.contains("/home/"));
}

#[test]
fn theta_lineage_screen_and_delta_composition_negative_controls() {
    use theta_weight_space::{
        evaluate_theta_lineage_screen, lineage_report_to_json, parse_theta_lineage_json,
        DeltaCompositionRecord, LineageCheckpointEntry, LineagePairEntry, LineagePairKind,
        LineageRole, LineageScreenVerdict, ThetaBackbone, ThetaLineagePayload, LINEAGE_SCHEMA,
    };

    let good = ThetaLineagePayload {
        schema: LINEAGE_SCHEMA.into(),
        backbone: ThetaBackbone::Theta3B,
        device_name: "NVIDIA GB10".into(),
        min_separation_margin: 0.50,
        delta_composition: DeltaCompositionRecord {
            base_sha256: sha256_hex(b"base_head_out"),
            child_sha256: sha256_hex(b"child_head_out"),
            true_edit_rel_l2: 0.01173,
            full_weight_vae_rel_l2: 0.36658,
            delta_composed_rel_l2: 0.0042,
            delta_composed_func_cos: 0.9999,
            delta_only_refined_cos: 0.92,
        },
        checkpoints: vec![
            LineageCheckpointEntry {
                checkpoint_id: "astra-0".into(),
                role: LineageRole::RealSibling,
                weight_sha256: sha256_hex(b"a0"),
                latent_norm: 120.5,
            },
            LineageCheckpointEntry {
                checkpoint_id: "heur-0".into(),
                role: LineageRole::RealSibling,
                weight_sha256: sha256_hex(b"h0"),
                latent_norm: 120.2,
            },
            LineageCheckpointEntry {
                checkpoint_id: "placebo-0".into(),
                role: LineageRole::PlaceboShuffled,
                weight_sha256: sha256_hex(b"p0"),
                latent_norm: 120.4,
            },
        ],
        pairs: vec![
            LineagePairEntry {
                left_id: "astra-0".into(),
                right_id: "heur-0".into(),
                pair_kind: LineagePairKind::SiblingVsSibling,
                latent_cosine: 0.986,
                latent_rel_l2: 0.16,
            },
            LineagePairEntry {
                left_id: "astra-0".into(),
                right_id: "placebo-0".into(),
                pair_kind: LineagePairKind::SiblingVsPlacebo,
                latent_cosine: 0.016,
                latent_rel_l2: 1.40,
            },
        ],
    };

    let rep = evaluate_theta_lineage_screen(&good);
    assert_eq!(
        rep.verdict,
        LineageScreenVerdict::PassGenuineLineageAndDelta
    );
    assert!(rep.delta_error_reduction_x > 80.0);
    assert!(!lineage_report_to_json(&rep).contains("/home/"));

    // Negative control 1: placebo collision rejected
    let mut nc1 = good.clone();
    nc1.pairs[1].latent_cosine = 0.85;
    assert_eq!(
        evaluate_theta_lineage_screen(&nc1).verdict,
        LineageScreenVerdict::FailPlaceboCollision
    );

    // Negative control 2: delta composition worse than true edit rejected
    let mut nc2 = good.clone();
    nc2.delta_composition.delta_composed_rel_l2 = 0.02;
    assert_eq!(
        evaluate_theta_lineage_screen(&nc2).verdict,
        LineageScreenVerdict::FailDeltaComposition
    );

    // Negative control 3: NaN latent cosine rejected
    let mut nc3 = good.clone();
    nc3.pairs[0].latent_cosine = f64::NAN;
    assert_eq!(
        evaluate_theta_lineage_screen(&nc3).verdict,
        LineageScreenVerdict::FailInvalidPayload
    );

    // Negative control 4: zero latent norm rejected
    let mut nc4 = good.clone();
    nc4.checkpoints[0].latent_norm = 0.0;
    assert_eq!(
        evaluate_theta_lineage_screen(&nc4).verdict,
        LineageScreenVerdict::FailInvalidPayload
    );

    // Negative control 5: identical base & child SHA-256 rejected
    let mut nc5 = good.clone();
    nc5.delta_composition.child_sha256 = nc5.delta_composition.base_sha256.clone();
    assert_eq!(
        evaluate_theta_lineage_screen(&nc5).verdict,
        LineageScreenVerdict::FailInvalidPayload
    );

    // Negative control 6: missing placebo arm rejected
    let mut nc6 = good.clone();
    nc6.checkpoints[2].role = LineageRole::RealSibling;
    assert_eq!(
        evaluate_theta_lineage_screen(&nc6).verdict,
        LineageScreenVerdict::FailInvalidPayload
    );

    assert!(parse_theta_lineage_json("{}").is_err());
}
