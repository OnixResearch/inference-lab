use std::fs;
use std::process::Command;

use inference_lab::json::sha256_hex;
use inference_lab::latent_soft_codec::{
    f32_to_fp16_bits, fp16_bits_to_f32, run_harness as run_codec_harness,
    validate_counterfactual_swap, validate_placebo_norm_match, BF16_WIRE_BYTES, EXACT_WIRE_BYTES,
    MEAN_EMBED_NORM, NORM_MATCH_TOL, ORTHO_TOL,
};
use inference_lab::modular_check_routing::{
    balance_expert_norms_e3, calibrate_entropy_router_on_dev, domain_prototype, exact_mcnemar_p2,
    logits_entropy_and_top2_margin, run_harness as run_routing_harness, verify_birth_drift_zero,
    PromptLockedRouterE3, SpecialistDomain, MAX_OFF_DIAG_GATE_TARGET, MIN_DIAG_GATE_TARGET,
    RETENTION_GATE_LIMIT,
};
use inference_lab::provenance::{ExecutionClass, OutcomeStatus};

fn assert_no_host_leaks(text: &str, label: &str) {
    for forbidden in ["/home/", "/Users/", "/root/", "/nix/store/", "192.168."] {
        assert!(
            !text.contains(forbidden),
            "forbidden token `{forbidden}` leaked in {label}"
        );
    }
}

#[test]
fn modular_check_routing_contracts_invariants_and_controls() {
    // Default-off enforcement
    assert!(run_routing_harness(false).is_err());

    let rep = run_routing_harness(true).unwrap();
    assert_eq!(rep.execution_class, ExecutionClass::BoundedContractHarness);
    assert_eq!(
        rep.hardware_gate.status,
        ExecutionClass::UnavailableHardwareRuntime
    );
    assert!(rep.default_off);
    assert!(!rep.default_enabled);
    assert!(rep.requires_enable_experiment);
    assert!(rep.synthetic_contract_fixture);

    // Prompt-locked E=3 router invariants
    let rm = &rep.router_metrics;
    assert_eq!(rm.prompt_locked_within_seq_gate_drift, 0.0);
    assert!(rm.max_retention_gate < RETENTION_GATE_LIMIT);
    assert_eq!(rm.birth_max_abs_logit_diff, 0.0);
    assert!(rm.min_diag_gate >= MIN_DIAG_GATE_TARGET);
    assert!(rm.mean_off_diag_gate <= MAX_OFF_DIAG_GATE_TARGET);
    for c in rm.pairwise_domain_cosines {
        assert!((c + 1.0 / 3.0).abs() < 1e-12, "tetrahedral cosine={c}");
    }
    assert!(rm.unlocked_midloop_within_seq_gate_drift > 0.15);
    assert!(rm.unlocked_midloop_cofiring_ratio.unwrap() > 100.0);
    assert!((rm.norm_balance.post_ratio_max_over_min - 1.0).abs() < 1e-12);
    assert!(rm.routed_lm_head_retention_max_abs_shift < 1e-4);

    // Track B: E=2 (Wave Y6-v3 super-Pareto) and E=3 (Wave Y7 Pareto)
    let e2 = &rep.cohort_e2_y6v3;
    assert!(e2.pareto_dominates_qwen3);
    assert!(e2.super_pareto_over_qwen3);
    assert!(e2.check_gated_beats_entropy_speedup);
    assert_eq!(e2.arms[0].passed, 19); // RWKV-7 only
    assert_eq!(e2.arms[1].passed, 24); // Qwen3-8B only
    assert_eq!(e2.arms[3].passed, 25); // Pure check-gated (+1/-0 over Qwen3-8B!)
    assert_eq!(e2.arms[3].silent_false_passes, 0);
    assert_eq!(e2.arms[3].escalated_by_uncertainty_only, 0);
    assert!(e2.arms[2].escalated_by_uncertainty_only > 0); // DEV entropy wastes escalations
    assert!(e2.arms[3].speedup_vs_qwen3.unwrap() > 1.35);

    let e3 = &rep.cohort_e3_y7;
    assert!(e3.pareto_dominates_qwen3);
    assert!(e3.check_gated_beats_entropy_speedup);
    assert_eq!(e3.arms[0].passed, 33);
    assert_eq!(e3.arms[1].passed, 42);
    assert_eq!(e3.arms[3].passed, 42);
    assert_eq!(e3.arms[3].silent_false_passes, 0);
    assert_eq!(e3.arms[3].escalated_by_uncertainty_only, 0);
    assert!(e3.arms[2].escalated_by_uncertainty_only > 0);
    assert!(e3.arms[3].speedup_vs_qwen3.unwrap() > 1.63);
    assert!(e3.check_gated_vs_rwkv7_mcnemar_p2 < 0.005);

    // Direct API adversarial checks
    assert!(calibrate_entropy_router_on_dev(&[]).is_err());
    assert!(logits_entropy_and_top2_margin(&[1.0]).is_err());
    assert!(logits_entropy_and_top2_margin(&[1.0, f64::NAN]).is_err());
    assert!(balance_expert_norms_e3([0.0, 1.0, 2.0]).is_err());
    assert!(verify_birth_drift_zero(&[vec![1.0]], &[vec![1.0 + 1e-6]]).unwrap() > 0.0);
    let router = PromptLockedRouterE3::default_tetrahedral();
    let trace = router
        .route_prompt_locked(&domain_prototype(SpecialistDomain::WindowC), 12)
        .unwrap();
    assert_eq!(trace.within_seq_gate_drift, 0.0);
    let (w, l, p2) = exact_mcnemar_p2(&[false; 9], &[true; 9]).unwrap();
    assert_eq!((w, l), (9, 0));
    assert!((p2 - (2.0 / 512.0)).abs() < 1e-12);

    // All 6 negative controls rejected
    assert_eq!(rep.negative_controls.len(), 6);
    for nc in &rep.negative_controls {
        assert_ne!(nc.outcome, OutcomeStatus::Accepted, "{}", nc.case_id);
    }
}

#[test]
fn latent_soft_codec_contracts_filler_survival_and_controls() {
    // Default-off enforcement
    assert!(run_codec_harness(false).is_err());

    let rep = run_codec_harness(true).unwrap();
    assert_eq!(rep.execution_class, ExecutionClass::BoundedContractHarness);
    assert_eq!(
        rep.hardware_gate.status,
        ExecutionClass::UnavailableHardwareRuntime
    );
    assert!(rep.default_off);
    assert!(!rep.default_enabled);
    assert!(rep.requires_enable_experiment);
    assert!(rep.synthetic_contract_fixture);

    // 256 B wire packet, 128.0x vs BF16, orthonormality, noise projection
    assert_eq!(rep.exact_wire_bytes, EXACT_WIRE_BYTES);
    assert_eq!(rep.exact_wire_bytes, 256);
    assert_eq!(rep.bf16_wire_bytes, BF16_WIRE_BYTES);
    assert!((rep.compression_ratio_vs_bf16 - 128.0).abs() < 1e-12);
    assert!(rep.codec_ortho_max_err < ORTHO_TOL);
    assert!(rep.fp16_roundtrip_max_rel_err < 1e-3);
    assert!(rep.noise_projected_mean_u_slot_cosine > 0.99);
    assert!(rep.projected_mean_u_slot_signal_fraction > 0.99);
    assert!(rep.unprojected_mean_u_slot_signal_fraction < 0.25);
    assert!(rep.placebo_max_norm_err < NORM_MATCH_TOL);
    assert!(rep.two_run_wire_bit_identical);

    // Filler survival F in {0, 32, 128}
    for f in [0usize, 32, 128] {
        let find = |id: &str| {
            rep.filler_arms
                .iter()
                .find(|a| a.filler_len == f && a.arm_id == id)
                .unwrap()
        };
        let none = find("arm_none");
        let placebo = find("arm_placebo_norm_matched_256b");
        let txt16 = find("arm_equal_bandwidth_text_16tok");
        let unproj = find("arm_unprojected_alpha_res_1p0_256b");
        let proj = find("arm_noise_projected_alpha_res_0p0_256b");
        let cf = find("arm_counterfactual_swap_256b");

        assert!(none.orig_accuracy.unwrap() < 0.35);
        assert!(placebo.orig_accuracy.unwrap() < 0.38);
        assert!(proj.orig_accuracy.unwrap() > txt16.orig_accuracy.unwrap() + 0.20);
        assert!(proj.orig_accuracy.unwrap() > unproj.orig_accuracy.unwrap() + 0.20);
        assert!(cf.cf_flip_rate.unwrap() > 0.85);
        assert!(cf.orig_accuracy.unwrap() < 0.10);
    }

    // Direct IEEE-754 FP16 & validator checks
    assert_eq!(fp16_bits_to_f32(f32_to_fp16_bits(0.0)), 0.0);
    assert_eq!(fp16_bits_to_f32(f32_to_fp16_bits(1.0)), 1.0);
    assert!(validate_counterfactual_swap(&[0, 1, 2], &[1, 2, 0]).is_ok());
    assert!(validate_counterfactual_swap(&[0, 1, 2], &[0, 2, 1]).is_err());
    assert!(validate_placebo_norm_match(&[vec![MEAN_EMBED_NORM, 0.0]], MEAN_EMBED_NORM).is_ok());
    assert!(
        validate_placebo_norm_match(&[vec![MEAN_EMBED_NORM * 1.5, 0.0]], MEAN_EMBED_NORM).is_err()
    );

    // All 6 negative controls rejected
    assert_eq!(rep.negative_controls.len(), 6);
    for nc in &rep.negative_controls {
        assert_ne!(nc.outcome, OutcomeStatus::Accepted, "{}", nc.case_id);
    }
}

#[test]
fn cli_default_off_gate_two_run_determinism_and_sanitization() {
    let bin = env!("CARGO_BIN_EXE_inference-lab");
    let base = std::env::temp_dir().join(format!(
        "inference-lab-rsi-upstream-cli-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    for cmd in ["modular-check-routing", "latent-soft-codec"] {
        // 1. Omitting --enable-experiment MUST fail closed and NOT create output dir
        let refused_dir = base.join(format!("{cmd}-refused"));
        let refused = Command::new(bin)
            .args([cmd, "--out", refused_dir.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !refused.status.success(),
            "{cmd} unexpectedly succeeded without --enable-experiment"
        );
        assert!(
            !refused_dir.exists(),
            "{cmd} created dir even when --enable-experiment was omitted"
        );

        // 2. Run twice with --enable-experiment (testing both flag orders)
        let run1 = base.join(format!("{cmd}-run1"));
        let run2 = base.join(format!("{cmd}-run2"));

        let out1 = Command::new(bin)
            .args([cmd, "--enable-experiment", "--out", run1.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            out1.status.success(),
            "{cmd} run1 failed: {}",
            String::from_utf8_lossy(&out1.stderr)
        );

        // 3. Overwrite refusal on existing directory
        let overwrite = Command::new(bin)
            .args([cmd, "--enable-experiment", "--out", run1.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!overwrite.status.success());

        let out2 = Command::new(bin)
            .args([cmd, "--out", run2.to_str().unwrap(), "--enable-experiment"])
            .output()
            .unwrap();
        assert!(
            out2.status.success(),
            "{cmd} run2 failed: {}",
            String::from_utf8_lossy(&out2.stderr)
        );
        assert_eq!(out1.stdout, out2.stdout, "{cmd} stdout differed");

        let manifest_text = fs::read_to_string(run1.join("manifest.json")).unwrap();
        assert_no_host_leaks(&manifest_text, &format!("{cmd}/manifest.json"));

        for f in [
            "inputs.json",
            "results.json",
            "summary.md",
            "manifest.json",
            "COMPLETE",
        ] {
            let b1 = fs::read(run1.join(f)).unwrap();
            let b2 = fs::read(run2.join(f)).unwrap();
            assert_eq!(b1, b2, "{cmd}/{f} differed across two runs");
            if f == "COMPLETE" {
                assert!(b1.is_empty(), "{cmd}/COMPLETE must be 0 bytes");
            } else {
                let txt = String::from_utf8_lossy(&b1);
                assert_no_host_leaks(&txt, &format!("{cmd}/{f}"));
                if f != "manifest.json" {
                    assert!(
                        manifest_text.contains(&sha256_hex(&b1)),
                        "{cmd}/manifest.json missing sha256 for {f}"
                    );
                }
            }
        }
    }

    let _ = fs::remove_dir_all(&base);
}
