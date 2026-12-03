use std::fs;
use std::process::Command;

use inference_lab::json::sha256_hex;
use inference_lab::nemotron_ssm_rsi::{
    audit_batch_jitter, evaluate_hot_reload_benchmark, execute_ssm_injection,
    is_nemotron_mamba2_layer, l2_norm_f64, placebo_shuffle_snapshot, relative_l2_err,
    run_default_harness, validate_counterfactual_derangement,
    validate_stratified_counterfactual_derangement, BatchConcurrencyTier, BatchJitterAuditInput,
    BatchJitterErrorCode, BatchJitterGatePolicy, BatchJitterVerdict, BatchObservation,
    ConvStatePolicy, Mamba2LayerStateSpec, Mamba2StateSnapshot, ReloadVerdict, SsmContractVerdict,
    SsmDtype, SsmErrorCode, SsmInjectionArm, SsmInjectionPoint, SsmInjectionRequest,
    NEMOTRON_ATTN_LAYERS, NEMOTRON_MAMBA2_LAYERS, SSM_NORM_MATCH_TOL,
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
fn nemotron_ssm_rsi_default_harness_invariants_and_controls() {
    let rep = run_default_harness();
    assert_eq!(rep.execution_class, ExecutionClass::BoundedContractHarness);
    assert_eq!(
        rep.hardware_gate.status,
        ExecutionClass::UnavailableHardwareRuntime
    );
    assert!(rep.synthetic_contract_fixture);

    // 1. Clean batch-jitter pass across B1, B4, B8
    assert_eq!(
        rep.jitter_pass_report.verdict,
        BatchJitterVerdict::PassDeterministic
    );
    assert_eq!(
        rep.jitter_pass_report.recommended_max_concurrency,
        BatchConcurrencyTier::B8
    );
    assert_eq!(rep.jitter_pass_report.tiers.len(), 3);
    assert_eq!(rep.jitter_pass_report.b1_pass_count, 14);
    assert_eq!(rep.jitter_pass_report.b1_total_tasks, 24);

    // 2. Spark vLLM r32 Solo 8x concurrency regression (14/24 -> 9/24) caught fail-closed
    let reg = &rep.jitter_spark_r32_regression_report;
    assert_eq!(reg.verdict, BatchJitterVerdict::FailBatchJitterDivergence);
    assert_eq!(reg.recommended_max_concurrency, BatchConcurrencyTier::B4);
    assert!(reg
        .error_codes
        .contains(&BatchJitterErrorCode::PassRateDrop));
    let b8 = reg
        .tiers
        .iter()
        .find(|t| t.tier == BatchConcurrencyTier::B8)
        .unwrap();
    assert_eq!(b8.passed_tasks, 9);
    assert_eq!(b8.b1_pass_tier_fail_regressions, 5);
    assert!(!b8.tier_passed_gate);

    // 3. Delta hot-reload < 10s SLA & failure retention
    let hr = &rep.hot_reload_report;
    assert_eq!(hr.verdict, ReloadVerdict::PassUnderTarget);
    assert!(hr.delta_swap_p95_ms.unwrap() < 10_000.0);
    assert!(hr.speedup_vs_cold.unwrap() > 10.0);
    let delta_summary = hr
        .mode_summaries
        .iter()
        .find(|m| m.mode.as_str() == "in_process_delta_swap")
        .unwrap();
    assert_eq!(delta_summary.planned_trials, 3);
    assert_eq!(delta_summary.accepted_trials, 2);
    assert_eq!(delta_summary.failed_trials, 1);

    // 4. Mamba-2 SSM-state 6-arm matrix + F in {0, 32, 128}
    assert_eq!(rep.ssm_arm_receipts.len(), 6);
    let active = rep
        .ssm_arm_receipts
        .iter()
        .find(|r| r.arm == SsmInjectionArm::ActiveTransfer)
        .unwrap();
    let placebo = rep
        .ssm_arm_receipts
        .iter()
        .find(|r| r.arm == SsmInjectionArm::PlaceboNormMatched)
        .unwrap();
    let none = rep
        .ssm_arm_receipts
        .iter()
        .find(|r| r.arm == SsmInjectionArm::None)
        .unwrap();
    let eq_text = rep
        .ssm_arm_receipts
        .iter()
        .find(|r| r.arm == SsmInjectionArm::EqualBandwidthText)
        .unwrap();
    let blend_zeros = rep
        .ssm_arm_receipts
        .iter()
        .find(|r| r.arm == SsmInjectionArm::BlendWithZeros)
        .unwrap();
    assert!(active.mean_sender_vs_injected_cosine > 0.999);
    assert!(placebo.max_norm_match_abs_err <= SSM_NORM_MATCH_TOL);
    assert!(placebo.max_head_norm_match_rel_err <= SSM_NORM_MATCH_TOL);
    assert!(placebo.mean_sender_vs_injected_cosine.abs() < 0.35);
    assert_eq!(none.total_wire_bytes, 0);
    assert!(active.total_wire_bytes > 0);
    assert_eq!(eq_text.total_wire_bytes, 192);
    assert_eq!(blend_zeros.total_wire_bytes, 0);
    assert_eq!(rep.filler_survival_receipts.len(), 3);

    // 5. All 15 executable negative controls fail closed with exact expected error codes
    assert_eq!(rep.negative_controls.len(), 15);
    for nc in &rep.negative_controls {
        assert_ne!(nc.outcome, OutcomeStatus::Accepted, "{}", nc.case_id);
        assert!(
            nc.observed_error_codes
                .iter()
                .any(|c| c == &nc.expected_error_code),
            "{} missing {}",
            nc.case_id,
            nc.expected_error_code
        );
    }
}

#[test]
fn mamba2_placebo_norm_match_derangement_and_layer_guards() {
    for l in NEMOTRON_MAMBA2_LAYERS {
        assert!(is_nemotron_mamba2_layer(l));
    }
    for l in NEMOTRON_ATTN_LAYERS {
        assert!(!is_nemotron_mamba2_layer(l));
    }

    let snap = Mamba2StateSnapshot {
        snapshot_id: "unit-snap".into(),
        episode_id: "ep-a".into(),
        family_id: Some("fam-1".into()),
        model_digest: "sha256:test".into(),
        filler_tokens: 32,
        filler_corpus_sha256: None,
        raw_tensor_sha256: None,
        conv_state_sha256: None,
        layers: vec![Mamba2LayerStateSpec {
            layer_idx: 44,
            num_heads: 2,
            head_dim: 4,
            state_dim: 4,
            dtype: SsmDtype::Fp16,
            values: (0..32).map(|i| ((i as f64) - 15.5) * 0.1).collect(),
            per_head_l2_norms: None,
            raw_tensor_sha256: None,
        }],
    };
    let orig_norm = l2_norm_f64(&snap.layers[0].values).unwrap();
    let orig_heads = snap.layers[0].head_l2_norms().unwrap();
    let placebo1 = placebo_shuffle_snapshot(&snap, 99).unwrap();
    let placebo2 = placebo_shuffle_snapshot(&snap, 99).unwrap();
    assert_eq!(placebo1, placebo2);
    let placebo_norm = l2_norm_f64(&placebo1.layers[0].values).unwrap();
    assert!((orig_norm - placebo_norm).abs() <= SSM_NORM_MATCH_TOL);
    let placebo_heads = placebo1.layers[0].head_l2_norms().unwrap();
    for (&oh, &ph) in orig_heads.iter().zip(placebo_heads.iter()) {
        assert!(relative_l2_err(ph, oh) <= SSM_NORM_MATCH_TOL);
    }
    assert_ne!(snap.layers[0].values, placebo1.layers[0].values);

    assert!(validate_counterfactual_derangement(
        &["e1".into(), "e2".into(), "e3".into()],
        &["e2".into(), "e3".into(), "e1".into()]
    )
    .is_ok());
    assert_eq!(
        validate_counterfactual_derangement(
            &["e1".into(), "e2".into()],
            &["e1".into(), "e3".into()]
        ),
        Err(SsmErrorCode::CounterfactualFixedPoint)
    );
    assert_eq!(
        validate_counterfactual_derangement(
            &["e1".into(), "e2".into(), "e3".into()],
            &["e2".into(), "e3".into(), "e2".into()]
        ),
        Err(SsmErrorCode::CounterfactualNotPermutation)
    );
    assert_eq!(
        validate_stratified_counterfactual_derangement(
            &["e1".into(), "e2".into()],
            &["e2".into(), "e1".into()],
            Some(&["fam-a".into(), "fam-b".into()]),
            Some(&["fam-b".into(), "fam-a".into()])
        ),
        Err(SsmErrorCode::CounterfactualFamilyMismatch)
    );

    // Reject duplicate task observation at same tier
    let dup_rep = audit_batch_jitter(&BatchJitterAuditInput {
        run_id: "dup".into(),
        model_digest: "sha256:x".into(),
        mamba_backend: "flashinfer".into(),
        mamba_ssm_cache_dtype: "float16".into(),
        policy: BatchJitterGatePolicy::default(),
        observations: vec![
            BatchObservation {
                task_id: "t0".into(),
                tier: BatchConcurrencyTier::B1,
                output_sha256: "aaa".into(),
                passed: true,
                max_abs_logit_diff_vs_b1: 0.0,
                first_divergent_token_idx: None,
            },
            BatchObservation {
                task_id: "t0".into(),
                tier: BatchConcurrencyTier::B1,
                output_sha256: "aaa".into(),
                passed: true,
                max_abs_logit_diff_vs_b1: 0.0,
                first_divergent_token_idx: None,
            },
        ],
    });
    assert_eq!(dup_rep.verdict, BatchJitterVerdict::InvalidInput);
    assert!(dup_rep
        .error_codes
        .contains(&BatchJitterErrorCode::DuplicateTaskTier));

    // Reject empty hot-reload trials
    let empty_hr =
        evaluate_hot_reload_benchmark(&inference_lab::nemotron_ssm_rsi::HotReloadBenchmarkInput {
            run_id: "empty".into(),
            policy: Default::default(),
            trials: Vec::new(),
        });
    assert_eq!(empty_hr.verdict, ReloadVerdict::InvalidInput);

    // Reject mismatched sender vs receiver layer sets
    let mut snap_b = snap.clone();
    snap_b.episode_id = "ep-b".into();
    snap_b.layers[0].layer_idx = 46;
    let rec = execute_ssm_injection(&SsmInjectionRequest {
        request_id: "mismatch-layer".into(),
        arm: SsmInjectionArm::ActiveTransfer,
        alpha: 0.5,
        placebo_seed: 1,
        target_norm_override: None,
        norm_rel_tol_override: None,
        conv_state_policy: ConvStatePolicy::ZeroScoutLeak,
        injection_point: SsmInjectionPoint::PostPrefillBlend,
        max_wire_bytes: None,
        wire_bytes_override: None,
        strict_digest: false,
        require_same_family_counterfactual: false,
        sender_snapshot: snap,
        receiver_snapshot: snap_b,
        injected_snapshot: None,
    });
    assert_eq!(rec.verdict, SsmContractVerdict::Rejected);
    assert!(rec.error_codes.contains(&SsmErrorCode::LayerSetMismatch));
}

#[test]
fn cli_nemotron_ssm_rsi_two_run_determinism_and_live_input_modes() {
    let bin = env!("CARGO_BIN_EXE_inference-lab");
    let base = std::env::temp_dir().join(format!(
        "inference-lab-nemotron-ssm-rsi-cli-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).unwrap();

    // 1. Default harness two-run byte-identical + manifest verification + zero host paths
    let run1 = base.join("default-run1");
    let run2 = base.join("default-run2");
    let out1 = Command::new(bin)
        .args(["nemotron-ssm-rsi", "--out", run1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "default run1 failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let out2 = Command::new(bin)
        .args(["nemotron-ssm-rsi", "--out", run2.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out2.status.success());
    assert_eq!(out1.stdout, out2.stdout);

    // Overwrite refusal
    let overwrite = Command::new(bin)
        .args(["nemotron-ssm-rsi", "--out", run1.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!overwrite.status.success());

    let manifest_text = fs::read_to_string(run1.join("manifest.json")).unwrap();
    assert_no_host_leaks(&manifest_text, "manifest.json");
    for f in [
        "inputs.json",
        "results.json",
        "summary.md",
        "manifest.json",
        "COMPLETE",
    ] {
        let b1 = fs::read(run1.join(f)).unwrap();
        let b2 = fs::read(run2.join(f)).unwrap();
        assert_eq!(b1, b2, "{f} differed across two runs");
        if f == "COMPLETE" {
            assert!(b1.is_empty());
        } else {
            let txt = String::from_utf8_lossy(&b1);
            assert_no_host_leaks(&txt, f);
            if f != "manifest.json" {
                assert!(manifest_text.contains(&sha256_hex(&b1)));
            }
        }
    }

    // 2. Live --audit-batch-jitter fail-closed exit code 3
    let jitter_in = base.join("jitter_fail.json");
    fs::write(
        &jitter_in,
        r#"{
          "run_id": "cli-jitter-fail",
          "model_digest": "sha256:r32",
          "mamba_backend": "flashinfer",
          "mamba_ssm_cache_dtype": "float16",
          "observations": [
            {"task_id":"t0","batch_size":1,"output_sha256":"aaa","passed":true,"max_abs_logit_diff_vs_b1":0.0},
            {"task_id":"t1","batch_size":1,"output_sha256":"bbb","passed":true,"max_abs_logit_diff_vs_b1":0.0},
            {"task_id":"t0","batch_size":4,"output_sha256":"aaa","passed":true,"max_abs_logit_diff_vs_b1":0.001},
            {"task_id":"t1","batch_size":4,"output_sha256":"bbb","passed":true,"max_abs_logit_diff_vs_b1":0.001},
            {"task_id":"t0","batch_size":8,"output_sha256":"aaa","passed":true,"max_abs_logit_diff_vs_b1":0.002},
            {"task_id":"t1","batch_size":8,"output_sha256":"zzz","passed":false,"max_abs_logit_diff_vs_b1":0.09,"first_divergent_token_idx":19}
          ]
        }"#,
    )
    .unwrap();
    let jitter_out = base.join("jitter-out");
    let jproc = Command::new(bin)
        .args([
            "nemotron-ssm-rsi",
            "--audit-batch-jitter",
            "--input",
            jitter_in.to_str().unwrap(),
            "--out",
            jitter_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(jproc.status.code(), Some(3));
    let jres = fs::read_to_string(jitter_out.join("results.json")).unwrap();
    assert!(jres.contains("E_JITTER_PASS_RATE_DROP"));
    assert!(jres.contains("\"recommended_max_concurrency\": 4"));
    assert!(jitter_out.join("COMPLETE").is_file());
    assert_no_host_leaks(
        &fs::read_to_string(jitter_out.join("inputs.json")).unwrap(),
        "jitter/inputs.json",
    );

    // 3. Live --bench-hot-reload pass (exit 0) and fail (exit 3)
    let reload_in = base.join("reload_pass.json");
    fs::write(
        &reload_in,
        r#"{
          "run_id": "cli-reload-pass",
          "trials": [
            {"trial_id":"c1","mode":"cold_container_reload","outcome":"accepted","delta_bytes":60000000000,"edited_shard_count":14,"total_shard_count":14,"sync_ms":0,"apply_ms":65000,"health_probe_ms":8000,"total_wall_ms":73000,"expected_weight_digest":"sha256:g1","observed_weight_digest":"sha256:g1","incarnation_changed":true,"post_swap_probe_ok":true},
            {"trial_id":"d1","mode":"in_process_delta_swap","outcome":"accepted","delta_bytes":67108864,"edited_shard_count":2,"total_shard_count":14,"sync_ms":400,"apply_ms":1900,"health_probe_ms":600,"total_wall_ms":2900,"expected_weight_digest":"sha256:g1","observed_weight_digest":"sha256:g1","incarnation_changed":true,"post_swap_probe_ok":true}
          ]
        }"#,
    )
    .unwrap();
    let reload_out = base.join("reload-out");
    let rproc = Command::new(bin)
        .args([
            "nemotron-ssm-rsi",
            "--bench-hot-reload",
            "--input",
            reload_in.to_str().unwrap(),
            "--out",
            reload_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(rproc.status.code(), Some(0));
    let rres = fs::read_to_string(reload_out.join("results.json")).unwrap();
    assert!(rres.contains("PASS_UNDER_TARGET"));

    // 4. Live --validate-ssm-state reject Attention layer 5 (exit 3)
    let ssm_in = base.join("ssm_bad_layer.json");
    fs::write(
        &ssm_in,
        r#"{
          "request_id": "cli-ssm-attn-reject",
          "arm": "placebo_norm_matched",
          "alpha": 0.5,
          "placebo_seed": 7,
          "sender_snapshot": {
            "snapshot_id": "s1",
            "episode_id": "ep1",
            "filler_tokens": 32,
            "layers": [{"layer_idx": 5, "num_heads": 1, "head_dim": 2, "state_dim": 2, "dtype": "float16", "values": [1.0, 2.0, 3.0, 4.0]}]
          },
          "receiver_snapshot": {
            "snapshot_id": "r1",
            "episode_id": "ep1",
            "filler_tokens": 32,
            "layers": [{"layer_idx": 5, "num_heads": 1, "head_dim": 2, "state_dim": 2, "dtype": "float16", "values": [0.5, 0.5, 0.5, 0.5]}]
          }
        }"#,
    )
    .unwrap();
    let ssm_out = base.join("ssm-out");
    let sproc = Command::new(bin)
        .args([
            "nemotron-ssm-rsi",
            "--validate-ssm-state",
            "--input",
            ssm_in.to_str().unwrap(),
            "--out",
            ssm_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(sproc.status.code(), Some(3));
    let sres = fs::read_to_string(ssm_out.join("results.json")).unwrap();
    assert!(sres.contains("E_SSM_NON_MAMBA_LAYER"));

    // 5. Live --validate-ssm-state full-scale Nemotron-3.5 (64x64x128) summary mode + PrePrefillT0 zero receiver (exit 0)
    let model_sha = sha256_hex(b"nemotron-3.5-lightning-cli-test-model");
    let sender_sha = sha256_hex(b"scout-bf16-fullscale-raw-bytes");
    let recv_sha = sha256_hex(b"patcher-t0-zero-raw-bytes");
    let filler_sha = sha256_hex(b"filler-corpus-32-tokens");
    let head_norms_s: Vec<String> = (0..64)
        .map(|h| format!("{:.3}", 1.0 + (h as f64) * 0.5))
        .collect();
    let head_norms_z: Vec<String> = vec!["0.0".into(); 64];
    let fullscale_in = base.join("ssm_fullscale_t0.json");
    fs::write(
        &fullscale_in,
        format!(
            r#"{{
              "request_id": "cli-fullscale-t0-ok",
              "arm": "active_transfer",
              "alpha": 1.0,
              "conv_state_policy": "zero_scout_leak",
              "injection_point": "pre_prefill_t0",
              "strict_digest": true,
              "sender_snapshot": {{
                "snapshot_id": "s-full",
                "episode_id": "ep-fs-1",
                "family_id": "p3_arith",
                "model_digest": "sha256:{model_sha}",
                "filler_tokens": 0,
                "raw_tensor_sha256": "{sender_sha}",
                "layers": [
                  {{"layer_idx": 44, "num_heads": 64, "head_dim": 64, "state_dim": 128, "dtype": "bfloat16", "per_head_l2_norms": [{}], "raw_tensor_sha256": "{sender_sha}"}}
                ]
              }},
              "receiver_snapshot": {{
                "snapshot_id": "r-full-t0",
                "episode_id": "ep-fs-1",
                "family_id": "p3_arith",
                "model_digest": "sha256:{model_sha}",
                "filler_tokens": 32,
                "filler_corpus_sha256": "{filler_sha}",
                "raw_tensor_sha256": "{recv_sha}",
                "layers": [
                  {{"layer_idx": 44, "num_heads": 64, "head_dim": 64, "state_dim": 128, "dtype": "bfloat16", "per_head_l2_norms": [{}], "raw_tensor_sha256": "{recv_sha}"}}
                ]
              }}
            }}"#,
            head_norms_s.join(","),
            head_norms_z.join(","),
        ),
    )
    .unwrap();
    let fullscale_out = base.join("ssm-fullscale-out");
    let fs_proc = Command::new(bin)
        .args([
            "nemotron-ssm-rsi",
            "--validate-ssm-state",
            "--input",
            fullscale_in.to_str().unwrap(),
            "--out",
            fullscale_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        fs_proc.status.code(),
        Some(0),
        "fullscale t0 failed: {}",
        String::from_utf8_lossy(&fs_proc.stderr)
    );
    let fs_res = fs::read_to_string(fullscale_out.join("results.json")).unwrap();
    assert!(fs_res.contains("\"verdict\": \"VALID\""));
    assert!(fs_res.contains("\"total_wire_bytes\": 1048576"));
    assert!(fs_res.contains("\"conv_state_policy\": \"zero_scout_leak\""));
    assert!(fs_res.contains("\"injection_point\": \"pre_prefill_t0\""));
    assert!(fs_res.contains(&sender_sha));

    // 6. Live --validate-ssm-state equal_bandwidth_text wire budget exceeded (exit 3)
    let ebt_in = base.join("ssm_ebt_over.json");
    fs::write(
        &ebt_in,
        format!(
            r#"{{
              "request_id": "cli-ebt-over",
              "arm": "equal_bandwidth_text",
              "alpha": 0.0,
              "max_wire_bytes": 256,
              "wire_bytes_override": 300,
              "strict_digest": true,
              "sender_snapshot": {{
                "snapshot_id": "s1",
                "episode_id": "ep1",
                "model_digest": "sha256:{model_sha}",
                "layers": [{{"layer_idx": 44, "num_heads": 2, "head_dim": 2, "state_dim": 2, "dtype": "float16", "values": [1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0]}}]
              }},
              "receiver_snapshot": {{
                "snapshot_id": "r1",
                "episode_id": "ep1",
                "model_digest": "sha256:{model_sha}",
                "layers": [{{"layer_idx": 44, "num_heads": 2, "head_dim": 2, "state_dim": 2, "dtype": "float16", "values": [0.5,0.5,0.5,0.5,0.5,0.5,0.5,0.5]}}]
              }}
            }}"#
        ),
    )
    .unwrap();
    let ebt_out = base.join("ssm-ebt-over-out");
    let ebt_proc = Command::new(bin)
        .args([
            "nemotron-ssm-rsi",
            "--validate-ssm-state",
            "--input",
            ebt_in.to_str().unwrap(),
            "--out",
            ebt_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(ebt_proc.status.code(), Some(3));
    let ebt_res = fs::read_to_string(ebt_out.join("results.json")).unwrap();
    assert!(ebt_res.contains("E_SSM_WIRE_BUDGET_EXCEEDED"));

    let _ = fs::remove_dir_all(&base);
}
