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

#[test]
fn qwen4_live_serve_receipt_roundtrip_and_negative_controls() {
    use qwen4_moe_qualify::{
        live_serve_results_json, live_serve_summary_md, parse_qwen4_live_serve_json,
        verify_qwen4_live_serve, BatchParitySample, LiveServeVerdict, Qwen4KvCacheDtype,
        Qwen4LiveServePayload, ReasoningEffortLevel, ReasoningEffortSweepEntry, LIVE_SERVE_SCHEMA,
    };

    let sha_a = sha256_hex(b"def fib(n): return n if n < 2 else fib(n-1)+fib(n-2)");
    let sha_b = sha256_hex(b"def is_prime(n): return n > 1 and all(n % i for i in range(2, n))");

    let good = Qwen4LiveServePayload {
        schema: LIVE_SERVE_SCHEMA.into(),
        model_repo: "Qwen/Qwen4-35B-A3B-FP8".into(),
        model_revision: "96ea0a8503cae69ab63ba4710bce595e50d2998e".into(),
        image_tag: "vllm/vllm-openai:qwen4".into(),
        image_digest: "sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67"
            .into(),
        vllm_version: "0.36.0.dev0".into(),
        device_name: "NVIDIA GB10".into(),
        driver_version: "580.173.02".into(),
        kv_cache_dtype: Qwen4KvCacheDtype::Fp8,
        language_model_only: true,
        lora_requested: true,
        lora_supported: false,
        lora_detail: "SupportsLoRA check probed".into(),
        mtp_enabled: true,
        mtp_num_speculative_tokens: 3,
        boot_seconds: 142.5,
        engine_ready_timeout_s: 1_800,
        idle_ram_gib: 4.2,
        resident_ram_gib: 88.4,
        post_shutdown_ram_gib: 4.5,
        custody_memory_max_gib: 100.0,
        max_token_divergence_rate: 0.05,
        effort_sweeps: vec![
            ReasoningEffortSweepEntry {
                effort: ReasoningEffortLevel::None,
                prompts_evaluated: 4,
                prompts_succeeded: 4,
                mean_output_tokens: 48.0,
                mean_reasoning_tokens: 0.0,
                mean_answer_tokens: 48.0,
                throughput_tok_s: 42.5,
                length_stopped_count: 0,
            },
            ReasoningEffortSweepEntry {
                effort: ReasoningEffortLevel::Low,
                prompts_evaluated: 4,
                prompts_succeeded: 4,
                mean_output_tokens: 112.0,
                mean_reasoning_tokens: 64.0,
                mean_answer_tokens: 48.0,
                throughput_tok_s: 41.0,
                length_stopped_count: 0,
            },
            ReasoningEffortSweepEntry {
                effort: ReasoningEffortLevel::High,
                prompts_evaluated: 4,
                prompts_succeeded: 4,
                mean_output_tokens: 240.0,
                mean_reasoning_tokens: 190.0,
                mean_answer_tokens: 50.0,
                throughput_tok_s: 39.8,
                length_stopped_count: 0,
            },
        ],
        batch_parity: vec![
            BatchParitySample {
                prompt_id: "code_fib".into(),
                b1_token_ids: vec![750, 12912, 7, 77, 982, 470],
                b4_token_ids: vec![750, 12912, 7, 77, 982, 470],
                b1_text_sha256: sha_a.clone(),
                b4_text_sha256: sha_a.clone(),
            },
            BatchParitySample {
                prompt_id: "code_prime".into(),
                b1_token_ids: vec![750, 374, 62, 12490, 7, 77],
                b4_token_ids: vec![750, 374, 62, 12490, 7, 77],
                b1_text_sha256: sha_b.clone(),
                b4_text_sha256: sha_b.clone(),
            },
        ],
    };

    let rep = verify_qwen4_live_serve(&good);
    assert_eq!(rep.verdict, LiveServeVerdict::PassLiveGb10Qualified);
    assert!(rep.verdict.is_pass());
    assert!(rep.effort_conciseness_monotonic);
    assert_eq!(rep.exact_parity_prompts, 2);
    assert_eq!(rep.total_parity_prompts, 2);
    let json_out = live_serve_results_json(&rep);
    let md_out = live_serve_summary_md(&rep);
    assert!(!json_out.contains("/home/"));
    assert!(md_out.contains("pass_live_gb10_qualified"));

    // Negative control 1: B1 vs B4 token divergence fails closed
    let mut nc1 = good.clone();
    nc1.batch_parity[0].b4_token_ids[3] = 9999;
    assert_eq!(
        verify_qwen4_live_serve(&nc1).verdict,
        LiveServeVerdict::FailBatchParityDivergence
    );

    // Negative control 2: custody RAM cap exceeded fails closed
    let mut nc2 = good.clone();
    nc2.resident_ram_gib = 109.5;
    assert_eq!(
        verify_qwen4_live_serve(&nc2).verdict,
        LiveServeVerdict::FailCustodyOrCleanup
    );

    // Negative control 3: post-shutdown memory leak fails closed
    let mut nc3 = good.clone();
    nc3.post_shutdown_ram_gib = 24.0;
    assert_eq!(
        verify_qwen4_live_serve(&nc3).verdict,
        LiveServeVerdict::FailCustodyOrCleanup
    );

    // Negative control 4: engine_ready_timeout_s below GB10 1800s floor fails closed
    let mut nc4 = good.clone();
    nc4.engine_ready_timeout_s = 600;
    assert_eq!(
        verify_qwen4_live_serve(&nc4).verdict,
        LiveServeVerdict::FailBootOrTimeout
    );

    // Negative control 5: length-stopped rate > 5% fails closed
    let mut nc5 = good.clone();
    nc5.effort_sweeps[2].length_stopped_count = 2;
    assert_eq!(
        verify_qwen4_live_serve(&nc5).verdict,
        LiveServeVerdict::FailEffortSweep
    );

    // Negative control 6: missing required reasoning effort fails closed
    let mut nc6 = good.clone();
    nc6.effort_sweeps.pop();
    assert_eq!(
        verify_qwen4_live_serve(&nc6).verdict,
        LiveServeVerdict::FailEffortSweep
    );

    // Negative control 7: host path leak rejected fail-closed
    let mut nc7 = good.clone();
    nc7.lora_detail = "/home/user/secret".into();
    assert_eq!(
        verify_qwen4_live_serve(&nc7).verdict,
        LiveServeVerdict::FailInvalidPayload
    );

    // Negative control 8: invalid JSON rejected
    assert!(parse_qwen4_live_serve_json("{}").is_err());

    // JSON parse roundtrip ("off" alias normalizes to "none")
    let raw_json = format!(
        r#"{{
          "schema": "{LIVE_SERVE_SCHEMA}",
          "model_repo": "Qwen/Qwen4-35B-A3B-FP8",
          "model_revision": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
          "image_tag": "vllm/vllm-openai:qwen4",
          "image_digest": "sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67",
          "vllm_version": "0.36.0.dev0",
          "device_name": "NVIDIA GB10",
          "driver_version": "580.173.02",
          "kv_cache_dtype": "fp8",
          "language_model_only": true,
          "lora_requested": true,
          "lora_supported": false,
          "lora_detail": "probed",
          "mtp_enabled": true,
          "mtp_num_speculative_tokens": 3,
          "boot_seconds": 120.0,
          "engine_ready_timeout_s": 1800,
          "idle_ram_gib": 4.2,
          "resident_ram_gib": 80.0,
          "post_shutdown_ram_gib": 4.4,
          "custody_memory_max_gib": 100.0,
          "effort_sweeps": [
            {{"effort":"off","prompts_evaluated":4,"prompts_succeeded":4,"mean_output_tokens":40.0,"mean_reasoning_tokens":0.0,"mean_answer_tokens":40.0,"throughput_tok_s":45.0,"length_stopped_count":0}},
            {{"effort":"low","prompts_evaluated":4,"prompts_succeeded":4,"mean_output_tokens":90.0,"mean_reasoning_tokens":50.0,"mean_answer_tokens":40.0,"throughput_tok_s":43.0,"length_stopped_count":0}},
            {{"effort":"high","prompts_evaluated":4,"prompts_succeeded":4,"mean_output_tokens":180.0,"mean_reasoning_tokens":140.0,"mean_answer_tokens":40.0,"throughput_tok_s":41.0,"length_stopped_count":0}}
          ],
          "batch_parity": [
            {{"prompt_id":"p1","b1_token_ids":[1,2,3],"b4_token_ids":[1,2,3],"b1_text_sha256":"{sha_a}","b4_text_sha256":"{sha_a}"}}
          ]
        }}"#
    );
    let parsed = parse_qwen4_live_serve_json(&raw_json).expect("valid live serve json");
    assert_eq!(parsed.effort_sweeps[0].effort, ReasoningEffortLevel::None);
    assert_eq!(
        verify_qwen4_live_serve(&parsed).verdict,
        LiveServeVerdict::PassLiveGb10Qualified
    );
}
