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
