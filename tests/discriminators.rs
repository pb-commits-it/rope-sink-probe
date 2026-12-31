mod common;

use common::{
    assert_float_tol, check_float_tol, load_extended_fixtures, load_frozen_fixtures,
    parse_strict_output_json, run_cli, to_json_string, FloatTolContext, TJson,
};

fn find_rope_fixture<'a>(fixtures: &'a TJson, prefix: &str) -> &'a TJson {
    fixtures
        .req("rope_fixtures")
        .as_arr()
        .iter()
        .find(|f| f.req("fixture_id").as_str().starts_with(prefix))
        .expect("rope fixture")
}

fn find_sink_fixture<'a>(fixtures: &'a TJson, prefix: &str) -> &'a TJson {
    fixtures
        .req("attention_sink_fixtures")
        .req("rows")
        .as_arr()
        .iter()
        .find(|r| r.req("row_id").as_str().starts_with(prefix))
        .expect("sink fixture")
}

fn find_discriminator<'a>(fixtures: &'a TJson, prefix: &str) -> &'a TJson {
    fixtures
        .req("red_green_discriminators")
        .as_arr()
        .iter()
        .find(|d| d.req("discriminator_id").as_str().starts_with(prefix))
        .expect("discriminator")
}

fn run_f01() -> TJson {
    let fixtures = load_frozen_fixtures();
    let f01 = find_rope_fixture(&fixtures, "F-01");
    let payload = to_json_string(f01.req("input"));
    let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(out.code, 0, "F-01 failed: {}", out.stderr);
    parse_strict_output_json(&out.stdout)
}

fn run_sink_by_prefix(prefix: &str) -> TJson {
    let fixtures = load_frozen_fixtures();
    let row = find_sink_fixture(&fixtures, prefix);
    let mut obj = vec![(
        "row_id".to_string(),
        TJson::Str(row.req("row_id").as_str().to_string()),
    )];
    for (k, v) in row.req("input").as_obj() {
        obj.push((k.clone(), v.clone()));
    }
    let payload = to_json_string(&TJson::Obj(vec![(
        "rows".into(),
        TJson::Arr(vec![TJson::Obj(obj)]),
    )]));
    let out = run_cli(&["sink", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(
        out.code, 0,
        "{prefix} failed (exit {}): {}",
        out.code, out.stderr
    );
    parse_strict_output_json(&out.stdout)
        .req("attention_sink_rows")
        .as_arr()[0]
        .clone()
}

#[test]
fn d01_yarn_high_freq_pi_leak() {
    let fixtures = load_frozen_fixtures();
    let d01 = find_discriminator(&fixtures, "D-01");
    let actual = run_f01();
    let yarn = actual.req("methods").req("yarn");
    let pairs = yarn.req("pairs").as_arr();
    let t0 = pairs[0].req("effective_theta").as_f64();
    let t1 = pairs[1].req("effective_theta").as_f64();
    let col = yarn
        .req("summary")
        .req("compression_induced_collapse_pairs")
        .as_u64_vec();

    // GREEN assertions (fail under --features mutant-d01)
    let green = d01.req("expected_green");
    assert_float_tol(
        "D-01 green theta[0]",
        "effective_theta",
        t0,
        green.req("yarn_pair_0_effective_theta").as_f64(),
        FloatTolContext::default(),
    );
    assert_float_tol(
        "D-01 green theta[1]",
        "effective_theta",
        t1,
        green.req("yarn_pair_1_effective_theta").as_f64(),
        FloatTolContext::default(),
    );
    assert_eq!(
        col,
        green
            .req("yarn_compression_induced_collapse_pairs")
            .as_u64_vec()
    );

    // RED mutant verification: documented fault MUST fail float comparator & discrete check
    let red = d01.req("expected_red_mutant");
    assert!(check_float_tol(
        "effective_theta",
        red.req("yarn_pair_0_effective_theta").as_f64(),
        green.req("yarn_pair_0_effective_theta").as_f64(),
        FloatTolContext::default(),
    )
    .is_err());
    assert!(check_float_tol(
        "effective_theta",
        red.req("yarn_pair_1_effective_theta").as_f64(),
        green.req("yarn_pair_1_effective_theta").as_f64(),
        FloatTolContext::default(),
    )
    .is_err());
    assert_ne!(
        red.req("yarn_compression_induced_collapse_pairs")
            .as_u64_vec(),
        green
            .req("yarn_compression_induced_collapse_pairs")
            .as_u64_vec()
    );
}

#[test]
fn d02_yarn_inverted_ramp() {
    let fixtures = load_frozen_fixtures();
    let d02 = find_discriminator(&fixtures, "D-02");
    let actual = run_f01();
    let yarn = actual.req("methods").req("yarn");
    let pairs = yarn.req("pairs").as_arr();
    let green = d02.req("expected_green");

    // GREEN assertions (fail under --features mutant-d02)
    assert_float_tol(
        "D-02 green theta[0]",
        "effective_theta",
        pairs[0].req("effective_theta").as_f64(),
        green.req("yarn_pair_0_effective_theta").as_f64(),
        FloatTolContext::default(),
    );
    assert_float_tol(
        "D-02 green theta[3]",
        "effective_theta",
        pairs[3].req("effective_theta").as_f64(),
        green.req("yarn_pair_3_effective_theta").as_f64(),
        FloatTolContext::default(),
    );
    assert_eq!(
        yarn.req("summary")
            .req("ood_phase_extrapolated_pairs")
            .as_u64_vec(),
        green.req("yarn_ood_phase_extrapolated_pairs").as_u64_vec()
    );

    // RED mutant verification
    let red = d02.req("expected_red_mutant");
    assert!(check_float_tol(
        "effective_theta",
        red.req("yarn_pair_3_effective_theta").as_f64(),
        green.req("yarn_pair_3_effective_theta").as_f64(),
        FloatTolContext::default(),
    )
    .is_err());
    assert_ne!(
        red.req("yarn_ood_phase_extrapolated_pairs").as_u64_vec(),
        green.req("yarn_ood_phase_extrapolated_pairs").as_u64_vec()
    );
}

#[test]
fn d03_ntk_wrong_exponent() {
    let fixtures = load_frozen_fixtures();
    let ext = load_extended_fixtures();
    let d03 = find_discriminator(&fixtures, "D-03");
    let actual = run_f01();
    let ntk = actual.req("methods").req("ntk_aware");
    let pairs = ntk.req("pairs").as_arr();
    let green = d03.req("expected_green");

    // Verify corrected literal matches expected_green (63496.04207872797)
    let corr = ext
        .req("discriminator_corrections")
        .req("D-03_ntk_wrong_exponent")
        .req("corrected_failing_assertion")
        .as_str();
    assert!(corr.contains("63496.04207872797"));

    // GREEN assertions (fail under --features mutant-d03)
    assert_float_tol(
        "D-03 green ntk_scaled_base",
        "ntk_scaled_base",
        ntk.req("ntk_scaled_base").as_f64(),
        green.req("ntk_scaled_base").as_f64(),
        FloatTolContext::default(),
    );
    assert_float_tol(
        "D-03 green theta[3]",
        "effective_theta",
        pairs[3].req("effective_theta").as_f64(),
        green.req("ntk_pair_3_effective_theta").as_f64(),
        FloatTolContext::default(),
    );
    assert_eq!(
        ntk.req("summary")
            .req("ood_phase_extrapolated_pairs")
            .as_u64_vec(),
        green.req("ntk_ood_phase_extrapolated_pairs").as_u64_vec()
    );

    // RED mutant verification
    let red = d03.req("expected_red_mutant");
    assert!(check_float_tol(
        "ntk_scaled_base",
        red.req("ntk_scaled_base").as_f64(),
        green.req("ntk_scaled_base").as_f64(),
        FloatTolContext::default(),
    )
    .is_err());
    assert!(check_float_tol(
        "effective_theta",
        red.req("ntk_pair_3_effective_theta").as_f64(),
        green.req("ntk_pair_3_effective_theta").as_f64(),
        FloatTolContext::default(),
    )
    .is_err());
}

#[test]
fn d04_softmax_missing_lse_shift() {
    let fixtures = load_frozen_fixtures();
    let d04 = find_discriminator(&fixtures, "D-04");
    let green = d04.req("expected_green");

    // GREEN assertions on S-03 (fail under --features mutant-d04)
    let s03 = run_sink_by_prefix("S-03");
    assert_float_tol(
        "D-04 green top1_mass",
        "top1_mass",
        s03.req("top1_mass").as_f64(),
        green.req("top1_mass").as_f64(),
        FloatTolContext::default(),
    );
    assert_float_tol(
        "D-04 green entropy_nats",
        "entropy_nats",
        s03.req("entropy_nats").as_f64(),
        green.req("entropy_nats").as_f64(),
        FloatTolContext::default(),
    );

    // RED mutant verification: naive unshifted exp(1006.0) overflows to NaN -> rejected by comparator
    let naive_num = 1006.0_f64.exp();
    let naive_den = naive_num + 7.0 * 1000.0_f64.exp();
    let naive_p0 = naive_num / naive_den;
    assert!(naive_p0.is_nan());
    assert!(check_float_tol(
        "top1_mass",
        naive_p0,
        green.req("top1_mass").as_f64(),
        FloatTolContext::default()
    )
    .is_err());
}

#[test]
fn d05_softmax_ln_instead_of_ln1p() {
    let fixtures = load_frozen_fixtures();
    let d05 = find_discriminator(&fixtures, "D-05");
    let green = d05.req("expected_green");
    let red = d05.req("expected_red_mutant");

    // GREEN assertions on S-07 (fail under --features mutant-d05)
    let s07 = run_sink_by_prefix("S-07");
    let expected_h = green.req("entropy_nats").as_f64();
    assert_float_tol(
        "D-05 green entropy_nats",
        "entropy_nats",
        s07.req("entropy_nats").as_f64(),
        expected_h,
        FloatTolContext::default(),
    );

    // RED mutant verification under relative comparator (NO 1e-12 absolute floor):
    // naive (1.0 + s_rest).ln() loses 1.96% relative precision on 9.8366e-21
    let s_rest = (-50.0_f64).exp();
    let naive_ln_s = (1.0_f64 + s_rest).ln();
    let naive_h = -(1.0 * (-naive_ln_s) + s_rest * (-50.0 - naive_ln_s));
    assert_float_tol(
        "D-05 red formula match",
        "entropy_nats",
        naive_h,
        red.req("entropy_nats").as_f64(),
        FloatTolContext::default(),
    );
    assert!(
        check_float_tol(
            "entropy_nats",
            naive_h,
            expected_h,
            FloatTolContext::default()
        )
        .is_err(),
        "float comparator MUST reject D-05 naive ln(1+S_rest) mutant!"
    );
}

#[test]
fn d06_subnormal_acceptance_bypass() {
    // GREEN assertions on BOTH N-16 (sink logit) AND non-overlapping N-39 (alpha=1e-310)
    // Both fail under --features mutant-d06 (which bypasses !is_subnormal() in shared validator).
    let n16_raw = r#"{"rows": [{"row_id": "sub", "logits": [1e-310, 0.0]}]}"#;
    let out16 = run_cli(&["sink", "--input", "-"], Some(n16_raw.as_bytes()));
    assert_eq!(out16.code, 2, "D-06 N-16 must exit 2, got {}", out16.code);
    assert!(out16.stdout.is_empty());
    let err16 = parse_strict_output_json(&out16.stderr);
    assert_eq!(err16.req("error_code").as_str(), "SUBNORMAL_FLOAT_REJECTED");

    let n39_raw = r#"{"d": 8, "base": 10000.0, "l_train": 2048, "l_ext": 8192, "alpha": 1e-310, "methods": ["unscaled"]}"#;
    let out39 = run_cli(&["analyze", "--input", "-"], Some(n39_raw.as_bytes()));
    assert_eq!(
        out39.code, 2,
        "D-06 N-39 (alpha=1e-310) must exit 2, got {}",
        out39.code
    );
    assert!(out39.stdout.is_empty());
    let err39 = parse_strict_output_json(&out39.stderr);
    assert_eq!(err39.req("error_code").as_str(), "SUBNORMAL_FLOAT_REJECTED");
}

#[test]
fn d07_discrete_endpoint_ood_false_positive() {
    let fixtures = load_frozen_fixtures();
    let d07 = find_discriminator(&fixtures, "D-07");
    let green = d07.req("expected_green");
    let red = d07.req("expected_red_mutant");
    let actual = run_f01();

    // GREEN assertions (fail under --features mutant-d07)
    let pi_ood = actual
        .req("methods")
        .req("linear_pi")
        .req("summary")
        .req("ood_phase_extrapolated_pairs")
        .as_u64_vec();
    let yarn_ood = actual
        .req("methods")
        .req("yarn")
        .req("summary")
        .req("ood_phase_extrapolated_pairs")
        .as_u64_vec();
    assert_eq!(
        pi_ood,
        green
            .req("linear_pi_ood_phase_extrapolated_pairs")
            .as_u64_vec()
    );
    assert_eq!(
        yarn_ood,
        green.req("yarn_ood_phase_extrapolated_pairs").as_u64_vec()
    );

    // RED mutant verification: discrete endpoint comparison falsely flags pair 3 (2.04775 > 2.047)
    let pi_pair3 = &actual.req("methods").req("linear_pi").req("pairs").as_arr()[3];
    let base_pair3 = &actual.req("base_spectrum").as_arr()[3];
    let ext_max = pi_pair3.req("ext_max_phase_rad").as_f64();
    let train_max = base_pair3.req("train_max_phase_rad").as_f64();
    assert!(
        ext_max > train_max,
        "expected discrete endpoint 2.04775 > 2.047"
    );
    assert_ne!(
        red.req("linear_pi_ood_phase_extrapolated_pairs")
            .as_u64_vec(),
        green
            .req("linear_pi_ood_phase_extrapolated_pairs")
            .as_u64_vec()
    );
}

#[test]
fn d08_ntk_d2_div_zero() {
    let ext = load_extended_fixtures();
    let note = ext
        .req("discriminator_corrections")
        .req("D-08_ntk_d2_div_zero")
        .req("corrected_red_narrative")
        .as_str();
    assert!(note.contains("NON_FINITE_OUTPUT"));

    // GREEN assertions on N-04 (fail under --features mutant-d08, which yields NON_FINITE_OUTPUT instead)
    let n04_raw =
        r#"{"d": 2, "base": 10000.0, "l_train": 2048, "l_ext": 8192, "methods": ["ntk_aware"]}"#;
    let out = run_cli(&["analyze", "--input", "-"], Some(n04_raw.as_bytes()));
    assert_eq!(out.code, 2, "D-08 N-04 must exit 2");
    assert!(out.stdout.is_empty());
    let err = parse_strict_output_json(&out.stderr);
    assert_eq!(
        err.req("error_code").as_str(),
        "NTK_REQUIRES_HEAD_DIM_AT_LEAST_4"
    );
}

#[test]
fn v02_mutant_llama3_band_swap() {
    // d=8, base=10000, L_train=2048, L_ext=8192 populates all 3 Llama-3 bands at s=4.
    // High-freq pair 0 must stay unscaled (theta=1.0), low-freq pair 3 must scale by 1/4.
    let out = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--methods",
            "llama3_smooth",
        ],
        None,
    );
    assert_eq!(out.code, 0, "llama3_smooth failed: {}", out.stderr);
    let doc = parse_strict_output_json(&out.stdout);
    let base = doc.req("base_spectrum").as_arr();
    let pairs = doc
        .req("methods")
        .req("llama3_smooth")
        .req("pairs")
        .as_arr();
    assert_eq!(pairs[0].req("llama3_band").as_str(), "high_freq_unscaled");
    assert_eq!(pairs[3].req("llama3_band").as_str(), "low_freq_scaled");
    assert_float_tol(
        "llama3 pair 0 unscaled",
        "effective_theta",
        pairs[0].req("effective_theta").as_f64(),
        base[0].req("base_theta").as_f64(),
        FloatTolContext::default(),
    );
    assert_float_tol(
        "llama3 pair 3 scaled",
        "effective_theta",
        pairs[3].req("effective_theta").as_f64(),
        base[3].req("base_theta").as_f64() / 4.0,
        FloatTolContext::default(),
    );
}

#[test]
fn v02_mutant_dyn_ntk_static_s() {
    // dynamic_ntk_alpha=2.0 != 1.0 at s=4 > 1 => alpha_dyn = 2*4 - 1 = 7 (mutant uses static s=4).
    let out = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--dynamic-ntk-alpha",
            "2.0",
            "--methods",
            "dynamic_ntk",
        ],
        None,
    );
    assert_eq!(out.code, 0, "dynamic_ntk failed: {}", out.stderr);
    let doc = parse_strict_output_json(&out.stdout);
    let m = doc.req("methods").req("dynamic_ntk");
    let expected_base = 10_000.0_f64 * 7.0_f64.powf(8.0 / 6.0);
    assert_float_tol(
        "dynamic_ntk_scaled_base",
        "ntk_scaled_base",
        m.req("dynamic_ntk_scaled_base").as_f64(),
        expected_base,
        FloatTolContext::default(),
    );
    let expected_theta3 = expected_base.powf(-6.0 / 8.0);
    assert_float_tol(
        "dynamic_ntk pair 3",
        "effective_theta",
        m.req("pairs").as_arr()[3].req("effective_theta").as_f64(),
        expected_theta3,
        FloatTolContext::default(),
    );
}

#[test]
fn v02_mutant_longrope_arithmetic_ramp() {
    // On d=8, base=10000, L_train=2048, L_ext=8192, alpha=1, beta=32:
    // pair 2 sits strictly in the mid-band (0 < gamma_2 ~ 0.072887 < 1) where geometric
    // s^(1-gamma) differs sharply from arithmetic 1 + (1-gamma)*(s-1).
    let out = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--alpha",
            "1.0",
            "--beta",
            "32.0",
            "--methods",
            "longrope",
        ],
        None,
    );
    assert_eq!(out.code, 0, "longrope failed: {}", out.stderr);
    let doc = parse_strict_output_json(&out.stdout);
    let base = doc.req("base_spectrum").as_arr();
    let pairs = doc.req("methods").req("longrope").req("pairs").as_arr();

    let r2 = base[2].req("train_rotations").as_f64();
    let gamma2 = (r2 - 1.0) / 31.0;
    assert!(gamma2 > 0.0 && gamma2 < 1.0);
    let expected_geo_factor = 4.0_f64.powf(1.0 - gamma2);
    let expected_thetas: Vec<f64> = vec![
        base[0].req("base_theta").as_f64(),
        base[1].req("base_theta").as_f64(),
        base[2].req("base_theta").as_f64() / expected_geo_factor,
        base[3].req("base_theta").as_f64() / 4.0,
    ];
    let actual_thetas: Vec<f64> = pairs
        .iter()
        .map(|p| p.req("effective_theta").as_f64())
        .collect();
    assert_float_tol(
        "longrope pair 2 geometric factor",
        "longrope_factor",
        pairs[2].req("longrope_factor").as_f64(),
        expected_geo_factor,
        FloatTolContext::default(),
    );
    for (idx, (&actual, &expected)) in actual_thetas.iter().zip(expected_thetas.iter()).enumerate()
    {
        assert_float_tol(
            &format!("longrope effective_theta[{idx}]"),
            "effective_theta",
            actual,
            expected,
            FloatTolContext::default(),
        );
    }
}

#[test]
fn v02_mutant_spectral_kernel_sin() {
    let payload = r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"lag_samples":64,"methods":["unscaled"]}"#;
    let out = run_cli(&["spectral", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(out.code, 0, "spectral failed: {}", out.stderr);
    let doc = parse_strict_output_json(&out.stdout);
    let curve = doc
        .req("spectral_methods")
        .req("unscaled")
        .req("sampled_curve")
        .as_arr();
    assert_eq!(curve[0].req("lag").as_u64(), 1);
    let expected_k1 = (1.0_f64.cos() + 0.1_f64.cos() + 0.01_f64.cos() + 0.001_f64.cos()) / 4.0;
    assert_float_tol(
        "spectral K(1) cosine kernel",
        "adj_cosine",
        curve[0].req("kernel_value").as_f64(),
        expected_k1,
        FloatTolContext {
            delta_phi: 1.0,
            ..FloatTolContext::default()
        },
    );
}
