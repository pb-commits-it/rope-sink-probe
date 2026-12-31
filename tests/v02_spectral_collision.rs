mod common;

use common::{assert_float_tol, parse_strict_output_json, run_cli, FloatTolContext, TJson};
use rope_sink_probe::config::LogitRowSpec;
use rope_sink_probe::sink::{analyze_sink_row, compute_sink_spectral_metrics};
use rope_sink_probe::spectral::{
    build_lag_grid, compute_effective_spectral_rank, compute_rope_kernel,
};

#[test]
fn v02_spectral_causal_non_artifact_passes_strict() {
    // Non-colliding d=128, base=1e4, L=2048/2048 with uniform n=64 row and gain=64.0:
    // - Measured main-lobe exclusion yields collision_lag_count == 0.
    // - Causal orientation gives self key 63 K(0)=1 and key 0 K(63), so coupled_pos0_mass < 0.01
    //   and sink_induced_flag == false.
    // - Standard sink anomaly in spectral --strict checks baseline top1_sink_flag (false here),
    //   so spectral --strict exits 0 cleanly!
    let zeros = vec!["0.0"; 64].join(",");
    let payload = format!(
        r#"{{"d":128,"base":10000.0,"l_train":2048,"l_ext":2048,"rope_kernel_gain":64.0,"methods":["unscaled","linear_pi","ntk_aware","yarn","llama3_smooth","dynamic_ntk","longrope"],"rows":[{{"row_id":"uniform_64","logits":[{zeros}]}}]}}"#
    );
    let out = run_cli(
        &["spectral", "--input", "-", "--strict"],
        Some(payload.as_bytes()),
    );
    assert_eq!(
        out.code, 0,
        "non-colliding uniform gain-64 config must pass spectral --strict: {}",
        out.stderr
    );
    assert!(out.stderr.is_empty());

    let doc = parse_strict_output_json(&out.stdout);
    assert_eq!(
        doc.req("schema_version").as_str(),
        "rope-sink-probe-spectral-v1"
    );
    assert!(!doc.req("strict_anomalies_detected").as_bool());

    for mname in [
        "unscaled",
        "linear_pi",
        "ntk_aware",
        "yarn",
        "llama3_smooth",
        "dynamic_ntk",
        "longrope",
    ] {
        let m = doc.req("spectral_methods").req(mname);
        assert_eq!(
            m.req("collision_lag_count").as_u64(),
            0,
            "{mname} must report 0 collisions under measured main-lobe exclusion"
        );
        let row = &m.req("coupled_sink_rows").as_arr()[0];
        assert_eq!(row.req("query_position").as_u64(), 63);
        assert!(!row.req("sink_induced_flag").as_bool());
        assert!(
            row.req("coupled_pos0_mass").as_f64() < 0.01,
            "{mname}: coupled_pos0_mass={} must be < 0.01",
            row.req("coupled_pos0_mass").as_f64()
        );
    }

    // Explicit mainlobe_radius override (4) still inspects lags >= 4 and counts main-lobe lags.
    let override_payload = r#"{"d":128,"base":10000.0,"l_train":2048,"l_ext":2048,"mainlobe_radius":4,"methods":["unscaled"]}"#;
    let override_out = run_cli(
        &["spectral", "--input", "-", "--strict"],
        Some(override_payload.as_bytes()),
    );
    assert_eq!(override_out.code, 1);
    let override_doc = parse_strict_output_json(&override_out.stdout);
    let u = override_doc.req("spectral_methods").req("unscaled");
    assert_eq!(u.req("effective_mainlobe_radius").as_u64(), 4);
    assert!(u.req("collision_lag_count").as_u64() > 0);
}

#[test]
fn v02_spectral_genuine_wrap_aliasing_induces_sink_and_collision() {
    // d=2, base=10000, L_train=2048, L_ext=8192, uniform n=8 row, query_position=44, gain=64.0:
    // cos(44) = 0.9998433... causes genuine long-range wrap aliasing onto key 0.
    let payload = r#"{"d":2,"base":10000.0,"l_train":2048,"l_ext":8192,"query_position":44,"rope_kernel_gain":64.0,"methods":["unscaled"],"rows":[{"row_id":"wrap_q44","logits":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]}]}"#;
    let out = run_cli(
        &["spectral", "--input", "-", "--strict"],
        Some(payload.as_bytes()),
    );
    assert_eq!(
        out.code, 1,
        "genuine wrap aliasing must trigger spectral --strict exit 1"
    );
    assert!(!out.stderr.is_empty());

    let doc = parse_strict_output_json(&out.stdout);
    assert!(doc.req("strict_anomalies_detected").as_bool());
    let u = doc.req("spectral_methods").req("unscaled");
    assert!(
        u.req("collision_lag_count").as_u64() > 0,
        "d=2 wrap case must report positional collisions"
    );
    let k44 = compute_rope_kernel(&[1.0], 44).expect("K(44)");
    assert!(k44 > 0.999, "expected K(44) > 0.999, got {k44}");

    let row = &u.req("coupled_sink_rows").as_arr()[0];
    assert_eq!(row.req("query_position").as_u64(), 44);
    assert!(
        row.req("coupled_pos0_mass").as_f64() > 0.94,
        "expected coupled_pos0_mass > 0.94, got {}",
        row.req("coupled_pos0_mass").as_f64()
    );
    assert!(row.req("sink_induced_flag").as_bool());
    assert_eq!(u.req("sink_induced_rows").as_u64(), 1);
}

#[test]
fn v02_spectral_baseline_sink_strict_and_zero_gain_and_null_ratio() {
    // Baseline sink row triggers spectral --strict even with gain=0 and zero collisions.
    let payload_base_sink = r#"{"d":128,"base":10000.0,"l_train":2048,"l_ext":2048,"rope_kernel_gain":0.0,"methods":["unscaled"],"rows":[{"row_id":"base_sink","logits":[10.0,0.0,0.0,0.0]}]}"#;
    let out = run_cli(
        &["spectral", "--input", "-", "--strict"],
        Some(payload_base_sink.as_bytes()),
    );
    assert_eq!(
        out.code, 1,
        "baseline top1_sink_flag must fail spectral --strict"
    );
    let doc = parse_strict_output_json(&out.stdout);
    let row = &doc
        .req("spectral_methods")
        .req("unscaled")
        .req("coupled_sink_rows")
        .as_arr()[0];
    assert_eq!(row.req("delta_pos0_mass").as_f64(), 0.0);
    assert!(!row.req("sink_induced_flag").as_bool());
    assert!(row.req("baseline_top1_sink_flag").as_bool());

    // Extreme row where baseline_pos0_mass flushes to 0.0 emits sink_amplification_ratio: null.
    let payload_flush = r#"{"d":128,"base":10000.0,"l_train":2048,"l_ext":2048,"rope_kernel_gain":1.0,"methods":["unscaled"],"rows":[{"row_id":"flush_pos0","logits":[-1000.0,1000.0]}]}"#;
    let out_flush = run_cli(
        &["spectral", "--input", "-"],
        Some(payload_flush.as_bytes()),
    );
    assert_eq!(out_flush.code, 0, "flush case failed: {}", out_flush.stderr);
    let doc_flush = parse_strict_output_json(&out_flush.stdout);
    let flush_row = &doc_flush
        .req("spectral_methods")
        .req("unscaled")
        .req("coupled_sink_rows")
        .as_arr()[0];
    assert_eq!(flush_row.req("baseline_pos0_mass").as_f64(), 0.0);
    assert_eq!(flush_row.req("sink_amplification_ratio"), &TJson::Null);

    // Table format succeeds cleanly.
    let out_tbl = run_cli(
        &["spectral", "--input", "-", "--format", "table"],
        Some(payload_flush.as_bytes()),
    );
    assert_eq!(out_tbl.code, 0);
    assert!(out_tbl.stdout.contains("spec_rank"));
}

#[test]
fn v02_spectral_analytical_identities_and_cancellation_free_rank() {
    // d=2 exact kernel identity K(lag) == cos(lag * theta_0).
    let theta = 0.25_f64;
    for lag in [1_u64, 5, 44, 1024] {
        let k = compute_rope_kernel(&[theta], lag).expect("d=2 kernel");
        assert_float_tol(
            "d=2 K(lag)",
            "adj_cosine",
            k,
            (lag as f64 * theta).cos(),
            FloatTolContext {
                delta_phi: lag as f64 * theta,
                ..FloatTolContext::default()
            },
        );
    }

    // Cancellation-free spectral rank at x = 1e-6 via 2 * sin^2(x/2):
    // For thetas = [1e-6, 2e-6], w_0 ~ 0.5e-12, w_1 ~ 2.0e-12 => p = [0.2, 0.8] => R_eff = 1/(0.04 + 0.64) = 25/17.
    let rank_small = compute_effective_spectral_rank(&[1e-6, 2e-6], 1).expect("small-x rank");
    let expected_small = {
        let s0 = (0.5e-6_f64).sin();
        let s1 = (1.0e-6_f64).sin();
        let w0 = 2.0 * s0 * s0;
        let w1 = 2.0 * s1 * s1;
        let ws = w0 + w1;
        1.0 / ((w0 / ws).powi(2) + (w1 / ws).powi(2))
    };
    assert!(
        (rank_small - expected_small).abs() < 1e-14,
        "cancellation-free rank drifted: got={rank_small:.17e} expected={expected_small:.17e}"
    );
    assert!((rank_small - (25.0 / 17.0)).abs() < 1e-11);

    // Zero weights yield exact 0.0 spectral rank.
    let rank_zero = compute_effective_spectral_rank(&[0.0, 0.0], 1).expect("zero rank");
    assert_eq!(rank_zero, 0.0);

    // HHI and Renyi-2 bounds hold strictly across all uniform row lengths n=1..=256.
    for n in 1..=256_usize {
        let spec = LogitRowSpec {
            row_id: format!("u{n}"),
            logits: vec![0.0; n],
            logit_scale: 1.0,
            sink_mass_threshold: 0.5,
            sink_norm_entropy_threshold: 0.5,
        };
        let row = analyze_sink_row(&spec).expect("uniform sink row");
        let scaled = vec![0.0; n];
        let m = compute_sink_spectral_metrics(&row, &scaled).expect("spectral metrics");
        assert!(
            m.hhi_concentration >= 1.0 / (n as f64) && m.hhi_concentration <= 1.0,
            "n={n}: hhi={} out of [1/n, 1]",
            m.hhi_concentration
        );
        assert!(
            m.renyi2_entropy_nats >= 0.0 && m.renyi2_entropy_nats <= row.entropy_nats + 1e-12,
            "n={n}: renyi2={} > entropy={}",
            m.renyi2_entropy_nats,
            row.entropy_nats
        );
        assert_eq!(m.top1_top2_logit_gap, 0.0);
    }

    // Integer-only lag grid structural properties.
    let grid = build_lag_grid(8192, 131_072, 256);
    assert!(!grid.is_empty() && grid.len() <= 256);
    assert_eq!(*grid.first().unwrap(), 1);
    assert_eq!(*grid.last().unwrap(), 131_071);
    assert!(grid.contains(&8191));
    assert!(grid.contains(&8192));
    for w in grid.windows(2) {
        assert!(w[0] < w[1], "lag grid must be strictly ascending");
    }
}

#[test]
fn v02_spectral_validation_bounds() {
    let invalid_payloads = [
        (
            "lag_samples too small",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"lag_samples":15}"#,
        ),
        (
            "lag_samples too large",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"lag_samples":2049}"#,
        ),
        (
            "mainlobe_radius zero",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"mainlobe_radius":0}"#,
        ),
        (
            "mainlobe_radius > 64",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"mainlobe_radius":65}"#,
        ),
        (
            "collision_threshold 0.0",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"collision_threshold":0.0}"#,
        ),
        (
            "collision_threshold 1.0",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"collision_threshold":1.0}"#,
        ),
        (
            "rope_kernel_gain negative",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"rope_kernel_gain":-1.0}"#,
        ),
        (
            "rope_kernel_gain > 64",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"rope_kernel_gain":64.5}"#,
        ),
        (
            "query_position >= l_ext",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"query_position":8192}"#,
        ),
        (
            "query_position < max_row_len - 1",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"query_position":2,"rows":[{"row_id":"r4","logits":[0.0,0.0,0.0,0.0]}]}"#,
        ),
        (
            "omitted query_position with max_row_len > l_ext",
            r#"{"d":8,"base":10000.0,"l_train":2,"l_ext":4,"rows":[{"row_id":"r5","logits":[0.0,0.0,0.0,0.0,0.0]}]}"#,
        ),
    ];

    for (label, payload) in invalid_payloads {
        let out = run_cli(&["spectral", "--input", "-"], Some(payload.as_bytes()));
        assert_eq!(out.code, 2, "{label}: expected exit 2, got {}", out.code);
        assert!(out.stdout.is_empty(), "{label}: stdout must be empty");
        let err = parse_strict_output_json(&out.stderr);
        assert_eq!(
            err.req("error_code").as_str(),
            "INVALID_SPECTRAL_PARAMS",
            "{label}: unexpected error_code"
        );
    }
}
