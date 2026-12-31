mod common;

use common::{assert_float_tol, parse_strict_output_json, run_cli, FloatTolContext};
use rope_sink_probe::config::{
    RopeSpec, ScalingMethod, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_DYNAMIC_NTK_ALPHA,
    DEFAULT_LLAMA3_HIGH_FREQ_FACTOR, DEFAULT_LLAMA3_LOW_FREQ_FACTOR, DEFAULT_MIN_PHASE_SEP,
    DEFAULT_POSITION_STRIDE,
};
use rope_sink_probe::rope::analyze_rope;

fn ulp_distance(a: f64, b: f64) -> u64 {
    assert!(a.is_finite() && b.is_finite());
    let ua = a.to_bits();
    let ub = b.to_bits();
    ua.abs_diff(ub)
}

#[test]
fn v02_new_schedules_and_compare_cli_succeed() {
    let rope_out = run_cli(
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
            "llama3_smooth,dynamic_ntk,longrope",
        ],
        None,
    );
    assert_eq!(
        rope_out.code, 0,
        "rope with new schedules failed: {}",
        rope_out.stderr
    );
    assert!(rope_out.stderr.is_empty());
    let doc = parse_strict_output_json(&rope_out.stdout);
    assert_eq!(
        doc.req("schema_version").as_str(),
        "rope-sink-probe-report-v1"
    );
    let cfg = doc.req("config");
    assert!(cfg.get("llama3_low_freq_factor").is_some());
    assert!(cfg.get("llama3_high_freq_factor").is_some());
    assert!(cfg.get("dynamic_ntk_alpha").is_some());
    assert!(doc.req("methods").get("llama3_smooth").is_some());
    assert!(doc.req("methods").get("dynamic_ntk").is_some());
    assert!(doc.req("methods").get("longrope").is_some());

    let cmp_out = run_cli(
        &[
            "compare",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
        ],
        None,
    );
    assert_eq!(cmp_out.code, 0, "compare CLI failed: {}", cmp_out.stderr);
    assert!(cmp_out.stderr.is_empty());
    let cmp_doc = parse_strict_output_json(&cmp_out.stdout);
    assert_eq!(
        cmp_doc.req("schema_version").as_str(),
        "rope-sink-probe-compare-v1"
    );
    assert_eq!(cmp_doc.req("mode").as_str(), "compare");
    assert_eq!(cmp_doc.req("reference_method").as_str(), "unscaled");
    assert_eq!(cmp_doc.req("ranked_methods").as_arr().len(), 7);
    assert_eq!(cmp_doc.req("pairwise_deltas").as_arr().len(), 7);
    assert!(!cmp_doc.req("pareto_frontier_methods").as_arr().is_empty());
}

#[test]
fn v02_identity_at_unit_extension_factor() {
    for d in [8_u32, 64, 128] {
        let spec = RopeSpec {
            d,
            base: 10_000.0,
            l_train: 4096,
            l_ext: 4096,
            alpha: DEFAULT_ALPHA,
            beta: DEFAULT_BETA,
            min_phase_sep: DEFAULT_MIN_PHASE_SEP,
            position_stride: DEFAULT_POSITION_STRIDE,
            methods: ScalingMethod::all_v02(),
            llama3_low_freq_factor: DEFAULT_LLAMA3_LOW_FREQ_FACTOR,
            llama3_high_freq_factor: DEFAULT_LLAMA3_HIGH_FREQ_FACTOR,
            llama3_factor: None,
            dynamic_ntk_alpha: DEFAULT_DYNAMIC_NTK_ALPHA,
            longrope_factors: None,
        };
        let rep = analyze_rope(&spec).expect("unit extension report");
        for m in &rep.methods {
            for (bp, mp) in rep.base_spectrum.iter().zip(m.pairs.iter()) {
                match m.method {
                    ScalingMethod::Unscaled
                    | ScalingMethod::LinearPi
                    | ScalingMethod::NtkAware
                    | ScalingMethod::DynamicNtk
                    | ScalingMethod::LongRope
                    | ScalingMethod::Llama3Smooth => {
                        assert_eq!(
                            mp.effective_theta.to_bits(),
                            bp.base_theta.to_bits(),
                            "expected bit-exact identity at s=1.0 for {} d={d} pair={}",
                            m.method.as_str(),
                            bp.pair_index
                        );
                    }
                    ScalingMethod::Yarn => {
                        assert!(
                            ulp_distance(mp.effective_theta, bp.base_theta) <= 1,
                            "expected <=1 ULP for yarn at s=1.0 d={d} pair={}",
                            bp.pair_index
                        );
                    }
                }
            }
        }
    }

    // Explicit LongRoPE factors and explicit llama3_factor > 1.0 rescale intentionally at s=1.0.
    let explicit = RopeSpec {
        d: 8,
        base: 10_000.0,
        l_train: 2048,
        l_ext: 2048,
        alpha: DEFAULT_ALPHA,
        beta: DEFAULT_BETA,
        min_phase_sep: DEFAULT_MIN_PHASE_SEP,
        position_stride: DEFAULT_POSITION_STRIDE,
        methods: vec![ScalingMethod::Llama3Smooth, ScalingMethod::LongRope],
        llama3_low_freq_factor: DEFAULT_LLAMA3_LOW_FREQ_FACTOR,
        llama3_high_freq_factor: DEFAULT_LLAMA3_HIGH_FREQ_FACTOR,
        llama3_factor: Some(8.0),
        dynamic_ntk_alpha: DEFAULT_DYNAMIC_NTK_ALPHA,
        longrope_factors: Some(vec![2.0, 2.0, 2.0, 2.0]),
    };
    let rep = analyze_rope(&explicit).expect("explicit scaling at s=1.0");
    let llama3 = &rep.methods[0];
    assert!(llama3.pairs[3].effective_theta < rep.base_spectrum[3].base_theta);
    let longrope = &rep.methods[1];
    for (bp, mp) in rep.base_spectrum.iter().zip(longrope.pairs.iter()) {
        assert_float_tol(
            "explicit longrope at s=1",
            "effective_theta",
            mp.effective_theta,
            bp.base_theta / 2.0,
            FloatTolContext::default(),
        );
    }
}

#[test]
fn v02_dynamic_ntk_alpha_one_matches_ntk_aware_bit_exact() {
    let spec = RopeSpec {
        d: 64,
        base: 500_000.0,
        l_train: 8192,
        l_ext: 65_536,
        alpha: DEFAULT_ALPHA,
        beta: DEFAULT_BETA,
        min_phase_sep: DEFAULT_MIN_PHASE_SEP,
        position_stride: DEFAULT_POSITION_STRIDE,
        methods: vec![ScalingMethod::NtkAware, ScalingMethod::DynamicNtk],
        llama3_low_freq_factor: DEFAULT_LLAMA3_LOW_FREQ_FACTOR,
        llama3_high_freq_factor: DEFAULT_LLAMA3_HIGH_FREQ_FACTOR,
        llama3_factor: None,
        dynamic_ntk_alpha: 1.0,
        longrope_factors: None,
    };
    let rep = analyze_rope(&spec).expect("ntk vs dynamic_ntk");
    let ntk = &rep.methods[0];
    let dyn_ntk = &rep.methods[1];
    assert_eq!(
        ntk.ntk_scaled_base.expect("ntk_scaled_base").to_bits(),
        dyn_ntk
            .dynamic_ntk_scaled_base
            .expect("dynamic_ntk_scaled_base")
            .to_bits()
    );
    for (p_ntk, p_dyn) in ntk.pairs.iter().zip(dyn_ntk.pairs.iter()) {
        assert_eq!(
            p_ntk.effective_theta.to_bits(),
            p_dyn.effective_theta.to_bits(),
            "dynamic_ntk(alpha=1.0) must match ntk_aware bit-exact on pair {}",
            p_ntk.pair_index
        );
    }
}

#[test]
fn v02_llama3_smooth_bands_and_explicit_factor() {
    let out = run_cli(
        &[
            "rope",
            "--d",
            "128",
            "--base",
            "500000",
            "--l-train",
            "8192",
            "--l-ext",
            "131072",
            "--llama3-factor",
            "8.0",
            "--methods",
            "llama3_smooth",
        ],
        None,
    );
    assert_eq!(out.code, 0, "llama3_smooth failed: {}", out.stderr);
    let doc = parse_strict_output_json(&out.stdout);
    assert_float_tol(
        "config llama3_factor",
        "llama3_factor",
        doc.req("config").req("llama3_factor").as_f64(),
        8.0,
        FloatTolContext::default(),
    );
    let m = doc.req("methods").req("llama3_smooth");
    assert_float_tol(
        "method llama3_factor",
        "llama3_factor",
        m.req("llama3_factor").as_f64(),
        8.0,
        FloatTolContext::default(),
    );
    let pairs = m.req("pairs").as_arr();
    let high_count = pairs
        .iter()
        .filter(|p| p.req("llama3_band").as_str() == "high_freq_unscaled")
        .count();
    let mid_count = pairs
        .iter()
        .filter(|p| p.req("llama3_band").as_str() == "mid_freq_smooth")
        .count();
    let low_count = pairs
        .iter()
        .filter(|p| p.req("llama3_band").as_str() == "low_freq_scaled")
        .count();
    assert!(high_count > 0 && mid_count > 0 && low_count > 0);
    assert_eq!(high_count + mid_count + low_count, 64);

    // Low-frequency pair uses explicit factor 8.0 (not s = 16.0).
    let last = pairs.last().expect("pair 63");
    assert_eq!(last.req("llama3_band").as_str(), "low_freq_scaled");
    assert_float_tol(
        "low band compression",
        "compression_ratio",
        last.req("compression_ratio").as_f64(),
        8.0,
        FloatTolContext::default(),
    );
}

#[test]
fn v02_longrope_mscale_and_factors() {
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
            "longrope",
            "--longrope-factors",
            "1.0,1.5,2.5,4.0",
        ],
        None,
    );
    assert_eq!(out.code, 0, "longrope explicit failed: {}", out.stderr);
    let doc = parse_strict_output_json(&out.stdout);
    let m = doc.req("methods").req("longrope");
    let expected_ms = (1.0 + (4.0_f64).ln() / (2048.0_f64).ln()).sqrt();
    assert_float_tol(
        "longrope_mscale",
        "longrope_mscale",
        m.req("longrope_mscale").as_f64(),
        expected_ms,
        FloatTolContext::default(),
    );
    assert_float_tol(
        "longrope_mscale_sq",
        "longrope_mscale_sq",
        m.req("longrope_mscale_sq").as_f64(),
        expected_ms * expected_ms,
        FloatTolContext::default(),
    );
    let factors: Vec<f64> = m
        .req("pairs")
        .as_arr()
        .iter()
        .map(|p| p.req("longrope_factor").as_f64())
        .collect();
    assert_eq!(factors, vec![1.0, 1.5, 2.5, 4.0]);
}

#[test]
fn v02_compare_json_flag_parity_table_and_d2_defaults() {
    let json_payload = r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"llama3_factor":4.0,"dynamic_ntk_alpha":2.0}"#;
    let out_json = run_cli(
        &["compare", "--input", "-", "--format", "json"],
        Some(json_payload.as_bytes()),
    );
    let out_flag = run_cli(
        &[
            "compare",
            "--d",
            "8",
            "--base",
            "10000.0",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--llama3-factor",
            "4.0",
            "--dynamic-ntk-alpha",
            "2.0",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(out_json.code, 0, "json compare failed: {}", out_json.stderr);
    assert_eq!(out_flag.code, 0, "flag compare failed: {}", out_flag.stderr);
    assert_eq!(
        out_json.stdout, out_flag.stdout,
        "compare JSON and flag modes must be byte-identical"
    );

    // Table width widens cleanly for llama3_smooth (len 13).
    let out_tbl = run_cli(
        &[
            "compare",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--format",
            "table",
        ],
        None,
    );
    assert_eq!(out_tbl.code, 0);
    assert!(out_tbl.stdout.contains("llama3_smooth "));

    // Default compare on d=2 excludes NTK methods (5 schedules).
    let out_d2 = run_cli(
        &[
            "compare",
            "--d",
            "2",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
        ],
        None,
    );
    assert_eq!(
        out_d2.code, 0,
        "compare d=2 default failed: {}",
        out_d2.stderr
    );
    let doc_d2 = parse_strict_output_json(&out_d2.stdout);
    assert_eq!(doc_d2.req("ranked_methods").as_arr().len(), 5);

    // Explicit --methods all on d=2 fails with NTK_REQUIRES_HEAD_DIM_AT_LEAST_4.
    let out_d2_all = run_cli(
        &[
            "compare",
            "--d",
            "2",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--methods",
            "all",
        ],
        None,
    );
    assert_eq!(out_d2_all.code, 2);
    assert_eq!(
        parse_strict_output_json(&out_d2_all.stderr)
            .req("error_code")
            .as_str(),
        "NTK_REQUIRES_HEAD_DIM_AT_LEAST_4"
    );

    // Strict mode on clean vs anomalous compare configs.
    let strict_clean = run_cli(
        &[
            "compare",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "2048",
            "--strict",
        ],
        None,
    );
    assert_eq!(strict_clean.code, 0);

    let strict_anom = run_cli(
        &[
            "compare",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--strict",
        ],
        None,
    );
    assert_eq!(strict_anom.code, 1);
}

#[test]
fn v02_schedule_validation_errors_and_conditional_config_echo() {
    let cases: &[(&str, &[&str], &str)] = &[
        (
            "llama3 low == high",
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
                "unscaled",
                "--llama3-low-freq-factor",
                "4.0",
                "--llama3-high-freq-factor",
                "4.0",
            ],
            "INVALID_LLAMA3_BOUNDS",
        ),
        (
            "llama3 factor out of range",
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
                "unscaled",
                "--llama3-factor",
                "0.5",
            ],
            "INVALID_LLAMA3_BOUNDS",
        ),
        (
            "dynamic_ntk_alpha out of range",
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
                "unscaled",
                "--dynamic-ntk-alpha",
                "17.0",
            ],
            "INVALID_DYNAMIC_NTK_ALPHA",
        ),
        (
            "longrope wrong length",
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
                "unscaled",
                "--longrope-factors",
                "1.0,2.0",
            ],
            "INVALID_LONGROPE_FACTORS",
        ),
        (
            "longrope element < 1.0",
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
                "--longrope-factors",
                "0.5,1.0,1.0,1.0",
            ],
            "INVALID_LONGROPE_FACTORS",
        ),
        (
            "dynamic_ntk d=2",
            &[
                "rope",
                "--d",
                "2",
                "--base",
                "10000",
                "--l-train",
                "2048",
                "--l-ext",
                "8192",
                "--methods",
                "dynamic_ntk",
            ],
            "NTK_REQUIRES_HEAD_DIM_AT_LEAST_4",
        ),
        (
            "compare mixing --input and --d",
            &["compare", "--input", "-", "--d", "8"],
            "INVALID_CLI_ARGS",
        ),
    ];

    for (label, args, expected_code) in cases {
        let out = run_cli(args, None);
        assert_eq!(out.code, 2, "{label}: expected exit 2, got {}", out.code);
        assert!(out.stdout.is_empty(), "{label}: stdout must be empty");
        let err = parse_strict_output_json(&out.stderr);
        assert_eq!(
            err.req("error_code").as_str(),
            *expected_code,
            "{label}: unexpected error_code"
        );
    }

    // Conditional config echo: v0.1 methods omit all new config keys.
    let v01_out = run_cli(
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
        ],
        None,
    );
    assert_eq!(v01_out.code, 0);
    let cfg = parse_strict_output_json(&v01_out.stdout)
        .req("config")
        .clone();
    assert!(cfg.get("llama3_low_freq_factor").is_none());
    assert!(cfg.get("llama3_high_freq_factor").is_none());
    assert!(cfg.get("llama3_factor").is_none());
    assert!(cfg.get("dynamic_ntk_alpha").is_none());
    assert!(cfg.get("longrope_factors").is_none());
}
