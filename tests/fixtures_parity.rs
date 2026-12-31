mod common;

use common::{
    assert_float_tol, assert_rope_matches_fixture, assert_sink_row_matches, load_extended_fixtures,
    load_frozen_fixtures, parse_strict_output_json, repo_root, run_cli, sha256_hex, to_json_string,
    FloatTolContext, TJson, FROZEN_FIXTURES_SHA256,
};
use rope_sink_probe::config::{
    LogitRowSpec, RopeSpec, ScalingMethod, DEFAULT_DYNAMIC_NTK_ALPHA,
    DEFAULT_LLAMA3_HIGH_FREQ_FACTOR, DEFAULT_LLAMA3_LOW_FREQ_FACTOR,
};
use rope_sink_probe::rope::analyze_rope;
use rope_sink_probe::sink::analyze_sink_row;

fn find_rope_fixture<'a>(fixtures: &'a TJson, prefix: &str) -> &'a TJson {
    fixtures
        .req("rope_fixtures")
        .as_arr()
        .iter()
        .find(|f| f.req("fixture_id").as_str().starts_with(prefix))
        .unwrap_or_else(|| panic!("missing rope fixture {prefix}"))
}

fn find_sink_fixture<'a>(fixtures: &'a TJson, prefix: &str) -> &'a TJson {
    fixtures
        .req("attention_sink_fixtures")
        .req("rows")
        .as_arr()
        .iter()
        .find(|r| r.req("row_id").as_str().starts_with(prefix))
        .unwrap_or_else(|| panic!("missing sink fixture {prefix}"))
}

fn run_rope_fixture(fx: &TJson) -> TJson {
    let payload = to_json_string(fx.req("input"));
    let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(
        out.code,
        0,
        "fixture {} failed with exit {}: stderr={}",
        fx.req("fixture_id").as_str(),
        out.code,
        out.stderr
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr on exit 0, got: {}",
        out.stderr
    );
    parse_strict_output_json(&out.stdout)
}

fn run_sink_fixture_row(row: &TJson) -> TJson {
    let rid = row.req("row_id").as_str();
    let inp = row.req("input");
    let mut obj = vec![("row_id".to_string(), TJson::Str(rid.to_string()))];
    for (k, v) in inp.as_obj() {
        obj.push((k.clone(), v.clone()));
    }
    let wrapper = TJson::Obj(vec![(
        "rows".to_string(),
        TJson::Arr(vec![TJson::Obj(obj)]),
    )]);
    let payload = to_json_string(&wrapper);
    let out = run_cli(&["sink", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(
        out.code, 0,
        "sink fixture {rid} failed with exit {}: stderr={}",
        out.code, out.stderr
    );
    assert!(
        out.stderr.is_empty(),
        "expected empty stderr on exit 0, got: {}",
        out.stderr
    );
    let doc = parse_strict_output_json(&out.stdout);
    let rows = doc.req("attention_sink_rows").as_arr();
    assert_eq!(rows.len(), 1);
    rows[0].clone()
}

#[test]
fn frozen_fixtures_provenance_sha256() {
    let bytes = std::fs::read(repo_root().join("tests/fixtures.json")).expect("read fixtures.json");
    assert_eq!(
        sha256_hex(&bytes),
        FROZEN_FIXTURES_SHA256,
        "tests/fixtures.json must match pinned SHA-256 digest"
    );
}

#[test]
fn parity_base_spectrum() {
    let fixtures = load_frozen_fixtures();
    for id in ["F-01", "F-05", "F-08"] {
        let fx = find_rope_fixture(&fixtures, id);
        let actual = run_rope_fixture(fx);
        assert_rope_matches_fixture(
            id,
            fx.req("input"),
            &actual,
            fx.req("hand_derived_expectations"),
        );
        // Algebraic monotonicity: theta_0 == 1.0 > theta_1 > ... > 0
        let bs = actual.req("base_spectrum").as_arr();
        assert_eq!(bs[0].req("base_theta").as_f64(), 1.0);
        for w in bs.windows(2) {
            let t0 = w[0].req("base_theta").as_f64();
            let t1 = w[1].req("base_theta").as_f64();
            assert!(t0 > t1 && t1 > 0.0, "{id}: non-monotone base_theta");
        }
    }
}

#[test]
fn parity_unscaled_ood() {
    let fixtures = load_frozen_fixtures();
    for id in ["F-01", "F-05"] {
        let fx = find_rope_fixture(&fixtures, id);
        let actual = run_rope_fixture(fx);
        assert_rope_matches_fixture(
            id,
            fx.req("input"),
            &actual,
            fx.req("hand_derived_expectations"),
        );
        let uns = actual.req("methods").req("unscaled").req("summary");
        if id == "F-01" {
            assert_eq!(
                uns.req("unseen_base_wavelength_pairs").as_u64_vec(),
                vec![3]
            );
            assert_eq!(
                uns.req("ood_phase_extrapolated_pairs").as_u64_vec(),
                vec![3]
            );
        } else {
            assert_eq!(
                uns.req("unseen_base_wavelength_pairs").as_u64_vec(),
                vec![6, 7]
            );
            assert_eq!(
                uns.req("ood_phase_extrapolated_pairs").as_u64_vec(),
                vec![6, 7]
            );
        }
    }
}

#[test]
fn parity_linear_pi() {
    let fixtures = load_frozen_fixtures();
    for id in ["F-01", "F-02"] {
        let fx = find_rope_fixture(&fixtures, id);
        let actual = run_rope_fixture(fx);
        assert_rope_matches_fixture(
            id,
            fx.req("input"),
            &actual,
            fx.req("hand_derived_expectations"),
        );
    }
    let f02 = run_rope_fixture(find_rope_fixture(&fixtures, "F-02"));
    assert!(f02
        .req("methods")
        .req("linear_pi")
        .req("summary")
        .req("all_pairs_collapsed")
        .as_bool());
}

#[test]
fn parity_ntk_aware() {
    let fixtures = load_frozen_fixtures();
    for id in ["F-01", "F-05"] {
        let fx = find_rope_fixture(&fixtures, id);
        let actual = run_rope_fixture(fx);
        assert_rope_matches_fixture(
            id,
            fx.req("input"),
            &actual,
            fx.req("hand_derived_expectations"),
        );
    }
    let f05 = run_rope_fixture(find_rope_fixture(&fixtures, "F-05"));
    assert_eq!(
        f05.req("methods")
            .req("ntk_aware")
            .req("summary")
            .req("ood_phase_extrapolated_pairs")
            .as_u64_vec(),
        vec![6]
    );
}

#[test]
fn parity_yarn_bands() {
    let fixtures = load_frozen_fixtures();
    for id in ["F-01", "F-02", "F-05"] {
        let fx = find_rope_fixture(&fixtures, id);
        let actual = run_rope_fixture(fx);
        assert_rope_matches_fixture(
            id,
            fx.req("input"),
            &actual,
            fx.req("hand_derived_expectations"),
        );
        let ysum = actual.req("methods").req("yarn").req("summary");
        assert!(ysum
            .req("ood_phase_extrapolated_pairs")
            .as_u64_vec()
            .is_empty());
        assert!(ysum
            .req("compression_induced_collapse_pairs")
            .as_u64_vec()
            .is_empty());
    }
}

#[test]
fn parity_yarn_bad_alpha() {
    let fixtures = load_frozen_fixtures();
    let fx = find_rope_fixture(&fixtures, "F-07");
    let actual = run_rope_fixture(fx);
    assert_rope_matches_fixture(
        "F-07",
        fx.req("input"),
        &actual,
        fx.req("hand_derived_expectations"),
    );
    assert_eq!(
        actual
            .req("methods")
            .req("yarn")
            .req("summary")
            .req("ood_phase_extrapolated_pairs")
            .as_u64_vec(),
        vec![3]
    );
}

#[test]
fn parity_boundaries() {
    let fixtures = load_frozen_fixtures();
    for id in ["F-03", "F-04"] {
        let fx = find_rope_fixture(&fixtures, id);
        let actual = run_rope_fixture(fx);
        assert_rope_matches_fixture(
            id,
            fx.req("input"),
            &actual,
            fx.req("hand_derived_expectations"),
        );
    }
    // Identity invariance at s = 1.0: all 4 methods produce identical spectra
    let f04 = run_rope_fixture(find_rope_fixture(&fixtures, "F-04"));
    let base_thetas: Vec<f64> = f04
        .req("base_spectrum")
        .as_arr()
        .iter()
        .map(|p| p.req("base_theta").as_f64())
        .collect();
    for m in ["unscaled", "linear_pi", "ntk_aware", "yarn"] {
        let eff_thetas: Vec<f64> = f04
            .req("methods")
            .req(m)
            .req("pairs")
            .as_arr()
            .iter()
            .map(|p| p.req("effective_theta").as_f64())
            .collect();
        for (idx, (a, b)) in eff_thetas.iter().zip(base_thetas.iter()).enumerate() {
            assert_float_tol(
                &format!("F-04.{m}[{idx}]"),
                "effective_theta",
                *a,
                *b,
                FloatTolContext::default(),
            );
        }
    }
}

#[test]
fn parity_nyquist_stride() {
    let fixtures = load_frozen_fixtures();
    let fx = find_rope_fixture(&fixtures, "F-06");
    let actual = run_rope_fixture(fx);
    assert_rope_matches_fixture(
        "F-06",
        fx.req("input"),
        &actual,
        fx.req("hand_derived_expectations"),
    );
    assert_eq!(
        actual
            .req("methods")
            .req("unscaled")
            .req("summary")
            .req("nyquist_aliased_pairs")
            .as_u64_vec(),
        vec![0]
    );
    assert!(actual
        .req("methods")
        .req("linear_pi")
        .req("summary")
        .req("nyquist_aliased_pairs")
        .as_u64_vec()
        .is_empty());
}

#[test]
fn parity_d2_ntk_guard() {
    let fixtures = load_frozen_fixtures();
    let f08 = find_rope_fixture(&fixtures, "F-08");
    let actual = run_rope_fixture(f08);
    assert_rope_matches_fixture(
        "F-08",
        f08.req("input"),
        &actual,
        f08.req("hand_derived_expectations"),
    );
    // Negative case N-04: d=2 with ntk_aware fails with exact code
    let n04 = fixtures
        .req("negative_validation_fixtures")
        .as_arr()
        .iter()
        .find(|c| c.req("case_id").as_str().starts_with("N-04"))
        .expect("N-04");
    let payload = to_json_string(n04.req("input"));
    let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(out.code, 2);
    assert!(out.stdout.is_empty());
    let err = parse_strict_output_json(&out.stderr);
    assert_eq!(
        err.req("error_code").as_str(),
        "NTK_REQUIRES_HEAD_DIM_AT_LEAST_4"
    );
}

#[test]
fn parity_sink_canonical() {
    let fixtures = load_frozen_fixtures();
    for id in ["S-01", "S-02"] {
        let row = find_sink_fixture(&fixtures, id);
        let actual = run_sink_fixture_row(row);
        assert_sink_row_matches(id, &actual, row.req("hand_derived_expectations"));
    }
}

#[test]
fn parity_lse_stability() {
    let fixtures = load_frozen_fixtures();
    let s01 = run_sink_fixture_row(find_sink_fixture(&fixtures, "S-01"));
    for id in ["S-03", "S-04"] {
        let row = find_sink_fixture(&fixtures, id);
        let actual = run_sink_fixture_row(row);
        assert_sink_row_matches(id, &actual, row.req("hand_derived_expectations"));
        if id == "S-03" {
            // Softmax shift invariance vs S-01
            assert_float_tol(
                "S-03 vs S-01 lse shift",
                "log_sum_exp",
                actual.req("log_sum_exp").as_f64(),
                s01.req("log_sum_exp").as_f64() + 1000.0,
                FloatTolContext {
                    max_logit: 1006.0,
                    ..FloatTolContext::default()
                },
            );
            assert_float_tol(
                "S-03 vs S-01 entropy",
                "entropy_nats",
                actual.req("entropy_nats").as_f64(),
                s01.req("entropy_nats").as_f64(),
                FloatTolContext::default(),
            );
        }
    }
}

#[test]
fn parity_ln1p_and_flush() {
    let fixtures = load_frozen_fixtures();
    for id in ["S-07", "S-08"] {
        let row = find_sink_fixture(&fixtures, id);
        let actual = run_sink_fixture_row(row);
        // Float comparator has NO absolute floor on entropy_nats, so D-05 fails here
        assert_sink_row_matches(id, &actual, row.req("hand_derived_expectations"));
    }
    // Extended subnormal-flush and zero-exponent sink fixtures: S-11, S-12, S-13
    let ext = load_extended_fixtures();
    for row in ext.req("extended_sink_fixtures").as_arr() {
        let rid = row.req("row_id").as_str();
        let actual = if let Some(raw) = row.get("raw_json") {
            let out = run_cli(&["sink", "--input", "-"], Some(raw.as_str().as_bytes()));
            assert_eq!(out.code, 0, "{rid} failed: {}", out.stderr);
            assert!(out.stderr.is_empty());
            parse_strict_output_json(&out.stdout)
                .req("attention_sink_rows")
                .as_arr()[0]
                .clone()
        } else {
            run_sink_fixture_row(row)
        };
        assert_sink_row_matches(rid, &actual, row.req("expectations"));
    }
}

#[test]
fn parity_sink_variants() {
    let fixtures = load_frozen_fixtures();
    for id in ["S-05", "S-06", "S-09", "S-10"] {
        let row = find_sink_fixture(&fixtures, id);
        let actual = run_sink_fixture_row(row);
        assert_sink_row_matches(id, &actual, row.req("hand_derived_expectations"));
    }
}

#[test]
fn uniform_invariants_1_to_4096() {
    // Across uniform rows n = 1..=4096, probability conservation and
    // exact bounded entropy/support invariants hold without 1-ULP overshoot.
    for n in 1..=4096_usize {
        if n > 64 && n < 4096 && n % 17 != 0 {
            // Cover all small n=1..=64, dense stride across 65..4095, and max 4096
            // plus known overshoot sizes (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
            if !n.is_power_of_two() {
                continue;
            }
        }
        let spec = LogitRowSpec {
            row_id: format!("u_{n}"),
            logits: vec![1.0; n],
            logit_scale: 1.0,
            sink_mass_threshold: 0.5,
            sink_norm_entropy_threshold: 1.0,
        };
        let rep = analyze_sink_row(&spec).unwrap_or_else(|e| panic!("n={n} failed: {e}"));
        let p_sum: f64 = rep.probabilities.iter().sum();
        assert!(
            (p_sum - 1.0).abs() <= 1e-12,
            "n={n}: |sum(p)-1| = {}",
            (p_sum - 1.0).abs()
        );
        assert!(
            rep.entropy_nats >= 0.0 && rep.entropy_nats <= rep.max_entropy_nats,
            "n={n}: H={} > max_H={}",
            rep.entropy_nats,
            rep.max_entropy_nats
        );
        assert!(
            rep.normalized_entropy >= 0.0 && rep.normalized_entropy <= 1.0,
            "n={n}: norm_H={}",
            rep.normalized_entropy
        );
        assert!(
            rep.effective_support >= 1.0 && rep.effective_support <= n as f64,
            "n={n}: eff_support={}",
            rep.effective_support
        );
        assert!(!rep.entropy_nats.is_subnormal());
        assert!(!rep.normalized_entropy.is_subnormal());
    }
}

#[test]
fn folded_alias_rad_cap_corner_exact() {
    // At d=4096, base=1e12, s=1024, stride=1, pair 2047 has delta ~ 9.898e-16.
    // Naive fold loses ~10.3%; exact branch `if delta <= PI { delta }` preserves full precision.
    let spec = RopeSpec {
        d: 4096,
        base: 1e12,
        l_train: 65_536,
        l_ext: 67_108_864,
        alpha: 1.0,
        beta: 32.0,
        min_phase_sep: 0.08,
        position_stride: 1,
        methods: vec![ScalingMethod::LinearPi],
        llama3_low_freq_factor: DEFAULT_LLAMA3_LOW_FREQ_FACTOR,
        llama3_high_freq_factor: DEFAULT_LLAMA3_HIGH_FREQ_FACTOR,
        llama3_factor: None,
        dynamic_ntk_alpha: DEFAULT_DYNAMIC_NTK_ALPHA,
        longrope_factors: None,
    };
    let rep = analyze_rope(&spec).expect("cap-corner rope");
    let last = rep.methods[0].pairs.last().expect("pair 2047");
    assert_eq!(last.pair_index, 2047);
    assert!(last.delta_phi > 9e-16 && last.delta_phi < 1.1e-15);
    assert_eq!(
        last.folded_alias_rad, last.delta_phi,
        "folded_alias_rad must equal delta_phi exactly when delta_phi <= PI"
    );
}
