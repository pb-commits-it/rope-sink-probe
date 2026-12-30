mod common;

use common::{
    assert_float_tol, parse_fixture_json, parse_strict_output_json, repo_root, run_cli,
    to_json_string, FloatTolContext, TJson,
};
use std::io::Write;
use std::process::{Command, Stdio};

fn build_rope_grid() -> Vec<TJson> {
    let mut cases = Vec::new();
    let dims = [4_i64, 8, 16, 64, 128, 256];
    let bases = [10_000.0_f64, 500_000.0, 1_000_000.0];
    let scales = [1_i64, 2, 4, 8, 32];

    // 40+ deterministic grid configs covering varied d, base, s, alpha/beta, stride, min_phase_sep
    for (di, &d) in dims.iter().enumerate() {
        for (bi, &base) in bases.iter().enumerate() {
            for (si, &s) in scales.iter().enumerate() {
                // Select deterministic spread (~45 configs total)
                if (di + bi + si) % 2 != 0 && !(d == 8 && bi == 0) {
                    continue;
                }
                let l_train = if (di + si) % 2 == 0 { 2048 } else { 4096 };
                let l_ext = l_train * s;
                let (alpha, beta) = match (di + bi) % 3 {
                    0 => (1.0, 32.0),
                    1 => (0.5, 16.0),
                    _ => (2.0, 64.0),
                };
                let stride = match (bi + si) % 4 {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    _ => 8,
                };
                let min_phase_sep = match (di + si) % 3 {
                    0 => 0.08,
                    1 => 0.25,
                    _ => 0.01,
                };
                cases.push(TJson::Obj(vec![
                    ("d".into(), TJson::Int(d)),
                    ("base".into(), TJson::Float(base)),
                    ("l_train".into(), TJson::Int(l_train)),
                    ("l_ext".into(), TJson::Int(l_ext)),
                    ("alpha".into(), TJson::Float(alpha)),
                    ("beta".into(), TJson::Float(beta)),
                    ("min_phase_sep".into(), TJson::Float(min_phase_sep)),
                    ("position_stride".into(), TJson::Int(stride)),
                    (
                        "methods".into(),
                        TJson::Arr(vec![
                            TJson::Str("unscaled".into()),
                            TJson::Str("linear_pi".into()),
                            TJson::Str("ntk_aware".into()),
                            TJson::Str("yarn".into()),
                        ]),
                    ),
                ]));
            }
        }
    }

    // d = 2 non-NTK valid config
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(2)),
        ("base".into(), TJson::Float(10_000.0)),
        ("l_train".into(), TJson::Int(2048)),
        ("l_ext".into(), TJson::Int(8192)),
        ("alpha".into(), TJson::Float(1.0)),
        ("beta".into(), TJson::Float(32.0)),
        ("min_phase_sep".into(), TJson::Float(0.3)),
        ("position_stride".into(), TJson::Int(1)),
        (
            "methods".into(),
            TJson::Arr(vec![
                TJson::Str("unscaled".into()),
                TJson::Str("linear_pi".into()),
                TJson::Str("yarn".into()),
            ]),
        ),
    ]));

    // Exact guard-band tie (base=1e4, d=8, s=1, stride=8, floor=0.08)
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(8)),
        ("base".into(), TJson::Float(10_000.0)),
        ("l_train".into(), TJson::Int(2048)),
        ("l_ext".into(), TJson::Int(2048)),
        ("alpha".into(), TJson::Float(1.0)),
        ("beta".into(), TJson::Float(32.0)),
        ("min_phase_sep".into(), TJson::Float(0.08)),
        ("position_stride".into(), TJson::Int(8)),
        (
            "methods".into(),
            TJson::Arr(vec![
                TJson::Str("unscaled".into()),
                TJson::Str("linear_pi".into()),
                TJson::Str("ntk_aware".into()),
                TJson::Str("yarn".into()),
            ]),
        ),
    ]));

    // d=8 with >=2 unseen pairs (base=1e6, L_train=2048) demonstrating NTK intermediate OOD
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(8)),
        ("base".into(), TJson::Float(1_000_000.0)),
        ("l_train".into(), TJson::Int(2048)),
        ("l_ext".into(), TJson::Int(8192)),
        ("alpha".into(), TJson::Float(1.0)),
        ("beta".into(), TJson::Float(32.0)),
        ("min_phase_sep".into(), TJson::Float(0.08)),
        ("position_stride".into(), TJson::Int(1)),
        (
            "methods".into(),
            TJson::Arr(vec![
                TJson::Str("unscaled".into()),
                TJson::Str("linear_pi".into()),
                TJson::Str("ntk_aware".into()),
                TJson::Str("yarn".into()),
            ]),
        ),
    ]));

    // Upper cap-corner config: d=4096, base=1e12, L_train=2^16, L_ext=2^26, stride=64
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(4096)),
        ("base".into(), TJson::Float(1e12)),
        ("l_train".into(), TJson::Int(65_536)),
        ("l_ext".into(), TJson::Int(67_108_864)),
        ("alpha".into(), TJson::Float(1.0)),
        ("beta".into(), TJson::Float(32.0)),
        ("min_phase_sep".into(), TJson::Float(0.08)),
        ("position_stride".into(), TJson::Int(64)),
        (
            "methods".into(),
            TJson::Arr(vec![
                TJson::Str("unscaled".into()),
                TJson::Str("linear_pi".into()),
                TJson::Str("ntk_aware".into()),
                TJson::Str("yarn".into()),
            ]),
        ),
    ]));

    cases
}

fn build_sink_grid() -> Vec<TJson> {
    let specs: Vec<(&str, Vec<f64>, f64, f64, f64)> = vec![
        (
            "g01_pos0_sink",
            vec![6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1.0,
            0.5,
            0.5,
        ),
        ("g02_uniform_8", vec![1.0; 8], 1.0, 0.5, 0.5),
        ("g03_uniform_13", vec![-3.25; 13], 1.0, 0.5, 0.5),
        (
            "g04_shift_pos1000",
            vec![1006.0, 1000.0, 1000.0, 1000.0],
            1.0,
            0.5,
            0.5,
        ),
        (
            "g05_shift_neg1000",
            vec![-1000.0, -1006.0, -1006.0, -1006.0],
            1.0,
            0.5,
            0.5,
        ),
        ("g06_high_gap_50", vec![50.0, 0.0], 1.0, 0.5, 0.5),
        ("g07_subnormal_exp_710", vec![710.0, 0.0], 1.0, 0.5, 0.5),
        ("g08_single", vec![42.0], 1.0, 0.5, 0.5),
        (
            "g09_subnormal_lse_cancel",
            vec![-2.5e-308, -708.39],
            1.0,
            0.5,
            0.5,
        ),
        (
            "g10_scaled_logit_subnormal",
            vec![1e-303, 0.0],
            1e-6,
            0.5,
            0.5,
        ),
        // Large binary64-rounded scaled logits
        (
            "g11_large_scaled_logits",
            vec![1e6, 999_999.999],
            907.53,
            0.5,
            0.5,
        ),
        (
            "g12_max_spread",
            vec![1e6, -1e6, 0.0, 1e6 - 2.0],
            1000.0,
            0.5,
            0.5,
        ),
        ("g13_min_scale", vec![1e6, 0.0, -1e6], 1e-6, 0.5, 0.5),
        (
            "g14_tied_mid",
            vec![-1.0, 7.5, 7.5, 7.5, -2.0],
            1.0,
            0.5,
            0.5,
        ),
        (
            "g15_neg_lse_cancel",
            vec![-std::f64::consts::LN_2, -std::f64::consts::LN_2],
            1.0,
            0.5,
            0.5,
        ),
        (
            "g16_bimodal",
            vec![10.0, 10.0, -10.0, -10.0, -10.0, -10.0],
            1.25,
            0.4,
            0.6,
        ),
        (
            "g17_ramp_16",
            (0..16).map(|k| (k as f64) * 0.75 - 5.0).collect(),
            1.5,
            0.5,
            0.5,
        ),
        (
            "g18_near_gap_35",
            vec![35.0, 0.0, -5.0, -10.0],
            1.0,
            0.5,
            0.5,
        ),
        (
            "g19_yarn_mscale",
            vec![4.0, 0.0, 0.0, 0.0],
            1.2964769927807063,
            0.5,
            0.5,
        ),
        (
            "g20_non_pos0",
            vec![-5.0, -5.0, -5.0, 8.0, -5.0],
            1.0,
            0.5,
            0.5,
        ),
    ];

    specs
        .into_iter()
        .map(|(id, logits, scale, mt, et)| {
            TJson::Obj(vec![
                ("row_id".into(), TJson::Str(id.into())),
                (
                    "logits".into(),
                    TJson::Arr(logits.into_iter().map(TJson::Float).collect()),
                ),
                ("logit_scale".into(), TJson::Float(scale)),
                ("sink_mass_threshold".into(), TJson::Float(mt)),
                ("sink_norm_entropy_threshold".into(), TJson::Float(et)),
            ])
        })
        .collect()
}

fn invoke_python_oracle(rope_cases: &[TJson], sink_cases: &[TJson]) -> TJson {
    let script = repo_root().join("tools/reference_oracle.py");
    let batch = TJson::Obj(vec![
        ("rope_cases".into(), TJson::Arr(rope_cases.to_vec())),
        ("sink_cases".into(), TJson::Arr(sink_cases.to_vec())),
    ]);
    let batch_str = to_json_string(&batch);

    // Spawn python3 directly via Command with fixed arguments and NO shell.
    let mut child = Command::new("python3")
        .arg(&script)
        .arg("--batch")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3 tools/reference_oracle.py");
    {
        let mut stdin = child.stdin.take().expect("oracle stdin");
        stdin
            .write_all(batch_str.as_bytes())
            .expect("write oracle batch");
    }
    let out = child.wait_with_output().expect("wait oracle");
    assert!(
        out.status.success(),
        "oracle failed ({:?}): {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("oracle stdout utf8");
    parse_fixture_json(&stdout)
}

#[test]
fn differential_oracle_grid_and_cap_corner() {
    let rope_cases = build_rope_grid();
    let sink_cases = build_sink_grid();
    assert!(
        rope_cases.len() >= 40,
        "expected >=40 differential rope configs, got {}",
        rope_cases.len()
    );

    let oracle = invoke_python_oracle(&rope_cases, &sink_cases);
    let oracle_ropes = oracle.req("rope_results").as_arr();
    let oracle_sinks = oracle.req("sink_results").as_arr();
    assert_eq!(oracle_ropes.len(), rope_cases.len());
    assert_eq!(oracle_sinks.len(), sink_cases.len());

    let mut total_discrete = 0_usize;
    let mut guarded_discrete = 0_usize;

    for (ci, (spec, expected)) in rope_cases.iter().zip(oracle_ropes.iter()).enumerate() {
        let payload = to_json_string(spec);
        let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
        assert_eq!(
            out.code, 0,
            "rope grid case {ci} failed (exit {}): {}",
            out.code, out.stderr
        );
        let actual = parse_strict_output_json(&out.stdout);

        let alpha = spec.req("alpha").as_f64();
        let beta = spec.req("beta").as_f64();
        let label = format!("rope_grid[{ci}](d={})", spec.req("d").as_u64());

        let a_bs = actual.req("base_spectrum").as_arr();
        let e_bs = expected.req("base_spectrum").as_arr();
        assert_eq!(a_bs.len(), e_bs.len(), "{label}.base len");
        let mut r_trains = Vec::with_capacity(e_bs.len());
        let mut base_unseen_guarded = Vec::with_capacity(e_bs.len());

        for (ap, ep) in a_bs.iter().zip(e_bs.iter()) {
            let idx = ep.req("pair_index").as_u64();
            r_trains.push(ep.req("train_rotations").as_f64());
            let ug = ep.req("guarded").req("unseen_base_wavelength").as_bool();
            base_unseen_guarded.push(ug);
            total_discrete += 1;
            if ug {
                guarded_discrete += 1;
            } else {
                assert_eq!(
                    ap.req("unseen_base_wavelength").as_bool(),
                    ep.req("unseen_base_wavelength").as_bool(),
                    "{label}.base[{idx}].unseen_base_wavelength"
                );
            }
            for k in [
                "base_theta",
                "base_lambda",
                "train_rotations",
                "train_max_phase_rad",
            ] {
                assert_float_tol(
                    &format!("{label}.base[{idx}]"),
                    k,
                    ap.req(k).as_f64(),
                    ep.req(k).as_f64(),
                    FloatTolContext::default(),
                );
            }
        }

        let a_methods = actual.req("methods");
        let e_methods = expected.req("methods");
        for (mname, em) in e_methods.as_obj() {
            let am = a_methods.req(mname);
            let mlabel = format!("{label}.{mname}");
            for extra in [
                "extension_factor",
                "ntk_scaled_base",
                "yarn_mscale",
                "yarn_mscale_sq",
            ] {
                if let Some(ev) = em.get(extra) {
                    assert_float_tol(
                        &mlabel,
                        extra,
                        am.req(extra).as_f64(),
                        ev.as_f64(),
                        FloatTolContext::default(),
                    );
                }
            }
            let apairs = am.req("pairs").as_arr();
            let epairs = em.req("pairs").as_arr();
            assert_eq!(apairs.len(), epairs.len(), "{mlabel}.pairs len");

            let mut any_ood_g = false;
            let mut any_nyq_g = false;
            let mut any_below_g = false;
            let mut any_col_g = false;

            for (ap, ep) in apairs.iter().zip(epairs.iter()) {
                let idx = ep.req("pair_index").as_u64() as usize;
                let plabel = format!("{mlabel}.pairs[{idx}]");
                let g = ep.req("guarded");

                let ctx = FloatTolContext {
                    delta_phi: ep.req("delta_phi").as_f64(),
                    r_train: r_trains[idx],
                    alpha,
                    beta,
                    max_logit: 0.0,
                };
                for fk in [
                    "effective_theta",
                    "effective_lambda",
                    "ext_rotations",
                    "delta_phi",
                    "folded_alias_rad",
                    "adj_cosine",
                    "compression_ratio",
                    "phase_excursion_ratio",
                    "ext_max_phase_rad",
                ] {
                    assert_float_tol(&plabel, fk, ap.req(fk).as_f64(), ep.req(fk).as_f64(), ctx);
                }
                if let Some(eg) = ep.get("yarn_gamma") {
                    assert_float_tol(
                        &plabel,
                        "yarn_gamma",
                        ap.req("yarn_gamma").as_f64(),
                        eg.as_f64(),
                        ctx,
                    );
                }

                // Discrete predicates with relative guard band
                total_discrete += 1;
                if g.req("ext_full_wraps").as_bool() {
                    guarded_discrete += 1;
                } else {
                    assert_eq!(
                        ap.req("ext_full_wraps").as_u64(),
                        ep.req("ext_full_wraps").as_u64(),
                        "{plabel}.ext_full_wraps"
                    );
                }
                for (bk, track) in [
                    ("ood_phase_extrapolated", &mut any_ood_g),
                    ("nyquist_aliased", &mut any_nyq_g),
                    ("below_min_phase_sep", &mut any_below_g),
                    ("compression_induced_collapse", &mut any_col_g),
                ] {
                    total_discrete += 1;
                    if g.req(bk).as_bool() {
                        guarded_discrete += 1;
                        *track = true;
                    } else {
                        assert_eq!(ap.req(bk).as_bool(), ep.req(bk).as_bool(), "{plabel}.{bk}");
                    }
                }
                total_discrete += 1;
                if g.req("inherently_sub_threshold").as_bool() {
                    guarded_discrete += 1;
                } else {
                    assert_eq!(
                        ap.req("inherently_sub_threshold").as_bool(),
                        ep.req("inherently_sub_threshold").as_bool(),
                        "{plabel}.inherently_sub_threshold"
                    );
                }
                if let Some(eb) = ep.get("yarn_band") {
                    total_discrete += 1;
                    if g.req("yarn_band").as_bool() {
                        guarded_discrete += 1;
                    } else {
                        assert_eq!(
                            ap.req("yarn_band").as_str(),
                            eb.as_str(),
                            "{plabel}.yarn_band"
                        );
                    }
                }
            }

            let asum = am.req("summary");
            let esum = em.req("summary");
            if !base_unseen_guarded.iter().any(|&b| b) {
                assert_eq!(
                    asum.req("unseen_base_wavelength_pairs").as_u64_vec(),
                    esum.req("unseen_base_wavelength_pairs").as_u64_vec(),
                    "{mlabel}.summary.unseen"
                );
                assert_float_tol(
                    &format!("{mlabel}.summary"),
                    "max_ood_phase_excursion_ratio",
                    asum.req("max_ood_phase_excursion_ratio").as_f64(),
                    esum.req("max_ood_phase_excursion_ratio").as_f64(),
                    FloatTolContext::default(),
                );
            }
            if !any_ood_g {
                assert_eq!(
                    asum.req("ood_phase_extrapolated_pairs").as_u64_vec(),
                    esum.req("ood_phase_extrapolated_pairs").as_u64_vec(),
                    "{mlabel}.summary.ood"
                );
            }
            if !any_nyq_g {
                assert_eq!(
                    asum.req("nyquist_aliased_pairs").as_u64_vec(),
                    esum.req("nyquist_aliased_pairs").as_u64_vec(),
                    "{mlabel}.summary.nyquist"
                );
            }
            if !any_below_g {
                assert_eq!(
                    asum.req("below_min_phase_sep_pairs").as_u64_vec(),
                    esum.req("below_min_phase_sep_pairs").as_u64_vec(),
                    "{mlabel}.summary.below"
                );
                assert_eq!(
                    asum.req("all_pairs_collapsed").as_bool(),
                    esum.req("all_pairs_collapsed").as_bool(),
                    "{mlabel}.summary.all_pairs_collapsed"
                );
            }
            if !any_col_g {
                assert_eq!(
                    asum.req("compression_induced_collapse_pairs").as_u64_vec(),
                    esum.req("compression_induced_collapse_pairs").as_u64_vec(),
                    "{mlabel}.summary.collapse"
                );
            }
            for fk in ["max_delta_phi", "min_delta_phi", "max_compression_ratio"] {
                assert_float_tol(
                    &format!("{mlabel}.summary"),
                    fk,
                    asum.req(fk).as_f64(),
                    esum.req(fk).as_f64(),
                    FloatTolContext::default(),
                );
            }
        }
    }

    // Differential sink grid via single CLI invocation
    let sink_payload = to_json_string(&TJson::Obj(vec![(
        "rows".into(),
        TJson::Arr(sink_cases.clone()),
    )]));
    let sink_out = run_cli(&["sink", "--input", "-"], Some(sink_payload.as_bytes()));
    assert_eq!(sink_out.code, 0, "sink grid failed: {}", sink_out.stderr);
    let sink_doc = parse_strict_output_json(&sink_out.stdout);
    let actual_sinks = sink_doc.req("attention_sink_rows").as_arr();
    assert_eq!(actual_sinks.len(), oracle_sinks.len());

    for (actual, expected) in actual_sinks.iter().zip(oracle_sinks.iter()) {
        let rid = actual.req("row_id").as_str();
        let g = expected.req("guarded");
        let ctx = FloatTolContext {
            max_logit: expected.req("max_logit").as_f64(),
            ..FloatTolContext::default()
        };

        assert_eq!(
            actual.req("row_len").as_u64(),
            expected.req("row_len").as_u64(),
            "{rid}.row_len"
        );
        total_discrete += 1;
        if g.req("top1_index").as_bool() {
            guarded_discrete += 1;
        } else {
            assert_eq!(
                actual.req("top1_index").as_u64(),
                expected.req("top1_index").as_u64(),
                "{rid}.top1_index"
            );
        }
        for bk in ["top1_sink_flag", "pos0_sink_flag"] {
            total_discrete += 1;
            if g.req(bk).as_bool() {
                guarded_discrete += 1;
            } else {
                assert_eq!(
                    actual.req(bk).as_bool(),
                    expected.req(bk).as_bool(),
                    "{rid}.{bk}"
                );
            }
        }
        let ap = actual.req("probabilities").as_f64_vec();
        let ep = expected.req("probabilities").as_f64_vec();
        assert_eq!(ap.len(), ep.len(), "{rid}.probabilities len");
        let p_sum: f64 = ap.iter().sum();
        assert!((p_sum - 1.0).abs() <= 1e-12, "{rid}: sum(p)={p_sum}");
        for (i, (a, e)) in ap.iter().zip(ep.iter()).enumerate() {
            assert_float_tol(&format!("{rid}.p[{i}]"), "probabilities", *a, *e, ctx);
        }
        for fk in [
            "max_logit",
            "s_rest",
            "log_sum_exp",
            "top1_mass",
            "tail_mass",
            "pos0_mass",
            "entropy_nats",
            "max_entropy_nats",
            "normalized_entropy",
            "effective_support",
        ] {
            assert_float_tol(
                rid,
                fk,
                actual.req(fk).as_f64(),
                expected.req(fk).as_f64(),
                ctx,
            );
        }
        // Exact entropy and support bounds
        let h = actual.req("entropy_nats").as_f64();
        let max_h = actual.req("max_entropy_nats").as_f64();
        let norm_h = actual.req("normalized_entropy").as_f64();
        let eff = actual.req("effective_support").as_f64();
        let n = actual.req("row_len").as_u64() as f64;
        assert!(h >= 0.0 && h <= max_h, "{rid}: H={h} > max_H={max_h}");
        assert!((0.0..=1.0).contains(&norm_h), "{rid}: norm_H={norm_h}");
        assert!(eff >= 1.0 && eff <= n, "{rid}: eff={eff} n={n}");
    }

    assert!(
        total_discrete > 50_000,
        "expected >50k discrete checks including cap corner"
    );
    assert!(
        guarded_discrete * 20 < total_discrete,
        "too many guarded discrete predicates: {guarded_discrete}/{total_discrete}"
    );
}
