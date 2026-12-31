mod common;

use common::{
    assert_float_tol, parse_fixture_json, parse_strict_output_json, repo_root, run_cli, run_cli_os,
    to_json_string, FloatTolContext, TJson,
};
use std::ffi::OsString;
use std::io::Write;
use std::os::unix::ffi::OsStringExt;
use std::process::{Command, Stdio};

const F64_EPS: f64 = f64::EPSILON;

fn assert_kernel_float_tol(label: &str, actual: f64, expected: f64, pair_count: usize) {
    assert!(actual.is_finite() && !actual.is_subnormal());
    assert!(!(actual == 0.0 && actual.is_sign_negative()));
    let floor = 8.0 * (pair_count as f64) * F64_EPS;
    let tol = (1e-12 * expected.abs()).max(floor);
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.17e} expected={expected:.17e} diff={diff:.3e} tol={tol:.3e}"
    );
}

fn assert_coupled_float_tol(label: &str, actual: f64, expected: f64, pair_count: usize, gain: f64) {
    assert!(actual.is_finite() && !actual.is_subnormal());
    assert!(!(actual == 0.0 && actual.is_sign_negative()));
    let floor = 16.0 * (pair_count as f64) * F64_EPS * (1.0 + gain);
    let tol = (1e-12 * expected.abs()).max(floor);
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.17e} expected={expected:.17e} diff={diff:.3e} tol={tol:.3e}"
    );
}

fn invoke_oracle_v02(rope_cases: &[TJson], spectral_cases: &[TJson]) -> TJson {
    let script = repo_root().join("tools/reference_oracle.py");
    let batch = TJson::Obj(vec![
        ("rope_cases".into(), TJson::Arr(rope_cases.to_vec())),
        ("sink_cases".into(), TJson::Arr(vec![])),
        ("spectral_cases".into(), TJson::Arr(spectral_cases.to_vec())),
    ]);
    let batch_str = to_json_string(&batch);

    let mut child = Command::new("python3")
        .arg("-I")
        .arg("-B")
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
        "v0.2 oracle failed ({:?}): {}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("oracle stdout utf8");
    parse_fixture_json(&stdout)
}

#[test]
fn v02_fixtures_json_binary_parity() {
    let raw = std::fs::read_to_string(repo_root().join("tests/v02_fixtures.json"))
        .expect("read tests/v02_fixtures.json");
    let doc = parse_fixture_json(&raw);

    for fx in doc.req("rope_v02_fixtures").as_arr() {
        let fid = fx.req("fixture_id").as_str();
        let inp = fx.req("input");
        let exp = fx.req("expected");
        let payload = to_json_string(inp);
        let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
        assert_eq!(out.code, 0, "{fid} failed: {}", out.stderr);
        let actual = parse_strict_output_json(&out.stdout);

        let alpha = inp.get("alpha").map_or(1.0, TJson::as_f64);
        let beta = inp.get("beta").map_or(32.0, TJson::as_f64);
        let l3_lo = inp.get("llama3_low_freq_factor").map_or(1.0, TJson::as_f64);
        let l3_hi = inp
            .get("llama3_high_freq_factor")
            .map_or(4.0, TJson::as_f64);
        let base_bs = actual.req("base_spectrum").as_arr();

        for (mname, em) in exp.req("methods").as_obj() {
            let am = actual.req("methods").req(mname);
            for fk in [
                "extension_factor",
                "ntk_scaled_base",
                "yarn_mscale",
                "yarn_mscale_sq",
                "llama3_factor",
                "dynamic_ntk_alpha",
                "dynamic_ntk_scaled_base",
                "longrope_mscale",
                "longrope_mscale_sq",
            ] {
                if let Some(ev) = em.get(fk) {
                    assert_float_tol(
                        &format!("{fid}.{mname}"),
                        fk,
                        am.req(fk).as_f64(),
                        ev.as_f64(),
                        FloatTolContext::default(),
                    );
                }
            }
            let apairs = am.req("pairs").as_arr();
            for ep in em.req("pairs").as_arr() {
                let idx = ep.req("pair_index").as_u64() as usize;
                let ap = &apairs[idx];
                let r_tr = base_bs[idx].req("train_rotations").as_f64();
                let ctx_yarn = FloatTolContext {
                    delta_phi: ep.req("delta_phi").as_f64(),
                    r_train: r_tr,
                    alpha,
                    beta,
                    max_logit: 0.0,
                };
                let ctx_l3 = FloatTolContext {
                    delta_phi: ep.req("delta_phi").as_f64(),
                    r_train: r_tr,
                    alpha: l3_lo,
                    beta: l3_hi,
                    max_logit: 0.0,
                };
                for fk in [
                    "effective_theta",
                    "effective_lambda",
                    "delta_phi",
                    "compression_ratio",
                    "phase_excursion_ratio",
                    "longrope_factor",
                ] {
                    if let Some(ev) = ep.get(fk) {
                        assert_float_tol(
                            &format!("{fid}.{mname}[{idx}]"),
                            fk,
                            ap.req(fk).as_f64(),
                            ev.as_f64(),
                            ctx_yarn,
                        );
                    }
                }
                if let Some(ev) = ep.get("yarn_gamma") {
                    assert_float_tol(
                        &format!("{fid}.{mname}[{idx}]"),
                        "yarn_gamma",
                        ap.req("yarn_gamma").as_f64(),
                        ev.as_f64(),
                        ctx_yarn,
                    );
                }
                if let Some(ev) = ep.get("llama3_smooth_factor") {
                    assert_float_tol(
                        &format!("{fid}.{mname}[{idx}]"),
                        "yarn_gamma",
                        ap.req("llama3_smooth_factor").as_f64(),
                        ev.as_f64(),
                        ctx_l3,
                    );
                }
                for bk in ["yarn_band", "llama3_band"] {
                    if let Some(eb) = ep.get(bk) {
                        assert_eq!(
                            ap.req(bk).as_str(),
                            eb.as_str(),
                            "{fid}.{mname}[{idx}].{bk}"
                        );
                    }
                }
            }
        }
    }

    for sfx in doc.req("spectral_v02_fixtures").as_arr() {
        let fid = sfx.req("fixture_id").as_str();
        let inp = sfx.req("input");
        let exp = sfx.req("expected");
        let payload = to_json_string(inp);
        let out = run_cli(&["spectral", "--input", "-"], Some(payload.as_bytes()));
        assert_eq!(out.code, 0, "{fid} spectral failed: {}", out.stderr);
        let actual = parse_strict_output_json(&out.stdout);
        let pair_count = (inp.req("d").as_u64() / 2) as usize;
        let gain = inp.get("rope_kernel_gain").map_or(1.0, TJson::as_f64);

        for (mname, em) in exp.req("spectral_methods").as_obj() {
            let am = actual.req("spectral_methods").req(mname);
            for dk in [
                "lag_count",
                "effective_mainlobe_radius",
                "collision_lag_count",
                "sink_induced_rows",
            ] {
                assert_eq!(
                    am.req(dk).as_u64(),
                    em.req(dk).as_u64(),
                    "{fid}.{mname}.{dk}"
                );
            }
            for fk in [
                "mean_sq_kernel_energy",
                "peak_sidelobe_abs",
                "high_freq_band_energy",
                "mid_freq_band_energy",
                "low_freq_band_energy",
            ] {
                assert_kernel_float_tol(
                    &format!("{fid}.{mname}.{fk}"),
                    am.req(fk).as_f64(),
                    em.req(fk).as_f64(),
                    pair_count,
                );
            }
            assert_float_tol(
                &format!("{fid}.{mname}"),
                "effective_spectral_rank",
                am.req("effective_spectral_rank").as_f64(),
                em.req("effective_spectral_rank").as_f64(),
                FloatTolContext::default(),
            );
            for (ar, er) in am
                .req("coupled_sink_rows")
                .as_arr()
                .iter()
                .zip(em.req("coupled_sink_rows").as_arr().iter())
            {
                assert_eq!(ar.req("row_id").as_str(), er.req("row_id").as_str());
                assert_eq!(
                    ar.req("sink_induced_flag").as_bool(),
                    er.req("sink_induced_flag").as_bool()
                );
                assert_eq!(
                    matches!(ar.req("sink_amplification_ratio"), TJson::Null),
                    matches!(er.req("sink_amplification_ratio"), TJson::Null),
                );
                for fk in [
                    "baseline_pos0_mass",
                    "coupled_pos0_mass",
                    "delta_pos0_mass",
                    "baseline_entropy_nats",
                    "coupled_entropy_nats",
                    "delta_entropy_nats",
                ] {
                    assert_coupled_float_tol(
                        &format!("{fid}.{mname}.{fk}"),
                        ar.req(fk).as_f64(),
                        er.req(fk).as_f64(),
                        pair_count,
                        gain,
                    );
                }
            }
        }
    }
}

fn build_v02_rope_grid() -> Vec<TJson> {
    let mut cases = Vec::new();
    let dims = [4_i64, 8, 16, 64, 128];
    let bases = [10_000.0_f64, 500_000.0, 1_000_000.0];
    let scales = [1_i64, 2, 4, 16];
    let all7 = TJson::Arr(vec![
        TJson::Str("unscaled".into()),
        TJson::Str("linear_pi".into()),
        TJson::Str("ntk_aware".into()),
        TJson::Str("yarn".into()),
        TJson::Str("llama3_smooth".into()),
        TJson::Str("dynamic_ntk".into()),
        TJson::Str("longrope".into()),
    ]);

    for (di, &d) in dims.iter().enumerate() {
        for (bi, &base) in bases.iter().enumerate() {
            for (si, &s) in scales.iter().enumerate() {
                if (di + bi + si) % 5 == 4 {
                    continue;
                }
                let l_train = if (di + si) % 2 == 0 { 2048 } else { 8192 };
                let l_ext = l_train * s;
                let dyn_alpha = match (di + bi) % 3 {
                    0 => 1.0,
                    1 => 2.0,
                    _ => 4.5,
                };
                let stride = if (bi + si) % 2 == 0 { 1 } else { 4 };
                let mut obj = vec![
                    ("d".into(), TJson::Int(d)),
                    ("base".into(), TJson::Float(base)),
                    ("l_train".into(), TJson::Int(l_train)),
                    ("l_ext".into(), TJson::Int(l_ext)),
                    ("alpha".into(), TJson::Float(1.0)),
                    ("beta".into(), TJson::Float(32.0)),
                    ("min_phase_sep".into(), TJson::Float(0.08)),
                    ("position_stride".into(), TJson::Int(stride)),
                    ("dynamic_ntk_alpha".into(), TJson::Float(dyn_alpha)),
                    ("methods".into(), all7.clone()),
                ];
                if bi == 1 && s >= 4 {
                    obj.push(("llama3_factor".into(), TJson::Float(8.0)));
                }
                cases.push(TJson::Obj(obj));
            }
        }
    }

    // Near-unity base corner
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(8)),
        ("base".into(), TJson::Float(1.000_000_001)),
        ("l_train".into(), TJson::Int(2048)),
        ("l_ext".into(), TJson::Int(8192)),
        ("methods".into(), all7.clone()),
    ]));

    // Explicit LongRoPE factors
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(8)),
        ("base".into(), TJson::Float(10_000.0)),
        ("l_train".into(), TJson::Int(2048)),
        ("l_ext".into(), TJson::Int(8192)),
        (
            "longrope_factors".into(),
            TJson::Arr(vec![
                TJson::Float(1.0),
                TJson::Float(1.75),
                TJson::Float(3.25),
                TJson::Float(8.0),
            ]),
        ),
        (
            "methods".into(),
            TJson::Arr(vec![TJson::Str("longrope".into())]),
        ),
    ]));

    // Upper cap corner across all 7 schedules: d=4096, base=1e12, L_train=65536, L_ext=67108864, stride=64, dynamic_ntk_alpha=16.0
    cases.push(TJson::Obj(vec![
        ("d".into(), TJson::Int(4096)),
        ("base".into(), TJson::Float(1e12)),
        ("l_train".into(), TJson::Int(65_536)),
        ("l_ext".into(), TJson::Int(67_108_864)),
        ("position_stride".into(), TJson::Int(64)),
        ("dynamic_ntk_alpha".into(), TJson::Float(16.0)),
        ("methods".into(), all7),
    ]));

    cases
}

fn build_v02_spectral_specs() -> Vec<(TJson, bool)> {
    // 15 full-grid configs (each <= 10,000 trig evals) + 1 d=4096 subsampled cap corner (34,816 trig evals) = 16 configs
    let mut specs: Vec<(TJson, bool)> = Vec::new();
    let row_u8 = TJson::Obj(vec![
        ("row_id".into(), TJson::Str("u8".into())),
        ("logits".into(), TJson::Arr(vec![TJson::Float(0.0); 8])),
    ]);
    let row_sink = TJson::Obj(vec![
        ("row_id".into(), TJson::Str("s8".into())),
        (
            "logits".into(),
            TJson::Arr(vec![
                TJson::Float(8.0),
                TJson::Float(0.0),
                TJson::Float(0.0),
                TJson::Float(0.0),
                TJson::Float(0.0),
                TJson::Float(0.0),
                TJson::Float(0.0),
                TJson::Float(0.0),
            ]),
        ),
    ]);

    type SpectralCombo<'a> = (i64, f64, i64, i64, i64, f64, &'a [&'a str], Option<i64>);
    let combos: &[SpectralCombo<'_>] = &[
        (
            2,
            10_000.0,
            2048,
            8192,
            64,
            64.0,
            &["unscaled", "linear_pi"],
            Some(44),
        ),
        (
            2,
            10_000.0,
            2048,
            8192,
            64,
            0.0,
            &["yarn", "llama3_smooth"],
            None,
        ),
        (
            8,
            10_000.0,
            2048,
            8192,
            64,
            4.0,
            &["unscaled", "linear_pi", "ntk_aware", "yarn"],
            None,
        ),
        (
            8,
            10_000.0,
            2048,
            8192,
            64,
            4.0,
            &["llama3_smooth", "dynamic_ntk", "longrope"],
            None,
        ),
        (
            8,
            1.000_000_001,
            2048,
            8192,
            32,
            2.0,
            &["unscaled", "yarn"],
            None,
        ),
        (
            16,
            10_000.0,
            2048,
            16384,
            64,
            8.0,
            &["unscaled", "ntk_aware", "yarn"],
            None,
        ),
        (
            16,
            500_000.0,
            8192,
            65536,
            64,
            8.0,
            &["llama3_smooth", "dynamic_ntk", "longrope"],
            None,
        ),
        (
            32,
            10_000.0,
            2048,
            8192,
            64,
            1.0,
            &["unscaled", "yarn"],
            None,
        ),
        (
            32,
            500_000.0,
            8192,
            131072,
            64,
            2.0,
            &["llama3_smooth", "longrope"],
            None,
        ),
        (
            64,
            10_000.0,
            2048,
            8192,
            64,
            1.0,
            &["unscaled", "ntk_aware"],
            None,
        ),
        (
            64,
            500_000.0,
            8192,
            131072,
            64,
            1.0,
            &["yarn", "dynamic_ntk"],
            None,
        ),
        (128, 10_000.0, 2048, 2048, 64, 64.0, &["unscaled"], None),
        (
            128,
            500_000.0,
            8192,
            131072,
            64,
            1.0,
            &["llama3_smooth"],
            None,
        ),
        (128, 10_000.0, 4096, 16384, 64, 2.0, &["longrope"], None),
        (
            16,
            10_000.0,
            2048,
            8192,
            32,
            16.0,
            &["linear_pi", "yarn"],
            Some(100),
        ),
    ];

    for &(d, base, lt, le, ls, gain, methods, qpos) in combos {
        let mut obj = vec![
            ("d".into(), TJson::Int(d)),
            ("base".into(), TJson::Float(base)),
            ("l_train".into(), TJson::Int(lt)),
            ("l_ext".into(), TJson::Int(le)),
            ("lag_samples".into(), TJson::Int(ls)),
            ("rope_kernel_gain".into(), TJson::Float(gain)),
            (
                "methods".into(),
                TJson::Arr(methods.iter().map(|m| TJson::Str((*m).into())).collect()),
            ),
            (
                "rows".into(),
                TJson::Arr(vec![row_u8.clone(), row_sink.clone()]),
            ),
        ];
        if let Some(q) = qpos {
            obj.push(("query_position".into(), TJson::Int(q)));
        }
        specs.push((TJson::Obj(obj), false));
    }

    // 16th config: d=4096 spectral corner (pure Rust checks full 7 methods x 2048 lags,
    // oracle cross-checks 1 method 'yarn' on 16 deterministic subsample lags -> 34,816 trig evals <= 50,000).
    let cap = TJson::Obj(vec![
        ("d".into(), TJson::Int(4096)),
        ("base".into(), TJson::Float(1e12)),
        ("l_train".into(), TJson::Int(65_536)),
        ("l_ext".into(), TJson::Int(67_108_864)),
        ("lag_samples".into(), TJson::Int(2048)),
        ("position_stride".into(), TJson::Int(64)),
        (
            "methods".into(),
            TJson::Arr(vec![
                TJson::Str("unscaled".into()),
                TJson::Str("linear_pi".into()),
                TJson::Str("ntk_aware".into()),
                TJson::Str("yarn".into()),
                TJson::Str("llama3_smooth".into()),
                TJson::Str("dynamic_ntk".into()),
                TJson::Str("longrope".into()),
            ]),
        ),
    ]);
    specs.push((cap, true));

    specs
}

#[test]
fn v02_differential_oracle_50_rope_and_16_spectral_configs() {
    let rope_cases = build_v02_rope_grid();
    assert!(
        rope_cases.len() >= 50,
        "expected >= 50 v0.2 rope configs, got {}",
        rope_cases.len()
    );

    let spectral_specs = build_v02_spectral_specs();
    assert_eq!(spectral_specs.len(), 16);

    // Run Rust spectral CLI first so we pass the Rust-emitted binary64 effective_theta to the oracle
    // (after independently verifying theta_eff against exact 400-digit eval_rope!).
    let mut rust_spectral_outputs = Vec::with_capacity(spectral_specs.len());
    let mut oracle_spectral_cases = Vec::with_capacity(spectral_specs.len());

    for (idx, (spec, is_cap_subsample)) in spectral_specs.iter().enumerate() {
        let payload = to_json_string(spec);
        let out = run_cli(&["spectral", "--input", "-"], Some(payload.as_bytes()));
        assert_eq!(
            out.code, 0,
            "spectral grid case {idx} failed: {}",
            out.stderr
        );
        let actual = parse_strict_output_json(&out.stdout);

        if *is_cap_subsample {
            // Pure-Rust full-grid structural & bounds verification across all 7 methods x 2048 lag budget.
            let cap_grid_len = actual.req("lag_grid").as_arr().len();
            assert!(
                cap_grid_len > 1900 && cap_grid_len <= 2048,
                "expected 1900 < cap_grid_len <= 2048, got {cap_grid_len}"
            );
            for (mname, sm) in actual.req("spectral_methods").as_obj() {
                let e = sm.req("mean_sq_kernel_energy").as_f64();
                let r = sm.req("effective_spectral_rank").as_f64();
                assert!((0.0..=1.0).contains(&e), "cap {mname} energy={e}");
                assert!(
                    r == 0.0 || (1.0..=2048.0).contains(&r),
                    "cap {mname} rank={r}"
                );
            }

            // Build deterministic <= 16-lag subsample for 1 method ('yarn') so trig evals = 16*2048 + 2048 = 34,816 <= 50,000.
            let yarn_thetas: Vec<TJson> = actual
                .req("methods")
                .req("yarn")
                .req("pairs")
                .as_arr()
                .iter()
                .map(|p| TJson::Float(p.req("effective_theta").as_f64()))
                .collect();
            let grid: Vec<u64> = actual.req("lag_grid").as_u64_vec();
            let peak_lag = match actual
                .req("spectral_methods")
                .req("yarn")
                .req("peak_sidelobe_lag")
            {
                TJson::Int(n) => Some(*n as u64),
                _ => None,
            };
            let mut sub_lags = vec![
                1_u64, grid[10], grid[63], grid[200], grid[500], grid[1000], 65_535, 65_536,
                grid[1500], grid[1800], 67_108_863,
            ];
            if let Some(pl) = peak_lag {
                sub_lags.push(pl);
            }
            sub_lags.sort_unstable();
            sub_lags.dedup();
            sub_lags.truncate(16);

            let mut sub_spec_entries = spec.as_obj().to_vec();
            for (k, v) in &mut sub_spec_entries {
                if k == "methods" {
                    *v = TJson::Arr(vec![TJson::Str("yarn".into())]);
                }
            }
            oracle_spectral_cases.push(TJson::Obj(vec![
                ("spec".into(), TJson::Obj(sub_spec_entries)),
                (
                    "rust_thetas_by_method".into(),
                    TJson::Obj(vec![("yarn".into(), TJson::Arr(yarn_thetas))]),
                ),
                (
                    "subsample_lags".into(),
                    TJson::Arr(sub_lags.into_iter().map(|x| TJson::Int(x as i64)).collect()),
                ),
            ]));
        } else {
            let mut theta_entries = Vec::new();
            for (mname, mobj) in actual.req("methods").as_obj() {
                let ths: Vec<TJson> = mobj
                    .req("pairs")
                    .as_arr()
                    .iter()
                    .map(|p| TJson::Float(p.req("effective_theta").as_f64()))
                    .collect();
                theta_entries.push((mname.clone(), TJson::Arr(ths)));
            }
            oracle_spectral_cases.push(TJson::Obj(vec![
                ("spec".into(), spec.clone()),
                ("rust_thetas_by_method".into(), TJson::Obj(theta_entries)),
            ]));
        }
        rust_spectral_outputs.push(actual);
    }

    let oracle = invoke_oracle_v02(&rope_cases, &oracle_spectral_cases);
    let oracle_ropes = oracle.req("rope_results").as_arr();
    let oracle_spectrals = oracle.req("spectral_results").as_arr();
    assert_eq!(oracle_ropes.len(), rope_cases.len());
    assert_eq!(oracle_spectrals.len(), spectral_specs.len());

    // 1. Verify all 50+ RoPE configs against exact 400-digit oracle
    for (ci, (spec, expected)) in rope_cases.iter().zip(oracle_ropes.iter()).enumerate() {
        let payload = to_json_string(spec);
        let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
        assert_eq!(out.code, 0, "v02 rope case {ci} failed: {}", out.stderr);
        let actual = parse_strict_output_json(&out.stdout);
        let alpha = spec.get("alpha").map_or(1.0, TJson::as_f64);
        let beta = spec.get("beta").map_or(32.0, TJson::as_f64);
        let l3_lo = spec
            .get("llama3_low_freq_factor")
            .map_or(1.0, TJson::as_f64);
        let l3_hi = spec
            .get("llama3_high_freq_factor")
            .map_or(4.0, TJson::as_f64);

        let e_bs = expected.req("base_spectrum").as_arr();
        let r_trains: Vec<f64> = e_bs
            .iter()
            .map(|p| p.req("train_rotations").as_f64())
            .collect();

        for (mname, em) in expected.req("methods").as_obj() {
            let am = actual.req("methods").req(mname);
            let mlabel = format!("v02_rope[{ci}].{mname}");
            for extra in [
                "extension_factor",
                "ntk_scaled_base",
                "yarn_mscale",
                "yarn_mscale_sq",
                "llama3_factor",
                "dynamic_ntk_alpha",
                "dynamic_ntk_scaled_base",
                "longrope_mscale",
                "longrope_mscale_sq",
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
            for (ap, ep) in am
                .req("pairs")
                .as_arr()
                .iter()
                .zip(em.req("pairs").as_arr().iter())
            {
                let idx = ep.req("pair_index").as_u64() as usize;
                let plabel = format!("{mlabel}[{idx}]");
                let g = ep.req("guarded");
                let ctx_yarn = FloatTolContext {
                    delta_phi: ep.req("delta_phi").as_f64(),
                    r_train: r_trains[idx],
                    alpha,
                    beta,
                    max_logit: 0.0,
                };
                let ctx_l3 = FloatTolContext {
                    delta_phi: ep.req("delta_phi").as_f64(),
                    r_train: r_trains[idx],
                    alpha: l3_lo,
                    beta: l3_hi,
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
                    "longrope_factor",
                ] {
                    if let Some(ev) = ep.get(fk) {
                        assert_float_tol(&plabel, fk, ap.req(fk).as_f64(), ev.as_f64(), ctx_yarn);
                    }
                }
                if let Some(ev) = ep.get("yarn_gamma") {
                    assert_float_tol(
                        &plabel,
                        "yarn_gamma",
                        ap.req("yarn_gamma").as_f64(),
                        ev.as_f64(),
                        ctx_yarn,
                    );
                }
                if let Some(ev) = ep.get("llama3_smooth_factor") {
                    assert_float_tol(
                        &plabel,
                        "yarn_gamma",
                        ap.req("llama3_smooth_factor").as_f64(),
                        ev.as_f64(),
                        ctx_l3,
                    );
                }
                if let Some(eb) = ep.get("llama3_band") {
                    if !g.req("llama3_band").as_bool() {
                        assert_eq!(
                            ap.req("llama3_band").as_str(),
                            eb.as_str(),
                            "{plabel}.llama3_band"
                        );
                    }
                }
            }
        }
    }

    // 2. Verify all 16 spectral configs against mirrored-arg 400-digit oracle
    for (si, ((spec, is_sub), (actual, expected))) in spectral_specs
        .iter()
        .zip(rust_spectral_outputs.iter().zip(oracle_spectrals.iter()))
        .enumerate()
    {
        let pair_count = (spec.req("d").as_u64() / 2) as usize;
        let gain = spec.get("rope_kernel_gain").map_or(1.0, TJson::as_f64);
        assert!(
            expected.req("trig_evals_used").as_u64() <= 50_000,
            "spectral case {si} exceeded 50k trig eval cap"
        );
        assert_eq!(
            actual.req("lag_grid").as_u64_vec(),
            expected.req("lag_grid").as_u64_vec(),
            "spectral[{si}]: integer lag grid mismatch"
        );

        for (mname, em) in expected.req("spectral_methods").as_obj() {
            let am = actual.req("spectral_methods").req(mname);
            let mlabel = format!("spectral[{si}].{mname}");
            assert_float_tol(
                &mlabel,
                "effective_spectral_rank",
                am.req("effective_spectral_rank").as_f64(),
                em.req("effective_spectral_rank").as_f64(),
                FloatTolContext::default(),
            );
            if *is_sub {
                // Verify each subsampled lag kernel value matches Rust sampled_curve.
                let actual_curve = am.req("sampled_curve").as_arr();
                for entry in em.req("sampled_curve").as_arr() {
                    let lg = entry.req("lag").as_u64();
                    let ev = entry.req("kernel_value").as_f64();
                    let found = actual_curve
                        .iter()
                        .find(|p| p.req("lag").as_u64() == lg)
                        .unwrap_or_else(|| panic!("{mlabel}: missing lag {lg} in Rust curve"));
                    assert_kernel_float_tol(
                        &format!("{mlabel}.K({lg})"),
                        found.req("kernel_value").as_f64(),
                        ev,
                        pair_count,
                    );
                }
                continue;
            }

            let g = em.req("guarded");
            if !g.req("effective_mainlobe_radius").as_bool() {
                assert_eq!(
                    am.req("effective_mainlobe_radius").as_u64(),
                    em.req("effective_mainlobe_radius").as_u64(),
                    "{mlabel}.effective_mainlobe_radius"
                );
            }
            if !g.req("collision_lag_count").as_bool() {
                assert_eq!(
                    am.req("collision_lag_count").as_u64(),
                    em.req("collision_lag_count").as_u64(),
                    "{mlabel}.collision_lag_count"
                );
            }
            if !g.req("peak_sidelobe_lag").as_bool() {
                assert_eq!(
                    am.req("peak_sidelobe_lag"),
                    em.req("peak_sidelobe_lag"),
                    "{mlabel}.peak_sidelobe_lag"
                );
            }
            if !g.req("top_collision_lags").as_bool() {
                let a_lags: Vec<u64> = am
                    .req("top_collision_lags")
                    .as_arr()
                    .iter()
                    .map(|p| p.req("lag").as_u64())
                    .collect();
                let e_lags: Vec<u64> = em
                    .req("top_collision_lags")
                    .as_arr()
                    .iter()
                    .map(|p| p.req("lag").as_u64())
                    .collect();
                assert_eq!(a_lags, e_lags, "{mlabel}.top_collision_lags order");
            }
            for fk in [
                "mean_sq_kernel_energy",
                "peak_sidelobe_abs",
                "high_freq_band_energy",
                "mid_freq_band_energy",
                "low_freq_band_energy",
            ] {
                assert_kernel_float_tol(
                    &format!("{mlabel}.{fk}"),
                    am.req(fk).as_f64(),
                    em.req(fk).as_f64(),
                    pair_count,
                );
            }
            for (ar, er) in am
                .req("coupled_sink_rows")
                .as_arr()
                .iter()
                .zip(em.req("coupled_sink_rows").as_arr().iter())
            {
                if !er.req("guarded").req("sink_induced_flag").as_bool() {
                    assert_eq!(
                        ar.req("sink_induced_flag").as_bool(),
                        er.req("sink_induced_flag").as_bool(),
                        "{mlabel}.{}.sink_induced_flag",
                        er.req("row_id").as_str()
                    );
                }
                for fk in [
                    "baseline_pos0_mass",
                    "coupled_pos0_mass",
                    "delta_pos0_mass",
                    "baseline_entropy_nats",
                    "coupled_entropy_nats",
                    "delta_entropy_nats",
                ] {
                    assert_coupled_float_tol(
                        &format!("{mlabel}.{}.{fk}", er.req("row_id").as_str()),
                        ar.req(fk).as_f64(),
                        er.req(fk).as_f64(),
                        pair_count,
                        gain,
                    );
                }
            }
        }
    }
}

#[test]
fn v02_adversarial_float_hygiene_utf8_epipe_and_stderr_escaping() {
    // 1. Float hygiene across v0.2 CLI flags (NaN, Infinity, 1e400, 1e-310, 1e-400)
    let bad_cli: &[(&str, &[&str], &str)] = &[
        (
            "compare dynamic-ntk-alpha NaN",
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
                "--dynamic-ntk-alpha",
                "NaN",
            ],
            "INVALID_CLI_ARGS",
        ),
        (
            "compare llama3-factor Infinity",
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
                "--llama3-factor",
                "Infinity",
            ],
            "INVALID_CLI_ARGS",
        ),
        (
            "compare llama3-factor 1e400",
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
                "--llama3-factor",
                "1e400",
            ],
            "NON_FINITE_FLOAT_REJECTED",
        ),
        (
            "compare llama3-low subnormal 1e-310",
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
                "--llama3-low-freq-factor",
                "1e-310",
            ],
            "SUBNORMAL_FLOAT_REJECTED",
        ),
        (
            "compare longrope underflow 1e-400",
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
                "--longrope-factors",
                "1.0,1e-400,1.0,1.0",
            ],
            "SUBNORMAL_FLOAT_REJECTED",
        ),
        (
            "sweep max-kv-mib 1e400",
            &[
                "sweep",
                "--d",
                "8",
                "--l-train",
                "2048",
                "--l-ext-list",
                "2048",
                "--bases",
                "10000",
                "--max-kv-mib",
                "1e400",
            ],
            "NON_FINITE_FLOAT_REJECTED",
        ),
        (
            "sweep bases subnormal 1e-310",
            &[
                "sweep",
                "--d",
                "8",
                "--l-train",
                "2048",
                "--l-ext-list",
                "2048",
                "--bases",
                "1e-310",
            ],
            "SUBNORMAL_FLOAT_REJECTED",
        ),
    ];
    for (label, args, code) in bad_cli {
        let out = run_cli(args, None);
        assert_eq!(out.code, 2, "{label}: expected exit 2, got {}", out.code);
        assert!(out.stdout.is_empty());
        assert_eq!(
            parse_strict_output_json(&out.stderr)
                .req("error_code")
                .as_str(),
            *code,
            "{label}: wrong error_code"
        );
    }

    // Zero-mantissa 0e-400 accepted on rope_kernel_gain in spectral JSON
    let zero_mantissa = r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"rope_kernel_gain":0e-400,"methods":["unscaled"]}"#;
    let zm_out = run_cli(
        &["spectral", "--input", "-"],
        Some(zero_mantissa.as_bytes()),
    );
    assert_eq!(zm_out.code, 0, "0e-400 must be accepted: {}", zm_out.stderr);
    let _ = parse_strict_output_json(&zm_out.stdout);

    // Subnormal and overflow in spectral JSON
    for (label, raw, code) in [
        (
            "spectral gain 1e-310",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"rope_kernel_gain":1e-310}"#,
            "SUBNORMAL_FLOAT_REJECTED",
        ),
        (
            "spectral threshold 1e400",
            r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"collision_threshold":1e400}"#,
            "NON_FINITE_FLOAT_REJECTED",
        ),
    ] {
        let out = run_cli(&["spectral", "--input", "-"], Some(raw.as_bytes()));
        assert_eq!(out.code, 2, "{label}");
        assert_eq!(
            parse_strict_output_json(&out.stderr)
                .req("error_code")
                .as_str(),
            code
        );
    }

    // 2. Non-UTF-8 argv on compare, spectral, sweep -> exit 2, no panic
    for sub in ["compare", "spectral", "sweep"] {
        let bad = OsString::from_vec(vec![b'b', b'a', b'd', 0xff, 0xfe]);
        let out = run_cli_os(&[OsString::from(sub), OsString::from("--input"), bad], None);
        assert_eq!(out.code, 2, "non-UTF8 argv on {sub}");
        assert_eq!(
            parse_strict_output_json(&out.stderr)
                .req("error_code")
                .as_str(),
            "INVALID_CLI_ARGS"
        );
    }

    // 3. C0, DEL, C1 (0x80..=0x9F), and Unicode bidi control-character stderr escaping on new subcommands
    let nasty = "bad_\\u001b\u{007f}\u{009b}\u{202e}_payload";
    for sub in ["compare", "spectral", "sweep"] {
        let raw = format!(r#"{{"{nasty}":1}}"#);
        let out = run_cli(&[sub, "--input", "-"], Some(raw.as_bytes()));
        assert_eq!(out.code, 2, "escaping on {sub}");
        assert!(!out.stderr.contains("payload"));
        assert!(out
            .stderr
            .bytes()
            .all(|b| b == b'\n' || (0x20..=0x7E).contains(&b)));
        let _ = parse_strict_output_json(&out.stderr);
    }

    // 4. Broken pipe (EPIPE -> exit 3, IO_ERROR) across csv, sarif, svg
    for fmt in ["csv", "sarif", "svg"] {
        let (rx, tx) = std::io::pipe().expect("create OS pipe");
        drop(rx);
        let out = Command::new(env!("CARGO_BIN_EXE_rope-sink-probe"))
            .args([
                "rope",
                "--d",
                "8",
                "--base",
                "10000",
                "--l-train",
                "2048",
                "--l-ext",
                "8192",
                "--format",
                fmt,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::from(tx))
            .stderr(Stdio::piped())
            .output()
            .expect("run broken pipe child");
        let code = out.status.code().unwrap_or(-1);
        let err_s = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            code, 3,
            "broken pipe on --format {fmt} must exit 3, got {code} (stderr={err_s})"
        );
        assert_eq!(
            parse_strict_output_json(&err_s).req("error_code").as_str(),
            "IO_ERROR"
        );
    }
}
