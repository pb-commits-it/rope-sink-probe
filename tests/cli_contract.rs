mod common;

use common::{
    load_extended_fixtures, load_frozen_fixtures, parse_strict_output_json, run_cli, run_cli_os,
    to_json_string, TJson,
};
use rope_sink_probe::error::ErrorCode;
use rope_sink_probe::json_parse::parse_json;
use std::ffi::OsString;
use std::io::Write;
use std::os::unix::ffi::OsStringExt;
use std::process::{Command, Stdio};

fn target_subcommand_for_frozen_n(case_id: &str, raw_or_input: &TJson) -> &'static str {
    if case_id.starts_with("N-16")
        || case_id.starts_with("N-17")
        || case_id.starts_with("N-18")
        || case_id.starts_with("N-19")
        || case_id.starts_with("N-22")
    {
        return "sink";
    }
    if let TJson::Obj(entries) = raw_or_input {
        if entries.iter().any(|(k, _)| k == "rows") && !entries.iter().any(|(k, _)| k == "d") {
            return "sink";
        }
    }
    "analyze"
}

fn assert_cli_error(
    label: &str,
    args: &[&str],
    stdin: Option<&[u8]>,
    expected_exit: i32,
    expected_code: &str,
) {
    let out = run_cli(args, stdin);
    assert_eq!(
        out.code, expected_exit,
        "{label}: expected exit {expected_exit}, got {} (stdout={:?}, stderr={:?})",
        out.code, out.stdout, out.stderr
    );
    assert!(
        out.stdout.is_empty(),
        "{label}: expected empty stdout on error, got {:?}",
        out.stdout
    );
    let err = parse_strict_output_json(&out.stderr);
    assert_eq!(
        err.req("error_code").as_str(),
        expected_code,
        "{label}: wrong error_code in stderr={:?}",
        out.stderr
    );
    assert!(
        !err.req("message").as_str().is_empty(),
        "{label}: error message must be non-empty"
    );
}

#[test]
fn cli_domain_caps() {
    let fixtures = load_frozen_fixtures();
    for case in fixtures.req("negative_validation_fixtures").as_arr() {
        let cid = case.req("case_id").as_str();
        let num: u32 = cid[2..4].parse().expect("N-xx number");
        if !((1..=13).contains(&num) || num == 18 || num == 19) {
            continue;
        }
        let inp = case.req("input");
        let sub = target_subcommand_for_frozen_n(cid, inp);
        let payload = to_json_string(inp);
        assert_cli_error(
            cid,
            &[sub, "--input", "-"],
            Some(payload.as_bytes()),
            case.req("expected_exit_code").as_u64() as i32,
            case.req("expected_error_code").as_str(),
        );
    }

    // Programmatic row-count (>256) and logit-length (>4096) caps
    let mut too_many_rows = String::from("{\"rows\":[");
    for i in 0..257 {
        if i > 0 {
            too_many_rows.push(',');
        }
        too_many_rows.push_str(&format!("{{\"row_id\":\"r{i}\",\"logits\":[1.0]}}"));
    }
    too_many_rows.push_str("]}");
    assert_cli_error(
        "sink 257 rows",
        &["sink", "--input", "-"],
        Some(too_many_rows.as_bytes()),
        2,
        "ROW_COUNT_OUT_OF_RANGE",
    );

    let analyze_257 = format!(
        "{{\"d\":8,\"base\":10000.0,\"l_train\":2048,\"l_ext\":8192,\"rows\":[{}]}}",
        (0..257)
            .map(|i| format!("{{\"row_id\":\"r{i}\",\"logits\":[1.0]}}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert_cli_error(
        "analyze 257 rows",
        &["analyze", "--input", "-"],
        Some(analyze_257.as_bytes()),
        2,
        "ROW_COUNT_OUT_OF_RANGE",
    );

    let logits_4097 = format!(
        "{{\"rows\":[{{\"row_id\":\"wide\",\"logits\":[{}]}}]}}",
        vec!["0.0"; 4097].join(",")
    );
    assert_cli_error(
        "4097 logits",
        &["sink", "--input", "-"],
        Some(logits_4097.as_bytes()),
        2,
        "LOGIT_ROW_LEN_OUT_OF_RANGE",
    );
}

#[test]
fn cli_float_hygiene() {
    let fixtures = load_frozen_fixtures();
    for case in fixtures.req("negative_validation_fixtures").as_arr() {
        let cid = case.req("case_id").as_str();
        let num: u32 = cid[2..4].parse().expect("N-xx number");
        if !(14..=17).contains(&num) {
            continue;
        }
        let raw = case.req("raw_json").as_str();
        let sub = target_subcommand_for_frozen_n(cid, &TJson::Null);
        assert_cli_error(
            cid,
            &[sub, "--input", "-"],
            Some(raw.as_bytes()),
            case.req("expected_exit_code").as_u64() as i32,
            case.req("expected_error_code").as_str(),
        );
    }
}

#[test]
fn cli_parser_security() {
    let fixtures = load_frozen_fixtures();
    for case in fixtures.req("negative_validation_fixtures").as_arr() {
        let cid = case.req("case_id").as_str();
        let num: u32 = cid[2..4].parse().expect("N-xx number");
        if !(20..=22).contains(&num) {
            continue;
        }
        let (sub, payload) = if let Some(raw) = case.get("raw_json") {
            (
                target_subcommand_for_frozen_n(cid, &TJson::Null),
                raw.as_str().to_string(),
            )
        } else {
            let inp = case.req("input");
            (
                target_subcommand_for_frozen_n(cid, inp),
                to_json_string(inp),
            )
        };
        assert_cli_error(
            cid,
            &[sub, "--input", "-"],
            Some(payload.as_bytes()),
            case.req("expected_exit_code").as_u64() as i32,
            case.req("expected_error_code").as_str(),
        );
    }

    // 1 MiB + 1 byte stream rejection
    let oversized = vec![b' '; 1_048_577];
    assert_cli_error(
        "1 MiB + 1 byte",
        &["analyze", "--input", "-"],
        Some(&oversized),
        2,
        "INPUT_TOO_LARGE",
    );

    // 65 keys in JSON object -> JSON_OBJECT_TOO_LARGE
    let obj65 = format!(
        "{{{}}}",
        (0..65)
            .map(|i| format!("\"k{i}\":1"))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert_cli_error(
        "65 JSON object keys",
        &["analyze", "--input", "-"],
        Some(obj65.as_bytes()),
        2,
        "JSON_OBJECT_TOO_LARGE",
    );
}

#[test]
fn cli_schema_and_extended_error_codes() {
    let ext = load_extended_fixtures();
    for case in ext.req("extended_negative_fixtures").as_arr() {
        let cid = case.req("case_id").as_str();
        let sub = case.req("subcommand").as_str();
        let raw = case.req("raw_json").as_str();
        assert_cli_error(
            cid,
            &[sub, "--input", "-"],
            Some(raw.as_bytes()),
            case.req("expected_exit_code").as_u64() as i32,
            case.req("expected_error_code").as_str(),
        );
    }

    // INVALID_UTF8 -> exit code 2 (both stdin and file)
    let bad_utf8 = [0xff_u8, 0xfe, 0xfd, b'\n'];
    assert_cli_error(
        "invalid utf8 stdin",
        &["analyze", "--input", "-"],
        Some(&bad_utf8),
        2,
        "INVALID_UTF8",
    );
    let tmp = std::env::temp_dir().join(format!("rsp-invalid-utf8-{}.json", std::process::id()));
    std::fs::write(&tmp, bad_utf8).expect("write invalid utf8 temp file");
    let tmp_s = tmp.to_string_lossy().into_owned();
    assert_cli_error(
        "invalid utf8 file",
        &["sink", "--input", &tmp_s],
        None,
        2,
        "INVALID_UTF8",
    );
    let _ = std::fs::remove_file(&tmp);

    // INVALID_CLI_ARGS cases
    assert_cli_error("no args", &[], None, 2, "INVALID_CLI_ARGS");
    assert_cli_error(
        "unknown subcommand",
        &["bogus"],
        None,
        2,
        "INVALID_CLI_ARGS",
    );
    assert_cli_error(
        "unknown flag",
        &["analyze", "--bogus", "1"],
        None,
        2,
        "INVALID_CLI_ARGS",
    );
    assert_cli_error("missing --input", &["analyze"], None, 2, "INVALID_CLI_ARGS");
    assert_cli_error(
        "bad format",
        &["analyze", "--input", "-", "--format", "yaml"],
        Some(b"{}"),
        2,
        "INVALID_CLI_ARGS",
    );
    assert_cli_error(
        "duplicate flag",
        &[
            "rope",
            "--d",
            "8",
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
        2,
        "INVALID_CLI_ARGS",
    );

    // >64 CLI arguments
    let many_args: Vec<OsString> = std::iter::once(OsString::from("analyze"))
        .chain((0..65).map(|i| OsString::from(format!("--arg{i}"))))
        .collect();
    let out_many = run_cli_os(&many_args, None);
    assert_eq!(out_many.code, 2);
    assert!(out_many.stdout.is_empty());
    assert_eq!(
        parse_strict_output_json(&out_many.stderr)
            .req("error_code")
            .as_str(),
        "INVALID_CLI_ARGS"
    );

    // >256-byte CLI argument
    let long_arg = "a".repeat(257);
    assert_cli_error(
        ">256-byte arg",
        &["analyze", "--input", &long_arg],
        None,
        2,
        "INVALID_CLI_ARGS",
    );
}

#[test]
fn cli_flag_float_hygiene() {
    // CLI float flags must use JSON number grammar + shared validator
    let base_ok = ["--d", "8", "--l-train", "2048", "--l-ext", "8192"];
    for bad_syntax in ["inf", "Infinity", "NaN", "+10000.0", ".5", "10000."] {
        let mut args = vec!["rope", "--base", bad_syntax];
        args.extend_from_slice(&base_ok);
        assert_cli_error(
            &format!("cli bad syntax {bad_syntax}"),
            &args,
            None,
            2,
            "INVALID_CLI_ARGS",
        );
    }
    assert_cli_error(
        "cli float overflow 1e400",
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "1e400",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
        ],
        None,
        2,
        "NON_FINITE_FLOAT_REJECTED",
    );
    assert_cli_error(
        "cli subnormal alpha 1e-310",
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
            "1e-310",
        ],
        None,
        2,
        "SUBNORMAL_FLOAT_REJECTED",
    );
    assert_cli_error(
        "cli underflow alpha 1e-400",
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
            "1e-400",
        ],
        None,
        2,
        "SUBNORMAL_FLOAT_REJECTED",
    );
    // Zero-mantissa exponent form: --alpha 0e-400 accepted
    let ok = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000.0",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--alpha",
            "0e-400",
            "--beta",
            "32.0",
        ],
        None,
    );
    assert_eq!(ok.code, 0, "0e-400 on --alpha must succeed: {}", ok.stderr);
    let _ = parse_strict_output_json(&ok.stdout);
}

#[test]
fn cli_positive_upper_boundaries() {
    let ext = load_extended_fixtures();
    for case in ext.req("positive_boundary_fixtures").as_arr() {
        let cid = case.req("case_id").as_str();
        let sub = case.req("subcommand").as_str();
        let raw = case.req("raw_json").as_str();
        let out = run_cli(&[sub, "--input", "-"], Some(raw.as_bytes()));
        assert_eq!(out.code, 0, "{cid} failed: {}", out.stderr);
        assert!(out.stderr.is_empty());
        let _ = parse_strict_output_json(&out.stdout);
    }

    // Exact 4096 logits accepted
    let logits_4096 = format!(
        "{{\"rows\":[{{\"row_id\":\"max4096\",\"logits\":[{}]}}]}}",
        vec!["0.0"; 4096].join(",")
    );
    let out4096 = run_cli(&["sink", "--input", "-"], Some(logits_4096.as_bytes()));
    assert_eq!(
        out4096.code, 0,
        "4096 logits must succeed: {}",
        out4096.stderr
    );
    let doc4096 = parse_strict_output_json(&out4096.stdout);
    assert_eq!(
        doc4096.req("attention_sink_rows").as_arr()[0]
            .req("row_len")
            .as_u64(),
        4096
    );

    // Exact 256 rows accepted
    let rows_256 = format!(
        "{{\"rows\":[{}]}}",
        (0..256)
            .map(|i| format!("{{\"row_id\":\"r{i}\",\"logits\":[1.0,0.0]}}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let out256 = run_cli(&["sink", "--input", "-"], Some(rows_256.as_bytes()));
    assert_eq!(out256.code, 0, "256 rows must succeed: {}", out256.stderr);
    let doc256 = parse_strict_output_json(&out256.stdout);
    assert_eq!(doc256.req("attention_sink_rows").as_arr().len(), 256);

    // Exact 1 MiB (1_048_576 bytes) input accepted
    let core = r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192}"#;
    let mut exact_1mib = core.as_bytes().to_vec();
    exact_1mib.resize(1_048_576, b' ');
    let out_1mib = run_cli(&["analyze", "--input", "-"], Some(&exact_1mib));
    assert_eq!(
        out_1mib.code, 0,
        "exact 1 MiB input must succeed: {}",
        out_1mib.stderr
    );
    let _ = parse_strict_output_json(&out_1mib.stdout);

    // Exact nesting depth 16 accepted; depth 17 rejected
    let d16 = format!("{}1{}", "[".repeat(16), "]".repeat(16));
    let d17 = format!("{}1{}", "[".repeat(17), "]".repeat(17));
    assert!(parse_json(&d16).is_ok(), "depth 16 must be accepted");
    assert_eq!(
        parse_json(&d17).expect_err("depth 17 must fail").code,
        ErrorCode::JsonDepthExceeded
    );

    // Exact 64 object keys accepted; 65 rejected
    let obj64 = format!(
        "{{{}}}",
        (0..64)
            .map(|i| format!("\"k{i}\":{i}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let obj65 = format!(
        "{{{}}}",
        (0..65)
            .map(|i| format!("\"k{i}\":{i}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert!(parse_json(&obj64).is_ok(), "64 keys must be accepted");
    assert_eq!(
        parse_json(&obj65).expect_err("65 keys must fail").code,
        ErrorCode::JsonObjectTooLarge
    );
}

#[test]
fn cli_stderr_json_escaping_no_raw_echo() {
    // Untrusted inputs containing C0 ESC, DEL (0x7F), C1 CSI (U+009B), and bidi RLO (U+202E)
    // must NEVER be echoed raw to stderr, and stderr must be valid ASCII-safe JSON.
    let nasty_key = "bad_\\u001b\u{007f}\u{009b}\u{202e}_secret_token";
    let payload =
        format!("{{\"d\":8,\"base\":10000.0,\"l_train\":2048,\"l_ext\":8192,\"{nasty_key}\":1}}");
    let out = run_cli(&["analyze", "--input", "-"], Some(payload.as_bytes()));
    assert_eq!(out.code, 2);
    assert!(!out.stderr.contains("secret_token"));
    assert!(!out.stderr.chars().any(|c| {
        let u = c as u32;
        (u < 0x20 && c != '\n')
            || u == 0x7F
            || (0x80..=0x9F).contains(&u)
            || u == 0x061C
            || (0x200E..=0x200F).contains(&u)
            || (0x202A..=0x202E).contains(&u)
            || (0x2066..=0x2069).contains(&u)
    }));
    let err = parse_strict_output_json(&out.stderr);
    assert_eq!(err.req("error_code").as_str(), "JSON_SCHEMA_MISMATCH");

    // Nonexistent path with control/bidi chars must also not echo raw path
    let nasty_path = "/nonexistent/\u{009b}\u{202e}secret_path_xyz";
    let out_io = run_cli(&["analyze", "--input", nasty_path], None);
    assert_eq!(out_io.code, 3);
    assert!(!out_io.stderr.contains("secret_path_xyz"));
    let err_io = parse_strict_output_json(&out_io.stderr);
    assert_eq!(err_io.req("error_code").as_str(), "IO_ERROR");
}

#[test]
fn cli_non_utf8_argv_no_panic() {
    let bad_arg = OsString::from_vec(vec![0xff, 0xfe, b'x']);
    let out = run_cli_os(
        &[
            OsString::from("analyze"),
            OsString::from("--input"),
            bad_arg,
        ],
        None,
    );
    assert_eq!(out.code, 2, "non-UTF-8 argv must exit 2, got {}", out.code);
    assert!(out.stdout.is_empty());
    assert!(
        !out.stderr.contains("panicked"),
        "must not panic: {}",
        out.stderr
    );
    let err = parse_strict_output_json(&out.stderr);
    assert_eq!(err.req("error_code").as_str(), "INVALID_CLI_ARGS");
}

#[test]
fn cli_broken_pipe_exit_3() {
    let payload = r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192}"#;
    let mut child = Command::new(env!("CARGO_BIN_EXE_rope-sink-probe"))
        .args(["analyze", "--input", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn child");

    // Close read end of stdout pipe before feeding stdin so stdout write hits EPIPE deterministically.
    drop(child.stdout.take());
    {
        let mut stdin = child.stdin.take().expect("stdin");
        let _ = stdin.write_all(payload.as_bytes());
    }
    let out = child.wait_with_output().expect("wait child");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(3),
        "broken pipe must exit 3, got {:?}; stderr={stderr}",
        out.status.code()
    );
    assert!(
        !stderr.contains("panicked"),
        "broken pipe panicked: {stderr}"
    );
    let err = parse_strict_output_json(&stderr);
    assert_eq!(err.req("error_code").as_str(), "IO_ERROR");
}

#[test]
fn cli_exit_codes_and_determinism() {
    let fixtures = load_frozen_fixtures();
    let f04_in = to_json_string(
        fixtures
            .req("rope_fixtures")
            .as_arr()
            .iter()
            .find(|f| f.req("fixture_id").as_str().starts_with("F-04"))
            .unwrap()
            .req("input"),
    );
    let f01_in = to_json_string(
        fixtures
            .req("rope_fixtures")
            .as_arr()
            .iter()
            .find(|f| f.req("fixture_id").as_str().starts_with("F-01"))
            .unwrap()
            .req("input"),
    );

    // F-04 --strict -> exit 0, empty stderr
    let out_f04 = run_cli(
        &["analyze", "--input", "-", "--strict"],
        Some(f04_in.as_bytes()),
    );
    assert_eq!(out_f04.code, 0, "F-04 --strict failed: {}", out_f04.stderr);
    assert!(out_f04.stderr.is_empty());
    let doc_f04 = parse_strict_output_json(&out_f04.stdout);
    assert!(!doc_f04.req("strict_anomalies_detected").as_bool());

    // F-01 --strict -> exit 1, canonical report on stdout, summary on stderr
    let out_f01 = run_cli(
        &["analyze", "--input", "-", "--strict"],
        Some(f01_in.as_bytes()),
    );
    assert_eq!(out_f01.code, 1, "F-01 --strict must exit 1");
    assert!(
        !out_f01.stderr.is_empty(),
        "F-01 --strict should print anomaly summary on stderr"
    );
    let doc_f01 = parse_strict_output_json(&out_f01.stdout);
    assert!(doc_f01.req("strict_anomalies_detected").as_bool());

    // Missing input file -> exit 3
    assert_cli_error(
        "nonexistent file",
        &[
            "analyze",
            "--input",
            "/no/such/file/rope_sink_probe_missing.json",
        ],
        None,
        3,
        "IO_ERROR",
    );

    // Determinism across repeated runs (JSON & table) + file input parity
    let tmp = std::env::temp_dir().join(format!("rsp-f01-{}.json", std::process::id()));
    std::fs::write(&tmp, f01_in.as_bytes()).expect("write temp f01");
    let tmp_s = tmp.to_string_lossy().into_owned();

    let run_a = run_cli(&["analyze", "--input", "-"], Some(f01_in.as_bytes()));
    let run_b = run_cli(&["analyze", "--input", &tmp_s], None);
    assert_eq!(run_a.code, 0);
    assert_eq!(run_b.code, 0);
    assert_eq!(
        run_a.stdout, run_b.stdout,
        "stdin vs file JSON must be byte-identical"
    );

    let tbl_a = run_cli(
        &["analyze", "--input", "-", "--format", "table"],
        Some(f01_in.as_bytes()),
    );
    let tbl_b = run_cli(&["analyze", "--input", &tmp_s, "--format", "table"], None);
    assert_eq!(tbl_a.code, 0);
    assert_eq!(tbl_b.code, 0);
    assert_eq!(
        tbl_a.stdout, tbl_b.stdout,
        "table output must be byte-identical"
    );
    assert!(tbl_a.stdout.contains("unscaled"));
    assert!(tbl_a.stdout.contains("linear_pi"));
    assert!(tbl_a.stdout.contains("ntk_aware"));
    assert!(tbl_a.stdout.contains("yarn"));
    assert!(!tbl_a.stdout.contains('\r'));

    // `rope` CLI subcommand matches `analyze` on F-01
    let rope_cli = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000.0",
            "--l-train",
            "2048",
            "--l-ext",
            "8192",
            "--alpha",
            "1.0",
            "--beta",
            "32.0",
            "--min-phase-sep",
            "0.08",
            "--stride",
            "1",
            "--methods",
            "unscaled,linear_pi,ntk_aware,yarn",
        ],
        None,
    );
    assert_eq!(
        rope_cli.code, 0,
        "rope subcommand failed: {}",
        rope_cli.stderr
    );
    let rope_doc = parse_strict_output_json(&rope_cli.stdout);
    let analyze_doc = parse_strict_output_json(&run_a.stdout);
    assert_eq!(
        rope_doc.req("base_spectrum"),
        analyze_doc.req("base_spectrum")
    );
    assert_eq!(rope_doc.req("methods"), analyze_doc.req("methods"));

    // Table output for sink subcommand
    let sink_in = r#"{"rows":[{"row_id":"S-01","logits":[6.0,0.0,0.0,0.0]}]}"#;
    let sink_tbl = run_cli(
        &["sink", "--input", "-", "--format", "table"],
        Some(sink_in.as_bytes()),
    );
    assert_eq!(sink_tbl.code, 0, "sink table failed: {}", sink_tbl.stderr);
    assert!(sink_tbl.stdout.contains("S-01"));
    assert!(!sink_tbl.stdout.contains('\r'));

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn cli_help_documents_yarn_paper_ramp() {
    let out = run_cli(&["--help"], None);
    assert_eq!(out.code, 0, "--help must exit 0: {}", out.stderr);
    assert!(out.stderr.is_empty());
    assert!(
        out.stdout.contains("find_correction_range") || out.stdout.contains("paper"),
        "--help must document YaRN paper rotation-count ramp convention vs find_correction_range:\n{}",
        out.stdout
    );
}
