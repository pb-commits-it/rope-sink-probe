mod common;

use common::{parse_strict_output_json, run_cli};

fn assert_svg_structural_invariants(label: &str, svg: &str) {
    assert!(!svg.contains('\r'), "{label}: SVG must use LF endings only");
    assert!(svg.ends_with('\n'), "{label}: SVG must end with LF");
    assert!(
        svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 540\""),
        "{label}: missing SVG 1.1 root/viewBox"
    );
    assert!(
        svg.trim_end().ends_with("</svg>"),
        "{label}: missing </svg>"
    );
    assert!(!svg.contains("<script"), "{label}: <script> forbidden");
    assert!(!svg.contains("href="), "{label}: external href forbidden");
    assert!(!svg.contains("xlink:href"), "{label}: xlink:href forbidden");
    assert!(!svg.contains("NaN"), "{label}: NaN forbidden");
    assert!(!svg.contains("inf"), "{label}: inf forbidden");
    assert!(!svg.contains("-0.00"), "{label}: -0.00 forbidden");
}

#[test]
fn v02_csv_tidy_schemas_formula_neutralization_and_negative_numbers() {
    // 1. rope (23 columns)
    let rope_csv = run_cli(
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
            "all",
            "--format",
            "csv",
        ],
        None,
    );
    assert_eq!(rope_csv.code, 0, "rope csv failed: {}", rope_csv.stderr);
    assert!(!rope_csv.stdout.contains('\r'));
    let lines: Vec<&str> = rope_csv.stdout.lines().collect();
    assert_eq!(lines.len(), 1 + 7 * 4);
    assert_eq!(lines[0].split(',').count(), 23);
    for row in &lines[1..] {
        assert_eq!(row.split(',').count(), 23, "rope csv row col count: {row}");
    }

    // 2. analyze (23 columns, even when rows are present)
    let analyze_payload = r#"{"d":8,"base":10000.0,"l_train":2048,"l_ext":8192,"rows":[{"row_id":"r1","logits":[5.0,0.0]}]}"#;
    let analyze_csv = run_cli(
        &["analyze", "--input", "-", "--format", "csv"],
        Some(analyze_payload.as_bytes()),
    );
    assert_eq!(analyze_csv.code, 0);
    let alines: Vec<&str> = analyze_csv.stdout.lines().collect();
    assert_eq!(alines[0].split(',').count(), 23);
    assert_eq!(alines.len(), 1 + 4 * 4);

    // 3. compare (13 columns)
    let cmp_csv = run_cli(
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
            "csv",
        ],
        None,
    );
    assert_eq!(cmp_csv.code, 0);
    let clines: Vec<&str> = cmp_csv.stdout.lines().collect();
    assert_eq!(clines.len(), 1 + 7);
    for line in &clines {
        assert_eq!(line.split(',').count(), 13);
    }

    // 4. sink (15 columns): row_id starting with '-' is neutralized in CSV text cell,
    //    while negative numeric cells like -1000.0 stay unquoted numeric values!
    let sink_payload = r#"{"rows":[{"row_id":"-leading-dash","logits":[-1000.0,-1006.0]}]}"#;
    let sink_csv = run_cli(
        &["sink", "--input", "-", "--format", "csv"],
        Some(sink_payload.as_bytes()),
    );
    assert_eq!(sink_csv.code, 0, "sink csv failed: {}", sink_csv.stderr);
    let slines: Vec<&str> = sink_csv.stdout.lines().collect();
    assert_eq!(slines.len(), 2);
    assert_eq!(slines[0].split(',').count(), 15);
    assert!(
        slines[1].starts_with("\"'-leading-dash\","),
        "text cell starting with '-' must be neutralized: {}",
        slines[1]
    );
    let cols: Vec<&str> = slines[1].split(',').collect();
    assert_eq!(cols.len(), 15);
    assert_eq!(
        cols[4], "-1000.0",
        "negative numeric cell max_logit must remain a raw parseable number"
    );

    // 5. spectral (11 columns)
    let spec_payload =
        r#"{"d":128,"base":10000.0,"l_train":2048,"l_ext":2048,"methods":["unscaled","yarn"]}"#;
    let spec_csv = run_cli(
        &["spectral", "--input", "-", "--format", "csv"],
        Some(spec_payload.as_bytes()),
    );
    assert_eq!(spec_csv.code, 0);
    let spl: Vec<&str> = spec_csv.stdout.lines().collect();
    assert_eq!(spl.len(), 3);
    for line in &spl {
        assert_eq!(line.split(',').count(), 11);
    }

    // 6. sweep (16 columns)
    let sweep_csv = run_cli(
        &[
            "sweep",
            "--d",
            "128",
            "--l-train",
            "8192",
            "--l-ext-list",
            "8192,32768",
            "--bases",
            "10000,500000",
            "--format",
            "csv",
        ],
        None,
    );
    assert_eq!(sweep_csv.code, 0);
    let swl: Vec<&str> = sweep_csv.stdout.lines().collect();
    assert_eq!(swl.len(), 1 + 16);
    for line in &swl {
        assert_eq!(line.split(',').count(), 16);
    }
}

#[test]
fn v02_sarif_v210_determinism_rules_and_spectral_semantics() {
    // Clean run emits empty results array
    let clean = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "2048",
            "--format",
            "sarif",
            "--strict",
        ],
        None,
    );
    assert_eq!(clean.code, 0);
    let cdoc = parse_strict_output_json(&clean.stdout);
    assert_eq!(cdoc.req("version").as_str(), "2.1.0");
    assert_eq!(
        cdoc.req("$schema").as_str(),
        "https://json.schemastore.org/sarif-2.1.0.json"
    );
    let run0 = &cdoc.req("runs").as_arr()[0];
    assert_eq!(
        run0.req("tool").req("driver").req("name").as_str(),
        "rope-sink-probe"
    );
    assert_eq!(
        run0.req("tool").req("driver").req("rules").as_arr().len(),
        6
    );
    assert!(run0.req("results").as_arr().is_empty());

    // Determinism across repeated runs
    let clean2 = run_cli(
        &[
            "rope",
            "--d",
            "8",
            "--base",
            "10000",
            "--l-train",
            "2048",
            "--l-ext",
            "2048",
            "--format",
            "sarif",
        ],
        None,
    );
    assert_eq!(clean.stdout, clean2.stdout);

    // Anomalous rope triggers RSP001..RSP003 + --strict exit 1
    let anom = run_cli(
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
            "--stride",
            "4",
            "--min-phase-sep",
            "0.25",
            "--format",
            "sarif",
            "--strict",
        ],
        None,
    );
    assert_eq!(anom.code, 1);
    let adoc = parse_strict_output_json(&anom.stdout);
    let results = adoc.req("runs").as_arr()[0].req("results").as_arr();
    let rule_ids: Vec<&str> = results.iter().map(|r| r.req("ruleId").as_str()).collect();
    assert!(rule_ids.contains(&"RSP001"));
    assert!(rule_ids.contains(&"RSP002"));
    assert!(rule_ids.contains(&"RSP003"));

    // Spectral non-colliding uniform gain-64 emits ZERO RSP004/RSP005 findings and exits 0 under --strict!
    let zeros = vec!["0.0"; 64].join(",");
    let spec_clean = format!(
        r#"{{"d":128,"base":10000.0,"l_train":2048,"l_ext":2048,"rope_kernel_gain":64.0,"methods":["unscaled"],"rows":[{{"row_id":"uniform_64","logits":[{zeros}]}}]}}"#
    );
    let sc_out = run_cli(
        &["spectral", "--input", "-", "--format", "sarif", "--strict"],
        Some(spec_clean.as_bytes()),
    );
    assert_eq!(
        sc_out.code, 0,
        "non-artifact spectral SARIF --strict must exit 0: {}",
        sc_out.stderr
    );
    let sc_doc = parse_strict_output_json(&sc_out.stdout);
    assert!(
        sc_doc.req("runs").as_arr()[0]
            .req("results")
            .as_arr()
            .is_empty(),
        "uniform non-artifact spectral SARIF must emit zero RSP004/RSP005 results"
    );

    // Genuine wrap aliasing emits RSP004 and RSP005
    let spec_wrap = r#"{"d":2,"base":10000.0,"l_train":2048,"l_ext":8192,"query_position":44,"rope_kernel_gain":64.0,"methods":["unscaled"],"rows":[{"row_id":"wrap_q44","logits":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0]}]}"#;
    let sw_out = run_cli(
        &["spectral", "--input", "-", "--format", "sarif", "--strict"],
        Some(spec_wrap.as_bytes()),
    );
    assert_eq!(sw_out.code, 1);
    let sw_doc = parse_strict_output_json(&sw_out.stdout);
    let sw_ids: Vec<&str> = sw_doc.req("runs").as_arr()[0]
        .req("results")
        .as_arr()
        .iter()
        .map(|r| r.req("ruleId").as_str())
        .collect();
    assert!(sw_ids.contains(&"RSP004"));
    assert!(sw_ids.contains(&"RSP005"));

    // Uncovered sweep emits RSP006
    let sweep_fail = run_cli(
        &[
            "sweep",
            "--d",
            "64",
            "--l-train",
            "2",
            "--l-ext-list",
            "4",
            "--bases",
            "10000",
            "--stride",
            "8",
            "--methods",
            "ntk_aware",
            "--format",
            "sarif",
            "--strict",
        ],
        None,
    );
    assert_eq!(sweep_fail.code, 1);
    let sf_doc = parse_strict_output_json(&sweep_fail.stdout);
    let sf_ids: Vec<&str> = sf_doc.req("runs").as_arr()[0]
        .req("results")
        .as_arr()
        .iter()
        .map(|r| r.req("ruleId").as_str())
        .collect();
    assert_eq!(sf_ids, vec!["RSP006"]);
}

#[test]
fn v02_svg_plates_deterministic_valid_and_cap_corner_decimated() {
    // 1. compare SVG (7-way) + byte-identical repeatability
    let cmp_svg1 = run_cli(
        &[
            "compare",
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
            "--format",
            "svg",
        ],
        None,
    );
    let cmp_svg2 = run_cli(
        &[
            "compare",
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
            "--format",
            "svg",
        ],
        None,
    );
    assert_eq!(cmp_svg1.code, 0, "compare svg failed: {}", cmp_svg1.stderr);
    assert_eq!(cmp_svg1.stdout, cmp_svg2.stdout);
    assert_svg_structural_invariants("compare svg", &cmp_svg1.stdout);

    // 2. d=4096 upper cap corner SVG decimates polylines cleanly to <= 512 points
    let cap_svg = run_cli(
        &[
            "rope",
            "--d",
            "4096",
            "--base",
            "1e12",
            "--l-train",
            "65536",
            "--l-ext",
            "67108864",
            "--stride",
            "64",
            "--methods",
            "unscaled,yarn",
            "--format",
            "svg",
        ],
        None,
    );
    assert_eq!(cap_svg.code, 0, "d=4096 svg failed: {}", cap_svg.stderr);
    assert_svg_structural_invariants("d=4096 svg", &cap_svg.stdout);
    for line in cap_svg.stdout.lines() {
        if let Some(rest) = line.split("points=\"").nth(1) {
            if let Some(pts_str) = rest.split('"').next() {
                let count = pts_str.split_whitespace().count();
                assert!(
                    count <= 512,
                    "SVG polyline must be decimated to <= 512 points, got {count}"
                );
            }
        }
    }

    // 3. spectral SVG
    let spec_payload =
        r#"{"d":128,"base":10000.0,"l_train":2048,"l_ext":8192,"methods":["unscaled","yarn"]}"#;
    let spec_svg = run_cli(
        &["spectral", "--input", "-", "--format", "svg"],
        Some(spec_payload.as_bytes()),
    );
    assert_eq!(spec_svg.code, 0);
    assert_svg_structural_invariants("spectral svg", &spec_svg.stdout);

    // 4. sweep SVG
    let sweep_svg = run_cli(
        &[
            "sweep",
            "--d",
            "128",
            "--l-train",
            "8192",
            "--l-ext-list",
            "8192,16384,32768,65536,131072",
            "--bases",
            "10000,500000,1000000",
            "--q-heads",
            "32",
            "--kv-heads",
            "8",
            "--layers",
            "32",
            "--llama3-factor",
            "8.0",
            "--methods",
            "unscaled,linear_pi,ntk_aware,yarn,llama3_smooth,dynamic_ntk,longrope",
            "--format",
            "svg",
        ],
        None,
    );
    assert_eq!(sweep_svg.code, 0, "sweep svg failed: {}", sweep_svg.stderr);
    assert_svg_structural_invariants("sweep svg", &sweep_svg.stdout);

    // 5. sink SVG (including --strict exit 1 with valid SVG output)
    let sink_payload = r#"{"rows":[{"row_id":"sink_row","logits":[10.0,0.0,0.0,0.0]},{"row_id":"flat_row","logits":[0.0,0.0,0.0,0.0]}]}"#;
    let sink_svg = run_cli(
        &["sink", "--input", "-", "--format", "svg", "--strict"],
        Some(sink_payload.as_bytes()),
    );
    assert_eq!(sink_svg.code, 1);
    assert_svg_structural_invariants("sink svg", &sink_svg.stdout);
}
