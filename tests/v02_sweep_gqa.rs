mod common;

use common::{parse_strict_output_json, run_cli, TJson};

#[test]
fn v02_sweep_flag_and_json_byte_identical_and_topologies() {
    let flag_out = run_cli(
        &[
            "sweep",
            "--d",
            "128",
            "--l-train",
            "8192",
            "--l-ext-list",
            "32768,8192",
            "--bases",
            "500000,10000",
            "--q-heads",
            "32",
            "--kv-heads",
            "8",
            "--layers",
            "32",
            "--kv-bytes",
            "2",
        ],
        None,
    );
    assert_eq!(flag_out.code, 0, "sweep flag failed: {}", flag_out.stderr);
    assert!(flag_out.stderr.is_empty());

    let json_payload = r#"{"d":128,"l_train":8192,"l_ext_values":[8192,32768],"bases":[10000.0,500000.0],"num_query_heads":32,"num_kv_heads":8,"num_layers":32,"kv_bytes_per_elem":2}"#;
    let json_out = run_cli(&["sweep", "--input", "-"], Some(json_payload.as_bytes()));
    assert_eq!(json_out.code, 0, "sweep json failed: {}", json_out.stderr);
    assert_eq!(
        flag_out.stdout, json_out.stdout,
        "flag mode and JSON mode sweep outputs must be byte-identical"
    );

    let doc = parse_strict_output_json(&flag_out.stdout);
    assert_eq!(
        doc.req("schema_version").as_str(),
        "rope-sink-probe-sweep-v1"
    );
    let arch = doc.req("config").req("architecture");
    assert_eq!(arch.req("attention_topology").as_str(), "gqa");
    assert_eq!(arch.req("gqa_group_size").as_u64(), 4);
    // 2 * 32 layers * 8 kv_heads * 128 d * 2 bytes = 131_072 bytes/token
    assert_eq!(arch.req("kv_cache_bytes_per_token").as_u64(), 131_072);
    let cells = doc.req("cells").as_arr();
    assert_eq!(cells.len(), 16);
    assert_eq!(cells[0].req("l_ext").as_u64(), 8192);
    assert_eq!(cells[0].req("kv_cache_bytes").as_u64(), 131_072 * 8192);

    // MHA topology (q=32, kv=32) and MQA topology (q=32, kv=1)
    for (kv, expected_topo, expected_group) in [(32, "mha", 1), (1, "mqa", 32)] {
        let kv_s = kv.to_string();
        let out = run_cli(
            &[
                "sweep",
                "--d",
                "64",
                "--l-train",
                "2048",
                "--l-ext-list",
                "2048",
                "--bases",
                "10000",
                "--q-heads",
                "32",
                "--kv-heads",
                &kv_s,
                "--layers",
                "16",
                "--kv-bytes",
                "4",
            ],
            None,
        );
        assert_eq!(
            out.code, 0,
            "topology {expected_topo} failed: {}",
            out.stderr
        );
        let d = parse_strict_output_json(&out.stdout);
        let a = d.req("config").req("architecture");
        assert_eq!(a.req("attention_topology").as_str(), expected_topo);
        assert_eq!(a.req("gqa_group_size").as_u64(), expected_group);
        let expected_bpt = 2 * 16 * kv * 64 * 4;
        assert_eq!(a.req("kv_cache_bytes_per_token").as_u64(), expected_bpt);
    }

    // Table format smoke test
    let tbl_out = run_cli(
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
            "--methods",
            "all",
            "--format",
            "table",
        ],
        None,
    );
    assert_eq!(tbl_out.code, 0);
    assert!(tbl_out.stdout.contains("llama3_smooth"));
    assert!(tbl_out.stdout.contains("aff_q_pr"));
}

#[test]
fn v02_sweep_union_anomalous_pair_count_and_zero_passing_nulls() {
    // d=64, base=10000, L_train=2, L_ext=4, stride=8, ntk_aware has overlapping OOD/Nyquist/collapse:
    // union anomalous_pair_count == 31 (not summed 37), affected_q_head_pairs == 31 * 32 == 992.
    let out = run_cli(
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
            "--q-heads",
            "32",
            "--kv-heads",
            "8",
            "--methods",
            "ntk_aware",
            "--strict",
        ],
        None,
    );
    assert_eq!(out.code, 1, "uncovered l_ext must trigger --strict exit 1");
    let doc = parse_strict_output_json(&out.stdout);
    let cell = &doc.req("cells").as_arr()[0];
    let ood = cell.req("ood_pair_count").as_u64();
    let col = cell.req("collapse_pair_count").as_u64();
    let nyq = cell.req("nyquist_pair_count").as_u64();
    assert_eq!(ood + col + nyq, 37, "expected summed counts == 37");
    assert_eq!(
        cell.req("anomalous_pair_count").as_u64(),
        31,
        "anomalous_pair_count must be union (31), never double-counted sum (37)"
    );
    assert_eq!(cell.req("affected_q_head_pairs").as_u64(), 31 * 32);
    assert!(!cell.req("passes_policy").as_bool());

    // Zero-passing sweep emits nulls for recommended_cell and max_safe_l_ext_*.
    let sum = doc.req("summary");
    assert_eq!(sum.req("passing_cells").as_u64(), 0);
    assert_eq!(sum.req("failing_cells").as_u64(), 1);
    assert_eq!(sum.req("uncovered_l_ext_values").as_u64_vec(), vec![4]);
    assert_eq!(sum.req("max_safe_l_ext_overall"), &TJson::Null);
    assert_eq!(
        sum.req("max_safe_l_ext_by_method").req("ntk_aware"),
        &TJson::Null
    );
    assert_eq!(sum.req("recommended_cell"), &TJson::Null);
}

#[test]
fn v02_sweep_strict_covered_and_validation_errors() {
    // Fully covered sweep exits 0 under --strict.
    let ok = run_cli(
        &[
            "sweep",
            "--d",
            "128",
            "--l-train",
            "8192",
            "--l-ext-list",
            "8192,32768",
            "--bases",
            "500000",
            "--methods",
            "yarn,llama3_smooth",
            "--strict",
        ],
        None,
    );
    assert_eq!(
        ok.code, 0,
        "fully covered sweep must exit 0 under --strict: {}",
        ok.stderr
    );
    let doc = parse_strict_output_json(&ok.stdout);
    assert!(doc
        .req("summary")
        .req("uncovered_l_ext_values")
        .as_arr()
        .is_empty());
    assert_eq!(
        doc.req("summary").req("max_safe_l_ext_overall").as_u64(),
        32768
    );

    // Invalid GQA geometry (32 not divisible by 7)
    let bad_gqa = run_cli(
        &[
            "sweep",
            "--d",
            "128",
            "--l-train",
            "8192",
            "--l-ext-list",
            "8192",
            "--bases",
            "10000",
            "--q-heads",
            "32",
            "--kv-heads",
            "7",
        ],
        None,
    );
    assert_eq!(bad_gqa.code, 2);
    assert_eq!(
        parse_strict_output_json(&bad_gqa.stderr)
            .req("error_code")
            .as_str(),
        "INVALID_GQA_GEOMETRY"
    );

    // Grid > 512 cells: 16 l_ext * 9 bases * 4 methods = 576 > 512
    let l_exts = (0..16)
        .map(|k| (8192 + k * 1024).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let bases = (0..9)
        .map(|k| format!("{}", 10_000 + k * 10_000))
        .collect::<Vec<_>>()
        .join(",");
    let payload_big =
        format!(r#"{{"d":128,"l_train":8192,"l_ext_values":[{l_exts}],"bases":[{bases}]}}"#);
    let big = run_cli(&["sweep", "--input", "-"], Some(payload_big.as_bytes()));
    assert_eq!(big.code, 2);
    assert_eq!(
        parse_strict_output_json(&big.stderr)
            .req("error_code")
            .as_str(),
        "SWEEP_GRID_TOO_LARGE"
    );

    // Invalid sweep spec (max_kv_cache_mib == 0.0)
    let bad_kv_cap = run_cli(
        &[
            "sweep",
            "--d",
            "128",
            "--l-train",
            "8192",
            "--l-ext-list",
            "8192",
            "--bases",
            "10000",
            "--max-kv-mib",
            "0.0",
        ],
        None,
    );
    assert_eq!(bad_kv_cap.code, 2);
    assert_eq!(
        parse_strict_output_json(&bad_kv_cap.stderr)
            .req("error_code")
            .as_str(),
        "INVALID_SWEEP_SPEC"
    );

    // Mixing --input with inline sweep flag -> INVALID_CLI_ARGS
    let mix = run_cli(&["sweep", "--input", "-", "--d", "128"], None);
    assert_eq!(mix.code, 2);
    assert_eq!(
        parse_strict_output_json(&mix.stderr)
            .req("error_code")
            .as_str(),
        "INVALID_CLI_ARGS"
    );
}
