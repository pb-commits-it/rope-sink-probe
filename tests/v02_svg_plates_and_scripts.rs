mod common;

use common::{repo_root, run_cli};
use std::collections::BTreeSet;
use std::fs;
use std::process::Command;

const WAVELENGTH_PLATE_ARGS: &[&str] = &[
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
];

const SWEEP_PLATE_ARGS: &[&str] = &[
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
];

fn assert_svg_valid(label: &str, svg: &str) {
    assert!(!svg.contains('\r'), "{label}: SVG must use LF line endings");
    assert!(svg.ends_with('\n'), "{label}: SVG must end with LF");
    assert!(
        svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 540\""),
        "{label}: missing SVG 1.1 xmlns/viewBox header"
    );
    assert!(
        svg.trim_end().ends_with("</svg>"),
        "{label}: missing </svg>"
    );
    assert!(!svg.contains("<script"), "{label}: <script> forbidden");
    assert!(!svg.contains("href="), "{label}: href forbidden");
    assert!(!svg.contains("xlink:href"), "{label}: xlink:href forbidden");
    assert!(!svg.contains("NaN"), "{label}: NaN forbidden");
    assert!(!svg.contains("inf"), "{label}: inf forbidden");
    assert!(!svg.contains("-0.00"), "{label}: -0.00 forbidden");
    assert!(
        svg.contains("width=\"960.00\"") && svg.contains("height=\"540.00\""),
        "{label}: expected fixed-precision {{:.2}} SVG coordinates"
    );
}

#[test]
fn v02_svg_plates_valid_and_deterministic() {
    let root = repo_root();
    let plates: &[(&str, &str, &[&str])] = &[
        (
            "wavelength_coverage_7way.svg",
            "docs/assets/wavelength_coverage_7way.svg",
            WAVELENGTH_PLATE_ARGS,
        ),
        (
            "gqa_sweep_envelope.svg",
            "docs/assets/gqa_sweep_envelope.svg",
            SWEEP_PLATE_ARGS,
        ),
    ];

    let strict_plates = std::env::var("ROPE_SINK_PROBE_STRICT_PLATES").as_deref() == Ok("1");

    for &(label, rel_path, args) in plates {
        let committed = fs::read_to_string(root.join(rel_path))
            .unwrap_or_else(|e| panic!("failed to read {rel_path}: {e}"));
        assert_svg_valid(&format!("committed {label}"), &committed);

        let run1 = run_cli(args, None);
        assert_eq!(run1.code, 0, "fresh {label} run1 failed: {}", run1.stderr);
        assert!(run1.stderr.is_empty());
        assert_svg_valid(&format!("fresh {label}"), &run1.stdout);

        let run2 = run_cli(args, None);
        assert_eq!(run2.code, 0, "fresh {label} run2 failed: {}", run2.stderr);
        assert_eq!(
            run1.stdout, run2.stdout,
            "same-host binary SVG emission must be byte-identical across repeated runs ({label})"
        );

        if strict_plates {
            assert_eq!(
                run1.stdout, committed,
                "ROPE_SINK_PROBE_STRICT_PLATES=1: freshly emitted {label} differs from {rel_path}"
            );
        }
    }
}

#[test]
fn v02_scripts_syntax_and_offline_contract() {
    let root = repo_root();
    for rel in ["scripts/verify.sh", "scripts/bench.sh"] {
        let path = root.join(rel);
        assert!(path.is_file(), "missing script {rel}");
        let text = fs::read_to_string(&path).expect("read script");
        assert!(
            text.contains("set -euo pipefail"),
            "{rel} must enable set -euo pipefail"
        );
        assert!(
            text.contains("RUSTUP_AUTO_INSTALL=0"),
            "{rel} must export RUSTUP_AUTO_INSTALL=0"
        );
        assert!(
            text.contains("CARGO_NET_OFFLINE=true"),
            "{rel} must export CARGO_NET_OFFLINE=true"
        );
        for banned in ["curl ", "wget ", "git clone", "http://", "https://"] {
            assert!(
                !text.contains(banned),
                "{rel} must not contain network command or URL `{banned}`"
            );
        }

        let status = Command::new("bash")
            .arg("-n")
            .arg(&path)
            .status()
            .expect("run bash -n");
        assert!(status.success(), "bash -n failed for {rel}");
    }
}

#[test]
fn v02_opt_in_strict_tree_allowlist() {
    if std::env::var("ROPE_SINK_PROBE_STRICT_TREE").as_deref() != Ok("1") {
        return;
    }
    let root = repo_root();
    let allowed: BTreeSet<&str> = [
        ".git",
        ".gitignore",
        "Cargo.toml",
        "Cargo.lock",
        "LICENSE",
        "README.md",
        "src",
        "tests",
        "tools",
        "scripts",
        "docs",
        "target",
    ]
    .into_iter()
    .collect();

    let mut unexpected = Vec::new();
    for entry in fs::read_dir(&root).expect("read repo root") {
        let entry = entry.expect("dir entry");
        let name = entry.file_name().to_string_lossy().into_owned();
        if !allowed.contains(name.as_str()) {
            unexpected.push(name);
        }
    }
    assert!(
        unexpected.is_empty(),
        "ROPE_SINK_PROBE_STRICT_TREE=1: unexpected top-level entries: {unexpected:?}"
    );
}
