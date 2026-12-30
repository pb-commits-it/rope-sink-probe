#![forbid(unsafe_code)]

mod common;

use common::parse_fixture_json;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn manifest_root() -> PathBuf {
    PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR must be set at runtime"),
    )
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "__pycache__")
            {
                continue;
            }
            collect_files_recursive(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn collect_product_files(root: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for rel in [
        ".gitignore",
        "Cargo.toml",
        "Cargo.lock",
        "README.md",
        "LICENSE",
    ] {
        let p = root.join(rel);
        if p.is_file() {
            files.push(p);
        }
    }
    for rel_dir in ["src", "tests", "tools"] {
        let d = root.join(rel_dir);
        if d.is_dir() {
            collect_files_recursive(&d, &mut files);
        }
    }
    files
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn build_word_tokens() -> Vec<String> {
    let mut tokens = Vec::new();
    tokens.push(format!("{}{}", 'R', 1));
    for n in 1..=7_u8 {
        tokens.push(format!("{}{n}", 'C'));
    }
    for n in 1..=8_u8 {
        tokens.push(format!("{}{n}", 'S'));
    }
    for n in 1..=5_u8 {
        tokens.push(format!("{}{n}", 'E'));
    }
    tokens.push(format!("{}{}", 'F', 9));
    tokens.push(format!("{}{}", 'F', 10));
    tokens.push(format!("{}{}", 'B', 1));
    for n in 1..=20_u8 {
        tokens.push(format!("{}{n:02}", "AC"));
    }
    tokens.push(format!("{}{}{}", 'C', 2, "Context"));
    tokens.push(format!("{}_{}{}", "check_float", 'c', 2));
    tokens.push(format!("{}_{}{}", "assert_float", 'c', 2));
    tokens.push(format!("{}_{}{}", "_check_float", 'c', 2));
    tokens
}

fn build_identifier_prefixes() -> Vec<String> {
    let mut prefixes = Vec::new();
    for n in 1..=20_u8 {
        prefixes.push(format!("{}{n:02}_", "ac"));
    }
    for n in 1..=7_u8 {
        prefixes.push(format!("{}{n}_", 'c'));
    }
    for n in 1..=8_u8 {
        prefixes.push(format!("{}{n}_", 's'));
    }
    prefixes.push(format!("{}{}_", 'f', 9));
    prefixes.push(format!("{}{}_", 'b', 1));
    prefixes
}

fn build_identifier_infixes() -> Vec<String> {
    let mut infixes = Vec::new();
    for n in 1..=7_u8 {
        infixes.push(format!("_{}{n}_", 'c'));
    }
    for n in 1..=5_u8 {
        infixes.push(format!("_{}{n}_", 'e'));
    }
    infixes
}

fn build_case_insensitive_phrases() -> Vec<String> {
    vec![["approved", "packet"].join(" ")]
}

fn find_line_violations(
    line: &str,
    word_tokens: &[String],
    id_prefixes: &[String],
    id_infixes: &[String],
    ci_phrases: &[String],
    ci_word_tokens: &[String],
    unicode_control_token: &str,
) -> Vec<String> {
    let mut matched = Vec::new();
    let bytes = line.as_bytes();

    for tok in word_tokens {
        let mut search_from = 0;
        while let Some(rel_idx) = line[search_from..].find(tok.as_str()) {
            let start = search_from + rel_idx;
            let end = start + tok.len();
            let prev_ok = start == 0 || !is_word_byte(bytes[start - 1]);
            let next_ok = end == bytes.len() || !is_word_byte(bytes[end]);
            if prev_ok && next_ok {
                let is_allowed_control_block = tok == unicode_control_token
                    && (line[end..].starts_with(" (0x80") || line[end..].starts_with(" CSI"));
                if !is_allowed_control_block {
                    matched.push(tok.clone());
                    break;
                }
            }
            search_from = start + 1;
        }
    }

    for pref in id_prefixes {
        let mut search_from = 0;
        while let Some(rel_idx) = line[search_from..].find(pref.as_str()) {
            let start = search_from + rel_idx;
            let prev_ok = start == 0 || !is_word_byte(bytes[start - 1]);
            if prev_ok {
                matched.push(pref.clone());
                break;
            }
            search_from = start + 1;
        }
    }

    for inf in id_infixes {
        if line.contains(inf.as_str()) {
            matched.push(inf.clone());
        }
    }

    let lower = line.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    for phrase in ci_phrases {
        if lower.contains(phrase.as_str()) {
            matched.push(phrase.clone());
        }
    }
    for tok in ci_word_tokens {
        let mut search_from = 0;
        while let Some(rel_idx) = lower[search_from..].find(tok.as_str()) {
            let start = search_from + rel_idx;
            let end = start + tok.len();
            let prev_ok = start == 0 || !is_word_byte(lower_bytes[start - 1]);
            let next_ok = end == lower_bytes.len() || !is_word_byte(lower_bytes[end]);
            if prev_ok && next_ok {
                matched.push(tok.clone());
                break;
            }
            search_from = start + 1;
        }
    }

    matched
}

#[test]
fn fixtures_have_no_internal_catalog_id() {
    let root = manifest_root();
    let raw = fs::read_to_string(root.join("tests/fixtures.json")).expect("read fixtures.json");
    let fixtures = parse_fixture_json(&raw);
    let catalog_key = ["catalog", "id"].join("_");
    let catalog_value = format!("#{:03}", 9);

    assert!(
        fixtures.get(&catalog_key).is_none(),
        "tests/fixtures.json must not contain internal `{catalog_key}` field"
    );
    assert!(
        !raw.contains(&catalog_value),
        "tests/fixtures.json must not contain internal catalog marker `{catalog_value}`"
    );
}

#[test]
fn no_internal_review_process_tokens_in_repo() {
    let root = manifest_root();
    let files = collect_product_files(&root);
    assert!(
        files.iter().any(|p| p == &root.join("src/lib.rs")),
        "expected collected product files under {} to include src/lib.rs",
        root.display()
    );
    let word_tokens = build_word_tokens();
    let id_prefixes = build_identifier_prefixes();
    let id_infixes = build_identifier_infixes();
    let ci_phrases = build_case_insensitive_phrases();
    let ci_word_tokens = vec![["catalog", "id"].join("_")];
    let unicode_control_token = format!("{}{}", 'C', 1);

    let mut violations_by_file: BTreeMap<String, Vec<(usize, Vec<String>, String)>> =
        BTreeMap::new();

    for path in files {
        let rel = path
            .strip_prefix(&root)
            .expect("strip manifest root")
            .to_string_lossy()
            .into_owned();
        let text =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for (idx, line) in text.lines().enumerate() {
            let hits = find_line_violations(
                line,
                &word_tokens,
                &id_prefixes,
                &id_infixes,
                &ci_phrases,
                &ci_word_tokens,
                &unicode_control_token,
            );
            if !hits.is_empty() {
                violations_by_file.entry(rel.clone()).or_default().push((
                    idx + 1,
                    hits,
                    line.trim().to_string(),
                ));
            }
        }
    }

    if !violations_by_file.is_empty() {
        let file_count = violations_by_file.len();
        let line_count: usize = violations_by_file.values().map(Vec::len).sum();
        let mut report = format!(
            "found internal review-process tokens across {file_count} files ({line_count} lines):\n"
        );
        for (rel, entries) in &violations_by_file {
            report.push_str(&format!("  {rel} ({} lines):\n", entries.len()));
            for (lineno, hits, snippet) in entries {
                report.push_str(&format!("    L{lineno} [{hits:?}]: {snippet}\n"));
            }
        }
        panic!("{report}");
    }
}

#[test]
fn no_github_workflows_directory() {
    let root = manifest_root();
    assert!(
        !root.join(".github").exists(),
        "repository must not contain a .github directory"
    );
}

#[test]
fn license_and_zero_dependency_compatibility() {
    let root = manifest_root();

    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let mut section = String::new();
    let mut has_mit_license_field = false;
    let mut saw_dependencies = false;
    let mut saw_dev_dependencies = false;
    let mut dependency_entries = Vec::new();

    for raw_line in cargo_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_string();
            if section == "dependencies" {
                saw_dependencies = true;
            } else if section == "dev-dependencies" {
                saw_dev_dependencies = true;
            }
            continue;
        }
        if section == "package" && line == r#"license = "MIT""# {
            has_mit_license_field = true;
        }
        if section == "dependencies"
            || section == "dev-dependencies"
            || section == "build-dependencies"
            || section.ends_with(".dependencies")
            || section.ends_with(".dev-dependencies")
            || section.ends_with(".build-dependencies")
        {
            dependency_entries.push(format!("[{section}] {line}"));
        }
    }

    assert!(
        saw_dependencies,
        "Cargo.toml must declare [dependencies] section"
    );
    assert!(
        saw_dev_dependencies,
        "Cargo.toml must declare [dev-dependencies] section"
    );
    assert!(
        dependency_entries.is_empty(),
        "Cargo.toml must have zero external dependencies, found: {dependency_entries:?}"
    );
    assert!(
        has_mit_license_field,
        "Cargo.toml [package] must declare license = \"MIT\""
    );

    let cargo_lock = fs::read_to_string(root.join("Cargo.lock")).expect("read Cargo.lock");
    let mut lock_packages = Vec::new();
    let mut in_package = false;
    for raw_line in cargo_lock.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            in_package = true;
            continue;
        }
        if line.starts_with('[') {
            in_package = false;
            continue;
        }
        if in_package {
            if let Some(rest) = line.strip_prefix("name = \"") {
                if let Some(name) = rest.strip_suffix('"') {
                    lock_packages.push(name.to_string());
                }
            }
        }
    }
    assert_eq!(
        lock_packages,
        vec!["rope-sink-probe".to_string()],
        "Cargo.lock must contain only package \"rope-sink-probe\""
    );

    let license_path = root.join("LICENSE");
    assert!(
        license_path.is_file(),
        "root LICENSE file must exist at {}",
        license_path.display()
    );
    let license_text = fs::read_to_string(&license_path).expect("read LICENSE");
    assert!(
        license_text.contains("MIT License"),
        "LICENSE must contain standard MIT License header"
    );
    assert!(
        license_text.contains("Copyright (c) 2026 pb-commits-it"),
        "LICENSE must include copyright holder line"
    );
}
