#!/usr/bin/env bash
set -euo pipefail

export RUSTUP_AUTO_INSTALL=0
export CARGO_NET_OFFLINE=true

RUN_BENCH=0
for arg in "$@"; do
  case "$arg" in
    --bench)
      RUN_BENCH=1
      ;;
    *)
      echo "FAIL: unknown argument '${arg}'; expected optional --bench" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "${SCRIPT_DIR}/.." && pwd)"
CDPATH='' cd -- "$REPO_ROOT"

RELEASE_BIN="${CARGO_TARGET_DIR:-target}/release/rope-sink-probe"

TMP_DIR=""
cleanup() {
  if [[ -n "$TMP_DIR" && -d "$TMP_DIR" ]]; then
    rm -rf "$TMP_DIR"
  fi
}
trap cleanup EXIT

echo "=== 1. Shell script syntax checks ==="
bash -n scripts/verify.sh
bash -n scripts/bench.sh

echo "=== 2. Formatting check ==="
cargo fmt --check

echo "=== 3. Active-toolchain clippy and MSRV 1.89.0 check ==="
cargo clippy --offline --locked --all-targets -- -D warnings

rustup_rc=0
command -v rustup >/dev/null 2>&1 || rustup_rc=$?
msrv_rc=1
if [[ "$rustup_rc" -eq 0 ]]; then
  msrv_rc=0
  rustup run 1.89.0 rustc --version >/dev/null 2>&1 || msrv_rc=$?
fi

if [[ "$msrv_rc" -eq 0 ]]; then
  echo "--- Running offline MSRV 1.89.0 clippy and tests ---"
  rustup run 1.89.0 cargo clippy --offline --locked --all-targets -- -D warnings
  rustup run 1.89.0 cargo test --offline --locked
elif [[ "${ROPE_SINK_PROBE_REQUIRE_MSRV:-0}" == "1" ]]; then
  echo "FAIL: required offline MSRV toolchain 1.89.0 is unavailable" >&2
  exit 1
else
  echo "--- Skipping MSRV 1.89.0 (toolchain not installed locally; set ROPE_SINK_PROBE_REQUIRE_MSRV=1 to enforce) ---"
fi

echo "=== 4. Debug and release test suites ==="
cargo test --offline --locked
cargo test --offline --locked --release

echo "=== 5. Release binary build ==="
cargo build --offline --locked --release
if [[ ! -x "$RELEASE_BIN" ]]; then
  echo "FAIL: release binary not found at ${RELEASE_BIN}" >&2
  exit 1
fi

echo "=== 6. Sound two-phase mutant kill checks (12/12) ==="
MUTANTS=(
  "mutant-d01:d01_yarn_high_freq_pi_leak"
  "mutant-d02:d02_yarn_inverted_ramp"
  "mutant-d03:d03_ntk_wrong_exponent"
  "mutant-d04:d04_softmax_missing_lse_shift"
  "mutant-d05:d05_softmax_ln_instead_of_ln1p"
  "mutant-d06:d06_subnormal_acceptance_bypass"
  "mutant-d07:d07_discrete_endpoint_ood_false_positive"
  "mutant-d08:d08_ntk_d2_div_zero"
  "mutant-llama3-band:v02_mutant_llama3_band_swap"
  "mutant-dyn-ntk-alpha:v02_mutant_dyn_ntk_static_s"
  "mutant-longrope-geo:v02_mutant_longrope_arithmetic_ramp"
  "mutant-spectral-kernel:v02_mutant_spectral_kernel_sin"
)
for pair in "${MUTANTS[@]}"; do
  feat="${pair%%:*}"
  test_name="${pair#*:}"
  # Phase A: exact discriminator passes under default features.
  cargo test --offline --locked --test discriminators "$test_name" -- --exact >/dev/null
  # Phase B: mutant build compiles cleanly.
  cargo test --offline --locked --features "$feat" --test discriminators --no-run >/dev/null 2>&1
  # Phase C: exact discriminator fails when the mutant feature is enabled.
  rc=0
  cargo test --offline --locked --features "$feat" --test discriminators "$test_name" -- --exact >/dev/null 2>&1 || rc=$?
  if [[ "$rc" -eq 0 ]]; then
    echo "FAIL: mutant ${feat} survived ${test_name}" >&2
    exit 1
  fi
  echo "  KILLED ${feat} via ${test_name} (rc=${rc})"
done

echo "=== 7. 400-digit Decimal reference oracle fixture checks ==="
python3 -I -B -O tools/reference_oracle.py --verify-fixtures tests/fixtures.json
python3 -I -B -O tools/reference_oracle.py --verify-v02-fixtures tests/v02_fixtures.json

echo "=== 8. Reproducible SVG plate byte-identity check ==="
TMP_DIR="$(mktemp -d)"
"$RELEASE_BIN" compare \
  --d 128 --base 500000 --l-train 8192 --l-ext 131072 \
  --llama3-factor 8.0 --format svg > "${TMP_DIR}/wavelength_coverage_7way.svg"
"$RELEASE_BIN" sweep \
  --d 128 --l-train 8192 \
  --l-ext-list 8192,16384,32768,65536,131072 \
  --bases 10000,500000,1000000 \
  --q-heads 32 --kv-heads 8 --layers 32 \
  --llama3-factor 8.0 \
  --methods unscaled,linear_pi,ntk_aware,yarn,llama3_smooth,dynamic_ntk,longrope \
  --format svg > "${TMP_DIR}/gqa_sweep_envelope.svg"

cmp_rc=0
cmp -s "${TMP_DIR}/wavelength_coverage_7way.svg" docs/assets/wavelength_coverage_7way.svg || cmp_rc=$?
if [[ "$cmp_rc" -ne 0 ]]; then
  echo "FAIL: docs/assets/wavelength_coverage_7way.svg does not match binary output" >&2
  exit 1
fi
cmp_rc=0
cmp -s "${TMP_DIR}/gqa_sweep_envelope.svg" docs/assets/gqa_sweep_envelope.svg || cmp_rc=$?
if [[ "$cmp_rc" -ne 0 ]]; then
  echo "FAIL: docs/assets/gqa_sweep_envelope.svg does not match binary output" >&2
  exit 1
fi

echo "=== 9. Offline package and tree hygiene check ==="
python3 -I -B - "${ROPE_SINK_PROBE_STRICT_TREE:-0}" <<'PY'
import os
import sys
import tomllib
from pathlib import Path

strict_tree = sys.argv[1] == "1"
root = Path(".")

cargo_data = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
pkg = cargo_data.get("package", {})
if pkg.get("publish") is not False:
    raise SystemExit(f"FAIL: Cargo.toml publish must be false, got {pkg.get('publish')!r}")
if pkg.get("license") != "MIT":
    raise SystemExit(f"FAIL: Cargo.toml license must be MIT, got {pkg.get('license')!r}")
if "dependencies" not in cargo_data or "dev-dependencies" not in cargo_data:
    raise SystemExit("FAIL: Cargo.toml must declare empty [dependencies] and [dev-dependencies]")

dep_keys = {
    "dependencies",
    "dev-dependencies",
    "build-dependencies",
    "dev_dependencies",
    "build_dependencies",
}
found_deps = []

def walk(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else k
            if k in dep_keys:
                if not isinstance(v, dict) or len(v) > 0:
                    found_deps.append((path, v))
            else:
                walk(v, path)

walk(cargo_data)
if found_deps:
    raise SystemExit(f"FAIL: external dependencies forbidden in Cargo.toml: {found_deps!r}")

lock_text = (root / "Cargo.lock").read_text(encoding="utf-8")
if lock_text.count("[[package]]") != 1:
    raise SystemExit(f"FAIL: Cargo.lock must contain exactly 1 package, found {lock_text.count('[[package]]')}")
if 'name = "rope-sink-probe"' not in lock_text:
    raise SystemExit("FAIL: Cargo.lock missing root package rope-sink-probe")

if (root / ".github").exists():
    raise SystemExit("FAIL: .github directory is forbidden")

if strict_tree:
    allowed = {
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
    }
    entries = {p.name for p in root.iterdir()}
    extra = sorted(entries - allowed)
    if extra:
        raise SystemExit(f"FAIL: unexpected top-level entries under strict tree mode: {extra!r}")

print("PASS: offline package hygiene verified (0 external crates, publish=false, zero .github)")
PY

if [[ "$RUN_BENCH" -eq 1 ]]; then
  echo "=== 10. Opt-in CPU benchmarks ==="
  ./scripts/bench.sh
fi

echo "PASS: rope-sink-probe offline verification complete"
