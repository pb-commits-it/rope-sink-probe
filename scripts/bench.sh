#!/usr/bin/env bash
set -euo pipefail

export RUSTUP_AUTO_INSTALL=0
export CARGO_NET_OFFLINE=true

MAX_MS=""
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --max-ms)
      if [[ "$#" -lt 2 ]]; then
        echo "FAIL: --max-ms requires an integer millisecond ceiling" >&2
        exit 2
      fi
      MAX_MS="$2"
      shift 2
      ;;
    --max-ms=*)
      MAX_MS="${1#*=}"
      shift
      ;;
    *)
      echo "FAIL: unknown argument '$1'; expected optional --max-ms <N>" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(CDPATH='' cd -- "${SCRIPT_DIR}/.." && pwd)"
CDPATH='' cd -- "$REPO_ROOT"

cargo build --offline --locked --release --quiet
RELEASE_BIN="${CARGO_TARGET_DIR:-target}/release/rope-sink-probe"
if [[ ! -x "$RELEASE_BIN" ]]; then
  echo "FAIL: release binary not found at ${RELEASE_BIN}" >&2
  exit 1
fi

python3 -I -B - "$RELEASE_BIN" "$MAX_MS" <<'PY'
import json
import resource
import subprocess
import sys
import time

bin_path = sys.argv[1]
max_ms_raw = sys.argv[2]
max_ms = float(max_ms_raw) if max_ms_raw else None


def run_bench(name: str, args: list[str], stdin_bytes: bytes | None = None) -> dict:
    t0 = time.perf_counter()
    proc = subprocess.run([bin_path, *args], input=stdin_bytes, capture_output=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise SystemExit(
            f"FAIL: benchmark '{name}' exited {proc.returncode}: {proc.stderr.decode('utf-8', errors='replace')}"
        )
    return {
        "name": name,
        "wall_ms": round(elapsed_ms, 3),
        "stdout_bytes": len(proc.stdout),
    }


spectral_payload = json.dumps(
    {
        "d": 128,
        "base": 500000.0,
        "l_train": 8192,
        "l_ext": 131072,
        "llama3_factor": 8.0,
        "lag_samples": 2048,
        "methods": [
            "unscaled",
            "linear_pi",
            "ntk_aware",
            "yarn",
            "llama3_smooth",
            "dynamic_ntk",
            "longrope",
        ],
        "rows": [
            {"row_id": f"row_{i:02d}", "logits": [0.0] * 64}
            for i in range(64)
        ],
    },
    separators=(",", ":"),
).encode("utf-8")

sweep_payload = json.dumps(
    {
        "d": 128,
        "l_train": 8192,
        "l_ext_values": [8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576],
        "bases": [10000.0, 50000.0, 100000.0, 250000.0, 500000.0, 1000000.0, 2000000.0, 5000000.0, 10000000.0],
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "num_layers": 32,
        "kv_bytes_per_elem": 2,
        "llama3_factor": 8.0,
        "methods": [
            "unscaled",
            "linear_pi",
            "ntk_aware",
            "yarn",
            "llama3_smooth",
            "dynamic_ntk",
            "longrope",
        ],
    },
    separators=(",", ":"),
).encode("utf-8")

results = [
    run_bench(
        "rope_7way_cap_corner_d4096",
        [
            "rope",
            "--d", "4096",
            "--base", "1e12",
            "--l-train", "65536",
            "--l-ext", "67108864",
            "--stride", "64",
            "--methods", "all",
        ],
    ),
    run_bench(
        "spectral_d128_2048lags_7methods_64rows",
        ["spectral", "--input", "-"],
        spectral_payload,
    ),
    run_bench(
        "sweep_504cells_gqa_32q_8kv",
        ["sweep", "--input", "-"],
        sweep_payload,
    ),
    run_bench(
        "compare_d128_7way_svg",
        [
            "compare",
            "--d", "128",
            "--base", "500000",
            "--l-train", "8192",
            "--l-ext", "131072",
            "--llama3-factor", "8.0",
            "--format", "svg",
        ],
    ),
    run_bench(
        "compare_d128_7way_sarif",
        [
            "compare",
            "--d", "128",
            "--base", "500000",
            "--l-train", "8192",
            "--l-ext", "131072",
            "--llama3-factor", "8.0",
            "--format", "sarif",
        ],
    ),
    run_bench(
        "compare_d128_7way_csv",
        [
            "compare",
            "--d", "128",
            "--base", "500000",
            "--l-train", "8192",
            "--l-ext", "131072",
            "--llama3-factor", "8.0",
            "--format", "csv",
        ],
    ),
    run_bench(
        "rope_d4096_cap_corner_svg",
        [
            "rope",
            "--d", "4096",
            "--base", "1e12",
            "--l-train", "65536",
            "--l-ext", "67108864",
            "--stride", "64",
            "--methods", "all",
            "--format", "svg",
        ],
    ),
]

ru = resource.getrusage(resource.RUSAGE_CHILDREN)
if sys.platform == "darwin":
    peak_rss_mib = ru.ru_maxrss / (1024.0 * 1024.0)
else:
    peak_rss_mib = ru.ru_maxrss / 1024.0

total_wall_ms = round(sum(r["wall_ms"] for r in results), 3)
summary = {
    "schema_version": "rope-sink-probe-bench-v1",
    "platform": sys.platform,
    "peak_child_rss_mib": round(peak_rss_mib, 3),
    "total_wall_ms": total_wall_ms,
    "benchmarks": results,
}
print(json.dumps(summary, indent=2, allow_nan=False))

if max_ms is not None and total_wall_ms > max_ms:
    raise SystemExit(
        f"FAIL: total benchmark wall time {total_wall_ms:.3f} ms exceeded --max-ms {max_ms:.3f}"
    )
PY
