# rope-sink-probe

Offline, deterministic, zero-dependency Rust 2021 diagnostic library and CLI (`#![forbid(unsafe_code)]`) for:

1. **RoPE frequency-band wavelength coverage & scaling diagnostics** across **Unscaled RoPE**, **Linear Position Interpolation (PI)**, **NTK-aware base scaling**, and **YaRN ramp interpolation** in IEEE-754 `f64`.
2. **Per-pair aliasing, OOD phase extrapolation, and phase-resolution collision detection** (`unseen_base_wavelength`, `ood_phase_extrapolated`, `nyquist_aliased`, `below_min_phase_sep`, `compression_induced_collapse`, `inherently_sub_threshold`, exact `folded_alias_rad`).
3. **Synthetic attention-sink concentration diagnostics** on bounded logit rows using max-shifted `ln_1p(S_rest)` softmax for Shannon entropy, normalized entropy, effective attention support, top-1 mass, and position-0 sink mass.

## Explicit Non-Goals

- No GPU/CUDA code or tensor runtimes.
- No model-weight, tokenizer, GGUF, safetensors, or checkpoint loading.
- No language-model perplexity claims or estimates.
- Zero external crates (`[dependencies]` empty), zero `unsafe`, zero network I/O, zero subprocesses in the binary, and zero filesystem writes.

## Mathematical Conventions & Notes

### YaRN Ramp Convention

`rope-sink-probe` implements the Peng et al. (2023) paper's continuous ramp linear in training rotation count `r = L_train / lambda_i` over `[alpha, beta]` (default `alpha = 1.0`, `beta = 32.0`):

```text
gamma(r) = 0.0                          if r < alpha   (low_freq_interpolated)
gamma(r) = 1.0                          if r > beta    (high_freq_unscaled)
gamma(r) = (r - alpha) / (beta - alpha) otherwise      (mid_freq_ramp)
theta_eff = (1 - gamma) * (theta / s) + gamma * theta
```

Note that reference and Hugging Face `rope_type="yarn"` implementations instead compute integer floor/ceil correction dimensions (`find_correction_range`) and ramp linearly over dimension index `i`. Mid-band `effective_theta` values therefore follow the continuous paper formulation and will intentionally differ from index-ramped `find_correction_range` implementations.

### NTK-Aware Intermediate OOD Leakage

Under NTK-aware base scaling (`base_ntk = base * s^(d / (d - 2))`, valid for `d >= 4`), the window phase excursion ratio is `rho_i = s^(1 - 2i / (d - 2))`, which equals `1.0` only at the final pair `i = d/2 - 1`. Whenever a configuration has two or more training-incomplete pairs (`lambda_i > L_train`) — for example `d = 8, base = 1e6, L_train = 2048` (pairs `2, 3`) or `d = 16, base = 10000, L_train = 2048` (pairs `6, 7`) — every earlier unseen pair retains `rho_i > 1.0` and triggers `ood_phase_extrapolated = true`.

### Numerical Policy

- **Canonical evaluation order:** `base_theta = base.powf(-2.0 * (i as f64) / (d as f64))`, `folded_alias_rad = if delta_phi <= PI { delta_phi } else { (((delta_phi + PI).rem_euclid(2.0 * PI)) - PI).abs() }`.
- **OOD threshold:** `unseen_base_wavelength && (phase_excursion_ratio > 1.0 + 1e-12)`. The `1e-12` margin absorbs `1-2 ULP` cross-platform `libm` rounding jitter on exact `1/s` pairs and masks excursions with `rho - 1 <= 1e-12`.
- **Input float hygiene:** JSON numbers and CLI float flags share the RFC 8259 number grammar and reject `NaN`, `Infinity`, overflow to `+/-Inf` (`1e400`), subnormals (`1e-310`), and nonzero-mantissa underflows to zero (`1e-400`), while accepting zero-mantissa forms (`0e-400`, `0.0e10`, `-0.0`) as `+0.0`. Integer fields strictly reject float or exponent tokens (`8.0`, `8.5`, `1e3`).
- **Output float hygiene:** Subnormal scaled logits (`logit_scale * z_j`), subnormal `exp` intermediates (`u_j < -708.3964`), subnormal outputs (e.g., cancellation `max_logit + ln_s`), and `-0.0` are flushed to `+0.0`. Non-finite results return `NON_FINITE_OUTPUT` (exit `2`) without panicking.
- **Uniform-row bounds:** On binary64 uniform rows (e.g. `n = 8`, where `p_j = 0.12500000000000003` and raw `H` exceeds `ln(8)` by 1 ULP), emitted `entropy_nats`, `normalized_entropy`, and `effective_support` are clamped to `[0, ln(n)]`, `[0, 1]`, and `[1, n]` respectively.

## CLI Usage

```text
rope-sink-probe analyze --input <FILE|-> [--format json|table] [--strict]
rope-sink-probe rope    --d <N> --base <F> --l-train <N> --l-ext <N>
                        [--alpha <F>] [--beta <F>] [--min-phase-sep <F>]
                        [--stride <N>] [--methods <csv>] [--format json|table] [--strict]
rope-sink-probe sink    --input <FILE|-> [--format json|table] [--strict]
```

### Input Schemas

- `analyze`: JSON object with required keys `d`, `base`, `l_train`, `l_ext`; optional keys `name`, `alpha` (`1.0`), `beta` (`32.0`), `min_phase_sep` (`0.08`), `position_stride` (`1`), `methods` (`["unscaled","linear_pi","ntk_aware","yarn"]`), `rows` (`[]`, up to `256`). Unknown keys and duplicate keys are rejected. `alpha` and `beta` are always validated even when `yarn` is omitted from `methods`.
- `sink`: JSON object with required key `rows` (`1..=256` row objects) and optional key `name`. Each row has required `row_id` (`^[A-Za-z0-9._-]{1,64}$`) and `logits` (`1..=4096`, `|z_j| <= 1e6`), plus optional `logit_scale` (`1.0`, `[1e-6, 1e3]`), `sink_mass_threshold` (`0.50`, `(0.0, 1.0]`), and `sink_norm_entropy_threshold` (`0.50`, `[0.0, 1.0]`).

### Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Valid analysis completed (and zero anomalies under `--strict`). |
| `1` | Valid analysis completed under `--strict` with at least one anomaly (`ood_phase_extrapolated`, `compression_induced_collapse`, `nyquist_aliased`, or `top1_sink_flag`). |
| `2` | Invalid CLI args (including non-UTF-8 argv), invalid UTF-8 input, JSON syntax/depth/key/schema error, parameter or resource cap violation, or float hygiene failure. Structured JSON error on `stderr`. |
| `3` | Input file open/read error or broken output pipe (`EPIPE`). Structured JSON error on `stderr`. |

## Resource Bounds & Measured Footprint

Hard caps enforced before computation: input `<= 1 MiB` (`1,048,576` bytes), JSON depth `<= 16`, object keys `<= 64`, strings `<= 256` bytes, CLI args `<= 64` (each `<= 256` bytes), `2 <= d <= 4096` (even, `>= 4` for `ntk_aware`), `1.0 < base <= 1e12`, `2 <= l_train <= 2^24`, `l_train <= l_ext <= 2^26`, `1 <= s <= 1024`, `1 <= position_stride <= 64`, `rows <= 256`, `logits.len() <= 4096`, `|z| <= 1e6`.

Measured on the `--release` binary (x86_64 Linux, streaming output via `BufWriter` after freeing the input string and JSON DOM):

- **RoPE upper cap corner** (`d = 4096, base = 1e12, L_train = 65536, L_ext = 67108864, stride = 64`, all 4 methods): `3.74 MiB` peak RSS (`3,832 KiB`), `8.7 ms` wall time.
- **Dense ~1 MiB sink payload** (`1,043,967` bytes, `127` rows x `4,096` logits = `520,192` logits): `19.81 MiB` peak RSS (`20,284 KiB`), `70.6 ms` wall time.

## Build & Verification

```bash
cargo fmt --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked
cargo test --offline --locked --release
cargo build --offline --locked --release
python3 tools/reference_oracle.py --verify-fixtures tests/fixtures.json
```

## License

MIT License. See [LICENSE](LICENSE).
