# rope-sink-probe

Offline, deterministic, zero-dependency Rust 2021 diagnostic library and CLI (`#![forbid(unsafe_code)]`, MSRV `1.89`) for:

1. **RoPE frequency-band wavelength coverage & scaling diagnostics** across seven production schedules in IEEE-754 `f64`: **Unscaled RoPE**, **Linear Position Interpolation (PI)**, **NTK-aware base scaling**, **YaRN ramp interpolation**, **Llama-3 smooth wavelength-ratio scaling**, **Dynamic NTK**, and **LongRoPE**, plus cross-schedule Pareto frontier ranking (`compare`).
2. **Per-pair aliasing, OOD phase extrapolation, and phase-resolution collision detection** (`unseen_base_wavelength`, `ood_phase_extrapolated`, `nyquist_aliased`, `below_min_phase_sep`, `compression_induced_collapse`, `inherently_sub_threshold`, exact `folded_alias_rad`).
3. **Positional collision & spectral energy diagnostics** (`spectral`): RoPE relative-position inner-product kernel `K(lag)`, measured main-lobe exclusion (with optional `mainlobe_radius` override), cancellation-free half-angle `effective_spectral_rank`, band energy decomposition, and causal RoPE-coupled attention-sink concentration (HHI, Renyi-2 entropy, top-1/top-2 logit gap).
4. **Multi-head / Grouped-Query-Attention (GQA) context-extension sweep planner** (`sweep`): bounded Cartesian sweeps across target context lengths, bases, and schedules with KV-cache memory footprints, deduplicated union anomaly counts, policy budgets, and deterministic winner recommendation.
5. **Deterministic multi-format emission** (`json`, `table`, `csv`, `sarif`, `svg`) streamed to `stdout` with zero external crates.

![RoPE 7-Way Wavelength Coverage & Adjacent Phase Separation](docs/assets/wavelength_coverage_7way.svg)

![GQA Context-Extension Safe Envelope & KV-Cache Scaling](docs/assets/gqa_sweep_envelope.svg)

## Explicit Non-Goals

- No GPU/CUDA code or tensor runtimes.
- No model-weight, tokenizer, GGUF, safetensors, or checkpoint loading.
- No language-model perplexity claims or estimates.
- Zero external crates (`[dependencies]` and `[dev-dependencies]` empty), zero `unsafe`, zero network I/O, zero subprocesses in the binary, and zero filesystem writes.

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

### NTK-Aware & Dynamic NTK Schedules

- **NTK-aware (`ntk_aware`):** scales the RoPE base by `base_ntk = base * s^(d / (d - 2))` (requires `d >= 4`). Because the window phase excursion ratio `rho_i = s^(1 - 2i / (d - 2))` equals `1.0` only at the final pair `i = d/2 - 1`, any configuration with two or more training-incomplete pairs (`lambda_i > L_train`) retains `rho_i > 1.0` on earlier unseen pairs and flags `ood_phase_extrapolated = true`.
- **Dynamic NTK (`dynamic_ntk`):** uses effective scale `alpha_dyn = dynamic_ntk_alpha * s - (dynamic_ntk_alpha - 1.0)` (default `dynamic_ntk_alpha = 2.0`, valid `[1.0, 16.0]`, requires `d >= 4`) and evaluates `base_dyn = base * alpha_dyn^(d / (d - 2))` **statically at the configured target context length `seq_len = L_ext`** (whereas online inference runtimes recompute `alpha_dyn` dynamically at each step's sequence length). Setting `dynamic_ntk_alpha = 1.0` reproduces `ntk_aware` bit-for-bit.

### Llama-3 Smooth Wavelength-Ratio Scaling (`llama3_smooth`)

Partitions each rotary pair by base wavelength against `lambda_high = L_train / llama3_high_freq_factor` and `lambda_low = L_train / llama3_low_freq_factor` (defaults `1.0` and `4.0`, `0 < low < high <= 1e6`, `high - low >= 1e-9`):

- High-frequency pairs (`lambda_i < lambda_high`, `high_freq_unscaled`): unscaled (`smooth = 1.0`).
- Low-frequency pairs (`lambda_i > lambda_low`, `low_freq_scaled`): divided by `eff_factor` (`smooth = 0.0`).
- Mid-frequency pairs (`mid_freq_smooth`): smoothly blended with `smooth = clamp((r_i - low) / (high - low), 0, 1)` between `theta_i / eff_factor` and `theta_i`.
- Optional **`llama3_factor`** (`--llama3-factor <F>`, valid `[1.0, 1024.0]`) decouples the low-frequency divisor from `s = L_ext / L_train` (defaulting to `s` when omitted). For Llama-3.1-style `8192 -> 131072` extension (`s = 16`), pass `--llama3-factor 8.0` to model the published `factor = 8.0` divisor. When `eff_factor == 1.0`, `theta_eff = theta_i` bit-for-bit.

### LongRoPE (`longrope`)

Applies per-pair divisors `theta_eff,i = theta_i / f_i` with temperature scaling `m_LR = sqrt(1 + ln(s) / ln(L_train))`:

- When explicit `longrope_factors` (`--longrope-factors <csv>` or JSON array of length `d / 2`, each in `[1.0, 1024.0]`) are provided, those exact divisors are applied verbatim at every `s` (including `s = 1.0`).
- When omitted, `longrope` falls back to a **synthetic geometric ramp** `f_i = s^(1 - gamma_i)` (`1.0` at `s = 1.0`) over the YaRN rotation-count ramp `alpha..=beta` rather than evolutionary-searched model-specific factors.

### Spectral Positional Collision & Causal Coupled Sink Model (`spectral`)

- Evaluates the isotropic relative-position inner-product kernel `K(lag) = (1 / P) * sum_i cos(lag * theta_eff,i)` on a deterministic integer-only dyadic-octave lag grid (`1..=L_ext - 1`, `lag_samples` in `16..=2048`, default `256`).
- **Main-lobe exclusion:** By default (`mainlobe_radius` omitted), each method excludes its own **measured main lobe** — all lags up to and including the first grid lag where `K(lag) < 0.5 * collision_threshold` — so decaying main-lobe values are never miscounted as long-range positional collisions. Supply `"mainlobe_radius"` (`1..=64`) to override with a fixed lag cutoff.
- **Cancellation-free spectral rank:** Computes `R_eff = 1 / sum_i p_i^2` in `{0.0} U [1.0, P]` using half-angle weights `w_i = 2 * sin^2(stride * theta_eff,i / 2)`, avoiding catastrophic cancellation in `1 - cos(x)` for small `x`.
- **Causal additive-bias proxy assumption:** When sink `rows` are supplied, each row of length `n` receives a synthetic additive positional bias `b_j = rope_kernel_gain * K(q - j)` (`q = n - 1` by default, or explicit `query_position` with `max_row_len - 1 <= q < l_ext`; when `query_position` is omitted, `max_row_len <= l_ext`). Self key `j = q` receives `K(0) = 1.0` and key `0` receives `K(q)`. This is an isotropic-Q/K additive-bias diagnostic proxy rather than full data-dependent transformer attention; `sink_induced_flag` triggers only when baseline `pos0_sink_flag == false` and coupled `pos0_sink_flag == true`.
- Under `spectral --strict` and SARIF `RSP004`, standard attention-sink anomalies are evaluated on the **baseline (uncoupled)** rows' `top1_sink_flag`; coupled rows contribute solely through `sink_induced_flag` so uniform non-colliding rows pass cleanly even at high `rope_kernel_gain`.

### Multi-Head / GQA Context-Extension Sweep (`sweep`)

- Models `MHA` (`num_kv_heads == num_query_heads`), `MQA` (`num_kv_heads == 1 < num_query_heads`), and `GQA` (`1 < num_kv_heads < num_query_heads` with `num_query_heads % num_kv_heads == 0`).
- **Full-rotary KV-cache assumption:** `kv_cache_bytes_per_token = 2 * num_layers * num_kv_heads * d * kv_bytes_per_elem` assumes full-rotary attention (`head_dim == d`). For partial-rotary architectures (`d_rotary < head_dim`), physical KV-cache memory scales with full `head_dim`.
- **Deduplicated union anomaly counts:** `anomalous_pair_count = |ood U collapse U nyquist|` counts distinct rotary pair indices flagging at least one policy violation (never double-counting overlaps), and `affected_q_head_pairs = anomalous_pair_count * num_query_heads` reports total affected query-head rotary pairs per layer alongside KV-cache bytes.
- Bounded to `<= 512` Cartesian cells (`<= 32` unique `l_ext_values`, `<= 16` unique `bases`, `<= 7` unique `methods`). Flag mode omits `--longrope-factors` (supply custom per-pair factors via JSON `--input`).

### Numerical Policy

- **Canonical evaluation order:** `base_theta = base.powf(-2.0 * (i as f64) / (d as f64))`, `folded_alias_rad = if delta_phi <= PI { delta_phi } else { (((delta_phi + PI).rem_euclid(2.0 * PI)) - PI).abs() }`.
- **OOD threshold:** `unseen_base_wavelength && (phase_excursion_ratio > 1.0 + 1e-12)`. The `1e-12` margin absorbs `1-2 ULP` cross-platform `libm` rounding jitter on exact `1/s` pairs and masks excursions with `rho - 1 <= 1e-12`.
- **Input float hygiene:** JSON numbers and CLI float flags share the RFC 8259 number grammar and reject `NaN`, `Infinity`, overflow to `+/-Inf` (`1e400`), subnormals (`1e-310`), and nonzero-mantissa underflows to zero (`1e-400`), while accepting zero-mantissa forms (`0e-400`, `0.0e10`, `-0.0`) as `+0.0`. Integer fields strictly reject float or exponent tokens (`8.0`, `8.5`, `1e3`).
- **Output float hygiene:** Subnormal scaled logits (`logit_scale * z_j`), subnormal `exp` intermediates (`u_j < -708.3964`), subnormal outputs, and `-0.0` are flushed to `+0.0`. Non-finite results return `NON_FINITE_OUTPUT` (exit `2`) without panicking. Error JSON on `stderr` escapes C0, DEL, C1 (0x80..=0x9F), and Unicode bidi control characters without raw untrusted echo.
- **Bounds clamping:** Emitted `entropy_nats`, `normalized_entropy`, `effective_support`, `hhi_concentration`, and `renyi2_entropy_nats` are clamped to `[0, ln(n)]`, `[0, 1]`, `[1, n]`, `[1/n, 1]`, and `[0, ln(n)]` respectively.

## CLI Usage

```text
rope-sink-probe analyze  --input <FILE|-> [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe rope     --d <N> --base <F> --l-train <N> --l-ext <N>
                         [--alpha <F>] [--beta <F>] [--min-phase-sep <F>]
                         [--stride <N>] [--methods <csv|all>]
                         [--llama3-low-freq-factor <F>] [--llama3-high-freq-factor <F>]
                         [--llama3-factor <F>] [--dynamic-ntk-alpha <F>]
                         [--longrope-factors <csv>] [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe compare  --input <FILE|-> [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe compare  --d <N> --base <F> --l-train <N> --l-ext <N>
                         [...same optional RoPE flags...] [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe spectral --input <FILE|-> [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe sweep    --input <FILE|-> [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe sweep    --d <N> --l-train <N> --l-ext-list <csv> --bases <csv>
                         [--q-heads <N>] [--kv-heads <N>] [--layers <N>] [--kv-bytes 1|2|4]
                         [...optional RoPE & policy flags...] [--format json|table|csv|sarif|svg] [--strict]
rope-sink-probe sink     --input <FILE|-> [--format json|table|csv|sarif|svg] [--strict]
```

### Output Formats

- **`json` (default):** Strict single-line LF-terminated JSON (`rope-sink-probe-report-v1` for `analyze`/`rope`/`sink`; `rope-sink-probe-compare-v1` for `compare`; `rope-sink-probe-spectral-v1` for `spectral`; `rope-sink-probe-sweep-v1` for `sweep`).
- **`table`:** Fixed-width ASCII tables with dynamic method-column sizing.
- **`csv`:** Deterministic RFC 4180-style quoting with LF (`\n`) line endings and one tidy schema per subcommand: `rope` and `analyze` emit the 23-column RoPE spectrum table, `compare` emits 13 columns, `sink` emits 15 columns, `spectral` emits 11 columns, and `sweep` emits 16 columns.
  - Note on `analyze --format csv`: when an `analyze` JSON payload includes `rows`, `analyze --format csv` emits only the 23-column RoPE spectrum table (omitting sink rows from CSV output while `analyze --strict` still checks sink anomalies); run `sink --format csv` to export the 15-column sink table.
  - Spreadsheet formula neutralization: text cells (`row_id`, `method`, `schedule_band`, `attention_topology`) beginning with `=`, `+`, `-`, `@`, tab, or CR are prefixed with `'` inside quotes in CSV output only (for example, a `row_id` starting with `-` is written as `"'..."`), while numeric cells are never prefixed so negative numbers like `-1000.0` remain raw parseable floats.
- **`sarif`:** Deterministic SARIF v2.1.0 JSON (`$schema: https://json.schemastore.org/sarif-2.1.0.json`, zero timestamps, zero absolute paths, zero hostnames) with stable rule catalog:
  - `RSP001` (`error`): `ood-phase-extrapolated`
  - `RSP002` (`warning`): `compression-induced-collapse`
  - `RSP003` (`error`): `nyquist-aliased`
  - `RSP004` (`warning`): `attention-sink-concentrated`
  - `RSP005` (`warning`): `spectral-positional-collision`
  - `RSP006` (`error`): `sweep-policy-violation`
  - Note on locations: findings carry deterministic `logicalLocations` (valid SARIF v2.1.0 for abstract mathematical configuration diagnostics). Uploading SARIF to GitHub Code Scanning requires post-processing to attach a `physicalLocation` artifact URI.
- **`svg`:** Self-contained SVG 1.1 (`viewBox="0 0 960 540"`, zero `<script>`, zero external URLs, strict XML escaping, deterministic polyline decimation `<= 512` vertices, cross-platform fixed `{:.2}` coordinates with `-0.00` normalized to `0.00`).

### Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Valid analysis completed (and zero policy anomalies under `--strict`). |
| `1` | Valid analysis completed under `--strict` with at least one anomaly (`ood_phase_extrapolated`, `compression_induced_collapse`, `nyquist_aliased`, baseline `top1_sink_flag`, `collision_lag_count > 0`, `sink_induced_flag`, or uncovered `sweep` context length). |
| `2` | Invalid CLI args (including non-UTF-8 argv), invalid UTF-8 input, JSON syntax/depth/key/schema error, parameter or resource cap violation, or float hygiene failure. Structured JSON error on `stderr`. |
| `3` | Input file open/read error or broken output pipe (`EPIPE`). Structured JSON error on `stderr`. |

## Resource Bounds & Measured Footprint

Hard caps enforced before computation: input `<= 1 MiB` (`1,048,576` bytes), JSON depth `<= 16`, object keys `<= 64`, strings `<= 256` bytes, CLI args `<= 64` (each `<= 256` bytes), `2 <= d <= 4096` (even, `>= 4` for `ntk_aware`/`dynamic_ntk`), `1.0 < base <= 1e12`, `2 <= l_train <= 2^24`, `l_train <= l_ext <= 2^26`, `1 <= s <= 1024`, `1 <= position_stride <= 64`, `rows <= 256`, `logits.len() <= 4096`, `|z| <= 1e6`, `lag_samples <= 2048`, `sweep cells <= 512`.

Measured on the `--release` binary (x86_64 Linux via `./scripts/bench.sh`, streaming output via `BufWriter`):

- **7-way RoPE upper cap corner** (`d = 4096, base = 1e12, L_train = 65536, L_ext = 67108864, stride = 64`): `34.8 ms` wall time (`8.09 MB` JSON).
- **Spectral collision analyzer** (`d = 128, L_train = 8192, L_ext = 131072, lag_samples = 2048`, 7 methods + 64 sink rows): `43.1 ms` wall time.
- **Large GQA sweep** (`504` cells: `8 l_ext x 9 bases x 7 methods`, `32Q/8KV`): `4.1 ms` wall time.
- **Deterministic SVG emission**: `1.5 ms` (`d = 128` 7-way plate) / `8.6 ms` (`d = 4096` decimated cap-corner plate); peak child RSS across the full benchmark suite `27.5 MiB`.

## Build & Offline Verification

Requires Rust `>= 1.89` (`rust-version = "1.89"`). Run the full offline verification suite (formatting, clippy, MSRV `1.89.0` when installed, debug + release tests, all 12 mutant kill checks, 400-digit Decimal oracle fixture verification, SVG plate reproducibility, and zero-dependency hygiene):

```bash
./scripts/verify.sh
```

Run opt-in CPU benchmarks (emitting JSON timing and RSS metrics to `stdout`, with optional `--max-ms <N>` ceiling):

```bash
./scripts/bench.sh
```

## License

MIT License. See [LICENSE](LICENSE).
