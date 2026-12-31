#![forbid(unsafe_code)]
#![deny(clippy::all)]

use rope_sink_probe::compare::analyze_comparison;
use rope_sink_probe::config::{
    parse_strict_f64, parse_strict_u64, validate_methods_list, RopeSpec, ScalingMethod,
    DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_DYNAMIC_NTK_ALPHA, DEFAULT_LLAMA3_HIGH_FREQ_FACTOR,
    DEFAULT_LLAMA3_LOW_FREQ_FACTOR, DEFAULT_MIN_PHASE_SEP, DEFAULT_POSITION_STRIDE, MAX_CLI_ARGS,
    MAX_CLI_ARG_BYTES, MAX_INPUT_BYTES,
};
use rope_sink_probe::error::{ErrorCode, ProbeError};
use rope_sink_probe::json_emit::{
    write_compare_report_json, write_error_json, write_rope_report_json, write_sink_report_json,
    write_spectral_report_json, EmitError,
};
use rope_sink_probe::json_parse::{
    extract_analyze_input, extract_compare_input, extract_sink_input, extract_spectral_input,
    parse_json,
};
use rope_sink_probe::rope::{analyze_rope, RopeReport};
use rope_sink_probe::sink::{analyze_sink_row, SinkRowReport};
use rope_sink_probe::spectral::analyze_spectral;
use rope_sink_probe::table_emit::{
    write_compare_table, write_rope_table, write_sink_table, write_spectral_table,
};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Json,
    Table,
}

enum CommandSpec {
    Help,
    Analyze {
        input: String,
        format: OutputFormat,
        strict: bool,
    },
    Sink {
        input: String,
        format: OutputFormat,
        strict: bool,
    },
    Rope {
        spec: RopeSpec,
        format: OutputFormat,
        strict: bool,
    },
    CompareInput {
        input: String,
        format: OutputFormat,
        strict: bool,
    },
    CompareSpec {
        spec: RopeSpec,
        format: OutputFormat,
        strict: bool,
    },
    Spectral {
        input: String,
        format: OutputFormat,
        strict: bool,
    },
}

const HELP_TEXT: &str = "\
rope-sink-probe - Offline deterministic RoPE context-extension aliasing & attention-sink diagnostics

USAGE:
  rope-sink-probe analyze --input <FILE|-> [--format json|table] [--strict]
  rope-sink-probe rope    --d <N> --base <F> --l-train <N> --l-ext <N>
                          [--alpha <F>] [--beta <F>] [--min-phase-sep <F>]
                          [--stride <N>] [--methods <csv|all>]
                          [--llama3-low-freq-factor <F>] [--llama3-high-freq-factor <F>]
                          [--llama3-factor <F>] [--dynamic-ntk-alpha <F>]
                          [--longrope-factors <csv>] [--format json|table] [--strict]
  rope-sink-probe compare --input <FILE|-> [--format json|table] [--strict]
  rope-sink-probe compare --d <N> --base <F> --l-train <N> --l-ext <N>
                          [--alpha <F>] [--beta <F>] [--min-phase-sep <F>]
                          [--stride <N>] [--methods <csv|all>]
                          [--llama3-low-freq-factor <F>] [--llama3-high-freq-factor <F>]
                          [--llama3-factor <F>] [--dynamic-ntk-alpha <F>]
                          [--longrope-factors <csv>] [--format json|table] [--strict]
  rope-sink-probe spectral --input <FILE|-> [--format json|table] [--strict]
  rope-sink-probe sink    --input <FILE|-> [--format json|table] [--strict]

NOTES:
  YaRN ramp convention: implements the Peng et al. (2023) paper's continuous ramp
  linear in training rotation count r = L_train / lambda_i over [alpha, beta].
  Reference/Hugging Face rope_type=\"yarn\" implementations ramp linearly over
  dimension index between floor/ceil correction dimensions (find_correction_range),
  so mid-band effective_theta intentionally follows the paper formulation.

EXIT CODES:
  0  Analysis succeeded (and zero anomalies under --strict)
  1  Analysis succeeded under --strict with >= 1 anomaly flagged
  2  Invalid CLI arguments, JSON/UTF-8/schema error, cap violation, or float hygiene failure
  3  I/O error (unreadable file or broken output pipe)
";

fn emit_stderr_error(err: &ProbeError) {
    let mut stderr = io::stderr().lock();
    let _ = write_error_json(&mut stderr, err);
    let _ = stderr.flush();
}

fn collect_cli_args() -> Result<Vec<String>, ProbeError> {
    let mut iter = std::env::args_os();
    let _prog = iter.next();
    let mut args = Vec::new();
    for raw in iter {
        if args.len() >= MAX_CLI_ARGS {
            return Err(ProbeError::new(
                ErrorCode::InvalidCliArgs,
                "CLI argument count exceeds maximum of 64",
            ));
        }
        let s = raw.into_string().map_err(|_| {
            ProbeError::new(ErrorCode::InvalidCliArgs, "CLI argument is not valid UTF-8")
        })?;
        if s.len() > MAX_CLI_ARG_BYTES {
            return Err(ProbeError::new(
                ErrorCode::InvalidCliArgs,
                "CLI argument exceeds maximum length of 256 bytes",
            ));
        }
        args.push(s);
    }
    Ok(args)
}

fn parse_format(val: &str) -> Result<OutputFormat, ProbeError> {
    match val {
        "json" => Ok(OutputFormat::Json),
        "table" => Ok(OutputFormat::Table),
        _ => Err(ProbeError::new(
            ErrorCode::InvalidCliArgs,
            "invalid --format value; expected json or table",
        )),
    }
}

fn next_flag_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    inline: Option<&'a str>,
) -> Result<&'a str, ProbeError> {
    if let Some(v) = inline {
        return Ok(v);
    }
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| ProbeError::new(ErrorCode::InvalidCliArgs, "missing value for CLI flag"))
}

fn split_flag(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((k, v)) if k.starts_with("--") => (k, Some(v)),
        _ => (arg, None),
    }
}

fn parse_methods_csv(v: &str) -> Result<Vec<ScalingMethod>, ProbeError> {
    if v.is_empty() {
        return Err(ProbeError::new(
            ErrorCode::InvalidMethods,
            "methods list must not be empty",
        ));
    }
    if v == "all" {
        return Ok(ScalingMethod::all_v02());
    }
    let mut parsed = Vec::new();
    for part in v.split(',') {
        parsed.push(ScalingMethod::parse_name(part)?);
    }
    validate_methods_list(&parsed)?;
    Ok(parsed)
}

fn parse_longrope_factors_csv(v: &str) -> Result<Vec<f64>, ProbeError> {
    if v.is_empty() {
        return Err(ProbeError::new(
            ErrorCode::InvalidLongRopeFactors,
            "longrope_factors list must not be empty",
        ));
    }
    let mut parsed = Vec::new();
    for part in v.split(',') {
        parsed.push(parse_strict_f64(part, ErrorCode::InvalidCliArgs)?);
    }
    Ok(parsed)
}

fn parse_cli(args: &[String]) -> Result<CommandSpec, ProbeError> {
    if args.is_empty() {
        return Err(ProbeError::new(
            ErrorCode::InvalidCliArgs,
            "missing subcommand; expected analyze, rope, compare, spectral, or sink",
        ));
    }
    if matches!(args[0].as_str(), "--help" | "-h") && args.len() == 1 {
        return Ok(CommandSpec::Help);
    }

    match args[0].as_str() {
        "analyze" | "sink" | "spectral" => {
            let sub = args[0].as_str();
            let mut input: Option<String> = None;
            let mut format: Option<OutputFormat> = None;
            let mut strict = false;
            let mut idx = 1;
            while idx < args.len() {
                let (flag, inline) = split_flag(&args[idx]);
                match flag {
                    "--help" | "-h" => return Ok(CommandSpec::Help),
                    "--input" => {
                        if input.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --input flag",
                            ));
                        }
                        input = Some(next_flag_value(args, &mut idx, inline)?.to_string());
                    }
                    "--format" => {
                        if format.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --format flag",
                            ));
                        }
                        format = Some(parse_format(next_flag_value(args, &mut idx, inline)?)?);
                    }
                    "--strict" => {
                        if inline.is_some() || strict {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "invalid or duplicate --strict flag",
                            ));
                        }
                        strict = true;
                    }
                    _ => {
                        return Err(ProbeError::new(
                            ErrorCode::InvalidCliArgs,
                            "unknown CLI argument",
                        ));
                    }
                }
                idx += 1;
            }
            let input = input.ok_or_else(|| {
                ProbeError::new(ErrorCode::InvalidCliArgs, "missing required --input flag")
            })?;
            let format = format.unwrap_or(OutputFormat::Json);
            match sub {
                "analyze" => Ok(CommandSpec::Analyze {
                    input,
                    format,
                    strict,
                }),
                "spectral" => Ok(CommandSpec::Spectral {
                    input,
                    format,
                    strict,
                }),
                _ => Ok(CommandSpec::Sink {
                    input,
                    format,
                    strict,
                }),
            }
        }
        "rope" | "compare" => {
            let is_compare = args[0] == "compare";
            let mut input: Option<String> = None;
            let mut has_inline_flag = false;
            let mut d: Option<u64> = None;
            let mut base: Option<f64> = None;
            let mut l_train: Option<u64> = None;
            let mut l_ext: Option<u64> = None;
            let mut alpha: Option<f64> = None;
            let mut beta: Option<f64> = None;
            let mut min_phase_sep: Option<f64> = None;
            let mut stride: Option<u64> = None;
            let mut methods: Option<Vec<ScalingMethod>> = None;
            let mut llama3_low: Option<f64> = None;
            let mut llama3_high: Option<f64> = None;
            let mut llama3_factor: Option<f64> = None;
            let mut dynamic_ntk_alpha: Option<f64> = None;
            let mut longrope_factors: Option<Vec<f64>> = None;
            let mut format: Option<OutputFormat> = None;
            let mut strict = false;

            let mut idx = 1;
            while idx < args.len() {
                let (flag, inline) = split_flag(&args[idx]);
                match flag {
                    "--help" | "-h" => return Ok(CommandSpec::Help),
                    "--input" if is_compare => {
                        if input.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --input flag",
                            ));
                        }
                        input = Some(next_flag_value(args, &mut idx, inline)?.to_string());
                    }
                    "--d" => {
                        has_inline_flag = true;
                        if d.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --d flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        d = Some(parse_strict_u64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--base" => {
                        has_inline_flag = true;
                        if base.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --base flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        base = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--l-train" => {
                        has_inline_flag = true;
                        if l_train.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --l-train flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        l_train = Some(parse_strict_u64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--l-ext" => {
                        has_inline_flag = true;
                        if l_ext.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --l-ext flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        l_ext = Some(parse_strict_u64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--alpha" => {
                        has_inline_flag = true;
                        if alpha.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --alpha flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        alpha = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--beta" => {
                        has_inline_flag = true;
                        if beta.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --beta flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        beta = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--min-phase-sep" => {
                        has_inline_flag = true;
                        if min_phase_sep.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --min-phase-sep flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        min_phase_sep = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--stride" => {
                        has_inline_flag = true;
                        if stride.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --stride flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        stride = Some(parse_strict_u64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--methods" => {
                        has_inline_flag = true;
                        if methods.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --methods flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        methods = Some(parse_methods_csv(v)?);
                    }
                    "--llama3-low-freq-factor" => {
                        has_inline_flag = true;
                        if llama3_low.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --llama3-low-freq-factor flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        llama3_low = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--llama3-high-freq-factor" => {
                        has_inline_flag = true;
                        if llama3_high.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --llama3-high-freq-factor flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        llama3_high = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--llama3-factor" => {
                        has_inline_flag = true;
                        if llama3_factor.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --llama3-factor flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        llama3_factor = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--dynamic-ntk-alpha" => {
                        has_inline_flag = true;
                        if dynamic_ntk_alpha.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --dynamic-ntk-alpha flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        dynamic_ntk_alpha = Some(parse_strict_f64(v, ErrorCode::InvalidCliArgs)?);
                    }
                    "--longrope-factors" => {
                        has_inline_flag = true;
                        if longrope_factors.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --longrope-factors flag",
                            ));
                        }
                        let v = next_flag_value(args, &mut idx, inline)?;
                        longrope_factors = Some(parse_longrope_factors_csv(v)?);
                    }
                    "--format" => {
                        if format.is_some() {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "duplicate --format flag",
                            ));
                        }
                        format = Some(parse_format(next_flag_value(args, &mut idx, inline)?)?);
                    }
                    "--strict" => {
                        if inline.is_some() || strict {
                            return Err(ProbeError::new(
                                ErrorCode::InvalidCliArgs,
                                "invalid or duplicate --strict flag",
                            ));
                        }
                        strict = true;
                    }
                    _ => {
                        return Err(ProbeError::new(
                            ErrorCode::InvalidCliArgs,
                            "unknown CLI argument",
                        ));
                    }
                }
                idx += 1;
            }

            if let Some(inp) = input {
                if has_inline_flag {
                    return Err(ProbeError::new(
                        ErrorCode::InvalidCliArgs,
                        "cannot combine --input with inline RoPE parameter flags",
                    ));
                }
                return Ok(CommandSpec::CompareInput {
                    input: inp,
                    format: format.unwrap_or(OutputFormat::Json),
                    strict,
                });
            }

            let d_u64 = d.ok_or_else(|| {
                ProbeError::new(ErrorCode::InvalidCliArgs, "missing required --d flag")
            })?;
            let base_f64 = base.ok_or_else(|| {
                ProbeError::new(ErrorCode::InvalidCliArgs, "missing required --base flag")
            })?;
            let l_train_u64 = l_train.ok_or_else(|| {
                ProbeError::new(ErrorCode::InvalidCliArgs, "missing required --l-train flag")
            })?;
            let l_ext_u64 = l_ext.ok_or_else(|| {
                ProbeError::new(ErrorCode::InvalidCliArgs, "missing required --l-ext flag")
            })?;

            let d_u32 = u32::try_from(d_u64).map_err(|_| {
                ProbeError::new(
                    ErrorCode::HeadDimOutOfRange,
                    "head dimension d must be in 2..=4096",
                )
            })?;
            let stride_u32 = u32::try_from(stride.unwrap_or(u64::from(DEFAULT_POSITION_STRIDE)))
                .map_err(|_| {
                    ProbeError::new(
                        ErrorCode::StrideOutOfRange,
                        "position_stride must be in 1..=64",
                    )
                })?;

            let resolved_methods = methods.unwrap_or_else(|| {
                if is_compare {
                    if d_u32 == 2 {
                        ScalingMethod::all_non_ntk_v02()
                    } else {
                        ScalingMethod::all_v02()
                    }
                } else {
                    ScalingMethod::all_default()
                }
            });

            let spec = RopeSpec {
                d: d_u32,
                base: base_f64,
                l_train: l_train_u64,
                l_ext: l_ext_u64,
                alpha: alpha.unwrap_or(DEFAULT_ALPHA),
                beta: beta.unwrap_or(DEFAULT_BETA),
                min_phase_sep: min_phase_sep.unwrap_or(DEFAULT_MIN_PHASE_SEP),
                position_stride: stride_u32,
                methods: resolved_methods,
                llama3_low_freq_factor: llama3_low.unwrap_or(DEFAULT_LLAMA3_LOW_FREQ_FACTOR),
                llama3_high_freq_factor: llama3_high.unwrap_or(DEFAULT_LLAMA3_HIGH_FREQ_FACTOR),
                llama3_factor,
                dynamic_ntk_alpha: dynamic_ntk_alpha.unwrap_or(DEFAULT_DYNAMIC_NTK_ALPHA),
                longrope_factors,
            };
            spec.validate()?;

            if is_compare {
                Ok(CommandSpec::CompareSpec {
                    spec,
                    format: format.unwrap_or(OutputFormat::Json),
                    strict,
                })
            } else {
                Ok(CommandSpec::Rope {
                    spec,
                    format: format.unwrap_or(OutputFormat::Json),
                    strict,
                })
            }
        }
        _ => Err(ProbeError::new(
            ErrorCode::InvalidCliArgs,
            "unknown subcommand; expected analyze, rope, compare, spectral, or sink",
        )),
    }
}

fn read_bounded_input(path: &str) -> Result<String, ProbeError> {
    let mut buf = Vec::new();
    let limit = (MAX_INPUT_BYTES + 1) as u64;
    if path == "-" {
        let stdin = io::stdin();
        stdin
            .lock()
            .take(limit)
            .read_to_end(&mut buf)
            .map_err(|_| ProbeError::new(ErrorCode::IoError, "failed to read stdin"))?;
    } else {
        let file = File::open(path)
            .map_err(|_| ProbeError::new(ErrorCode::IoError, "failed to open input file"))?;
        file.take(limit)
            .read_to_end(&mut buf)
            .map_err(|_| ProbeError::new(ErrorCode::IoError, "failed to read input file"))?;
    }
    if buf.len() > MAX_INPUT_BYTES {
        return Err(ProbeError::new(
            ErrorCode::InputTooLarge,
            "input exceeds maximum size of 1048576 bytes",
        ));
    }
    String::from_utf8(buf)
        .map_err(|_| ProbeError::new(ErrorCode::InvalidUtf8, "input stream is not valid UTF-8"))
}

fn has_strict_anomalies(rope: Option<&RopeReport>, rows: &[SinkRowReport]) -> bool {
    let rope_anom = rope.is_some_and(|r| {
        r.methods.iter().any(|m| {
            !m.summary.ood_phase_extrapolated_pairs.is_empty()
                || !m.summary.compression_induced_collapse_pairs.is_empty()
                || !m.summary.nyquist_aliased_pairs.is_empty()
        })
    });
    let sink_anom = rows.iter().any(|r| r.top1_sink_flag);
    rope_anom || sink_anom
}

fn map_emit_err(err: EmitError) -> ProbeError {
    match err {
        EmitError::Probe(e) => e,
        EmitError::Io(_) => ProbeError::new(ErrorCode::IoError, "failed to write output stream"),
    }
}

fn run() -> Result<u8, ProbeError> {
    let args = collect_cli_args()?;
    let cmd = parse_cli(&args)?;

    match cmd {
        CommandSpec::Help => {
            let mut stdout = BufWriter::new(io::stdout().lock());
            stdout
                .write_all(HELP_TEXT.as_bytes())
                .and_then(|()| stdout.flush())
                .map_err(|_| ProbeError::new(ErrorCode::IoError, "failed to write help output"))?;
            Ok(0)
        }
        CommandSpec::Analyze {
            input,
            format,
            strict,
        } => {
            let text = read_bounded_input(&input)?;
            let dom = parse_json(&text)?;
            drop(text);
            let parsed = extract_analyze_input(dom)?;
            let rope_rep = analyze_rope(&parsed.rope)?;
            let mut sink_reps = Vec::with_capacity(parsed.rows.len());
            for row in &parsed.rows {
                sink_reps.push(analyze_sink_row(row)?);
            }
            let anomalies = has_strict_anomalies(Some(&rope_rep), &sink_reps);

            let mut stdout = BufWriter::new(io::stdout().lock());
            match format {
                OutputFormat::Json => write_rope_report_json(
                    &mut stdout,
                    "analyze",
                    parsed.name.as_deref(),
                    &parsed.rope,
                    &rope_rep,
                    Some(&sink_reps),
                    anomalies,
                )
                .map_err(map_emit_err)?,
                OutputFormat::Table => {
                    write_rope_table(&mut stdout, &parsed.rope, &rope_rep).map_err(|_| {
                        ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                    })?;
                    if !sink_reps.is_empty() {
                        writeln!(&mut stdout).map_err(|_| {
                            ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                        })?;
                        write_sink_table(&mut stdout, &sink_reps).map_err(|_| {
                            ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                        })?;
                    }
                }
            }
            stdout.flush().map_err(|_| {
                ProbeError::new(ErrorCode::IoError, "failed to write output stream")
            })?;

            if strict && anomalies {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "strict check failed: policy anomalies detected");
                let _ = stderr.flush();
                Ok(1)
            } else {
                Ok(0)
            }
        }
        CommandSpec::Rope {
            spec,
            format,
            strict,
        } => {
            let rope_rep = analyze_rope(&spec)?;
            let anomalies = has_strict_anomalies(Some(&rope_rep), &[]);

            let mut stdout = BufWriter::new(io::stdout().lock());
            match format {
                OutputFormat::Json => write_rope_report_json(
                    &mut stdout,
                    "rope",
                    None,
                    &spec,
                    &rope_rep,
                    None,
                    anomalies,
                )
                .map_err(map_emit_err)?,
                OutputFormat::Table => {
                    write_rope_table(&mut stdout, &spec, &rope_rep).map_err(|_| {
                        ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                    })?;
                }
            }
            stdout.flush().map_err(|_| {
                ProbeError::new(ErrorCode::IoError, "failed to write output stream")
            })?;

            if strict && anomalies {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "strict check failed: policy anomalies detected");
                let _ = stderr.flush();
                Ok(1)
            } else {
                Ok(0)
            }
        }
        CommandSpec::CompareInput {
            input,
            format,
            strict,
        } => {
            let text = read_bounded_input(&input)?;
            let dom = parse_json(&text)?;
            drop(text);
            let parsed = extract_compare_input(dom)?;
            let report = analyze_comparison(&parsed.rope)?;
            let anomalies = report.strict_anomalies_detected;

            let mut stdout = BufWriter::new(io::stdout().lock());
            match format {
                OutputFormat::Json => write_compare_report_json(
                    &mut stdout,
                    parsed.name.as_deref(),
                    &parsed.rope,
                    &report,
                )
                .map_err(map_emit_err)?,
                OutputFormat::Table => {
                    write_compare_table(&mut stdout, &parsed.rope, &report).map_err(|_| {
                        ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                    })?;
                }
            }
            stdout.flush().map_err(|_| {
                ProbeError::new(ErrorCode::IoError, "failed to write output stream")
            })?;

            if strict && anomalies {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "strict check failed: policy anomalies detected");
                let _ = stderr.flush();
                Ok(1)
            } else {
                Ok(0)
            }
        }
        CommandSpec::CompareSpec {
            spec,
            format,
            strict,
        } => {
            let report = analyze_comparison(&spec)?;
            let anomalies = report.strict_anomalies_detected;

            let mut stdout = BufWriter::new(io::stdout().lock());
            match format {
                OutputFormat::Json => write_compare_report_json(&mut stdout, None, &spec, &report)
                    .map_err(map_emit_err)?,
                OutputFormat::Table => {
                    write_compare_table(&mut stdout, &spec, &report).map_err(|_| {
                        ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                    })?;
                }
            }
            stdout.flush().map_err(|_| {
                ProbeError::new(ErrorCode::IoError, "failed to write output stream")
            })?;

            if strict && anomalies {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "strict check failed: policy anomalies detected");
                let _ = stderr.flush();
                Ok(1)
            } else {
                Ok(0)
            }
        }
        CommandSpec::Spectral {
            input,
            format,
            strict,
        } => {
            let text = read_bounded_input(&input)?;
            let dom = parse_json(&text)?;
            drop(text);
            let parsed = extract_spectral_input(dom)?;
            let report = analyze_spectral(&parsed.spec)?;
            let anomalies = report.strict_anomalies_detected;

            let mut stdout = BufWriter::new(io::stdout().lock());
            match format {
                OutputFormat::Json => write_spectral_report_json(
                    &mut stdout,
                    parsed.name.as_deref(),
                    &parsed.spec,
                    &report,
                )
                .map_err(map_emit_err)?,
                OutputFormat::Table => {
                    write_spectral_table(&mut stdout, &parsed.spec, &report).map_err(|_| {
                        ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                    })?;
                }
            }
            stdout.flush().map_err(|_| {
                ProbeError::new(ErrorCode::IoError, "failed to write output stream")
            })?;

            if strict && anomalies {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "strict check failed: policy anomalies detected");
                let _ = stderr.flush();
                Ok(1)
            } else {
                Ok(0)
            }
        }
        CommandSpec::Sink {
            input,
            format,
            strict,
        } => {
            let text = read_bounded_input(&input)?;
            let dom = parse_json(&text)?;
            drop(text);
            let parsed = extract_sink_input(dom)?;
            let mut sink_reps = Vec::with_capacity(parsed.rows.len());
            for row in &parsed.rows {
                sink_reps.push(analyze_sink_row(row)?);
            }
            let anomalies = has_strict_anomalies(None, &sink_reps);

            let mut stdout = BufWriter::new(io::stdout().lock());
            match format {
                OutputFormat::Json => write_sink_report_json(
                    &mut stdout,
                    parsed.name.as_deref(),
                    &sink_reps,
                    anomalies,
                )
                .map_err(map_emit_err)?,
                OutputFormat::Table => {
                    write_sink_table(&mut stdout, &sink_reps).map_err(|_| {
                        ProbeError::new(ErrorCode::IoError, "failed to write output stream")
                    })?;
                }
            }
            stdout.flush().map_err(|_| {
                ProbeError::new(ErrorCode::IoError, "failed to write output stream")
            })?;

            if strict && anomalies {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "strict check failed: policy anomalies detected");
                let _ = stderr.flush();
                Ok(1)
            } else {
                Ok(0)
            }
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            emit_stderr_error(&err);
            ExitCode::from(err.code.exit_code())
        }
    }
}
