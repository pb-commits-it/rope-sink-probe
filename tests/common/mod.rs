#![allow(dead_code)]

use std::ffi::OsString;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

pub const FROZEN_FIXTURES_SHA256: &str =
    "05fce9885df578854eeb1db952c59db955f6e8eee81f6c92153bc54219a1f64e";

#[derive(Clone, Debug, PartialEq)]
pub enum TJson {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<TJson>),
    Obj(Vec<(String, TJson)>),
}

impl TJson {
    pub fn as_obj(&self) -> &[(String, TJson)] {
        match self {
            TJson::Obj(entries) => entries,
            other => panic!("expected JSON object, got {other:?}"),
        }
    }

    pub fn get(&self, key: &str) -> Option<&TJson> {
        self.as_obj().iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn req(&self, key: &str) -> &TJson {
        self.get(key)
            .unwrap_or_else(|| panic!("missing JSON key `{key}` in object"))
    }

    pub fn as_arr(&self) -> &[TJson] {
        match self {
            TJson::Arr(items) => items,
            other => panic!("expected JSON array, got {other:?}"),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            TJson::Str(s) => s,
            other => panic!("expected JSON string, got {other:?}"),
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            TJson::Bool(b) => *b,
            other => panic!("expected JSON bool, got {other:?}"),
        }
    }

    pub fn as_u64(&self) -> u64 {
        match self {
            TJson::Int(n) if *n >= 0 => *n as u64,
            other => panic!("expected non-negative JSON int, got {other:?}"),
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            TJson::Float(x) => *x,
            TJson::Int(n) => *n as f64,
            other => panic!("expected JSON number, got {other:?}"),
        }
    }

    pub fn as_u64_vec(&self) -> Vec<u64> {
        self.as_arr().iter().map(TJson::as_u64).collect()
    }

    pub fn as_f64_vec(&self) -> Vec<f64> {
        self.as_arr().iter().map(TJson::as_f64).collect()
    }
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    strict_output: bool,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, strict_output: bool) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            strict_output,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<TJson, String> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| "unexpected EOF".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(TJson::Str),
            b't' => self.expect_lit(b"true", TJson::Bool(true)),
            b'f' => self.expect_lit(b"false", TJson::Bool(false)),
            b'n' => self.expect_lit(b"null", TJson::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(format!("unexpected byte 0x{b:02x} at {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: TJson) -> Result<TJson, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<TJson, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries: Vec<(String, TJson)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(TJson::Obj(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected string key at {}", self.pos));
            }
            let key = self.parse_string()?;
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(format!("duplicate JSON key `{key}`"));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(TJson::Obj(entries));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }

    fn parse_array(&mut self) -> Result<TJson, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(TJson::Arr(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(TJson::Arr(items));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\u escape".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid utf8 in \\u escape".to_string())?;
        let v = u16::from_str_radix(s, 16).map_err(|_| format!("bad hex `{s}`"))?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| "truncated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err("missing low surrogate".to_string());
                                }
                                self.pos += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err("invalid low surrogate".to_string());
                                }
                                let cp =
                                    0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "bad surrogate codepoint".to_string())?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(u1 as u32)
                                    .ok_or_else(|| "lone surrogate".to_string())?;
                                out.push(ch);
                            }
                        }
                        _ => return Err(format!("invalid escape \\{}", esc as char)),
                    }
                }
                0x00..=0x1F => return Err(format!("unescaped control 0x{b:02x}")),
                0x20..=0x7F => {
                    out.push(b as char);
                    self.pos += 1;
                }
                _ => {
                    let ch = self.input[self.pos..].chars().next().unwrap();
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_number(&mut self) -> Result<TJson, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at {start}")),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid fraction at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("invalid exponent at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "utf8 error in number".to_string())?;
        if !is_float {
            if self.strict_output && raw == "-0" {
                return Err("negative zero token `-0` in output".to_string());
            }
            if let Ok(i) = raw.parse::<i64>() {
                return Ok(TJson::Int(i));
            }
        }
        let x: f64 = raw
            .parse()
            .map_err(|_| format!("failed to parse float `{raw}`"))?;
        if !x.is_finite() {
            return Err(format!("non-finite float `{raw}`"));
        }
        if self.strict_output {
            if x.is_subnormal() {
                return Err(format!("subnormal float `{raw}` in CLI output"));
            }
            if x == 0.0 && (x.is_sign_negative() || raw.starts_with('-')) {
                return Err(format!("negative zero `{raw}` in CLI output"));
            }
        }
        Ok(TJson::Float(x))
    }
}

pub fn parse_fixture_json(input: &str) -> TJson {
    let mut p = Parser::new(input, false);
    let val = p
        .parse_value()
        .unwrap_or_else(|e| panic!("fixture JSON parse error: {e}"));
    p.skip_ws();
    assert_eq!(p.pos, p.bytes.len(), "trailing bytes in fixture JSON");
    val
}

pub fn parse_strict_output_json(input: &str) -> TJson {
    assert!(!input.contains('\r'), "CLI output must use LF line endings");
    assert!(input.ends_with('\n'), "CLI output must end with LF");
    let mut p = Parser::new(input, true);
    let val = p
        .parse_value()
        .unwrap_or_else(|e| panic!("strict output JSON error: {e}\nraw output:\n{input}"));
    p.skip_ws();
    assert_eq!(p.pos, p.bytes.len(), "trailing bytes in CLI JSON output");
    val
}

pub fn to_json_string(val: &TJson) -> String {
    let mut out = String::new();
    write_tjson(val, &mut out);
    out
}

fn write_tjson(val: &TJson, out: &mut String) {
    match val {
        TJson::Null => out.push_str("null"),
        TJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        TJson::Int(n) => out.push_str(&n.to_string()),
        TJson::Float(x) => {
            if *x == 0.0 {
                out.push_str("0.0");
            } else if x.abs() < 1e-4 || x.abs() >= 1e15 {
                out.push_str(&format!("{x:e}"));
            } else {
                let s = x.to_string();
                out.push_str(&s);
                if !s.contains('.') && !s.contains('e') && !s.contains('E') {
                    out.push_str(".0");
                }
            }
        }
        TJson::Str(s) => {
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\u{0008}' => out.push_str("\\b"),
                    '\u{000C}' => out.push_str("\\f"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        TJson::Arr(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_tjson(item, out);
            }
            out.push(']');
        }
        TJson::Obj(entries) => {
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_tjson(&TJson::Str(k.clone()), out);
                out.push(':');
                write_tjson(v, out);
            }
            out.push('}');
        }
    }
}

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn load_frozen_fixtures() -> TJson {
    let text = std::fs::read_to_string(repo_root().join("tests/fixtures.json"))
        .expect("read tests/fixtures.json");
    parse_fixture_json(&text)
}

pub fn load_extended_fixtures() -> TJson {
    let text = std::fs::read_to_string(repo_root().join("tests/extended_fixtures.json"))
        .expect("read tests/extended_fixtures.json");
    parse_fixture_json(&text)
}

#[derive(Debug)]
pub struct CliOutput {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

pub fn run_cli(args: &[&str], stdin_bytes: Option<&[u8]>) -> CliOutput {
    let os_args: Vec<OsString> = args.iter().map(OsString::from).collect();
    run_cli_os(&os_args, stdin_bytes)
}

pub fn run_cli_os(args: &[OsString], stdin_bytes: Option<&[u8]>) -> CliOutput {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rope-sink-probe"));
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn rope-sink-probe binary");
    if let Some(bytes) = stdin_bytes {
        let mut stdin = child.stdin.take().expect("open child stdin");
        let _ = stdin.write_all(bytes);
    }
    let out = child.wait_with_output().expect("wait rope-sink-probe");
    CliOutput {
        code: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Conditioned per-field float comparator.
/// Drops blanket 1e-12 absolute floor; uses relative 1e-12, exact equality when
/// expected == 0 (unless conditioned), and conditioned absolute floors only for:
///   - adj_cosine / folded_alias_rad (when delta_phi <= 64.0 rad): 1e-13
///   - yarn_gamma (in ramp or within 1e-12 rel of alpha/beta): 4*r_train*eps/(beta-alpha)
///   - log_sum_exp: 1e-15 * max(1, |max_logit|)
#[derive(Clone, Copy, Debug, Default)]
pub struct FloatTolContext {
    pub delta_phi: f64,
    pub r_train: f64,
    pub alpha: f64,
    pub beta: f64,
    pub max_logit: f64,
}

pub fn check_float_tol(
    field: &str,
    actual: f64,
    expected: f64,
    ctx: FloatTolContext,
) -> Result<(), String> {
    if !actual.is_finite() {
        return Err(format!("{field}: non-finite actual={actual}"));
    }
    if actual.is_subnormal() {
        return Err(format!("{field}: subnormal actual={actual:e}"));
    }
    if actual == 0.0 && actual.is_sign_negative() {
        return Err(format!("{field}: negative zero actual"));
    }

    let mut abs_floor = 0.0_f64;
    match field {
        "adj_cosine" | "folded_alias_rad" => {
            if ctx.delta_phi <= 64.0 {
                abs_floor = 1e-13;
            }
        }
        "yarn_gamma" => {
            let ramp = ctx.beta - ctx.alpha;
            if ramp > 0.0 {
                let near_alpha =
                    (ctx.r_train - ctx.alpha).abs() <= 1e-12 * ctx.alpha.abs().max(1.0);
                let near_beta = (ctx.r_train - ctx.beta).abs() <= 1e-12 * ctx.beta.abs().max(1.0);
                if (expected > 0.0 && expected < 1.0) || near_alpha || near_beta {
                    abs_floor = 4.0 * ctx.r_train * f64::EPSILON / ramp;
                }
            }
        }
        "log_sum_exp" => {
            abs_floor = 1e-15 * ctx.max_logit.abs().max(1.0);
        }
        _ => {}
    }

    if expected == 0.0 && abs_floor == 0.0 {
        if actual == 0.0 {
            return Ok(());
        }
        return Err(format!("{field}: expected exact 0.0, got {actual:e}"));
    }

    let diff = (actual - expected).abs();
    let tol = (1e-12 * expected.abs()).max(abs_floor);
    if diff <= tol {
        Ok(())
    } else {
        let rel = if expected != 0.0 {
            diff / expected.abs()
        } else {
            f64::INFINITY
        };
        Err(format!(
            "{field}: actual={actual:.17e} expected={expected:.17e} diff={diff:.3e} rel={rel:.3e} tol={tol:.3e}"
        ))
    }
}

pub fn assert_float_tol(
    label: &str,
    field: &str,
    actual: f64,
    expected: f64,
    ctx: FloatTolContext,
) {
    if let Err(msg) = check_float_tol(field, actual, expected, ctx) {
        panic!("{label}: {msg}");
    }
}

pub fn assert_sink_row_matches(label: &str, actual: &TJson, expected: &TJson) {
    for k in ["row_len", "top1_index"] {
        assert_eq!(
            actual.req(k).as_u64(),
            expected.req(k).as_u64(),
            "{label}.{k}"
        );
    }
    for k in ["top1_sink_flag", "pos0_sink_flag"] {
        assert_eq!(
            actual.req(k).as_bool(),
            expected.req(k).as_bool(),
            "{label}.{k}"
        );
    }
    let max_logit = expected.req("max_logit").as_f64();
    let ctx = FloatTolContext {
        max_logit,
        ..FloatTolContext::default()
    };
    let a_probs = actual.req("probabilities").as_f64_vec();
    let e_probs = expected.req("probabilities").as_f64_vec();
    assert_eq!(a_probs.len(), e_probs.len(), "{label}.probabilities len");
    for (idx, (ap, ep)) in a_probs.iter().zip(e_probs.iter()).enumerate() {
        assert_float_tol(
            &format!("{label}.probabilities[{idx}]"),
            "probabilities",
            *ap,
            *ep,
            ctx,
        );
    }
    for k in [
        "max_logit",
        "s_rest",
        "log_sum_exp",
        "top1_mass",
        "tail_mass",
        "pos0_mass",
        "entropy_nats",
        "max_entropy_nats",
        "normalized_entropy",
        "effective_support",
    ] {
        assert_float_tol(
            label,
            k,
            actual.req(k).as_f64(),
            expected.req(k).as_f64(),
            ctx,
        );
    }
}

pub fn assert_rope_matches_fixture(label: &str, input: &TJson, actual: &TJson, expected: &TJson) {
    let alpha = input.get("alpha").map_or(1.0, TJson::as_f64);
    let beta = input.get("beta").map_or(32.0, TJson::as_f64);

    let a_bs = actual.req("base_spectrum").as_arr();
    let e_bs = expected.req("base_spectrum").as_arr();
    assert_eq!(a_bs.len(), e_bs.len(), "{label}.base_spectrum len");
    let mut r_trains = Vec::with_capacity(e_bs.len());
    for (ap, ep) in a_bs.iter().zip(e_bs.iter()) {
        let idx = ep.req("pair_index").as_u64();
        assert_eq!(
            ap.req("pair_index").as_u64(),
            idx,
            "{label}.base[{idx}].pair_index"
        );
        assert_eq!(
            ap.req("unseen_base_wavelength").as_bool(),
            ep.req("unseen_base_wavelength").as_bool(),
            "{label}.base[{idx}].unseen_base_wavelength"
        );
        r_trains.push(ep.req("train_rotations").as_f64());
        for k in [
            "base_theta",
            "base_lambda",
            "train_rotations",
            "train_max_phase_rad",
        ] {
            assert_float_tol(
                &format!("{label}.base[{idx}]"),
                k,
                ap.req(k).as_f64(),
                ep.req(k).as_f64(),
                FloatTolContext::default(),
            );
        }
    }

    let a_methods = actual.req("methods");
    let e_methods = expected.req("methods");
    for (mname, em) in e_methods.as_obj() {
        let am = a_methods.req(mname);
        let mlabel = format!("{label}.{mname}");
        assert_eq!(am.req("method").as_str(), mname, "{mlabel}.method");
        assert_float_tol(
            &mlabel,
            "extension_factor",
            am.req("extension_factor").as_f64(),
            em.req("extension_factor").as_f64(),
            FloatTolContext::default(),
        );
        for extra in ["ntk_scaled_base", "yarn_mscale", "yarn_mscale_sq"] {
            if let Some(ev) = em.get(extra) {
                assert_float_tol(
                    &mlabel,
                    extra,
                    am.req(extra).as_f64(),
                    ev.as_f64(),
                    FloatTolContext::default(),
                );
            }
        }
        let asum = am.req("summary");
        let esum = em.req("summary");
        assert_eq!(
            asum.req("pair_count").as_u64(),
            esum.req("pair_count").as_u64(),
            "{mlabel}.pair_count"
        );
        assert_eq!(
            asum.req("all_pairs_collapsed").as_bool(),
            esum.req("all_pairs_collapsed").as_bool(),
            "{mlabel}.all_pairs_collapsed"
        );
        for list_k in [
            "unseen_base_wavelength_pairs",
            "ood_phase_extrapolated_pairs",
            "nyquist_aliased_pairs",
            "below_min_phase_sep_pairs",
            "compression_induced_collapse_pairs",
        ] {
            assert_eq!(
                asum.req(list_k).as_u64_vec(),
                esum.req(list_k).as_u64_vec(),
                "{mlabel}.summary.{list_k}"
            );
        }
        for fk in [
            "max_delta_phi",
            "min_delta_phi",
            "max_compression_ratio",
            "max_ood_phase_excursion_ratio",
        ] {
            assert_float_tol(
                &format!("{mlabel}.summary"),
                fk,
                asum.req(fk).as_f64(),
                esum.req(fk).as_f64(),
                FloatTolContext::default(),
            );
        }
        if let Some(epairs_val) = em.get("pairs") {
            let epairs = epairs_val.as_arr();
            let apairs = am.req("pairs").as_arr();
            assert_eq!(apairs.len(), epairs.len(), "{mlabel}.pairs len");
            for (ap, ep) in apairs.iter().zip(epairs.iter()) {
                let idx = ep.req("pair_index").as_u64() as usize;
                let plabel = format!("{mlabel}.pairs[{idx}]");
                assert_eq!(
                    ap.req("pair_index").as_u64() as usize,
                    idx,
                    "{plabel}.pair_index"
                );
                assert_eq!(
                    ap.req("ext_full_wraps").as_u64(),
                    ep.req("ext_full_wraps").as_u64(),
                    "{plabel}.ext_full_wraps"
                );
                for bk in [
                    "ood_phase_extrapolated",
                    "nyquist_aliased",
                    "below_min_phase_sep",
                    "compression_induced_collapse",
                    "inherently_sub_threshold",
                ] {
                    assert_eq!(ap.req(bk).as_bool(), ep.req(bk).as_bool(), "{plabel}.{bk}");
                }
                if let Some(eb) = ep.get("yarn_band") {
                    assert_eq!(
                        ap.req("yarn_band").as_str(),
                        eb.as_str(),
                        "{plabel}.yarn_band"
                    );
                }
                let ctx = FloatTolContext {
                    delta_phi: ep.req("delta_phi").as_f64(),
                    r_train: r_trains[idx],
                    alpha,
                    beta,
                    max_logit: 0.0,
                };
                for fk in [
                    "effective_theta",
                    "effective_lambda",
                    "ext_rotations",
                    "delta_phi",
                    "folded_alias_rad",
                    "adj_cosine",
                    "compression_ratio",
                    "phase_excursion_ratio",
                    "ext_max_phase_rad",
                ] {
                    assert_float_tol(&plabel, fk, ap.req(fk).as_f64(), ep.req(fk).as_f64(), ctx);
                }
                if let Some(eg) = ep.get("yarn_gamma") {
                    assert_float_tol(
                        &plabel,
                        "yarn_gamma",
                        ap.req("yarn_gamma").as_f64(),
                        eg.as_f64(),
                        ctx,
                    );
                }
            }
        }
    }
}

/// Pure stdlib SHA-256 hex digest for frozen fixture provenance verification.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let (chunks, _) = msg.as_chunks::<64>();
    for chunk in chunks {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        let delta = [a, b, c, d, e, f, g, hh];
        for (slot, add) in h.iter_mut().zip(delta) {
            *slot = slot.wrapping_add(add);
        }
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}
