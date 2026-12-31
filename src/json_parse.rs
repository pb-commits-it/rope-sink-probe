use crate::config::{
    parse_strict_f64, parse_strict_u64, validate_identifier, validate_methods_list, LogitRowSpec,
    RopeSpec, ScalingMethod, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_COLLISION_THRESHOLD,
    DEFAULT_DYNAMIC_NTK_ALPHA, DEFAULT_LLAMA3_HIGH_FREQ_FACTOR, DEFAULT_LLAMA3_LOW_FREQ_FACTOR,
    DEFAULT_LOGIT_SCALE, DEFAULT_MIN_PHASE_SEP, DEFAULT_POSITION_STRIDE, DEFAULT_ROPE_KERNEL_GAIN,
    DEFAULT_SINK_MASS_THRESHOLD, DEFAULT_SINK_NORM_ENTROPY_THRESHOLD, DEFAULT_SPECTRAL_LAG_SAMPLES,
    MAX_JSON_DEPTH, MAX_JSON_OBJECT_KEYS, MAX_JSON_STRING_BYTES, MAX_SINK_ROWS,
};
use crate::error::{ErrorCode, ProbeError};
use crate::spectral::SpectralSpec;
use crate::sweep::{
    ArchitectureProfile, SweepSpec, DEFAULT_KV_BYTES_PER_ELEM, DEFAULT_NUM_KV_HEADS,
    DEFAULT_NUM_LAYERS, DEFAULT_NUM_QUERY_HEADS,
};

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    UInt(u64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnalyzeInput {
    pub name: Option<String>,
    pub rope: RopeSpec,
    pub rows: Vec<LogitRowSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SinkInput {
    pub name: Option<String>,
    pub rows: Vec<LogitRowSpec>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompareInput {
    pub name: Option<String>,
    pub rope: RopeSpec,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpectralInput {
    pub name: Option<String>,
    pub spec: SpectralSpec,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepInput {
    pub name: Option<String>,
    pub spec: SweepSpec,
}

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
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

    fn parse_value(&mut self) -> Result<JsonValue, ProbeError> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            ProbeError::new(
                ErrorCode::JsonSyntaxOrNonFinite,
                "unexpected end of JSON input",
            )
        })?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(ProbeError::new(
                ErrorCode::JsonSyntaxOrNonFinite,
                "invalid JSON syntax or non-finite literal",
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, ProbeError> {
        if self
            .bytes
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(lit))
        {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(ProbeError::new(
                ErrorCode::JsonSyntaxOrNonFinite,
                "invalid JSON literal",
            ))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ProbeError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(ProbeError::new(
                ErrorCode::JsonDepthExceeded,
                "JSON nesting depth exceeds maximum of 16",
            ));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries: Vec<(String, JsonValue)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(ProbeError::new(
                    ErrorCode::JsonSyntaxOrNonFinite,
                    "expected string key in JSON object",
                ));
            }
            let key = self.parse_string()?;
            if entries.iter().any(|(k, _)| k == &key) {
                return Err(ProbeError::new(
                    ErrorCode::JsonDuplicateKey,
                    "duplicate key rejected in JSON object",
                ));
            }
            if entries.len() >= MAX_JSON_OBJECT_KEYS {
                return Err(ProbeError::new(
                    ErrorCode::JsonObjectTooLarge,
                    "JSON object exceeds maximum of 64 keys",
                ));
            }
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(ProbeError::new(
                    ErrorCode::JsonSyntaxOrNonFinite,
                    "expected ':' after JSON object key",
                ));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => {
                    return Err(ProbeError::new(
                        ErrorCode::JsonSyntaxOrNonFinite,
                        "expected ',' or '}' in JSON object",
                    ));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, ProbeError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(ProbeError::new(
                ErrorCode::JsonDepthExceeded,
                "JSON nesting depth exceeds maximum of 16",
            ));
        }
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(ProbeError::new(
                        ErrorCode::JsonSyntaxOrNonFinite,
                        "expected ',' or ']' in JSON array",
                    ));
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ProbeError> {
        let Some(raw) = self
            .pos
            .checked_add(4)
            .and_then(|end| self.bytes.get(self.pos..end))
        else {
            return Err(ProbeError::new(
                ErrorCode::JsonSyntaxOrNonFinite,
                "truncated \\u escape sequence",
            ));
        };
        let mut val: u16 = 0;
        for &b in raw {
            if !b.is_ascii_hexdigit() {
                return Err(ProbeError::new(
                    ErrorCode::JsonSyntaxOrNonFinite,
                    "invalid hexadecimal digit in \\u escape",
                ));
            }
            let nibble = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => {
                    return Err(ProbeError::new(
                        ErrorCode::JsonSyntaxOrNonFinite,
                        "invalid hexadecimal digit in \\u escape",
                    ));
                }
            };
            val = (val << 4) | u16::from(nibble);
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_string(&mut self) -> Result<String, ProbeError> {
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
                    let esc = self.peek().ok_or_else(|| {
                        ProbeError::new(
                            ErrorCode::JsonSyntaxOrNonFinite,
                            "unterminated escape sequence in JSON string",
                        )
                    })?;
                    if !esc.is_ascii() {
                        return Err(ProbeError::new(
                            ErrorCode::JsonSyntaxOrNonFinite,
                            "invalid escape sequence in JSON string",
                        ));
                    }
                    self.pos += 1;
                    let ch = match esc {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{0008}',
                        b'f' => '\u{000C}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let u1 = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&u1) {
                                if !self
                                    .bytes
                                    .get(self.pos..)
                                    .is_some_and(|rest| rest.starts_with(b"\\u"))
                                {
                                    return Err(ProbeError::new(
                                        ErrorCode::JsonSyntaxOrNonFinite,
                                        "missing low surrogate in UTF-16 escape pair",
                                    ));
                                }
                                self.pos += 2;
                                let u2 = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&u2) {
                                    return Err(ProbeError::new(
                                        ErrorCode::JsonSyntaxOrNonFinite,
                                        "invalid low surrogate in UTF-16 escape pair",
                                    ));
                                }
                                let cp =
                                    0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                char::from_u32(cp).ok_or_else(|| {
                                    ProbeError::new(
                                        ErrorCode::JsonSyntaxOrNonFinite,
                                        "invalid Unicode scalar in escape pair",
                                    )
                                })?
                            } else {
                                char::from_u32(u1 as u32).ok_or_else(|| {
                                    ProbeError::new(
                                        ErrorCode::JsonSyntaxOrNonFinite,
                                        "lone UTF-16 surrogate rejected",
                                    )
                                })?
                            }
                        }
                        _ => {
                            return Err(ProbeError::new(
                                ErrorCode::JsonSyntaxOrNonFinite,
                                "invalid escape sequence in JSON string",
                            ));
                        }
                    };
                    if out.len() + ch.len_utf8() > MAX_JSON_STRING_BYTES {
                        return Err(ProbeError::new(
                            ErrorCode::InvalidIdentifier,
                            "JSON string exceeds maximum length of 256 bytes",
                        ));
                    }
                    out.push(ch);
                }
                0x00..=0x1F => {
                    return Err(ProbeError::new(
                        ErrorCode::JsonSyntaxOrNonFinite,
                        "unescaped control character in JSON string",
                    ));
                }
                _ => {
                    let ch = self
                        .input
                        .get(self.pos..)
                        .and_then(|s| s.chars().next())
                        .ok_or_else(|| {
                            ProbeError::new(
                                ErrorCode::JsonSyntaxOrNonFinite,
                                "unexpected end of string",
                            )
                        })?;
                    let clen = ch.len_utf8();
                    if out.len() + clen > MAX_JSON_STRING_BYTES {
                        return Err(ProbeError::new(
                            ErrorCode::InvalidIdentifier,
                            "JSON string exceeds maximum length of 256 bytes",
                        ));
                    }
                    out.push(ch);
                    self.pos += clen;
                }
            }
        }
        Err(ProbeError::new(
            ErrorCode::JsonSyntaxOrNonFinite,
            "unterminated JSON string",
        ))
    }

    fn parse_number(&mut self) -> Result<JsonValue, ProbeError> {
        let start = self.pos;
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'-' | b'+' | b'.' | b'0'..=b'9' | b'e' | b'E' => self.pos += 1,
                _ => break,
            }
        }
        let raw = self.input.get(start..self.pos).ok_or_else(|| {
            ProbeError::new(ErrorCode::JsonSyntaxOrNonFinite, "invalid numeric literal")
        })?;
        let val = parse_strict_f64(raw, ErrorCode::JsonSyntaxOrNonFinite)?;
        if let Ok(u) = parse_strict_u64(raw, ErrorCode::JsonSchemaMismatch) {
            Ok(JsonValue::UInt(u))
        } else {
            Ok(JsonValue::Float(val))
        }
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, ProbeError> {
    let mut parser = JsonParser::new(input);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(ProbeError::new(
            ErrorCode::JsonSyntaxOrNonFinite,
            "trailing non-whitespace tokens after JSON document",
        ));
    }
    Ok(value)
}

fn expect_u64(val: JsonValue) -> Result<u64, ProbeError> {
    match val {
        JsonValue::UInt(u) => Ok(u),
        _ => Err(ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "expected non-negative integer token",
        )),
    }
}

fn expect_f64(val: JsonValue) -> Result<f64, ProbeError> {
    match val {
        JsonValue::Float(x) => Ok(x),
        JsonValue::UInt(u) => Ok(u as f64),
        _ => Err(ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "expected JSON number",
        )),
    }
}

fn expect_string(val: JsonValue) -> Result<String, ProbeError> {
    match val {
        JsonValue::String(s) => Ok(s),
        _ => Err(ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "expected JSON string",
        )),
    }
}

fn expect_f64_array(val: JsonValue, err_msg: &str) -> Result<Vec<f64>, ProbeError> {
    let arr = match val {
        JsonValue::Array(a) => a,
        _ => {
            return Err(ProbeError::new(ErrorCode::JsonSchemaMismatch, err_msg));
        }
    };
    let mut parsed = Vec::with_capacity(arr.len());
    for elem in arr {
        parsed.push(expect_f64(elem)?);
    }
    Ok(parsed)
}

fn expect_methods_array(val: JsonValue) -> Result<Vec<ScalingMethod>, ProbeError> {
    let arr = match val {
        JsonValue::Array(a) => a,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "field methods must be a JSON array of strings",
            ));
        }
    };
    let mut parsed = Vec::with_capacity(arr.len());
    for elem in arr {
        let mname = expect_string(elem)?;
        parsed.push(ScalingMethod::parse_name(&mname)?);
    }
    validate_methods_list(&parsed)?;
    Ok(parsed)
}

fn extract_rows(val: JsonValue, require_non_empty: bool) -> Result<Vec<LogitRowSpec>, ProbeError> {
    let items = match val {
        JsonValue::Array(items) => items,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "field rows must be a JSON array",
            ));
        }
    };
    if (require_non_empty && items.is_empty()) || items.len() > MAX_SINK_ROWS {
        return Err(ProbeError::new(
            ErrorCode::RowCountOutOfRange,
            "sink row count exceeds allowed bounds",
        ));
    }
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let entries = match item {
            JsonValue::Object(entries) => entries,
            _ => {
                return Err(ProbeError::new(
                    ErrorCode::JsonSchemaMismatch,
                    "each row entry must be a JSON object",
                ));
            }
        };
        let mut row_id: Option<String> = None;
        let mut logits: Option<Vec<f64>> = None;
        let mut logit_scale = DEFAULT_LOGIT_SCALE;
        let mut sink_mass_threshold = DEFAULT_SINK_MASS_THRESHOLD;
        let mut sink_norm_entropy_threshold = DEFAULT_SINK_NORM_ENTROPY_THRESHOLD;

        for (k, v) in entries {
            match k.as_str() {
                "row_id" => row_id = Some(expect_string(v)?),
                "logits" => {
                    let arr = match v {
                        JsonValue::Array(a) => a,
                        _ => {
                            return Err(ProbeError::new(
                                ErrorCode::JsonSchemaMismatch,
                                "field logits must be a JSON array of numbers",
                            ));
                        }
                    };
                    let mut parsed = Vec::with_capacity(arr.len());
                    for elem in arr {
                        parsed.push(expect_f64(elem)?);
                    }
                    logits = Some(parsed);
                }
                "logit_scale" => logit_scale = expect_f64(v)?,
                "sink_mass_threshold" => sink_mass_threshold = expect_f64(v)?,
                "sink_norm_entropy_threshold" => sink_norm_entropy_threshold = expect_f64(v)?,
                _ => {
                    return Err(ProbeError::new(
                        ErrorCode::JsonSchemaMismatch,
                        "unknown key in sink row object",
                    ));
                }
            }
        }

        let spec = LogitRowSpec {
            row_id: row_id.ok_or_else(|| {
                ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key row_id")
            })?,
            logits: logits.ok_or_else(|| {
                ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key logits")
            })?,
            logit_scale,
            sink_mass_threshold,
            sink_norm_entropy_threshold,
        };
        spec.validate()?;
        rows.push(spec);
    }
    Ok(rows)
}

pub fn extract_analyze_input(val: JsonValue) -> Result<AnalyzeInput, ProbeError> {
    let entries = match val {
        JsonValue::Object(entries) => entries,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "analyze input root must be a JSON object",
            ));
        }
    };

    let mut name: Option<String> = None;
    let mut d: Option<u64> = None;
    let mut base: Option<f64> = None;
    let mut l_train: Option<u64> = None;
    let mut l_ext: Option<u64> = None;
    let mut alpha = DEFAULT_ALPHA;
    let mut beta = DEFAULT_BETA;
    let mut min_phase_sep = DEFAULT_MIN_PHASE_SEP;
    let mut position_stride: u64 = u64::from(DEFAULT_POSITION_STRIDE);
    let mut methods: Option<Vec<ScalingMethod>> = None;
    let mut llama3_low_freq_factor = DEFAULT_LLAMA3_LOW_FREQ_FACTOR;
    let mut llama3_high_freq_factor = DEFAULT_LLAMA3_HIGH_FREQ_FACTOR;
    let mut llama3_factor: Option<f64> = None;
    let mut dynamic_ntk_alpha = DEFAULT_DYNAMIC_NTK_ALPHA;
    let mut longrope_factors: Option<Vec<f64>> = None;
    let mut rows_val: Option<JsonValue> = None;

    for (k, v) in entries {
        match k.as_str() {
            "name" => {
                let s = expect_string(v)?;
                validate_identifier(&s)?;
                name = Some(s);
            }
            "d" => d = Some(expect_u64(v)?),
            "base" => base = Some(expect_f64(v)?),
            "l_train" => l_train = Some(expect_u64(v)?),
            "l_ext" => l_ext = Some(expect_u64(v)?),
            "alpha" => alpha = expect_f64(v)?,
            "beta" => beta = expect_f64(v)?,
            "min_phase_sep" => min_phase_sep = expect_f64(v)?,
            "position_stride" => position_stride = expect_u64(v)?,
            "methods" => methods = Some(expect_methods_array(v)?),
            "llama3_low_freq_factor" => llama3_low_freq_factor = expect_f64(v)?,
            "llama3_high_freq_factor" => llama3_high_freq_factor = expect_f64(v)?,
            "llama3_factor" => llama3_factor = Some(expect_f64(v)?),
            "dynamic_ntk_alpha" => dynamic_ntk_alpha = expect_f64(v)?,
            "longrope_factors" => {
                longrope_factors = Some(expect_f64_array(
                    v,
                    "field longrope_factors must be a JSON array of numbers",
                )?);
            }
            "rows" => rows_val = Some(v),
            _ => {
                return Err(ProbeError::new(
                    ErrorCode::JsonSchemaMismatch,
                    "unknown key in analyze input object",
                ));
            }
        }
    }

    let d_u64 =
        d.ok_or_else(|| ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key d"))?;
    let base_f64 = base.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key base")
    })?;
    let l_train_u64 = l_train.ok_or_else(|| {
        ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "missing required key l_train",
        )
    })?;
    let l_ext_u64 = l_ext.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key l_ext")
    })?;

    let d_u32 = u32::try_from(d_u64).map_err(|_| {
        ProbeError::new(
            ErrorCode::HeadDimOutOfRange,
            "head dimension d must be in 2..=4096",
        )
    })?;
    let stride_u32 = u32::try_from(position_stride).map_err(|_| {
        ProbeError::new(
            ErrorCode::StrideOutOfRange,
            "position_stride must be in 1..=64",
        )
    })?;

    let rope = RopeSpec {
        d: d_u32,
        base: base_f64,
        l_train: l_train_u64,
        l_ext: l_ext_u64,
        alpha,
        beta,
        min_phase_sep,
        position_stride: stride_u32,
        methods: methods.unwrap_or_else(ScalingMethod::all_default),
        llama3_low_freq_factor,
        llama3_high_freq_factor,
        llama3_factor,
        dynamic_ntk_alpha,
        longrope_factors,
    };
    rope.validate()?;

    let rows = match rows_val {
        Some(rv) => extract_rows(rv, false)?,
        None => Vec::new(),
    };

    Ok(AnalyzeInput { name, rope, rows })
}

pub fn extract_compare_input(val: JsonValue) -> Result<CompareInput, ProbeError> {
    let entries = match val {
        JsonValue::Object(entries) => entries,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "compare input root must be a JSON object",
            ));
        }
    };

    let mut name: Option<String> = None;
    let mut d: Option<u64> = None;
    let mut base: Option<f64> = None;
    let mut l_train: Option<u64> = None;
    let mut l_ext: Option<u64> = None;
    let mut alpha = DEFAULT_ALPHA;
    let mut beta = DEFAULT_BETA;
    let mut min_phase_sep = DEFAULT_MIN_PHASE_SEP;
    let mut position_stride: u64 = u64::from(DEFAULT_POSITION_STRIDE);
    let mut methods: Option<Vec<ScalingMethod>> = None;
    let mut llama3_low_freq_factor = DEFAULT_LLAMA3_LOW_FREQ_FACTOR;
    let mut llama3_high_freq_factor = DEFAULT_LLAMA3_HIGH_FREQ_FACTOR;
    let mut llama3_factor: Option<f64> = None;
    let mut dynamic_ntk_alpha = DEFAULT_DYNAMIC_NTK_ALPHA;
    let mut longrope_factors: Option<Vec<f64>> = None;

    for (k, v) in entries {
        match k.as_str() {
            "name" => {
                let s = expect_string(v)?;
                validate_identifier(&s)?;
                name = Some(s);
            }
            "d" => d = Some(expect_u64(v)?),
            "base" => base = Some(expect_f64(v)?),
            "l_train" => l_train = Some(expect_u64(v)?),
            "l_ext" => l_ext = Some(expect_u64(v)?),
            "alpha" => alpha = expect_f64(v)?,
            "beta" => beta = expect_f64(v)?,
            "min_phase_sep" => min_phase_sep = expect_f64(v)?,
            "position_stride" => position_stride = expect_u64(v)?,
            "methods" => methods = Some(expect_methods_array(v)?),
            "llama3_low_freq_factor" => llama3_low_freq_factor = expect_f64(v)?,
            "llama3_high_freq_factor" => llama3_high_freq_factor = expect_f64(v)?,
            "llama3_factor" => llama3_factor = Some(expect_f64(v)?),
            "dynamic_ntk_alpha" => dynamic_ntk_alpha = expect_f64(v)?,
            "longrope_factors" => {
                longrope_factors = Some(expect_f64_array(
                    v,
                    "field longrope_factors must be a JSON array of numbers",
                )?);
            }
            _ => {
                return Err(ProbeError::new(
                    ErrorCode::JsonSchemaMismatch,
                    "unknown key in compare input object",
                ));
            }
        }
    }

    let d_u64 =
        d.ok_or_else(|| ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key d"))?;
    let base_f64 = base.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key base")
    })?;
    let l_train_u64 = l_train.ok_or_else(|| {
        ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "missing required key l_train",
        )
    })?;
    let l_ext_u64 = l_ext.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key l_ext")
    })?;

    let d_u32 = u32::try_from(d_u64).map_err(|_| {
        ProbeError::new(
            ErrorCode::HeadDimOutOfRange,
            "head dimension d must be in 2..=4096",
        )
    })?;
    let stride_u32 = u32::try_from(position_stride).map_err(|_| {
        ProbeError::new(
            ErrorCode::StrideOutOfRange,
            "position_stride must be in 1..=64",
        )
    })?;

    let resolved_methods = methods.unwrap_or_else(|| {
        if d_u32 == 2 {
            ScalingMethod::all_non_ntk_v02()
        } else {
            ScalingMethod::all_v02()
        }
    });

    let rope = RopeSpec {
        d: d_u32,
        base: base_f64,
        l_train: l_train_u64,
        l_ext: l_ext_u64,
        alpha,
        beta,
        min_phase_sep,
        position_stride: stride_u32,
        methods: resolved_methods,
        llama3_low_freq_factor,
        llama3_high_freq_factor,
        llama3_factor,
        dynamic_ntk_alpha,
        longrope_factors,
    };
    rope.validate()?;

    Ok(CompareInput { name, rope })
}

pub fn extract_spectral_input(val: JsonValue) -> Result<SpectralInput, ProbeError> {
    let entries = match val {
        JsonValue::Object(entries) => entries,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "spectral input root must be a JSON object",
            ));
        }
    };

    let mut name: Option<String> = None;
    let mut d: Option<u64> = None;
    let mut base: Option<f64> = None;
    let mut l_train: Option<u64> = None;
    let mut l_ext: Option<u64> = None;
    let mut alpha = DEFAULT_ALPHA;
    let mut beta = DEFAULT_BETA;
    let mut min_phase_sep = DEFAULT_MIN_PHASE_SEP;
    let mut position_stride: u64 = u64::from(DEFAULT_POSITION_STRIDE);
    let mut methods: Option<Vec<ScalingMethod>> = None;
    let mut llama3_low_freq_factor = DEFAULT_LLAMA3_LOW_FREQ_FACTOR;
    let mut llama3_high_freq_factor = DEFAULT_LLAMA3_HIGH_FREQ_FACTOR;
    let mut llama3_factor: Option<f64> = None;
    let mut dynamic_ntk_alpha = DEFAULT_DYNAMIC_NTK_ALPHA;
    let mut longrope_factors: Option<Vec<f64>> = None;
    let mut rows_val: Option<JsonValue> = None;
    let mut lag_samples: u64 = DEFAULT_SPECTRAL_LAG_SAMPLES as u64;
    let mut mainlobe_radius: Option<u64> = None;
    let mut collision_threshold = DEFAULT_COLLISION_THRESHOLD;
    let mut rope_kernel_gain = DEFAULT_ROPE_KERNEL_GAIN;
    let mut query_position: Option<u64> = None;

    for (k, v) in entries {
        match k.as_str() {
            "name" => {
                let s = expect_string(v)?;
                validate_identifier(&s)?;
                name = Some(s);
            }
            "d" => d = Some(expect_u64(v)?),
            "base" => base = Some(expect_f64(v)?),
            "l_train" => l_train = Some(expect_u64(v)?),
            "l_ext" => l_ext = Some(expect_u64(v)?),
            "alpha" => alpha = expect_f64(v)?,
            "beta" => beta = expect_f64(v)?,
            "min_phase_sep" => min_phase_sep = expect_f64(v)?,
            "position_stride" => position_stride = expect_u64(v)?,
            "methods" => methods = Some(expect_methods_array(v)?),
            "llama3_low_freq_factor" => llama3_low_freq_factor = expect_f64(v)?,
            "llama3_high_freq_factor" => llama3_high_freq_factor = expect_f64(v)?,
            "llama3_factor" => llama3_factor = Some(expect_f64(v)?),
            "dynamic_ntk_alpha" => dynamic_ntk_alpha = expect_f64(v)?,
            "longrope_factors" => {
                longrope_factors = Some(expect_f64_array(
                    v,
                    "field longrope_factors must be a JSON array of numbers",
                )?);
            }
            "rows" => rows_val = Some(v),
            "lag_samples" => lag_samples = expect_u64(v)?,
            "mainlobe_radius" => mainlobe_radius = Some(expect_u64(v)?),
            "collision_threshold" => collision_threshold = expect_f64(v)?,
            "rope_kernel_gain" => rope_kernel_gain = expect_f64(v)?,
            "query_position" => query_position = Some(expect_u64(v)?),
            _ => {
                return Err(ProbeError::new(
                    ErrorCode::JsonSchemaMismatch,
                    "unknown key in spectral input object",
                ));
            }
        }
    }

    let d_u64 =
        d.ok_or_else(|| ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key d"))?;
    let base_f64 = base.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key base")
    })?;
    let l_train_u64 = l_train.ok_or_else(|| {
        ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "missing required key l_train",
        )
    })?;
    let l_ext_u64 = l_ext.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key l_ext")
    })?;

    let d_u32 = u32::try_from(d_u64).map_err(|_| {
        ProbeError::new(
            ErrorCode::HeadDimOutOfRange,
            "head dimension d must be in 2..=4096",
        )
    })?;
    let stride_u32 = u32::try_from(position_stride).map_err(|_| {
        ProbeError::new(
            ErrorCode::StrideOutOfRange,
            "position_stride must be in 1..=64",
        )
    })?;
    let lag_samples_usize = usize::try_from(lag_samples).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidSpectralParams,
            "lag_samples must be in 16..=2048",
        )
    })?;

    let rope = RopeSpec {
        d: d_u32,
        base: base_f64,
        l_train: l_train_u64,
        l_ext: l_ext_u64,
        alpha,
        beta,
        min_phase_sep,
        position_stride: stride_u32,
        methods: methods.unwrap_or_else(ScalingMethod::all_default),
        llama3_low_freq_factor,
        llama3_high_freq_factor,
        llama3_factor,
        dynamic_ntk_alpha,
        longrope_factors,
    };
    rope.validate()?;

    let rows = match rows_val {
        Some(rv) => extract_rows(rv, false)?,
        None => Vec::new(),
    };

    let spec = SpectralSpec {
        rope,
        rows,
        lag_samples: lag_samples_usize,
        mainlobe_radius,
        collision_threshold,
        rope_kernel_gain,
        query_position,
    };
    spec.validate()?;

    Ok(SpectralInput { name, spec })
}

pub fn extract_sweep_input(val: JsonValue) -> Result<SweepInput, ProbeError> {
    let entries = match val {
        JsonValue::Object(entries) => entries,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "sweep input root must be a JSON object",
            ));
        }
    };

    let mut name: Option<String> = None;
    let mut d: Option<u64> = None;
    let mut l_train: Option<u64> = None;
    let mut l_ext_values: Option<Vec<u64>> = None;
    let mut bases: Option<Vec<f64>> = None;
    let mut methods: Option<Vec<ScalingMethod>> = None;
    let mut num_query_heads: u64 = u64::from(DEFAULT_NUM_QUERY_HEADS);
    let mut num_kv_heads: u64 = u64::from(DEFAULT_NUM_KV_HEADS);
    let mut num_layers: u64 = u64::from(DEFAULT_NUM_LAYERS);
    let mut kv_bytes_per_elem: u64 = u64::from(DEFAULT_KV_BYTES_PER_ELEM);
    let mut alpha = DEFAULT_ALPHA;
    let mut beta = DEFAULT_BETA;
    let mut min_phase_sep = DEFAULT_MIN_PHASE_SEP;
    let mut position_stride: u64 = u64::from(DEFAULT_POSITION_STRIDE);
    let mut llama3_low_freq_factor = DEFAULT_LLAMA3_LOW_FREQ_FACTOR;
    let mut llama3_high_freq_factor = DEFAULT_LLAMA3_HIGH_FREQ_FACTOR;
    let mut llama3_factor: Option<f64> = None;
    let mut dynamic_ntk_alpha = DEFAULT_DYNAMIC_NTK_ALPHA;
    let mut longrope_factors: Option<Vec<f64>> = None;
    let mut max_ood_pairs: u64 = 0;
    let mut max_collapse_pairs: u64 = 0;
    let mut max_nyquist_pairs: u64 = 0;
    let mut max_kv_cache_mib: Option<f64> = None;

    for (k, v) in entries {
        match k.as_str() {
            "name" => {
                let s = expect_string(v)?;
                validate_identifier(&s)?;
                name = Some(s);
            }
            "d" => d = Some(expect_u64(v)?),
            "l_train" => l_train = Some(expect_u64(v)?),
            "l_ext_values" => {
                let arr = match v {
                    JsonValue::Array(a) => a,
                    _ => {
                        return Err(ProbeError::new(
                            ErrorCode::JsonSchemaMismatch,
                            "field l_ext_values must be a JSON array of integers",
                        ));
                    }
                };
                let mut parsed = Vec::with_capacity(arr.len());
                for elem in arr {
                    parsed.push(expect_u64(elem)?);
                }
                l_ext_values = Some(parsed);
            }
            "bases" => {
                bases = Some(expect_f64_array(
                    v,
                    "field bases must be a JSON array of numbers",
                )?);
            }
            "methods" => methods = Some(expect_methods_array(v)?),
            "num_query_heads" => num_query_heads = expect_u64(v)?,
            "num_kv_heads" => num_kv_heads = expect_u64(v)?,
            "num_layers" => num_layers = expect_u64(v)?,
            "kv_bytes_per_elem" => kv_bytes_per_elem = expect_u64(v)?,
            "alpha" => alpha = expect_f64(v)?,
            "beta" => beta = expect_f64(v)?,
            "min_phase_sep" => min_phase_sep = expect_f64(v)?,
            "position_stride" => position_stride = expect_u64(v)?,
            "llama3_low_freq_factor" => llama3_low_freq_factor = expect_f64(v)?,
            "llama3_high_freq_factor" => llama3_high_freq_factor = expect_f64(v)?,
            "llama3_factor" => llama3_factor = Some(expect_f64(v)?),
            "dynamic_ntk_alpha" => dynamic_ntk_alpha = expect_f64(v)?,
            "longrope_factors" => {
                longrope_factors = Some(expect_f64_array(
                    v,
                    "field longrope_factors must be a JSON array of numbers",
                )?);
            }
            "max_ood_pairs" => max_ood_pairs = expect_u64(v)?,
            "max_collapse_pairs" => max_collapse_pairs = expect_u64(v)?,
            "max_nyquist_pairs" => max_nyquist_pairs = expect_u64(v)?,
            "max_kv_cache_mib" => max_kv_cache_mib = Some(expect_f64(v)?),
            _ => {
                return Err(ProbeError::new(
                    ErrorCode::JsonSchemaMismatch,
                    "unknown key in sweep input object",
                ));
            }
        }
    }

    let d_u64 =
        d.ok_or_else(|| ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key d"))?;
    let l_train_u64 = l_train.ok_or_else(|| {
        ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "missing required key l_train",
        )
    })?;
    let l_ext_values = l_ext_values.ok_or_else(|| {
        ProbeError::new(
            ErrorCode::JsonSchemaMismatch,
            "missing required key l_ext_values",
        )
    })?;
    let bases = bases.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key bases")
    })?;

    let d_u32 = u32::try_from(d_u64).map_err(|_| {
        ProbeError::new(
            ErrorCode::HeadDimOutOfRange,
            "head dimension d must be in 2..=4096",
        )
    })?;
    let stride_u32 = u32::try_from(position_stride).map_err(|_| {
        ProbeError::new(
            ErrorCode::StrideOutOfRange,
            "position_stride must be in 1..=64",
        )
    })?;
    let q_heads = u32::try_from(num_query_heads).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidGqaGeometry,
            "num_query_heads must be in 1..=256",
        )
    })?;
    let kv_heads = u32::try_from(num_kv_heads).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidGqaGeometry,
            "num_kv_heads must be in 1..=256",
        )
    })?;
    let layers = u32::try_from(num_layers).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidGqaGeometry,
            "num_layers must be in 1..=256",
        )
    })?;
    let kv_bytes = u32::try_from(kv_bytes_per_elem).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidGqaGeometry,
            "kv_bytes_per_elem must be 1, 2, or 4",
        )
    })?;
    let max_ood = u32::try_from(max_ood_pairs).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidSweepSpec,
            "max_ood_pairs exceeds u32 range",
        )
    })?;
    let max_col = u32::try_from(max_collapse_pairs).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidSweepSpec,
            "max_collapse_pairs exceeds u32 range",
        )
    })?;
    let max_nyq = u32::try_from(max_nyquist_pairs).map_err(|_| {
        ProbeError::new(
            ErrorCode::InvalidSweepSpec,
            "max_nyquist_pairs exceeds u32 range",
        )
    })?;

    let spec = SweepSpec {
        d: d_u32,
        l_train: l_train_u64,
        l_ext_values,
        bases,
        methods: methods.unwrap_or_else(ScalingMethod::all_default),
        architecture: ArchitectureProfile {
            num_query_heads: q_heads,
            num_kv_heads: kv_heads,
            num_layers: layers,
            kv_bytes_per_elem: kv_bytes,
        },
        alpha,
        beta,
        min_phase_sep,
        position_stride: stride_u32,
        llama3_low_freq_factor,
        llama3_high_freq_factor,
        llama3_factor,
        dynamic_ntk_alpha,
        longrope_factors,
        max_ood_pairs: max_ood,
        max_collapse_pairs: max_col,
        max_nyquist_pairs: max_nyq,
        max_kv_cache_mib,
    };
    spec.validate()?;

    Ok(SweepInput { name, spec })
}

pub fn extract_sink_input(val: JsonValue) -> Result<SinkInput, ProbeError> {
    let entries = match val {
        JsonValue::Object(entries) => entries,
        _ => {
            return Err(ProbeError::new(
                ErrorCode::JsonSchemaMismatch,
                "sink input root must be a JSON object",
            ));
        }
    };
    let mut name: Option<String> = None;
    let mut rows_val: Option<JsonValue> = None;

    for (k, v) in entries {
        match k.as_str() {
            "name" => {
                let s = expect_string(v)?;
                validate_identifier(&s)?;
                name = Some(s);
            }
            "rows" => rows_val = Some(v),
            _ => {
                return Err(ProbeError::new(
                    ErrorCode::JsonSchemaMismatch,
                    "unknown key in sink input object",
                ));
            }
        }
    }

    let rv = rows_val.ok_or_else(|| {
        ProbeError::new(ErrorCode::JsonSchemaMismatch, "missing required key rows")
    })?;
    let rows = extract_rows(rv, true)?;

    Ok(SinkInput { name, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_name_field(raw: &str) -> Result<String, ProbeError> {
        match parse_json(raw)? {
            JsonValue::Object(entries) => match entries.into_iter().find(|(k, _)| k == "name") {
                Some((_, JsonValue::String(s))) => Ok(s),
                _ => panic!("expected string name field"),
            },
            _ => panic!("expected JSON object"),
        }
    }

    #[test]
    fn rejects_multibyte_utf8_in_unicode_escape_without_panicking() {
        for raw in [
            "{\"name\":\"\\u12€\"}",
            "{\"\\u12€\":1}",
            "{\"name\":\"\\u€123\"}",
            "{\"name\":\"\\u1€23\"}",
            "{\"name\":\"\\u123€\"}",
            "{\"name\":\"\\u12é\"}",
            "{\"name\":\"\\u€€\"}",
            "{\"name\":\"\\u12😀\"}",
            "{\"name\":\"\\uD83D\\u12€\"}",
            "{\"name\":\"\\uD83D€\"}",
            "{\"name\":\"\\€\"}",
        ] {
            let err = parse_json(raw).expect_err(&format!("must reject {raw:?}"));
            assert_eq!(
                err.code,
                ErrorCode::JsonSyntaxOrNonFinite,
                "unexpected error code for {raw:?}: {err:?}"
            );
            assert_eq!(err.code.exit_code(), 2);
        }
    }

    #[test]
    fn rejects_signed_non_hex_and_truncated_unicode_escapes() {
        for raw in [
            "{\"name\":\"\\u+06b\"}",
            "{\"name\":\"\\u-001\"}",
            "{\"name\":\"\\u12\"}",
            "{\"name\":\"\\u12\"",
            "{\"name\":\"\\u12",
            "{\"name\":\"\\u\"",
            "{\"name\":\"\\u",
            "{\"name\":\"\\u00g0\"}",
            "{\"name\":\"\\uD83D\"}",
            "{\"name\":\"\\uDC00\"}",
            "{\"name\":\"\\uD83D\\u0041\"}",
            "{\"name\":\"\\uD83D\\u12\"",
        ] {
            let err = parse_json(raw).expect_err(&format!("must reject {raw:?}"));
            assert_eq!(
                err.code,
                ErrorCode::JsonSyntaxOrNonFinite,
                "unexpected error code for {raw:?}: {err:?}"
            );
            assert_eq!(err.code.exit_code(), 2);
        }
    }

    #[test]
    fn valid_bmp_and_surrogate_unicode_escapes_decode_accurately() {
        assert_eq!(
            parse_name_field("{\"name\":\"\\u0041\\u0062\\u0039\"}").expect("ASCII BMP"),
            "Ab9"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"\\u20ac\\u20AC\\u03b1\\u03A9\"}").expect("non-ASCII BMP"),
            "€€αΩ"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"\\u0000\\u001f\\u007f\"}").expect("control BMP"),
            "\0\u{1f}\u{7f}"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"\\uD83D\\uDE00\"}").expect("surrogate pair U+1F600"),
            "😀"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"\\ud834\\udd1e\"}").expect("lowercase surrogate pair"),
            "𝄞"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"\\uD800\\uDC00\\uDBFF\\uDFFF\"}")
                .expect("min/max surrogate pairs"),
            "\u{10000}\u{10FFFF}"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"a€😀b\"}").expect("literal multibyte UTF-8"),
            "a€😀b"
        );
        assert_eq!(
            parse_name_field("{\"name\":\"\\u1234€\"}").expect("BMP escape before multibyte UTF-8"),
            "\u{1234}€"
        );
    }
}
