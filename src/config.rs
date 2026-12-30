use crate::error::{ErrorCode, ProbeError};

pub const MAX_INPUT_BYTES: usize = 1_048_576;
pub const MAX_JSON_DEPTH: usize = 16;
pub const MAX_JSON_OBJECT_KEYS: usize = 64;
pub const MAX_JSON_STRING_BYTES: usize = 256;
pub const MAX_CLI_ARGS: usize = 64;
pub const MAX_CLI_ARG_BYTES: usize = 256;
pub const MAX_HEAD_DIM: u32 = 4096;
pub const MAX_BASE: f64 = 1e12;
pub const MAX_L_TRAIN: u64 = 16_777_216;
pub const MAX_L_EXT: u64 = 67_108_864;
pub const MAX_EXTENSION_FACTOR: u64 = 1024;
pub const MAX_YARN_BETA: f64 = 1e6;
pub const MIN_YARN_RAMP_WIDTH: f64 = 1e-9;
pub const MIN_PHASE_SEP: f64 = 1e-12;
pub const MAX_STRIDE: u32 = 64;
pub const MAX_SINK_ROWS: usize = 256;
pub const MAX_LOGITS_PER_ROW: usize = 4096;
pub const MAX_LOGIT_ABS: f64 = 1e6;
pub const MIN_LOGIT_SCALE: f64 = 1e-6;
pub const MAX_LOGIT_SCALE: f64 = 1e3;

pub const DEFAULT_ALPHA: f64 = 1.0;
pub const DEFAULT_BETA: f64 = 32.0;
pub const DEFAULT_MIN_PHASE_SEP: f64 = 0.08;
pub const DEFAULT_POSITION_STRIDE: u32 = 1;
pub const DEFAULT_LOGIT_SCALE: f64 = 1.0;
pub const DEFAULT_SINK_MASS_THRESHOLD: f64 = 0.50;
pub const DEFAULT_SINK_NORM_ENTROPY_THRESHOLD: f64 = 0.50;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingMethod {
    Unscaled,
    LinearPi,
    NtkAware,
    Yarn,
}

impl ScalingMethod {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unscaled => "unscaled",
            Self::LinearPi => "linear_pi",
            Self::NtkAware => "ntk_aware",
            Self::Yarn => "yarn",
        }
    }

    pub fn parse_name(name: &str) -> Result<Self, ProbeError> {
        match name {
            "unscaled" => Ok(Self::Unscaled),
            "linear_pi" => Ok(Self::LinearPi),
            "ntk_aware" => Ok(Self::NtkAware),
            "yarn" => Ok(Self::Yarn),
            _ => Err(ProbeError::new(
                ErrorCode::InvalidMethods,
                "unknown scaling method; expected one of unscaled, linear_pi, ntk_aware, yarn",
            )),
        }
    }

    pub fn all_default() -> Vec<Self> {
        vec![Self::Unscaled, Self::LinearPi, Self::NtkAware, Self::Yarn]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YarnBand {
    LowFreqInterpolated,
    MidFreqRamp,
    HighFreqUnscaled,
}

impl YarnBand {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LowFreqInterpolated => "low_freq_interpolated",
            Self::MidFreqRamp => "mid_freq_ramp",
            Self::HighFreqUnscaled => "high_freq_unscaled",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RopeSpec {
    pub d: u32,
    pub base: f64,
    pub l_train: u64,
    pub l_ext: u64,
    pub alpha: f64,
    pub beta: f64,
    pub min_phase_sep: f64,
    pub position_stride: u32,
    pub methods: Vec<ScalingMethod>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LogitRowSpec {
    pub row_id: String,
    pub logits: Vec<f64>,
    pub logit_scale: f64,
    pub sink_mass_threshold: f64,
    pub sink_norm_entropy_threshold: f64,
}

/// Validates RFC 8259 JSON number grammar and enforces finite, non-subnormal,
/// and mantissa-only nonzero-underflow rejection.
pub fn parse_strict_f64(token: &str, syntax_err: ErrorCode) -> Result<f64, ProbeError> {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return Err(ProbeError::new(syntax_err, "empty numeric literal"));
    }
    let mut i = 0;
    if bytes[i] == b'-' {
        i += 1;
        if i >= bytes.len() {
            return Err(ProbeError::new(syntax_err, "invalid numeric literal"));
        }
    }
    match bytes[i] {
        b'0' => {
            i += 1;
            if i < bytes.len() && bytes[i].is_ascii_digit() {
                return Err(ProbeError::new(
                    syntax_err,
                    "leading zeros are not allowed in JSON numbers",
                ));
            }
        }
        b'1'..=b'9' => {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        _ => return Err(ProbeError::new(syntax_err, "invalid numeric literal")),
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return Err(ProbeError::new(
                syntax_err,
                "decimal point must be followed by digits",
            ));
        }
    }
    let mantissa_end = i;
    if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
        i += 1;
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return Err(ProbeError::new(
                syntax_err,
                "exponent must contain at least one digit",
            ));
        }
    }
    if i != bytes.len() {
        return Err(ProbeError::new(syntax_err, "invalid numeric literal"));
    }

    // Inspect mantissa digits only so 0e-400 / 0.0e10 are accepted as +0.0.
    let has_nonzero_mantissa = bytes[..mantissa_end]
        .iter()
        .any(|b| matches!(b, b'1'..=b'9'));

    let val: f64 = token
        .parse()
        .map_err(|_| ProbeError::new(syntax_err, "failed to parse numeric literal"))?;

    if !val.is_finite() {
        return Err(ProbeError::new(
            ErrorCode::NonFiniteFloatRejected,
            "numeric literal overflows finite IEEE-754 f64",
        ));
    }

    #[cfg(not(feature = "mutant-d06"))]
    if val.is_subnormal() || (val == 0.0 && has_nonzero_mantissa) {
        return Err(ProbeError::new(
            ErrorCode::SubnormalFloatRejected,
            "subnormal or nonzero-underflow float literal rejected",
        ));
    }

    #[cfg(feature = "mutant-d06")]
    let _ = has_nonzero_mantissa;

    Ok(if val == 0.0 { 0.0 } else { val })
}

/// Strictly parses an unsigned integer token matching `^(0|[1-9][0-9]*)$`.
pub fn parse_strict_u64(token: &str, err_code: ErrorCode) -> Result<u64, ProbeError> {
    let bytes = token.as_bytes();
    if bytes.is_empty() {
        return Err(ProbeError::new(err_code, "expected unsigned integer"));
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return Err(ProbeError::new(
            err_code,
            "leading zeros are not allowed in integer fields",
        ));
    }
    if !bytes.iter().all(|b| b.is_ascii_digit()) {
        return Err(ProbeError::new(
            err_code,
            "integer field requires exact non-negative integer token",
        ));
    }
    token
        .parse::<u64>()
        .map_err(|_| ProbeError::new(err_code, "integer literal exceeds u64 range"))
}

/// Validates an IEEE-754 f64 input value and normalizes -0.0 to +0.0.
pub fn validate_input_f64(x: f64) -> Result<f64, ProbeError> {
    if !x.is_finite() {
        return Err(ProbeError::new(
            ErrorCode::NonFiniteFloatRejected,
            "non-finite IEEE-754 f64 input rejected",
        ));
    }
    #[cfg(not(feature = "mutant-d06"))]
    if x.is_subnormal() {
        return Err(ProbeError::new(
            ErrorCode::SubnormalFloatRejected,
            "subnormal IEEE-754 f64 input rejected",
        ));
    }
    Ok(if x == 0.0 { 0.0 } else { x })
}

/// Output-float policy: reject non-finite values without panicking, and
/// flush subnormal outputs / intermediates and -0.0 to +0.0.
pub fn finalize_output_f64(x: f64) -> Result<f64, ProbeError> {
    if !x.is_finite() {
        return Err(ProbeError::new(
            ErrorCode::NonFiniteOutput,
            "non-finite floating-point result encountered",
        ));
    }
    if x.is_subnormal() || x == 0.0 {
        Ok(0.0)
    } else {
        Ok(x)
    }
}

/// Strict identifier allowlist: ^[A-Za-z0-9._-]{1,64}$ (blocks ANSI injection, N-22).
pub fn validate_identifier(s: &str) -> Result<(), ProbeError> {
    if s.is_empty() || s.len() > 64 {
        return Err(ProbeError::new(
            ErrorCode::InvalidIdentifier,
            "identifier must be 1..=64 ASCII characters matching [A-Za-z0-9._-]",
        ));
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(ProbeError::new(
            ErrorCode::InvalidIdentifier,
            "identifier contains disallowed character; allowed set is [A-Za-z0-9._-]",
        ));
    }
    Ok(())
}

/// Validates a non-empty deduplicated scaling methods list.
pub fn validate_methods_list(methods: &[ScalingMethod]) -> Result<(), ProbeError> {
    if methods.is_empty() {
        return Err(ProbeError::new(
            ErrorCode::InvalidMethods,
            "methods list must not be empty",
        ));
    }
    for (idx, m) in methods.iter().enumerate() {
        if methods[..idx].contains(m) {
            return Err(ProbeError::new(
                ErrorCode::InvalidMethods,
                "duplicate scaling method in methods list",
            ));
        }
    }
    Ok(())
}

impl RopeSpec {
    /// Strict first-failure validation precedence:
    /// 1. d range [2, 4096] -> HEAD_DIM_OUT_OF_RANGE (N-02, N-03)
    /// 2. d even -> INVALID_HEAD_DIM_ODD (N-01)
    /// 3. methods non-empty & unique -> INVALID_METHODS
    /// 4. ntk_aware requires d >= 4 -> NTK_REQUIRES_HEAD_DIM_AT_LEAST_4 (N-04)
    /// 5. base finite/non-subnormal and (1.0, 1e12] -> BASE_OUT_OF_RANGE (N-05, N-06)
    /// 6. l_train in [2, 2^24] and l_ext in [2, 2^26] -> CONTEXT_LEN_OUT_OF_RANGE (N-09, N-10)
    /// 7. l_ext >= l_train -> CONTEXT_CONTRACTION_UNSUPPORTED (N-07)
    /// 8. s = l_ext / l_train <= 1024 -> EXTENSION_FACTOR_OUT_OF_RANGE (N-08)
    /// 9. alpha/beta unconditionally validated: 0 <= alpha < beta <= 1e6, beta - alpha >= 1e-9 -> INVALID_YARN_RAMP_BOUNDS (N-11, N-12)
    /// 10. min_phase_sep in [1e-12, PI] -> MIN_PHASE_SEP_OUT_OF_RANGE
    /// 11. position_stride in [1, 64] -> STRIDE_OUT_OF_RANGE (N-13)
    pub fn validate(&self) -> Result<(), ProbeError> {
        if self.d < 2 || self.d > MAX_HEAD_DIM {
            return Err(ProbeError::new(
                ErrorCode::HeadDimOutOfRange,
                "head dimension d must be in 2..=4096",
            ));
        }
        if !self.d.is_multiple_of(2) {
            return Err(ProbeError::new(
                ErrorCode::InvalidHeadDimOdd,
                "head dimension d must be an even integer",
            ));
        }
        validate_methods_list(&self.methods)?;

        #[cfg(not(feature = "mutant-d08"))]
        if self.methods.contains(&ScalingMethod::NtkAware) && self.d < 4 {
            return Err(ProbeError::new(
                ErrorCode::NtkRequiresHeadDimAtLeast4,
                "ntk_aware scaling requires head dimension d >= 4",
            ));
        }

        let base = validate_input_f64(self.base)?;
        if !(base > 1.0 && base <= MAX_BASE) {
            return Err(ProbeError::new(
                ErrorCode::BaseOutOfRange,
                "RoPE base must satisfy 1.0 < base <= 1e12",
            ));
        }

        if self.l_train < 2
            || self.l_train > MAX_L_TRAIN
            || self.l_ext < 2
            || self.l_ext > MAX_L_EXT
        {
            return Err(ProbeError::new(
                ErrorCode::ContextLenOutOfRange,
                "l_train must be in 2..=16777216 and l_ext in 2..=67108864",
            ));
        }
        if self.l_ext < self.l_train {
            return Err(ProbeError::new(
                ErrorCode::ContextContractionUnsupported,
                "context contraction (l_ext < l_train) is unsupported",
            ));
        }
        if self.l_ext > self.l_train * MAX_EXTENSION_FACTOR {
            return Err(ProbeError::new(
                ErrorCode::ExtensionFactorOutOfRange,
                "extension factor l_ext / l_train must be in [1.0, 1024.0]",
            ));
        }

        // Always validate alpha/beta even when yarn is not selected.
        let alpha = validate_input_f64(self.alpha)?;
        let beta = validate_input_f64(self.beta)?;
        if alpha < 0.0
            || beta > MAX_YARN_BETA
            || alpha >= beta
            || (beta - alpha) < MIN_YARN_RAMP_WIDTH
        {
            return Err(ProbeError::new(
                ErrorCode::InvalidYarnRampBounds,
                "YaRN ramp bounds must satisfy 0.0 <= alpha < beta <= 1e6 and (beta - alpha) >= 1e-9",
            ));
        }

        let min_phase_sep = validate_input_f64(self.min_phase_sep)?;
        if !(MIN_PHASE_SEP..=std::f64::consts::PI).contains(&min_phase_sep) {
            return Err(ProbeError::new(
                ErrorCode::MinPhaseSepOutOfRange,
                "min_phase_sep must satisfy 1e-12 <= min_phase_sep <= PI",
            ));
        }

        if !(1..=MAX_STRIDE).contains(&self.position_stride) {
            return Err(ProbeError::new(
                ErrorCode::StrideOutOfRange,
                "position_stride must be in 1..=64",
            ));
        }

        Ok(())
    }
}

impl LogitRowSpec {
    pub fn validate(&self) -> Result<(), ProbeError> {
        validate_identifier(&self.row_id)?;
        if self.logits.is_empty() || self.logits.len() > MAX_LOGITS_PER_ROW {
            return Err(ProbeError::new(
                ErrorCode::LogitRowLenOutOfRange,
                "logit row length must be in 1..=4096",
            ));
        }
        for &z in &self.logits {
            let z = validate_input_f64(z)?;
            if z.abs() > MAX_LOGIT_ABS {
                return Err(ProbeError::new(
                    ErrorCode::LogitOutOfRange,
                    "every logit value must satisfy |z| <= 1e6",
                ));
            }
        }
        let scale = validate_input_f64(self.logit_scale)?;
        if !(MIN_LOGIT_SCALE..=MAX_LOGIT_SCALE).contains(&scale) {
            return Err(ProbeError::new(
                ErrorCode::LogitScaleOutOfRange,
                "logit_scale must satisfy 1e-6 <= logit_scale <= 1e3",
            ));
        }
        let mass_t = validate_input_f64(self.sink_mass_threshold)?;
        if !(mass_t > 0.0 && mass_t <= 1.0) {
            return Err(ProbeError::new(
                ErrorCode::SinkThresholdOutOfRange,
                "sink_mass_threshold must satisfy 0.0 < threshold <= 1.0",
            ));
        }
        let ent_t = validate_input_f64(self.sink_norm_entropy_threshold)?;
        if !(0.0..=1.0).contains(&ent_t) {
            return Err(ProbeError::new(
                ErrorCode::SinkThresholdOutOfRange,
                "sink_norm_entropy_threshold must satisfy 0.0 <= threshold <= 1.0",
            ));
        }
        Ok(())
    }
}
