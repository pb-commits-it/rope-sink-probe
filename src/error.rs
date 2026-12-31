use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorCode {
    InvalidCliArgs,
    InputTooLarge,
    InvalidUtf8,
    JsonSyntaxOrNonFinite,
    JsonDepthExceeded,
    JsonObjectTooLarge,
    JsonDuplicateKey,
    JsonSchemaMismatch,
    NonFiniteFloatRejected,
    SubnormalFloatRejected,
    InvalidIdentifier,
    InvalidHeadDimOdd,
    HeadDimOutOfRange,
    NtkRequiresHeadDimAtLeast4,
    InvalidMethods,
    BaseOutOfRange,
    ContextLenOutOfRange,
    ContextContractionUnsupported,
    ExtensionFactorOutOfRange,
    InvalidYarnRampBounds,
    InvalidLlama3Bounds,
    InvalidDynamicNtkAlpha,
    InvalidLongRopeFactors,
    MinPhaseSepOutOfRange,
    StrideOutOfRange,
    RowCountOutOfRange,
    LogitRowLenOutOfRange,
    LogitOutOfRange,
    LogitScaleOutOfRange,
    SinkThresholdOutOfRange,
    InvalidSpectralParams,
    InvalidGqaGeometry,
    SweepGridTooLarge,
    InvalidSweepSpec,
    NonFiniteOutput,
    IoError,
}

impl ErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidCliArgs => "INVALID_CLI_ARGS",
            Self::InputTooLarge => "INPUT_TOO_LARGE",
            Self::InvalidUtf8 => "INVALID_UTF8",
            Self::JsonSyntaxOrNonFinite => "JSON_SYNTAX_OR_NON_FINITE",
            Self::JsonDepthExceeded => "JSON_DEPTH_EXCEEDED",
            Self::JsonObjectTooLarge => "JSON_OBJECT_TOO_LARGE",
            Self::JsonDuplicateKey => "JSON_DUPLICATE_KEY",
            Self::JsonSchemaMismatch => "JSON_SCHEMA_MISMATCH",
            Self::NonFiniteFloatRejected => "NON_FINITE_FLOAT_REJECTED",
            Self::SubnormalFloatRejected => "SUBNORMAL_FLOAT_REJECTED",
            Self::InvalidIdentifier => "INVALID_IDENTIFIER",
            Self::InvalidHeadDimOdd => "INVALID_HEAD_DIM_ODD",
            Self::HeadDimOutOfRange => "HEAD_DIM_OUT_OF_RANGE",
            Self::NtkRequiresHeadDimAtLeast4 => "NTK_REQUIRES_HEAD_DIM_AT_LEAST_4",
            Self::InvalidMethods => "INVALID_METHODS",
            Self::BaseOutOfRange => "BASE_OUT_OF_RANGE",
            Self::ContextLenOutOfRange => "CONTEXT_LEN_OUT_OF_RANGE",
            Self::ContextContractionUnsupported => "CONTEXT_CONTRACTION_UNSUPPORTED",
            Self::ExtensionFactorOutOfRange => "EXTENSION_FACTOR_OUT_OF_RANGE",
            Self::InvalidYarnRampBounds => "INVALID_YARN_RAMP_BOUNDS",
            Self::InvalidLlama3Bounds => "INVALID_LLAMA3_BOUNDS",
            Self::InvalidDynamicNtkAlpha => "INVALID_DYNAMIC_NTK_ALPHA",
            Self::InvalidLongRopeFactors => "INVALID_LONGROPE_FACTORS",
            Self::MinPhaseSepOutOfRange => "MIN_PHASE_SEP_OUT_OF_RANGE",
            Self::StrideOutOfRange => "STRIDE_OUT_OF_RANGE",
            Self::RowCountOutOfRange => "ROW_COUNT_OUT_OF_RANGE",
            Self::LogitRowLenOutOfRange => "LOGIT_ROW_LEN_OUT_OF_RANGE",
            Self::LogitOutOfRange => "LOGIT_OUT_OF_RANGE",
            Self::LogitScaleOutOfRange => "LOGIT_SCALE_OUT_OF_RANGE",
            Self::SinkThresholdOutOfRange => "SINK_THRESHOLD_OUT_OF_RANGE",
            Self::InvalidSpectralParams => "INVALID_SPECTRAL_PARAMS",
            Self::InvalidGqaGeometry => "INVALID_GQA_GEOMETRY",
            Self::SweepGridTooLarge => "SWEEP_GRID_TOO_LARGE",
            Self::InvalidSweepSpec => "INVALID_SWEEP_SPEC",
            Self::NonFiniteOutput => "NON_FINITE_OUTPUT",
            Self::IoError => "IO_ERROR",
        }
    }

    pub const fn exit_code(self) -> u8 {
        match self {
            Self::IoError => 3,
            _ => 2,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeError {
    pub code: ErrorCode,
    pub message: String,
}

impl ProbeError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code.as_str(), self.message)
    }
}

impl std::error::Error for ProbeError {}
