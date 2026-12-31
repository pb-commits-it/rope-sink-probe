use crate::compare::compute_usable_band_fraction;
use crate::config::{
    finalize_output_f64, validate_input_f64, validate_methods_list, RopeSpec, ScalingMethod,
    MAX_BASE, MAX_EXTENSION_FACTOR, MAX_HEAD_DIM, MAX_L_EXT, MAX_L_TRAIN,
};
use crate::error::{ErrorCode, ProbeError};
use crate::rope::analyze_rope;

pub const SWEEP_SCHEMA_VERSION: &str = "rope-sink-probe-sweep-v1";
pub const DEFAULT_NUM_QUERY_HEADS: u32 = 32;
pub const DEFAULT_NUM_KV_HEADS: u32 = 8;
pub const DEFAULT_NUM_LAYERS: u32 = 32;
pub const DEFAULT_KV_BYTES_PER_ELEM: u32 = 2;
pub const MAX_ARCHITECTURE_DIM: u32 = 256;
pub const MAX_SWEEP_L_EXT_VALUES: usize = 32;
pub const MAX_SWEEP_BASES: usize = 16;
pub const MAX_SWEEP_CELLS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionTopology {
    Mha,
    Mqa,
    Gqa,
}

impl AttentionTopology {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mha => "mha",
            Self::Mqa => "mqa",
            Self::Gqa => "gqa",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchitectureProfile {
    pub num_query_heads: u32,
    pub num_kv_heads: u32,
    pub num_layers: u32,
    pub kv_bytes_per_elem: u32,
}

impl Default for ArchitectureProfile {
    fn default() -> Self {
        Self {
            num_query_heads: DEFAULT_NUM_QUERY_HEADS,
            num_kv_heads: DEFAULT_NUM_KV_HEADS,
            num_layers: DEFAULT_NUM_LAYERS,
            kv_bytes_per_elem: DEFAULT_KV_BYTES_PER_ELEM,
        }
    }
}

impl ArchitectureProfile {
    pub fn validate(&self) -> Result<(), ProbeError> {
        if !(1..=MAX_ARCHITECTURE_DIM).contains(&self.num_query_heads)
            || !(1..=MAX_ARCHITECTURE_DIM).contains(&self.num_kv_heads)
            || !(1..=MAX_ARCHITECTURE_DIM).contains(&self.num_layers)
        {
            return Err(ProbeError::new(
                ErrorCode::InvalidGqaGeometry,
                "num_query_heads, num_kv_heads, and num_layers must be in 1..=256",
            ));
        }
        if !matches!(self.kv_bytes_per_elem, 1 | 2 | 4) {
            return Err(ProbeError::new(
                ErrorCode::InvalidGqaGeometry,
                "kv_bytes_per_elem must be 1, 2, or 4",
            ));
        }
        if self.num_kv_heads > self.num_query_heads
            || !self.num_query_heads.is_multiple_of(self.num_kv_heads)
        {
            return Err(ProbeError::new(
                ErrorCode::InvalidGqaGeometry,
                "num_kv_heads must divide num_query_heads and satisfy num_kv_heads <= num_query_heads",
            ));
        }
        Ok(())
    }

    pub const fn attention_topology(&self) -> AttentionTopology {
        if self.num_kv_heads == self.num_query_heads {
            AttentionTopology::Mha
        } else if self.num_kv_heads == 1 {
            AttentionTopology::Mqa
        } else {
            AttentionTopology::Gqa
        }
    }

    pub const fn gqa_group_size(&self) -> u32 {
        self.num_query_heads / self.num_kv_heads
    }

    /// Computes KV-cache bytes per token assuming full-rotary head_dim == d.
    pub fn kv_cache_bytes_per_token(&self, d: u32) -> Result<u64, ProbeError> {
        2_u64
            .checked_mul(u64::from(self.num_layers))
            .and_then(|v| v.checked_mul(u64::from(self.num_kv_heads)))
            .and_then(|v| v.checked_mul(u64::from(d)))
            .and_then(|v| v.checked_mul(u64::from(self.kv_bytes_per_elem)))
            .ok_or_else(|| {
                ProbeError::new(
                    ErrorCode::InvalidGqaGeometry,
                    "kv_cache_bytes_per_token overflowed u64",
                )
            })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepSpec {
    pub d: u32,
    pub l_train: u64,
    pub l_ext_values: Vec<u64>,
    pub bases: Vec<f64>,
    pub methods: Vec<ScalingMethod>,
    pub architecture: ArchitectureProfile,
    pub alpha: f64,
    pub beta: f64,
    pub min_phase_sep: f64,
    pub position_stride: u32,
    pub llama3_low_freq_factor: f64,
    pub llama3_high_freq_factor: f64,
    pub llama3_factor: Option<f64>,
    pub dynamic_ntk_alpha: f64,
    pub longrope_factors: Option<Vec<f64>>,
    pub max_ood_pairs: u32,
    pub max_collapse_pairs: u32,
    pub max_nyquist_pairs: u32,
    pub max_kv_cache_mib: Option<f64>,
}

impl SweepSpec {
    pub fn validate(&self) -> Result<(Vec<u64>, Vec<f64>), ProbeError> {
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
        if (self.methods.contains(&ScalingMethod::NtkAware)
            || self.methods.contains(&ScalingMethod::DynamicNtk))
            && self.d < 4
        {
            return Err(ProbeError::new(
                ErrorCode::NtkRequiresHeadDimAtLeast4,
                "ntk_aware and dynamic_ntk scaling require head dimension d >= 4",
            ));
        }

        if self.l_train < 2 || self.l_train > MAX_L_TRAIN {
            return Err(ProbeError::new(
                ErrorCode::ContextLenOutOfRange,
                "l_train must be in 2..=16777216",
            ));
        }

        self.architecture.validate()?;

        if self.l_ext_values.is_empty() || self.l_ext_values.len() > MAX_SWEEP_L_EXT_VALUES {
            return Err(ProbeError::new(
                ErrorCode::InvalidSweepSpec,
                "l_ext_values must contain 1..=32 values",
            ));
        }
        let max_allowed_l_ext = MAX_L_EXT.min(self.l_train.saturating_mul(MAX_EXTENSION_FACTOR));
        let mut sorted_l_ext = self.l_ext_values.clone();
        sorted_l_ext.sort_unstable();
        for (idx, &le) in sorted_l_ext.iter().enumerate() {
            if le < self.l_train || le > max_allowed_l_ext {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSweepSpec,
                    "every l_ext value must lie in [l_train, min(67108864, l_train * 1024)]",
                ));
            }
            if idx > 0 && sorted_l_ext[idx - 1] == le {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSweepSpec,
                    "duplicate value in l_ext_values",
                ));
            }
        }

        if self.bases.is_empty() || self.bases.len() > MAX_SWEEP_BASES {
            return Err(ProbeError::new(
                ErrorCode::InvalidSweepSpec,
                "bases must contain 1..=16 values",
            ));
        }
        let mut sorted_bases = Vec::with_capacity(self.bases.len());
        for &b in &self.bases {
            let b = validate_input_f64(b)?;
            if !(b > 1.0 && b <= MAX_BASE) {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSweepSpec,
                    "every RoPE base must satisfy 1.0 < base <= 1e12",
                ));
            }
            sorted_bases.push(b);
        }
        sorted_bases.sort_by(f64::total_cmp);
        for w in sorted_bases.windows(2) {
            if w[0].to_bits() == w[1].to_bits() {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSweepSpec,
                    "duplicate value in bases",
                ));
            }
        }

        if let Some(max_mib) = self.max_kv_cache_mib {
            let max_mib = validate_input_f64(max_mib)?;
            if max_mib <= 0.0 {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSweepSpec,
                    "max_kv_cache_mib must be strictly positive",
                ));
            }
        }

        let total_cells = sorted_l_ext
            .len()
            .checked_mul(sorted_bases.len())
            .and_then(|v| v.checked_mul(self.methods.len()))
            .unwrap_or(usize::MAX);
        if total_cells > MAX_SWEEP_CELLS {
            return Err(ProbeError::new(
                ErrorCode::SweepGridTooLarge,
                "sweep Cartesian grid exceeds maximum of 512 cells",
            ));
        }

        // Validate shared RoPE parameters once using the first (l_ext, base) pair.
        let probe_rope = RopeSpec {
            d: self.d,
            base: sorted_bases[0],
            l_train: self.l_train,
            l_ext: sorted_l_ext[0],
            alpha: self.alpha,
            beta: self.beta,
            min_phase_sep: self.min_phase_sep,
            position_stride: self.position_stride,
            methods: self.methods.clone(),
            llama3_low_freq_factor: self.llama3_low_freq_factor,
            llama3_high_freq_factor: self.llama3_high_freq_factor,
            llama3_factor: self.llama3_factor,
            dynamic_ntk_alpha: self.dynamic_ntk_alpha,
            longrope_factors: self.longrope_factors.clone(),
        };
        probe_rope.validate()?;

        Ok((sorted_l_ext, sorted_bases))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepCellSummary {
    pub l_ext: u64,
    pub base: f64,
    pub method: ScalingMethod,
    pub extension_factor: f64,
    pub attention_topology: AttentionTopology,
    pub gqa_group_size: u32,
    pub kv_cache_bytes: u64,
    pub kv_cache_mib: f64,
    pub ood_pair_count: u32,
    pub collapse_pair_count: u32,
    pub nyquist_pair_count: u32,
    pub anomalous_pair_count: u32,
    pub affected_q_head_pairs: u64,
    pub usable_band_fraction: f64,
    pub max_compression_ratio: f64,
    pub passes_policy: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepSummary {
    pub total_cells: usize,
    pub passing_cells: usize,
    pub failing_cells: usize,
    pub uncovered_l_ext_values: Vec<u64>,
    pub max_safe_l_ext_overall: Option<u64>,
    pub max_safe_l_ext_by_method: Vec<(ScalingMethod, Option<u64>)>,
    pub recommended_cell: Option<SweepCellSummary>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SweepReport {
    pub sorted_l_ext_values: Vec<u64>,
    pub sorted_bases: Vec<f64>,
    pub attention_topology: AttentionTopology,
    pub gqa_group_size: u32,
    pub kv_cache_bytes_per_token: u64,
    pub cells: Vec<SweepCellSummary>,
    pub summary: SweepSummary,
    pub strict_anomalies_detected: bool,
}

/// Evaluates the bounded Cartesian sweep over `(l_ext ascending, base ascending, requested methods)`,
/// computing deduplicated per-head union anomaly counts, total affected query-head rotary pairs
/// per layer, KV-cache footprint, policy compliance, and a deterministic recommended schedule.
pub fn analyze_sweep(spec: &SweepSpec) -> Result<SweepReport, ProbeError> {
    let (sorted_l_ext, sorted_bases) = spec.validate()?;
    let topology = spec.architecture.attention_topology();
    let gqa_group_size = spec.architecture.gqa_group_size();
    let kv_bytes_per_tok = spec.architecture.kv_cache_bytes_per_token(spec.d)?;

    let mut cells =
        Vec::with_capacity(sorted_l_ext.len() * sorted_bases.len() * spec.methods.len());
    for &l_ext in &sorted_l_ext {
        let kv_cache_bytes = kv_bytes_per_tok.checked_mul(l_ext).ok_or_else(|| {
            ProbeError::new(
                ErrorCode::InvalidGqaGeometry,
                "kv_cache_bytes overflowed u64",
            )
        })?;
        let kv_cache_mib = finalize_output_f64((kv_cache_bytes as f64) / 1_048_576.0)?;

        for &base in &sorted_bases {
            let rope_spec = RopeSpec {
                d: spec.d,
                base,
                l_train: spec.l_train,
                l_ext,
                alpha: spec.alpha,
                beta: spec.beta,
                min_phase_sep: spec.min_phase_sep,
                position_stride: spec.position_stride,
                methods: spec.methods.clone(),
                llama3_low_freq_factor: spec.llama3_low_freq_factor,
                llama3_high_freq_factor: spec.llama3_high_freq_factor,
                llama3_factor: spec.llama3_factor,
                dynamic_ntk_alpha: spec.dynamic_ntk_alpha,
                longrope_factors: spec.longrope_factors.clone(),
            };
            let rope_rep = analyze_rope(&rope_spec)?;

            for method_rep in &rope_rep.methods {
                let ood_pair_count = method_rep.summary.ood_phase_extrapolated_pairs.len() as u32;
                let collapse_pair_count =
                    method_rep.summary.compression_induced_collapse_pairs.len() as u32;
                let nyquist_pair_count = method_rep.summary.nyquist_aliased_pairs.len() as u32;
                let anomalous_pair_count = method_rep
                    .pairs
                    .iter()
                    .filter(|p| {
                        p.ood_phase_extrapolated
                            || p.compression_induced_collapse
                            || p.nyquist_aliased
                    })
                    .count() as u32;
                let affected_q_head_pairs =
                    u64::from(anomalous_pair_count) * u64::from(spec.architecture.num_query_heads);
                let usable_band_fraction = compute_usable_band_fraction(method_rep)?;
                let max_compression_ratio = method_rep.summary.max_compression_ratio;

                let kv_ok = match spec.max_kv_cache_mib {
                    Some(cap) => kv_cache_mib <= cap,
                    None => true,
                };
                let passes_policy = ood_pair_count <= spec.max_ood_pairs
                    && collapse_pair_count <= spec.max_collapse_pairs
                    && nyquist_pair_count <= spec.max_nyquist_pairs
                    && kv_ok;

                cells.push(SweepCellSummary {
                    l_ext,
                    base,
                    method: method_rep.method,
                    extension_factor: rope_rep.extension_factor,
                    attention_topology: topology,
                    gqa_group_size,
                    kv_cache_bytes,
                    kv_cache_mib,
                    ood_pair_count,
                    collapse_pair_count,
                    nyquist_pair_count,
                    anomalous_pair_count,
                    affected_q_head_pairs,
                    usable_band_fraction,
                    max_compression_ratio,
                    passes_policy,
                });
            }
        }
    }

    let total_cells = cells.len();
    let passing_cells = cells.iter().filter(|c| c.passes_policy).count();
    let failing_cells = total_cells - passing_cells;

    let mut uncovered_l_ext_values = Vec::new();
    for &le in &sorted_l_ext {
        if !cells.iter().any(|c| c.l_ext == le && c.passes_policy) {
            uncovered_l_ext_values.push(le);
        }
    }

    let max_safe_l_ext_overall = cells
        .iter()
        .filter(|c| c.passes_policy)
        .map(|c| c.l_ext)
        .max();

    let mut max_safe_l_ext_by_method = Vec::with_capacity(spec.methods.len());
    for &method in &spec.methods {
        let best = cells
            .iter()
            .filter(|c| c.method == method && c.passes_policy)
            .map(|c| c.l_ext)
            .max();
        max_safe_l_ext_by_method.push((method, best));
    }

    let recommended_cell = cells
        .iter()
        .filter(|c| c.passes_policy)
        .min_by(|a, b| {
            b.l_ext
                .cmp(&a.l_ext)
                .then_with(|| b.usable_band_fraction.total_cmp(&a.usable_band_fraction))
                .then_with(|| a.max_compression_ratio.total_cmp(&b.max_compression_ratio))
                .then_with(|| a.base.total_cmp(&b.base))
                .then_with(|| a.method.canonical_index().cmp(&b.method.canonical_index()))
        })
        .cloned();

    let strict_anomalies_detected = !uncovered_l_ext_values.is_empty();

    Ok(SweepReport {
        sorted_l_ext_values: sorted_l_ext,
        sorted_bases,
        attention_topology: topology,
        gqa_group_size,
        kv_cache_bytes_per_token: kv_bytes_per_tok,
        cells,
        summary: SweepSummary {
            total_cells,
            passing_cells,
            failing_cells,
            uncovered_l_ext_values,
            max_safe_l_ext_overall,
            max_safe_l_ext_by_method,
            recommended_cell,
        },
        strict_anomalies_detected,
    })
}
