use crate::config::{
    finalize_output_f64, validate_input_f64, LogitRowSpec, RopeSpec, ScalingMethod,
    MAX_MAINLOBE_RADIUS, MAX_ROPE_KERNEL_GAIN, MAX_SPECTRAL_LAG_SAMPLES, MIN_MAINLOBE_RADIUS,
    MIN_SPECTRAL_LAG_SAMPLES,
};
use crate::error::{ErrorCode, ProbeError};
use crate::rope::{analyze_rope, RopeReport};
use crate::sink::{
    analyze_sink_row, analyze_sink_row_with_bias, compute_sink_spectral_metrics, SinkRowReport,
};
use std::collections::BTreeSet;

pub const SPECTRAL_SCHEMA_VERSION: &str = "rope-sink-probe-spectral-v1";

#[derive(Clone, Debug, PartialEq)]
pub struct SpectralSpec {
    pub rope: RopeSpec,
    pub rows: Vec<LogitRowSpec>,
    pub lag_samples: usize,
    pub mainlobe_radius: Option<u64>,
    pub collision_threshold: f64,
    pub rope_kernel_gain: f64,
    pub query_position: Option<u64>,
}

impl SpectralSpec {
    pub fn validate(&self) -> Result<(), ProbeError> {
        self.rope.validate()?;
        for row in &self.rows {
            row.validate()?;
        }
        if !(MIN_SPECTRAL_LAG_SAMPLES..=MAX_SPECTRAL_LAG_SAMPLES).contains(&self.lag_samples) {
            return Err(ProbeError::new(
                ErrorCode::InvalidSpectralParams,
                "lag_samples must be in 16..=2048",
            ));
        }
        if let Some(radius) = self.mainlobe_radius {
            if !(MIN_MAINLOBE_RADIUS..=MAX_MAINLOBE_RADIUS).contains(&radius) {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSpectralParams,
                    "mainlobe_radius must be in 1..=64",
                ));
            }
        }
        let threshold = validate_input_f64(self.collision_threshold)?;
        if !(threshold > 0.0 && threshold < 1.0) {
            return Err(ProbeError::new(
                ErrorCode::InvalidSpectralParams,
                "collision_threshold must satisfy 0.0 < threshold < 1.0",
            ));
        }
        let gain = validate_input_f64(self.rope_kernel_gain)?;
        if !(0.0..=MAX_ROPE_KERNEL_GAIN).contains(&gain) {
            return Err(ProbeError::new(
                ErrorCode::InvalidSpectralParams,
                "rope_kernel_gain must satisfy 0.0 <= gain <= 64.0",
            ));
        }
        let max_row_len = self
            .rows
            .iter()
            .map(|r| r.logits.len() as u64)
            .max()
            .unwrap_or(0);
        if let Some(q) = self.query_position {
            if q >= self.rope.l_ext {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSpectralParams,
                    "query_position must satisfy query_position < l_ext",
                ));
            }
            if max_row_len > 0 && q < max_row_len - 1 {
                return Err(ProbeError::new(
                    ErrorCode::InvalidSpectralParams,
                    "query_position must be at least max_row_len - 1 so all keys satisfy j <= query_position",
                ));
            }
        } else if max_row_len > self.rope.l_ext {
            return Err(ProbeError::new(
                ErrorCode::InvalidSpectralParams,
                "logit row length must not exceed l_ext when query_position is omitted",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledSinkRowReport {
    pub row_id: String,
    pub row_len: usize,
    pub query_position: u64,
    pub baseline_pos0_mass: f64,
    pub coupled_pos0_mass: f64,
    pub delta_pos0_mass: f64,
    pub baseline_entropy_nats: f64,
    pub coupled_entropy_nats: f64,
    pub delta_entropy_nats: f64,
    pub sink_amplification_ratio: Option<f64>,
    pub baseline_hhi: f64,
    pub coupled_hhi: f64,
    pub baseline_renyi2_nats: f64,
    pub coupled_renyi2_nats: f64,
    pub baseline_top1_top2_logit_gap: f64,
    pub coupled_top1_top2_logit_gap: f64,
    pub baseline_top1_sink_flag: bool,
    pub baseline_pos0_sink_flag: bool,
    pub coupled_pos0_sink_flag: bool,
    pub sink_induced_flag: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MethodSpectralReport {
    pub method: ScalingMethod,
    pub lag_count: usize,
    pub effective_mainlobe_radius: u64,
    pub mean_sq_kernel_energy: f64,
    pub peak_sidelobe_abs: f64,
    pub peak_sidelobe_lag: Option<u64>,
    pub high_freq_band_energy: f64,
    pub mid_freq_band_energy: f64,
    pub low_freq_band_energy: f64,
    pub effective_spectral_rank: f64,
    pub collision_lag_count: usize,
    pub top_collision_lags: Vec<(u64, f64)>,
    pub sampled_curve: Vec<(u64, f64)>,
    pub coupled_sink_rows: Vec<CoupledSinkRowReport>,
    pub sink_induced_rows: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpectralReport {
    pub rope: RopeReport,
    pub lag_grid: Vec<u64>,
    pub baseline_sink_rows: Vec<SinkRowReport>,
    pub methods: Vec<MethodSpectralReport>,
    pub strict_anomalies_detected: bool,
}

/// Pure integer-only deterministic lag grid over `1..=l_ext - 1` using dyadic octave
/// subdivision. Uses zero floating-point arithmetic so grids match across platforms.
pub fn build_lag_grid(l_train: u64, l_ext: u64, lag_samples: usize) -> Vec<u64> {
    let max_lag = l_ext - 1;
    if max_lag <= lag_samples as u64 {
        return (1..=max_lag).collect();
    }

    let mut set = BTreeSet::new();
    set.insert(1);
    set.insert(l_train - 1);
    if l_train <= max_lag {
        set.insert(l_train);
    }
    set.insert(max_lag);

    let dense_end = 64_u64.min((lag_samples / 2) as u64).min(max_lag);
    for lag in 1..=dense_end {
        set.insert(lag);
    }

    let k_min = 63 - dense_end.leading_zeros();
    let k_max = 63 - max_lag.leading_zeros();
    let mut octaves: Vec<(u64, u64)> = Vec::new();
    for k in k_min..=k_max {
        let lo = dense_end.max(1_u64 << k);
        let hi = max_lag.min(((1_u128 << (k + 1)) - 1) as u64);
        if hi > lo {
            octaves.push((lo, hi));
        }
    }

    let remaining = lag_samples.saturating_sub(set.len());
    let m = octaves.len();
    if m > 0 && remaining > 0 {
        for (idx, &(lo, hi)) in octaves.iter().enumerate() {
            let q = remaining / m + usize::from(idx < remaining % m);
            if q > 0 {
                let span = u128::from(hi - lo);
                let q128 = q as u128;
                for t in 1..=q {
                    let lag = lo + ((t as u128 * span) / q128) as u64;
                    set.insert(lag);
                }
            }
        }
    }

    set.into_iter().collect()
}

/// Evaluates the RoPE relative-position kernel `K(lag) = (1 / P) * sum_i cos(lag * theta_i)`.
pub fn compute_rope_kernel(thetas: &[f64], lag: u64) -> Result<f64, ProbeError> {
    if lag == 0 {
        return Ok(1.0);
    }
    let p = thetas.len() as f64;
    let lag_f = lag as f64;
    let mut sum = 0.0_f64;
    for &theta in thetas {
        let arg = finalize_output_f64(lag_f * theta)?;
        #[cfg(feature = "mutant-spectral-kernel")]
        {
            sum += arg.sin();
        }
        #[cfg(not(feature = "mutant-spectral-kernel"))]
        {
            sum += arg.cos();
        }
    }
    finalize_output_f64((sum / p).clamp(-1.0, 1.0))
}

/// Computes the cancellation-free effective spectral rank using exact half-angle
/// weights `w_i = 2 * sin^2(stride * theta_i / 2)`, returning `0.0` when all weights
/// vanish and a value in `[1.0, P]` otherwise.
pub fn compute_effective_spectral_rank(
    thetas: &[f64],
    position_stride: u32,
) -> Result<f64, ProbeError> {
    let p = thetas.len();
    let stride_f = f64::from(position_stride);
    let mut weights = Vec::with_capacity(p);
    let mut weight_sum = 0.0_f64;
    for &theta in thetas {
        let dphi = finalize_output_f64(stride_f * theta)?;
        let half = finalize_output_f64(0.5 * dphi)?;
        let s = half.sin();
        let w = finalize_output_f64(2.0 * s * s)?;
        weights.push(w);
        weight_sum += w;
    }
    weight_sum = finalize_output_f64(weight_sum)?;
    if weight_sum == 0.0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f64;
    for w in weights {
        let prob = w / weight_sum;
        sum_sq += prob * prob;
    }
    sum_sq = finalize_output_f64(sum_sq)?;
    if sum_sq == 0.0 {
        return Ok(0.0);
    }
    finalize_output_f64((1.0 / sum_sq).clamp(1.0, p as f64))
}

/// Runs positional collision spectral analysis and optional causal RoPE-coupled
/// attention-sink diagnostics across all requested scaling schedules.
pub fn analyze_spectral(spec: &SpectralSpec) -> Result<SpectralReport, ProbeError> {
    spec.validate()?;

    let rope = analyze_rope(&spec.rope)?;
    let lag_grid = build_lag_grid(spec.rope.l_train, spec.rope.l_ext, spec.lag_samples);
    let max_lag = spec.rope.l_ext - 1;

    // Partition base spectrum pair indices by training rotation bands (alpha..=beta).
    let mut high_indices = Vec::new();
    let mut mid_indices = Vec::new();
    let mut low_indices = Vec::new();
    for bp in &rope.base_spectrum {
        let idx = bp.pair_index as usize;
        if bp.train_rotations > spec.rope.beta {
            high_indices.push(idx);
        } else if bp.train_rotations < spec.rope.alpha {
            low_indices.push(idx);
        } else {
            mid_indices.push(idx);
        }
    }

    // Evaluate baseline (uncoupled) sink rows once.
    let mut baseline_sink_rows = Vec::with_capacity(spec.rows.len());
    let mut baseline_scaled_logits = Vec::with_capacity(spec.rows.len());
    let mut baseline_metrics = Vec::with_capacity(spec.rows.len());
    for row_spec in &spec.rows {
        let base_rep = analyze_sink_row(row_spec)?;
        let mut scaled = Vec::with_capacity(row_spec.logits.len());
        for &z in &row_spec.logits {
            scaled.push(finalize_output_f64(row_spec.logit_scale * z)?);
        }
        let metrics = compute_sink_spectral_metrics(&base_rep, &scaled)?;
        baseline_sink_rows.push(base_rep);
        baseline_scaled_logits.push(scaled);
        baseline_metrics.push(metrics);
    }

    let max_row_len = spec.rows.iter().map(|r| r.logits.len()).max().unwrap_or(0);
    let cache_bounds: Option<(u64, u64)> = if max_row_len > 0 {
        let span = (max_row_len - 1) as u64;
        match spec.query_position {
            Some(q) => Some((q - span, q)),
            None => Some((0, span)),
        }
    } else {
        None
    };

    let mut method_reports = Vec::with_capacity(rope.methods.len());
    let p_f64 = (spec.rope.d / 2) as f64;
    let lag_count_f64 = lag_grid.len() as f64;

    for method_rep in &rope.methods {
        let thetas: Vec<f64> = method_rep.pairs.iter().map(|p| p.effective_theta).collect();

        let mut sampled_curve = Vec::with_capacity(lag_grid.len());
        let mut sum_sq_k = 0.0_f64;
        let mut sum_sq_high = 0.0_f64;
        let mut sum_sq_mid = 0.0_f64;
        let mut sum_sq_low = 0.0_f64;

        for &lag in &lag_grid {
            let lag_f = lag as f64;
            let mut sum_high = 0.0_f64;
            let mut sum_mid = 0.0_f64;
            let mut sum_low = 0.0_f64;
            for &idx in &high_indices {
                let arg = finalize_output_f64(lag_f * thetas[idx])?;
                sum_high += arg.cos();
            }
            for &idx in &mid_indices {
                let arg = finalize_output_f64(lag_f * thetas[idx])?;
                sum_mid += arg.cos();
            }
            for &idx in &low_indices {
                let arg = finalize_output_f64(lag_f * thetas[idx])?;
                sum_low += arg.cos();
            }
            let k_val = compute_rope_kernel(&thetas, lag)?;
            sampled_curve.push((lag, k_val));
            sum_sq_k += k_val * k_val;

            let bh = sum_high / p_f64;
            let bm = sum_mid / p_f64;
            let bl = sum_low / p_f64;
            sum_sq_high += bh * bh;
            sum_sq_mid += bm * bm;
            sum_sq_low += bl * bl;
        }

        let mean_sq_kernel_energy =
            finalize_output_f64((sum_sq_k / lag_count_f64).clamp(0.0, 1.0))?;
        let high_freq_band_energy =
            finalize_output_f64((sum_sq_high / lag_count_f64).clamp(0.0, 1.0))?;
        let mid_freq_band_energy =
            finalize_output_f64((sum_sq_mid / lag_count_f64).clamp(0.0, 1.0))?;
        let low_freq_band_energy =
            finalize_output_f64((sum_sq_low / lag_count_f64).clamp(0.0, 1.0))?;
        let effective_spectral_rank =
            compute_effective_spectral_rank(&thetas, spec.rope.position_stride)?;

        // Determine main-lobe exclusion radius: explicit override when provided, else
        // measured main-lobe exit (first sampled lag where K(lag) < 0.5 * collision_threshold).
        let effective_mainlobe_radius = match spec.mainlobe_radius {
            Some(r) => r,
            None => {
                let half_thresh = 0.5 * spec.collision_threshold;
                match sampled_curve.iter().find(|&&(_, k)| k < half_thresh) {
                    Some(&(drop_lag, _)) => drop_lag + 1,
                    None => max_lag + 1,
                }
            }
        };

        let mut peak_sidelobe_abs = 0.0_f64;
        let mut peak_sidelobe_lag: Option<u64> = None;
        let mut collision_lag_count = 0_usize;
        let mut sidelobe_candidates: Vec<(u64, f64)> = Vec::new();

        for &(lag, k_val) in &sampled_curve {
            if lag < effective_mainlobe_radius {
                continue;
            }
            let abs_k = k_val.abs();
            if peak_sidelobe_lag.is_none() || abs_k > peak_sidelobe_abs {
                peak_sidelobe_abs = abs_k;
                peak_sidelobe_lag = Some(lag);
            }
            if k_val >= spec.collision_threshold {
                collision_lag_count += 1;
            }
            sidelobe_candidates.push((lag, k_val));
        }
        peak_sidelobe_abs = finalize_output_f64(peak_sidelobe_abs)?;

        sidelobe_candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        sidelobe_candidates.truncate(16);

        // Single per-method precomputation of K(lag) over the deduplicated row lag span.
        let kernel_cache: Vec<f64> = if let Some((lag_start, lag_end)) = cache_bounds {
            let count = (lag_end - lag_start + 1) as usize;
            let mut cache = Vec::with_capacity(count);
            for lag in lag_start..=lag_end {
                cache.push(compute_rope_kernel(&thetas, lag)?);
            }
            cache
        } else {
            Vec::new()
        };

        let mut coupled_sink_rows = Vec::with_capacity(spec.rows.len());
        let mut sink_induced_rows = 0_usize;

        if let Some((lag_start, _)) = cache_bounds {
            for (ridx, row_spec) in spec.rows.iter().enumerate() {
                let n = row_spec.logits.len();
                let q = spec.query_position.unwrap_or((n - 1) as u64);
                let mut biases = Vec::with_capacity(n);
                let mut coupled_scaled = Vec::with_capacity(n);
                for (j, &z) in row_spec.logits.iter().enumerate() {
                    let dist = q - (j as u64);
                    let k_dist = kernel_cache[(dist - lag_start) as usize];
                    let b = finalize_output_f64(spec.rope_kernel_gain * k_dist)?;
                    biases.push(b);
                    coupled_scaled.push(finalize_output_f64(row_spec.logit_scale * z + b)?);
                }

                let coupled_rep = analyze_sink_row_with_bias(row_spec, &biases)?;
                let coupled_metrics = compute_sink_spectral_metrics(&coupled_rep, &coupled_scaled)?;
                let base_rep = &baseline_sink_rows[ridx];
                let base_m = &baseline_metrics[ridx];

                let delta_pos0_mass =
                    finalize_output_f64(coupled_rep.pos0_mass - base_rep.pos0_mass)?;
                let delta_entropy_nats =
                    finalize_output_f64(coupled_rep.entropy_nats - base_rep.entropy_nats)?;
                let sink_amplification_ratio = if base_rep.pos0_mass > 0.0 {
                    Some(finalize_output_f64(
                        coupled_rep.pos0_mass / base_rep.pos0_mass,
                    )?)
                } else {
                    None
                };
                let sink_induced_flag = !base_rep.pos0_sink_flag && coupled_rep.pos0_sink_flag;
                if sink_induced_flag {
                    sink_induced_rows += 1;
                }

                coupled_sink_rows.push(CoupledSinkRowReport {
                    row_id: row_spec.row_id.clone(),
                    row_len: n,
                    query_position: q,
                    baseline_pos0_mass: base_rep.pos0_mass,
                    coupled_pos0_mass: coupled_rep.pos0_mass,
                    delta_pos0_mass,
                    baseline_entropy_nats: base_rep.entropy_nats,
                    coupled_entropy_nats: coupled_rep.entropy_nats,
                    delta_entropy_nats,
                    sink_amplification_ratio,
                    baseline_hhi: base_m.hhi_concentration,
                    coupled_hhi: coupled_metrics.hhi_concentration,
                    baseline_renyi2_nats: base_m.renyi2_entropy_nats,
                    coupled_renyi2_nats: coupled_metrics.renyi2_entropy_nats,
                    baseline_top1_top2_logit_gap: base_m.top1_top2_logit_gap,
                    coupled_top1_top2_logit_gap: coupled_metrics.top1_top2_logit_gap,
                    baseline_top1_sink_flag: base_rep.top1_sink_flag,
                    baseline_pos0_sink_flag: base_rep.pos0_sink_flag,
                    coupled_pos0_sink_flag: coupled_rep.pos0_sink_flag,
                    sink_induced_flag,
                });
            }
        }

        let _ = &baseline_scaled_logits;

        method_reports.push(MethodSpectralReport {
            method: method_rep.method,
            lag_count: lag_grid.len(),
            effective_mainlobe_radius,
            mean_sq_kernel_energy,
            peak_sidelobe_abs,
            peak_sidelobe_lag,
            high_freq_band_energy,
            mid_freq_band_energy,
            low_freq_band_energy,
            effective_spectral_rank,
            collision_lag_count,
            top_collision_lags: sidelobe_candidates,
            sampled_curve,
            coupled_sink_rows,
            sink_induced_rows,
        });
    }

    let rope_anom = rope.methods.iter().any(|m| {
        !m.summary.ood_phase_extrapolated_pairs.is_empty()
            || !m.summary.compression_induced_collapse_pairs.is_empty()
            || !m.summary.nyquist_aliased_pairs.is_empty()
    });
    // Standard sink anomaly for spectral --strict uses baseline rows' top1_sink_flag;
    // coupled rows contribute solely via sink_induced_flag.
    let baseline_sink_anom = baseline_sink_rows.iter().any(|r| r.top1_sink_flag);
    let spectral_anom = method_reports
        .iter()
        .any(|m| m.collision_lag_count > 0 || m.sink_induced_rows > 0);
    let strict_anomalies_detected = rope_anom || baseline_sink_anom || spectral_anom;

    Ok(SpectralReport {
        rope,
        lag_grid,
        baseline_sink_rows,
        methods: method_reports,
        strict_anomalies_detected,
    })
}
