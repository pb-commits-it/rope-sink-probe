use crate::config::{finalize_output_f64, validate_input_f64, LogitRowSpec};
use crate::error::{ErrorCode, ProbeError};

#[derive(Clone, Debug, PartialEq)]
pub struct SinkRowReport {
    pub row_id: String,
    pub logit_scale: f64,
    pub sink_mass_threshold: f64,
    pub sink_norm_entropy_threshold: f64,
    pub row_len: usize,
    pub max_logit: f64,
    pub s_rest: f64,
    pub log_sum_exp: f64,
    pub probabilities: Vec<f64>,
    pub top1_index: usize,
    pub top1_mass: f64,
    pub tail_mass: f64,
    pub pos0_mass: f64,
    pub entropy_nats: f64,
    pub max_entropy_nats: f64,
    pub normalized_entropy: f64,
    pub effective_support: f64,
    pub top1_sink_flag: bool,
    pub pos0_sink_flag: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SinkSpectralMetrics {
    pub hhi_concentration: f64,
    pub renyi2_entropy_nats: f64,
    pub top1_top2_logit_gap: f64,
}

/// Computes HHI concentration, Renyi-2 entropy, and scaled top1-top2 logit gap
/// from an analyzed sink row and its finalized scaled logits.
pub fn compute_sink_spectral_metrics(
    row: &SinkRowReport,
    scaled_logits: &[f64],
) -> Result<SinkSpectralMetrics, ProbeError> {
    let n = row.row_len;
    let raw_hhi: f64 = row.probabilities.iter().map(|&p| p * p).sum();
    let min_hhi = 1.0 / (n as f64);
    let hhi_concentration = finalize_output_f64(raw_hhi.clamp(min_hhi, 1.0))?;
    let renyi2_entropy_nats =
        finalize_output_f64((-hhi_concentration.ln()).clamp(0.0, row.max_entropy_nats))?;

    let top1_top2_logit_gap = if n <= 1 || scaled_logits.len() != n {
        0.0
    } else {
        let top1_val = scaled_logits[row.top1_index];
        let mut second_max = f64::NEG_INFINITY;
        for (idx, &val) in scaled_logits.iter().enumerate() {
            if idx != row.top1_index && val > second_max {
                second_max = val;
            }
        }
        finalize_output_f64((top1_val - second_max).max(0.0))?
    };

    Ok(SinkSpectralMetrics {
        hhi_concentration,
        renyi2_entropy_nats,
        top1_top2_logit_gap,
    })
}

/// Computes max-shifted ln_1p(S_rest) softmax and attention-sink metrics.
/// Flushes subnormal scaled logits, intermediates, and outputs to +0.0,
/// and clamps entropy, normalized_entropy, and effective_support to exact mathematical bounds.
pub fn analyze_sink_row(spec: &LogitRowSpec) -> Result<SinkRowReport, ProbeError> {
    spec.validate()?;

    let n = spec.logits.len();
    let mut w = Vec::with_capacity(n);
    for &z in &spec.logits {
        w.push(finalize_output_f64(spec.logit_scale * z)?);
    }
    analyze_scaled_logits(spec, w)
}

/// Computes max-shifted ln_1p(S_rest) softmax and attention-sink metrics with an additive
/// per-key positional logit bias `w_j = finalize_output_f64(logit_scale * z_j + positional_bias[j])`.
pub fn analyze_sink_row_with_bias(
    spec: &LogitRowSpec,
    positional_bias: &[f64],
) -> Result<SinkRowReport, ProbeError> {
    spec.validate()?;
    let n = spec.logits.len();
    if positional_bias.len() != n {
        return Err(ProbeError::new(
            ErrorCode::InvalidSpectralParams,
            "positional bias length must match logit row length",
        ));
    }
    let mut w = Vec::with_capacity(n);
    for (&z, &b) in spec.logits.iter().zip(positional_bias.iter()) {
        let b = validate_input_f64(b)?;
        w.push(finalize_output_f64(spec.logit_scale * z + b)?);
    }
    analyze_scaled_logits(spec, w)
}

fn analyze_scaled_logits(
    spec: &LogitRowSpec,
    mut w: Vec<f64>,
) -> Result<SinkRowReport, ProbeError> {
    let n = w.len();

    let mut top1_index = 0_usize;
    for idx in 1..n {
        if w[idx] > w[top1_index] {
            top1_index = idx;
        }
    }
    let max_logit = w[top1_index];

    #[cfg(feature = "mutant-d04")]
    {
        // Deliberate D-04 mutant: naive unshifted exp(w_j) / sum(exp(w_k)).
        // Overflows to inf/inf = NaN on S-03 ([1006.0, 1000.0, ...]).
        let exps: Vec<f64> = w.iter().map(|&wj| wj.exp()).collect();
        let sum_exp: f64 = exps.iter().sum();
        let log_sum_exp = finalize_output_f64(sum_exp.ln())?;
        let mut probs = Vec::with_capacity(n);
        let mut entropy_nats = 0.0_f64;
        for &e in &exps {
            let p = finalize_output_f64(e / sum_exp)?;
            if p > 0.0 {
                entropy_nats -= p * p.ln();
            }
            probs.push(p);
        }
        let s_rest = finalize_output_f64((sum_exp - exps[top1_index]) / exps[top1_index])?;
        let max_entropy_nats = if n > 1 {
            finalize_output_f64((n as f64).ln())?
        } else {
            0.0
        };
        entropy_nats = finalize_output_f64(entropy_nats)?.clamp(0.0, max_entropy_nats);
        let normalized_entropy = if n > 1 {
            finalize_output_f64((entropy_nats / max_entropy_nats).clamp(0.0, 1.0))?
        } else {
            0.0
        };
        let effective_support = finalize_output_f64(entropy_nats.exp().clamp(1.0, n as f64))?;
        let top1_mass = probs[top1_index];
        let pos0_mass = probs[0];
        let tail_mass = finalize_output_f64((1.0 - top1_mass).max(0.0))?;
        let top1_sink_flag = n >= 2
            && top1_mass >= spec.sink_mass_threshold
            && normalized_entropy <= spec.sink_norm_entropy_threshold;
        let pos0_sink_flag = n >= 2
            && pos0_mass >= spec.sink_mass_threshold
            && normalized_entropy <= spec.sink_norm_entropy_threshold;
        Ok(SinkRowReport {
            row_id: spec.row_id.clone(),
            logit_scale: finalize_output_f64(spec.logit_scale)?,
            sink_mass_threshold: finalize_output_f64(spec.sink_mass_threshold)?,
            sink_norm_entropy_threshold: finalize_output_f64(spec.sink_norm_entropy_threshold)?,
            row_len: n,
            max_logit,
            s_rest,
            log_sum_exp,
            probabilities: probs,
            top1_index,
            top1_mass,
            tail_mass,
            pos0_mass,
            entropy_nats,
            max_entropy_nats,
            normalized_entropy,
            effective_support,
            top1_sink_flag,
            pos0_sink_flag,
        })
    }

    #[cfg(not(feature = "mutant-d04"))]
    {
        let mut s_rest = 0.0_f64;
        for (idx, &wj) in w.iter().enumerate() {
            if idx != top1_index {
                let term = finalize_output_f64((wj - max_logit).exp())?;
                s_rest += term;
            }
        }
        s_rest = finalize_output_f64(s_rest)?;

        #[cfg(feature = "mutant-d05")]
        let ln_s = finalize_output_f64((1.0 + s_rest).ln())?;
        #[cfg(not(feature = "mutant-d05"))]
        let ln_s = finalize_output_f64(s_rest.ln_1p())?;

        let log_sum_exp = finalize_output_f64(max_logit + ln_s)?;

        let mut entropy_nats = 0.0_f64;
        for slot in &mut w {
            let log_p = (*slot - max_logit) - ln_s;
            let p = finalize_output_f64(log_p.exp())?;
            if p > 0.0 {
                entropy_nats -= p * log_p;
            }
            *slot = p;
        }

        let max_entropy_nats = if n > 1 {
            finalize_output_f64((n as f64).ln())?
        } else {
            0.0
        };
        entropy_nats = finalize_output_f64(entropy_nats)?.clamp(0.0, max_entropy_nats);
        entropy_nats = finalize_output_f64(entropy_nats)?;
        let normalized_entropy = if n > 1 {
            finalize_output_f64((entropy_nats / max_entropy_nats).clamp(0.0, 1.0))?
        } else {
            0.0
        };
        let effective_support = finalize_output_f64(entropy_nats.exp().clamp(1.0, n as f64))?;
        let tail_mass = finalize_output_f64(s_rest / (1.0 + s_rest))?;
        let top1_mass = w[top1_index];
        let pos0_mass = w[0];

        let top1_sink_flag = n >= 2
            && top1_mass >= spec.sink_mass_threshold
            && normalized_entropy <= spec.sink_norm_entropy_threshold;
        let pos0_sink_flag = n >= 2
            && pos0_mass >= spec.sink_mass_threshold
            && normalized_entropy <= spec.sink_norm_entropy_threshold;

        Ok(SinkRowReport {
            row_id: spec.row_id.clone(),
            logit_scale: finalize_output_f64(spec.logit_scale)?,
            sink_mass_threshold: finalize_output_f64(spec.sink_mass_threshold)?,
            sink_norm_entropy_threshold: finalize_output_f64(spec.sink_norm_entropy_threshold)?,
            row_len: n,
            max_logit,
            s_rest,
            log_sum_exp,
            probabilities: w,
            top1_index,
            top1_mass,
            tail_mass,
            pos0_mass,
            entropy_nats,
            max_entropy_nats,
            normalized_entropy,
            effective_support,
            top1_sink_flag,
            pos0_sink_flag,
        })
    }
}
