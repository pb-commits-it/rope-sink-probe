use crate::config::{finalize_output_f64, Llama3Band, RopeSpec, ScalingMethod, YarnBand};
use crate::detector::{build_method_summary, folded_alias_rad, is_ood_phase_extrapolated};
use crate::error::ProbeError;

#[derive(Clone, Debug, PartialEq)]
pub struct BaseSpectrumPair {
    pub pair_index: u32,
    pub base_theta: f64,
    pub base_lambda: f64,
    pub train_rotations: f64,
    pub train_max_phase_rad: f64,
    pub unseen_base_wavelength: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MethodPairReport {
    pub pair_index: u32,
    pub effective_theta: f64,
    pub effective_lambda: f64,
    pub ext_rotations: f64,
    pub delta_phi: f64,
    pub folded_alias_rad: f64,
    pub adj_cosine: f64,
    pub compression_ratio: f64,
    pub phase_excursion_ratio: f64,
    pub ext_max_phase_rad: f64,
    pub ext_full_wraps: u64,
    pub ood_phase_extrapolated: bool,
    pub nyquist_aliased: bool,
    pub below_min_phase_sep: bool,
    pub compression_induced_collapse: bool,
    pub inherently_sub_threshold: bool,
    pub yarn_gamma: Option<f64>,
    pub yarn_band: Option<YarnBand>,
    pub llama3_smooth_factor: Option<f64>,
    pub llama3_band: Option<Llama3Band>,
    pub longrope_factor: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MethodSummary {
    pub pair_count: u32,
    pub unseen_base_wavelength_pairs: Vec<u32>,
    pub ood_phase_extrapolated_pairs: Vec<u32>,
    pub nyquist_aliased_pairs: Vec<u32>,
    pub below_min_phase_sep_pairs: Vec<u32>,
    pub compression_induced_collapse_pairs: Vec<u32>,
    pub all_pairs_collapsed: bool,
    pub max_delta_phi: f64,
    pub min_delta_phi: f64,
    pub max_compression_ratio: f64,
    pub max_ood_phase_excursion_ratio: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MethodReport {
    pub method: ScalingMethod,
    pub extension_factor: f64,
    pub summary: MethodSummary,
    pub pairs: Vec<MethodPairReport>,
    pub ntk_scaled_base: Option<f64>,
    pub yarn_mscale: Option<f64>,
    pub yarn_mscale_sq: Option<f64>,
    pub llama3_factor: Option<f64>,
    pub dynamic_ntk_alpha: Option<f64>,
    pub dynamic_ntk_scaled_base: Option<f64>,
    pub longrope_mscale: Option<f64>,
    pub longrope_mscale_sq: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RopeReport {
    pub extension_factor: f64,
    pub base_spectrum: Vec<BaseSpectrumPair>,
    pub methods: Vec<MethodReport>,
}

/// Computes the canonical IEEE-754 f64 RoPE spectrum and aliasing diagnostics for
/// Unscaled RoPE, Linear PI, NTK-aware base scaling, YaRN (paper rotation-count ramp),
/// Llama-3 smooth wavelength-ratio scaling, Dynamic NTK, and LongRoPE.
pub fn analyze_rope(spec: &RopeSpec) -> Result<RopeReport, ProbeError> {
    spec.validate()?;

    let d_f64 = f64::from(spec.d);
    let pair_count = spec.d / 2;
    let l_train_f64 = spec.l_train as f64;
    let l_ext_f64 = spec.l_ext as f64;
    let l_train_m1 = (spec.l_train - 1) as f64;
    let l_ext_m1 = (spec.l_ext - 1) as f64;
    let stride_f64 = f64::from(spec.position_stride);
    let two_pi = 2.0 * std::f64::consts::PI;
    let s = finalize_output_f64(l_ext_f64 / l_train_f64)?;

    let mut base_spectrum = Vec::with_capacity(pair_count as usize);
    for i in 0..pair_count {
        let exp = -2.0 * f64::from(i) / d_f64;
        let base_theta = finalize_output_f64(spec.base.powf(exp))?;
        let base_lambda = finalize_output_f64(two_pi / base_theta)?;
        let train_rotations = finalize_output_f64(l_train_f64 / base_lambda)?;
        let train_max_phase_rad = finalize_output_f64(l_train_m1 * base_theta)?;
        let unseen_base_wavelength = base_lambda > l_train_f64;
        base_spectrum.push(BaseSpectrumPair {
            pair_index: i,
            base_theta,
            base_lambda,
            train_rotations,
            train_max_phase_rad,
            unseen_base_wavelength,
        });
    }

    let mut methods_out = Vec::with_capacity(spec.methods.len());
    for &method in &spec.methods {
        let ntk_scaled_base = if method == ScalingMethod::NtkAware {
            #[cfg(feature = "mutant-d03")]
            let ntk_exp = 1.0_f64;
            #[cfg(not(feature = "mutant-d03"))]
            let ntk_exp = d_f64 / (d_f64 - 2.0);
            Some(finalize_output_f64(spec.base * s.powf(ntk_exp))?)
        } else {
            None
        };

        let (yarn_mscale, yarn_mscale_sq) = if method == ScalingMethod::Yarn {
            let ms = finalize_output_f64(0.1 * s.ln() + 1.0)?;
            let ms2 = finalize_output_f64(ms * ms)?;
            (Some(ms), Some(ms2))
        } else {
            (None, None)
        };

        let llama3_factor = if method == ScalingMethod::Llama3Smooth {
            Some(finalize_output_f64(spec.llama3_factor.unwrap_or(s))?)
        } else {
            None
        };
        let llama3_lambda_high = l_train_f64 / spec.llama3_high_freq_factor;
        let llama3_lambda_low = l_train_f64 / spec.llama3_low_freq_factor;

        let (dynamic_ntk_alpha, dynamic_ntk_scaled_base) = if method == ScalingMethod::DynamicNtk {
            let cfg_alpha = finalize_output_f64(spec.dynamic_ntk_alpha)?;
            #[cfg(feature = "mutant-dyn-ntk-alpha")]
            let alpha_dyn = s;
            #[cfg(not(feature = "mutant-dyn-ntk-alpha"))]
            let alpha_dyn = finalize_output_f64(cfg_alpha * s - (cfg_alpha - 1.0))?;
            let ntk_exp = d_f64 / (d_f64 - 2.0);
            let nb = finalize_output_f64(spec.base * alpha_dyn.powf(ntk_exp))?;
            (Some(cfg_alpha), Some(nb))
        } else {
            (None, None)
        };

        let (longrope_mscale, longrope_mscale_sq) = if method == ScalingMethod::LongRope {
            let ms = finalize_output_f64((1.0 + s.ln() / l_train_f64.ln()).sqrt())?;
            let ms2 = finalize_output_f64(ms * ms)?;
            (Some(ms), Some(ms2))
        } else {
            (None, None)
        };

        let mut pairs = Vec::with_capacity(pair_count as usize);
        for bp in &base_spectrum {
            let exp = -2.0 * f64::from(bp.pair_index) / d_f64;
            let mut yarn_gamma = None;
            let mut yarn_band = None;
            let mut llama3_smooth_factor = None;
            let mut llama3_band = None;
            let mut longrope_factor = None;

            let effective_theta = match method {
                ScalingMethod::Unscaled => bp.base_theta,
                ScalingMethod::LinearPi => finalize_output_f64(bp.base_theta / s)?,
                ScalingMethod::NtkAware => {
                    let nb = ntk_scaled_base.unwrap_or(spec.base);
                    finalize_output_f64(nb.powf(exp))?
                }
                ScalingMethod::Yarn => {
                    let (gamma, band) = if bp.train_rotations < spec.alpha {
                        (0.0, YarnBand::LowFreqInterpolated)
                    } else if bp.train_rotations > spec.beta {
                        (1.0, YarnBand::HighFreqUnscaled)
                    } else {
                        let g = (bp.train_rotations - spec.alpha) / (spec.beta - spec.alpha);
                        (finalize_output_f64(g)?, YarnBand::MidFreqRamp)
                    };

                    #[cfg(feature = "mutant-d01")]
                    let eff = if band == YarnBand::HighFreqUnscaled {
                        bp.base_theta / s
                    } else {
                        (1.0 - gamma) * (bp.base_theta / s) + gamma * bp.base_theta
                    };
                    #[cfg(all(not(feature = "mutant-d01"), feature = "mutant-d02"))]
                    let eff = gamma * (bp.base_theta / s) + (1.0 - gamma) * bp.base_theta;
                    #[cfg(not(any(feature = "mutant-d01", feature = "mutant-d02")))]
                    let eff = (1.0 - gamma) * (bp.base_theta / s) + gamma * bp.base_theta;

                    yarn_gamma = Some(gamma);
                    yarn_band = Some(band);
                    finalize_output_f64(eff)?
                }
                ScalingMethod::Llama3Smooth => {
                    let eff_factor = llama3_factor.unwrap_or(s);
                    let (smooth, band) = if bp.base_lambda < llama3_lambda_high {
                        (1.0, Llama3Band::HighFreqUnscaled)
                    } else if bp.base_lambda > llama3_lambda_low {
                        (0.0, Llama3Band::LowFreqScaled)
                    } else {
                        let raw = (bp.train_rotations - spec.llama3_low_freq_factor)
                            / (spec.llama3_high_freq_factor - spec.llama3_low_freq_factor);
                        (
                            finalize_output_f64(raw.clamp(0.0, 1.0))?,
                            Llama3Band::MidFreqSmooth,
                        )
                    };
                    #[cfg(feature = "mutant-llama3-band")]
                    let eff = if eff_factor == 1.0 {
                        bp.base_theta
                    } else {
                        match band {
                            Llama3Band::HighFreqUnscaled => bp.base_theta / eff_factor,
                            Llama3Band::LowFreqScaled => bp.base_theta,
                            Llama3Band::MidFreqSmooth => {
                                (1.0 - smooth) * (bp.base_theta / eff_factor)
                                    + smooth * bp.base_theta
                            }
                        }
                    };
                    #[cfg(not(feature = "mutant-llama3-band"))]
                    let eff = if eff_factor == 1.0 {
                        bp.base_theta
                    } else {
                        match band {
                            Llama3Band::HighFreqUnscaled => bp.base_theta,
                            Llama3Band::LowFreqScaled => bp.base_theta / eff_factor,
                            Llama3Band::MidFreqSmooth => {
                                (1.0 - smooth) * (bp.base_theta / eff_factor)
                                    + smooth * bp.base_theta
                            }
                        }
                    };
                    llama3_smooth_factor = Some(smooth);
                    llama3_band = Some(band);
                    finalize_output_f64(eff)?
                }
                ScalingMethod::DynamicNtk => {
                    let nb = dynamic_ntk_scaled_base.unwrap_or(spec.base);
                    finalize_output_f64(nb.powf(exp))?
                }
                ScalingMethod::LongRope => {
                    let factor = if let Some(ref explicit) = spec.longrope_factors {
                        finalize_output_f64(explicit[bp.pair_index as usize])?
                    } else {
                        let gamma = if bp.train_rotations < spec.alpha {
                            0.0
                        } else if bp.train_rotations > spec.beta {
                            1.0
                        } else {
                            finalize_output_f64(
                                (bp.train_rotations - spec.alpha) / (spec.beta - spec.alpha),
                            )?
                        };
                        if s == 1.0 {
                            1.0
                        } else {
                            #[cfg(feature = "mutant-longrope-geo")]
                            let factor = finalize_output_f64(1.0 + (1.0 - gamma) * (s - 1.0))?;
                            #[cfg(not(feature = "mutant-longrope-geo"))]
                            let factor = finalize_output_f64(s.powf(1.0 - gamma))?;
                            factor
                        }
                    };
                    longrope_factor = Some(factor);
                    finalize_output_f64(bp.base_theta / factor)?
                }
            };

            let effective_lambda = finalize_output_f64(two_pi / effective_theta)?;
            let ext_rotations = finalize_output_f64(l_ext_f64 / effective_lambda)?;
            let delta_phi = finalize_output_f64(stride_f64 * effective_theta)?;
            let base_stride_phi = finalize_output_f64(stride_f64 * bp.base_theta)?;
            let folded = finalize_output_f64(folded_alias_rad(delta_phi))?;
            let adj_cosine = finalize_output_f64(delta_phi.cos())?;
            let compression_ratio = finalize_output_f64(bp.base_theta / effective_theta)?;
            let phase_excursion_ratio =
                finalize_output_f64((l_ext_f64 * effective_theta) / (l_train_f64 * bp.base_theta))?;
            let ext_max_phase_rad = finalize_output_f64(l_ext_m1 * effective_theta)?;
            let ext_full_wraps = (l_ext_m1 / effective_lambda).floor().max(0.0) as u64;

            let ood_phase_extrapolated = is_ood_phase_extrapolated(
                bp.unseen_base_wavelength,
                phase_excursion_ratio,
                bp.train_max_phase_rad,
                ext_max_phase_rad,
            );
            let nyquist_aliased = delta_phi >= std::f64::consts::PI;
            let below_min_phase_sep = delta_phi < spec.min_phase_sep;
            let inherently_sub_threshold = base_stride_phi < spec.min_phase_sep;
            let compression_induced_collapse = !inherently_sub_threshold && below_min_phase_sep;

            pairs.push(MethodPairReport {
                pair_index: bp.pair_index,
                effective_theta,
                effective_lambda,
                ext_rotations,
                delta_phi,
                folded_alias_rad: folded,
                adj_cosine,
                compression_ratio,
                phase_excursion_ratio,
                ext_max_phase_rad,
                ext_full_wraps,
                ood_phase_extrapolated,
                nyquist_aliased,
                below_min_phase_sep,
                compression_induced_collapse,
                inherently_sub_threshold,
                yarn_gamma,
                yarn_band,
                llama3_smooth_factor,
                llama3_band,
                longrope_factor,
            });
        }

        let summary = build_method_summary(&base_spectrum, &pairs)?;
        methods_out.push(MethodReport {
            method,
            extension_factor: s,
            summary,
            pairs,
            ntk_scaled_base,
            yarn_mscale,
            yarn_mscale_sq,
            llama3_factor,
            dynamic_ntk_alpha,
            dynamic_ntk_scaled_base,
            longrope_mscale,
            longrope_mscale_sq,
        });
    }

    Ok(RopeReport {
        extension_factor: s,
        base_spectrum,
        methods: methods_out,
    })
}
