use crate::config::finalize_output_f64;
use crate::error::ProbeError;
use crate::rope::{BaseSpectrumPair, MethodPairReport, MethodSummary};

pub const OOD_BOUNDARY_EPS: f64 = 1e-12;

/// Exact folded alias angle in [0, PI].
/// Avoids catastrophic bit loss on small delta_phi (e.g. 9.9e-16 at cap corners).
pub fn folded_alias_rad(delta_phi: f64) -> f64 {
    if delta_phi <= std::f64::consts::PI {
        delta_phi
    } else {
        let two_pi = 2.0 * std::f64::consts::PI;
        (((delta_phi + std::f64::consts::PI).rem_euclid(two_pi)) - std::f64::consts::PI).abs()
    }
}

/// Canonical OOD phase extrapolation predicate:
/// `unseen_base_wavelength && (phase_excursion_ratio > 1.0 + 1e-12)`.
/// Note: the 1e-12 margin absorbs 1-2 ULP cross-platform libm rounding jitter
/// and masks excursions with `rho - 1 <= 1e-12`.
pub fn is_ood_phase_extrapolated(
    unseen_base_wavelength: bool,
    phase_excursion_ratio: f64,
    train_max_phase_rad: f64,
    ext_max_phase_rad: f64,
) -> bool {
    #[cfg(feature = "mutant-d07")]
    {
        let _ = phase_excursion_ratio;
        unseen_base_wavelength && (ext_max_phase_rad > train_max_phase_rad)
    }
    #[cfg(not(feature = "mutant-d07"))]
    {
        let _ = (train_max_phase_rad, ext_max_phase_rad);
        unseen_base_wavelength && (phase_excursion_ratio > 1.0 + OOD_BOUNDARY_EPS)
    }
}

pub fn build_method_summary(
    base_spectrum: &[BaseSpectrumPair],
    pairs: &[MethodPairReport],
) -> Result<MethodSummary, ProbeError> {
    let pair_count = pairs.len() as u32;
    let mut unseen_pairs = Vec::new();
    let mut ood_pairs = Vec::new();
    let mut nyquist_pairs = Vec::new();
    let mut below_pairs = Vec::new();
    let mut collapse_pairs = Vec::new();

    let mut max_delta_phi = f64::NEG_INFINITY;
    let mut min_delta_phi = f64::INFINITY;
    let mut max_compression_ratio = f64::NEG_INFINITY;
    let mut max_ood_rho = 1.0_f64;
    let mut has_unseen = false;

    for (bp, p) in base_spectrum.iter().zip(pairs.iter()) {
        if bp.unseen_base_wavelength {
            unseen_pairs.push(p.pair_index);
            if !has_unseen || p.phase_excursion_ratio > max_ood_rho {
                max_ood_rho = p.phase_excursion_ratio;
                has_unseen = true;
            }
        }
        if p.ood_phase_extrapolated {
            ood_pairs.push(p.pair_index);
        }
        if p.nyquist_aliased {
            nyquist_pairs.push(p.pair_index);
        }
        if p.below_min_phase_sep {
            below_pairs.push(p.pair_index);
        }
        if p.compression_induced_collapse {
            collapse_pairs.push(p.pair_index);
        }
        if p.delta_phi > max_delta_phi {
            max_delta_phi = p.delta_phi;
        }
        if p.delta_phi < min_delta_phi {
            min_delta_phi = p.delta_phi;
        }
        if p.compression_ratio > max_compression_ratio {
            max_compression_ratio = p.compression_ratio;
        }
    }

    let all_pairs_collapsed = below_pairs.len() == pairs.len();

    Ok(MethodSummary {
        pair_count,
        unseen_base_wavelength_pairs: unseen_pairs,
        ood_phase_extrapolated_pairs: ood_pairs,
        nyquist_aliased_pairs: nyquist_pairs,
        below_min_phase_sep_pairs: below_pairs,
        compression_induced_collapse_pairs: collapse_pairs,
        all_pairs_collapsed,
        max_delta_phi: finalize_output_f64(max_delta_phi)?,
        min_delta_phi: finalize_output_f64(min_delta_phi)?,
        max_compression_ratio: finalize_output_f64(max_compression_ratio)?,
        max_ood_phase_excursion_ratio: finalize_output_f64(if has_unseen {
            max_ood_rho
        } else {
            1.0
        })?,
    })
}
