use crate::config::{finalize_output_f64, RopeSpec, ScalingMethod};
use crate::error::ProbeError;
use crate::rope::{analyze_rope, MethodReport, RopeReport};

pub const COMPARE_SCHEMA_VERSION: &str = "rope-sink-probe-compare-v1";

#[derive(Clone, Debug, PartialEq)]
pub struct ScheduleScorecard {
    pub rank: usize,
    pub method: ScalingMethod,
    pub pareto_optimal: bool,
    pub ood_pair_count: u32,
    pub collapse_pair_count: u32,
    pub nyquist_pair_count: u32,
    pub unseen_pair_count: u32,
    pub usable_band_fraction: f64,
    pub max_ood_phase_excursion_ratio: f64,
    pub max_compression_ratio: f64,
    pub geometric_mean_compression_ratio: f64,
    pub policy_clean: bool,
    pub delta_usable_band_fraction_vs_ref: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PairwiseDelta {
    pub method: ScalingMethod,
    pub reference_method: ScalingMethod,
    pub delta_ood_pair_count: i64,
    pub delta_collapse_pair_count: i64,
    pub delta_nyquist_pair_count: i64,
    pub delta_usable_band_fraction: f64,
    pub delta_max_compression_ratio: f64,
    pub delta_geometric_mean_compression_ratio: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComparisonReport {
    pub rope: RopeReport,
    pub reference_method: ScalingMethod,
    pub pareto_frontier_methods: Vec<ScalingMethod>,
    pub ranked_methods: Vec<ScheduleScorecard>,
    pub pairwise_deltas: Vec<PairwiseDelta>,
    pub strict_anomalies_detected: bool,
}

pub fn compute_usable_band_fraction(method: &MethodReport) -> Result<f64, ProbeError> {
    let pair_count = method.pairs.len();
    if pair_count == 0 {
        return Ok(0.0);
    }
    let usable = method
        .pairs
        .iter()
        .filter(|p| !p.ood_phase_extrapolated && !p.below_min_phase_sep && !p.nyquist_aliased)
        .count();
    finalize_output_f64((usable as f64) / (pair_count as f64))
}

pub fn compute_geomean_compression_ratio(method: &MethodReport) -> Result<f64, ProbeError> {
    let pair_count = method.pairs.len();
    if pair_count == 0 {
        return Ok(1.0);
    }
    let sum_ln: f64 = method.pairs.iter().map(|p| p.compression_ratio.ln()).sum();
    finalize_output_f64((sum_ln / (pair_count as f64)).exp())
}

fn dominates(a: &ScheduleScorecard, b: &ScheduleScorecard) -> bool {
    a.ood_pair_count <= b.ood_pair_count
        && a.collapse_pair_count <= b.collapse_pair_count
        && a.nyquist_pair_count <= b.nyquist_pair_count
        && (a.ood_pair_count < b.ood_pair_count
            || a.collapse_pair_count < b.collapse_pair_count
            || a.nyquist_pair_count < b.nyquist_pair_count)
}

/// Evaluates all requested RoPE scaling schedules, computes exact Pareto optimality
/// over `(ood_pair_count, collapse_pair_count, nyquist_pair_count)`, ranks them
/// deterministically, and emits pairwise deltas against the reference baseline.
pub fn analyze_comparison(spec: &RopeSpec) -> Result<ComparisonReport, ProbeError> {
    let rope = analyze_rope(spec)?;
    build_comparison_report(rope)
}

pub fn build_comparison_report(rope: RopeReport) -> Result<ComparisonReport, ProbeError> {
    let mut scorecards = Vec::with_capacity(rope.methods.len());
    for m in &rope.methods {
        let ood_pair_count = m.summary.ood_phase_extrapolated_pairs.len() as u32;
        let collapse_pair_count = m.summary.compression_induced_collapse_pairs.len() as u32;
        let nyquist_pair_count = m.summary.nyquist_aliased_pairs.len() as u32;
        let unseen_pair_count = m.summary.unseen_base_wavelength_pairs.len() as u32;
        let usable_band_fraction = compute_usable_band_fraction(m)?;
        let geometric_mean_compression_ratio = compute_geomean_compression_ratio(m)?;
        let policy_clean =
            ood_pair_count == 0 && collapse_pair_count == 0 && nyquist_pair_count == 0;
        scorecards.push(ScheduleScorecard {
            rank: 0,
            method: m.method,
            pareto_optimal: false,
            ood_pair_count,
            collapse_pair_count,
            nyquist_pair_count,
            unseen_pair_count,
            usable_band_fraction,
            max_ood_phase_excursion_ratio: m.summary.max_ood_phase_excursion_ratio,
            max_compression_ratio: m.summary.max_compression_ratio,
            geometric_mean_compression_ratio,
            policy_clean,
            delta_usable_band_fraction_vs_ref: 0.0,
        });
    }

    let pareto_flags: Vec<bool> = scorecards
        .iter()
        .enumerate()
        .map(|(i, cand)| {
            !scorecards
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && dominates(other, cand))
        })
        .collect();
    for (card, is_pareto) in scorecards.iter_mut().zip(pareto_flags) {
        card.pareto_optimal = is_pareto;
    }

    let reference_method = if rope
        .methods
        .iter()
        .any(|m| m.method == ScalingMethod::Unscaled)
    {
        ScalingMethod::Unscaled
    } else {
        rope.methods[0].method
    };

    let ref_card = scorecards
        .iter()
        .find(|c| c.method == reference_method)
        .cloned()
        .unwrap_or_else(|| scorecards[0].clone());

    for card in &mut scorecards {
        card.delta_usable_band_fraction_vs_ref =
            finalize_output_f64(card.usable_band_fraction - ref_card.usable_band_fraction)?;
    }

    scorecards.sort_by(|a, b| {
        a.ood_pair_count
            .cmp(&b.ood_pair_count)
            .then_with(|| a.collapse_pair_count.cmp(&b.collapse_pair_count))
            .then_with(|| a.nyquist_pair_count.cmp(&b.nyquist_pair_count))
            .then_with(|| b.usable_band_fraction.total_cmp(&a.usable_band_fraction))
            .then_with(|| {
                a.max_ood_phase_excursion_ratio
                    .total_cmp(&b.max_ood_phase_excursion_ratio)
            })
            .then_with(|| {
                a.geometric_mean_compression_ratio
                    .total_cmp(&b.geometric_mean_compression_ratio)
            })
            .then_with(|| a.method.canonical_index().cmp(&b.method.canonical_index()))
    });

    for (idx, card) in scorecards.iter_mut().enumerate() {
        card.rank = idx + 1;
    }

    let pareto_frontier_methods: Vec<ScalingMethod> = scorecards
        .iter()
        .filter(|c| c.pareto_optimal)
        .map(|c| c.method)
        .collect();

    let mut pairwise_deltas = Vec::with_capacity(scorecards.len());
    for card in &scorecards {
        pairwise_deltas.push(PairwiseDelta {
            method: card.method,
            reference_method,
            delta_ood_pair_count: i64::from(card.ood_pair_count)
                - i64::from(ref_card.ood_pair_count),
            delta_collapse_pair_count: i64::from(card.collapse_pair_count)
                - i64::from(ref_card.collapse_pair_count),
            delta_nyquist_pair_count: i64::from(card.nyquist_pair_count)
                - i64::from(ref_card.nyquist_pair_count),
            delta_usable_band_fraction: card.delta_usable_band_fraction_vs_ref,
            delta_max_compression_ratio: finalize_output_f64(
                card.max_compression_ratio - ref_card.max_compression_ratio,
            )?,
            delta_geometric_mean_compression_ratio: finalize_output_f64(
                card.geometric_mean_compression_ratio - ref_card.geometric_mean_compression_ratio,
            )?,
        });
    }

    let strict_anomalies_detected = rope.methods.iter().any(|m| {
        !m.summary.ood_phase_extrapolated_pairs.is_empty()
            || !m.summary.compression_induced_collapse_pairs.is_empty()
            || !m.summary.nyquist_aliased_pairs.is_empty()
    });

    Ok(ComparisonReport {
        rope,
        reference_method,
        pareto_frontier_methods,
        ranked_methods: scorecards,
        pairwise_deltas,
        strict_anomalies_detected,
    })
}
