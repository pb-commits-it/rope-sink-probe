use crate::compare::{ComparisonReport, PairwiseDelta, ScheduleScorecard, COMPARE_SCHEMA_VERSION};
use crate::config::{finalize_output_f64, RopeSpec, ScalingMethod};
use crate::error::ProbeError;
use crate::rope::{BaseSpectrumPair, MethodPairReport, MethodReport, MethodSummary, RopeReport};
use crate::sink::SinkRowReport;
use crate::spectral::{
    CoupledSinkRowReport, MethodSpectralReport, SpectralReport, SpectralSpec,
    SPECTRAL_SCHEMA_VERSION,
};
use crate::sweep::{SweepCellSummary, SweepReport, SweepSpec, SWEEP_SCHEMA_VERSION};
use std::io;

pub const REPORT_SCHEMA_VERSION: &str = "rope-sink-probe-report-v1";

/// Escape JSON strings including C0 (< 0x20), DEL (0x7F), C1 (0x80..=0x9F,
/// including 8-bit CSI U+009B), and Unicode bidi control characters.
pub fn write_json_string<W: io::Write>(w: &mut W, s: &str) -> io::Result<()> {
    w.write_all(b"\"")?;
    for ch in s.chars() {
        let u = ch as u32;
        match ch {
            '"' => w.write_all(b"\\\"")?,
            '\\' => w.write_all(b"\\\\")?,
            '\u{0008}' => w.write_all(b"\\b")?,
            '\u{000C}' => w.write_all(b"\\f")?,
            '\n' => w.write_all(b"\\n")?,
            '\r' => w.write_all(b"\\r")?,
            '\t' => w.write_all(b"\\t")?,
            _ if u < 0x20
                || u == 0x7F
                || (0x80..=0x9F).contains(&u)
                || u == 0x061C
                || (0x200E..=0x200F).contains(&u)
                || (0x202A..=0x202E).contains(&u)
                || (0x2066..=0x2069).contains(&u) =>
            {
                write!(w, "\\u{u:04x}")?;
            }
            _ => {
                let mut buf = [0u8; 4];
                w.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
        }
    }
    w.write_all(b"\"")
}

pub fn write_json_f64<W: io::Write>(w: &mut W, x: f64) -> Result<(), EmitError> {
    let v = finalize_output_f64(x).map_err(EmitError::Probe)?;
    if v == 0.0 {
        w.write_all(b"0.0").map_err(EmitError::Io)
    } else if v.abs() < 1e-4 || v.abs() >= 1e15 {
        write!(w, "{v:e}").map_err(EmitError::Io)
    } else {
        let s = v.to_string();
        w.write_all(s.as_bytes()).map_err(EmitError::Io)?;
        if !s.contains('.') && !s.contains('e') && !s.contains('E') {
            w.write_all(b".0").map_err(EmitError::Io)?;
        }
        Ok(())
    }
}

fn write_u32_array<W: io::Write>(w: &mut W, items: &[u32]) -> io::Result<()> {
    w.write_all(b"[")?;
    for (idx, val) in items.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{val}")?;
    }
    w.write_all(b"]")
}

#[derive(Debug)]
pub enum EmitError {
    Probe(ProbeError),
    Io(io::Error),
}

impl From<io::Error> for EmitError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

pub fn write_error_json<W: io::Write>(w: &mut W, err: &ProbeError) -> io::Result<()> {
    w.write_all(b"{\"error_code\":")?;
    write_json_string(w, err.code.as_str())?;
    w.write_all(b",\"message\":")?;
    write_json_string(w, &err.message)?;
    w.write_all(b"}\n")
}

fn write_base_spectrum<W: io::Write>(
    w: &mut W,
    pairs: &[BaseSpectrumPair],
) -> Result<(), EmitError> {
    w.write_all(b"[")?;
    for (idx, p) in pairs.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"pair_index\":{},\"base_theta\":", p.pair_index)?;
        write_json_f64(w, p.base_theta)?;
        w.write_all(b",\"base_lambda\":")?;
        write_json_f64(w, p.base_lambda)?;
        w.write_all(b",\"train_rotations\":")?;
        write_json_f64(w, p.train_rotations)?;
        w.write_all(b",\"train_max_phase_rad\":")?;
        write_json_f64(w, p.train_max_phase_rad)?;
        write!(
            w,
            ",\"unseen_base_wavelength\":{}}}",
            p.unseen_base_wavelength
        )?;
    }
    w.write_all(b"]")?;
    Ok(())
}

fn write_method_summary<W: io::Write>(w: &mut W, s: &MethodSummary) -> Result<(), EmitError> {
    write!(
        w,
        "{{\"pair_count\":{},\"unseen_base_wavelength_pairs\":",
        s.pair_count
    )?;
    write_u32_array(w, &s.unseen_base_wavelength_pairs)?;
    w.write_all(b",\"ood_phase_extrapolated_pairs\":")?;
    write_u32_array(w, &s.ood_phase_extrapolated_pairs)?;
    w.write_all(b",\"nyquist_aliased_pairs\":")?;
    write_u32_array(w, &s.nyquist_aliased_pairs)?;
    w.write_all(b",\"below_min_phase_sep_pairs\":")?;
    write_u32_array(w, &s.below_min_phase_sep_pairs)?;
    w.write_all(b",\"compression_induced_collapse_pairs\":")?;
    write_u32_array(w, &s.compression_induced_collapse_pairs)?;
    write!(
        w,
        ",\"all_pairs_collapsed\":{},\"max_delta_phi\":",
        s.all_pairs_collapsed
    )?;
    write_json_f64(w, s.max_delta_phi)?;
    w.write_all(b",\"min_delta_phi\":")?;
    write_json_f64(w, s.min_delta_phi)?;
    w.write_all(b",\"max_compression_ratio\":")?;
    write_json_f64(w, s.max_compression_ratio)?;
    w.write_all(b",\"max_ood_phase_excursion_ratio\":")?;
    write_json_f64(w, s.max_ood_phase_excursion_ratio)?;
    w.write_all(b"}")?;
    Ok(())
}

fn write_method_pair<W: io::Write>(w: &mut W, p: &MethodPairReport) -> Result<(), EmitError> {
    write!(w, "{{\"pair_index\":{},\"effective_theta\":", p.pair_index)?;
    write_json_f64(w, p.effective_theta)?;
    w.write_all(b",\"effective_lambda\":")?;
    write_json_f64(w, p.effective_lambda)?;
    w.write_all(b",\"ext_rotations\":")?;
    write_json_f64(w, p.ext_rotations)?;
    w.write_all(b",\"delta_phi\":")?;
    write_json_f64(w, p.delta_phi)?;
    w.write_all(b",\"folded_alias_rad\":")?;
    write_json_f64(w, p.folded_alias_rad)?;
    w.write_all(b",\"adj_cosine\":")?;
    write_json_f64(w, p.adj_cosine)?;
    w.write_all(b",\"compression_ratio\":")?;
    write_json_f64(w, p.compression_ratio)?;
    w.write_all(b",\"phase_excursion_ratio\":")?;
    write_json_f64(w, p.phase_excursion_ratio)?;
    w.write_all(b",\"ext_max_phase_rad\":")?;
    write_json_f64(w, p.ext_max_phase_rad)?;
    write!(
        w,
        ",\"ext_full_wraps\":{},\"ood_phase_extrapolated\":{},\"nyquist_aliased\":{},\"below_min_phase_sep\":{},\"compression_induced_collapse\":{},\"inherently_sub_threshold\":{}",
        p.ext_full_wraps,
        p.ood_phase_extrapolated,
        p.nyquist_aliased,
        p.below_min_phase_sep,
        p.compression_induced_collapse,
        p.inherently_sub_threshold
    )?;
    if let Some(g) = p.yarn_gamma {
        w.write_all(b",\"yarn_gamma\":")?;
        write_json_f64(w, g)?;
    }
    if let Some(band) = p.yarn_band {
        w.write_all(b",\"yarn_band\":")?;
        write_json_string(w, band.as_str())?;
    }
    if let Some(sf) = p.llama3_smooth_factor {
        w.write_all(b",\"llama3_smooth_factor\":")?;
        write_json_f64(w, sf)?;
    }
    if let Some(band) = p.llama3_band {
        w.write_all(b",\"llama3_band\":")?;
        write_json_string(w, band.as_str())?;
    }
    if let Some(lf) = p.longrope_factor {
        w.write_all(b",\"longrope_factor\":")?;
        write_json_f64(w, lf)?;
    }
    w.write_all(b"}")?;
    Ok(())
}

fn write_methods<W: io::Write>(w: &mut W, methods: &[MethodReport]) -> Result<(), EmitError> {
    w.write_all(b"{")?;
    for (idx, m) in methods.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_string(w, m.method.as_str())?;
        w.write_all(b":{\"method\":")?;
        write_json_string(w, m.method.as_str())?;
        w.write_all(b",\"extension_factor\":")?;
        write_json_f64(w, m.extension_factor)?;
        w.write_all(b",\"summary\":")?;
        write_method_summary(w, &m.summary)?;
        w.write_all(b",\"pairs\":[")?;
        for (pidx, p) in m.pairs.iter().enumerate() {
            if pidx > 0 {
                w.write_all(b",")?;
            }
            write_method_pair(w, p)?;
        }
        w.write_all(b"]")?;
        if let Some(nb) = m.ntk_scaled_base {
            w.write_all(b",\"ntk_scaled_base\":")?;
            write_json_f64(w, nb)?;
        }
        if let Some(ms) = m.yarn_mscale {
            w.write_all(b",\"yarn_mscale\":")?;
            write_json_f64(w, ms)?;
        }
        if let Some(ms2) = m.yarn_mscale_sq {
            w.write_all(b",\"yarn_mscale_sq\":")?;
            write_json_f64(w, ms2)?;
        }
        if let Some(lf) = m.llama3_factor {
            w.write_all(b",\"llama3_factor\":")?;
            write_json_f64(w, lf)?;
        }
        if let Some(da) = m.dynamic_ntk_alpha {
            w.write_all(b",\"dynamic_ntk_alpha\":")?;
            write_json_f64(w, da)?;
        }
        if let Some(db) = m.dynamic_ntk_scaled_base {
            w.write_all(b",\"dynamic_ntk_scaled_base\":")?;
            write_json_f64(w, db)?;
        }
        if let Some(ms) = m.longrope_mscale {
            w.write_all(b",\"longrope_mscale\":")?;
            write_json_f64(w, ms)?;
        }
        if let Some(ms2) = m.longrope_mscale_sq {
            w.write_all(b",\"longrope_mscale_sq\":")?;
            write_json_f64(w, ms2)?;
        }
        w.write_all(b"}")?;
    }
    w.write_all(b"}")?;
    Ok(())
}

fn write_sink_rows<W: io::Write>(w: &mut W, rows: &[SinkRowReport]) -> Result<(), EmitError> {
    w.write_all(b"[")?;
    for (idx, r) in rows.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        w.write_all(b"{\"row_id\":")?;
        write_json_string(w, &r.row_id)?;
        w.write_all(b",\"logit_scale\":")?;
        write_json_f64(w, r.logit_scale)?;
        w.write_all(b",\"sink_mass_threshold\":")?;
        write_json_f64(w, r.sink_mass_threshold)?;
        w.write_all(b",\"sink_norm_entropy_threshold\":")?;
        write_json_f64(w, r.sink_norm_entropy_threshold)?;
        write!(w, ",\"row_len\":{},\"max_logit\":", r.row_len)?;
        write_json_f64(w, r.max_logit)?;
        w.write_all(b",\"s_rest\":")?;
        write_json_f64(w, r.s_rest)?;
        w.write_all(b",\"log_sum_exp\":")?;
        write_json_f64(w, r.log_sum_exp)?;
        w.write_all(b",\"probabilities\":[")?;
        for (pidx, &p) in r.probabilities.iter().enumerate() {
            if pidx > 0 {
                w.write_all(b",")?;
            }
            write_json_f64(w, p)?;
        }
        write!(w, "],\"top1_index\":{},\"top1_mass\":", r.top1_index)?;
        write_json_f64(w, r.top1_mass)?;
        w.write_all(b",\"tail_mass\":")?;
        write_json_f64(w, r.tail_mass)?;
        w.write_all(b",\"pos0_mass\":")?;
        write_json_f64(w, r.pos0_mass)?;
        w.write_all(b",\"entropy_nats\":")?;
        write_json_f64(w, r.entropy_nats)?;
        w.write_all(b",\"max_entropy_nats\":")?;
        write_json_f64(w, r.max_entropy_nats)?;
        w.write_all(b",\"normalized_entropy\":")?;
        write_json_f64(w, r.normalized_entropy)?;
        w.write_all(b",\"effective_support\":")?;
        write_json_f64(w, r.effective_support)?;
        write!(
            w,
            ",\"top1_sink_flag\":{},\"pos0_sink_flag\":{}}}",
            r.top1_sink_flag, r.pos0_sink_flag
        )?;
    }
    w.write_all(b"]")?;
    Ok(())
}

pub(crate) fn write_rope_config<W: io::Write>(
    w: &mut W,
    spec: &RopeSpec,
    extension_factor: f64,
) -> Result<(), EmitError> {
    write!(w, "{{\"d\":{},\"base\":", spec.d)?;
    write_json_f64(w, spec.base)?;
    write!(
        w,
        ",\"l_train\":{},\"l_ext\":{},\"extension_factor\":",
        spec.l_train, spec.l_ext
    )?;
    write_json_f64(w, extension_factor)?;
    w.write_all(b",\"alpha\":")?;
    write_json_f64(w, spec.alpha)?;
    w.write_all(b",\"beta\":")?;
    write_json_f64(w, spec.beta)?;
    w.write_all(b",\"min_phase_sep\":")?;
    write_json_f64(w, spec.min_phase_sep)?;
    write!(
        w,
        ",\"position_stride\":{},\"methods\":[",
        spec.position_stride
    )?;
    for (idx, m) in spec.methods.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_string(w, m.as_str())?;
    }
    w.write_all(b"]")?;
    if spec.methods.contains(&ScalingMethod::Llama3Smooth) {
        w.write_all(b",\"llama3_low_freq_factor\":")?;
        write_json_f64(w, spec.llama3_low_freq_factor)?;
        w.write_all(b",\"llama3_high_freq_factor\":")?;
        write_json_f64(w, spec.llama3_high_freq_factor)?;
        if let Some(lf) = spec.llama3_factor {
            w.write_all(b",\"llama3_factor\":")?;
            write_json_f64(w, lf)?;
        }
    }
    if spec.methods.contains(&ScalingMethod::DynamicNtk) {
        w.write_all(b",\"dynamic_ntk_alpha\":")?;
        write_json_f64(w, spec.dynamic_ntk_alpha)?;
    }
    if spec.methods.contains(&ScalingMethod::LongRope) {
        if let Some(ref factors) = spec.longrope_factors {
            w.write_all(b",\"longrope_factors\":[")?;
            for (idx, &f) in factors.iter().enumerate() {
                if idx > 0 {
                    w.write_all(b",")?;
                }
                write_json_f64(w, f)?;
            }
            w.write_all(b"]")?;
        }
    }
    w.write_all(b"}")?;
    Ok(())
}

pub fn write_rope_report_json<W: io::Write>(
    w: &mut W,
    mode: &str,
    name: Option<&str>,
    spec: &RopeSpec,
    rope: &RopeReport,
    rows: Option<&[SinkRowReport]>,
    strict_anomalies: bool,
) -> Result<(), EmitError> {
    w.write_all(b"{\"schema_version\":")?;
    write_json_string(w, REPORT_SCHEMA_VERSION)?;
    w.write_all(b",\"mode\":")?;
    write_json_string(w, mode)?;
    if let Some(n) = name {
        w.write_all(b",\"name\":")?;
        write_json_string(w, n)?;
    }
    w.write_all(b",\"config\":")?;
    write_rope_config(w, spec, rope.extension_factor)?;
    w.write_all(b",\"base_spectrum\":")?;
    write_base_spectrum(w, &rope.base_spectrum)?;
    w.write_all(b",\"methods\":")?;
    write_methods(w, &rope.methods)?;
    if let Some(sink_rows) = rows {
        w.write_all(b",\"attention_sink_rows\":")?;
        write_sink_rows(w, sink_rows)?;
    }
    writeln!(w, ",\"strict_anomalies_detected\":{strict_anomalies}}}")?;
    Ok(())
}

pub fn write_sink_report_json<W: io::Write>(
    w: &mut W,
    name: Option<&str>,
    rows: &[SinkRowReport],
    strict_anomalies: bool,
) -> Result<(), EmitError> {
    w.write_all(b"{\"schema_version\":")?;
    write_json_string(w, REPORT_SCHEMA_VERSION)?;
    w.write_all(b",\"mode\":\"sink\"")?;
    if let Some(n) = name {
        w.write_all(b",\"name\":")?;
        write_json_string(w, n)?;
    }
    w.write_all(b",\"attention_sink_rows\":")?;
    write_sink_rows(w, rows)?;
    writeln!(w, ",\"strict_anomalies_detected\":{strict_anomalies}}}")?;
    Ok(())
}

fn write_scorecard<W: io::Write>(w: &mut W, c: &ScheduleScorecard) -> Result<(), EmitError> {
    write!(w, "{{\"rank\":{},\"method\":", c.rank)?;
    write_json_string(w, c.method.as_str())?;
    write!(
        w,
        ",\"pareto_optimal\":{},\"policy_clean\":{},\"ood_pair_count\":{},\"collapse_pair_count\":{},\"nyquist_pair_count\":{},\"unseen_pair_count\":{},\"usable_band_fraction\":",
        c.pareto_optimal,
        c.policy_clean,
        c.ood_pair_count,
        c.collapse_pair_count,
        c.nyquist_pair_count,
        c.unseen_pair_count
    )?;
    write_json_f64(w, c.usable_band_fraction)?;
    w.write_all(b",\"max_ood_phase_excursion_ratio\":")?;
    write_json_f64(w, c.max_ood_phase_excursion_ratio)?;
    w.write_all(b",\"max_compression_ratio\":")?;
    write_json_f64(w, c.max_compression_ratio)?;
    w.write_all(b",\"geometric_mean_compression_ratio\":")?;
    write_json_f64(w, c.geometric_mean_compression_ratio)?;
    w.write_all(b",\"delta_usable_band_fraction_vs_ref\":")?;
    write_json_f64(w, c.delta_usable_band_fraction_vs_ref)?;
    w.write_all(b"}")?;
    Ok(())
}

fn write_pairwise_delta<W: io::Write>(w: &mut W, d: &PairwiseDelta) -> Result<(), EmitError> {
    w.write_all(b"{\"method\":")?;
    write_json_string(w, d.method.as_str())?;
    w.write_all(b",\"reference_method\":")?;
    write_json_string(w, d.reference_method.as_str())?;
    write!(
        w,
        ",\"delta_ood_pair_count\":{},\"delta_collapse_pair_count\":{},\"delta_nyquist_pair_count\":{},\"delta_usable_band_fraction\":",
        d.delta_ood_pair_count, d.delta_collapse_pair_count, d.delta_nyquist_pair_count
    )?;
    write_json_f64(w, d.delta_usable_band_fraction)?;
    w.write_all(b",\"delta_max_compression_ratio\":")?;
    write_json_f64(w, d.delta_max_compression_ratio)?;
    w.write_all(b",\"delta_geometric_mean_compression_ratio\":")?;
    write_json_f64(w, d.delta_geometric_mean_compression_ratio)?;
    w.write_all(b"}")?;
    Ok(())
}

pub fn write_compare_report_json<W: io::Write>(
    w: &mut W,
    name: Option<&str>,
    spec: &RopeSpec,
    report: &ComparisonReport,
) -> Result<(), EmitError> {
    w.write_all(b"{\"schema_version\":")?;
    write_json_string(w, COMPARE_SCHEMA_VERSION)?;
    w.write_all(b",\"mode\":\"compare\"")?;
    if let Some(n) = name {
        w.write_all(b",\"name\":")?;
        write_json_string(w, n)?;
    }
    w.write_all(b",\"config\":")?;
    write_rope_config(w, spec, report.rope.extension_factor)?;
    w.write_all(b",\"reference_method\":")?;
    write_json_string(w, report.reference_method.as_str())?;
    w.write_all(b",\"pareto_frontier_methods\":[")?;
    for (idx, m) in report.pareto_frontier_methods.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_string(w, m.as_str())?;
    }
    w.write_all(b"],\"ranked_methods\":[")?;
    for (idx, c) in report.ranked_methods.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_scorecard(w, c)?;
    }
    w.write_all(b"],\"pairwise_deltas\":[")?;
    for (idx, d) in report.pairwise_deltas.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_pairwise_delta(w, d)?;
    }
    w.write_all(b"],\"base_spectrum\":")?;
    write_base_spectrum(w, &report.rope.base_spectrum)?;
    w.write_all(b",\"methods\":")?;
    write_methods(w, &report.rope.methods)?;
    writeln!(
        w,
        ",\"strict_anomalies_detected\":{}}}",
        report.strict_anomalies_detected
    )?;
    Ok(())
}

fn write_coupled_sink_row<W: io::Write>(
    w: &mut W,
    r: &CoupledSinkRowReport,
) -> Result<(), EmitError> {
    w.write_all(b"{\"row_id\":")?;
    write_json_string(w, &r.row_id)?;
    write!(
        w,
        ",\"row_len\":{},\"query_position\":{},\"baseline_pos0_mass\":",
        r.row_len, r.query_position
    )?;
    write_json_f64(w, r.baseline_pos0_mass)?;
    w.write_all(b",\"coupled_pos0_mass\":")?;
    write_json_f64(w, r.coupled_pos0_mass)?;
    w.write_all(b",\"delta_pos0_mass\":")?;
    write_json_f64(w, r.delta_pos0_mass)?;
    w.write_all(b",\"baseline_entropy_nats\":")?;
    write_json_f64(w, r.baseline_entropy_nats)?;
    w.write_all(b",\"coupled_entropy_nats\":")?;
    write_json_f64(w, r.coupled_entropy_nats)?;
    w.write_all(b",\"delta_entropy_nats\":")?;
    write_json_f64(w, r.delta_entropy_nats)?;
    w.write_all(b",\"sink_amplification_ratio\":")?;
    match r.sink_amplification_ratio {
        Some(ratio) => write_json_f64(w, ratio)?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b",\"baseline_hhi\":")?;
    write_json_f64(w, r.baseline_hhi)?;
    w.write_all(b",\"coupled_hhi\":")?;
    write_json_f64(w, r.coupled_hhi)?;
    w.write_all(b",\"baseline_renyi2_nats\":")?;
    write_json_f64(w, r.baseline_renyi2_nats)?;
    w.write_all(b",\"coupled_renyi2_nats\":")?;
    write_json_f64(w, r.coupled_renyi2_nats)?;
    w.write_all(b",\"baseline_top1_top2_logit_gap\":")?;
    write_json_f64(w, r.baseline_top1_top2_logit_gap)?;
    w.write_all(b",\"coupled_top1_top2_logit_gap\":")?;
    write_json_f64(w, r.coupled_top1_top2_logit_gap)?;
    write!(
        w,
        ",\"baseline_top1_sink_flag\":{},\"baseline_pos0_sink_flag\":{},\"coupled_pos0_sink_flag\":{},\"sink_induced_flag\":{}}}",
        r.baseline_top1_sink_flag,
        r.baseline_pos0_sink_flag,
        r.coupled_pos0_sink_flag,
        r.sink_induced_flag
    )?;
    Ok(())
}

fn write_lag_kernel_pairs<W: io::Write>(w: &mut W, pairs: &[(u64, f64)]) -> Result<(), EmitError> {
    w.write_all(b"[")?;
    for (idx, &(lag, val)) in pairs.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{{\"lag\":{lag},\"kernel_value\":")?;
        write_json_f64(w, val)?;
        w.write_all(b"}")?;
    }
    w.write_all(b"]")?;
    Ok(())
}

fn write_method_spectral<W: io::Write>(
    w: &mut W,
    m: &MethodSpectralReport,
) -> Result<(), EmitError> {
    w.write_all(b"{\"method\":")?;
    write_json_string(w, m.method.as_str())?;
    write!(
        w,
        ",\"lag_count\":{},\"effective_mainlobe_radius\":{},\"mean_sq_kernel_energy\":",
        m.lag_count, m.effective_mainlobe_radius
    )?;
    write_json_f64(w, m.mean_sq_kernel_energy)?;
    w.write_all(b",\"peak_sidelobe_abs\":")?;
    write_json_f64(w, m.peak_sidelobe_abs)?;
    w.write_all(b",\"peak_sidelobe_lag\":")?;
    match m.peak_sidelobe_lag {
        Some(lag) => write!(w, "{lag}")?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b",\"high_freq_band_energy\":")?;
    write_json_f64(w, m.high_freq_band_energy)?;
    w.write_all(b",\"mid_freq_band_energy\":")?;
    write_json_f64(w, m.mid_freq_band_energy)?;
    w.write_all(b",\"low_freq_band_energy\":")?;
    write_json_f64(w, m.low_freq_band_energy)?;
    w.write_all(b",\"effective_spectral_rank\":")?;
    write_json_f64(w, m.effective_spectral_rank)?;
    write!(w, ",\"collision_lag_count\":{}", m.collision_lag_count)?;
    w.write_all(b",\"top_collision_lags\":")?;
    write_lag_kernel_pairs(w, &m.top_collision_lags)?;
    w.write_all(b",\"sampled_curve\":")?;
    write_lag_kernel_pairs(w, &m.sampled_curve)?;
    write!(
        w,
        ",\"sink_induced_rows\":{},\"coupled_sink_rows\":[",
        m.sink_induced_rows
    )?;
    for (idx, row) in m.coupled_sink_rows.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_coupled_sink_row(w, row)?;
    }
    w.write_all(b"]}")?;
    Ok(())
}

pub fn write_spectral_report_json<W: io::Write>(
    w: &mut W,
    name: Option<&str>,
    spec: &SpectralSpec,
    report: &SpectralReport,
) -> Result<(), EmitError> {
    w.write_all(b"{\"schema_version\":")?;
    write_json_string(w, SPECTRAL_SCHEMA_VERSION)?;
    w.write_all(b",\"mode\":\"spectral\"")?;
    if let Some(n) = name {
        w.write_all(b",\"name\":")?;
        write_json_string(w, n)?;
    }
    w.write_all(b",\"config\":")?;
    write_rope_config(w, &spec.rope, report.rope.extension_factor)?;
    write!(
        w,
        ",\"spectral_config\":{{\"lag_samples\":{}",
        spec.lag_samples
    )?;
    w.write_all(b",\"mainlobe_radius\":")?;
    match spec.mainlobe_radius {
        Some(r) => write!(w, "{r}")?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b",\"collision_threshold\":")?;
    write_json_f64(w, spec.collision_threshold)?;
    w.write_all(b",\"rope_kernel_gain\":")?;
    write_json_f64(w, spec.rope_kernel_gain)?;
    w.write_all(b",\"query_position\":")?;
    match spec.query_position {
        Some(q) => write!(w, "{q}")?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b"},\"lag_grid\":[")?;
    for (idx, &lag) in report.lag_grid.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{lag}")?;
    }
    w.write_all(b"],\"spectral_methods\":{")?;
    for (idx, m) in report.methods.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_string(w, m.method.as_str())?;
        w.write_all(b":")?;
        write_method_spectral(w, m)?;
    }
    w.write_all(b"},\"base_spectrum\":")?;
    write_base_spectrum(w, &report.rope.base_spectrum)?;
    w.write_all(b",\"methods\":")?;
    write_methods(w, &report.rope.methods)?;
    if !report.baseline_sink_rows.is_empty() {
        w.write_all(b",\"baseline_sink_rows\":")?;
        write_sink_rows(w, &report.baseline_sink_rows)?;
    }
    writeln!(
        w,
        ",\"strict_anomalies_detected\":{}}}",
        report.strict_anomalies_detected
    )?;
    Ok(())
}

fn write_sweep_cell<W: io::Write>(w: &mut W, c: &SweepCellSummary) -> Result<(), EmitError> {
    write!(w, "{{\"l_ext\":{},\"base\":", c.l_ext)?;
    write_json_f64(w, c.base)?;
    w.write_all(b",\"method\":")?;
    write_json_string(w, c.method.as_str())?;
    w.write_all(b",\"extension_factor\":")?;
    write_json_f64(w, c.extension_factor)?;
    w.write_all(b",\"attention_topology\":")?;
    write_json_string(w, c.attention_topology.as_str())?;
    write!(
        w,
        ",\"gqa_group_size\":{},\"kv_cache_bytes\":{},\"kv_cache_mib\":",
        c.gqa_group_size, c.kv_cache_bytes
    )?;
    write_json_f64(w, c.kv_cache_mib)?;
    write!(
        w,
        ",\"ood_pair_count\":{},\"collapse_pair_count\":{},\"nyquist_pair_count\":{},\"anomalous_pair_count\":{},\"affected_q_head_pairs\":{},\"usable_band_fraction\":",
        c.ood_pair_count,
        c.collapse_pair_count,
        c.nyquist_pair_count,
        c.anomalous_pair_count,
        c.affected_q_head_pairs
    )?;
    write_json_f64(w, c.usable_band_fraction)?;
    w.write_all(b",\"max_compression_ratio\":")?;
    write_json_f64(w, c.max_compression_ratio)?;
    write!(w, ",\"passes_policy\":{}}}", c.passes_policy)?;
    Ok(())
}

pub fn write_sweep_report_json<W: io::Write>(
    w: &mut W,
    name: Option<&str>,
    spec: &SweepSpec,
    report: &SweepReport,
) -> Result<(), EmitError> {
    w.write_all(b"{\"schema_version\":")?;
    write_json_string(w, SWEEP_SCHEMA_VERSION)?;
    w.write_all(b",\"mode\":\"sweep\"")?;
    if let Some(n) = name {
        w.write_all(b",\"name\":")?;
        write_json_string(w, n)?;
    }
    write!(
        w,
        ",\"config\":{{\"d\":{},\"l_train\":{},\"l_ext_values\":[",
        spec.d, spec.l_train
    )?;
    for (idx, &le) in report.sorted_l_ext_values.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{le}")?;
    }
    w.write_all(b"],\"bases\":[")?;
    for (idx, &b) in report.sorted_bases.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_f64(w, b)?;
    }
    w.write_all(b"],\"methods\":[")?;
    for (idx, m) in spec.methods.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_string(w, m.as_str())?;
    }
    w.write_all(b"],\"alpha\":")?;
    write_json_f64(w, spec.alpha)?;
    w.write_all(b",\"beta\":")?;
    write_json_f64(w, spec.beta)?;
    w.write_all(b",\"min_phase_sep\":")?;
    write_json_f64(w, spec.min_phase_sep)?;
    write!(w, ",\"position_stride\":{}", spec.position_stride)?;
    if spec.methods.contains(&ScalingMethod::Llama3Smooth) {
        w.write_all(b",\"llama3_low_freq_factor\":")?;
        write_json_f64(w, spec.llama3_low_freq_factor)?;
        w.write_all(b",\"llama3_high_freq_factor\":")?;
        write_json_f64(w, spec.llama3_high_freq_factor)?;
        if let Some(lf) = spec.llama3_factor {
            w.write_all(b",\"llama3_factor\":")?;
            write_json_f64(w, lf)?;
        }
    }
    if spec.methods.contains(&ScalingMethod::DynamicNtk) {
        w.write_all(b",\"dynamic_ntk_alpha\":")?;
        write_json_f64(w, spec.dynamic_ntk_alpha)?;
    }
    if spec.methods.contains(&ScalingMethod::LongRope) {
        if let Some(ref factors) = spec.longrope_factors {
            w.write_all(b",\"longrope_factors\":[")?;
            for (idx, &f) in factors.iter().enumerate() {
                if idx > 0 {
                    w.write_all(b",")?;
                }
                write_json_f64(w, f)?;
            }
            w.write_all(b"]")?;
        }
    }
    write!(
        w,
        ",\"architecture\":{{\"num_query_heads\":{},\"num_kv_heads\":{},\"num_layers\":{},\"kv_bytes_per_elem\":{},\"attention_topology\":",
        spec.architecture.num_query_heads,
        spec.architecture.num_kv_heads,
        spec.architecture.num_layers,
        spec.architecture.kv_bytes_per_elem
    )?;
    write_json_string(w, report.attention_topology.as_str())?;
    write!(
        w,
        ",\"gqa_group_size\":{},\"kv_cache_bytes_per_token\":{}}}",
        report.gqa_group_size, report.kv_cache_bytes_per_token
    )?;
    write!(
        w,
        ",\"policy\":{{\"max_ood_pairs\":{},\"max_collapse_pairs\":{},\"max_nyquist_pairs\":{},\"max_kv_cache_mib\":",
        spec.max_ood_pairs, spec.max_collapse_pairs, spec.max_nyquist_pairs
    )?;
    match spec.max_kv_cache_mib {
        Some(cap) => write_json_f64(w, cap)?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b"}}")?;

    let s = &report.summary;
    write!(
        w,
        ",\"summary\":{{\"total_cells\":{},\"passing_cells\":{},\"failing_cells\":{},\"uncovered_l_ext_values\":[",
        s.total_cells, s.passing_cells, s.failing_cells
    )?;
    for (idx, &le) in s.uncovered_l_ext_values.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write!(w, "{le}")?;
    }
    w.write_all(b"],\"max_safe_l_ext_overall\":")?;
    match s.max_safe_l_ext_overall {
        Some(v) => write!(w, "{v}")?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b",\"max_safe_l_ext_by_method\":{")?;
    for (idx, &(method, val)) in s.max_safe_l_ext_by_method.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_json_string(w, method.as_str())?;
        w.write_all(b":")?;
        match val {
            Some(v) => write!(w, "{v}")?,
            None => w.write_all(b"null")?,
        }
    }
    w.write_all(b"},\"recommended_cell\":")?;
    match s.recommended_cell {
        Some(ref cell) => write_sweep_cell(w, cell)?,
        None => w.write_all(b"null")?,
    }
    w.write_all(b"},\"cells\":[")?;
    for (idx, cell) in report.cells.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        write_sweep_cell(w, cell)?;
    }
    writeln!(
        w,
        "],\"strict_anomalies_detected\":{}}}",
        report.strict_anomalies_detected
    )?;
    Ok(())
}
