use crate::config::{finalize_output_f64, RopeSpec};
use crate::error::ProbeError;
use crate::rope::{BaseSpectrumPair, MethodPairReport, MethodReport, MethodSummary, RopeReport};
use crate::sink::SinkRowReport;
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

fn write_json_f64<W: io::Write>(w: &mut W, x: f64) -> Result<(), EmitError> {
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

fn write_rope_config<W: io::Write>(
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
    w.write_all(b"]}")?;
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
