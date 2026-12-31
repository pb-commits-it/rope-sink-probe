use crate::compare::ComparisonReport;
use crate::config::{finalize_output_f64, RopeSpec, ScalingMethod};
use crate::json_emit::EmitError;
use crate::rope::RopeReport;
use crate::sink::SinkRowReport;
use crate::spectral::SpectralReport;
use crate::sweep::SweepReport;
use std::io;

fn write_csv_text<W: io::Write>(w: &mut W, raw: &str) -> io::Result<()> {
    let needs_neutralize = raw
        .as_bytes()
        .first()
        .is_some_and(|b| matches!(b, b'=' | b'+' | b'-' | b'@' | b'\t' | b'\r'));
    let needs_quote = needs_neutralize
        || raw
            .bytes()
            .any(|b| matches!(b, b',' | b'"' | b'\n' | b'\r'));

    if !needs_quote {
        return w.write_all(raw.as_bytes());
    }
    w.write_all(b"\"")?;
    if needs_neutralize {
        w.write_all(b"'")?;
    }
    for ch in raw.chars() {
        if ch == '"' {
            w.write_all(b"\"\"")?;
        } else {
            let mut buf = [0u8; 4];
            w.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
        }
    }
    w.write_all(b"\"")
}

fn write_csv_f64<W: io::Write>(w: &mut W, x: f64) -> Result<(), EmitError> {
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

/// Emits the 23-column tidy RoPE spectrum CSV table (LF endings) for `rope` and `analyze`.
pub fn write_rope_csv<W: io::Write>(
    w: &mut W,
    spec: &RopeSpec,
    rope: &RopeReport,
) -> Result<(), EmitError> {
    w.write_all(
        b"method,pair_index,base_theta,base_lambda,train_rotations,unseen_base_wavelength,effective_theta,effective_lambda,ext_rotations,delta_phi,folded_alias_rad,adj_cosine,compression_ratio,phase_excursion_ratio,ext_max_phase_rad,ext_full_wraps,ood_phase_extrapolated,nyquist_aliased,below_min_phase_sep,compression_induced_collapse,inherently_sub_threshold,schedule_weight,schedule_band\n",
    )?;

    for m in &rope.methods {
        for (bp, p) in rope.base_spectrum.iter().zip(m.pairs.iter()) {
            write_csv_text(w, m.method.as_str())?;
            write!(w, ",{},", p.pair_index)?;
            write_csv_f64(w, bp.base_theta)?;
            w.write_all(b",")?;
            write_csv_f64(w, bp.base_lambda)?;
            w.write_all(b",")?;
            write_csv_f64(w, bp.train_rotations)?;
            write!(w, ",{},", bp.unseen_base_wavelength)?;
            write_csv_f64(w, p.effective_theta)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.effective_lambda)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.ext_rotations)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.delta_phi)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.folded_alias_rad)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.adj_cosine)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.compression_ratio)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.phase_excursion_ratio)?;
            w.write_all(b",")?;
            write_csv_f64(w, p.ext_max_phase_rad)?;
            write!(
                w,
                ",{},{},{},{},{},{},",
                p.ext_full_wraps,
                p.ood_phase_extrapolated,
                p.nyquist_aliased,
                p.below_min_phase_sep,
                p.compression_induced_collapse,
                p.inherently_sub_threshold
            )?;

            match m.method {
                ScalingMethod::Yarn => {
                    if let Some(g) = p.yarn_gamma {
                        write_csv_f64(w, g)?;
                    }
                    w.write_all(b",")?;
                    if let Some(b) = p.yarn_band {
                        write_csv_text(w, b.as_str())?;
                    }
                }
                ScalingMethod::Llama3Smooth => {
                    if let Some(sf) = p.llama3_smooth_factor {
                        write_csv_f64(w, sf)?;
                    }
                    w.write_all(b",")?;
                    if let Some(b) = p.llama3_band {
                        write_csv_text(w, b.as_str())?;
                    }
                }
                ScalingMethod::LongRope => {
                    if let Some(lf) = p.longrope_factor {
                        write_csv_f64(w, lf)?;
                    }
                    w.write_all(b",")?;
                    let band = if spec.longrope_factors.is_some() {
                        "explicit_factor"
                    } else {
                        "geometric_ramp"
                    };
                    write_csv_text(w, band)?;
                }
                ScalingMethod::Unscaled
                | ScalingMethod::LinearPi
                | ScalingMethod::NtkAware
                | ScalingMethod::DynamicNtk => {
                    w.write_all(b",")?;
                }
            }
            w.write_all(b"\n")?;
        }
    }
    Ok(())
}

/// Emits the 13-column tidy comparative ranking CSV table (LF endings) for `compare`.
pub fn write_compare_csv<W: io::Write>(
    w: &mut W,
    report: &ComparisonReport,
) -> Result<(), EmitError> {
    w.write_all(
        b"rank,method,pareto_optimal,policy_clean,ood_pair_count,collapse_pair_count,nyquist_pair_count,unseen_pair_count,usable_band_fraction,max_ood_phase_excursion_ratio,max_compression_ratio,geometric_mean_compression_ratio,delta_usable_band_fraction_vs_ref\n",
    )?;
    for c in &report.ranked_methods {
        write!(w, "{},", c.rank)?;
        write_csv_text(w, c.method.as_str())?;
        write!(
            w,
            ",{},{},{},{},{},{},",
            c.pareto_optimal,
            c.policy_clean,
            c.ood_pair_count,
            c.collapse_pair_count,
            c.nyquist_pair_count,
            c.unseen_pair_count
        )?;
        write_csv_f64(w, c.usable_band_fraction)?;
        w.write_all(b",")?;
        write_csv_f64(w, c.max_ood_phase_excursion_ratio)?;
        w.write_all(b",")?;
        write_csv_f64(w, c.max_compression_ratio)?;
        w.write_all(b",")?;
        write_csv_f64(w, c.geometric_mean_compression_ratio)?;
        w.write_all(b",")?;
        write_csv_f64(w, c.delta_usable_band_fraction_vs_ref)?;
        w.write_all(b"\n")?;
    }
    Ok(())
}

/// Emits the 15-column tidy attention-sink CSV table (LF endings) for `sink`.
pub fn write_sink_csv<W: io::Write>(w: &mut W, rows: &[SinkRowReport]) -> Result<(), EmitError> {
    w.write_all(
        b"row_id,row_len,logit_scale,top1_index,max_logit,log_sum_exp,top1_mass,tail_mass,pos0_mass,entropy_nats,max_entropy_nats,normalized_entropy,effective_support,top1_sink_flag,pos0_sink_flag\n",
    )?;
    for r in rows {
        write_csv_text(w, &r.row_id)?;
        write!(w, ",{},", r.row_len)?;
        write_csv_f64(w, r.logit_scale)?;
        write!(w, ",{},", r.top1_index)?;
        write_csv_f64(w, r.max_logit)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.log_sum_exp)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.top1_mass)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.tail_mass)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.pos0_mass)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.entropy_nats)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.max_entropy_nats)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.normalized_entropy)?;
        w.write_all(b",")?;
        write_csv_f64(w, r.effective_support)?;
        writeln!(w, ",{},{}", r.top1_sink_flag, r.pos0_sink_flag)?;
    }
    Ok(())
}

/// Emits the 11-column tidy spectral summary CSV table (LF endings) for `spectral`.
pub fn write_spectral_csv<W: io::Write>(
    w: &mut W,
    report: &SpectralReport,
) -> Result<(), EmitError> {
    w.write_all(
        b"method,lag_count,mean_sq_kernel_energy,peak_sidelobe_abs,peak_sidelobe_lag,high_freq_band_energy,mid_freq_band_energy,low_freq_band_energy,effective_spectral_rank,collision_lag_count,sink_induced_rows\n",
    )?;
    for m in &report.methods {
        write_csv_text(w, m.method.as_str())?;
        write!(w, ",{},", m.lag_count)?;
        write_csv_f64(w, m.mean_sq_kernel_energy)?;
        w.write_all(b",")?;
        write_csv_f64(w, m.peak_sidelobe_abs)?;
        w.write_all(b",")?;
        if let Some(lag) = m.peak_sidelobe_lag {
            write!(w, "{lag}")?;
        }
        w.write_all(b",")?;
        write_csv_f64(w, m.high_freq_band_energy)?;
        w.write_all(b",")?;
        write_csv_f64(w, m.mid_freq_band_energy)?;
        w.write_all(b",")?;
        write_csv_f64(w, m.low_freq_band_energy)?;
        w.write_all(b",")?;
        write_csv_f64(w, m.effective_spectral_rank)?;
        writeln!(w, ",{},{}", m.collision_lag_count, m.sink_induced_rows)?;
    }
    Ok(())
}

/// Emits the 16-column tidy sweep CSV table (LF endings) for `sweep`.
pub fn write_sweep_csv<W: io::Write>(w: &mut W, report: &SweepReport) -> Result<(), EmitError> {
    w.write_all(
        b"l_ext,base,method,extension_factor,attention_topology,gqa_group_size,kv_cache_bytes,kv_cache_mib,ood_pair_count,collapse_pair_count,nyquist_pair_count,anomalous_pair_count,affected_q_head_pairs,usable_band_fraction,max_compression_ratio,passes_policy\n",
    )?;
    for c in &report.cells {
        write!(w, "{},", c.l_ext)?;
        write_csv_f64(w, c.base)?;
        w.write_all(b",")?;
        write_csv_text(w, c.method.as_str())?;
        w.write_all(b",")?;
        write_csv_f64(w, c.extension_factor)?;
        w.write_all(b",")?;
        write_csv_text(w, c.attention_topology.as_str())?;
        write!(w, ",{},{},", c.gqa_group_size, c.kv_cache_bytes)?;
        write_csv_f64(w, c.kv_cache_mib)?;
        write!(
            w,
            ",{},{},{},{},{},",
            c.ood_pair_count,
            c.collapse_pair_count,
            c.nyquist_pair_count,
            c.anomalous_pair_count,
            c.affected_q_head_pairs
        )?;
        write_csv_f64(w, c.usable_band_fraction)?;
        w.write_all(b",")?;
        write_csv_f64(w, c.max_compression_ratio)?;
        writeln!(w, ",{}", c.passes_policy)?;
    }
    Ok(())
}
