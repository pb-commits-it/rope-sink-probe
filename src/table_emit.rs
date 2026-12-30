use crate::config::RopeSpec;
use crate::rope::RopeReport;
use crate::sink::SinkRowReport;
use std::io;

fn fmt_num(x: f64) -> String {
    let v = if x == 0.0 { 0.0 } else { x };
    if v != 0.0 && v.abs() < 1e-4 {
        format!("{v:.6e}")
    } else {
        format!("{v:.6}")
    }
}

fn fmt_pairs(pairs: &[u32]) -> String {
    if pairs.is_empty() {
        return "[]".to_string();
    }
    let mut s = String::from("[");
    let show = pairs.len().min(8);
    for (idx, p) in pairs[..show].iter().enumerate() {
        if idx > 0 {
            s.push(',');
        }
        s.push_str(&p.to_string());
    }
    if pairs.len() > show {
        s.push_str(&format!(",...+{}", pairs.len() - show));
    }
    s.push(']');
    s
}

pub fn write_rope_table<W: io::Write>(
    w: &mut W,
    spec: &RopeSpec,
    rope: &RopeReport,
) -> io::Result<()> {
    writeln!(
        w,
        "RoPE Spectrum Comparison (d={}, base={}, L_train={}, L_ext={}, s={}, stride={}, min_phase_sep={})",
        spec.d,
        fmt_num(spec.base),
        spec.l_train,
        spec.l_ext,
        fmt_num(rope.extension_factor),
        spec.position_stride,
        fmt_num(spec.min_phase_sep)
    )?;
    writeln!(
        w,
        "{:<12} {:>12} {:>12} {:>10} {:>10} {:>8} {:<16} {:<16} {:<12}",
        "method",
        "max_dphi",
        "min_dphi",
        "max_comp",
        "max_ood_r",
        "all_col",
        "ood_pairs",
        "collapse_pairs",
        "nyq_pairs"
    )?;
    writeln!(w, "{}", "-".repeat(118))?;
    for m in &rope.methods {
        let s = &m.summary;
        writeln!(
            w,
            "{:<12} {:>12} {:>12} {:>10} {:>10} {:>8} {:<16} {:<16} {:<12}",
            m.method.as_str(),
            fmt_num(s.max_delta_phi),
            fmt_num(s.min_delta_phi),
            fmt_num(s.max_compression_ratio),
            fmt_num(s.max_ood_phase_excursion_ratio),
            s.all_pairs_collapsed,
            fmt_pairs(&s.ood_phase_extrapolated_pairs),
            fmt_pairs(&s.compression_induced_collapse_pairs),
            fmt_pairs(&s.nyquist_aliased_pairs)
        )?;
    }
    Ok(())
}

pub fn write_sink_table<W: io::Write>(w: &mut W, rows: &[SinkRowReport]) -> io::Result<()> {
    writeln!(w, "Synthetic Attention-Sink Diagnostics")?;
    writeln!(
        w,
        "{:<28} {:>5} {:>6} {:>12} {:>12} {:>14} {:>12} {:>12} {:>6} {:>6}",
        "row_id",
        "len",
        "top1",
        "top1_mass",
        "pos0_mass",
        "entropy_nats",
        "norm_H",
        "eff_supp",
        "sink1",
        "sink0"
    )?;
    writeln!(w, "{}", "-".repeat(122))?;
    for r in rows {
        writeln!(
            w,
            "{:<28} {:>5} {:>6} {:>12} {:>12} {:>14} {:>12} {:>12} {:>6} {:>6}",
            r.row_id,
            r.row_len,
            r.top1_index,
            fmt_num(r.top1_mass),
            fmt_num(r.pos0_mass),
            fmt_num(r.entropy_nats),
            fmt_num(r.normalized_entropy),
            fmt_num(r.effective_support),
            r.top1_sink_flag,
            r.pos0_sink_flag
        )?;
    }
    Ok(())
}
