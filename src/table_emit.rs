use crate::compare::ComparisonReport;
use crate::config::RopeSpec;
use crate::rope::RopeReport;
use crate::sink::SinkRowReport;
use crate::spectral::{SpectralReport, SpectralSpec};
use crate::sweep::{SweepReport, SweepSpec};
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
    let method_w = rope
        .methods
        .iter()
        .map(|m| m.method.as_str().len())
        .max()
        .unwrap_or(12)
        .max(12);
    let divider_w = 118 + (method_w - 12);
    writeln!(
        w,
        "{:<method_w$} {:>12} {:>12} {:>10} {:>10} {:>8} {:<16} {:<16} {:<12}",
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
    writeln!(w, "{}", "-".repeat(divider_w))?;
    for m in &rope.methods {
        let s = &m.summary;
        writeln!(
            w,
            "{:<method_w$} {:>12} {:>12} {:>10} {:>10} {:>8} {:<16} {:<16} {:<12}",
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

pub fn write_compare_table<W: io::Write>(
    w: &mut W,
    spec: &RopeSpec,
    report: &ComparisonReport,
) -> io::Result<()> {
    let method_w = report
        .ranked_methods
        .iter()
        .map(|c| c.method.as_str().len())
        .max()
        .unwrap_or(12)
        .max(12);
    let divider_w = 114 + (method_w - 12);
    writeln!(
        w,
        "RoPE Comparative Ranking (d={}, base={}, L_train={}, L_ext={}, s={}, ref={})",
        spec.d,
        fmt_num(spec.base),
        spec.l_train,
        spec.l_ext,
        fmt_num(report.rope.extension_factor),
        report.reference_method.as_str()
    )?;
    writeln!(
        w,
        "{:>4} {:<method_w$} {:>6} {:>6} {:>5} {:>5} {:>5} {:>10} {:>10} {:>10} {:>10} {:>11}",
        "rank",
        "method",
        "pareto",
        "clean",
        "ood",
        "col",
        "nyq",
        "usable",
        "max_ood_r",
        "max_comp",
        "gmean_cmp",
        "d_usable"
    )?;
    writeln!(w, "{}", "-".repeat(divider_w))?;
    for c in &report.ranked_methods {
        writeln!(
            w,
            "{:>4} {:<method_w$} {:>6} {:>6} {:>5} {:>5} {:>5} {:>10} {:>10} {:>10} {:>10} {:>11}",
            c.rank,
            c.method.as_str(),
            c.pareto_optimal,
            c.policy_clean,
            c.ood_pair_count,
            c.collapse_pair_count,
            c.nyquist_pair_count,
            fmt_num(c.usable_band_fraction),
            fmt_num(c.max_ood_phase_excursion_ratio),
            fmt_num(c.max_compression_ratio),
            fmt_num(c.geometric_mean_compression_ratio),
            fmt_num(c.delta_usable_band_fraction_vs_ref)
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

pub fn write_spectral_table<W: io::Write>(
    w: &mut W,
    spec: &SpectralSpec,
    report: &SpectralReport,
) -> io::Result<()> {
    let method_w = report
        .methods
        .iter()
        .map(|m| m.method.as_str().len())
        .max()
        .unwrap_or(12)
        .max(12);
    let divider_w = 126 + (method_w - 12);
    writeln!(
        w,
        "Spectral Positional Collision & Energy Diagnostics (d={}, base={}, L_train={}, L_ext={}, lags={}, thresh={}, gain={})",
        spec.rope.d,
        fmt_num(spec.rope.base),
        spec.rope.l_train,
        spec.rope.l_ext,
        report.lag_grid.len(),
        fmt_num(spec.collision_threshold),
        fmt_num(spec.rope_kernel_gain)
    )?;
    writeln!(
        w,
        "{:<method_w$} {:>6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>9}",
        "method",
        "excl",
        "mean_k2",
        "peak_sl",
        "peak_lag",
        "hi_band",
        "mid_band",
        "low_band",
        "spec_rank",
        "coll",
        "sink_ind"
    )?;
    writeln!(w, "{}", "-".repeat(divider_w))?;
    for m in &report.methods {
        let peak_lag_s = match m.peak_sidelobe_lag {
            Some(l) => l.to_string(),
            None => "-".to_string(),
        };
        writeln!(
            w,
            "{:<method_w$} {:>6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>9}",
            m.method.as_str(),
            m.effective_mainlobe_radius,
            fmt_num(m.mean_sq_kernel_energy),
            fmt_num(m.peak_sidelobe_abs),
            peak_lag_s,
            fmt_num(m.high_freq_band_energy),
            fmt_num(m.mid_freq_band_energy),
            fmt_num(m.low_freq_band_energy),
            fmt_num(m.effective_spectral_rank),
            m.collision_lag_count,
            m.sink_induced_rows
        )?;
    }
    Ok(())
}

pub fn write_sweep_table<W: io::Write>(
    w: &mut W,
    spec: &SweepSpec,
    report: &SweepReport,
) -> io::Result<()> {
    let method_w = report
        .cells
        .iter()
        .map(|c| c.method.as_str().len())
        .max()
        .unwrap_or(12)
        .max(12);
    let divider_w = 132 + (method_w - 12);
    writeln!(
        w,
        "GQA Context-Extension Sweep (d={}, L_train={}, topology={}, Q={}, KV={}, layers={}, kv_bytes_per_tok={}, passing={}/{})",
        spec.d,
        spec.l_train,
        report.attention_topology.as_str(),
        spec.architecture.num_query_heads,
        spec.architecture.num_kv_heads,
        spec.architecture.num_layers,
        report.kv_cache_bytes_per_token,
        report.summary.passing_cells,
        report.summary.total_cells
    )?;
    writeln!(
        w,
        "{:>10} {:>12} {:<method_w$} {:>10} {:>5} {:>5} {:>5} {:>6} {:>10} {:>10} {:>10} {:>6}",
        "l_ext",
        "base",
        "method",
        "kv_mib",
        "ood",
        "col",
        "nyq",
        "anom",
        "aff_q_pr",
        "usable",
        "max_comp",
        "pass"
    )?;
    writeln!(w, "{}", "-".repeat(divider_w))?;
    for c in &report.cells {
        writeln!(
            w,
            "{:>10} {:>12} {:<method_w$} {:>10} {:>5} {:>5} {:>5} {:>6} {:>10} {:>10} {:>10} {:>6}",
            c.l_ext,
            fmt_num(c.base),
            c.method.as_str(),
            fmt_num(c.kv_cache_mib),
            c.ood_pair_count,
            c.collapse_pair_count,
            c.nyquist_pair_count,
            c.anomalous_pair_count,
            c.affected_q_head_pairs,
            fmt_num(c.usable_band_fraction),
            fmt_num(c.max_compression_ratio),
            c.passes_policy
        )?;
    }
    Ok(())
}
