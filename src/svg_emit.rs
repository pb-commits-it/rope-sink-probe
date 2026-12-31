use crate::config::{finalize_output_f64, RopeSpec, ScalingMethod};
use crate::json_emit::EmitError;
use crate::rope::RopeReport;
use crate::sink::SinkRowReport;
use crate::spectral::{SpectralReport, SpectralSpec};
use crate::sweep::{SweepReport, SweepSpec};
use std::io;

const SVG_W: f64 = 960.0;
const SVG_H: f64 = 540.0;
const MAX_POLYLINE_POINTS: usize = 512;

fn method_color(m: ScalingMethod) -> &'static str {
    match m {
        ScalingMethod::Unscaled => "#475569",
        ScalingMethod::LinearPi => "#dc2626",
        ScalingMethod::NtkAware => "#2563eb",
        ScalingMethod::Yarn => "#059669",
        ScalingMethod::Llama3Smooth => "#d97706",
        ScalingMethod::DynamicNtk => "#7c3aed",
        ScalingMethod::LongRope => "#0891b2",
    }
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Cross-platform fixed-precision SVG coordinate formatter (`{:.2}` with `-0.00` -> `0.00`).
pub fn fmt_svg_coord(x: f64) -> Result<String, EmitError> {
    let v = finalize_output_f64(x).map_err(EmitError::Probe)?;
    let clamped = v.clamp(0.0, SVG_W.max(SVG_H));
    let mut s = format!("{clamped:.2}");
    if s == "-0.00" {
        s = "0.00".to_string();
    }
    Ok(s)
}

fn fmt_svg_metric(x: f64) -> Result<String, EmitError> {
    let v = finalize_output_f64(x).map_err(EmitError::Probe)?;
    let mut s = if v == 0.0 {
        "0.00".to_string()
    } else if v.abs() < 0.01 || v.abs() >= 100_000.0 {
        format!("{v:.2e}")
    } else {
        format!("{v:.2}")
    };
    if s == "-0.00" {
        s = "0.00".to_string();
    }
    Ok(s)
}

/// Deterministic decimation to `<= max_pts` vertices preserving exact endpoints and local extremes.
fn decimate_points(pts: &[(f64, f64)], max_pts: usize) -> Vec<(f64, f64)> {
    if pts.len() <= max_pts || max_pts < 4 {
        return pts.to_vec();
    }
    let interior = &pts[1..pts.len() - 1];
    let buckets = (max_pts - 2) / 2;
    let mut out = Vec::with_capacity(max_pts);
    out.push(pts[0]);
    for b in 0..buckets {
        let start = (b * interior.len()) / buckets;
        let end = (((b + 1) * interior.len()) / buckets).max(start + 1);
        let slice = &interior[start..end.min(interior.len())];
        if slice.is_empty() {
            continue;
        }
        let mut min_i = 0;
        let mut max_i = 0;
        for (i, &(_, y)) in slice.iter().enumerate() {
            if y < slice[min_i].1 {
                min_i = i;
            }
            if y > slice[max_i].1 {
                max_i = i;
            }
        }
        if min_i == max_i {
            out.push(slice[min_i]);
        } else if min_i < max_i {
            out.push(slice[min_i]);
            out.push(slice[max_i]);
        } else {
            out.push(slice[max_i]);
            out.push(slice[min_i]);
        }
    }
    out.push(pts[pts.len() - 1]);
    out
}

fn write_svg_header<W: io::Write>(w: &mut W, title: &str, subtitle: &str) -> Result<(), EmitError> {
    w.write_all(b"<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 960 540\" width=\"960\" height=\"540\">\n")?;
    writeln!(w, "<title>{}</title>", escape_xml(title))?;
    w.write_all(
        b"<rect x=\"0.00\" y=\"0.00\" width=\"960.00\" height=\"540.00\" fill=\"#ffffff\"/>\n",
    )?;
    w.write_all(b"<rect x=\"12.00\" y=\"10.00\" width=\"936.00\" height=\"520.00\" rx=\"8.00\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    writeln!(
        w,
        "<text x=\"28.00\" y=\"34.00\" font-family=\"monospace\" font-size=\"15.00\" font-weight=\"bold\" fill=\"#0f172a\">{}</text>",
        escape_xml(title)
    )?;
    writeln!(
        w,
        "<text x=\"28.00\" y=\"52.00\" font-family=\"monospace\" font-size=\"11.00\" fill=\"#475569\">{}</text>",
        escape_xml(subtitle)
    )?;
    Ok(())
}

fn write_legend_row<W: io::Write>(
    w: &mut W,
    methods: &[ScalingMethod],
    y: f64,
) -> Result<(), EmitError> {
    let mut x = 28.0_f64;
    let ys = fmt_svg_coord(y)?;
    let y_line = fmt_svg_coord(y - 4.0)?;
    for &m in methods {
        let color = method_color(m);
        let x1 = fmt_svg_coord(x)?;
        let x2 = fmt_svg_coord(x + 14.0)?;
        let xt = fmt_svg_coord(x + 18.0)?;
        writeln!(
            w,
            "<line x1=\"{x1}\" y1=\"{y_line}\" x2=\"{x2}\" y2=\"{y_line}\" stroke=\"{color}\" stroke-width=\"2.50\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"{xt}\" y=\"{ys}\" font-family=\"monospace\" font-size=\"10.00\" fill=\"#1e293b\">{}</text>",
            escape_xml(m.as_str())
        )?;
        x += 126.0;
        if x > 840.0 {
            break;
        }
    }
    Ok(())
}

fn write_polyline<W: io::Write>(
    w: &mut W,
    pts: &[(f64, f64)],
    color: &str,
    stroke_w: &str,
) -> Result<(), EmitError> {
    if pts.is_empty() {
        return Ok(());
    }
    let dec = decimate_points(pts, MAX_POLYLINE_POINTS);
    w.write_all(b"<polyline fill=\"none\" stroke=\"")?;
    w.write_all(color.as_bytes())?;
    w.write_all(b"\" stroke-width=\"")?;
    w.write_all(stroke_w.as_bytes())?;
    w.write_all(b"\" points=\"")?;
    for (idx, &(px, py)) in dec.iter().enumerate() {
        if idx > 0 {
            w.write_all(b" ")?;
        }
        let sx = fmt_svg_coord(px.clamp(0.0, SVG_W))?;
        let sy = fmt_svg_coord(py.clamp(0.0, SVG_H))?;
        write!(w, "{sx},{sy}")?;
    }
    w.write_all(b"\"/>\n")?;
    Ok(())
}

fn map_linear(v: f64, lo: f64, hi: f64, px_lo: f64, px_hi: f64) -> f64 {
    if (hi - lo).abs() < 1e-15 {
        return 0.5 * (px_lo + px_hi);
    }
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    px_lo + t * (px_hi - px_lo)
}

/// 2-panel Wavelength Coverage & Adjacent Phase Separation SVG plate for `analyze`/`rope`/`compare`.
pub fn write_rope_svg<W: io::Write>(
    w: &mut W,
    spec: &RopeSpec,
    rope: &RopeReport,
) -> Result<(), EmitError> {
    let subtitle = format!(
        "d={} | base={} | L_train={} -> L_ext={} (s={}) | stride={} | min_phase_sep={}",
        spec.d,
        fmt_svg_metric(spec.base)?,
        spec.l_train,
        spec.l_ext,
        fmt_svg_metric(rope.extension_factor)?,
        spec.position_stride,
        fmt_svg_metric(spec.min_phase_sep)?
    );
    write_svg_header(
        w,
        "RoPE Wavelength Coverage & Adjacent Phase Separation",
        &subtitle,
    )?;

    let methods: Vec<ScalingMethod> = rope.methods.iter().map(|m| m.method).collect();
    write_legend_row(w, &methods, 72.0)?;

    let px_l = 88.0;
    let px_r = 924.0;
    let pair_count = rope.base_spectrum.len();
    let max_idx = (pair_count.saturating_sub(1)).max(1) as f64;

    // Top panel: log10(effective_lambda)
    let t_top = 92.0;
    let t_bot = 282.0;
    w.write_all(b"<rect x=\"88.00\" y=\"92.00\" width=\"836.00\" height=\"190.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    w.write_all(b"<text x=\"96.00\" y=\"107.00\" font-family=\"monospace\" font-size=\"11.00\" font-weight=\"bold\" fill=\"#0f172a\">Panel A: Effective Wavelength log10(lambda_eff) vs Pair Index</text>\n")?;

    let mut lam_min = (spec.l_train as f64).log10();
    let mut lam_max = (spec.l_ext as f64).log10();
    for m in &rope.methods {
        for p in &m.pairs {
            let lv = p.effective_lambda.max(1e-30).log10();
            if lv < lam_min {
                lam_min = lv;
            }
            if lv > lam_max {
                lam_max = lv;
            }
        }
    }
    lam_min = (lam_min - 0.3).floor();
    lam_max = (lam_max + 0.3).ceil();
    if (lam_max - lam_min) < 1.0 {
        lam_max = lam_min + 1.0;
    }

    // Horizontal grid & ticks for Panel A
    for step in 0..=4 {
        let lv = lam_min + (lam_max - lam_min) * (step as f64 / 4.0);
        let y = map_linear(lv, lam_min, lam_max, t_bot, t_top);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord(y + 3.5)?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"82.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">1e{}</text>",
            fmt_svg_metric(lv)?
        )?;
    }

    // Reference lines for L_train and L_ext
    for (label, val, color) in [
        ("L_train", spec.l_train as f64, "#0f766e"),
        ("L_ext", spec.l_ext as f64, "#b91c1c"),
    ] {
        let y = map_linear(val.log10(), lam_min, lam_max, t_bot, t_top);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord((y - 3.0).max(t_top + 12.0))?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"{color}\" stroke-width=\"1.20\" stroke-dasharray=\"5,4\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"920.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"{color}\">{label}={}</text>",
            val as u64
        )?;
    }

    for m in &rope.methods {
        let pts: Vec<(f64, f64)> = m
            .pairs
            .iter()
            .map(|p| {
                let x = map_linear(f64::from(p.pair_index), 0.0, max_idx, px_l, px_r);
                let y = map_linear(
                    p.effective_lambda.max(1e-30).log10(),
                    lam_min,
                    lam_max,
                    t_bot,
                    t_top,
                );
                (x, y)
            })
            .collect();
        write_polyline(w, &pts, method_color(m.method), "1.80")?;
    }

    // Bottom panel: log10(delta_phi)
    let b_top = 312.0;
    let b_bot = 492.0;
    w.write_all(b"<rect x=\"88.00\" y=\"312.00\" width=\"836.00\" height=\"180.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    w.write_all(b"<text x=\"96.00\" y=\"327.00\" font-family=\"monospace\" font-size=\"11.00\" font-weight=\"bold\" fill=\"#0f172a\">Panel B: Adjacent Phase Separation log10(delta_phi) vs Pair Index</text>\n")?;

    let mut dp_min = spec.min_phase_sep.max(1e-30).log10();
    let mut dp_max = std::f64::consts::PI.log10();
    for m in &rope.methods {
        for p in &m.pairs {
            let lv = p.delta_phi.max(1e-30).log10();
            if lv < dp_min {
                dp_min = lv;
            }
            if lv > dp_max {
                dp_max = lv;
            }
        }
    }
    dp_min = (dp_min - 0.3).floor();
    dp_max = (dp_max + 0.3).ceil();
    if (dp_max - dp_min) < 1.0 {
        dp_max = dp_min + 1.0;
    }

    for step in 0..=4 {
        let lv = dp_min + (dp_max - dp_min) * (step as f64 / 4.0);
        let y = map_linear(lv, dp_min, dp_max, b_bot, b_top);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord(y + 3.5)?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"82.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">1e{}</text>",
            fmt_svg_metric(lv)?
        )?;
    }

    for (label, val, color) in [
        ("min_phase_sep", spec.min_phase_sep, "#d97706"),
        ("nyquist_pi", std::f64::consts::PI, "#b91c1c"),
    ] {
        let y = map_linear(val.max(1e-30).log10(), dp_min, dp_max, b_bot, b_top);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord((y - 3.0).max(b_top + 12.0))?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"{color}\" stroke-width=\"1.20\" stroke-dasharray=\"5,4\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"920.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"{color}\">{label}={}</text>",
            fmt_svg_metric(val)?
        )?;
    }

    for m in &rope.methods {
        let pts: Vec<(f64, f64)> = m
            .pairs
            .iter()
            .map(|p| {
                let x = map_linear(f64::from(p.pair_index), 0.0, max_idx, px_l, px_r);
                let y = map_linear(p.delta_phi.max(1e-30).log10(), dp_min, dp_max, b_bot, b_top);
                (x, y)
            })
            .collect();
        write_polyline(w, &pts, method_color(m.method), "1.80")?;
    }

    writeln!(
        w,
        "<text x=\"506.00\" y=\"516.00\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10.50\" fill=\"#334155\">Rotary Pair Index i (0 .. {})</text>",
        pair_count.saturating_sub(1)
    )?;
    w.write_all(b"</svg>\n")?;
    Ok(())
}

/// 2-panel Positional Kernel K(lag) & Band Energy SVG plate for `spectral`.
pub fn write_spectral_svg<W: io::Write>(
    w: &mut W,
    spec: &SpectralSpec,
    report: &SpectralReport,
) -> Result<(), EmitError> {
    let subtitle = format!(
        "d={} | base={} | L_train={} -> L_ext={} | lags={} | threshold={} | gain={}",
        spec.rope.d,
        fmt_svg_metric(spec.rope.base)?,
        spec.rope.l_train,
        spec.rope.l_ext,
        report.lag_grid.len(),
        fmt_svg_metric(spec.collision_threshold)?,
        fmt_svg_metric(spec.rope_kernel_gain)?
    );
    write_svg_header(
        w,
        "RoPE Relative-Position Kernel K(lag) & Spectral Band Energy",
        &subtitle,
    )?;

    let methods: Vec<ScalingMethod> = report.methods.iter().map(|m| m.method).collect();
    write_legend_row(w, &methods, 72.0)?;

    let px_l = 88.0;
    let px_r = 924.0;
    let t_top = 92.0;
    let t_bot = 290.0;
    w.write_all(b"<rect x=\"88.00\" y=\"92.00\" width=\"836.00\" height=\"198.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    w.write_all(b"<text x=\"96.00\" y=\"107.00\" font-family=\"monospace\" font-size=\"11.00\" font-weight=\"bold\" fill=\"#0f172a\">Panel A: Relative-Position Kernel K(lag) vs log10(lag)</text>\n")?;

    let max_lag_log = ((spec.rope.l_ext.saturating_sub(1)).max(1) as f64)
        .log10()
        .max(1.0);
    for tick in [-1.0_f64, -0.5, 0.0, 0.5, 1.0] {
        let y = map_linear(tick, -1.0, 1.0, t_bot, t_top);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord(y + 3.5)?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"82.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">{}</text>",
            fmt_svg_metric(tick)?
        )?;
    }

    let y_thresh = map_linear(spec.collision_threshold, -1.0, 1.0, t_bot, t_top);
    let yts = fmt_svg_coord(y_thresh)?;
    let ytt = fmt_svg_coord((y_thresh - 3.0).max(t_top + 12.0))?;
    writeln!(
        w,
        "<line x1=\"88.00\" y1=\"{yts}\" x2=\"924.00\" y2=\"{yts}\" stroke=\"#b91c1c\" stroke-width=\"1.20\" stroke-dasharray=\"5,4\"/>"
    )?;
    writeln!(
        w,
        "<text x=\"920.00\" y=\"{ytt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#b91c1c\">collision_threshold={}</text>",
        fmt_svg_metric(spec.collision_threshold)?
    )?;

    for m in &report.methods {
        let pts: Vec<(f64, f64)> = m
            .sampled_curve
            .iter()
            .map(|&(lag, kval)| {
                let x = map_linear((lag.max(1) as f64).log10(), 0.0, max_lag_log, px_l, px_r);
                let y = map_linear(kval, -1.0, 1.0, t_bot, t_top);
                (x, y)
            })
            .collect();
        write_polyline(w, &pts, method_color(m.method), "1.70")?;
    }

    // Bottom panel: band energies & normalized spectral rank bars per method
    let b_top = 318.0;
    let b_bot = 492.0;
    w.write_all(b"<rect x=\"88.00\" y=\"318.00\" width=\"836.00\" height=\"174.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    w.write_all(b"<text x=\"96.00\" y=\"333.00\" font-family=\"monospace\" font-size=\"11.00\" font-weight=\"bold\" fill=\"#0f172a\">Panel B: Normalized Spectral Rank (R_eff/P) &amp; Mean-Squared Band Energy</text>\n")?;

    let p_f64 = f64::from(spec.rope.d / 2).max(1.0);
    let n_methods = report.methods.len().max(1);
    let group_w = (px_r - px_l) / (n_methods as f64);
    let bar_w = (group_w * 0.16).clamp(6.0, 24.0);

    for (idx, m) in report.methods.iter().enumerate() {
        let gx = px_l + (idx as f64 + 0.12) * group_w;
        let metrics = [
            (m.effective_spectral_rank / p_f64, "#2563eb"),
            (m.high_freq_band_energy, "#059669"),
            (m.mid_freq_band_energy, "#d97706"),
            (m.low_freq_band_energy, "#dc2626"),
        ];
        for (bi, &(val, color)) in metrics.iter().enumerate() {
            let clamped = val.clamp(0.0, 1.0);
            let h = clamped * (b_bot - (b_top + 24.0));
            let bx = gx + (bi as f64) * (bar_w + 3.0);
            let by = b_bot - h;
            writeln!(
                w,
                "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{color}\"/>",
                fmt_svg_coord(bx)?,
                fmt_svg_coord(by)?,
                fmt_svg_coord(bar_w)?,
                fmt_svg_coord(h)?
            )?;
        }
        let cx = gx + 2.0 * (bar_w + 3.0);
        writeln!(
            w,
            "<text x=\"{}\" y=\"508.00\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#334155\">{}</text>",
            fmt_svg_coord(cx)?,
            escape_xml(m.method.as_str())
        )?;
    }

    w.write_all(b"</svg>\n")?;
    Ok(())
}

/// 2-panel Context-Extension Safe Envelope & KV-Cache Scaling SVG plate for `sweep`.
pub fn write_sweep_svg<W: io::Write>(
    w: &mut W,
    spec: &SweepSpec,
    report: &SweepReport,
) -> Result<(), EmitError> {
    let subtitle = format!(
        "d={} | L_train={} | topology={} (Q={}, KV={}, layers={}) | passing={}/{}",
        spec.d,
        spec.l_train,
        report.attention_topology.as_str(),
        spec.architecture.num_query_heads,
        spec.architecture.num_kv_heads,
        spec.architecture.num_layers,
        report.summary.passing_cells,
        report.summary.total_cells
    );
    write_svg_header(
        w,
        "GQA Context-Extension Safe Envelope & KV-Cache Scaling",
        &subtitle,
    )?;

    write_legend_row(w, &spec.methods, 72.0)?;

    let px_l = 88.0;
    let px_r = 924.0;
    let t_top = 92.0;
    let t_bot = 290.0;
    w.write_all(b"<rect x=\"88.00\" y=\"92.00\" width=\"836.00\" height=\"198.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    w.write_all(b"<text x=\"96.00\" y=\"107.00\" font-family=\"monospace\" font-size=\"11.00\" font-weight=\"bold\" fill=\"#0f172a\">Panel A: Best Usable Band Fraction vs Context Length L_ext (filled=pass, ring=fail)</text>\n")?;

    let l_min_log = (*report.sorted_l_ext_values.first().unwrap_or(&2) as f64).log2();
    let l_max_log = (*report.sorted_l_ext_values.last().unwrap_or(&4) as f64).log2();

    for tick in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
        let y = map_linear(tick, 0.0, 1.0, t_bot, t_top + 18.0);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord(y + 3.5)?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"82.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">{}</text>",
            fmt_svg_metric(tick)?
        )?;
    }

    for &method in &spec.methods {
        let color = method_color(method);
        let mut pts = Vec::new();
        let mut markers: Vec<(f64, f64, bool)> = Vec::new();
        for &le in &report.sorted_l_ext_values {
            let mut best: Option<(f64, bool)> = None;
            for c in report
                .cells
                .iter()
                .filter(|c| c.l_ext == le && c.method == method)
            {
                let replace = match best {
                    None => true,
                    Some((bu, bp)) => {
                        (c.passes_policy && !bp)
                            || (c.passes_policy == bp && c.usable_band_fraction > bu)
                    }
                };
                if replace {
                    best = Some((c.usable_band_fraction, c.passes_policy));
                }
            }
            if let Some((usable, pass)) = best {
                let x = map_linear(
                    (le as f64).log2(),
                    l_min_log,
                    l_max_log,
                    px_l + 16.0,
                    px_r - 16.0,
                );
                let y = map_linear(usable, 0.0, 1.0, t_bot, t_top + 18.0);
                pts.push((x, y));
                markers.push((x, y, pass));
            }
        }
        write_polyline(w, &pts, color, "1.80")?;
        for (mx, my, pass) in markers {
            let cx = fmt_svg_coord(mx)?;
            let cy = fmt_svg_coord(my)?;
            if pass {
                writeln!(
                    w,
                    "<circle cx=\"{cx}\" cy=\"{cy}\" r=\"4.00\" fill=\"{color}\" stroke=\"#ffffff\" stroke-width=\"1.00\"/>"
                )?;
            } else {
                writeln!(
                    w,
                    "<circle cx=\"{cx}\" cy=\"{cy}\" r=\"4.00\" fill=\"#ffffff\" stroke=\"{color}\" stroke-width=\"1.80\"/>"
                )?;
            }
        }
    }

    // Bottom panel: KV-cache MiB scaling curve vs L_ext
    let b_top = 318.0;
    let b_bot = 486.0;
    w.write_all(b"<rect x=\"88.00\" y=\"318.00\" width=\"836.00\" height=\"168.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;
    w.write_all(b"<text x=\"96.00\" y=\"333.00\" font-family=\"monospace\" font-size=\"11.00\" font-weight=\"bold\" fill=\"#0f172a\">Panel B: KV-Cache Footprint (MiB) vs Context Length L_ext</text>\n")?;

    let mut kv_pts = Vec::new();
    let mut kv_max = spec.max_kv_cache_mib.unwrap_or(0.0);
    for &le in &report.sorted_l_ext_values {
        let mib = (report.kv_cache_bytes_per_token as f64 * le as f64) / 1_048_576.0;
        if mib > kv_max {
            kv_max = mib;
        }
        kv_pts.push((le, mib));
    }
    kv_max = (kv_max * 1.1).max(1.0);

    for step in 0..=4 {
        let v = kv_max * (step as f64 / 4.0);
        let y = map_linear(v, 0.0, kv_max, b_bot, b_top + 20.0);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord(y + 3.5)?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ys}\" x2=\"924.00\" y2=\"{ys}\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"82.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">{}</text>",
            fmt_svg_metric(v)?
        )?;
    }

    if let Some(cap) = spec.max_kv_cache_mib {
        let yc = map_linear(cap, 0.0, kv_max, b_bot, b_top + 20.0);
        let ycs = fmt_svg_coord(yc)?;
        let yct = fmt_svg_coord((yc - 3.0).max(b_top + 16.0))?;
        writeln!(
            w,
            "<line x1=\"88.00\" y1=\"{ycs}\" x2=\"924.00\" y2=\"{ycs}\" stroke=\"#b91c1c\" stroke-width=\"1.20\" stroke-dasharray=\"5,4\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"920.00\" y=\"{yct}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#b91c1c\">max_kv_mib={}</text>",
            fmt_svg_metric(cap)?
        )?;
    }

    let mapped_kv: Vec<(f64, f64)> = kv_pts
        .iter()
        .map(|&(le, mib)| {
            let x = map_linear(
                (le as f64).log2(),
                l_min_log,
                l_max_log,
                px_l + 16.0,
                px_r - 16.0,
            );
            let y = map_linear(mib, 0.0, kv_max, b_bot, b_top + 20.0);
            (x, y)
        })
        .collect();
    write_polyline(w, &mapped_kv, "#0f172a", "2.00")?;

    let tick_step = (report.sorted_l_ext_values.len() / 8).max(1);
    for (idx, &(le, _)) in kv_pts.iter().enumerate() {
        let (mx, my) = mapped_kv[idx];
        writeln!(
            w,
            "<circle cx=\"{}\" cy=\"{}\" r=\"3.50\" fill=\"#0f172a\"/>",
            fmt_svg_coord(mx)?,
            fmt_svg_coord(my)?
        )?;
        if idx % tick_step == 0 || idx + 1 == kv_pts.len() {
            writeln!(
                w,
                "<text x=\"{}\" y=\"504.00\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#334155\">{le}</text>",
                fmt_svg_coord(mx)?
            )?;
        }
    }

    w.write_all(b"<text x=\"506.00\" y=\"522.00\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10.50\" fill=\"#334155\">Target Context Length L_ext (log2 scale)</text>\n")?;
    w.write_all(b"</svg>\n")?;
    Ok(())
}

/// Attention-Sink Mass vs Normalized Entropy Quadrant SVG plate for `sink`.
pub fn write_sink_svg<W: io::Write>(w: &mut W, rows: &[SinkRowReport]) -> Result<(), EmitError> {
    let sink_count = rows.iter().filter(|r| r.top1_sink_flag).count();
    let subtitle = format!(
        "rows={} | top1_sink_flagged={} | circles=top1_mass, squares=pos0_mass",
        rows.len(),
        sink_count
    );
    write_svg_header(
        w,
        "Attention-Sink Concentration: Mass vs Normalized Entropy",
        &subtitle,
    )?;

    let px_l = 96.0;
    let px_r = 904.0;
    let py_top = 86.0;
    let py_bot = 478.0;
    w.write_all(b"<rect x=\"96.00\" y=\"86.00\" width=\"808.00\" height=\"392.00\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.00\"/>\n")?;

    let mass_t = rows.first().map_or(0.50, |r| r.sink_mass_threshold);
    let ent_t = rows.first().map_or(0.50, |r| r.sink_norm_entropy_threshold);

    // Highlight sink danger quadrant (top-left: entropy <= ent_t and mass >= mass_t)
    let x_ent = map_linear(ent_t, 0.0, 1.0, px_l, px_r);
    let y_mass = map_linear(mass_t, 0.0, 1.0, py_bot, py_top);
    writeln!(
        w,
        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#fee2e2\" opacity=\"0.55\"/>",
        fmt_svg_coord(px_l)?,
        fmt_svg_coord(py_top)?,
        fmt_svg_coord((x_ent - px_l).max(0.0))?,
        fmt_svg_coord((y_mass - py_top).max(0.0))?
    )?;

    for tick in [0.0_f64, 0.25, 0.5, 0.75, 1.0] {
        let y = map_linear(tick, 0.0, 1.0, py_bot, py_top);
        let x = map_linear(tick, 0.0, 1.0, px_l, px_r);
        let ys = fmt_svg_coord(y)?;
        let yt = fmt_svg_coord(y + 3.5)?;
        let xs = fmt_svg_coord(x)?;
        writeln!(
            w,
            "<line x1=\"96.00\" y1=\"{ys}\" x2=\"904.00\" y2=\"{ys}\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<line x1=\"{xs}\" y1=\"86.00\" x2=\"{xs}\" y2=\"478.00\" stroke=\"#e2e8f0\" stroke-width=\"0.75\"/>"
        )?;
        writeln!(
            w,
            "<text x=\"88.00\" y=\"{yt}\" text-anchor=\"end\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">{}</text>",
            fmt_svg_metric(tick)?
        )?;
        writeln!(
            w,
            "<text x=\"{xs}\" y=\"496.00\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"9.50\" fill=\"#64748b\">{}</text>",
            fmt_svg_metric(tick)?
        )?;
    }

    let xes = fmt_svg_coord(x_ent)?;
    let yms = fmt_svg_coord(y_mass)?;
    writeln!(
        w,
        "<line x1=\"{xes}\" y1=\"86.00\" x2=\"{xes}\" y2=\"478.00\" stroke=\"#b91c1c\" stroke-width=\"1.20\" stroke-dasharray=\"5,4\"/>"
    )?;
    writeln!(
        w,
        "<line x1=\"96.00\" y1=\"{yms}\" x2=\"904.00\" y2=\"{yms}\" stroke=\"#b91c1c\" stroke-width=\"1.20\" stroke-dasharray=\"5,4\"/>"
    )?;

    for (idx, r) in rows.iter().enumerate() {
        let x = map_linear(r.normalized_entropy, 0.0, 1.0, px_l, px_r);
        let y_top1 = map_linear(r.top1_mass, 0.0, 1.0, py_bot, py_top);
        let y_pos0 = map_linear(r.pos0_mass, 0.0, 1.0, py_bot, py_top);
        let color = if r.top1_sink_flag {
            "#dc2626"
        } else {
            "#2563eb"
        };
        writeln!(
            w,
            "<circle cx=\"{}\" cy=\"{}\" r=\"4.50\" fill=\"{color}\" stroke=\"#ffffff\" stroke-width=\"1.00\"/>",
            fmt_svg_coord(x)?,
            fmt_svg_coord(y_top1)?
        )?;
        writeln!(
            w,
            "<rect x=\"{}\" y=\"{}\" width=\"6.00\" height=\"6.00\" fill=\"#059669\" stroke=\"#ffffff\" stroke-width=\"0.80\"/>",
            fmt_svg_coord((x - 3.0).clamp(0.0, SVG_W))?,
            fmt_svg_coord((y_pos0 - 3.0).clamp(0.0, SVG_H))?
        )?;
        if idx < 12 {
            writeln!(
                w,
                "<text x=\"{}\" y=\"{}\" font-family=\"monospace\" font-size=\"9.00\" fill=\"#1e293b\">{}</text>",
                fmt_svg_coord((x + 7.0).min(px_r - 80.0))?,
                fmt_svg_coord((y_top1 - 4.0).max(py_top + 12.0))?,
                escape_xml(&r.row_id)
            )?;
        }
    }

    w.write_all(b"<text x=\"500.00\" y=\"518.00\" text-anchor=\"middle\" font-family=\"monospace\" font-size=\"10.50\" fill=\"#334155\">Normalized Shannon Entropy H / ln(n)</text>\n")?;
    w.write_all(b"</svg>\n")?;
    Ok(())
}
