use crate::json_emit::{write_json_f64, write_json_string, EmitError};
use crate::rope::RopeReport;
use crate::sink::SinkRowReport;
use crate::spectral::SpectralReport;
use crate::sweep::SweepReport;
use std::io;

pub const SARIF_SCHEMA_URI: &str = "https://json.schemastore.org/sarif-2.1.0.json";
pub const SARIF_VERSION: &str = "2.1.0";
pub const TOOL_INFO_URI: &str = "https://github.com/pb-commits-it/rope-sink-probe";

struct SarifRule {
    id: &'static str,
    name: &'static str,
    level: &'static str,
    short_desc: &'static str,
}

const RULES: [SarifRule; 6] = [
    SarifRule {
        id: "RSP001",
        name: "ood-phase-extrapolated",
        level: "error",
        short_desc: "RoPE frequency pair extrapolates beyond training phase excursion bounds.",
    },
    SarifRule {
        id: "RSP002",
        name: "compression-induced-collapse",
        level: "warning",
        short_desc:
            "RoPE frequency compression collapses adjacent phase separation below threshold.",
    },
    SarifRule {
        id: "RSP003",
        name: "nyquist-aliased",
        level: "error",
        short_desc: "RoPE stride phase step meets or exceeds the Nyquist limit (pi radians).",
    },
    SarifRule {
        id: "RSP004",
        name: "attention-sink-concentrated",
        level: "warning",
        short_desc: "Softmax attention mass concentrates into a low-entropy sink token.",
    },
    SarifRule {
        id: "RSP005",
        name: "spectral-positional-collision",
        level: "warning",
        short_desc:
            "RoPE relative-position kernel exhibits sidelobe positional collision above threshold.",
    },
    SarifRule {
        id: "RSP006",
        name: "sweep-policy-violation",
        level: "error",
        short_desc: "Target context length has zero policy-compliant schedules in sweep grid.",
    },
];

enum PropVal {
    UInt(u64),
    Float(f64),
    Str(String),
    Bool(bool),
}

struct SarifFinding {
    rule_id: &'static str,
    level: &'static str,
    message: String,
    logical_fqn: String,
    properties: Vec<(&'static str, PropVal)>,
}

fn write_sarif_envelope<W: io::Write>(
    w: &mut W,
    findings: &[SarifFinding],
) -> Result<(), EmitError> {
    w.write_all(b"{\"$schema\":")?;
    write_json_string(w, SARIF_SCHEMA_URI)?;
    w.write_all(b",\"version\":")?;
    write_json_string(w, SARIF_VERSION)?;
    w.write_all(b",\"runs\":[{\"tool\":{\"driver\":{\"name\":\"rope-sink-probe\",\"version\":")?;
    write_json_string(w, env!("CARGO_PKG_VERSION"))?;
    w.write_all(b",\"informationUri\":")?;
    write_json_string(w, TOOL_INFO_URI)?;
    w.write_all(b",\"rules\":[")?;
    for (idx, rule) in RULES.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        w.write_all(b"{\"id\":")?;
        write_json_string(w, rule.id)?;
        w.write_all(b",\"name\":")?;
        write_json_string(w, rule.name)?;
        w.write_all(b",\"shortDescription\":{\"text\":")?;
        write_json_string(w, rule.short_desc)?;
        w.write_all(b"},\"defaultConfiguration\":{\"level\":")?;
        write_json_string(w, rule.level)?;
        w.write_all(b"}}")?;
    }
    w.write_all(b"]}},\"results\":[")?;
    for (idx, f) in findings.iter().enumerate() {
        if idx > 0 {
            w.write_all(b",")?;
        }
        w.write_all(b"{\"ruleId\":")?;
        write_json_string(w, f.rule_id)?;
        w.write_all(b",\"level\":")?;
        write_json_string(w, f.level)?;
        w.write_all(b",\"message\":{\"text\":")?;
        write_json_string(w, &f.message)?;
        w.write_all(b"},\"locations\":[{\"logicalLocations\":[{\"fullyQualifiedName\":")?;
        write_json_string(w, &f.logical_fqn)?;
        w.write_all(b"}]}],\"properties\":{")?;
        for (pidx, (k, v)) in f.properties.iter().enumerate() {
            if pidx > 0 {
                w.write_all(b",")?;
            }
            write_json_string(w, k)?;
            w.write_all(b":")?;
            match v {
                PropVal::UInt(u) => write!(w, "{u}")?,
                PropVal::Float(x) => write_json_f64(w, *x)?,
                PropVal::Str(s) => write_json_string(w, s)?,
                PropVal::Bool(b) => write!(w, "{b}")?,
            }
        }
        w.write_all(b"}}")?;
    }
    w.write_all(b"]}]}\n")?;
    Ok(())
}

fn collect_rope_findings(mode: &str, rope: &RopeReport, out: &mut Vec<SarifFinding>) {
    for m in &rope.methods {
        let name = m.method.as_str();
        let ood_n = m.summary.ood_phase_extrapolated_pairs.len();
        if ood_n > 0 {
            out.push(SarifFinding {
                rule_id: "RSP001",
                level: "error",
                message: format!(
                    "Schedule `{name}` has {ood_n} OOD phase-extrapolated pair(s) (max excursion ratio {:.6}).",
                    m.summary.max_ood_phase_excursion_ratio
                ),
                logical_fqn: format!("rope-sink-probe::{mode}::{name}::ood_phase_extrapolated"),
                properties: vec![
                    ("method", PropVal::Str(name.to_string())),
                    ("ood_pair_count", PropVal::UInt(ood_n as u64)),
                    (
                        "max_ood_phase_excursion_ratio",
                        PropVal::Float(m.summary.max_ood_phase_excursion_ratio),
                    ),
                ],
            });
        }
        let col_n = m.summary.compression_induced_collapse_pairs.len();
        if col_n > 0 {
            out.push(SarifFinding {
                rule_id: "RSP002",
                level: "warning",
                message: format!(
                    "Schedule `{name}` has {col_n} compression-induced phase collapse pair(s) (min delta_phi {:.6e}).",
                    m.summary.min_delta_phi
                ),
                logical_fqn: format!(
                    "rope-sink-probe::{mode}::{name}::compression_induced_collapse"
                ),
                properties: vec![
                    ("method", PropVal::Str(name.to_string())),
                    ("collapse_pair_count", PropVal::UInt(col_n as u64)),
                    ("min_delta_phi", PropVal::Float(m.summary.min_delta_phi)),
                ],
            });
        }
        let nyq_n = m.summary.nyquist_aliased_pairs.len();
        if nyq_n > 0 {
            out.push(SarifFinding {
                rule_id: "RSP003",
                level: "error",
                message: format!(
                    "Schedule `{name}` has {nyq_n} Nyquist-aliased pair(s) (max delta_phi {:.6}).",
                    m.summary.max_delta_phi
                ),
                logical_fqn: format!("rope-sink-probe::{mode}::{name}::nyquist_aliased"),
                properties: vec![
                    ("method", PropVal::Str(name.to_string())),
                    ("nyquist_pair_count", PropVal::UInt(nyq_n as u64)),
                    ("max_delta_phi", PropVal::Float(m.summary.max_delta_phi)),
                ],
            });
        }
    }
}

fn collect_sink_findings(mode: &str, rows: &[SinkRowReport], out: &mut Vec<SarifFinding>) {
    for r in rows {
        if r.top1_sink_flag {
            out.push(SarifFinding {
                rule_id: "RSP004",
                level: "warning",
                message: format!(
                    "Attention row `{}` exhibits sink concentration (top1_mass={:.6}, normalized_entropy={:.6}).",
                    r.row_id, r.top1_mass, r.normalized_entropy
                ),
                logical_fqn: format!("rope-sink-probe::{mode}::sink::{}", r.row_id),
                properties: vec![
                    ("row_id", PropVal::Str(r.row_id.clone())),
                    ("top1_index", PropVal::UInt(r.top1_index as u64)),
                    ("top1_mass", PropVal::Float(r.top1_mass)),
                    ("pos0_mass", PropVal::Float(r.pos0_mass)),
                    ("normalized_entropy", PropVal::Float(r.normalized_entropy)),
                    ("pos0_sink_flag", PropVal::Bool(r.pos0_sink_flag)),
                ],
            });
        }
    }
}

pub fn write_rope_sarif<W: io::Write>(
    w: &mut W,
    mode: &str,
    rope: &RopeReport,
    rows: &[SinkRowReport],
) -> Result<(), EmitError> {
    let mut findings = Vec::new();
    collect_rope_findings(mode, rope, &mut findings);
    collect_sink_findings(mode, rows, &mut findings);
    write_sarif_envelope(w, &findings)
}

pub fn write_sink_sarif<W: io::Write>(w: &mut W, rows: &[SinkRowReport]) -> Result<(), EmitError> {
    let mut findings = Vec::new();
    collect_sink_findings("sink", rows, &mut findings);
    write_sarif_envelope(w, &findings)
}

pub fn write_spectral_sarif<W: io::Write>(
    w: &mut W,
    report: &SpectralReport,
) -> Result<(), EmitError> {
    let mut findings = Vec::new();
    collect_rope_findings("spectral", &report.rope, &mut findings);
    // Standard sink anomaly for spectral uses baseline rows' top1_sink_flag only.
    collect_sink_findings("spectral", &report.baseline_sink_rows, &mut findings);

    for m in &report.methods {
        let name = m.method.as_str();
        if m.collision_lag_count > 0 {
            out_push_collision(
                &mut findings,
                name,
                m.collision_lag_count,
                m.peak_sidelobe_abs,
                m.effective_mainlobe_radius,
            );
        }
        for cr in &m.coupled_sink_rows {
            if cr.sink_induced_flag {
                findings.push(SarifFinding {
                    rule_id: "RSP004",
                    level: "warning",
                    message: format!(
                        "Schedule `{name}` induced a position-0 attention sink on row `{}` (coupled_pos0_mass={:.6}).",
                        cr.row_id, cr.coupled_pos0_mass
                    ),
                    logical_fqn: format!(
                        "rope-sink-probe::spectral::{name}::coupled_sink::{}",
                        cr.row_id
                    ),
                    properties: vec![
                        ("method", PropVal::Str(name.to_string())),
                        ("row_id", PropVal::Str(cr.row_id.clone())),
                        ("query_position", PropVal::UInt(cr.query_position)),
                        ("baseline_pos0_mass", PropVal::Float(cr.baseline_pos0_mass)),
                        ("coupled_pos0_mass", PropVal::Float(cr.coupled_pos0_mass)),
                        ("sink_induced_flag", PropVal::Bool(cr.sink_induced_flag)),
                    ],
                });
            }
        }
    }

    write_sarif_envelope(w, &findings)
}

fn out_push_collision(
    out: &mut Vec<SarifFinding>,
    method: &str,
    collision_lag_count: usize,
    peak_sidelobe_abs: f64,
    effective_mainlobe_radius: u64,
) {
    out.push(SarifFinding {
        rule_id: "RSP005",
        level: "warning",
        message: format!(
            "Schedule `{method}` reported {collision_lag_count} positional collision lag(s) beyond main-lobe cutoff {effective_mainlobe_radius} (peak sidelobe {:.6}).",
            peak_sidelobe_abs
        ),
        logical_fqn: format!("rope-sink-probe::spectral::{method}::positional_collision"),
        properties: vec![
            ("method", PropVal::Str(method.to_string())),
            ("collision_lag_count", PropVal::UInt(collision_lag_count as u64)),
            ("peak_sidelobe_abs", PropVal::Float(peak_sidelobe_abs)),
            (
                "effective_mainlobe_radius",
                PropVal::UInt(effective_mainlobe_radius),
            ),
        ],
    });
}

pub fn write_sweep_sarif<W: io::Write>(w: &mut W, report: &SweepReport) -> Result<(), EmitError> {
    let mut findings = Vec::new();
    for &le in &report.summary.uncovered_l_ext_values {
        findings.push(SarifFinding {
            rule_id: "RSP006",
            level: "error",
            message: format!(
                "Target context length l_ext={le} has zero policy-compliant schedules in sweep grid."
            ),
            logical_fqn: format!("rope-sink-probe::sweep::l_ext::{le}"),
            properties: vec![
                ("l_ext", PropVal::UInt(le)),
                (
                    "attention_topology",
                    PropVal::Str(report.attention_topology.as_str().to_string()),
                ),
                (
                    "passing_cells",
                    PropVal::UInt(report.summary.passing_cells as u64),
                ),
                (
                    "total_cells",
                    PropVal::UInt(report.summary.total_cells as u64),
                ),
            ],
        });
    }
    write_sarif_envelope(w, &findings)
}
