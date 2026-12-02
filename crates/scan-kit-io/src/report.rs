//! Patient QA report: a small document model and its PDF backend.
//!
//! The model is what `scan_kit.qa.report.write_report` rendered as HTML —
//! heading, paragraphs, tables, key-value pairs, a figure and a provenance
//! block — laid out here as pages instead. Callers assemble a [`Report`];
//! [`write_pdf`] and [`dvh_csv`] are the outputs.

use std::path::{Path, PathBuf};

use krilla::color::rgb;
use krilla::geom::{PathBuilder, Point, Size, Transform};
use krilla::image::Image;
use krilla::num::NormalizedF32;
use krilla::page::PageSettings;
use krilla::paint::{Fill, FillRule, Stroke};
use krilla::text::{Font, TextDirection};
use krilla::Document;
use serde_json::Value;

pub const DISCLAIMER: &str = "scan-kit research dose, not for clinical use";

const FONT: &[u8] = include_bytes!("../../scan-kit-plot/assets/SourceSans3-Regular.ttf");
const PAGE_W: f32 = 595.0; // A4, points
const PAGE_H: f32 = 842.0;
const MARGIN: f32 = 46.0;
const ROW_H: f32 = 14.0;
const TEXT_W: f32 = PAGE_W - 2.0 * MARGIN;

/// One block of report content, top to bottom.
pub enum Section {
    Heading(String),
    Paragraph(String),
    Table {
        head: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    KeyValues(Vec<(String, String)>),
    /// Raw RGBA pixels (a plot frame); scaled to the text width.
    Figure {
        rgba: Vec<u8>,
        width: u32,
        height: u32,
    },
}

pub struct Report {
    pub title: String,
    pub disclaimer: String,
    pub sections: Vec<Section>,
    pub provenance: Value,
}

/// One structure's cumulative DVH for the CSV sidecar `write_report` wrote.
pub struct DvhCurve {
    pub name: String,
    pub edges: Vec<f32>,
    pub cumulative: Vec<f32>,
}

/// `%.6g`, the format the Python sidecar used.
pub fn sig6(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    // `{:.5e}` of a non-finite value has no exponent, so splitting on `e` would panic.
    if !value.is_finite() {
        return value.to_string();
    }
    // %g picks the notation from the exponent AFTER rounding — 999999.5
    // rounds to 1e6, so the pre-round log10 can pick the wrong branch.
    let text = format!("{value:.5e}");
    let (mantissa, exp_text) = text.split_once('e').unwrap();
    let exponent: i32 = exp_text.parse().unwrap_or(0);
    // printf %g prints scientific outside [1e-4, 1e6).
    if !(-4..6).contains(&exponent) {
        // Python %g exponents are signed and at least two digits (e+06/e-05).
        return format!(
            "{}e{}{:02}",
            mantissa.trim_end_matches('0').trim_end_matches('.'),
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    let decimals = (5 - exponent).max(0) as usize;
    let mut text = format!("{value:.decimals$}");
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    text
}

/// `name_dvh.csv`: dose in Gy(RBE), one volume-% column per structure.
pub fn dvh_csv(curves: &[DvhCurve], effective: bool) -> Result<String, String> {
    let Some(first) = curves.first() else {
        return Ok(String::new());
    };
    // Every curve's cumulative[i] is read against first.edges[i] - curves
    // with different bins would report volumes against the wrong dose.
    if curves
        .iter()
        .any(|curve| curve.edges != first.edges || curve.cumulative.len() > curve.edges.len())
    {
        return Err("dvh curves do not share the same dose bins".into());
    }
    // Row i is indexed positionally against first.edges; shorter curves fill
    // the remaining cells empty rather than fabricating zeros.
    let mut out = String::from(if effective { "dose_gy_rbe" } else { "dose_gy" });
    for curve in curves {
        out.push(',');
        // A stray quote would open a quoted field on re-parse and swallow the
        // rest of the header line.
        let mut name = curve.name.replace([',', '\n', '\r', '"'], " ");
        // A leading formula char would evaluate when the CSV lands in a
        // spreadsheet — the ' prefix keeps the name legible and inert.
        // A leading tab/space lets `=…` still evaluate in a spreadsheet —
        // check the first non-whitespace char, not just the literal first.
        if name
            .trim_start()
            .chars()
            .next()
            .is_some_and(|c| matches!(c, '=' | '+' | '-' | '@'))
        {
            name.insert(0, '\'');
        }
        out.push_str(&name);
        out.push_str(" volume %");
    }
    out.push('\n');
    for (row, edge) in first.edges.iter().enumerate() {
        out.push_str(&sig6(*edge as f64));
        for curve in curves {
            // A shorter curve has no bin here — emit an empty cell, never
            // a fabricated 0%.
            out.push(',');
            if let Some(volume) = curve.cumulative.get(row).copied() {
                out.push_str(&sig6(100.0 * volume as f64));
            }
        }
        out.push('\n');
    }
    Ok(out)
}

fn text_width(text: &str, size: f32) -> f32 {
    static METRIC: std::sync::OnceLock<fontdue::Font> = std::sync::OnceLock::new();
    let font = METRIC.get_or_init(|| {
        fontdue::Font::from_bytes(FONT, fontdue::FontSettings::default()).expect("report font")
    });
    text.chars()
        .map(|c| font.metrics(c, size).advance_width)
        .sum()
}

/// Wrap `text` to the column width at `size`; one line stays one line.
fn wrap(text: &str, size: f32, width: f32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    // Split over-long tokens by characters first - provenance text (UIDs,
    // digests, paths) has no spaces to wrap on and would run off the page.
    // bool: piece continues the previous one (char-split token) — it must
    // re-join without the space a real word break inserts.
    let mut pieces: Vec<(String, bool)> = Vec::new();
    for word in text.split(' ') {
        if text_width(word, size) <= width {
            pieces.push((word.to_owned(), false));
            continue;
        }
        let mut chunk = String::new();
        let mut continued = false;
        for c in word.chars() {
            let mut trial = chunk.clone();
            trial.push(c);
            if !chunk.is_empty() && text_width(&trial, size) > width {
                pieces.push((std::mem::take(&mut chunk), continued));
                continued = true;
            }
            chunk.push(c);
        }
        if !chunk.is_empty() {
            pieces.push((chunk, continued));
        }
    }
    for (word, continued) in &pieces {
        let candidate = if line.is_empty() {
            word.clone()
        } else if *continued {
            format!("{line}{word}")
        } else {
            format!("{line} {word}")
        };
        if !line.is_empty() && text_width(&candidate, size) > width {
            lines.push(std::mem::take(&mut line));
            line = word.clone();
        } else {
            line = candidate;
        }
    }
    if !line.is_empty() {
        lines.push(line);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[derive(Clone, Copy)]
enum Ink {
    Body,
    Faint,
    Warn,
}

/// A laid-out draw op; `y` grows downward from the page top.
enum Op {
    Text {
        x: f32,
        y: f32,
        size: f32,
        ink: Ink,
        text: String,
    },
    Rule {
        y: f32,
    },
    Image {
        y: f32,
        h: f32,
        rgba: Vec<u8>,
        width: u32,
        height: u32,
    },
}

impl Op {
    fn bottom(&self) -> f32 {
        match *self {
            Op::Text { y, size, .. } => y + size * 0.3,
            Op::Rule { y } => y + 1.0,
            Op::Image { y, h, .. } => y + h,
        }
    }
}

/// Lay `report` out into ops and split them into pages.
fn lay_out(report: &Report) -> Result<Vec<Vec<Op>>, String> {
    fn text(ops: &mut Vec<Op>, x: f32, baseline: f32, size: f32, ink: Ink, text: &str) {
        ops.push(Op::Text {
            x,
            y: baseline,
            size,
            ink,
            text: text.to_owned(),
        });
    }
    let mut ops = Vec::new();
    let mut y = MARGIN;

    text(&mut ops, MARGIN, y + 16.0, 20.0, Ink::Body, &report.title);
    y += 30.0;
    text(
        &mut ops,
        MARGIN,
        y + 9.0,
        10.0,
        Ink::Warn,
        &report.disclaimer,
    );
    y += 20.0;

    for section in &report.sections {
        match section {
            Section::Heading(heading) => {
                y += 10.0;
                text(&mut ops, MARGIN, y + 11.0, 14.0, Ink::Body, heading);
                y += 20.0;
            }
            Section::Paragraph(body) => {
                for line in wrap(body, 10.0, TEXT_W) {
                    text(&mut ops, MARGIN, y + 9.0, 10.0, Ink::Body, &line);
                    y += 14.0;
                }
                y += 4.0;
            }
            Section::KeyValues(pairs) => {
                let key_w = pairs
                    .iter()
                    .map(|(key, _)| text_width(&format!("{key} "), 10.0))
                    .fold(0.0f32, f32::max)
                    .min(200.0);
                for (key, value) in pairs {
                    let row_y = y;
                    let key_lines = wrap(key, 10.0, key_w);
                    for (i, line) in key_lines.iter().enumerate() {
                        text(
                            &mut ops,
                            MARGIN,
                            row_y + 9.0 + i as f32 * 14.0,
                            10.0,
                            Ink::Faint,
                            line,
                        );
                    }
                    let value_lines = wrap(value, 10.0, TEXT_W - key_w - 8.0);
                    for (i, line) in value_lines.iter().enumerate() {
                        text(
                            &mut ops,
                            MARGIN + key_w + 8.0,
                            row_y + 9.0 + i as f32 * 14.0,
                            10.0,
                            Ink::Body,
                            line,
                        );
                    }
                    y += 14.0 * key_lines.len().max(value_lines.len()).max(1) as f32;
                }
                y += 4.0;
            }
            Section::Table { head, rows } => {
                let cols = head.len();
                let mut natural = vec![30.0f32; cols];
                for (col, label) in head.iter().enumerate() {
                    natural[col] = natural[col].max(text_width(label, 9.0) + 10.0);
                }
                for row in rows {
                    for (col, cell) in row.iter().enumerate() {
                        if col < cols {
                            natural[col] = natural[col].max(text_width(cell, 9.0) + 10.0);
                        }
                    }
                }
                let sum: f32 = natural.iter().sum();
                let widths: Vec<f32> = natural.iter().map(|w| w * TEXT_W / sum).collect();
                let mut x = MARGIN;
                let mut head_height = ROW_H;
                for (col, label) in head.iter().enumerate() {
                    let label_lines = wrap(label, 9.0, (widths[col] - 8.0).max(20.0));
                    head_height = head_height.max(ROW_H * label_lines.len() as f32);
                    for (line_no, line) in label_lines.iter().enumerate() {
                        text(
                            &mut ops,
                            x + 4.0,
                            y + 10.0 + line_no as f32 * ROW_H,
                            9.0,
                            Ink::Faint,
                            line,
                        );
                    }
                    x += widths[col];
                }
                y += head_height;
                ops.push(Op::Rule { y });
                for row in rows {
                    let mut x = MARGIN;
                    let mut height = ROW_H;
                    for (col, cell) in row.iter().enumerate() {
                        if col >= cols {
                            break;
                        }
                        let cell_lines = wrap(cell, 9.0, (widths[col] - 8.0).max(20.0));
                        height = height.max(ROW_H * cell_lines.len() as f32);
                        for (line_no, line) in cell_lines.iter().enumerate() {
                            text(
                                &mut ops,
                                x + 4.0,
                                y + 10.0 + line_no as f32 * ROW_H,
                                9.0,
                                Ink::Body,
                                line,
                            );
                        }
                        x += widths[col];
                    }
                    y += height;
                }
                ops.push(Op::Rule { y });
                y += 8.0;
            }
            Section::Figure {
                rgba,
                width,
                height,
            } => {
                let expected = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|pixels| pixels.checked_mul(4));
                if *width == 0 || *height == 0 || expected != Some(rgba.len()) {
                    return Err("a report figure has invalid dimensions".into());
                }
                let scale = TEXT_W / *width as f32;
                let h = *height as f32 * scale;
                ops.push(Op::Image {
                    y,
                    h,
                    rgba: rgba.clone(),
                    width: *width,
                    height: *height,
                });
                y += h + 8.0;
            }
        }
    }

    // Provenance is one preformatted block at the end.
    y += 10.0;
    text(&mut ops, MARGIN, y + 11.0, 14.0, Ink::Body, "Provenance");
    y += 20.0;
    let dump = serde_json::to_string_pretty(&report.provenance).unwrap_or_default();
    for line in dump.lines() {
        for piece in wrap(line, 7.5, TEXT_W) {
            text(&mut ops, MARGIN, y + 7.0, 7.5, Ink::Faint, &piece);
            y += 11.0;
        }
    }

    // Greedy pagination: an op moves to the next page when it no longer fits,
    // then every op's y becomes page-local.
    let mut pages: Vec<Vec<Op>> = vec![Vec::new()];
    let mut offset = 0.0f32;
    for op in ops {
        if !pages.last().unwrap().is_empty() && op.bottom() - offset > PAGE_H - MARGIN {
            offset += PAGE_H - 2.0 * MARGIN;
            pages.push(Vec::new());
        }
        // A figure taller than an empty page used to draw mostly off-page
        // and still report success.
        if op.bottom() - offset > PAGE_H - MARGIN {
            return Err("a figure does not fit on a page".into());
        }
        pages.last_mut().unwrap().push(op);
    }
    let mut cursor = 0.0f32;
    for ops in pages.iter_mut() {
        for op in ops.iter_mut() {
            match op {
                Op::Text { y, .. } | Op::Rule { y } | Op::Image { y, .. } => *y -= cursor,
            }
        }
        cursor += PAGE_H - 2.0 * MARGIN;
    }
    Ok(pages)
}

fn fill(ink: Ink) -> Fill {
    let (r, g, b) = match ink {
        Ink::Body => (30, 30, 30),
        Ink::Faint => (110, 110, 110),
        Ink::Warn => (160, 32, 32),
    };
    Fill {
        paint: rgb::Color::new(r, g, b).into(),
        opacity: NormalizedF32::ONE,
        rule: FillRule::NonZero,
    }
}

/// Write `report` to `dest` as PDF; the provenance JSON is the last block.
pub fn write_pdf(report: &Report, dest: &Path) -> Result<PathBuf, String> {
    let font = Font::new(FONT.to_vec().into(), 0).ok_or("the report font did not load")?;
    let settings = PageSettings::from_wh(PAGE_W, PAGE_H).unwrap();
    let mut doc = Document::new();
    for ops in lay_out(report)? {
        let mut page = doc.start_page_with(settings.clone());
        {
            let mut surface = page.surface();
            for op in ops {
                match op {
                    Op::Text {
                        x,
                        y,
                        size,
                        ink,
                        text,
                    } => {
                        surface.set_fill(Some(fill(ink)));
                        surface.draw_text(
                            Point::from_xy(x, y),
                            font.clone(),
                            size,
                            &text,
                            false,
                            TextDirection::Auto,
                        );
                    }
                    Op::Rule { y } => {
                        surface.set_stroke(Some(Stroke {
                            paint: rgb::Color::new(160, 160, 160).into(),
                            opacity: NormalizedF32::ONE,
                            width: 0.5,
                            ..Default::default()
                        }));
                        let mut path = PathBuilder::new();
                        path.move_to(MARGIN, y);
                        path.line_to(PAGE_W - MARGIN, y);
                        surface.draw_path(&path.finish().unwrap());
                        surface.set_stroke(None);
                    }
                    Op::Image {
                        y,
                        h,
                        rgba,
                        width,
                        height,
                    } => {
                        let image = Image::from_rgba8(rgba, width, height);
                        surface.push_transform(&Transform::from_translate(MARGIN, y));
                        surface.draw_image(image, Size::from_wh(TEXT_W, h).unwrap());
                        surface.pop();
                    }
                }
            }
            surface.finish();
        }
        page.finish();
    }
    let pdf = doc.finish().map_err(|err| format!("pdf: {err:?}"))?;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|err| format!("{}: {err}", parent.display()))?;
    }
    scan_kit_core::atomic_write(dest, &pdf)?;
    Ok(dest.to_path_buf())
}

/// The figure's rendered frame plus the caption naming each curve.
pub struct Figure {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// e.g. "PTV (blue), Cord (orange)" — the plot has no legend, so the
    /// caption is how a reader maps a curve to its structure.
    pub caption: String,
}

/// Assemble the patient QA document `scan_kit.qa.report.write_report` built:
/// figure, delivery, gamma, goals, dose statistics. Returns the report and the
/// DVH curves its CSV sidecar writes.
pub fn patient_report(
    title: &str,
    metrics: &crate::patient_view::PatientMetrics,
    rbe_label: &str,
    effective: bool,
    figure: Option<Figure>,
    provenance: Value,
) -> (Report, Vec<DvhCurve>) {
    let mut sections = Vec::new();
    if let Some(figure) = figure {
        sections.push(Section::Figure {
            rgba: figure.rgba,
            width: figure.width,
            height: figure.height,
        });
        if !figure.caption.is_empty() {
            sections.push(Section::Paragraph(figure.caption));
        }
    }
    if !metrics.dropped.is_empty() {
        sections.push(Section::Paragraph(format!(
            "Sessions with no usable plan match — excluded from the metrics: {}",
            metrics.dropped.join(", ")
        )));
    }
    if !metrics.matches.is_empty() {
        sections.push(Section::Heading("Delivery".into()));
        sections.push(Section::Table {
            head: [
                "Beam",
                "Planned MU",
                "Delivered MU",
                "Ratio",
                "Unmatched spots",
                "Worst energy err (MeV)",
                "Position RMS (mm)",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
            rows: metrics
                .matches
                .iter()
                .map(|(_, m)| {
                    vec![
                        (m.beam + 1).to_string(),
                        format!("{:.2}", m.planned_mu),
                        format!("{:.2}", m.delivered_mu),
                        if m.planned_mu > 0.0 {
                            format!("{:.4}", m.delivered_mu / m.planned_mu)
                        } else {
                            String::new()
                        },
                        m.unmatched.to_string(),
                        if m.energy_error.is_finite() {
                            format!("{:.2}", m.energy_error)
                        } else {
                            String::new()
                        },
                        if m.position_rms.is_finite() {
                            format!("{:.2}", m.position_rms)
                        } else {
                            String::new()
                        },
                    ]
                })
                .collect(),
        });
    }
    if let Some(gamma) = &metrics.gamma {
        sections.push(Section::Heading("Gamma vs TPS".into()));
        let outcome = if gamma.rate.is_finite() {
            format!("{:.2} % of {} voxels pass", gamma.rate, gamma.scored)
        } else {
            // scored == 0 — the comparison never ran; "0% fail" would be a
            // verdict on an unevaluated dose pair.
            "no voxels scored above the cutoff".to_owned()
        };
        sections.push(Section::Paragraph(format!(
            "{} % / {} mm, {} % cutoff: {outcome}",
            sig6(f64::from(gamma.dose_pct)),
            sig6(f64::from(gamma.dta_mm)),
            sig6(f64::from(gamma.cutoff_pct)),
        )));
    }
    let goal_rows: Vec<Vec<String>> = metrics
        .structures
        .iter()
        .flat_map(|structure| {
            structure.goals.iter().map(|(goal, check)| {
                let text = if goal.value.is_finite() {
                    format!(
                        "{}: {} {} {} {}",
                        goal.roi,
                        goal.metric_text,
                        goal.op,
                        sig6(f64::from(goal.value)),
                        goal.unit
                    )
                } else {
                    // A goal the grammar rejected carries NaN — render the
                    // raw line, not a leaked "NaN" literal.
                    format!("{}: {}", goal.roi, goal.metric_text)
                };
                match check {
                    Ok((measured, pass)) => vec![
                        text,
                        format!("{measured:.2} {}", goal.unit),
                        if *pass { "pass".into() } else { "FAIL".into() },
                    ],
                    Err(err) => vec![text, String::new(), format!("fail {err}")],
                }
            })
        })
        .collect();
    if !goal_rows.is_empty() {
        sections.push(Section::Heading("Clinical goals".into()));
        sections.push(Section::Table {
            head: ["Goal", "Value", "Result"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            rows: goal_rows,
        });
    }
    let curves: Vec<DvhCurve> = metrics
        .structures
        .iter()
        .map(|structure| DvhCurve {
            name: structure.name.clone(),
            edges: structure.dvh.edges.clone(),
            cumulative: structure.dvh.cumulative(),
        })
        .collect();
    if !curves.is_empty() {
        sections.push(Section::Heading(if effective {
            format!("Dose statistics (Gy(RBE), {rbe_label})")
        } else {
            "Dose statistics (Gy, physical — LET scoring unavailable)".to_owned()
        }));
        sections.push(dose_stats(
            &metrics
                .structures
                .iter()
                .map(|structure| DoseStat {
                    name: structure.name.clone(),
                    volume_cc: f64::from(structure.dvh.volume_cc()),
                    mean: f64::from(structure.dvh.mean()),
                    d98: f64::from(structure.dvh.dose_at(0.98)),
                    d95: f64::from(structure.dvh.dose_at(0.95)),
                    d50: f64::from(structure.dvh.dose_at(0.5)),
                    d2: f64::from(structure.dvh.dose_at(0.02)),
                    max: f64::from(structure.dvh.dose_at(0.0)),
                    let_stats: structure.let_stats,
                })
                .collect::<Vec<_>>(),
        ));
    }
    (
        Report {
            title: title.to_string(),
            disclaimer: DISCLAIMER.to_string(),
            sections,
            provenance,
        },
        curves,
    )
}

/// A structure's dose metrics for the dose-statistics table.
pub struct DoseStat {
    pub name: String,
    pub volume_cc: f64,
    pub mean: f64,
    pub d98: f64,
    pub d95: f64,
    pub d50: f64,
    pub d2: f64,
    pub max: f64,
    pub let_stats: Option<(f64, f64)>,
}

/// The patient QA report's dose table as `DoseStat` rows, `write_report`'s
/// "Dose statistics" block.
pub fn dose_stats(stats: &[DoseStat]) -> Section {
    let let_any = stats.iter().any(|stat| stat.let_stats.is_some());
    let mut head: Vec<String> = [
        "Structure",
        "Volume (cc)",
        "Dmean",
        "D98%",
        "D95%",
        "D50%",
        "D2%",
        "Dmax",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    if let_any {
        head.push("LETd (keV/µm)".into());
        head.push("RBE".into());
    }
    let rows = stats
        .iter()
        .map(|stat| {
            let mut row = vec![
                stat.name.clone(),
                format!("{:.1}", stat.volume_cc),
                format!("{:.3}", stat.mean),
                format!("{:.3}", stat.d98),
                format!("{:.3}", stat.d95),
                format!("{:.3}", stat.d50),
                format!("{:.3}", stat.d2),
                format!("{:.3}", stat.max),
            ];
            if let_any {
                match stat.let_stats {
                    Some((letd, rbe)) => {
                        row.push(format!("{letd:.2}"));
                        row.push(format!("{rbe:.3}"));
                    }
                    None => {
                        row.push(String::new());
                        row.push(String::new());
                    }
                }
            }
            row
        })
        .collect();
    Section::Table { head, rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    // [req:SK-SFTW-011] [req:SK-SFTW-029]
    #[test]
    fn a_report_writes_a_readable_pdf_and_dvh_csv() {
        let dir = std::env::temp_dir().join(format!("scan-kit-report-{}", std::process::id()));
        let dest = dir.join("qa.pdf");
        let report = Report {
            title: "Patient QA".into(),
            disclaimer: DISCLAIMER.into(),
            sections: vec![
                Section::Heading("Delivery".into()),
                Section::Table {
                    head: vec!["Beam".into(), "MU".into()],
                    rows: vec![vec!["1".into(), "10.5".into()]],
                },
                Section::Figure {
                    rgba: vec![255u8; 64 * 64 * 4],
                    width: 64,
                    height: 64,
                },
                Section::KeyValues(vec![("Gamma".into(), "99.2% pass".into())]),
            ],
            provenance: serde_json::json!({"engine": "test", "histories": 1000}),
        };
        let out = write_pdf(&report, &dest).unwrap();
        let bytes = std::fs::read(&out).unwrap();
        assert!(bytes.starts_with(b"%PDF"));
        assert!(bytes.len() > 2000);
        let csv = dvh_csv(
            &[
                DvhCurve {
                    name: "PTV".into(),
                    edges: vec![0.0, 1.0, 2.0],
                    cumulative: vec![1.0, 0.5, 0.0],
                },
                DvhCurve {
                    name: "a, b".into(),
                    edges: vec![0.0, 1.0, 2.0],
                    cumulative: vec![1.0, 1.0, 0.25],
                },
            ],
            true,
        )
        .unwrap();
        assert!(csv.starts_with("dose_gy_rbe,PTV volume %,a  b volume %"));
        assert!(csv.contains("\n2,0,25\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // [req:SK-SFTW-011] [req:SK-SFTW-029]
    #[test]
    fn patient_metrics_become_the_report_sections() {
        let dose = vec![2.0f32; 8];
        let dvh = crate::patient_view::Dvh::of(&dose, &[true; 8], 0.125);
        let goal = crate::patient_view::Goal::parse("PTV: Dmean >= 1.9 Gy").unwrap();
        let metrics = crate::patient_view::PatientMetrics {
            matches: Vec::new(),
            dropped: Vec::new(),
            structures: vec![crate::patient_view::StructureMetric {
                id: 0,
                name: "PTV".into(),
                mask: vec![true; 8],
                lo: [0, 0, 0],
                hi: [8, 1, 1],
                dvh,
                goals: vec![(goal, Ok((2.0, true)))],
                let_stats: Some((4.2, 1.14)),
            }],
            gamma: Some(crate::patient_view::GammaMetric {
                display: scan_kit_core::Volume {
                    origin: [0.0; 3],
                    shape: [1, 1, 1],
                    spacing: [1.0; 3],
                    values: vec![0.5],
                },
                rate: 98.5,
                passed: 985,
                scored: 1000,
                dose_pct: 3.0,
                dta_mm: 3.0,
                cutoff_pct: 10.0,
            }),
        };
        let (report, curves) = patient_report(
            "Patient QA",
            &metrics,
            "McNamara 2015",
            true,
            None,
            serde_json::json!({"histories": 1000}),
        );
        let heads: Vec<&str> = report
            .sections
            .iter()
            .filter_map(|section| match section {
                Section::Heading(text) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            heads,
            [
                "Gamma vs TPS",
                "Clinical goals",
                "Dose statistics (Gy(RBE), McNamara 2015)"
            ]
        );
        let goals = report
            .sections
            .iter()
            .find_map(|section| match section {
                Section::Table { head, rows } if head[0] == "Goal" => Some(rows),
                _ => None,
            })
            .unwrap();
        assert_eq!(goals[0][0], "PTV: Dmean >= 1.9 Gy");
        assert_eq!(goals[0][2], "pass");
        assert_eq!(curves.len(), 1);
        assert_eq!(curves[0].name, "PTV");
    }

    #[test]
    fn wrapping_respects_the_column_width() {
        let long = "word ".repeat(200);
        let lines = wrap(&long, 10.0, 100.0);
        assert!(lines.len() > 4);
        assert!(lines.iter().all(|line| text_width(line, 10.0) <= 100.0));
    }

    #[test]
    fn sig6_matches_six_significant_digits() {
        assert_eq!(sig6(0.0), "0");
        assert_eq!(sig6(2.0), "2");
        assert_eq!(sig6(1.99975), "1.99975");
        assert_eq!(sig6(12.345678), "12.3457");
        assert_eq!(sig6(1234567.0), "1.23457e+06");
        assert_eq!(sig6(0.00123), "0.00123");
        assert_eq!(sig6(f64::NAN), "NaN");
        assert_eq!(sig6(f64::INFINITY), "inf");
        assert_eq!(sig6(f64::NEG_INFINITY), "-inf");
    }

    #[test]
    fn a_structure_name_cannot_break_the_csv_header() {
        let curves = vec![DvhCurve {
            name: "PTV\nCord".to_owned(),
            edges: vec![0.0],
            cumulative: vec![100.0],
        }];
        let csv = dvh_csv(&curves, true).unwrap();
        // An interior newline would add a bogus column row.
        assert_eq!(csv.lines().count(), 2, "{csv}");
        assert!(csv.starts_with("dose_gy_rbe,PTV Cord volume %"));
    }

    #[test]
    fn sig6_matches_the_python_g_format_exponent() {
        // Python %.6g exponents are signed and at least two digits.
        assert_eq!(sig6(1234567.0), "1.23457e+06");
        assert_eq!(sig6(1e-5), "1e-05");
        assert_eq!(sig6(0.5), "0.5");
        // Rounding can move the exponent across the notation boundary.
        assert_eq!(sig6(999999.5), "1e+06");
        assert_eq!(sig6(9.999999e-5), "0.0001");
    }

    // [req:SK-SFTW-012]
    #[test]
    fn a_short_curve_gets_empty_cells_not_fabricated_zero() {
        let curves = vec![
            DvhCurve {
                name: "PTV".into(),
                edges: vec![0.0, 1.0, 2.0],
                cumulative: vec![1.0, 0.5, 0.0],
            },
            DvhCurve {
                name: "short".into(),
                edges: vec![0.0, 1.0, 2.0],
                cumulative: vec![1.0],
            },
        ];
        let csv = dvh_csv(&curves, true).unwrap();
        // Rows past the short curve's bins stay empty — a fabricated "0"
        // would report the structure as fully missed at every dose.
        assert!(
            csv.contains(
                "
1,50,
"
            ),
            "{csv}"
        );
        assert!(
            csv.contains(
                "
2,0,
"
            ),
            "{csv}"
        );
    }

    #[test]
    fn dvh_csv_keeps_structure_names_inside_the_cell() {
        let curves = vec![DvhCurve {
            name: r#""boost" PTV"#.to_owned(),
            edges: vec![0.0, 1.0],
            cumulative: vec![100.0, 50.0],
        }];
        let csv = dvh_csv(&curves, true).unwrap();
        // A stray quote would open a quoted field on re-parse and swallow the
        // rest of the header line.
        assert_eq!(csv.lines().next().unwrap().split(',').count(), 2, "{csv}");
        assert!(!csv.contains('"'), "{csv}");
    }

    #[test]
    fn a_degenerate_figure_errors_instead_of_panicking() {
        let dir = std::env::temp_dir().join(format!("sk_report_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let report = Report {
            title: "QA".into(),
            disclaimer: String::new(),
            sections: vec![Section::Figure {
                rgba: Vec::new(),
                width: 0,
                height: 0,
            }],
            provenance: serde_json::json!({}),
        };
        assert!(write_pdf(&report, &dir.join("out.pdf")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
