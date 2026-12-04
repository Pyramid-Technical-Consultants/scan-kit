use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use scan_kit_core::{box_stats, cloud_series, linear_fit, scatter_cloud, CloudDraw, Panel, Series};

use crate::histogram::histogram_panel;

use super::*;

pub(super) fn violin_series(
    table: &BTreeMap<String, Vec<f32>>,
    y: &[f32],
    categories: &[f32],
    session: usize,
    color: [f32; 4],
) -> Vec<Series> {
    let _ = session;
    let groups = group_samples(table.get("_bin"), y, categories);
    let shapes: Vec<Vec<(f32, f32)>> = groups
        .iter()
        .map(|samples| kde(samples, VIOLIN_WIDTH * 0.5))
        .collect();
    violin_marks(&shapes, color)
}

struct GrowSlot {
    rows: usize,
    groups: HashMap<u32, Vec<f32>>,
    shape: HashMap<u32, Vec<(f32, f32)>>,
}

struct GrowCache {
    base: String,
    slots: HashMap<String, GrowSlot>,
}

fn grow_cache() -> &'static Mutex<GrowCache> {
    static CACHE: OnceLock<Mutex<GrowCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(GrowCache {
            base: String::new(),
            slots: HashMap::new(),
        })
    })
}

pub(super) fn begin_grown(base: &str) {
    let mut cache = grow_cache().lock().unwrap_or_else(|err| err.into_inner());
    if cache.base != base {
        cache.slots.clear();
        cache.base = base.to_owned();
    }
}

/// Append rows onto the violins from the last picture.
///
/// A quantized axis does not move a sample that was already drawn, so only the
/// bins that received new rows are estimated again.
pub(super) fn grown_violin(
    id: &str,
    bins: &[f32],
    y: &[f32],
    categories: &[f32],
    color: [f32; 4],
) -> Vec<Series> {
    let half = VIOLIN_WIDTH * 0.5;
    let mut cache = grow_cache().lock().unwrap_or_else(|err| err.into_inner());
    let slot = cache
        .slots
        .entry(id.to_owned())
        .or_insert_with(|| GrowSlot {
            rows: 0,
            groups: HashMap::new(),
            shape: HashMap::new(),
        });
    let n = y.len().min(bins.len());
    if slot.rows > n {
        slot.rows = 0;
        slot.groups.clear();
        slot.shape.clear();
    }
    let mut index_of = HashMap::with_capacity(categories.len());
    for (index, category) in categories.iter().enumerate() {
        index_of.insert(category.to_bits(), index);
    }
    let mut dirty = HashSet::new();
    for row in slot.rows..n {
        let bin = bins[row];
        let value = y[row];
        if !bin.is_finite() || !value.is_finite() {
            continue;
        }
        let Some(index) = category_index(&index_of, categories, bin) else {
            continue;
        };
        let bits = categories[index].to_bits();
        slot.groups.entry(bits).or_default().push(value);
        dirty.insert(bits);
    }
    slot.rows = n;
    for bits in dirty {
        if let Some(samples) = slot.groups.get(&bits) {
            let shape = kde(samples, half);
            slot.shape.insert(bits, shape);
        }
    }
    let shapes: Vec<Vec<(f32, f32)>> = categories
        .iter()
        .map(|category| {
            slot.shape
                .get(&category.to_bits())
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    violin_marks(&shapes, color)
}

fn category_index(index_of: &HashMap<u32, usize>, categories: &[f32], bin: f32) -> Option<usize> {
    if let Some(index) = index_of.get(&bin.to_bits()).copied() {
        return Some(index);
    }
    let index = categories.partition_point(|category| *category < bin);
    if index == categories.len() || !same(categories[index], bin) {
        if index > 0 && same(categories[index - 1], bin) {
            return Some(index - 1);
        }
        return None;
    }
    Some(index)
}

fn violin_marks(shapes: &[Vec<(f32, f32)>], color: [f32; 4]) -> Vec<Series> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut outline_x = Vec::new();
    let mut outline_y = Vec::new();
    for (index, shape) in shapes.iter().enumerate() {
        let center = index as f32;
        if shape.len() < 2 {
            if let Some((y, half)) = shape.first() {
                xs.extend([center - half, center + half, center]);
                ys.extend([*y, *y, *y]);
                outline_x.extend([center - half, center + half, f32::NAN]);
                outline_y.extend([*y, *y, f32::NAN]);
            }
            continue;
        }
        for pair in shape.windows(2) {
            let (y0, h0) = pair[0];
            let (y1, h1) = pair[1];
            let (l0, r0) = (center - h0, center + h0);
            let (l1, r1) = (center - h1, center + h1);
            xs.extend([l0, r0, r1, l0, r1, l1]);
            ys.extend([y0, y0, y1, y0, y1, y1]);
        }
        for (y, half) in shape {
            outline_x.push(center - half);
            outline_y.push(*y);
        }
        // The top sample is a short cap. Both corners have to be on the stroke,
        // or the line cuts across the fill's peak.
        for (y, half) in shape.iter().rev() {
            outline_x.push(center + half);
            outline_y.push(*y);
        }
        outline_x.push(center - shape[0].1);
        outline_y.push(shape[0].0);
        outline_x.push(f32::NAN);
        outline_y.push(f32::NAN);
    }
    vec![
        Series::Triangles { xs, ys, color },
        Series::Polyline {
            xs: outline_x,
            ys: outline_y,
            color: [color[0], color[1], color[2], 0.0],
            thickness: 1.0,
        },
    ]
}

/// Sideways offset for one session's marks inside a category. The group is
/// centered on the tick: n sessions spread over (n-1) * OFFSET.
fn dodge(session: usize, sessions: usize) -> f32 {
    (session as f32 + 0.5 - sessions as f32 * 0.5) * OFFSET
}

pub(super) fn box_series(
    table: &BTreeMap<String, Vec<f32>>,
    y: &[f32],
    categories: &[f32],
    session: usize,
    sessions: usize,
    color: [f32; 4],
) -> Vec<Series> {
    let bins = table.get("_bin");
    let groups = group_samples(bins, y, categories);
    let mut x = Vec::new();
    let mut bottom = Vec::new();
    let mut w = Vec::new();
    let mut h = Vec::new();
    let mut med_x = Vec::new();
    let mut med_y = Vec::new();
    for (index, samples) in groups.iter().enumerate() {
        let Some(stats) = box_stats(samples) else {
            continue;
        };
        let center = index as f32 + dodge(session, sessions);
        let left = center - BOX_WIDTH * 0.5;
        x.push(left);
        bottom.push(stats.q1);
        w.push(BOX_WIDTH);
        h.push(((stats.q3 as f64 - stats.q1 as f64).clamp(0.0, f32::MAX as f64)) as f32);
        x.push(center - 0.01);
        bottom.push(stats.whisker_lo);
        w.push(0.02);
        h.push(((stats.q1 as f64 - stats.whisker_lo as f64).clamp(0.0, f32::MAX as f64)) as f32);
        x.push(center - 0.01);
        bottom.push(stats.q3);
        w.push(0.02);
        h.push(((stats.whisker_hi as f64 - stats.q3 as f64).clamp(0.0, f32::MAX as f64)) as f32);
        med_x.extend([left, left + BOX_WIDTH]);
        med_y.extend([stats.median, stats.median]);
        med_x.push(f32::NAN);
        med_y.push(f32::NAN);
    }
    vec![
        Series::Rects {
            x,
            y: bottom,
            w,
            h,
            color,
        },
        Series::Guide {
            xs: med_x,
            ys: med_y,
            color: [0.95, 0.95, 0.95, 1.0],
            thickness: 1.5,
        },
    ]
}

pub(super) fn mean_series(
    table: &BTreeMap<String, Vec<f32>>,
    y: &[f32],
    categories: &[f32],
    session: usize,
    sessions: usize,
    color: [f32; 4],
) -> Vec<Series> {
    let bins = table.get("_bin");
    let groups = group_samples(bins, y, categories);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (index, samples) in groups.iter().enumerate() {
        if samples.is_empty() {
            continue;
        }
        xs.push(index as f32 + dodge(session, sessions));
        // f64 accumulation — 2+ samples near f32::MAX overflow an f32 sum
        // and hand pchip a NaN slope.
        ys.push((samples.iter().map(|v| f64::from(*v)).sum::<f64>() / samples.len() as f64) as f32);
    }
    let curve = pchip(&xs, &ys);
    vec![
        Series::Points {
            xs: xs.clone(),
            ys: ys.clone(),
            color,
            radius: 3.5,
            times: Vec::new(),
            zs: Vec::new(),
        },
        Series::Polyline {
            xs: curve.0,
            ys: curve.1,
            color: [color[0], color[1], color[2], 0.0],
            thickness: 2.0,
        },
    ]
}

pub(super) fn scatter_series(
    table: &BTreeMap<String, Vec<f32>>,
    y: &[f32],
    x_column: &str,
    color: [f32; 4],
) -> Series {
    let xs_in = table.get(x_column).map(Vec::as_slice).unwrap_or(&[]);
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (x, y) in xs_in.iter().zip(y) {
        if x.is_finite() && y.is_finite() {
            xs.push(*x);
            ys.push(*y);
        }
    }
    scatter_cloud(xs, ys, Vec::new(), color, 2.5)
}

/// One empty consuming series — palette slots are positional per session,
/// so a session that draws nothing must still hold its slot or the next
/// session paints in its color.
pub(super) fn empty_mark() -> Series {
    Series::Polyline {
        xs: Vec::new(),
        ys: Vec::new(),
        color: [0.0, 0.0, 0.0, 1.0],
        thickness: 1.0,
    }
}

/// The marks a missing column emits — contour holds its slots in
/// `contour_series`; every other glyph needs a placeholder here.
pub(super) fn empty_slot_marks(glyph: &str) -> Vec<Series> {
    if glyph == "contour" {
        Vec::new()
    } else {
        vec![empty_mark()]
    }
}

/// Whether the series takes the next palette slot (alpha>0 marks and
/// session-ramp heatmaps do; alpha-0 linked marks and guides do not) —
/// apply_palette's rule.
pub(super) fn consumes_slot(series: &Series) -> bool {
    match series {
        Series::Polyline { color, .. }
        | Series::Points { color, .. }
        | Series::Bars { color, .. }
        | Series::Rects { color, .. }
        | Series::Triangles { color, .. } => color[3] > 0.0,
        Series::Heatmap { ramp, .. } => scan_kit_core::is_session(*ramp),
        Series::Guide { .. } | Series::Cloud { .. } => false,
    }
}

/// Per-session contour marks, one entry per table — a session whose marks
/// consume no slot gets a placeholder so the palette stays aligned.
pub(super) fn contour_series(
    tables: &[BTreeMap<String, Vec<f32>>],
    key: &str,
    x_column: &str,
    cutoff_pct: f32,
) -> Vec<Vec<Series>> {
    tables
        .iter()
        .map(|table| {
            let marks = match (table.get(x_column), table.get(key)) {
                (Some(xs), Some(ys)) => {
                    cloud_series(xs, ys, &[], CloudDraw::Contour { cutoff: cutoff_pct })
                }
                _ => Vec::new(),
            };
            if marks.iter().any(consumes_slot) {
                marks
            } else {
                vec![empty_mark()]
            }
        })
        .collect()
}

pub(super) fn binned_trend(
    table: &BTreeMap<String, Vec<f32>>,
    y: &[f32],
    categories: &[f32],
    session: usize,
    sessions: usize,
    xmin: f32,
    xmax: f32,
    trend: Trend,
) -> Option<Series> {
    let bins = table.get("_bin")?;
    if categories.len() < 2 {
        return None;
    }
    let groups = group_samples(Some(bins), y, categories);
    let mut phys = Vec::new();
    let mut medians = Vec::new();
    for (category, samples) in categories.iter().zip(&groups) {
        if samples.is_empty() {
            continue;
        }
        phys.push(*category);
        medians.push(median(samples));
    }
    let coef = fit_trend(&phys, &medians, trend == Trend::Polynomial)?;
    let knots: Vec<f32> = (0..categories.len())
        .map(|index| index as f32 + dodge(session, sessions))
        .collect();
    curve_across(xmin, xmax, &knots, coef[2] != 0.0, |plot_x| {
        eval_trend(coef, phys_at_plot_x(plot_x, categories, session, sessions))
    })
}

pub(super) fn scatter_trend(
    table: &BTreeMap<String, Vec<f32>>,
    key: &str,
    x_column: &str,
    xmin: f32,
    xmax: f32,
    trend: Trend,
) -> Option<Series> {
    let x = table.get(x_column)?;
    let y = table.get(key)?;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (x, y) in x.iter().zip(y) {
        if x.is_finite() && y.is_finite() {
            xs.push(*x);
            ys.push(*y);
        }
    }
    let coef = fit_trend(&xs, &ys, trend == Trend::Polynomial)?;
    curve_across(xmin, xmax, &[], coef[2] != 0.0, |plot_x| {
        eval_trend(coef, plot_x)
    })
}

/// `y = a + b x + c x^2`, centered so a wide energy axis stays stable.
/// A polynomial with too few points falls back to a line.
pub(super) fn fit_trend(xs: &[f32], ys: &[f32], quadratic: bool) -> Option<[f64; 3]> {
    let pairs: Vec<(f64, f64)> = xs
        .iter()
        .zip(ys)
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (f64::from(*x), f64::from(*y)))
        .collect();
    if pairs.len() < 2 {
        return None;
    }
    if !quadratic || pairs.len() < 3 {
        let x32: Vec<f32> = pairs.iter().map(|(x, _)| *x as f32).collect();
        let y32: Vec<f32> = pairs.iter().map(|(_, y)| *y as f32).collect();
        let (slope, intercept) = linear_fit(&x32, &y32)?;
        return Some([f64::from(intercept), f64::from(slope), 0.0]);
    }
    let mean = pairs.iter().map(|(x, _)| *x).sum::<f64>() / pairs.len() as f64;
    let mut n = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut s4 = 0.0;
    let mut sy = 0.0;
    let mut szy = 0.0;
    let mut sz2y = 0.0;
    for (x, y) in &pairs {
        let z = x - mean;
        let z2 = z * z;
        n += 1.0;
        s1 += z;
        s2 += z2;
        s3 += z2 * z;
        s4 += z2 * z2;
        sy += y;
        szy += z * y;
        sz2y += z2 * y;
    }
    let solved = solve3([n, s1, s2, sy], [s1, s2, s3, szy], [s2, s3, s4, sz2y]);
    let Some([a, b, c]) = solved else {
        let x32: Vec<f32> = pairs.iter().map(|(x, _)| *x as f32).collect();
        let y32: Vec<f32> = pairs.iter().map(|(_, y)| *y as f32).collect();
        let (slope, intercept) = linear_fit(&x32, &y32)?;
        return Some([f64::from(intercept), f64::from(slope), 0.0]);
    };
    let m = mean;
    Some([a - b * m + c * m * m, b - 2.0 * c * m, c])
}

pub(super) fn solve3(r0: [f64; 4], r1: [f64; 4], r2: [f64; 4]) -> Option<[f64; 3]> {
    let mut rows = [r0, r1, r2];
    for col in 0..3 {
        let mut pivot = col;
        for row in (col + 1)..3 {
            if rows[row][col].abs() > rows[pivot][col].abs() {
                pivot = row;
            }
        }
        if rows[pivot][col].abs() < 1e-12 {
            return None;
        }
        rows.swap(col, pivot);
        let div = rows[col][col];
        for k in col..4 {
            rows[col][k] /= div;
        }
        for row in 0..3 {
            if row == col {
                continue;
            }
            let factor = rows[row][col];
            for k in col..4 {
                rows[row][k] -= factor * rows[col][k];
            }
        }
    }
    Some([rows[0][3], rows[1][3], rows[2][3]])
}

pub(super) fn eval_trend(coef: [f64; 3], x: f32) -> f32 {
    let x = f64::from(x);
    (coef[0] + coef[1] * x + coef[2] * x * x) as f32
}

pub(super) fn phys_at_plot_x(
    plot_x: f32,
    categories: &[f32],
    session: usize,
    sessions: usize,
) -> f32 {
    let index = plot_x - dodge(session, sessions);
    let n = categories.len();
    if n == 0 {
        return index;
    }
    if n == 1 {
        return categories[0];
    }
    if index <= 0.0 {
        return categories[0] + index * (categories[1] - categories[0]);
    }
    let last = (n - 1) as f32;
    if index >= last {
        return categories[n - 1] + (index - last) * (categories[n - 1] - categories[n - 2]);
    }
    let i = (index.floor() as usize).min(n - 2);
    let t = index - i as f32;
    categories[i] + t * (categories[i + 1] - categories[i])
}

pub(super) fn curve_across(
    xmin: f32,
    xmax: f32,
    knots: &[f32],
    smooth: bool,
    at: impl Fn(f32) -> f32,
) -> Option<Series> {
    let mut samples = vec![xmin];
    for knot in knots {
        if *knot > xmin && *knot < xmax {
            samples.push(*knot);
        }
    }
    samples.push(xmax);
    if smooth {
        let knots = samples;
        samples = Vec::with_capacity(knots.len() * 4);
        for pair in knots.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            samples.push(a);
            samples.push(a + (b - a) * 0.25);
            samples.push(a + (b - a) * 0.5);
            samples.push(a + (b - a) * 0.75);
        }
        samples.push(xmax);
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for x in samples {
        let y = at(x);
        if x.is_finite() && y.is_finite() {
            xs.push(x);
            ys.push(y);
        }
    }
    if xs.len() < 2 {
        return None;
    }
    // Alpha 0 keeps the previous series color, so the line stays with its session.
    Some(Series::Polyline {
        xs,
        ys,
        color: [0.85, 0.85, 0.85, 0.0],
        thickness: 1.5,
    })
}

pub(super) fn hist_panel(
    series: &YSeries,
    tables: &[BTreeMap<String, Vec<f32>>],
    bins: usize,
    shared: bool,
    range: Option<(f32, f32)>,
    position_guides: bool,
) -> Panel {
    // Missing and all-non-finite columns stay as empty slices — dropping
    // them would shift every later session off its palette slot.
    let columns: Vec<&[f32]> = tables
        .iter()
        .map(|table| {
            let column = table.get(series.key).map(Vec::as_slice).unwrap_or(&[]);
            if column.iter().any(|value| value.is_finite()) {
                column
            } else {
                &[]
            }
        })
        .collect();
    let guides: Vec<f32> = if !position_guides {
        Vec::new()
    } else if matches!(
        series.key,
        "ic1_x_err"
            | "ic1_y_err"
            | "ic2_x_err"
            | "ic2_y_err"
            | "ic1_x_err_rel"
            | "ic1_y_err_rel"
            | "ic2_x_err_rel"
            | "ic2_y_err_rel"
    ) {
        vec![1.0, 2.0, 3.0, -1.0, -2.0, -3.0]
    } else if matches!(
        series.key,
        "ic1_r_err" | "ic2_r_err" | "ic1_r_err_rel" | "ic2_r_err_rel"
    ) {
        vec![1.0, 2.0, 3.0]
    } else {
        Vec::new()
    };
    histogram_panel(series.label, &columns, bins, shared, range, &guides)
}

pub(super) fn corr_panel(
    a: &YSeries,
    b: &YSeries,
    tables: &[BTreeMap<String, Vec<f32>>],
    group_label: &str,
) -> Option<Panel> {
    let mut series = Vec::new();
    let mut all_x = Vec::new();
    let mut all_y = Vec::new();
    for table in tables {
        let (Some(left), Some(right)) = (table.get(a.key), table.get(b.key)) else {
            series.push(empty_mark());
            continue;
        };
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for (left, right) in left.iter().zip(right) {
            if left.is_finite() && right.is_finite() {
                xs.push(*left);
                ys.push(*right);
            }
        }
        if xs.is_empty() {
            series.push(empty_mark());
            continue;
        }
        all_x.extend(xs.iter().copied());
        all_y.extend(ys.iter().copied());
        // One series per session. Palette assignment then uses that session's color.
        // Alpha 0 on the fit keeps the color of the points just above it.
        series.push(Series::Points {
            xs: xs.clone(),
            ys: ys.clone(),
            color: [0.8, 0.8, 0.8, 0.45],
            radius: 2.0,
            times: Vec::new(),
            zs: Vec::new(),
        });
        if let Some((slope, intercept)) = linear_fit(&xs, &ys) {
            let (x0, x1) = span(&xs);
            series.push(Series::Polyline {
                xs: vec![x0, x1],
                ys: [
                    f64::from(slope) * f64::from(x0) + f64::from(intercept),
                    f64::from(slope) * f64::from(x1) + f64::from(intercept),
                ]
                .map(|y| (y.clamp(-f64::from(f32::MAX), f64::from(f32::MAX))) as f32)
                .to_vec(),
                color: [0.8, 0.8, 0.8, 0.0],
                thickness: 1.5,
            });
        }
    }
    // Each key can exist in a different table. Even then the slot is real -
    // a skipped panel shifts every later panel one grid column, so a pair
    // with no shared table still returns its diagonal guide.
    let (xmin, xmax) = span(&all_x);
    let (ymin, ymax) = span(&all_y);
    let lo = xmin.min(ymin);
    let hi = xmax.max(ymax);
    series.push(Series::Guide {
        xs: vec![lo, hi],
        ys: vec![lo, hi],
        color: [0.6, 0.6, 0.6, 0.8],
        thickness: 1.0,
    });
    Some(Panel {
        title: String::new(),
        y_label: axis_label(b.label, group_label),
        x_label: axis_label(a.label, group_label),
        xmin,
        xmax,
        ymin,
        ymax,
        series,
        x_labels: Vec::new(),
        equal: false,
        orbit: false,
        zmin: 0.0,
        zmax: 1.0,
        z_label: String::new(),
    })
}

pub(super) fn interlock_guides(
    tables: &[BTreeMap<String, Vec<f32>>],
    categories: &[f32],
    metric: &str,
    series_key: &str,
    x_column: &str,
    glyph: &str,
    xmin: f32,
    xmax: f32,
) -> Vec<Series> {
    let mut guides = Vec::new();
    if matches!(
        metric,
        "position_error" | "position_error_rel" | "ic12_pos_diff"
    ) {
        for (level, color) in [
            (1.0, [0.35, 0.75, 0.4, 0.85]),
            (2.0, [0.9, 0.6, 0.2, 0.85]),
            (3.0, [0.85, 0.3, 0.25, 0.85]),
        ] {
            guides.push(hline(xmin, xmax, level, color));
            guides.push(hline(xmin, xmax, -level, color));
        }
    }
    if matches!(metric, "distance_error" | "distance_error_rel") {
        for (level, color) in [
            (1.0, [0.35, 0.75, 0.4, 0.85]),
            (2.0, [0.9, 0.6, 0.2, 0.85]),
            (3.0, [0.85, 0.3, 0.25, 0.85]),
        ] {
            guides.push(hline(xmin, xmax, level, color));
        }
    }
    if metric == "dose_error" && x_column == "target_mu" {
        guides.extend(dose_gates(categories, glyph, xmin, xmax));
    }
    if (metric == "sigma" || metric == "sigma_error")
        && x_column == "energy"
        && glyph != "scatter"
        && glyph != "contour"
    {
        // Each sigma panel draws its own device's band - sigma_error items
        // share the base device's expected values.
        let band_key = format!(
            "expected_sigma_{}",
            series_key.strip_suffix("_err").unwrap_or(series_key)
        );
        if tables.len() == 1 {
            if let Some(expected) = tables[0].get(&band_key) {
                guides.extend(sigma_bands(expected, categories, metric == "sigma"));
            }
        }
    }
    guides
}

pub(super) fn dose_gates(categories: &[f32], glyph: &str, xmin: f32, xmax: f32) -> Vec<Series> {
    let samples: Vec<f32> = if glyph == "scatter" || glyph == "contour" {
        // A non-finite step (xmax = +inf from a degenerate span) would loop
        // forever — iterate the fixed 41 points the condition produced.
        let step = (xmax - xmin).max(1e-3) / 40.0;
        let mut values = Vec::new();
        if step.is_finite() {
            for i in 0..=40 {
                values.push(xmin.max(1e-4) + i as f32 * step);
            }
        }
        values
    } else {
        categories.to_vec()
    };
    let mut guides = Vec::new();
    for (frac, color) in [
        (0.01, [0.35, 0.75, 0.4, 0.85]),
        (0.02, [0.9, 0.6, 0.2, 0.85]),
        (0.03, [0.85, 0.3, 0.25, 0.85]),
    ] {
        let mut xs = Vec::new();
        let mut hi = Vec::new();
        let mut lo = Vec::new();
        for (index, mu) in samples.iter().enumerate() {
            let x = if glyph == "scatter" || glyph == "contour" {
                *mu
            } else {
                index as f32
            };
            let gate = ((GATE_ABS_MU + frac * f64::from(*mu)) / f64::from(*mu) * 100.0) as f32;
            // mu <= 0 (or NaN) makes the gate negative/infinite — a crossed
            // or ±inf guide pair would poison the panel's y-range, so skip it.
            if *mu <= 0.0 || !gate.is_finite() {
                continue;
            }
            xs.push(x);
            hi.push(gate);
            lo.push(-gate);
        }
        guides.push(Series::Guide {
            xs: xs.clone(),
            ys: hi,
            color,
            thickness: 1.0,
        });
        guides.push(Series::Guide {
            xs,
            ys: lo,
            color,
            thickness: 1.0,
        });
    }
    guides
}

pub(super) fn sigma_bands(expected: &[f32], categories: &[f32], absolute: bool) -> Vec<Series> {
    let mut guides = Vec::new();
    for (frac, color) in [(0.2, [0.35, 0.75, 0.4, 0.7]), (0.4, [0.9, 0.6, 0.2, 0.7])] {
        let mut xs = Vec::new();
        let mut hi = Vec::new();
        let mut lo = Vec::new();
        for (index, energy) in categories.iter().enumerate() {
            // expected is stored as parallel (energy, mm) pairs.
            let Some(center) = expected_at(expected, *energy) else {
                continue;
            };
            xs.push(index as f32);
            let band = center * frac;
            if absolute {
                hi.push(center + band);
                lo.push((center - band).max(0.0));
            } else {
                hi.push(band);
                lo.push(-band);
            }
        }
        if xs.len() >= 2 {
            guides.push(Series::Guide {
                xs: xs.clone(),
                ys: hi,
                color,
                thickness: 1.0,
            });
            guides.push(Series::Guide {
                xs,
                ys: lo,
                color,
                thickness: 1.0,
            });
        }
    }
    guides
}

pub(super) fn expected_at(pairs: &[f32], energy: f32) -> Option<f32> {
    pairs
        .chunks(2)
        .find(|pair| pair.len() == 2 && same(pair[0], energy))
        .map(|pair| pair[1])
}

pub(super) fn hline(xmin: f32, xmax: f32, y: f32, color: [f32; 4]) -> Series {
    Series::Guide {
        xs: vec![xmin, xmax],
        ys: vec![y, y],
        color,
        thickness: 1.0,
    }
}

pub(super) fn note_panel(title: &str) -> Panel {
    Panel {
        title: title.to_string(),
        y_label: String::new(),
        x_label: String::new(),
        xmin: 0.0,
        xmax: 1.0,
        ymin: 0.0,
        ymax: 1.0,
        series: Vec::new(),
        x_labels: Vec::new(),
        equal: false,
        orbit: false,
        zmin: 0.0,
        zmax: 1.0,
        z_label: String::new(),
    }
}

pub(super) fn kde(values: &[f32], half: f32) -> Vec<(f32, f32)> {
    if values.is_empty() {
        return Vec::new();
    }
    let lo = values.iter().copied().fold(f32::MAX, f32::min);
    let hi = values.iter().copied().fold(f32::MIN, f32::max);
    // "Flat" is relative to the data's scale — `same()`'s absolute 1e-4
    // floor flattens every column under coulomb scale into a bare tick.
    if values.len() == 1 || (hi - lo).abs() <= 1e-12 * hi.abs().max(lo.abs()).max(1e-30) {
        return vec![(values[0], half * 0.7)];
    }
    let n = values.len() as f64;
    let mean = values.iter().map(|value| f64::from(*value)).sum::<f64>() / n;
    let var = values
        .iter()
        .map(|value| {
            let delta = f64::from(*value) - mean;
            delta * delta
        })
        .sum::<f64>()
        / (n - 1.0);
    let bw = n.powf(-0.2) * var.sqrt();
    if bw.is_nan() || bw <= 0.0 {
        return vec![(values[0], half * 0.7)];
    }
    const STEPS: usize = 48;
    // ponytail: a long bin is a 256-bin histogram, gaussian cut at 4 bandwidths.
    // Under 512 samples the kernel still visits every point, which is what the
    // small-fixture outline checks. A wider histogram if a violin looks faceted.
    let mut totals = [0.0f64; STEPS];
    if values.len() < 512 {
        for (step, total) in totals.iter_mut().enumerate() {
            let y =
                f64::from(lo) + (f64::from(hi) - f64::from(lo)) * step as f64 / (STEPS - 1) as f64;
            let mut sum = 0.0;
            for sample in values {
                let z = (y - f64::from(*sample)) / bw;
                sum += (-0.5 * z * z).exp();
            }
            *total = sum;
        }
    } else {
        hist_density(values, lo, hi, bw, &mut totals);
    }
    let peak = totals.iter().copied().fold(0.0, f64::max).max(1e-12);
    totals
        .into_iter()
        .enumerate()
        .map(|(step, value)| {
            // f64 span math like the grid eval above — hi - lo overflows
            // f32 on mixed-sign extreme samples.
            let y = (f64::from(lo)
                + (f64::from(hi) - f64::from(lo)) * step as f64 / (STEPS - 1) as f64)
                as f32;
            (y, half * (value / peak) as f32)
        })
        .collect()
}

fn hist_density(values: &[f32], lo: f32, hi: f32, bw: f64, totals: &mut [f64]) {
    const BINS: usize = 256;
    let span = (f64::from(hi) - f64::from(lo)).max(1e-12);
    let mut counts = [0.0f64; BINS];
    let scale = (BINS - 1) as f64 / span;
    for sample in values {
        let index = ((f64::from(*sample) - f64::from(lo)) * scale)
            .round()
            .clamp(0.0, (BINS - 1) as f64) as usize;
        counts[index] += 1.0;
    }
    let bin_width = span / (BINS - 1) as f64;
    let radius = ((4.0 * bw) / bin_width)
        .ceil()
        .clamp(1.0, (BINS - 1) as f64) as isize;
    let steps = totals.len();
    for (step, total) in totals.iter_mut().enumerate() {
        let y = f64::from(lo) + span * step as f64 / (steps - 1) as f64;
        let center_bin = ((y - f64::from(lo)) / bin_width).round() as isize;
        let start = (center_bin - radius).max(0) as usize;
        let end = (center_bin + radius).min((BINS - 1) as isize) as usize;
        let mut sum = 0.0;
        for index in start..=end {
            let count = counts[index];
            if count == 0.0 {
                continue;
            }
            let center = f64::from(lo) + bin_width * index as f64;
            let z = (y - center) / bw;
            sum += count * (-0.5 * z * z).exp();
        }
        *total = sum;
    }
}

pub(super) fn pchip(xs: &[f32], ys: &[f32]) -> (Vec<f32>, Vec<f32>) {
    if xs.len() < 2 {
        return (xs.to_vec(), ys.to_vec());
    }
    let n = xs.len();
    let mut h = vec![0.0f64; n - 1];
    let mut delta = vec![0.0f64; n - 1];
    for i in 0..n - 1 {
        h[i] = (f64::from(xs[i + 1]) - f64::from(xs[i])).max(1e-9);
        delta[i] = (f64::from(ys[i + 1]) - f64::from(ys[i])) / h[i];
    }
    let mut slope = vec![0.0f64; n];
    slope[0] = delta[0];
    slope[n - 1] = delta[n - 2];
    for i in 1..n - 1 {
        slope[i] = if delta[i - 1] * delta[i] <= 0.0 {
            0.0
        } else {
            (h[i] + h[i - 1]) / (h[i] / delta[i - 1] + h[i - 1] / delta[i])
        };
    }
    let mut out_x = Vec::new();
    let mut out_y = Vec::new();
    for i in 0..n - 1 {
        for step in 0..8 {
            let t = step as f64 / 8.0;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            out_x.push(xs[i] + (t as f32) * (xs[i + 1] - xs[i]));
            out_y.push(
                (h00 * f64::from(ys[i])
                    + h10 * h[i] * slope[i]
                    + h01 * f64::from(ys[i + 1])
                    + h11 * h[i] * slope[i + 1]) as f32,
            );
        }
    }
    out_x.push(*xs.last().unwrap_or(&0.0));
    out_y.push(*ys.last().unwrap_or(&0.0));
    (out_x, out_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pchip_keeps_opposite_extreme_means_finite() {
        // Midpoint means of +-3e38 fit f32; a plain mean overflows to inf.
        let (_xs, ys) = pchip(&[0.0, 1.0, 2.0], &[-3.0e38, 0.0, 3.0e38]);
        assert_eq!(
            ys,
            vec![
                -3.0e38, -2.625e38, -2.25e38, -1.875e38, -1.5e38, -1.125e38, -7.5e37, -3.75e37,
                0.0, 3.75e37, 7.5e37, 1.125e38, 1.5e38, 1.875e38, 2.25e38, 2.625e38, 3.0e38
            ]
        );
    }

    #[test]
    fn kde_and_mean_series_survive_extreme_finite_samples() {
        let curve = kde(&[f32::MAX, -f32::MAX], 1.0);
        assert!(!curve.is_empty());
        // (position, half-width) — extreme samples can corrupt either.
        assert!(curve.iter().all(|(y, w)| y.is_finite() && w.is_finite()));
        // Two f32::MAX samples overflow an f32 sum — the f64 mean stays
        // finite instead of handing pchip a NaN.
        let mut table = BTreeMap::new();
        table.insert("_bin".to_string(), vec![0.0]);
        let series = mean_series(
            &table,
            &[f32::MAX, f32::MAX],
            &[0.0, 0.0],
            0,
            1,
            [1.0, 1.0, 1.0, 1.0],
        );
        // serde_json writes non-finite floats as null — a text scan can't
        // see them. The values themselves have to be checked.
        assert!(!series.is_empty());
        let mut checked = 0;
        for item in &series {
            let (xs, ys) = match item {
                Series::Polyline { xs, ys, .. } | Series::Points { xs, ys, .. } => (xs, ys),
                _ => continue,
            };
            checked += 1;
            assert!(xs.iter().chain(ys.iter()).all(|v| v.is_finite()));
        }
        assert!(checked >= 1);
    }

    #[test]
    fn a_correlation_pair_with_no_shared_table_keeps_its_grid_slot() {
        // Either key can exist in a different session's table. The slot is
        // still fixed in the scene grid — a missing panel would shift every
        // later panel a column left, so the pair draws its diagonal guide
        // alone rather than dropping out.
        let a = YSeries {
            key: "ic1_x_err",
            label: "IC1",
        };
        let b = YSeries {
            key: "ic2_x_err",
            label: "IC2",
        };
        let mut table = std::collections::BTreeMap::new();
        table.insert("ic1_x_err".to_string(), vec![1.0, 2.0]);
        let panel = corr_panel(&a, &b, &[table], "Position").unwrap();
        // The missing session still holds its palette slot — an empty
        // mark alongside the diagonal guide.
        assert!(panel.series.iter().all(|item| {
            matches!(item, Series::Guide { .. })
                || matches!(item, Series::Polyline { xs, .. } if xs.is_empty())
        }));
    }
    #[test]
    fn sigma_bands_only_draw_for_a_single_session() {
        // expected_sigma_* is per-session devices.xml — over pooled
        // categories one session's band on another's points is wrong.
        let table: BTreeMap<String, Vec<f32>> = BTreeMap::from([(
            "expected_sigma_ic1_x".to_string(),
            vec![70.0, 2.0, 90.0, 3.0],
        )]);
        let guides = interlock_guides(
            &[table.clone(), table.clone()],
            &[70.0, 90.0],
            "sigma",
            "ic1_x",
            "energy",
            "band",
            0.0,
            1.0,
        );
        assert!(guides.is_empty());
        let guides = interlock_guides(
            &[table],
            &[70.0, 90.0],
            "sigma",
            "ic1_x",
            "energy",
            "band",
            0.0,
            1.0,
        );
        assert!(!guides.is_empty());
    }
}
