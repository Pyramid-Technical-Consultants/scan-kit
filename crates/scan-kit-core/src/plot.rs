//! A plot scene is data. `scan-kit-compute` turns it into pixels.

use serde::{Deserialize, Serialize};

/// Density or contour built from a timed cloud.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CloudStyle {
    Density,
    Contour,
}

/// serde_json writes non-finite floats as `null`; read them back as NaN so a
/// `PlotScene` (isoline separators, masked cells) survives the JSON round-trip.
mod nan_seq {
    use serde::{Deserialize, Deserializer};

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<f32>, D::Error>
    where
        D: Deserializer<'de>,
    {
        Ok(Vec::<Option<f32>>::deserialize(deserializer)?
            .into_iter()
            .map(|value| value.unwrap_or(f32::NAN))
            .collect())
    }
}

/// One drawable series in data coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Series {
    Polyline {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        xs: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        ys: Vec<f32>,
        color: [f32; 4],
        thickness: f32,
    },
    Points {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        xs: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        ys: Vec<f32>,
        color: [f32; 4],
        radius: f32,
        /// Sample time, one entry per point. Empty means the point is always drawn.
        /// A live scatter fills this so playback can hide rows outside the playhead
        /// without building the cloud again.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        #[serde(deserialize_with = "nan_seq::deserialize")]
        times: Vec<f32>,
        /// Third data coordinate. Empty keeps the point series planar.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        #[serde(deserialize_with = "nan_seq::deserialize")]
        zs: Vec<f32>,
    },
    Bars {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        edges: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        counts: Vec<f32>,
        color: [f32; 4],
    },
    /// `ramp` is a catalog index. 0 is viridis, and the session index fades
    /// `color` from clear to that ink. `lo` and `hi` are the color window;
    /// `hi <= lo` stretches each image to its own min and max.
    Heatmap {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        values: Vec<f32>,
        cols: u32,
        rows: u32,
        #[serde(default)]
        ramp: u8,
        #[serde(default = "heatmap_white")]
        color: [f32; 4],
        #[serde(default)]
        lo: f32,
        #[serde(default)]
        hi: f32,
    },
    /// Filled rectangles in data coordinates. `x` and `y` are the lower-left corner.
    Rects {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        x: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        y: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        w: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        h: Vec<f32>,
        color: [f32; 4],
    },
    /// Filled triangles in data coordinates. `xs` and `ys` are groups of three corners.
    Triangles {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        xs: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        ys: Vec<f32>,
        color: [f32; 4],
    },
    /// A polyline the shell palette leaves alone. Reference lines use this.
    Guide {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        xs: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        ys: Vec<f32>,
        color: [f32; 4],
        thickness: f32,
    },
    /// Timed samples a density or contour was counted from. The plot does not
    /// draw these as dots. A playhead step counts the visible window into the
    /// heatmap or contour that precedes this series.
    Cloud {
        #[serde(deserialize_with = "nan_seq::deserialize")]
        xs: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        ys: Vec<f32>,
        #[serde(deserialize_with = "nan_seq::deserialize")]
        times: Vec<f32>,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        style: CloudStyle,
        #[serde(default)]
        cutoff: f32,
    },
}

/// One axes rectangle. Several panels share a frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Panel {
    pub title: String,
    /// Quantity drawn up the left side, including units when the series has them.
    pub y_label: String,
    /// Quantity drawn under the tick labels, including units.
    #[serde(default)]
    pub x_label: String,
    pub xmin: f32,
    pub xmax: f32,
    pub ymin: f32,
    pub ymax: f32,
    pub series: Vec<Series>,
    /// Category names drawn at x = 0, 1, 2, …. Empty draws numeric ticks from the range.
    pub x_labels: Vec<String>,
    /// One data unit has the same pixel length on both axes.
    #[serde(default)]
    pub equal: bool,
    /// Orbitable scatter cloud in x/y/z data space.
    #[serde(default)]
    pub orbit: bool,
    /// Third-axis window and quantity when `orbit` is on.
    #[serde(default)]
    pub zmin: f32,
    #[serde(default)]
    pub zmax: f32,
    #[serde(default)]
    pub z_label: String,
}

fn heatmap_white() -> [f32; 4] {
    [1.0, 1.0, 1.0, 1.0]
}

impl Series {
    /// Viridis heatmap. Existing dose and window maps use this.
    pub fn heatmap(values: Vec<f32>, cols: u32, rows: u32) -> Self {
        Self::Heatmap {
            values,
            cols,
            rows,
            ramp: crate::ramp::VIRIDIS,
            color: heatmap_white(),
            lo: 0.0,
            hi: 0.0,
        }
    }
}

/// One menu row. `label` includes the unit when the source has one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub id: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub detail: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub icon: String,
    /// Draw the icon without the label; `detail` becomes the tooltip.
    #[serde(
        default,
        rename = "iconOnly",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub icon_only: bool,
}

impl Choice {
    pub fn plain(text: &str) -> Self {
        Self {
            id: text.to_string(),
            label: text.to_string(),
            detail: String::new(),
            icon: String::new(),
            icon_only: false,
        }
    }

    pub fn full(id: &str, label: &str, detail: impl Into<String>, icon: &str) -> Self {
        Self {
            id: id.to_string(),
            label: label.to_string(),
            detail: detail.into(),
            icon: icon.to_string(),
            icon_only: false,
        }
    }
}

impl PartialEq<str> for Choice {
    fn eq(&self, other: &str) -> bool {
        self.label == other || self.id == other
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChoiceWire {
    Text(String),
    Full(Choice),
}

fn choices_de<'de, D>(deserializer: D) -> Result<Vec<Choice>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Vec::<ChoiceWire>::deserialize(deserializer)?;
    Ok(raw
        .into_iter()
        .map(|item| match item {
            ChoiceWire::Text(text) => Choice::plain(&text),
            ChoiceWire::Full(choice) => choice,
        })
        .collect())
}

/// A control the shell renders with shadcn. The view does not draw it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Control {
    pub id: String,
    pub label: String,
    #[serde(deserialize_with = "choices_de")]
    pub options: Vec<Choice>,
    pub value: String,
    /// Sidebar fieldset. Empty lands in Options.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub group: String,
    /// `check` is a checkbox. `radio` is an exclusive button group. Empty is a select.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub kind: String,
}

impl Control {
    pub fn plain(
        id: impl Into<String>,
        label: impl Into<String>,
        options: impl IntoIterator<Item = impl AsRef<str>>,
        value: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            options: options
                .into_iter()
                .map(|option| Choice::plain(option.as_ref()))
                .collect(),
            value: value.into(),
            group: String::new(),
            kind: String::new(),
        }
    }

    pub fn grouped(mut self, group: &str) -> Self {
        self.group = group.to_string();
        self
    }

    pub fn checked(mut self) -> Self {
        self.kind = "check".to_string();
        self
    }

    pub fn radio(mut self) -> Self {
        self.kind = "radio".to_string();
        self
    }

    pub fn icons(mut self, icons: &[&str]) -> Self {
        for (choice, icon) in self.options.iter_mut().zip(icons) {
            choice.icon = (*icon).to_string();
        }
        self
    }

    pub fn labels(&self) -> Vec<&str> {
        self.options
            .iter()
            .map(|choice| choice.label.as_str())
            .collect()
    }
}

/// Tabular result for views that are not pictures. The shell uses Glide.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataTable {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// Dose grid the plot uploads once. Slice and 3D cells sample it locally.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VolumeMark {
    /// Dose samples, x-fastest.
    pub values: Vec<f32>,
    /// CT samples under the wash. Empty leaves the wash on its own.
    #[serde(default)]
    pub ct: Vec<f32>,
    /// Structure id per voxel. `0` is outside every outline.
    #[serde(default)]
    pub labels: Vec<u8>,
    pub shape: [u32; 3],
    pub origin: [f32; 3],
    pub voxel: f32,
    /// Millimetres along X, Y, and Z. Zero keeps a cube of `voxel`.
    #[serde(default)]
    pub spacing: [f32; 3],
    #[serde(default)]
    pub ramp: u8,
    #[serde(default)]
    pub lo: f32,
    #[serde(default)]
    pub hi: f32,
    /// Dose window before gain or a manual window. Both zero means the plot measures the cube.
    #[serde(default)]
    pub base_lo: f32,
    #[serde(default)]
    pub base_hi: f32,
    /// 0 is treated as 1 when the plot attaches the grid.
    #[serde(default)]
    pub gain: f32,
    #[serde(default)]
    pub opacity: f32,
    /// 0 integrate, 1 maximum, 2 transparent.
    #[serde(default)]
    pub mode: u8,
    /// 0 nearest, 1 linear, 2 cubic.
    #[serde(default)]
    pub filter: u8,
    /// Degrees about +X. 90 lays beam depth along Y. 0 leaves the lattice as deposited.
    #[serde(default)]
    pub gantry: f32,
    /// Color-bar unit. Empty draws the bar without a title.
    #[serde(default)]
    pub unit: String,
    /// Cyan phantom box in the 3D march.
    #[serde(default)]
    pub show_phantom: bool,
    /// Field box in millimetres: x0, x1, y0, y1, z0, z1. A zero span draws nothing.
    #[serde(default)]
    pub field: [f32; 6],
    /// Other loaded sessions, in selection order. An empty `values` buffer is the
    /// cube in `values` above (`session_focus`). Line plots draw every entry.
    #[serde(default)]
    pub sessions: Vec<SessionDose>,
    /// Palette ink for `sessions`, same order. Empty keeps the foreground.
    #[serde(default)]
    pub session_colors: Vec<[f32; 4]>,
    /// Which `sessions` entry is the cube shown in the image cells.
    #[serde(default)]
    pub session_focus: u32,
    /// Plan dose for each session, same order as `sessions` (or one entry when
    /// the image is the only cube). Empty `values` skips the line. The plan is
    /// dashed on the same samples as the measurement.
    #[serde(default)]
    pub plans: Vec<SessionDose>,
    /// The other chamber in independent mode. Empty in the combined calculation.
    #[serde(default)]
    pub companions: Vec<SessionDose>,
    /// Axial, coronal, and sagittal pictures for the integral view. Empty sums
    /// `values` through each plane. A gamma cube cannot be summed, so gamma ships
    /// the 2D gamma of the summed doses here.
    #[serde(default)]
    pub integrals: Vec<Vec<f32>>,
    /// Occupancy, peak, and plane sums for `values`. The payload sends this
    /// instead of walking the cube again. Empty scans at encode time.
    #[serde(skip)]
    pub prepared: Option<crate::dose::VolumeScan>,
}

impl VolumeMark {
    /// Voxel size along X, Y, and Z. A missing spacing is the old cubic grid.
    pub fn axes(&self) -> [f32; 3] {
        if self.spacing.iter().all(|mm| *mm > 0.0) {
            self.spacing
        } else {
            let step = self.voxel.max(1e-3);
            [step, step, step]
        }
    }
}

/// One session cube for the dose line plots. Empty `values` means the main cube.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionDose {
    pub values: Vec<f32>,
    pub shape: [u32; 3],
    pub origin: [f32; 3],
    pub voxel: f32,
}

/// What a view workflow returns before pixels are rendered.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlotScene {
    pub title: String,
    pub panels: Vec<Panel>,
    pub controls: Vec<Control>,
    pub table: Option<DataTable>,
    /// Columns in the panel grid. `0` packs panels into a square.
    pub columns: u32,
    /// Relative column widths. Empty means equal columns.
    pub column_weights: Vec<f32>,
    /// Relative row heights. Empty means equal rows.
    pub row_weights: Vec<f32>,
    /// Panels at the end of `panels` that fill the right column.
    /// `0` keeps the row-major grid.
    #[serde(default)]
    pub side: u32,
    /// Left and right weight of every row when `columns` is 2 and this holds
    /// one pair per panel. Empty shares [`Self::column_weights`] across rows.
    #[serde(default)]
    pub row_splits: Vec<f32>,
    /// Volume sampled by the dose workspace. Empty for every other view.
    #[serde(default)]
    pub volume: VolumeMark,
}

impl PlotScene {
    pub fn empty(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            panels: Vec::new(),
            controls: Vec::new(),
            table: None,
            columns: 0,
            column_weights: Vec::new(),
            row_weights: Vec::new(),
            side: 0,
            row_splits: Vec::new(),
            volume: VolumeMark::default(),
        }
    }
}

/// Pixel rectangle. `y` grows downward from the top of the framebuffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlotRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// Visible window in data coordinates. The vertex shader only multiplies by
/// [`Camera::clip_from_data`]. A later orbit camera writes the same matrix slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub xmin: f32,
    pub xmax: f32,
    pub ymin: f32,
    pub ymax: f32,
}

impl Camera {
    pub fn new(xmin: f32, xmax: f32, ymin: f32, ymax: f32) -> Self {
        let (xmin, xmax) = span(xmin, xmax);
        let (ymin, ymax) = span(ymin, ymax);
        Self {
            xmin,
            xmax,
            ymin,
            ymax,
        }
    }

    /// `factor` > 1 zooms in. The data point stays fixed in the window.
    pub fn zoom_at(&mut self, x: f32, y: f32, factor: f32) {
        if !factor.is_finite() || factor < 1.0e-3 {
            return;
        }
        self.xmin = x - (x - self.xmin) / factor;
        self.xmax = x + (self.xmax - x) / factor;
        self.ymin = y - (y - self.ymin) / factor;
        self.ymax = y + (self.ymax - y) / factor;
        // Sub-ulp spans round to a point and can never zoom back out.
        for (lo, hi, anchor) in [
            (&mut self.xmin, &mut self.xmax, x),
            (&mut self.ymin, &mut self.ymax, y),
        ] {
            // The anti-wedge floor must scale with the axis itself, not with
            // 1.0: on a nanometre-scale axis the fixed floor outspans the
            // whole window and zooming in blows the camera outward.
            let scale = anchor
                .abs()
                .max(lo.abs())
                .max(hi.abs())
                .max(f32::MIN_POSITIVE);
            let floor = scale * f32::EPSILON * 2.0;
            if *hi - *lo < floor {
                *lo = anchor - floor * 0.5;
                *hi = anchor + floor * 0.5;
            }
        }
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        if dx.is_finite() {
            self.xmin += dx;
            self.xmax += dx;
        }
        if dy.is_finite() {
            self.ymin += dy;
            self.ymax += dy;
        }
    }

    /// Drag the picture with the pointer. `dx` and `dy` are framebuffer pixels, y down.
    pub fn pan_pixels(&mut self, dx: f32, dy: f32, plot: PlotRect) {
        let w = plot.w.max(1.0);
        let h = plot.h.max(1.0);
        self.pan(
            -dx * (self.xmax - self.xmin) / w,
            dy * (self.ymax - self.ymin) / h,
        );
    }

    pub fn zoom_at_pixel(
        &mut self,
        px: f32,
        py: f32,
        plot: PlotRect,
        width: f32,
        height: f32,
        factor: f32,
    ) {
        let [x, y] = self.data_at(px, py, plot, width, height);
        self.zoom_at(x, y, factor);
    }

    pub fn data_at(&self, px: f32, py: f32, plot: PlotRect, width: f32, height: f32) -> [f32; 2] {
        // The render transform is exactly pixel-affine: xmin lands at
        // plot.x, xmax at plot.x + plot.w. Inverting it directly never
        // divides by the tiny coefficient a wide domain produces, and y
        // flips because data grows up while pixels grow down.
        let _ = (width, height);
        let nonzero = |span: f32| {
            if span == 0.0 || !span.is_finite() {
                1.0
            } else {
                span
            }
        };
        let xspan = nonzero(self.xmax - self.xmin);
        let yspan = nonzero(self.ymax - self.ymin);
        let w = plot.w.max(1.0e-3);
        let h = plot.h.max(1.0e-3);
        [
            self.xmin + ((px - plot.x) / w) * xspan,
            self.ymin + ((plot.y + plot.h - py) / h) * yspan,
        ]
    }

    /// Column-major `clip_from_data`. Data `y` grows up. Framebuffer `y` grows down.
    /// `z` is preserved, so these charts upload `z = 0` and a later view can write a
    /// view-projection into the same slot.
    pub fn clip_from_data(&self, plot: PlotRect, width: f32, height: f32) -> [f32; 16] {
        let width = width.max(1.0);
        let height = height.max(1.0);
        // Only exact degeneracy substitutes — a real small span is valid
        // data, and clamping it renders a different transform than the
        // camera holds while pan_pixels keeps the real one.
        let nonzero = |span: f32| {
            if span == 0.0 || !span.is_finite() {
                1.0
            } else {
                span
            }
        };
        let xspan = nonzero(self.xmax - self.xmin);
        let yspan = nonzero(self.ymax - self.ymin);
        let ax = (2.0 * plot.w / width) / xspan;
        let ay = (2.0 * plot.h / height) / yspan;
        let bx = (2.0 * plot.x / width) - 1.0 - ax * self.xmin;
        let by = 1.0 - 2.0 * (plot.y + plot.h) / height - ay * self.ymin;
        [
            ax, 0.0, 0.0, 0.0, 0.0, ay, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, bx, by, 0.0, 1.0,
        ]
    }
}

fn span(min: f32, max: f32) -> (f32, f32) {
    if !min.is_finite() || !max.is_finite() {
        return (0.0, 1.0);
    }
    if max == min {
        return (min - 0.5, min + 0.5);
    }
    if min <= max {
        (min, max)
    } else {
        (max, min)
    }
}

/// Column-major multiply. The shader does the same `matrix * vec4(position, 1)`.
pub fn apply_clip(matrix: [f32; 16], x: f32, y: f32, z: f32) -> [f32; 4] {
    [
        matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12],
        matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13],
        matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14],
        matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15],
    ]
}

/// Framebuffer pixel of a data point. `y` grows downward. Matches the vertex shader.
pub fn project(matrix: [f32; 16], point: [f32; 3], width: f32, height: f32) -> [f32; 2] {
    let clip = apply_clip(matrix, point[0], point[1], point[2]);
    // Clamp like the shader's to_px (max(w, 1e-6)) — a negative or tiny w
    // must diverge identically in hover/CPU-fallback projection and GPU paint.
    let w = clip[3].max(1.0e-6);
    let ndc_x = clip[0] / w;
    let ndc_y = clip[1] / w;
    let width = width.max(1.0);
    let height = height.max(1.0);
    [
        (ndc_x * 0.5 + 0.5) * width,
        (1.0 - (ndc_y * 0.5 + 0.5)) * height,
    ]
}

/// 1-2-5 tick values that cover `lo` to `hi`.
pub fn ticks(lo: f32, hi: f32) -> Vec<f32> {
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if !lo.is_finite() || !hi.is_finite() {
        return Vec::new();
    }
    if hi == lo {
        return vec![if lo == 0.0 { 0.0 } else { lo }];
    }
    let raw = (hi - lo) / 4.0;
    let mag = 10.0f32.powf(raw.abs().log10().floor());
    let residual = raw / mag;
    let nice = if residual < 1.5 {
        1.0
    } else if residual < 3.0 {
        2.0
    } else if residual < 7.0 {
        5.0
    } else {
        10.0
    };
    let step = nice * mag;
    if step <= 0.0 || !step.is_finite() {
        return vec![lo, hi];
    }
    // Index iteration, not accumulation — `value += step` stalls when step
    // is below half the ulp of value and the same tick repeats 24 times.
    let mut k = (lo / step).ceil();
    let mut out = Vec::new();
    // Hard iteration bound: k + 1.0 also stalls once the ulp of k
    // exceeds 1, and dedup means out.len() may never grow.
    for _ in 0..64 {
        if out.len() >= 24 {
            break;
        }
        let value = k * step;
        if value > hi + step * 1.0e-3 {
            break;
        }
        let snapped = (value / step).round() * step;
        // A snapped zero must be positive — "-0" labels read as a negative
        // axis crossing and f32 renders -0.0 with the sign.
        let snapped = if snapped == 0.0 { 0.0 } else { snapped };
        if snapped >= lo - step * 1.0e-3
            && snapped <= hi + step * 1.0e-3
            // Snapping collapses sub-ulp steps onto one float — dedup like
            // locator_ticks does.
            && out.last().is_none_or(|prev: &f32| (snapped - *prev).abs() > step * 0.25)
        {
            out.push(snapped);
        }
        let next = k + 1.0;
        if next == k || !next.is_finite() {
            break;
        }
        k = next;
    }
    if out.is_empty() {
        vec![if lo == 0.0 { 0.0 } else { lo }]
    } else {
        out
    }
}

/// A short tick label. Display precision is shortest-round-trip precision —
/// adjacent ticks must never collapse onto one misleading label.
pub fn format_tick(value: f32) -> String {
    if !value.is_finite() {
        return String::new();
    }
    let value = if value == 0.0 { 0.0 } else { value };
    if value != 0.0 && (value.abs() < 0.01 || value.abs() >= 1.0e6) {
        format!("{value:e}")
    } else {
        format!("{value}")
    }
}

/// Map a data value into a pixel span. A zero span stays at the start.
pub fn map_span(value: f32, vmin: f32, vmax: f32, start: f32, end: f32) -> f32 {
    let span = vmax - vmin;
    let t = if span.abs() < 1e-12 {
        0.0
    } else {
        ((value - vmin) / span).clamp(0.0, 1.0)
    };
    start + t * (end - start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_at_inverts_a_wide_domain_instead_of_returning_xmin() {
        // ax falls below the old 1e-12 threshold past a span of ~2e12 —
        // hover returned xmin for every pixel.
        let camera = Camera::new(0.0, 1.0e13, 0.0, 1.0);
        let plot = PlotRect {
            x: 0.0,
            y: 0.0,
            w: 1000.0,
            h: 1000.0,
        };
        let [x, _] = camera.data_at(500.0, 500.0, plot, 1000.0, 1000.0);
        assert!((x - 5.0e12).abs() / 5.0e12 < 1.0e-3, "{x}");
    }

    #[test]
    fn data_at_round_trips_with_project() {
        let camera = Camera::new(-3.0, 17.0, 2.0, 9.0);
        let plot = PlotRect {
            x: 40.0,
            y: 30.0,
            w: 200.0,
            h: 100.0,
        };
        let matrix = camera.clip_from_data(plot, 640.0, 480.0);
        for [x, y] in [[-3.0, 2.0], [17.0, 9.0], [7.0, 5.5]] {
            let px = project(matrix, [x, y, 0.0], 640.0, 480.0);
            let back = camera.data_at(px[0], px[1], plot, 640.0, 480.0);
            assert!((back[0] - x).abs() < 1.0e-3, "x {} -> {}", x, back[0]);
            assert!((back[1] - y).abs() < 1.0e-3, "y {} -> {}", y, back[1]);
        }
    }

    #[test]
    fn a_real_small_span_survives_construction() {
        // The 1e-6 floors used to rewrite [0, 1e-9] into a width-one domain
        // and render deep zooms with a span the camera does not hold.
        let camera = Camera::new(0.0, 1.0e-9, 0.0, 1.0);
        assert_eq!(camera.xmin, 0.0);
        assert_eq!(camera.xmax, 1.0e-9);
    }

    #[test]
    fn ticks_are_one_two_five_and_zoom_keeps_the_point() {
        let marks = ticks(0.0, 10.0);
        assert_eq!(marks, vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        let mut camera = Camera::new(0.0, 10.0, 0.0, 10.0);
        let plot = PlotRect {
            x: 10.0,
            y: 20.0,
            w: 80.0,
            h: 40.0,
        };
        let before = project(
            camera.clip_from_data(plot, 100.0, 80.0),
            [5.0, 5.0, 0.0],
            100.0,
            80.0,
        );
        camera.zoom_at(5.0, 5.0, 2.0);
        assert!((camera.xmin - 2.5).abs() < 1.0e-4);
        assert!((camera.xmax - 7.5).abs() < 1.0e-4);
        let matrix = camera.clip_from_data(plot, 100.0, 80.0);
        let after = project(matrix, [5.0, 5.0, 0.0], 100.0, 80.0);
        assert!((before[0] - after[0]).abs() < 1.0e-3);
        assert!((before[1] - after[1]).abs() < 1.0e-3);
        let clip = apply_clip(matrix, 0.0, 0.0, 0.0);
        assert_eq!(clip[2], 0.0);
        let origin = project(
            Camera::new(0.0, 10.0, 0.0, 10.0).clip_from_data(
                PlotRect {
                    x: 0.0,
                    y: 0.0,
                    w: 100.0,
                    h: 80.0,
                },
                100.0,
                80.0,
            ),
            [0.0, 0.0, 0.0],
            100.0,
            80.0,
        );
        assert!((origin[0]).abs() < 1.0e-3);
        assert!((origin[1] - 80.0).abs() < 1.0e-3);
    }

    #[test]
    fn a_wedged_axis_still_zooms_back_out() {
        // Epoch-ms span: zoom until the sub-ulp span collapses — the floor
        // must keep a nonzero window so the next zoom can grow it again.
        let mut camera = Camera::new(1.7e12, 1.7e12 + 1.0e9, 0.0, 10.0);
        for _ in 0..60 {
            camera.zoom_at(1.7e12, 0.0, 1000.0);
        }
        assert!(camera.xmax - camera.xmin > 0.0);
        camera.zoom_at(1.7e12, 0.0, 0.5);
        assert!(camera.xmax - camera.xmin > 0.0);
    }

    #[test]
    fn snapped_zero_ticks_are_positive_and_never_label_minus_zero() {
        let out = ticks(-0.1, 0.5);
        assert!(out.contains(&0.0), "no zero tick: {out:?}");
        for tick in &out {
            if *tick == 0.0 {
                assert!(!tick.is_sign_negative(), "negative zero tick in {out:?}");
            }
            assert_ne!(format_tick(*tick), "-0");
        }
        assert_eq!(format_tick(-0.0), "0");
    }

    #[test]
    fn non_finite_tick_bounds_emit_no_ticks() {
        assert!(ticks(f32::NAN, 1.0).is_empty());
        assert!(ticks(0.0, f32::INFINITY).is_empty());
    }

    #[test]
    fn zoom_in_on_a_nanometre_axis_does_not_blow_outward() {
        // The anti-wedge floor must scale with the axis: a fixed ~1e-7 floor
        // is 100x the whole 1e-9 window, so zooming in jumped the span out.
        let mut camera = Camera::new(0.0, 1.0e-9, 0.0, 1.0);
        camera.zoom_at(5.0e-10, 0.5, 2.0);
        assert!(
            (camera.xmax - camera.xmin - 5.0e-10).abs() < 1.0e-12,
            "span {} after zooming in",
            camera.xmax - camera.xmin
        );
    }

    #[test]
    fn a_sub_ulp_step_does_not_emit_duplicate_ticks() {
        // step=50 on a 1.7e9 axis is below half the ulp — index iteration
        // must not repeat one snapped tick 24 times.
        let out = ticks(1.7e9, 1.7e9 + 200.0);
        let unique: std::collections::HashSet<u32> = out.iter().map(|v| v.to_bits()).collect();
        assert_eq!(unique.len(), out.len(), "duplicate ticks: {out:?}");
    }

    #[test]
    fn nanometer_scale_ticks_cover_the_axis() {
        let out = ticks(0.0, 1.0e-9);
        assert!(out.len() > 1, "ticks collapsed for a small span: {out:?}");
        assert_eq!(out.first(), Some(&0.0));
        assert!((out.last().unwrap() - 1.0e-9).abs() < 1.0e-12);
    }

    #[test]
    fn small_nonzero_tick_labels_keep_significant_digits() {
        for value in [2.0e-6, -4.0e-10] {
            let label = format_tick(value);
            let parsed: f32 = label
                .parse()
                .unwrap_or_else(|_| panic!("unparseable tick label {label:?}"));
            assert!(
                (parsed - value).abs() / value.abs() < 0.1,
                "label {label:?} lost {value}"
            );
        }
        assert_eq!(format_tick(0.0), "0");
    }

    #[test]
    fn adjacent_small_scale_tick_labels_stay_distinct() {
        let labels: Vec<String> = ticks(0.01, 0.02)
            .iter()
            .map(|tick| format_tick(*tick))
            .collect();
        let unique: std::collections::HashSet<&String> = labels.iter().collect();
        assert_eq!(unique.len(), labels.len(), "duplicate labels: {labels:?}");
        assert!(labels.iter().any(|label| label == "0.014"), "{labels:?}");
    }
}
