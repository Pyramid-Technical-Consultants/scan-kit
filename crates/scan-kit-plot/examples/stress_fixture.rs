//! Writes a binary plot payload for the wasm stress harness. The scene mixes
//! every mark family — polylines, points, bars, a heatmap panel — across two
//! panels so the harness exercises texture staging, glyph rasterization, and
//! the full queue-write surface rather than one trivial path.
//!
//! `cargo run -p scan-kit-plot --example stress_fixture -- <out-path>`

use scan_kit_core::{Panel, PlotScene, Series, VolumeMark};

fn wave(len: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let x = index as f32 * 0.37 + seed;
            (x.sin() * 0.5 + (x * 0.13).cos() * 0.5) * scale
        })
        .collect()
}

// A small cube with a hot core and a ct-ish gradient: big enough to stage a
// real 3D texture and raymarch, small enough that software GL stays fast.
fn dose_cube() -> VolumeMark {
    let side = 32usize;
    let center = (side as f32 - 1.0) / 2.0;
    let mut values = Vec::with_capacity(side * side * side);
    let mut ct = Vec::with_capacity(side * side * side);
    let mut labels = Vec::with_capacity(side * side * side);
    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let dx = x as f32 - center;
                let dy = y as f32 - center;
                let dz = z as f32 - center;
                let r2 = dx * dx + dy * dy + dz * dz;
                values.push((-r2 / 90.0).exp() * 100.0);
                ct.push((x as f32 * 0.4 + z as f32 * 0.1) - 8.0);
                labels.push(u8::from(r2 < 64.0));
            }
        }
    }
    VolumeMark {
        values,
        ct,
        labels,
        shape: [side as u32; 3],
        voxel: 2.0,
        ..VolumeMark::default()
    }
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "fixture.plot".into());
    let xs: Vec<f32> = (0..512).map(|index| index as f32 * 0.5).collect();
    let heat_cols = 96;
    let heat_rows = 64;
    let heat: Vec<f32> = (0..heat_cols * heat_rows)
        .map(|index| {
            let col = (index % heat_cols) as f32;
            let row = (index / heat_cols) as f32;
            (col * 0.11).sin() * (row * 0.07).cos() + (col * row * 0.0013).sin()
        })
        .collect();
    let scene = PlotScene {
        title: "stress".into(),
        panels: vec![
            Panel {
                title: "curves".into(),
                y_label: "dose".into(),
                x_label: "mm".into(),
                xmin: 0.0,
                xmax: 256.0,
                ymin: -1.2,
                ymax: 1.2,
                series: vec![
                    Series::Polyline {
                        xs: xs.clone(),
                        ys: wave(xs.len(), 0.0, 1.0),
                        color: [1.0, 0.4, 0.2, 1.0],
                        thickness: 2.0,
                    },
                    Series::Polyline {
                        xs: xs.clone(),
                        ys: wave(xs.len(), 3.1, 0.8),
                        color: [0.3, 0.8, 1.0, 1.0],
                        thickness: 1.5,
                    },
                    Series::Points {
                        xs: xs.iter().step_by(16).copied().collect(),
                        ys: wave(xs.len(), 0.0, 1.0).into_iter().step_by(16).collect(),
                        color: [1.0, 1.0, 0.3, 1.0],
                        radius: 4.0,
                        times: Vec::new(),
                        zs: Vec::new(),
                    },
                    Series::Bars {
                        edges: (0..33).map(|index| index as f32 * 8.0).collect(),
                        counts: wave(32, 1.7, 0.9),
                        color: [0.6, 0.4, 1.0, 0.7],
                    },
                ],
                x_labels: vec!["mm".into()],
                equal: false,
                orbit: false,
                zmin: 0.0,
                zmax: 0.0,
                z_label: String::new(),
            },
            Panel {
                title: "heat".into(),
                y_label: String::new(),
                x_label: String::new(),
                xmin: 0.0,
                xmax: 1.0,
                ymin: 0.0,
                ymax: 1.0,
                series: vec![Series::heatmap(heat, heat_cols as u32, heat_rows as u32)],
                x_labels: Vec::new(),
                equal: false,
                orbit: false,
                zmin: 0.0,
                zmax: 0.0,
                z_label: String::new(),
            },
        ],
        controls: Vec::new(),
        table: None,
        columns: 1,
        column_weights: Vec::new(),
        row_weights: Vec::new(),
        side: 0,
        row_splits: Vec::new(),
        volume: dose_cube(),
    };
    let bytes = scan_kit_plot::encode_plot(&scene, [0.1, 0.1, 0.1, 1.0], [0.9, 0.9, 0.9, 1.0])
        .expect("fixture scene encodes");
    std::fs::write(&out, &bytes).expect("fixture writes");
    println!("wrote {} bytes to {out}", bytes.len());
}
