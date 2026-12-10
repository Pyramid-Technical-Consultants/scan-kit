//! Plan Synthesis: catalog, generation, and the CSV the user saves.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;

use scan_kit_core::{
    build_plan, dicom_beam_size, plan_catalog, scatter_cloud, scatter_cloud3, ImportSpot, Panel,
    PlanDocument, PlanSource, PlotScene, Series,
};
use scan_kit_dicom::read_ion_plan;
use serde_json::{json, Value};

use crate::store::{self, with_store};

pub fn catalog(db: &Path) -> Value {
    let mut catalog = plan_catalog();
    let save_dir = with_store(db, |conn| store::last_plan_save_dir(conn))
        .ok()
        .flatten();
    catalog["save_dir"] = json!(save_dir);
    catalog
}

pub fn synthesize(input: &Value, db: &Path) -> Result<Value, String> {
    // A present-but-blank path is a caller error — silently degrading to
    // preview means the caller thinks a file was written.
    let path = match input.get("path") {
        None | Some(Value::Null) => None,
        Some(value) => match value.as_str().map(str::trim) {
            Some("") | None => return Err("path must be a non-empty string".into()),
            Some(text) => Some(text.to_owned()),
        },
    };
    // Every write lands through write_csv — fail a bad path before the
    // document build, not after a 64-256 MiB plan parse.
    if let Some(path) = &path {
        validate_csv_path(Path::new(path))?;
    }
    if let Some(csv_value) = input.get("csv").filter(|value| !value.is_null()) {
        let Some(csv) = csv_value.as_str() else {
            return Err("csv must be a string".into());
        };
        let path = path.ok_or("path is required")?;
        if !csv.starts_with("#NO,ENERGY(MeV)") {
            return Err("The plan CSV is missing its header.".into());
        }
        write_csv(Path::new(&path), csv, db)?;
        return Ok(json!({ "written": path }));
    }

    let template = match input.get("template") {
        None | Some(Value::Null) => return Err("template is required".into()),
        Some(value) if !value.is_string() => return Err("template must be a string".into()),
        Some(value) => value.as_str().unwrap_or(""),
    };
    let params = input.get("params").cloned().unwrap_or_else(|| json!({}));
    if !params.is_object() {
        return Err("params must be an object".to_owned());
    }
    let mut errors = scan_kit_core::validate_plan(template, &params);
    if template == "dicom_rt_plan" {
        errors.splice(0..0, dicom_path_errors(&text(&params, "dicom_path")));
    } else if template == "iba_pld_plan" {
        errors.splice(0..0, pld_path_errors(&text(&params, "pld_path")));
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }

    let document = match template {
        "dicom_rt_plan" => {
            let plan = read_ion_plan(Path::new(&text(&params, "dicom_path")))?;
            if plan.spots.is_empty() {
                return Err("No planned spots with positive MU found in DICOM plan".into());
            }
            let use_dicom = match params.get("use_dicom_beam_size") {
                None | Some(Value::Null) => true,
                Some(Value::Bool(flag)) => *flag,
                Some(_) => return Err("use_dicom_beam_size must be a boolean".into()),
            };
            let fallback = if use_dicom {
                3.61
            } else {
                match params.get("beam_size_override_mm") {
                    None | Some(Value::Null) => 3.61,
                    Some(value) => value
                        .as_f64()
                        .filter(|v| v.is_finite())
                        .ok_or("beam_size_override_mm must be a finite number")?,
                }
            };
            let spots: Vec<ImportSpot> = plan
                .spots
                .iter()
                .map(|spot| ImportSpot {
                    x: f64::from(spot.x),
                    y: f64::from(spot.y),
                    energy: f64::from(spot.energy),
                    charge: f64::from(spot.charge),
                    beam_size: dicom_beam_size(
                        f64::from(spot.size_x),
                        f64::from(spot.size_y),
                        fallback,
                        use_dicom,
                    ),
                    plan_index: spot.plan_index,
                })
                .collect();
            let label = if plan.label.is_empty() {
                None
            } else {
                Some(plan.label)
            };
            build_plan(template, &params, PlanSource::Ion(&spots), label.as_deref())?
        }
        "iba_pld_plan" => {
            // A PLD is a text spot table — nothing legitimately near 64 MiB.
            let mut file = fs::File::open(text(&params, "pld_path"))
                .map_err(|err| format!("Could not read PLD plan file: {err}"))?;
            let mut raw = String::new();
            std::io::Read::take(&mut file, 64 * 1024 * 1024 + 1)
                .read_to_string(&mut raw)
                .map_err(|err| format!("Could not read PLD plan file: {err}"))?;
            if raw.len() > 64 * 1024 * 1024 {
                return Err("PLD plan file exceeds 64 MiB".into());
            }
            let text = raw.trim_start_matches('\u{feff}');
            build_plan(template, &params, PlanSource::Pld(text), None)?
        }
        _ => build_plan(template, &params, PlanSource::Generate, None)?,
    };

    let written = if let Some(path) = &path {
        write_csv(Path::new(path), &document.csv, db)?;
        Some(path.clone())
    } else {
        None
    };
    Ok(document_json(&document, written))
}

fn document_json(document: &PlanDocument, written: Option<String>) -> Value {
    json!({
    "summary": document.summary,
    "filename": document.filename,
    "columns": document.columns,
    "rows": document.preview,
    "csv": document.csv,
    "written": written,
    })
}

const MARK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
// ponytail: a stratified point cap keeps million-row generated maps responsive;
// raise it with a real level-of-detail path rather than a larger raw upload.
const PREVIEW_SCATTER_CAP: usize = 50_000;

/// Static visual preview of one generated input map. Multi-energy maps use
/// energy as the depth axis; one-layer maps stay planar and histogram spot MU.
pub fn plan_preview_scene(csv_text: &str) -> Result<PlotScene, String> {
    let mut rows = 0usize;
    let (mut xlo, mut xhi) = (f32::MAX, f32::MIN);
    let (mut ylo, mut yhi) = (f32::MAX, f32::MIN);
    let (mut zlo, mut zhi) = (f32::MAX, f32::MIN);
    let mut energies: BTreeMap<u32, (f32, f64)> = BTreeMap::new();
    read_plan_rows(csv_text, |_, x, y, energy, charge| {
        rows += 1;
        if x.is_finite() {
            xlo = xlo.min(x);
            xhi = xhi.max(x);
        }
        if y.is_finite() {
            ylo = ylo.min(y);
            yhi = yhi.max(y);
        }
        if energy.is_finite() {
            zlo = zlo.min(energy);
            zhi = zhi.max(energy);
            let entry = energies.entry(energy.to_bits()).or_insert((energy, 0.0));
            if charge.is_finite() {
                entry.1 += f64::from(charge);
            }
        }
    })?;
    if rows == 0 {
        return Err("the plan CSV has no spot rows".into());
    }

    let multiple = energies.len() > 1;
    let sample_rows = rows.min(PREVIEW_SCATTER_CAP);
    let mut kept = 0usize;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut zs = Vec::new();
    let mut charges = Vec::new();
    read_plan_rows(csv_text, |index, x, y, energy, charge| {
        if kept < sample_rows && index == kept * rows / sample_rows {
            kept += 1;
            if x.is_finite() && y.is_finite() && (!multiple || energy.is_finite()) {
                xs.push(x);
                ys.push(y);
                if multiple {
                    zs.push(energy);
                }
            }
        }
        if !multiple && charge.is_finite() {
            charges.push(charge);
        }
    })?;

    let xylo = xlo.min(ylo);
    let xyhi = xhi.max(yhi);
    let (x0, x1) = padded_extent(xylo, xyhi);
    let series = if multiple {
        vec![scatter_cloud3(xs, ys, zs, Vec::new(), MARK, 2.0)]
    } else {
        vec![scatter_cloud(xs, ys, Vec::new(), MARK, 2.0)]
    };
    let mut cloud = preview_panel(x0, x1, x0, x1, series);
    cloud.x_label = "X (mm)".into();
    cloud.y_label = "Y (mm)".into();
    cloud.equal = !multiple;
    cloud.orbit = multiple;
    if multiple {
        let (lo, hi) = padded_extent(zlo, zhi);
        let (zmin, zmax, _) = crate::analysis::z_orientation(lo, hi, Some("energy"));
        cloud.zmin = zmin;
        cloud.zmax = zmax;
        cloud.z_label = "Energy (MeV)".into();
    }

    let dose = if multiple {
        energy_dose_panel(&energies)
    } else {
        crate::histogram::histogram_panel("Dose (MU)", &[charges.as_slice()], 32, false, None, &[])
    };
    Ok(PlotScene {
        title: "Plan Preview".into(),
        panels: vec![cloud, dose],
        controls: Vec::new(),
        table: None,
        columns: 1,
        column_weights: vec![1.0],
        row_weights: vec![2.0, 1.0],
        side: 0,
        row_splits: Vec::new(),
        volume: scan_kit_core::VolumeMark::default(),
    })
}

fn read_plan_rows(
    csv_text: &str,
    mut row: impl FnMut(usize, f32, f32, f32, f32),
) -> Result<(), String> {
    let mut reader = csv::Reader::from_reader(csv_text.as_bytes());
    let headers = reader
        .headers()
        .map_err(|err| format!("the plan CSV header is unreadable: {err}"))?;
    let at = |want: &str| {
        headers
            .iter()
            .position(|name| scan_kit_core::normalize_column_name(name) == want)
            .ok_or_else(|| format!("the plan CSV is missing {want}"))
    };
    let x_at = at("x_position")?;
    let y_at = at("y_position")?;
    let energy_at = at("energy")?;
    let charge_at = at("charge_req")?;
    for (index, record) in reader.records().enumerate() {
        let record = record.map_err(|err| format!("the plan CSV row is unreadable: {err}"))?;
        let number = |at: usize| {
            record
                .get(at)
                .and_then(|text| text.trim().parse::<f32>().ok())
                .unwrap_or(f32::NAN)
        };
        row(
            index,
            number(x_at),
            number(y_at),
            number(energy_at),
            number(charge_at),
        );
    }
    Ok(())
}

fn padded_extent(lo: f32, hi: f32) -> (f32, f32) {
    if !lo.is_finite() || !hi.is_finite() || hi < lo {
        return (0.0, 1.0);
    }
    if lo == hi {
        let pad = (lo.abs() * f32::EPSILON).max(0.5);
        return ((lo - pad).max(-f32::MAX), (hi + pad).min(f32::MAX));
    }
    let span = f64::from(hi) - f64::from(lo);
    let pad = (span * 0.03).max(1e-4);
    let edge = |value: f64| value.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32;
    (edge(f64::from(lo) - pad), edge(f64::from(hi) + pad))
}

fn preview_panel(xmin: f32, xmax: f32, ymin: f32, ymax: f32, series: Vec<Series>) -> Panel {
    Panel {
        title: String::new(),
        y_label: String::new(),
        x_label: String::new(),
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
    }
}

fn energy_dose_panel(energies: &BTreeMap<u32, (f32, f64)>) -> Panel {
    let mut layers: Vec<(f32, f64)> = energies.values().copied().collect();
    layers.sort_by(|left, right| left.0.total_cmp(&right.0));
    let clamp = |value: f64| value.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32;
    let mut edges = Vec::with_capacity(layers.len() + 1);
    if let (Some(first), Some(second)) = (layers.first(), layers.get(1)) {
        edges.push(clamp(
            f64::from(first.0) - (f64::from(second.0) - f64::from(first.0)) * 0.5,
        ));
    }
    for pair in layers.windows(2) {
        edges.push(clamp((f64::from(pair[0].0) + f64::from(pair[1].0)) * 0.5));
    }
    if let Some(last) = layers.last() {
        let previous = layers.get(layers.len().saturating_sub(2)).unwrap_or(last);
        edges.push(clamp(
            f64::from(last.0) + (f64::from(last.0) - f64::from(previous.0)) * 0.5,
        ));
    }
    let counts: Vec<f32> = layers.iter().map(|(_, dose)| clamp(*dose)).collect();
    let peak = counts.iter().copied().fold(0.0f32, f32::max).max(1.0);
    let mut panel = preview_panel(
        edges.first().copied().unwrap_or(0.0),
        edges.last().copied().unwrap_or(1.0),
        0.0,
        peak * 1.1,
        vec![Series::Bars {
            edges,
            counts,
            color: MARK,
        }],
    );
    panel.x_label = "Energy (MeV)".into();
    panel.y_label = "Dose (MU)".into();
    panel
}

fn validate_csv_path(path: &Path) -> Result<(), String> {
    if !path.is_absolute() {
        return Err("the plan path must be absolute".into());
    }
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("csv"))
    {
        return Err("the plan path must end in .csv".into());
    }
    // Windows refuses DOS device stems even with an extension — writing
    // NUL.csv would discard into the device, not a file.
    if !path
        .file_name()
        .is_some_and(|name| scan_kit_core::valid_session_id(&name.to_string_lossy()))
    {
        return Err("the plan filename is reserved or invalid".into());
    }
    // A bare "map.csv" lands in the process CWD and then stores CWD as the
    // next save's default — the zip-dest check names the same failure. A
    // Prefix-only "C:" parent is the same ambient-CWD destination.
    match path.parent() {
        Some(parent)
            if parent
                .components()
                .any(|c| !matches!(c, std::path::Component::Prefix(_))) =>
        {
            Ok(())
        }
        _ => Err("the plan path must name a directory to write into".into()),
    }
}

fn write_csv(path: &Path, csv: &str, db: &Path) -> Result<(), String> {
    // The csv+path pair crosses the invoke boundary — confine the write to
    // a .csv name or any text becomes an arbitrary file-write primitive.
    validate_csv_path(path)?;
    let Some(parent) = path.parent() else {
        return Err("the plan path must name a directory to write into".into());
    };
    fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    scan_kit_core::atomic_write(path, csv.as_bytes())?;
    if let Some(parent) = path.parent() {
        // Store the resolved directory - a bare "." or a relative parent is
        // not a usable default location for the next save.
        let dir = crate::store::canonical_local(parent);
        if !dir.is_empty() {
            let _ = with_store(db, |conn| store::set_last_plan_save_dir(conn, &dir));
        }
    }
    Ok(())
}

fn dicom_path_errors(path: &str) -> Vec<String> {
    let text = path.trim();
    if text.is_empty() {
        return vec!["Select an RT Ion DICOM plan file (.dcm).".into()];
    }
    let file = Path::new(text);
    if !file.is_file() {
        return vec![format!("DICOM plan file not found: {text}")];
    }
    // No extension check: PACS exports routinely name files by UID.
    // read_ion_plan verifies the DICM preamble and RT-Ion SOP class.
    Vec::new()
}

fn pld_path_errors(path: &str) -> Vec<String> {
    let text = path.trim();
    if text.is_empty() {
        return vec!["Select an IBA PLD plan file (.pld).".into()];
    }
    let file = Path::new(text);
    if !file.is_file() {
        return vec![format!("PLD plan file not found: {text}")];
    }
    match file.extension().and_then(|ext| ext.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("pld") => Vec::new(),
        _ => vec!["Plan file must have a .pld extension.".into()],
    }
}

fn text(params: &Value, key: &str) -> String {
    params
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    // [req:SK-SFTW-046]
    #[test]
    fn a_zero_field_writes_the_export_header_and_remembers_the_folder() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-plan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let db = root.join("store.sqlite");
        let out = root.join("out").join("map.csv");
        let missing = synthesize(
            &json!({
            "template": "dicom_rt_plan",
            "params": { "dicom_path": "missing.dcm", "use_dicom_beam_size": true, "spot_order": "plan_order" },
            "db_path": db
            }),
            &db,
        );
        assert!(missing.unwrap_err().contains("not found"));
        let built = synthesize(
            &json!({
            "template": "zero_field",
            "params": {
            "selected_energies": [250.0, 70.0],
            "spots_per_layer": 1,
            "spot_weight_method": "fixed",
            "spot_weight_mu": 0.02
            },
            "path": out,
            "db_path": db
            }),
            &db,
        )
        .unwrap();
        let csv = fs::read_to_string(&out).unwrap();
        assert!(csv.starts_with(
 "#NO,ENERGY(MeV),CURRENT(A),BEAM_SIZE(mm),X_POSITION(mm),Y_POSITION(mm),CHARGE_REQ(MU),VELOCITY(mm/s)\n"
 ));
        assert!(csv.contains("\n1,250,"));
        assert!(csv.contains("\n2,70,"));
        assert_eq!(built["written"], json!(out.to_string_lossy()));
        let catalog = catalog(&db);
        assert_eq!(
            catalog["save_dir"].as_str().unwrap(),
            crate::store::canonical_local(out.parent().unwrap())
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_plan_path_must_be_a_csv_name() {
        // csv+path crosses the invoke boundary — without the extension check
        // it is an arbitrary file-write primitive.
        let root = std::env::temp_dir().join(format!("scan-kit-csv-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let db = root.join("store.sqlite");
        for bad in ["map.txt", "map", "map.csv.exe"] {
            let target = root.join(bad);
            let err = synthesize(
                &json!({
                "template": "zero_field",
                "params": {
                "selected_energies": [70.0],
                "spots_per_layer": 1,
                "spot_weight_method": "fixed",
                "spot_weight_mu": 0.02
                },
                "path": target,
                "db_path": db
                }),
                &db,
            )
            .unwrap_err();
            assert!(err.contains(".csv"), "{bad}: {err}");
            assert!(!target.exists(), "{bad} should not have been written");
        }
        let _ = fs::remove_dir_all(&root);
    }

    fn preview_csv(energies: &[(f32, f32)]) -> String {
        let mut out = "#NO,ENERGY(MeV),CURRENT(A),BEAM_SIZE(mm),X_POSITION(mm),Y_POSITION(mm),CHARGE_REQ(MU),VELOCITY(mm/s)\n".to_string();
        for (index, (energy, charge)) in energies.iter().enumerate() {
            out.push_str(&format!(
                "{},{energy},1e-9,3.61,{},{},{charge},10\n",
                index + 1,
                index as f32 - 1.0,
                index as f32
            ));
        }
        out
    }

    #[test]
    fn a_multi_energy_preview_orbits_energy_depth_and_sums_dose() {
        let scene =
            plan_preview_scene(&preview_csv(&[(70.0, 0.1), (70.0, 0.2), (150.0, 0.4)])).unwrap();
        assert_eq!(scene.columns, 1);
        assert_eq!(scene.row_weights, vec![2.0, 1.0]);
        let cloud = &scene.panels[0];
        assert!(cloud.orbit);
        assert!(!cloud.equal);
        assert!(cloud.zmin > cloud.zmax);
        assert_eq!(cloud.z_label, "Energy (MeV)");
        assert!(cloud.series.iter().any(|series| matches!(
            series,
            Series::Points { zs, .. } if zs.contains(&150.0)
        )));
        let dose = &scene.panels[1];
        assert_eq!(dose.x_label, "Energy (MeV)");
        assert_eq!(dose.y_label, "Dose (MU)");
        let bars = dose
            .series
            .iter()
            .find_map(|series| match series {
                Series::Bars { counts, .. } => Some(counts),
                _ => None,
            })
            .expect("dose bars");
        assert_eq!(bars.len(), 2);
        assert!((bars[0] - 0.3).abs() < 1e-5, "{bars:?}");
        assert!((bars[1] - 0.4).abs() < 1e-5, "{bars:?}");
    }

    #[test]
    fn a_blank_energy_row_never_reaches_the_depth_axis() {
        // The energies map skips non-finite rows, so with 70 and 150 present
        // the cloud is multi-energy — a blank row must not push NaN into zs
        // or misalign the point columns.
        let csv = "#NO,ENERGY(MeV),CURRENT(A),BEAM_SIZE(mm),X_POSITION(mm),Y_POSITION(mm),CHARGE_REQ(MU),VELOCITY(mm/s)
1,70,1e-9,3.61,0,0,0.1,10
2,,1e-9,3.61,1,1,0.2,10
3,150,1e-9,3.61,2,2,0.4,10
";
        let scene = plan_preview_scene(csv).unwrap();
        let cloud = &scene.panels[0];
        assert!(cloud.orbit);
        let points = cloud
            .series
            .iter()
            .find_map(|series| match series {
                Series::Points { xs, ys, zs, .. } => Some((xs, ys, zs)),
                _ => None,
            })
            .expect("scatter points");
        assert_eq!(points.0.len(), 2, "{:?}", points);
        assert_eq!(points.1.len(), 2);
        assert_eq!(points.2.len(), 2);
        assert!(points.2.iter().all(|z| z.is_finite()), "{:?}", points.2);
    }

    #[test]
    fn a_single_energy_preview_stays_planar_and_histograms_spot_dose() {
        let scene = plan_preview_scene(&preview_csv(&[(70.0, 0.1), (70.0, 0.2)])).unwrap();
        let cloud = &scene.panels[0];
        assert!(!cloud.orbit);
        assert!(cloud.equal);
        assert!(cloud.series.iter().any(|series| matches!(
            series,
            Series::Points { zs, .. } if zs.is_empty()
        )));
        let dose = &scene.panels[1];
        assert_eq!(dose.x_label, "Dose (MU)");
        assert_eq!(dose.y_label, "Probability (%)");
    }

    #[test]
    fn preview_extents_stay_open_at_constant_and_extreme_positions() {
        let (lo, hi) = padded_extent(1e30, 1e30);
        assert!(lo < hi, "{lo}..{hi}");
        let (lo, hi) = padded_extent(-f32::MAX, f32::MAX);
        assert!(lo.is_finite() && hi.is_finite() && lo < hi, "{lo}..{hi}");
    }

    #[test]
    fn a_preview_requires_the_plan_columns() {
        let err = plan_preview_scene("energy,x_position\n70,1\n").unwrap_err();
        assert!(err.contains("missing"), "{err}");
    }

    #[test]
    fn a_non_string_csv_is_an_error_not_a_generate() {
        let err = synthesize(
            &serde_json::json!({"template": "csv_plan", "csv": 3}),
            Path::new("x"),
        )
        .unwrap_err();
        assert!(err.contains("csv must be a string"), "{err}");
    }
}
