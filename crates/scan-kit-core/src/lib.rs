//! Domain operations and the tool catalog.
//!
//! The desktop shell and the MCP server call these functions. They do not
//! implement the operations themselves. Session files live in `scan-kit-io`.
//! GPU work lives in `scan-kit-compute`.

mod cloud;
mod config;
mod dose;
mod geometry;
mod plan;
mod plot;
mod ramp;
mod rbe;
mod runner;
mod schema;
mod segment;
mod session;
mod session_log;
mod signal;
mod stats;
mod task;
mod tune;
mod xml_dom;

pub use cloud::{
    cloud_series, contour_bands, contour_in_frame, count_grid, scatter_cloud, scatter_cloud3,
    CloudDraw, CLOUD_BINS,
};
pub use config::{apply_form, config_form};
pub use dose::{
    analytic_on, analytic_volume, bragg_idd, brick_grid, csda_range_mm, dose_film_open,
    dose_film_uv, dose_frame, field_bounds, film_height, gamma_index_norm, gantry_extent,
    line_scale, medium, painted_unit, projected_gamma, protons_from_mu, ray_rgba, ray_value,
    raymarch, resample_linear, robust_high, sample_index, sample_mm, scan_grid, scan_spacing,
    scan_volume, through_wet, trim_number, view_ray_scale, wash_of, water, DoseFrame, LevelSpan,
    McJob, McResult, Medium, PaintChoice, PatientRequest, Pencil, Quantity, RayView, SlabRequest,
    Volume, VolumeScan, Wash, BRICK, FOV_Y,
};
pub use geometry::{IC1_Z_MM, IC2_Z_MM, IC_SEP_MM};
pub use plan::{
    build_plan, dicom_beam_size, parse_pld, plan_catalog, standard_energies, validate_plan,
    ImportSpot, PlanDocument, PlanSource,
};
pub use plot::{
    apply_clip, format_tick, map_span, project, ticks, Camera, Choice, CloudStyle, Control,
    DataTable, Panel, PlotRect, PlotScene, Series, SessionDose, VolumeMark,
};
pub use ramp::{choices, index, is_session, resolve, sample, session, Family, SESSION, VIRIDIS};
pub use rbe::{rbe, rbe_limits, RbeModel, DEFAULT_ALPHA_BETA, RBE_CONSTANT, UNKELBACH_C};
pub use runner::{
    control_button, default_session_zip_path, device_file_url, field_subscribe_key, io_bool,
    io_number, io_text, io_url, normalize_host, parse_host, runner_view, session_download_hint,
    session_zip_dest, COMBINED_STATE, CONTROL_POINT_COUNT, DEFAULT_CONTROL_POINTS,
    DEFAULT_SESSION_ROOT, LOAD_STATE_SUCCESS, POINTS_LOAD_STATE, POINTS_UPLOAD,
    POINTS_UPLOAD_TARGET, POINTS_VALID, SESSION_DIRECTORY, STATE, STATUS_PATHS, TIME_ELAPSED,
};
pub use session_log::{compare_templates, parse_session_log, LayerEvent, SessionLog};
pub use signal::{
    assign_bin_centers, beam_on_mask, box_stats, calibration_factor, coverage_percent,
    dose_error_pct, dose_per_mu, dose_ratio_pct, dvh, g2_ic2_mm, gamma_index, histogram,
    hv_capacitance_pf, hv_delta_v, hv_expected_pf, hv_firmware_flags, hv_step_window, linear_fit,
    median_finite, mip_xy, quantile_edges, radial_mm, remap, remap_g2_raw, remap_g2_raw_reversed,
    remap_g3_raw, remap_g3_raw_reversed, remove_mean, resample_nearest, robust_limits,
    robust_limits_finite, scale_column, sigma_error_pct, splat_gaussians, sums_by_spot_id,
    sums_by_spot_run, time_window, trapz, welch_psd, BoxStats, G2_MM_PER_STRIP, G2_STRIP_CENTER,
    G3_STRIP_CENTER, G3_STRIP_PITCH_MM,
};
pub use stats::{
    finite_minmax, mean_finite, median_unstable, percentile_linear, percentile_nearest,
    reduce_finite, select_ranks, FiniteReduce,
};
pub use tune::{run_tune, tune_catalog, TuneSpots};
pub use xml_dom::{parse_xml, write_xml, Elem};

pub use schema::{
    column_is_integer, column_scale_factor, concept_column_candidates, concept_of,
    normalize_column_name, resolve_column_name, resolve_concept_column, resolve_requested_column,
    timeslice_amplifier_field_columns, ConceptAlias, DerivedSum, CONCEPT_ALIASES, DERIVED_SUMS,
    IC3_QUAD_ZERO_FILL, POSITION_KEY_G2_RAW, POSITION_KEY_G3_RAW,
};
pub use segment::{
    apply_mask, layer_edges, parse_segments, row_mask, scrub_control, scrub_limits,
    segments_control, segments_from, segments_json, time_end, BeamGate, CompareOp, Rank, Segment,
};
pub use session::{
    merge_session_geom, parse_termination_summary_text, valid_session_id, SessionMeta, SummaryDate,
};
pub use task::{
    adapt_chunk, decode_poll, encode_poll, generation_matches, settle, Cancel, Phase, Poll, Report,
};

use serde::Serialize;
use serde_json::{json, Value};

/// Workspace version from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Whether a tool is a single operation or a composition of those operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolKind {
    Granular,
    Workflow,
}

/// One callable operation. The MCP server registers this list as-is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub kind: ToolKind,
}

const TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "scan_kit_version",
        summary: "Return the Scan Kit workspace version.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_health",
        summary: "Report the workspace version and that the tool catalog is non-empty.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_about",
        summary: "Return the About dialog text and the workspace version.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_calibrate",
        summary: "Scale factor that zeros the dose-weighted error of one delivered column.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_dose_error",
        summary: "Percent dose error of delivered values against a target column.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_beam_mask",
        summary: "Beam-on mask from a gate column.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_bin_edges",
        summary: "Quantile bin edges for a numeric column.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_histogram",
        summary: "Histogram counts for a numeric column.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_welch",
        summary: "Welch power spectrum of a 1 kHz timeslice signal.",
        kind: ToolKind::Granular,
    },
];

/// The single Rust version string.
/// Write `bytes` to `path` via a same-directory `.part` sibling and rename —
/// a crash or mid-write failure leaves nothing or the old file, never a
/// truncated export that reads as a successful one.
pub fn atomic_write(path: &std::path::Path, bytes: &[u8]) -> Result<(), String> {
    // pid + sequence — two writers of the same destination must not share a
    // part file, in-process (threads) or across processes.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut part = path.as_os_str().to_os_string();
    part.push(format!(".{}.{}.part", std::process::id(), seq));
    let part = std::path::PathBuf::from(part);
    // Flush the payload before the rename — a crash between write and rename
    // must not leave an empty file wearing the real name.
    let write = std::fs::write(&part, bytes)
        .and_then(|()| std::fs::OpenOptions::new().write(true).open(&part))
        .and_then(|file| file.sync_all())
        .and_then(|()| match std::fs::rename(&part, path) {
            Ok(()) => Ok(()),
            // Windows refuses to rename over an existing destination. Moving the
            // old file aside first keeps it recoverable at every point — a
            // remove+rename gap used to leave neither artifact nor payload when
            // the retry failed.
            Err(err)
                if (err.kind() == std::io::ErrorKind::PermissionDenied
                    || err.kind() == std::io::ErrorKind::AlreadyExists)
                    // A directory named *.csv would rename aside fine and
                    // then lose to remove_file — silently displaced. Only a
                    // real file is movable.
                    && path.is_file() =>
            {
                let mut bak = path.as_os_str().to_os_string();
                bak.push(format!(".{}.{}.bak", std::process::id(), seq));
                let bak = std::path::PathBuf::from(bak);
                std::fs::rename(path, &bak)
                    .and_then(|()| {
                        match std::fs::rename(&part, path) {
                            // A locked .bak must not fail a committed export — the
                            // new file already landed; the stray backup is cosmetic.
                            Ok(()) => {
                                let _ = std::fs::remove_file(&bak);
                                Ok(())
                            }
                            Err(err) => match std::fs::rename(&bak, path) {
                                Ok(()) => Err(err),
                                // The old file must not vanish silently - name
                                // the .bak path so it stays recoverable.
                                Err(restore) => Err(std::io::Error::new(
                                    restore.kind(),
                                    format!(
                                        "{err}; restore failed, previous file kept at {}",
                                        bak.display()
                                    ),
                                )),
                            },
                        }
                    })
                    .inspect_err(|_| {
                        let _ = std::fs::remove_file(&part);
                    })
            }
            Err(err) => Err(err),
        });
    // Failures before the rename stage (disk-full write, dead fsync) used to
    // leak the .part sibling; the inner arms keep their own removes only
    // where an error message needs them.
    let write = write.inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    });
    write.map_err(|err| format!("{}: {err}", path.display()))
}

pub fn version() -> &'static str {
    VERSION
}

/// Tools an MCP client can list and call.
pub fn tools() -> &'static [ToolSpec] {
    TOOLS
}

/// JSON Schema for one core tool.
pub fn tool_input_schema(name: &str) -> Value {
    match name {
        "scan_kit_version" | "scan_kit_health" | "scan_kit_about" => json!({
            "type": "object",
            "properties": {},
            "additionalProperties": false
        }),
        "scan_kit_calibrate" | "scan_kit_dose_error" => json!({
            "type": "object",
            "properties": {
                "target": { "type": "array", "items": { "type": "number" } },
                "delivered": { "type": "array", "items": { "type": "number" } }
            },
            "required": ["target", "delivered"],
            "additionalProperties": false
        }),
        "scan_kit_beam_mask" => json!({
            "type": "object",
            "properties": {
                "gate": { "type": "array", "items": { "type": "number" } }
            },
            "required": ["gate"],
            "additionalProperties": false
        }),
        "scan_kit_bin_edges" | "scan_kit_histogram" => json!({
            "type": "object",
            "properties": {
                "values": { "type": "array", "items": { "type": "number" } },
                "bins": { "type": "integer" }
            },
            "required": ["values"],
            "additionalProperties": false
        }),
        "scan_kit_welch" => json!({
            "type": "object",
            "properties": {
                "values": { "type": "array", "items": { "type": "number" } }
            },
            "required": ["values"],
            "additionalProperties": false
        }),
        _ => json!({ "type": "object", "additionalProperties": false }),
    }
}

fn f32_array(input: &Value, key: &str) -> Result<Vec<f32>, InvokeError> {
    input
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| InvokeError::Message(format!("{key} must be an array of numbers")))?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map(|number| number as f32)
                // 1e40 is a valid JSON number but inf as an f32 — narrowing
                // must reject it instead of feeding NaN math downstream.
                .filter(|number| number.is_finite())
                .ok_or_else(|| {
                    InvokeError::Message(format!("{key} must be an array of finite numbers"))
                })
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VersionReport {
    pub version: &'static str,
}

/// Granular tool `scan_kit_version`.
pub fn scan_kit_version() -> VersionReport {
    VersionReport { version: version() }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HealthReport {
    pub version: &'static str,
    pub catalog_non_empty: bool,
}

/// Workflow tool `scan_kit_health`. Calls [`scan_kit_version`] in process.
pub fn scan_kit_health() -> HealthReport {
    HealthReport {
        version: scan_kit_version().version,
        catalog_non_empty: !tools().is_empty(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AboutReport {
    pub version: &'static str,
    pub title: &'static str,
    pub product_line: String,
    pub description: &'static str,
    pub source_lead: &'static str,
    pub github_label: &'static str,
    pub github_url: &'static str,
    pub maintainer: &'static str,
    pub website_label: &'static str,
    pub website_url: &'static str,
    pub support_lead: &'static str,
    pub support_email: &'static str,
    pub copyright: &'static str,
    pub license_lead: &'static str,
    pub license_label: &'static str,
    pub license_url: &'static str,
    /// Third-party data and assets compiled into the binary. Full license
    /// texts install alongside the app under `licenses/`.
    pub third_party: Vec<ThirdParty>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ThirdParty {
    pub name: &'static str,
    pub license: &'static str,
    pub attribution: &'static str,
}

/// Granular tool `scan_kit_about`. Same sentences as the Python About dialog.
pub fn scan_kit_about() -> AboutReport {
    AboutReport {
        version: version(),
        title: "About Scan Kit",
        product_line: format!("Scan Kit v{}", version()),
        description: "Analysis, plan synthesis, and configuration tuning for pencil-beam scanning session data.",
        source_lead: "Free and open-source software —",
        github_label: "view it on GitHub",
        github_url: "https://github.com/Pyramid-Technical-Consultants/scan-kit",
        maintainer: "Maintained by Pyramid Technical Consultants, Inc.",
        website_label: "www.pyramid.tech",
        website_url: "https://www.pyramid.tech",
        support_lead: "Questions or support:",
        support_email: "support@ptcusa.com",
        copyright: "Copyright © 2026 Pyramid Technical Consultants.",
        license_lead: "Released under the",
        license_label: "MIT License",
        license_url: "https://github.com/Pyramid-Technical-Consultants/scan-kit/blob/main/LICENSE",
        third_party: vec![
            ThirdParty {
                name: "MCsquare — Monte Carlo material, beam, and scanner data",
                license: "Apache-2.0",
                attribution: "© Université catholique de Louvain (UCLouvain), Kevin Souris and IBA s.a.",
            },
            ThirdParty {
                name: "Source Sans 3 — plot and report typeface",
                license: "SIL OFL-1.1",
                attribution: "© 2023 Adobe, Reserved Font Name “Source”",
            },
            ThirdParty {
                name: "Geist — interface typeface",
                license: "SIL OFL-1.1",
                attribution: "© 2024 The Geist Project Authors",
            },
        ],
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvokeError {
    UnknownTool { name: String },
    UnexpectedInput,
    Message(String),
}

impl std::fmt::Display for InvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownTool { name } => write!(f, "unknown tool {name}"),
            Self::UnexpectedInput => write!(f, "this tool takes no arguments"),
            Self::Message(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for InvokeError {}

/// Run a catalog tool. Version, health, and about take no arguments.
pub fn invoke(name: &str, input: &Value) -> Result<Value, InvokeError> {
    if matches!(
        name,
        "scan_kit_version" | "scan_kit_health" | "scan_kit_about"
    ) && !input.is_null()
        && input.as_object().is_none_or(|object| !object.is_empty())
    {
        return Err(InvokeError::UnexpectedInput);
    }
    let value = match name {
        "scan_kit_version" => serde_json::to_value(scan_kit_version()).expect("version report"),
        "scan_kit_health" => serde_json::to_value(scan_kit_health()).expect("health report"),
        "scan_kit_about" => serde_json::to_value(scan_kit_about()).expect("about report"),
        "scan_kit_calibrate" => {
            let target = f32_array(input, "target")?;
            let delivered = f32_array(input, "delivered")?;
            // zip() truncates to the shorter side — a ragged pair would
            // silently score on half the measurement.
            if target.len() != delivered.len() {
                return Err(InvokeError::Message(
                    "target and delivered must have the same length".into(),
                ));
            }
            json!({ "factor": calibration_factor(&target, &delivered) })
        }
        "scan_kit_dose_error" => {
            let target = f32_array(input, "target")?;
            let delivered = f32_array(input, "delivered")?;
            if target.len() != delivered.len() {
                return Err(InvokeError::Message(
                    "target and delivered must have the same length".into(),
                ));
            }
            json!({ "error_pct": dose_error_pct(&delivered, &target) })
        }
        "scan_kit_beam_mask" => {
            let gate = f32_array(input, "gate")?;
            json!({ "beam_on": beam_on_mask(&gate) })
        }
        "scan_kit_bin_edges" => {
            let values = f32_array(input, "values")?;
            let bins = match input.get("bins") {
                None | Some(Value::Null) => 8,
                Some(value) => value
                    .as_f64()
                    .filter(|v| v.fract() == 0.0 && *v >= 0.0 && *v <= u64::MAX as f64)
                    .map(|v| v as usize)
                    .ok_or_else(|| {
                        InvokeError::Message("bins must be a non-negative integer".into())
                    })?,
            };
            json!({ "edges": quantile_edges(&values, bins) })
        }
        "scan_kit_histogram" => {
            let values = f32_array(input, "values")?;
            let bins = match input.get("bins") {
                None | Some(Value::Null) => 16,
                Some(value) => value
                    .as_f64()
                    .filter(|v| v.fract() == 0.0 && *v >= 0.0 && *v <= u64::MAX as f64)
                    .map(|v| v as usize)
                    .ok_or_else(|| {
                        InvokeError::Message("bins must be a non-negative integer".into())
                    })?,
            };
            let (edges, counts) = histogram(&values, bins);
            json!({ "edges": edges, "counts": counts })
        }
        "scan_kit_welch" => {
            let values = f32_array(input, "values")?;
            let (freqs, psd) = welch_psd(&values, 1000.0, 4096, 0.5);
            json!({ "freqs": freqs, "psd": psd })
        }
        _ => {
            return Err(InvokeError::UnknownTool {
                name: name.to_owned(),
            })
        }
    };
    Ok(value)
}

#[cfg(test)]
mod tests {
    #[test]
    fn atomic_write_leaves_no_part_file_and_replaces() {
        let dir = std::env::temp_dir().join(format!("sk-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("out.bin");
        atomic_write(&dest, b"first").unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"first");
        atomic_write(&dest, b"second").unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"second");
        // Part files are uniquely named per call — assert none is left
        // behind under any name.
        assert!(std::fs::read_dir(&dir).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".part")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    use super::*;

    // [req:SK-SFTW-026]
    #[test]
    fn ragged_target_and_delivered_arrays_are_an_error() {
        // zip() would silently score only the shorter side.
        assert!(invoke(
            "scan_kit_calibrate",
            &json!({"target": [1.0, 2.0], "delivered": [1.0]})
        )
        .is_err());
        assert!(invoke(
            "scan_kit_dose_error",
            &json!({"target": [1.0], "delivered": [1.0, 2.0]})
        )
        .is_err());
        assert!(invoke(
            "scan_kit_calibrate",
            &json!({"target": [1.0], "delivered": [1.0]})
        )
        .is_ok());
    }

    // [req:SK-SFTW-029]
    #[test]
    fn sk_req_001_version_is_a_single_string() {
        assert_eq!(version(), VERSION);
        assert_eq!(scan_kit_version().version, version());
        assert!(!version().is_empty());
        assert!(!version().contains(char::is_whitespace));
        assert_eq!(
            invoke("scan_kit_version", &Value::Null).unwrap(),
            serde_json::json!({ "version": VERSION })
        );
    }

    #[test]
    fn sk_req_002_health_uses_version_and_catalog() {
        let health = scan_kit_health();
        assert_eq!(health.version, scan_kit_version().version);
        assert!(health.catalog_non_empty);
        assert!(tools()
            .iter()
            .any(|tool| { tool.name == "scan_kit_version" && tool.kind == ToolKind::Granular }));
        assert!(tools()
            .iter()
            .any(|tool| { tool.name == "scan_kit_health" && tool.kind == ToolKind::Workflow }));
        assert_eq!(
            invoke("scan_kit_health", &serde_json::json!({})).unwrap(),
            serde_json::json!({
                "version": VERSION,
                "catalog_non_empty": true
            })
        );
    }

    // [req:SK-SFTW-029]
    #[test]
    fn sk_req_003_about_includes_version() {
        let about = scan_kit_about();
        assert_eq!(about.version, version());
        assert_eq!(about.product_line, format!("Scan Kit v{}", version()));
        assert!(about.description.contains("pencil-beam scanning"));
        assert_eq!(about.support_email, "support@ptcusa.com");
        assert!(about.copyright.contains("2026"));
        let value = invoke("scan_kit_about", &Value::Null).unwrap();
        assert_eq!(value["version"], version());
        assert_eq!(value["title"], "About Scan Kit");
        assert!(invoke("scan_kit_about", &json!({"extra": true})).is_err());
    }
}
