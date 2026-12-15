//! Session discovery, the sqlite store, and columnar loads.
//!
//! The desktop shell and the MCP server call these functions. They do not
//! reimplement them.

mod analysis;
mod beam;
mod bins;
pub mod calibration;
mod columns;
mod config;
mod device_scan;
mod discover;
mod histogram;
mod location;
mod marks;
mod mc_tables;
pub mod npz;
pub mod patient_view;
mod phantom;
mod remote;
pub mod report;
mod runner;
pub use runner::DOWNLOAD_BUSY_ERR;
mod session_capture;
mod source;
mod store;
mod synthesis;
mod tables;
pub mod volumetric;
mod workspace;

pub use analysis::{analysis_scene, channel_catalog, load_timeslice_columns};
pub use beam::{beam_record, protons_per_mu, spot_record, BeamModel};
pub use discover::session_directory;
pub use location::{file_uri_path, is_remote_location};
pub use marks::normalize_options;
pub use mc_tables::{csda_range_mm, mc_tables, medium_rho};
pub use store::default_db_path;
pub use store::strip_verbatim;
pub use synthesis::plan_preview_scene;
pub use tables::{
    bind_slice, clear_slice, session_pieces, slice_tail_done, SessionPieces, SliceTake, SLICE_ROWS,
};
pub use volumetric::volumetric;

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use scan_kit_core::{
    merge_session_geom, parse_termination_summary_text, SessionMeta, ToolKind, ToolSpec,
};
use serde_json::{json, Value};

use discover::Discovered;
use store::{
    backfill_blank_notes, data_dirs, delete_missing, delete_missing_exams, ensure_library,
    exam_rows, forget_data_dir, import_legacy, last_main_tab, library_id, library_rows,
    remember_data_dir, set_last_main_tab, set_note, set_selected, upsert_exam, window_geometry,
    with_store,
};

const TOOLS: &[ToolSpec] = &[
    ToolSpec {
        name: "scan_kit_open_library",
        summary: "Discover a data folder or URL, sync the session index, and return the rows.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_set_note",
        summary: "Store one session note in the sqlite index.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_select_sessions",
        summary: "Store the selected session ids, at most five.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_data_dirs",
        summary: "List saved data locations in order.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_read_catalog",
        summary: "Return the combined session and exam catalog.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_forget_data_dir",
        summary: "Remove one saved data location from the catalog.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_load_columns",
        summary: "Load named session columns after alias resolution and the G2 current scale.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_load_timeslice",
        summary: "List device-unit timeslice columns and the input_map energy lookup length.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_channel_catalog",
        summary: "List timeslice channels present for Replay.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_analysis_scene",
        summary: "Build one analysis view scene from the selected sessions.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_plan_catalog",
        summary: "List plan templates and the parameter specs for each.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_synthesize_plan",
        summary: "Build an input map CSV from a plan template.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_config_catalog",
        summary: "List configuration tuning workflows and the remembered config folder.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_config_open",
        summary: "List XML files in a configuration folder.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_config_form",
        summary: "Turn one XML file into an editable form.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_config_apply",
        summary: "Write form edits back into XML text.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_config_save",
        summary: "Save a configuration folder and refresh .md5 sidecars.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_config_tune",
        summary: "Apply one devices.xml tuner to the selected sessions.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_config_diff",
        summary: "Diff the loaded config tree against each selected session's config/.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_config_integrity",
        summary: "Check one XML file against its .md5 sidecar.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_config_hide",
        summary: "Remember whether unused map2map fields are hidden.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_phantom_catalog",
        summary: "List phantom presets, positions, and the remembered DICOM folder.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_phantom_preview",
        summary: "Describe the CT size, layers, spots, and MU of a phantom study.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_write_phantom",
        summary: "Write a synthetic CT, RTSTRUCT, and RT Ion plan into a new folder.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_runner_catalog",
        summary: "Return the remembered RCI host and an idle Plan Runner view.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_runner_connect",
        summary: "Open an mpack session to an RCI and read its status.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_runner_disconnect",
        summary: "Close the Plan Runner session.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_runner_status",
        summary: "Poll the connected RCI and return the operator view.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_runner_upload",
        summary: "Upload an input_map.csv to the connected RCI.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_runner_control",
        summary: "Press Start, Pause, Stop, or Reset on the connected RCI.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_runner_download",
        summary: "Download the latest session folder from the RCI into a zip.",
        kind: ToolKind::Workflow,
    },
    ToolSpec {
        name: "scan_kit_runner_remember",
        summary: "Remember the folder used to browse plan and session files.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_discover_subnet",
        summary: "Scan a CIDR subnet for reachable IGX devices.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_scanners",
        summary: "List, register, or remove MCsquare CT-calibration scanner folders.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_bdls",
        summary: "List, register, or remove machine beam model (BDL) files.",
        kind: ToolKind::Granular,
    },
    ToolSpec {
        name: "scan_kit_associate",
        summary: "Rank library sessions by how well their delivered spots explain a patient plan's beams.",
        kind: ToolKind::Granular,
    },
];

pub fn tools() -> &'static [ToolSpec] {
    TOOLS
}

pub fn tool_input_schema(name: &str) -> Value {
    match name {
        "scan_kit_open_library" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "db_path": { "type": "string" }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        "scan_kit_set_note" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "session_id": { "type": "string" },
                "note": { "type": "string" },
                "db_path": { "type": "string" }
            },
            "required": ["path", "session_id", "note"],
            "additionalProperties": false
        }),
        "scan_kit_select_sessions" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "session_ids": { "type": "array", "items": { "type": "string" }, "maxItems": 5 },
                "db_path": { "type": "string" }
            },
            "required": ["path", "session_ids"],
            "additionalProperties": false
        }),
        "scan_kit_data_dirs" | "scan_kit_read_catalog" => json!({
            "type": "object",
            "properties": {
                "db_path": { "type": "string" }
            },
            "additionalProperties": false
        }),
        "scan_kit_forget_data_dir" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "db_path": { "type": "string" }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        "scan_kit_load_columns" => json!({
            "type": "object",
            "properties": {
                "storage_path": { "type": "string" },
                "session_id": { "type": "string" },
                "columns": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["storage_path", "session_id", "columns"],
            "additionalProperties": false
        }),
        "scan_kit_load_timeslice" | "scan_kit_channel_catalog" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "session_id": { "type": "string" }
            },
            "required": ["path", "session_id"],
            "additionalProperties": false
        }),
        "scan_kit_analysis_scene" => json!({
            "type": "object",
            "properties": {
                "view": { "type": "string" },
                "path": { "type": "string" },
                "session_ids": { "type": "array", "items": { "type": "string" }, "maxItems": 5 },
                "options": { "type": "object" }
            },
            "required": ["view", "path", "session_ids"],
            "additionalProperties": false
        }),
        "scan_kit_plan_catalog" => json!({
            "type": "object",
            "properties": { "db_path": { "type": "string" } },
            "additionalProperties": false
        }),
        "scan_kit_synthesize_plan" => json!({
            "type": "object",
            "properties": {
                "template": { "type": "string" },
                "params": { "type": "object" },
                "path": { "type": "string" },
                "csv": { "type": "string", "description": "Raw plan CSV starting with #NO,ENERGY(MeV)" },
                "db_path": { "type": "string" }
            },
            // The csv+path write mode needs neither template nor params —
            // the handler errors per-branch ("template is required").
            "required": [],
            "additionalProperties": false
        }),
        "scan_kit_config_catalog" => json!({
            "type": "object",
            "properties": {
                "db_path": { "type": "string" }
            },
            "additionalProperties": false
        }),
        "scan_kit_config_open" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "db_path": { "type": "string" },
                "data_dir": { "type": "string" },
                "session_id": { "type": "string" }
            },
            "additionalProperties": false
        }),
        "scan_kit_config_form" | "scan_kit_config_integrity" => json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"],
            "additionalProperties": false
        }),
        "scan_kit_config_apply" => json!({
            "type": "object",
            "properties": {
                "xml": { "type": "string" },
                "form": { "type": "object" }
            },
            "required": ["xml"],
            "additionalProperties": false
        }),
        "scan_kit_config_save" => json!({
            "type": "object",
            "properties": {
                "source": { "type": "string" },
                "dest": { "type": "string" },
                "files": { "type": "array", "items": { "type": "object", "properties": { "rel": { "type": "string" }, "xml": { "type": "string" } }, "required": ["rel", "xml"] } },
                "hide_unused": { "type": "boolean" },
                "db_path": { "type": "string" }
            },
            "required": ["source", "dest", "files"],
            "additionalProperties": false
        }),
        "scan_kit_config_tune" => json!({
            "type": "object",
            "properties": {
                "workflow": { "type": "string" },
                "xml": { "type": "string" },
                "form": { "type": "object" },
                "data_dir": { "type": "string" },
                "session_ids": { "type": "array", "items": { "type": "string" } },
                "params": { "type": "object" }
            },
            "required": ["workflow", "xml", "data_dir", "session_ids"],
            "additionalProperties": false
        }),
        "scan_kit_config_diff" => json!({
            "type": "object",
            "properties": {
                "config_dir": { "type": "string" },
                "file": { "type": "string" },
                "xml": { "type": "string" },
                "form": { "type": "object" },
                "data_dir": { "type": "string" },
                "session_ids": { "type": "array", "items": { "type": "string" } }
            },
            "required": ["config_dir", "data_dir", "session_ids"],
            "additionalProperties": false
        }),
        "scan_kit_config_hide" => json!({
            "type": "object",
            "properties": {
                "hide_unused": { "type": "boolean" },
                "db_path": { "type": "string" }
            },
            "required": ["hide_unused"],
            "additionalProperties": false
        }),
        "scan_kit_phantom_catalog" => json!({
            "type": "object",
            "properties": { "db_path": { "type": "string" } },
            "additionalProperties": false
        }),
        "scan_kit_phantom_preview" => json!({
            "type": "object",
            "properties": { "params": { "type": "object" } },
            "additionalProperties": false
        }),
        "scan_kit_write_phantom" => json!({
            "type": "object",
            "properties": {
                "parent": { "type": "string" },
                "params": { "type": "object" },
                "db_path": { "type": "string" }
            },
            "required": ["parent", "params"],
            "additionalProperties": false
        }),
        "scan_kit_runner_catalog" | "scan_kit_runner_disconnect" => json!({
            "type": "object",
            "properties": { "db_path": { "type": "string" } },
            "additionalProperties": false
        }),
        "scan_kit_runner_connect" => json!({
            "type": "object",
            "properties": {
                "host": { "type": "string" },
                "db_path": { "type": "string" }
            },
            "required": ["host"],
            "additionalProperties": false
        }),
        "scan_kit_runner_status" => json!({
            "type": "object",
            "properties": {
                "has_plan": { "type": "boolean" },
                "dest": { "type": "string" }
            },
            "additionalProperties": false
        }),
        "scan_kit_runner_upload" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "db_path": { "type": "string" }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
        "scan_kit_runner_control" => json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["start", "pause", "stop", "reset"] }
            },
            "required": ["action"],
            "additionalProperties": false
        }),
        "scan_kit_runner_download" => json!({
            "type": "object",
            "properties": {
                "dest": { "type": "string", "description": "A local .zip path" },
                "db_path": { "type": "string" }
            },
            "required": ["dest"],
            "additionalProperties": false
        }),
        "scan_kit_runner_remember" => json!({
            "type": "object",
            "properties": {
                "file_dir": { "type": "string" },
                "db_path": { "type": "string" }
            },
            "required": ["file_dir"],
            "additionalProperties": false
        }),
        "scan_kit_discover_subnet" => json!({
            "type": "object",
            "properties": {
                "subnet": { "type": "string" }
            },
            "required": ["subnet"],
            "additionalProperties": false
        }),
        "scan_kit_scanners" => json!({
            "type": "object",
            "properties": {
                "db_path": { "type": "string" },
                "action": { "type": "string", "enum": ["list", "add", "remove"] },
                "folder": { "type": "string" }
            },
            "required": ["action"],
            "additionalProperties": false
        }),
        "scan_kit_bdls" => json!({
            "type": "object",
            "properties": {
                "db_path": { "type": "string" },
                "action": { "type": "string", "enum": ["list", "add", "remove"] },
                "file": { "type": "string" }
            },
            "required": ["action"],
            "additionalProperties": false
        }),
        "scan_kit_associate" => json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "study": { "type": "string" },
                "session_ids": { "type": "array", "items": { "type": "string" } },
                "db_path": { "type": "string" }
            },
            "required": ["path", "study", "session_ids"],
            "additionalProperties": false
        }),
        // session_storage_paths/trash_session are dispatched but not in
        // TOOLS — desktop-only via forward!, so the restrictive fallback
        // schema (which forbids their required args) never validates them.
        _ => json!({ "type": "object", "additionalProperties": false }),
    }
}

#[derive(Debug)]
pub enum InvokeError {
    UnknownTool { name: String },
    Message(String),
}

impl std::fmt::Display for InvokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownTool { name } => write!(f, "unknown tool {name}"),
            Self::Message(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for InvokeError {}

pub fn invoke(name: &str, input: &Value) -> Result<Value, InvokeError> {
    if !input.is_null() && !input.is_object() {
        // A non-object args payload would silently default every arg —
        // callers get success for input they never intended.
        return Err(InvokeError::Message("args must be an object".into()));
    }
    match name {
        "scan_kit_open_library" => {
            let path = required_str(input, "path")?;
            let db = database_path(input)?;
            open_library(&db, Path::new(path)).map_err(InvokeError::Message)
        }
        "scan_kit_set_note" => {
            let path = required_str(input, "path")?;
            let session_id = required_str(input, "session_id")?;
            let note = required_str(input, "note")?;
            let db = database_path(input)?;
            let root = library_root(path).map_err(InvokeError::Message)?;
            // Prefetch the legacy JSON before STORE_LOCK — a stalled share
            // must not hold the process mutex. Remote roots (smb included)
            // have no local legacy tree: the canonical URL is not a path,
            // and import_legacy is gated off for them inside the store.
            let legacy = (!location::is_remote_location(&root))
                .then(|| store::legacy_files(Path::new(&root)));
            with_store(&db, |conn| {
                set_note(conn, &root, session_id, note, legacy.as_ref())
            })
            .map_err(InvokeError::Message)?;
            Ok(json!({ "session_id": session_id, "note": note.trim() }))
        }
        "scan_kit_session_storage_paths" => {
            let path = required_str(input, "path")?;
            let session_id = required_str(input, "session_id")?;
            let root = library_root(path).map_err(InvokeError::Message)?;
            let paths =
                location::session_storage_paths(&root, session_id).map_err(InvokeError::Message)?;
            Ok(json!({ "paths": paths }))
        }
        "scan_kit_trash_session" => {
            let path = required_str(input, "path")?;
            let session_id = required_str(input, "session_id")?;
            let db = database_path(input)?;
            // Remote storage IO runs outside STORE_LOCK — the lock covers
            // only the row removal when the delete succeeds.
            let root = library_root(path).map_err(InvokeError::Message)?;
            let paths =
                location::session_storage_paths(&root, session_id).map_err(InvokeError::Message)?;
            let errors = location::delete_storage(&root, &paths).map_err(InvokeError::Message)?;
            // A session whose files are still on disk keeps its row —
            // note/selection/hidden survive the failed delete. Nothing
            // found at all is not a successful delete either.
            if errors.is_empty() && !paths.is_empty() {
                let legacy = (!location::is_remote_location(&root))
                    .then(|| store::legacy_files(Path::new(&root)));
                with_store(&db, |conn| {
                    let lib_id = store::prepare_library(conn, &root, legacy.as_ref())?;
                    store::delete_session(conn, lib_id, session_id)
                })
                .map_err(InvokeError::Message)?;
            }
            Ok(json!({ "removed": paths.len() - errors.len(), "errors": errors }))
                .map_err(InvokeError::Message)
        }
        "scan_kit_select_sessions" => {
            let path = required_str(input, "path")?;
            let session_ids = required_strings(input, "session_ids")?;
            let db = database_path(input)?;
            let root = library_root(path).map_err(InvokeError::Message)?;
            let legacy = (!location::is_remote_location(&root))
                .then(|| store::legacy_files(Path::new(&root)));
            with_store(&db, |conn| {
                let stored = set_selected(conn, &root, &session_ids, legacy.as_ref())?;
                Ok(json!({ "session_ids": stored }))
            })
            .map_err(InvokeError::Message)
        }
        "scan_kit_data_dirs" => {
            let db = database_path(input)?;
            with_store(&db, |conn| data_dirs(conn))
                .map(|dirs| json!(dirs))
                .map_err(InvokeError::Message)
        }
        "scan_kit_read_catalog" => {
            let db = database_path(input)?;
            with_store(&db, |conn| publish_catalog(conn)).map_err(InvokeError::Message)
        }
        "scan_kit_forget_data_dir" => {
            let path = required_str(input, "path")?;
            let db = database_path(input)?;
            // canonical_root, not library_root: forgetting a dead path is the point.
            let root = location::canonical_root(path).map_err(InvokeError::Message)?;
            let result = with_store(&db, |conn| {
                forget_data_dir(conn, &root)?;
                publish_catalog(conn)
            })
            .map_err(InvokeError::Message);
            // The cache wipe waits on the remote COPY lock — keep it out of
            // STORE_LOCK or every store call stalls for the copy budget.
            if result.is_ok() {
                location::drop_sessions(&root);
            }
            result
        }
        "scan_kit_load_columns" => {
            let storage = required_str(input, "storage_path")?;
            let session_id = required_str(input, "session_id")?;
            let columns = required_strings(input, "columns")?;
            columns::load_columns(Path::new(storage), session_id, &columns)
                .map_err(InvokeError::Message)
        }
        "scan_kit_load_timeslice" => {
            let path = required_str(input, "path")?;
            let session_id = required_str(input, "session_id")?;
            let storage = Path::new(path);
            require_session(storage, session_id, path)?;
            Ok(load_timeslice_columns(storage, session_id))
        }
        "scan_kit_channel_catalog" => {
            let path = required_str(input, "path")?;
            let session_id = required_str(input, "session_id")?;
            let storage = Path::new(path);
            require_session(storage, session_id, path)?;
            Ok(json!({ "channels": channel_catalog(storage, session_id) }))
        }
        "scan_kit_analysis_scene" => {
            let view = required_str(input, "view")?;
            let path = required_str(input, "path")?;
            let session_ids = required_strings(input, "session_ids")?;
            let mut options = match input.get("options") {
                // null means "defaults" to JSON callers; a scalar does not.
                Some(value) if value.is_null() => json!({}),
                Some(value) if !value.is_object() => {
                    return Err(InvokeError::Message("options must be an object".into()));
                }
                Some(value) => value.clone(),
                None => json!({}),
            };
            normalize_options(&mut options);
            let scene = analysis_scene(view, Path::new(path), &session_ids, &options)
                .map_err(InvokeError::Message)?;
            serde_json::to_value(scene).map_err(|err| InvokeError::Message(err.to_string()))
        }
        "scan_kit_plan_catalog" => {
            let db = database_path(input)?;
            Ok(synthesis::catalog(&db))
        }
        "scan_kit_synthesize_plan" => {
            let db = database_path(input)?;
            synthesis::synthesize(input, &db).map_err(InvokeError::Message)
        }
        "scan_kit_config_catalog" => {
            let db = database_path(input)?;
            Ok(config::catalog(&db))
        }
        "scan_kit_config_open" => {
            let db = database_path(input)?;
            let path = optional_str(input, "path")?;
            let data_dir = optional_str(input, "data_dir")?;
            let session_id = optional_str(input, "session_id")?;
            config::open_folder(&db, path, data_dir, session_id).map_err(InvokeError::Message)
        }
        "scan_kit_config_form" => {
            let path = required_str(input, "path")?;
            config::read_form(Path::new(path)).map_err(InvokeError::Message)
        }
        "scan_kit_config_apply" => {
            let xml = required_str(input, "xml")?;
            let form = object_arg(input, "form")?;
            config::apply(xml, &form).map_err(InvokeError::Message)
        }
        "scan_kit_config_save" => {
            let db = database_path(input)?;
            let source = required_str(input, "source")?;
            let dest = required_str(input, "dest")?;
            let files = input
                .get("files")
                .cloned()
                .ok_or_else(|| InvokeError::Message("files is required".into()))?;
            let hide =
                match input.get("hide_unused") {
                    None | Some(Value::Null) => None,
                    Some(value) => Some(value.as_bool().ok_or_else(|| {
                        InvokeError::Message("hide_unused must be a bool".into())
                    })?),
                };
            config::save_folder(&db, Path::new(source), Path::new(dest), &files, hide)
                .map_err(InvokeError::Message)
        }
        "scan_kit_config_tune" => config::tune(input).map_err(InvokeError::Message),
        "scan_kit_config_diff" => config::diff(input).map_err(InvokeError::Message),
        "scan_kit_config_integrity" => {
            let path = required_str(input, "path")?;
            Ok(config::integrity(Path::new(path)))
        }
        "scan_kit_config_hide" => {
            let db = database_path(input)?;
            let hide = match input.get("hide_unused") {
                None | Some(Value::Null) => {
                    return Err(InvokeError::Message("hide_unused is required".into()));
                }
                Some(value) => value
                    .as_bool()
                    .ok_or_else(|| InvokeError::Message("hide_unused must be a bool".into()))?,
            };
            config::set_hide_unused(&db, hide).map_err(InvokeError::Message)
        }
        "scan_kit_phantom_catalog" => {
            let db = database_path(input)?;
            Ok(phantom::catalog(&db))
        }
        "scan_kit_phantom_preview" => {
            let params = object_arg(input, "params")?;
            phantom::preview(&params).map_err(InvokeError::Message)
        }
        "scan_kit_write_phantom" => {
            let db = database_path(input)?;
            let parent = required_str(input, "parent")?;
            // Schema marks params required — a missing object must not
            // mint a full default study.
            let params = match input.get("params") {
                Some(value) if value.is_object() => value.clone(),
                _ => {
                    return Err(InvokeError::Message("params must be an object".into()));
                }
            };
            phantom::write(Path::new(parent), &params, &db).map_err(InvokeError::Message)
        }
        "scan_kit_runner_catalog" => {
            let db = database_path(input)?;
            Ok(runner::catalog(&db))
        }
        "scan_kit_runner_connect" => {
            let db = database_path(input)?;
            let host = required_str(input, "host")?;
            runner::connect(&db, host).map_err(InvokeError::Message)
        }
        "scan_kit_runner_disconnect" => {
            let db = database_path(input)?;
            runner::disconnect();
            Ok(runner::catalog(&db))
        }
        "scan_kit_runner_status" => {
            let has_plan = match input.get("has_plan") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(flag)) => *flag,
                Some(_) => return Err(InvokeError::Message("has_plan must be a boolean".into())),
            };
            let dest = optional_str(input, "dest")?.unwrap_or("");
            runner::read_status(has_plan, dest).map_err(InvokeError::Message)
        }
        "scan_kit_runner_upload" => {
            let db = database_path(input)?;
            let path = required_str(input, "path")?;
            runner::upload(&db, Path::new(path)).map_err(InvokeError::Message)
        }
        "scan_kit_runner_control" => {
            let action = required_str(input, "action")?;
            runner::control(action).map_err(InvokeError::Message)
        }
        "scan_kit_runner_download" => {
            let db = database_path(input)?;
            let dest = required_str(input, "dest")?;
            runner::download(&db, dest).map_err(InvokeError::Message)
        }
        "scan_kit_runner_remember" => {
            let db = database_path(input)?;
            let dir = required_str(input, "file_dir")?;
            runner::remember_dir(&db, dir).map_err(InvokeError::Message)
        }
        "scan_kit_discover_subnet" => {
            let subnet = required_str(input, "subnet")?;
            device_scan::scan_subnet(subnet).map_err(InvokeError::Message)
        }
        "scan_kit_scanners" => {
            let db = database_path(input)?;
            let action = required_str(input, "action")?;
            scanners(&db, action, optional_str(input, "folder")?).map_err(InvokeError::Message)
        }
        "scan_kit_bdls" => {
            let db = database_path(input)?;
            let action = required_str(input, "action")?;
            bdls(&db, action, optional_str(input, "file")?).map_err(InvokeError::Message)
        }
        "scan_kit_associate" => {
            let path = required_str(input, "path")?;
            let study_path = required_str(input, "study")?;
            let session_ids = required_strings(input, "session_ids")?;
            let root = library_root(path).map_err(InvokeError::Message)?;
            let study =
                scan_kit_dicom::load_study(Path::new(study_path)).map_err(InvokeError::Message)?;
            let rows = patient_view::associate(Path::new(&root), &study, &session_ids);
            Ok(json!({
                "suggestions": rows
                    .iter()
                    .map(|row| json!({
                        "session_id": row.session_id,
                        "beam": row.beam + 1,
                        "explained": row.explained,
                        "spots": row.spots,
                        "position_rms": row.position_rms,
                    }))
                    .collect::<Vec<_>>()
            }))
        }
        _ => Err(InvokeError::UnknownTool {
            name: name.to_owned(),
        }),
    }
}

fn scanners(db: &Path, action: &str, folder: Option<&str>) -> Result<Value, String> {
    let stored: Vec<(String, String)> = match action {
        "add" => {
            let folder = folder.ok_or("scanner folder required")?;
            // "" would resolve against the process CWD and register it.
            if folder.trim().is_empty() {
                return Err("scanner folder required".into());
            }
            // File IO outside STORE_LOCK — resolve before taking it.
            let calibration = calibration::CtCalibration::resolve(folder)?;
            store::with_store(db, |conn| {
                conn.execute_batch("BEGIN IMMEDIATE")
                    .map_err(|err| err.to_string())?;
                let result = (|| {
                    let mut list = store::scanners(conn)?;
                    let key = folder.trim_end_matches(['/', '\\']);
                    if !list
                        .iter()
                        .any(|(_, existing)| existing.trim_end_matches(['/', '\\']) == key)
                    {
                        list.push((calibration.name.clone(), folder.to_owned()));
                        store::set_scanners(conn, &list)?;
                    }
                    Ok::<_, String>(list)
                })();
                match result {
                    Err(err) => {
                        let _ = conn.execute_batch("ROLLBACK");
                        Err(err)
                    }
                    Ok(list) => {
                        conn.execute_batch("COMMIT")
                            .map_err(|err| err.to_string())?;
                        Ok(list)
                    }
                }
            })?
        }
        "remove" => {
            let folder = folder.ok_or("scanner folder required")?;
            if folder.trim().is_empty() {
                return Err("scanner folder required".into());
            }
            store::with_store(db, |conn| {
                conn.execute_batch("BEGIN IMMEDIATE")
                    .map_err(|err| err.to_string())?;
                let result = (|| {
                    let key = folder.trim_end_matches(['/', '\\']);
                    let list: Vec<(String, String)> = store::scanners(conn)?
                        .into_iter()
                        .filter(|(_, existing)| existing.trim_end_matches(['/', '\\']) != key)
                        .collect();
                    store::set_scanners(conn, &list)?;
                    Ok::<_, String>(list)
                })();
                match result {
                    Err(err) => {
                        let _ = conn.execute_batch("ROLLBACK");
                        Err(err)
                    }
                    Ok(list) => {
                        conn.execute_batch("COMMIT")
                            .map_err(|err| err.to_string())?;
                        Ok(list)
                    }
                }
            })?
        }
        "list" => store::with_store(db, |conn| store::scanners(conn))?,
        other => return Err(format!("unknown scanners action {other}")),
    };
    let mut entries = Vec::new();
    for (label, folder) in stored {
        // Digest reads files — outside the lock.
        // An unresolvable folder must not masquerade as a real digest —
        // the empty string is indistinguishable from one downstream.
        let digest = calibration::CtCalibration::resolve(&folder)
            .map(|calibration| Value::String(calibration.digest()))
            .unwrap_or(Value::Null);
        entries.push(json!({ "label": label, "folder": folder, "digest": digest }));
    }
    Ok(json!({ "scanners": entries }))
}

fn bdls(db: &Path, action: &str, file: Option<&str>) -> Result<Value, String> {
    let stored: Vec<(String, String)> = match action {
        "add" => {
            let file = file.ok_or("beam model file required")?;
            if file.trim().is_empty() {
                return Err("beam model file required".into());
            }
            // Validation reads the file outside STORE_LOCK — an unparseable
            // or physics-empty BDL never reaches the list.
            let model = beam::BeamModel::read(Path::new(file))?;
            let _ = model;
            let label = Path::new(file)
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
                .filter(|stem| !stem.is_empty())
                .ok_or("beam model file required")?;
            store::with_store(db, |conn| {
                conn.execute_batch("BEGIN IMMEDIATE")
                    .map_err(|err| err.to_string())?;
                let result = (|| {
                    let mut list = store::bdls(conn)?;
                    if !list.iter().any(|(_, existing)| existing == file) {
                        list.push((label, file.to_owned()));
                        store::set_bdls(conn, &list)?;
                    }
                    Ok::<_, String>(list)
                })();
                match result {
                    Err(err) => {
                        let _ = conn.execute_batch("ROLLBACK");
                        Err(err)
                    }
                    Ok(list) => {
                        conn.execute_batch("COMMIT")
                            .map_err(|err| err.to_string())?;
                        Ok(list)
                    }
                }
            })?
        }
        "remove" => {
            let file = file.ok_or("beam model file required")?;
            if file.trim().is_empty() {
                return Err("beam model file required".into());
            }
            store::with_store(db, |conn| {
                conn.execute_batch("BEGIN IMMEDIATE")
                    .map_err(|err| err.to_string())?;
                let result = (|| {
                    let list: Vec<(String, String)> = store::bdls(conn)?
                        .into_iter()
                        .filter(|(_, existing)| existing != file)
                        .collect();
                    store::set_bdls(conn, &list)?;
                    Ok::<_, String>(list)
                })();
                match result {
                    Err(err) => {
                        let _ = conn.execute_batch("ROLLBACK");
                        Err(err)
                    }
                    Ok(list) => {
                        conn.execute_batch("COMMIT")
                            .map_err(|err| err.to_string())?;
                        Ok(list)
                    }
                }
            })?
        }
        "list" => store::with_store(db, |conn| store::bdls(conn))?,
        other => return Err(format!("unknown bdls action {other}")),
    };
    let mut entries = Vec::new();
    for (label, file) in stored {
        // A file that no longer parses reads as a null digest rather than
        // masquerading as valid downstream.
        let digest = std::fs::read_to_string(&file)
            .ok()
            .filter(|text| beam::BeamModel::parse(text).is_ok())
            .map(|text| Value::String(patient_view::digest16(text.as_bytes())))
            .unwrap_or(Value::Null);
        entries.push(json!({ "label": label, "file": file, "digest": digest }));
    }
    Ok(json!({ "bdls": entries }))
}

/// Copy the connected session into `dest`, calling `keep` after each file.
pub fn copy_runner(dest: &str, keep: &mut dyn FnMut(u64, u64) -> bool) -> Result<Value, String> {
    runner::download_with(&default_db_path(), dest, keep)
}

/// Where the desktop shell appends panics, beside the store.
pub fn crash_log_path() -> PathBuf {
    default_db_path().with_file_name("crash.log")
}

pub fn read_window_geometry() -> Result<Value, String> {
    with_store(&default_db_path(), |conn| window_geometry(conn))
}

pub fn write_window_geometry(width: i32, height: i32, x: i32, y: i32) -> Result<(), String> {
    with_store(&default_db_path(), |conn| {
        store::set_window_geometry(conn, width, height, x, y)
    })
}

pub fn read_last_main_tab() -> Result<Option<String>, String> {
    with_store(&default_db_path(), |conn| last_main_tab(conn))
}

pub fn write_last_main_tab(tab: &str) -> Result<(), String> {
    with_store(&default_db_path(), |conn| set_last_main_tab(conn, tab))
}

/// `invoke` with a cooperative cancel flag — only `scan_kit_open_library`
/// polls it today (it feeds index_library's `keep`); other tools pass
/// straight through. Used by the MCP server to honour client cancels.
pub fn invoke_flag(
    name: &str,
    input: &Value,
    flag: &std::sync::atomic::AtomicBool,
) -> Result<Value, InvokeError> {
    if name == "scan_kit_open_library" {
        let path = required_str(input, "path")?;
        let db = database_path(input)?;
        return index_library(&db, Path::new(path), &mut |_, _, _| {
            !flag.load(std::sync::atomic::Ordering::Relaxed)
        })
        .map_err(InvokeError::Message);
    }
    invoke(name, input)
}

/// Workflow `scan_kit_open_library`. Discovers, syncs the index, and returns rows.
pub fn open_library(db: &Path, data_dir: &Path) -> Result<Value, String> {
    index_library(db, data_dir, &mut |_, _, _| true)
}

/// Same index as [`open_library`], publishing `done`, `total`, and the rows so far.
///
/// `keep` returns false to roll the index back. The final value is still the committed rows.
pub fn index_library(
    db: &Path,
    data_dir: &Path,
    keep: &mut dyn FnMut(u64, u64, Option<&Value>) -> bool,
) -> Result<Value, String> {
    // File and network IO run outside STORE_LOCK — a remote library can take
    // minutes and must not stall every other store call behind it. The lock
    // covers the short DB sections only.
    let spec = data_dir.to_string_lossy();
    let (root, opened) = location::open_root(&spec)?;
    let conn = &mut store::open_connection(db)?;
    // A forget_data_dir that lands during the walk must not be resurrected
    // by this index's commit — remember whether the root was registered
    // before the scan started; first-time adds are absent at both reads.
    let (was_member, zip_cache, trash_mark) = store::locked(|| {
        let member = data_dirs(conn)?.iter().any(|dir| dir == &root);
        let zips = if matches!(opened, location::Opened::Local(_)) {
            store::cached_zips(conn, &root)?
        } else {
            Default::default()
        };
        // Same snapshot discipline as was_member: a scan_kit_trash_session
        // that lands during the walk must not be resurrected by this scan's
        // commit — tombstone rowids past this mark postdate the snapshot.
        let mark = store::trash_watermark(conn, &root)?;
        Ok((member, zips, mark))
    })?;
    let mut found = match &opened {
        location::Opened::Local(path) => {
            discover::discover_with_cache(path, &zip_cache, &mut |done, total| {
                keep(done, total, None)
            })?
        }
        location::Opened::Remote(url) => {
            location::discover_remote(url, &mut |done, total| keep(done, total, None))?
        }
    };
    // Remote fingerprints stat each session over a fresh connection —
    // compute them before STORE_LOCK so the write tx below stays short.
    let total = found.entries.len() as u64;
    let is_local = matches!(opened, location::Opened::Local(_));
    let mut fingerprints = compute_fingerprints(&found.entries, is_local, total, keep)?;
    let mut places = found
        .entries
        .iter()
        .map(|entry| {
            (
                entry.session_id.clone(),
                entry.storage_path.to_string_lossy().into_owned(),
            )
        })
        .collect::<Vec<_>>();
    let exams = found.exams;
    let skipped = found.skipped;
    let walk_failed = found.walk_failed;
    let (lib_id, pending) = store::locked(|| {
        // Two phases: the write transaction covers the row-sync decisions only.
        // hydrate does file/network IO — inside the transaction a remote
        // library could hold the write lock for minutes and every other
        // process's write (a note, window geometry) would hit busy_timeout.
        // record_meta afterwards commits in batches, and a checked=0 row
        // left by a cancel rehydrates on the next sync.
        // Immediate like the scanner paths — a future SELECT-first edit must
        // not reopen the read-modify-write window this transaction closes.
        let tx = conn
            .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
            .map_err(|err| err.to_string())?;
        // ensure_library only — import_legacy/backfill read legacy JSON off
        // disk and must not hold the write lock while a share stalls.
        let lib_id = ensure_library(&tx, &root)?;
        // A forget_data_dir that landed during the walk must not be
        // re-registered by this commit — roll the whole sync back.
        if was_member && !data_dirs(&tx)?.iter().any(|dir| dir == &root) {
            return Err("cancelled".into());
        }
        // A trash committed after the snapshot must win over this scan —
        // sync_entries would otherwise upsert the trashed session back into
        // the catalog with its files already gone.
        let resurrecting = store::trash_resurrections(&tx, lib_id, &found.entries, trash_mark)?;
        if !resurrecting.is_empty() {
            // entries and fingerprints are positional pairs — dropping an
            // entry without its fingerprint would shift every later session
            // onto the wrong size/mtime and poison the hydration decisions.
            let mut index = 0;
            let mut kept = Vec::new();
            found.entries.retain(|entry| {
                let fp = fingerprints[index];
                index += 1;
                if resurrecting.contains(&entry.session_id) {
                    return false;
                }
                kept.push(fp);
                true
            });
            fingerprints = kept;
            places.retain(|(session_id, _)| !resurrecting.contains(session_id));
        }
        let ids = places
            .iter()
            .map(|(session_id, _)| session_id.clone())
            .collect::<HashSet<_>>();
        if !walk_failed {
            // A partial listing must not look like every session was deleted.
            delete_missing(&tx, lib_id, &ids)?;
        }
        let exam_ids = exams
            .iter()
            .map(|exam| exam.study_uid.clone())
            .collect::<HashSet<_>>();
        if !walk_failed {
            delete_missing_exams(&tx, lib_id, &exam_ids)?;
        }
        for exam in &exams {
            upsert_exam(&tx, lib_id, exam)?;
        }
        remember_data_dir(&tx, &root)?;
        let pending = store::sync_entries(&tx, lib_id, &found.entries, &fingerprints)?;
        tx.commit().map_err(|err| err.to_string())?;
        Ok((lib_id, pending))
    })?;
    // Refresh the recorded bindings now, not only after the hydrate loop -
    // a cancel or error below used to leave new storage_paths committed
    // while the in-memory maps still resolved the old locations.
    // Binding replace + catalog publish inside one locked section so a
    // forget_data_dir on a peer connection cannot interleave between the
    // drop and the publish.
    store::locked(|| {
        // Same race, second window: a forget between the commit and this
        // publish must not repopulate bindings nothing will clear again.
        if was_member && !data_dirs(conn)?.iter().any(|dir| dir == &root) {
            return Err("cancelled".into());
        }
        location::replace_sessions(&root, &places, !walk_failed);
        refresh_catalog_bindings(conn)
    })?;
    // Both read legacy JSON off disk — autocommit after commit so a
    // stalled share can't sit inside the write lock. Fill-blanks only and
    // replayed on every scan, so a corrupt legacy file must not fail the
    // committed scan or skip the publish above: demote to retry-next-scan.
    // Prefetch the legacy JSON before the locked apply — same stalled-
    // share rule as the invoke arms.
    // smb:// opens as Opened::Local too, but `root` stays the URL — the
    // walkable path is the UNC inside Opened. Reading legacy JSON off the
    // URL string finds nothing and stamps the done-flags anyway.
    if let location::Opened::Local(dir) = &opened {
        let legacy = store::legacy_files(dir);
        store::locked(|| {
            let _ = import_legacy(conn, lib_id, dir, Some(&legacy));
            let _ = backfill_blank_notes(conn, lib_id, legacy.notes());
            Ok(())
        })?;
    }
    if !keep(0, total, None) {
        return Err("cancelled".into());
    }
    if pending.is_empty() {
        if total > 0 && !keep(total, total, None) {
            return Err("cancelled".into());
        }
    } else if is_local {
        let mut last_preview = Instant::now();
        let mut hydrated = 0u64;
        let cached_count = total.saturating_sub(pending.len() as u64);
        for chunk in pending.chunks(64) {
            let results = hydrate_local_chunk(&found.entries, &fingerprints, chunk);
            store::locked(|| {
                let batch: Vec<(&Discovered, Option<SessionMeta>, bool, Option<(i64, i64)>)> =
                    chunk
                        .iter()
                        .zip(results)
                        .map(|(&idx, (meta, readable))| {
                            (&found.entries[idx], meta, readable, fingerprints[idx])
                        })
                        .collect();
                store::record_meta_batch(conn, lib_id, &batch)
            })?;
            hydrated += chunk.len() as u64;
            let done = (cached_count + hydrated).min(total);
            let preview = if done < total && last_preview.elapsed() >= Duration::from_millis(250) {
                last_preview = Instant::now();
                // ponytail: preview rows keep raw session_id folder names —
                // catalog_key dedup needs every library's rows in publish
                // order, which a mid-hydration preview doesn't have. The
                // driveTask callback ignores previews; a future consumer
                // must re-key through the published catalog, not these ids.
                Some(store::locked(|| {
                    Ok(json!({
                        "root": root,
                        "rows": library_rows(conn, lib_id)?,
                        "selected": [],
                    }))
                })?)
            } else {
                None
            };
            if !keep(done, total, preview.as_ref()) {
                return Err("cancelled".into());
            }
        }
    } else {
        let mut last_preview = Instant::now();
        let mut hydrated = 0u64;
        let cached_count = total.saturating_sub(pending.len() as u64);
        for chunk in pending.chunks(16) {
            let mut batch = Vec::with_capacity(chunk.len());
            for &idx in chunk {
                let entry = &found.entries[idx];
                let (meta, readable) = hydrate_remote(entry, fingerprints[idx]);
                batch.push((entry, meta, readable, fingerprints[idx]));
                hydrated += 1;
                let done = (cached_count + hydrated).min(total);
                if !keep(done, total, None) {
                    // Flush what we hydrated so far before cancelling.
                    let _ = store::locked(|| store::record_meta_batch(conn, lib_id, &batch));
                    return Err("cancelled".into());
                }
            }
            store::locked(|| store::record_meta_batch(conn, lib_id, &batch))?;
            let done = (cached_count + hydrated).min(total);
            let preview = if done < total && last_preview.elapsed() >= Duration::from_millis(250) {
                last_preview = Instant::now();
                // Same raw-session_id caveat as the local branch above.
                Some(store::locked(|| {
                    Ok(json!({
                        "root": root,
                        "rows": library_rows(conn, lib_id)?,
                        "selected": [],
                    }))
                })?)
            } else {
                None
            };
            if !keep(done, total, preview.as_ref()) {
                return Err("cancelled".into());
            }
        }
    }
    let (rows, selected) = store::locked(|| {
        Ok((
            library_rows(conn, lib_id)?,
            store::selected_session_ids(conn, lib_id)?,
        ))
    })?;
    // Selection echoes only ids that actually resolved - a ghost id must
    // not read back as if the session still exists.
    let present: std::collections::HashSet<&str> = rows
        .iter()
        .filter_map(|row| row.get("session_id").and_then(Value::as_str))
        .collect();
    let selected: Vec<&String> = selected
        .iter()
        .filter(|id| present.contains(id.as_str()))
        .collect();
    Ok(
        json!({ "root": root, "rows": rows, "selected": selected, "skipped": skipped, "walk_failed": walk_failed }),
    )
}

fn compute_fingerprints(
    entries: &[Discovered],
    is_local: bool,
    total: u64,
    keep: &mut dyn FnMut(u64, u64, Option<&Value>) -> bool,
) -> Result<Vec<Option<(i64, i64)>>, String> {
    let mut fingerprints = Vec::with_capacity(entries.len());
    if is_local && entries.len() >= 16 {
        for chunk in entries.chunks(128) {
            let workers = discover::io_workers(chunk.len());
            let cursor = AtomicUsize::new(0);
            let slots: Vec<Mutex<Option<(i64, i64)>>> =
                (0..chunk.len()).map(|_| Mutex::new(None)).collect();
            thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(entry) = chunk.get(idx) else { break };
                        let fp = discover::entry_fingerprint(entry);
                        *slots[idx].lock().unwrap_or_else(|err| err.into_inner()) = fp;
                    });
                }
            });
            for slot in slots {
                fingerprints.push(slot.into_inner().unwrap_or_else(|err| err.into_inner()));
            }
            if !keep(fingerprints.len() as u64, total, None) {
                return Err("cancelled".into());
            }
        }
        return Ok(fingerprints);
    }
    for entry in entries {
        let fp = if is_local {
            discover::entry_fingerprint(entry)
        } else {
            discover::storage_fingerprint(&entry.storage_path, &entry.session_id)
        };
        fingerprints.push(fp);
        // A remote fingerprint opens a connection per session - cancel must
        // land between them, not only after the whole phase.
        if !keep(fingerprints.len() as u64, total, None) {
            return Err("cancelled".into());
        }
    }
    Ok(fingerprints)
}

fn hydrate_local_chunk(
    entries: &[Discovered],
    fingerprints: &[Option<(i64, i64)>],
    chunk: &[usize],
) -> Vec<(Option<SessionMeta>, bool)> {
    if chunk.len() < 4 {
        return chunk
            .iter()
            .map(|&idx| hydrate_local(&entries[idx], fingerprints[idx]))
            .collect();
    }
    let workers = discover::io_workers(chunk.len());
    let cursor = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<(Option<SessionMeta>, bool)>>> =
        (0..chunk.len()).map(|_| Mutex::new(None)).collect();
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let pos = cursor.fetch_add(1, Ordering::Relaxed);
                let Some(&idx) = chunk.get(pos) else { break };
                let result = hydrate_local(&entries[idx], fingerprints[idx]);
                *slots[pos].lock().unwrap_or_else(|err| err.into_inner()) = Some(result);
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|err| err.into_inner())
                .unwrap_or((None, false))
        })
        .collect()
}

fn refresh_catalog_bindings(conn: &rusqlite::Connection) -> Result<(), String> {
    let locations = data_dirs(conn)?;
    let mut used_sessions = HashSet::new();
    let mut places = Vec::new();
    for root in &locations {
        let Some(lib_id) = library_id(conn, root)? else {
            continue;
        };
        for (folder_id, place) in store::session_bindings(conn, lib_id)? {
            let key = catalog_key(&folder_id, &place, &mut used_sessions);
            places.push((key, root.clone(), place, folder_id));
        }
    }
    location::replace_catalog(&places);
    Ok(())
}

fn publish_catalog(conn: &rusqlite::Connection) -> Result<Value, String> {
    let locations = data_dirs(conn)?;
    let mut used_sessions = HashSet::new();
    let mut used_exams = HashSet::new();
    let mut rows = Vec::new();
    let mut places = Vec::new();
    let mut selected = Vec::new();
    let mut exams = Vec::new();
    for root in &locations {
        let Some(lib_id) = library_id(conn, root)? else {
            continue;
        };
        let mut batch = Vec::new();
        for mut row in library_rows(conn, lib_id)? {
            let folder_id = row["session_id"].as_str().unwrap_or("").to_owned();
            let place = row["storage_path"].as_str().unwrap_or("").to_owned();
            let key = catalog_key(&folder_id, &place, &mut used_sessions);
            row["folder_id"] = json!(&folder_id);
            row["library"] = json!(root);
            row["session_id"] = json!(&key);
            places.push((key.clone(), root.clone(), place, folder_id.clone()));
            batch.push((folder_id, key, row));
        }
        for id in store::selected_session_ids(conn, lib_id)? {
            if let Some((_, key, _)) = batch.iter().find(|(folder, _, _)| folder == &id) {
                selected.push(key.clone());
            }
        }
        for (_, _, row) in batch {
            rows.push(row);
        }
        for exam in exam_rows(conn, lib_id)? {
            let key = catalog_key(&exam.folder_name, &exam.storage_path, &mut used_exams);
            exams.push(json!({
                "exam": key,
                "patient": exam.patient_name,
                "patient_id": exam.patient_id,
                "date": short_study_date(&exam.study_date),
                "description": exam.study_description,
                "files": exam.file_count,
                "library": root,
            }));
        }
    }
    location::replace_catalog(&places);
    Ok(json!({
        "locations": locations,
        "rows": rows,
        "exams": exams,
        "selected": selected,
    }))
}

fn catalog_key(name: &str, storage: &str, used: &mut HashSet<String>) -> String {
    if used.insert(name.to_owned()) {
        return name.to_owned();
    }
    let parent = parent_folder(storage);
    let mut key = format!("{name} · {parent}");
    let mut extra = 2u32;
    while !used.insert(key.clone()) {
        key = format!("{name} · {parent} ({extra})");
        extra += 1;
    }
    key
}

pub(crate) fn parent_folder(storage: &str) -> String {
    let trimmed = storage.trim_end_matches(['/', '\\']);
    trimmed
        .rsplit(['/', '\\'])
        .nth(1)
        .filter(|name| !name.is_empty())
        .unwrap_or("location")
        .to_owned()
}

fn short_study_date(raw: &str) -> String {
    let bytes = raw.as_bytes();
    if bytes.len() >= 8 && bytes[..8].iter().all(u8::is_ascii_digit) {
        format!("{}-{}-{}", &raw[..4], &raw[4..6], &raw[6..8])
    } else {
        raw.to_owned()
    }
}

/// Remember a password for a remote library. It stays in process memory.
pub fn remember_password(spec: &str, password: &str) {
    location::remember_password(spec, password);
}

fn hydrate_local(entry: &Discovered, stamped: Option<(i64, i64)>) -> (Option<SessionMeta>, bool) {
    // Tri-state reads: a transient failure is not absence — sealing NULL or
    // partial metadata under the fingerprint would never heal, because a
    // permissions fix does not move the probed mtimes.
    let (meta, reads_failed) = discover::with_local_session_files(entry, |read| {
        let summary = read("termination_summary.txt");
        let mut reads_failed = summary.is_err();
        let mut meta = summary.ok().flatten().map(|bytes| {
            let text = String::from_utf8_lossy(&bytes);
            parse_termination_summary_text(&text)
        });
        if geom_incomplete(meta.as_ref()) {
            let mut extent = None;
            let mut layers = None;
            for name in ["input_map.csv", "spot_data.csv"] {
                if extent.is_some() && layers.is_some() {
                    break;
                }
                let bytes = match read(name) {
                    Ok(Some(bytes)) => bytes,
                    Ok(None) => continue,
                    Err(_) => {
                        reads_failed = true;
                        continue;
                    }
                };
                let (file_extent, file_layers) = columns::geom_from_csv(&bytes);
                if extent.is_none() {
                    extent = file_extent;
                }
                if layers.is_none() {
                    layers = file_layers;
                }
            }
            meta = merge_session_geom(meta, extent, layers);
        }
        (meta, reads_failed)
    });
    // A None meta is ambiguous: a reachable storage path without a summary is
    // a legitimate absence, but an unreachable one is a transient failure —
    // the fingerprint stat is the same probe sync_entry already pays for.
    let fresh = discover::entry_fingerprint(entry);
    // Meta hydrated after the fingerprint stat can describe newer bytes than
    // the row certifies — a moved file stays retryable instead of sealing
    // stale meta under the old fingerprint.
    // A NULL-stamped row sealing on another failed stat (None == None)
    // certifies no bytes at all — only a real fingerprint may seal.
    // Stat-ok is not read-ok (locked zip, remote auth flap): any transient
    // read failure keeps the row retryable instead of sealing partial or
    // NULL meta. Files definitively absent need no proof — their later
    // appearance moves the fingerprint's probes and reopens the row.
    let readable = stamped.is_some() && fresh == stamped && !reads_failed;
    (meta, readable)
}

fn hydrate_remote(entry: &Discovered, stamped: Option<(i64, i64)>) -> (Option<SessionMeta>, bool) {
    let summary = discover::try_read_session_file(
        &entry.storage_path,
        &entry.session_id,
        "termination_summary.txt",
    );
    let mut reads_failed = summary.is_err();
    let mut meta = summary.ok().flatten().map(|bytes| {
        let text = String::from_utf8_lossy(&bytes);
        parse_termination_summary_text(&text)
    });
    if geom_incomplete(meta.as_ref()) {
        let (extent, layers, geom_failed) = columns::map_geom_from_spots(entry);
        reads_failed |= geom_failed;
        meta = merge_session_geom(meta, extent, layers);
    }
    let fresh = discover::storage_fingerprint(&entry.storage_path, &entry.session_id);
    let readable = stamped.is_some() && fresh == stamped && !reads_failed;
    (meta, readable)
}

fn geom_incomplete(meta: Option<&SessionMeta>) -> bool {
    match meta {
        None => true,
        Some(meta) => meta.map_extent_mm.is_none() || meta.layer_count.is_none(),
    }
}

fn library_root(path: &str) -> Result<String, String> {
    if location::is_remote_location(path) {
        return location::canonical_root(path);
    }
    // canonical_root unwraps file:// URIs and ~ before the dir check —
    // open_library accepts those specs, so the write arms must too.
    let root = location::canonical_root(path)?;
    if !Path::new(&root).is_dir() {
        return Err(format!("{root} is not a directory"));
    }
    Ok(root)
}

fn database_path(input: &Value) -> Result<PathBuf, InvokeError> {
    match input.get("db_path") {
        None | Some(Value::Null) => Ok(default_db_path()),
        Some(Value::String(path)) if !path.trim().is_empty() => Ok(PathBuf::from(path)),
        // A blank string means "default store" — a pinned contract. Only a
        // non-string db_path is a caller error.
        Some(Value::String(_)) => Ok(default_db_path()),
        Some(_) => Err(InvokeError::Message(
            "db_path must be a non-empty string".to_owned(),
        )),
    }
}

/// A bad path or session id is an error, not a successful empty answer.
/// Archives never resolve through session_directory — a zip names its
/// session by the tree it wraps, a tar by its filename stem; the same
/// archive_identity proof session_storage_paths uses before trusting one.
fn require_session(storage: &Path, session_id: &str, path: &str) -> Result<(), InvokeError> {
    if !storage.exists() {
        return Err(InvokeError::Message(format!(
            "{} does not exist",
            storage.display()
        )));
    }
    let known = if storage.is_dir() {
        discover::session_directory(storage, session_id).exists()
    } else {
        discover::archive_identity(storage).is_some_and(|(id, _)| id == session_id)
    };
    if !known {
        return Err(InvokeError::Message(format!(
            "no session {session_id} under {path}"
        )));
    }
    Ok(())
}

fn required_str<'a>(input: &'a Value, key: &str) -> Result<&'a str, InvokeError> {
    match input.get(key) {
        None => Err(InvokeError::Message(format!("{key} is required"))),
        Some(value) => value
            .as_str()
            .ok_or_else(|| InvokeError::Message(format!("{key} must be a string"))),
    }
}

/// A present-but-non-string optional arg is a caller error, not "absent" —
/// as_str() tolerance would silently fall back to defaults elsewhere.
fn optional_str<'a>(input: &'a Value, key: &str) -> Result<Option<&'a str>, InvokeError> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(Some)
            .ok_or_else(|| InvokeError::Message(format!("{key} must be a string"))),
    }
}

/// params/options objects: absent or null defaults, anything else must be
/// an object or the parse defaults a real write silently.
fn object_arg(input: &Value, key: &str) -> Result<Value, InvokeError> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(json!({})),
        Some(value) if value.is_object() => Ok(value.clone()),
        Some(_) => Err(InvokeError::Message(format!("{key} must be an object"))),
    }
}

fn required_strings(input: &Value, key: &str) -> Result<Vec<String>, InvokeError> {
    let items = match input.get(key) {
        None => return Err(InvokeError::Message(format!("{key} is required"))),
        Some(value) => value
            .as_array()
            .ok_or_else(|| InvokeError::Message(format!("{key} must be an array")))?,
    };
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| InvokeError::Message(format!("{key} must be an array of strings")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;

    use super::*;

    fn workspace(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "scan-kit-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn write_session(root: &std::path::Path, name: &str, summary: &str, map: &str) {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("termination_summary.txt"), summary).unwrap();
        fs::write(dir.join("input_map.csv"), map).unwrap();
    }

    const KEPT_SUMMARY: &str = "\
Date: Thu Sep 10 21:07:41 2026
Primary total dose: 38.0223 MU
Treatment time: 251.604 seconds
Room number: 4
Configuration name: kept-config
Spot extent width: 118.75 mm
Spot extent height: 110.592 mm
Layer delivery: 27/27
";

    // [req:SK-SFTW-028]
    #[cfg(unix)]
    #[test]
    fn a_transiently_unreadable_summary_never_seals_and_heals() {
        use std::os::unix::fs::PermissionsExt;
        let root = workspace("unreadable");
        let db = root.join("test.sqlite");
        write_session(
            &root,
            "kept",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION
1,0,0
",
        );
        let summary = root.join("kept").join("termination_summary.txt");
        std::fs::set_permissions(&summary, std::fs::Permissions::from_mode(0o000)).unwrap();

        let root_arg = root.to_string_lossy().into_owned();
        let db_arg = db.to_string_lossy().into_owned();
        let opened = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let row = opened["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "kept")
            .unwrap()
            .clone();
        // The read failure must not seal — no certifying metadata yet.
        assert_eq!(row["date"], "?");

        // Fixing permissions does not move the probed mtimes — only the
        // retryable seal lets the rescan heal.
        std::fs::set_permissions(&summary, std::fs::Permissions::from_mode(0o644)).unwrap();
        let reopened = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let row = reopened["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "kept")
            .unwrap()
            .clone();
        assert_eq!(row["date"], "09/10/26");
    }

    // [req:SK-SFTW-001] [req:SK-SFTW-018]
    #[test]
    fn sk_req_004_open_library_reuses_fingerprint() {
        let root = workspace("library");
        let db = root.join("test.sqlite");
        write_session(
            &root,
            "kept",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION\n1,0,0\n2,1,1\n",
        );
        write_session(
            &root,
            "maponly",
            "Date: Wed Jan 15 12:00:00 2025\nConfiguration name: from-spots\n",
            "energy,X_POSITION,Y_POSITION\n70,0,0\n90,10,4\n",
        );
        discover::write_zip(
            &root.join("kept.zip"),
            &[(
                "kept/termination_summary.txt",
                b"Date: Mon Jan 01 00:00:00 2001\nConfiguration name: from-zip\n",
            )],
        )
        .unwrap();
        discover::write_zip(
            &root.join("archived.zip"),
            &[(
                "archived/termination_summary.txt",
                b"Date: Tue Jan 02 03:04:05 2024\nPrimary total dose: 1.0 MU\nConfiguration name: zipped\n",
            )],
        )
        .unwrap();

        let root_arg = root.to_string_lossy().into_owned();
        let db_arg = db.to_string_lossy().into_owned();
        let opened = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let rows = opened["rows"].as_array().unwrap();
        assert!(rows.iter().any(|row| row["session_id"] == "kept"));
        assert!(rows.iter().any(|row| row["session_id"] == "archived"));
        assert!(!rows.iter().any(|row| row["session_id"] == "kept.zip"));
        let kept = rows.iter().find(|row| row["session_id"] == "kept").unwrap();
        assert_eq!(kept["date"], "09/10/26");
        assert_eq!(kept["extent"], "119");
        assert_eq!(kept["config"], "kept-config");
        assert!(!kept["storage_path"].as_str().unwrap().ends_with(".zip"));
        let maponly = rows
            .iter()
            .find(|row| row["session_id"] == "maponly")
            .unwrap();
        assert_eq!(maponly["extent"], "10");
        assert_eq!(maponly["layers"], "2");
        let archived = rows
            .iter()
            .find(|row| row["session_id"] == "archived")
            .unwrap();
        assert_eq!(archived["date"], "01/02/24");
        assert_eq!(archived["config"], "zipped");
        assert!(!root.join("archived").exists());
        assert!(!root.join("kept").join("kept").exists());

        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute(
            "UPDATE sessions SET date = '1999-01-01T00:00:00' WHERE session_id = 'kept'",
            [],
        )
        .unwrap();
        drop(conn);

        let again = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let kept = again["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "kept")
            .unwrap();
        assert_eq!(kept["date"], "01/01/99");

        let mut summary = fs::OpenOptions::new()
            .append(true)
            .open(root.join("kept").join("termination_summary.txt"))
            .unwrap();
        writeln!(summary).unwrap();
        drop(summary);

        let refreshed = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let kept = refreshed["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "kept")
            .unwrap();
        assert_eq!(kept["date"], "09/10/26");
        assert_eq!(kept["extent"], "119");
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-018]
    #[test]
    fn sk_req_005_notes_and_selection_round_trip() {
        let root = workspace("notes");
        let db = root.join("test.sqlite");
        write_session(
            &root,
            "alpha",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION\n1,0,0\n",
        );
        fs::write(root.join("session_notes.json"), r#"{"alpha":"from json"}"#).unwrap();
        let root_arg = root.to_string_lossy().into_owned();
        let db_arg = db.to_string_lossy().into_owned();
        let opened = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let alpha = opened["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "alpha")
            .unwrap();
        assert_eq!(alpha["note"], "from json");

        invoke(
            "scan_kit_set_note",
            &json!({ "path": &root_arg, "db_path": &db_arg, "session_id": "alpha", "note": "edited" }),
        )
        .unwrap();
        invoke(
            "scan_kit_select_sessions",
            &json!({ "path": &root_arg, "db_path": &db_arg, "session_ids": ["alpha"] }),
        )
        .unwrap();
        let again = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let alpha = again["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "alpha")
            .unwrap();
        assert_eq!(alpha["note"], "edited");
        assert_eq!(alpha["selected"], true);
        assert_eq!(again["selected"], json!(["alpha"]));

        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute("UPDATE sessions SET note = ''", []).unwrap();
        drop(conn);
        let restored = invoke(
            "scan_kit_open_library",
            &json!({ "path": &root_arg, "db_path": &db_arg }),
        )
        .unwrap();
        let alpha = restored["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "alpha")
            .unwrap();
        assert_eq!(alpha["note"], "from json");

        let too_many = invoke(
            "scan_kit_select_sessions",
            &json!({
                "path": &root_arg,
                "db_path": &db_arg,
                "session_ids": ["a", "b", "c", "d", "e", "f"]
            }),
        );
        assert!(too_many.is_err());

        let conn = rusqlite::Connection::open(&db).unwrap();
        assert_eq!(store::user_version(&conn).unwrap(), 4);
        drop(conn);
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-018]
    #[test]
    fn sk_req_005_migrates_user_version_1() {
        let root = workspace("migrate");
        let db = root.join("old.sqlite");
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch(
            "
            CREATE TABLE prefs (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE libraries (
                id INTEGER PRIMARY KEY,
                root_path TEXT NOT NULL UNIQUE,
                selected_sessions TEXT NOT NULL DEFAULT '[]',
                notes_imported INTEGER NOT NULL DEFAULT 0,
                last_scan_at REAL
            );
            CREATE TABLE sessions (
                id INTEGER PRIMARY KEY,
                library_id INTEGER NOT NULL REFERENCES libraries(id) ON DELETE CASCADE,
                session_id TEXT NOT NULL,
                storage_path TEXT,
                kind TEXT,
                size INTEGER,
                mtime_ns INTEGER,
                date TEXT,
                primary_mu REAL,
                treatment_time_s INTEGER,
                room_number INTEGER,
                config_name TEXT,
                note TEXT NOT NULL DEFAULT '',
                UNIQUE(library_id, session_id)
            );
            PRAGMA user_version = 1;
            ",
        )
        .unwrap();
        drop(conn);

        let conn = store::open_connection(&db).unwrap();
        assert_eq!(store::user_version(&conn).unwrap(), 4);
        let extent: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('sessions') WHERE name = 'map_extent_mm'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let mode: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM pragma_table_info('libraries') WHERE name = 'calibration_mode'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(extent, 1);
        assert_eq!(mode, 1);
        let exams: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'exams'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(exams, 1);
        drop(conn);
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-004]
    #[test]
    fn sk_req_006_quoted_csv_projects_two_columns_and_scales_g2() {
        let root = workspace("columns");
        let session = root.join("sess");
        fs::create_dir_all(&session).unwrap();
        // input_map.csv is the marker that proves this dir is session
        // "sess"; keep its columns disjoint so timeslice routing wins.
        fs::write(session.join("input_map.csv"), "spot_no\n1\n").unwrap();
        fs::write(
            session.join("timeslice_data_device_units.csv"),
            "Energy,r_ic1_current_dose,note\n\"70.5\",\"1.5e-9\",\"a,b\"\n\"80.0\",\"2.5e-9\",\"c\"\n",
        )
        .unwrap();
        let loaded = invoke(
            "scan_kit_load_columns",
            &json!({
                "storage_path": session.to_string_lossy(),
                "session_id": "sess",
                "columns": ["energy", "ic1_current"]
            }),
        )
        .unwrap();
        assert_eq!(loaded["rows"], 2);
        assert!(loaded["missing"].as_array().unwrap().is_empty());
        let columns = loaded["columns"].as_array().unwrap();
        assert_eq!(columns[0]["name"], "energy");
        assert_eq!(columns[0]["dtype"], "f32");
        assert!((columns[0]["values"][0].as_f64().unwrap() - 70.5).abs() < 1e-3);
        assert!((columns[0]["values"][1].as_f64().unwrap() - 80.0).abs() < 1e-3);
        let first = columns[1]["values"][0].as_f64().unwrap();
        let second = columns[1]["values"][1].as_f64().unwrap();
        assert!((first - 1500.0).abs() < 1e-2, "scaled current {first}");
        assert!((second - 2500.0).abs() < 1e-2, "scaled current {second}");
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-001] [req:SK-SFTW-031]
    #[test]
    fn a_nested_session_is_found_and_a_duplicate_is_named() {
        let root = workspace("nested");
        let db = root.join("test.sqlite");
        let year = root.join("site").join("year");
        let kept = year.join("kept");
        fs::create_dir_all(&kept).unwrap();
        fs::write(kept.join("termination_summary.txt"), KEPT_SUMMARY).unwrap();
        fs::write(
            kept.join("input_map.csv"),
            "energy,X_POSITION,Y_POSITION\n1,0,0\n",
        )
        .unwrap();
        let notes = year.join("notes");
        fs::create_dir_all(&notes).unwrap();
        fs::write(notes.join("readme.txt"), b"not a session").unwrap();
        discover::write_zip(
            &year.join("bundle.zip"),
            &[
                ("input_map.csv", b"energy,X_POSITION,Y_POSITION\n1,0,0\n"),
                ("termination_summary.txt", KEPT_SUMMARY.as_bytes()),
            ],
        )
        .unwrap();
        let duplicate = root.join("site").join("z-dup").join("kept");
        fs::create_dir_all(&duplicate).unwrap();
        fs::write(duplicate.join("input_map.csv"), b"energy\n1\n").unwrap();
        fs::write(
            duplicate.join("termination_summary.txt"),
            b"Configuration name: dup\n",
        )
        .unwrap();

        let before = discover::session_directory(&root, "kept");
        assert!(!before.join("input_map.csv").is_file());

        let opened = invoke(
            "scan_kit_open_library",
            &json!({ "path": root.to_string_lossy(), "db_path": db.to_string_lossy() }),
        )
        .unwrap();
        let ids = opened["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["session_id"].as_str().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(ids, vec!["bundle", "kept"]);
        let skipped = opened["skipped"].as_array().unwrap();
        assert!(
            skipped
                .iter()
                .any(|item| item.as_str().unwrap().contains("z-dup")),
            "{skipped:?}"
        );

        let found =
            discover::session_directory(Path::new(opened["root"].as_str().unwrap()), "kept");
        assert!(found.join("input_map.csv").is_file());
        assert!(found
            .to_string_lossy()
            .replace('\\', "/")
            .contains("site/year/kept"));
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-003]
    #[test]
    fn a_remote_listing_is_cached_when_the_view_opens() {
        let root = workspace("remote");
        let db = root.join("test.sqlite");
        let url = format!(
            "sftp://scan-kit@example.invalid/data/{}/{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let canonical = location::install_fixture(
            &url,
            &[
                (
                    "site/year/sess/input_map.csv",
                    b"energy,X_POSITION,Y_POSITION\n1,0,0\n",
                ),
                (
                    "site/year/sess/termination_summary.txt",
                    KEPT_SUMMARY.as_bytes(),
                ),
                ("site/year/notes/readme.txt", b"not a session"),
            ],
            false,
        )
        .unwrap();
        let opened = invoke(
            "scan_kit_open_library",
            &json!({ "path": &url, "db_path": db.to_string_lossy() }),
        )
        .unwrap();
        assert_eq!(opened["root"], canonical);
        let row = opened["rows"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["session_id"] == "sess")
            .unwrap();
        assert_eq!(row["config"], "kept-config");
        assert_eq!(location::fixture_copies(&canonical), 0);

        let dir = discover::session_directory(Path::new(&canonical), "sess");
        let text = fs::read_to_string(dir.join("input_map.csv")).unwrap();
        assert!(text.contains("X_POSITION"));
        assert_eq!(location::fixture_copies(&canonical), 1);
        let _ = discover::session_directory(Path::new(&canonical), "sess");
        assert_eq!(location::fixture_copies(&canonical), 1);
        let _ = fs::remove_dir_all(location::cache_directory(&canonical));
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-CYB-001]
    #[test]
    fn a_remote_open_asks_again_when_the_password_is_missing() {
        let root = workspace("remote-auth");
        let db = root.join("test.sqlite");
        let url = format!(
            "sftp://scan-kit@example.invalid/locked/{}/{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        location::install_fixture(
            &url,
            &[
                ("sess/input_map.csv", b"energy\n1\n"),
                (
                    "sess/termination_summary.txt",
                    b"Configuration name: locked\n",
                ),
            ],
            true,
        )
        .unwrap();
        let err = invoke(
            "scan_kit_open_library",
            &json!({ "path": &url, "db_path": db.to_string_lossy() }),
        )
        .unwrap_err();
        assert!(
            err.to_string().starts_with("authentication required"),
            "{err}"
        );
        remember_password(&url, "secret");
        let opened = invoke(
            "scan_kit_open_library",
            &json!({ "path": &url, "db_path": db.to_string_lossy() }),
        )
        .unwrap();
        assert!(!opened["root"].as_str().unwrap().contains("secret"));
        assert!(opened["rows"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["session_id"] == "sess"));
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-003]
    #[test]
    fn saved_locations_share_one_session_list_and_exams_stay_separate() {
        let root = workspace("catalog");
        let db = root.join("test.sqlite");
        let db_arg = db.to_string_lossy().into_owned();
        let site_a = root.join("site-a");
        let site_b = root.join("site-b");
        write_session(
            &site_a,
            "kept",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION\n1,0,0\n",
        );
        write_session(
            &site_a,
            "other",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION\n1,0,0\n",
        );
        write_session(
            &site_b,
            "kept",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION\n1,1,1\n",
        );
        let exam = site_a.join("study");
        fs::create_dir_all(&exam).unwrap();
        // A real StudyInstanceUID: a bare DICM preamble is correctly skipped
        // by the exam probe now.
        scan_kit_dicom::write_header(&exam.join("1.2.3"), "1.2", "CT", "1.2.3", "1.2.4").unwrap();
        let notes = site_a.join("notes").join("deep");
        fs::create_dir_all(&notes).unwrap();
        fs::write(notes.join("readme.txt"), b"not dicom").unwrap();

        invoke(
            "scan_kit_open_library",
            &json!({ "path": site_a.to_string_lossy(), "db_path": &db_arg }),
        )
        .unwrap();
        invoke(
            "scan_kit_open_library",
            &json!({ "path": site_b.to_string_lossy(), "db_path": &db_arg }),
        )
        .unwrap();
        let catalog = invoke("scan_kit_read_catalog", &json!({ "db_path": &db_arg })).unwrap();
        let locations = catalog["locations"].as_array().unwrap();
        assert_eq!(locations.len(), 2);
        let ids: Vec<&str> = catalog["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["session_id"].as_str().unwrap())
            .collect();
        assert!(ids.contains(&"kept"), "{ids:?}");
        assert!(ids.contains(&"other"), "{ids:?}");
        assert!(ids.contains(&"kept · site-b"), "{ids:?}");
        let exams = catalog["exams"].as_array().unwrap();
        assert_eq!(exams.len(), 1);
        assert_eq!(exams[0]["exam"], "study");
        assert_eq!(exams[0]["files"], 1);
        let found =
            discover::session_directory(Path::new(locations[0].as_str().unwrap()), "kept · site-b");
        let found_text = found.to_string_lossy().replace('\\', "/");
        assert!(found_text.contains("site-b/kept"), "{found_text}");
        assert!(found.join("input_map.csv").is_file());

        invoke(
            "scan_kit_select_sessions",
            &json!({
                "path": locations[1],
                "db_path": &db_arg,
                "session_ids": ["kept"]
            }),
        )
        .unwrap();
        let selected = invoke("scan_kit_read_catalog", &json!({ "db_path": &db_arg })).unwrap();
        assert!(selected["selected"]
            .as_array()
            .unwrap()
            .iter()
            .any(|id| id == "kept · site-b"));

        let forgotten = invoke(
            "scan_kit_forget_data_dir",
            &json!({ "path": locations[0], "db_path": &db_arg }),
        )
        .unwrap();
        let left: Vec<&str> = forgotten["rows"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["session_id"].as_str().unwrap())
            .collect();
        assert_eq!(left, vec!["kept"]);
        assert!(forgotten["exams"].as_array().unwrap().is_empty());
        let conn = rusqlite::Connection::open(&db).unwrap();
        let still: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sessions s JOIN libraries l ON l.id = s.library_id WHERE l.root_path = ?1",
                [locations[0].as_str().unwrap()],
                |row| row.get(0),
            )
            .unwrap();
        assert!(
            still >= 1,
            "the library row stays after the location is removed"
        );
        assert_eq!(store::user_version(&conn).unwrap(), 4);
        drop(conn);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_deleted_data_dir_can_still_be_forgotten() {
        let root = workspace("forget-dead");
        let db = root.join("test.sqlite");
        let db_arg = db.to_string_lossy().into_owned();
        let site = root.join("site");
        write_session(
            &site,
            "kept",
            KEPT_SUMMARY,
            "energy,X_POSITION,Y_POSITION\n1,0,0\n",
        );
        invoke(
            "scan_kit_open_library",
            &json!({ "path": site.to_string_lossy(), "db_path": &db_arg }),
        )
        .unwrap();
        let catalog = invoke("scan_kit_read_catalog", &json!({ "db_path": &db_arg })).unwrap();
        let stored = catalog["locations"][0].as_str().unwrap().to_owned();
        fs::remove_dir_all(&site).unwrap();
        let forgotten = invoke(
            "scan_kit_forget_data_dir",
            &json!({ "path": stored, "db_path": &db_arg }),
        )
        .unwrap();
        assert!(forgotten["locations"].as_array().unwrap().is_empty());
        let dirs = invoke("scan_kit_data_dirs", &json!({ "db_path": &db_arg })).unwrap();
        assert!(dirs.as_array().unwrap().is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-003]
    #[test]
    fn an_unreachable_remote_data_dir_can_still_be_forgotten() {
        let root = workspace("forget-remote");
        let db = root.join("test.sqlite");
        let db_arg = db.to_string_lossy().into_owned();
        let url = "sftp://scan-kit@example.invalid/dead-lib";
        let canonical = location::canonical_root(url).unwrap();
        with_store(&db, |conn| store::remember_data_dir(conn, &canonical)).unwrap();
        let forgotten = invoke(
            "scan_kit_forget_data_dir",
            &json!({ "path": url, "db_path": &db_arg }),
        )
        .unwrap();
        assert!(forgotten["locations"].as_array().unwrap().is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-026]
    #[test]
    fn a_missing_data_dir_errors_instead_of_indexing_nothing() {
        let root = workspace("open-dead");
        let db = root.join("test.sqlite");
        let db_arg = db.to_string_lossy().into_owned();
        let gone = root.join("gone");
        // Opening a dead path must stay an error: a silent success would let
        // delete_missing wipe the recorded sessions for that root.
        let err = invoke(
            "scan_kit_open_library",
            &json!({ "path": gone.to_string_lossy(), "db_path": &db_arg }),
        )
        .unwrap_err();
        assert!(err.to_string().contains("not a directory"), "{err}");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[ignore]
    fn probe_spot_table_cost() {
        use std::time::Instant;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data/logs");
        if !root.is_dir() {
            return;
        }
        let mut total = std::time::Duration::ZERO;
        let mut count = 0;
        for entry in std::fs::read_dir(&root).unwrap().take(20) {
            let entry = entry.unwrap();
            if !entry.file_type().unwrap().is_dir() {
                continue;
            }
            let id = entry.file_name().to_string_lossy().to_string();
            let t = Instant::now();
            let table = crate::tables::spot_table(&root, &id);
            let elapsed = t.elapsed();
            total += elapsed;
            count += 1;
            let energy = table.get("energy").map(|c| c.len()).unwrap_or(0);
            eprintln!("{id}: {elapsed:?} spots={energy}");
        }
        if count > 0 {
            eprintln!("avg: {:?} over {count}", total / count);
        }
    }

    // [req:SK-SFTW-002] [req:SK-SFTW-019]
    #[test]
    fn a_local_session_moves_to_the_trash() {
        let root = workspace("trash");
        let db = root.join("test.sqlite");
        fs::create_dir_all(root.join("sess")).unwrap();
        fs::write(root.join("sess/input_map.csv"), b"energy\n1\n").unwrap();
        fs::write(root.join("sess.zip"), b"zip").unwrap();
        let listed = invoke(
            "scan_kit_session_storage_paths",
            &json!({ "path": root.to_string_lossy(), "session_id": "sess" }),
        )
        .unwrap();
        assert_eq!(listed["paths"].as_array().unwrap().len(), 2);
        let result = invoke(
            "scan_kit_trash_session",
            &json!({
                "path": root.to_string_lossy(),
                "session_id": "sess",
                "db_path": db.to_string_lossy(),
            }),
        )
        .unwrap();
        assert_eq!(result["errors"].as_array().unwrap().len(), 0);
        assert!(!root.join("sess").exists());
        assert!(!root.join("sess.zip").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn analysis_scene_rejects_a_non_object_options_value() {
        // A scalar options bag used to be silently replaced with defaults —
        // a typo'd caller could not tell its settings never applied.
        let error = invoke(
            "scan_kit_analysis_scene",
            &json!({
                "view": "distribution",
                "path": "/tmp",
                "session_ids": ["sess"],
                "options": "wide",
            }),
        )
        .unwrap_err();
        assert!(error.to_string().contains("options"), "{error}");
        // An explicit null still means "defaults", not an error.
        assert!(invoke(
            "scan_kit_analysis_scene",
            &json!({
                "view": "distribution",
                "path": "/tmp",
                "session_ids": ["sess"],
                "options": null,
            }),
        )
        .is_ok());
    }

    #[test]
    fn config_save_requires_a_files_list() {
        // Missing `files` defaulted to [] — a dest-pruning save that writes
        // nothing, with no signal the argument was dropped.
        let error = invoke(
            "scan_kit_config_save",
            &json!({
                "db_path": "/tmp/db.sqlite",
                "source": "/tmp/a",
                "dest": "/tmp/b",
            }),
        )
        .unwrap_err();
        assert!(error.to_string().contains("files"), "{error}");
    }

    #[test]
    fn a_session_with_no_files_keeps_its_row_and_note() {
        // Trashing a session whose files are already gone must not erase the
        // index row — the note/selection would vanish with it.
        let root = workspace("trash-missing");
        let db = root.join("test.sqlite");
        let root_str = root.to_string_lossy().into_owned();
        store::with_store(&db, |conn| {
            store::set_note(conn, &root_str, "sess", "keep me", None)
        })
        .unwrap();
        let result = invoke(
            "scan_kit_trash_session",
            &json!({
                "path": &root_str,
                "session_id": "sess",
                "db_path": db.to_string_lossy(),
            }),
        )
        .unwrap();
        assert_eq!(result["errors"].as_array().unwrap().len(), 0);
        let remaining = store::with_store(&db, |conn| {
            conn.query_row(
                "SELECT note FROM sessions WHERE session_id = 'sess'",
                [],
                |row| row.get::<_, String>(0),
            )
            .map_err(|err| err.to_string())
        })
        .unwrap();
        assert_eq!(remaining, "keep me");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_remote_session_is_deleted_in_place() {
        let root = workspace("remote-trash");
        let db = root.join("test.sqlite");
        let url = format!(
            "sftp://scan-kit@example.invalid/trash/{}/{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let canonical = location::install_fixture(
            &url,
            &[
                ("sess/input_map.csv", b"energy\n1\n"),
                (
                    "sess/termination_summary.txt",
                    b"Configuration name: trashme\n",
                ),
                ("sess.zip", b"zip"),
                ("keep.txt", b"keep"),
            ],
            false,
        )
        .unwrap();
        let listed = invoke(
            "scan_kit_session_storage_paths",
            &json!({ "path": &url, "session_id": "sess" }),
        )
        .unwrap();
        let paths = listed["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 2);
        assert!(paths
            .iter()
            .all(|p| p.as_str().unwrap().starts_with(&canonical)));
        let result = invoke(
            "scan_kit_trash_session",
            &json!({ "path": &url, "session_id": "sess", "db_path": db.to_string_lossy() }),
        )
        .unwrap();
        assert_eq!(result["errors"].as_array().unwrap().len(), 0);
        let remote = location::require_remote(&canonical).unwrap();
        let mut fs = remote::connect(&remote, "").unwrap();
        let base = remote.path.trim_end_matches('/');
        assert!(fs.stat(&format!("{base}/sess")).unwrap().is_none());
        assert!(fs.stat(&format!("{base}/sess.zip")).unwrap().is_none());
        assert!(fs.stat(&format!("{base}/keep.txt")).unwrap().is_some());
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(location::cache_directory(&canonical));
    }

    #[test]
    fn a_blank_db_path_means_the_default_store() {
        let path = database_path(&json!({"db_path": ""})).unwrap();
        assert_eq!(path, default_db_path());
        let path = database_path(&json!({"db_path": "  "})).unwrap();
        assert_eq!(path, default_db_path());
    }

    #[test]
    fn a_non_string_db_path_errors_instead_of_defaulting() {
        // Silently storing to the default db hides the caller's mistake.
        assert!(database_path(&json!({"db_path": 42})).is_err());
        assert!(database_path(&json!({"db_path": {"x": 1}})).is_err());
        assert!(database_path(&json!({"db_path": null})).is_ok());
    }

    // [req:SK-SFTW-026]
    #[test]
    fn a_missing_library_path_is_an_error_not_an_empty_answer() {
        for tool in ["scan_kit_load_timeslice", "scan_kit_channel_catalog"] {
            let result = invoke(
                tool,
                &json!({"path": "C:/definitely/not/here", "session_id": "x"}),
            );
            assert!(result.is_err(), "{tool} reported success on a bad path");
        }
    }

    #[test]
    fn a_wrong_session_id_is_an_error_not_an_empty_answer() {
        let root = std::env::temp_dir().join(format!("scan-kit-sess-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        for tool in ["scan_kit_load_timeslice", "scan_kit_channel_catalog"] {
            let result = invoke(
                tool,
                &json!({"path": root.display().to_string(), "session_id": "ghost"}),
            );
            assert!(result.is_err(), "{tool} reported success on a bad session");
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_archived_session_answers_the_timeslice_tools() {
        // `path` may name the archive itself. The gate resolved it through
        // session_directory — a directory-only probe — so every zip storage
        // errored "no session" even though the readers handle archives.
        let root = workspace("zip-session");
        let zip = root.join("sess.zip");
        discover::write_zip(
            &zip,
            &[
                ("sess/input_map.csv", b"energy,charge_req\n70,1\n90,2\n"),
                (
                    "sess/000_timeslice_data_device_units.csv",
                    b"r_ic1_current_dose,rci_in_trigger,ic1_peak_amplitude_x,ic1_peak_amplitude_y,ic2_peak_amplitude_x,ic2_peak_amplitude_y,position_error_x,field_x,field_y,c_x,r_xV\n1,1,2,2,1,1,0.01,0.1,0.2,0.3,0.4\n2,1,3,3,1,1,0.02,0.2,0.3,0.4,0.5\n",
                ),
            ],
        )
        .unwrap();
        let zip_arg = zip.to_string_lossy().into_owned();
        let loaded = invoke(
            "scan_kit_load_timeslice",
            &json!({"path": &zip_arg, "session_id": "sess"}),
        )
        .unwrap();
        let names: Vec<&str> = loaded["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|column| column["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"r_ic1_current_dose"), "{names:?}");
        let catalog = invoke(
            "scan_kit_channel_catalog",
            &json!({"path": &zip_arg, "session_id": "sess"}),
        )
        .unwrap();
        assert!(
            !catalog["channels"].as_array().unwrap().is_empty(),
            "zip session produced no channels"
        );
        // A session the archive does not wrap is still an error, not an
        // empty answer.
        let missing = invoke(
            "scan_kit_load_timeslice",
            &json!({"path": &zip_arg, "session_id": "ghost"}),
        );
        assert!(missing.is_err());
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-017] [req:SK-SFTW-044]
    #[test]
    fn parallel_library_index_hydrates_dirs_and_zips_and_reuses_cache() {
        let root = workspace("parallel-index");
        let lib = root.join("lib");
        let db = root.join("test.sqlite");
        fs::create_dir_all(&lib).unwrap();
        let map = b"#NO,ENERGY(MeV),X_POSITION(mm),Y_POSITION(mm),LAYER_ID\n0,100,-10,5,0\n1,120,15,-5,1\n";
        let summary = b"Configuration name: ParallelCfg\nRoom number: 3\n";
        for i in 0..20 {
            let sid = format!("dir_{i:02}");
            let dir = lib.join(&sid);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("input_map.csv"), map).unwrap();
            fs::write(dir.join("termination_summary.txt"), summary).unwrap();
        }
        for i in 0..6 {
            let inner = format!("zip_inner_{i:02}");
            let zip_path = lib.join(format!("archive_{i:02}.zip"));
            discover::write_zip(
                &zip_path,
                &[
                    (&format!("{inner}/input_map.csv"), map),
                    (&format!("{inner}/termination_summary.txt"), summary),
                    (
                        &format!("{inner}/layer-0/run-0/timeslice_data_device_units.csv"),
                        b"t,x\n0,1\n",
                    ),
                ],
            )
            .unwrap();
        }
        let cold = open_library(&db, &lib).unwrap();
        let cold_rows = cold["rows"].as_array().unwrap();
        assert_eq!(cold_rows.len(), 26);
        let zip_row = cold_rows
            .iter()
            .find(|r| r["session_id"] == "zip_inner_03")
            .unwrap();
        assert_eq!(zip_row["config"], "ParallelCfg");
        assert_eq!(zip_row["layers_value"], 2);
        assert_eq!(zip_row["extent_value"], 25.0);

        let warm = open_library(&db, &lib).unwrap();
        assert_eq!(warm["rows"], cold["rows"]);

        // Rewriting a zip with a different inner session id invalidates the zip cache.
        let rewritten = lib.join("archive_00.zip");
        discover::write_zip(
            &rewritten,
            &[
                ("renamed_inner/input_map.csv", map),
                (
                    "renamed_inner/termination_summary.txt",
                    b"Configuration name: UpdatedCfg\n",
                ),
            ],
        )
        .unwrap();
        let after = open_library(&db, &lib).unwrap();
        let after_rows = after["rows"].as_array().unwrap();
        assert_eq!(after_rows.len(), 26);
        let updated = after_rows
            .iter()
            .find(|r| r["session_id"] == "renamed_inner")
            .unwrap();
        assert_eq!(updated["config"], "UpdatedCfg");
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-040]
    #[test]
    fn bdls_register_list_remove_roundtrip() {
        let root = workspace("bdls");
        let db = root.join("store.db");
        // A copy of the bundled model is a valid registration; garbage is not.
        let valid = root.join("machine_a.txt");
        fs::write(
            &valid,
            include_str!("../../../assets/mcsquare/BDL/BDL_default_UN_RangeShifter.txt"),
        )
        .unwrap();
        let garbage = root.join("not_a_bdl.txt");
        fs::write(&garbage, "certainly not a beam model").unwrap();

        let added = bdls(&db, "add", Some(valid.to_str().unwrap())).unwrap();
        let entries = added.get("bdls").and_then(Value::as_array).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].get("label").unwrap(), "machine_a");
        assert!(entries[0].get("digest").unwrap().is_string());

        // Adding the same file twice does not duplicate.
        let again = bdls(&db, "add", Some(valid.to_str().unwrap())).unwrap();
        assert_eq!(
            again.get("bdls").and_then(Value::as_array).unwrap().len(),
            1
        );

        // Garbage never reaches the list.
        assert!(bdls(&db, "add", Some(garbage.to_str().unwrap())).is_err());
        let list = bdls(&db, "list", None).unwrap();
        assert_eq!(list.get("bdls").and_then(Value::as_array).unwrap().len(), 1);

        let removed = bdls(&db, "remove", Some(valid.to_str().unwrap())).unwrap();
        assert!(removed
            .get("bdls")
            .and_then(Value::as_array)
            .unwrap()
            .is_empty());

        // A registered file deleted from disk reads as a null digest, not a
        // valid one.
        let added = bdls(&db, "add", Some(valid.to_str().unwrap())).unwrap();
        assert_eq!(
            added.get("bdls").and_then(Value::as_array).unwrap().len(),
            1
        );
        fs::remove_file(&valid).unwrap();
        let list = bdls(&db, "list", None).unwrap();
        assert!(list.get("bdls").unwrap()[0]
            .get("digest")
            .unwrap()
            .is_null());
    }
}
