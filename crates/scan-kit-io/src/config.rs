//! Configuration folder, Pyramid `.md5` sidecars, and the four tuners.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{Local, TimeZone};
use md5::{Digest, Md5};
use scan_kit_core::{apply_form, config_form, run_tune, tune_catalog, TuneSpots};
use serde_json::{json, Value};

use crate::discover;
use crate::store::{self, with_store};
use crate::tables::{slice_table, tune_spot_table};

const DOSE: [&str; 3] = ["ic1_dose", "ic2_dose", "ic3_dose"];
const MEASURED: [&str; 4] = ["ic1_x", "ic1_y", "ic2_x", "ic2_y"];
const ERRORS: [&str; 4] = ["ic1_x_err", "ic1_y_err", "ic2_x_err", "ic2_y_err"];
const SIGMA: [&str; 4] = ["ic1_sig_x", "ic1_sig_y", "ic2_sig_x", "ic2_sig_y"];

pub fn catalog(db: &Path) -> Value {
    let mut body = tune_catalog();
    let (dir, hide) = with_store(db, |conn| store::config_settings(conn))
        .ok()
        .unwrap_or((None, false));
    body["config_dir"] = json!(dir);
    body["hide_unused"] = json!(hide);
    if let Some(workflows) = body["workflows"].as_array_mut() {
        workflows.push(json!({
            "id": "config_diff",
            "name": "Config Diff",
            "description": "Diff all config files against selected sessions",
            "sessions": true,
            "diff": true,
            "params": [],
        }));
    }
    body
}

pub fn open_folder(
    db: &Path,
    path: Option<&str>,
    data_dir: Option<&str>,
    session_id: Option<&str>,
) -> Result<Value, String> {
    let remembered = with_store(db, |conn| store::config_settings(conn)).ok();
    let (remembered_dir, hide) = remembered.unwrap_or((None, false));
    let explicit = path
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(PathBuf::from);
    let from_session = match (data_dir, session_id) {
        (Some(dir), Some(id)) => session_config_dir(dir, id),
        _ => None,
    };
    // A half-specified session lookup would fall through to remembered
    // and answer for a different folder's files.
    if data_dir.is_some() != session_id.is_some() {
        return Err("data_dir and session_id must come together".into());
    }
    // Both named — the answer cannot be one folder's files or the other's.
    if explicit.is_some() && data_dir.is_some() {
        return Err("path and data_dir/session_id are alternatives".into());
    }
    // Asked for a session's config and it isn't there — the remembered
    // fallback must not report a different folder's files as the answer.
    if data_dir.is_some() && session_id.is_some() && from_session.is_none() && explicit.is_none() {
        return Err("that session has no configuration folder".into());
    }
    let chosen = explicit
        .or(from_session)
        .or_else(|| remembered_dir.map(PathBuf::from));
    let Some(folder) = chosen else {
        return Ok(json!({ "path": Value::Null, "files": [], "hide_unused": hide }));
    };
    if !folder.is_dir() {
        return Err(format!(
            "Configuration folder is not a directory: {}",
            folder.display()
        ));
    }
    let files = list_xml(&folder)?;
    let text = folder.to_string_lossy().to_string();
    let _ = with_store(db, |conn| {
        store::set_config_settings(conn, Some(&text), None)
    });
    Ok(json!({ "path": text, "files": files, "hide_unused": hide }))
}

pub fn set_hide_unused(db: &Path, hide: bool) -> Result<Value, String> {
    with_store(db, |conn| {
        store::set_config_settings(conn, None, Some(hide))
    })?;
    Ok(json!({ "hide_unused": hide }))
}

pub fn read_form(path: &Path) -> Result<Value, String> {
    let _io = FILE_IO.lock().unwrap_or_else(|err| err.into_inner());
    // Stat and read the same open handle: a stat-then-read races a growing
    // file, and special files (pipes) report len 0 then block the read —
    // all while FILE_IO is held.
    // Reject non-regular files BEFORE opening — opening a FIFO blocks, and
    // devices/pipes report len 0 then block or consume the read. symlink_metadata
    // classifies without following the final link, then the open handle is
    // re-checked so a swap in between cannot smuggle a device through.
    let kind = fs::symlink_metadata(path)
        .map_err(|err| err.to_string())?
        .file_type();
    if !(kind.is_file() || kind.is_symlink()) {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let mut file = fs::File::open(path).map_err(|err| err.to_string())?;
    let meta = file.metadata().map_err(|err| err.to_string())?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!("Config file is too large: {}", path.display()));
    }
    let mut bytes = Vec::new();
    std::io::Read::take(&mut file, MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("Could not read {}: {err}", path.display()))?;
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err(format!("Config file is too large: {}", path.display()));
    }
    let xml = String::from_utf8(bytes).map_err(|_| format!("{} is not UTF-8", path.display()))?;
    let form = config_form(&xml)?;
    Ok(json!({
        "path": path.to_string_lossy(),
        "xml": xml,
        "form": form,
        "integrity": integrity_value(path),
    }))
}

pub fn apply(xml: &str, form: &Value) -> Result<Value, String> {
    let xml = apply_form(xml, form)?;
    let form = config_form(&xml)?;
    Ok(json!({ "xml": xml, "form": form }))
}

/// A save writes each XML then re-reads it to hash — a second save interleaved
/// in that window persists a sidecar for the wrong bytes. integrity reads in
/// the same window would flag a half-written tree. Serializing both keeps the
/// xml/.md5 pair consistent.
static FILE_IO: Mutex<()> = Mutex::new(());

pub fn save_folder(
    db: &Path,
    source: &Path,
    dest: &Path,
    files: &Value,
    hide: Option<bool>,
) -> Result<Value, String> {
    let _io = FILE_IO.lock().unwrap_or_else(|err| err.into_inner());
    if !source.is_dir() {
        return Err(format!(
            "Configuration folder is not a directory: {}",
            source.display()
        ));
    }
    // Validate every write up front — a malformed save must not leave a
    // half-copied destination behind.
    let mut writes = Vec::new();
    for file in files.as_array().ok_or("files must be a list")? {
        let rel = file
            .get("rel")
            .and_then(Value::as_str)
            .ok_or("each file needs a relative path")?;
        let xml = file
            .get("xml")
            .and_then(Value::as_str)
            .ok_or("each file needs xml text")?;
        // A UTF-8 BOM is not whitespace — BOM-emitting editors produce
        // files that read fine but could never be saved back.
        if !xml
            .trim_start_matches('\u{feff}')
            .trim_start()
            .starts_with('<')
        {
            return Err(format!("{rel} is not XML"));
        }
        // Reject what would fail mid-write after earlier files already
        // persisted — a directory at the rel path (also covers empty rel,
        // which resolves to dest itself), or a regular file where a parent
        // directory must be created.
        if rel.is_empty() {
            return Err("a file needs a relative path".into());
        }
        let target = under(dest, rel)?;
        // The copy materializes the SOURCE shape into dest before the
        // writes run — validate against both shapes or the check passes
        // and the write still fails mid-save with a half-copied dest.
        let src = under(source, rel)?;
        if src.is_dir() || target.is_dir() {
            return Err(format!("{rel} is a directory in the save"));
        }
        for base in [source, dest] {
            let target = under(base, rel)?;
            let mut dir = target.parent();
            while dir.is_some_and(|d| d != base && d.starts_with(base)) {
                // A symlinked intermediate dir follows through to outside
                // the tree — the same refusal the walkers carry.
                if dir.is_some_and(|d| d.is_file() || d.is_symlink()) {
                    return Err(format!("{rel} sits under a file or link in the save"));
                }
                dir = dir.and_then(|d| d.parent());
            }
        }
        writes.push((rel, xml));
    }
    let source_key = folder_key(source);
    let dest_key = folder_key(dest);
    if source_key != dest_key {
        if dest_key.starts_with(&format!("{source_key}/")) {
            return Err("Save the configuration beside the source folder, not inside it.".into());
        }
        // The stale-file pass below lists dest relative to dest — when source
        // sits inside dest, the source's own files are listed as "stale" and
        // deleted by the act of saving them.
        if source_key.starts_with(&format!("{dest_key}/")) {
            return Err("Save the configuration beside the source folder, not around it.".into());
        }
        // Without this the copy merges into whatever is already at dest —
        // stale configs survive with fresh sidecars. The removal runs after
        // the copy succeeds so a copy failure never deletes destination files.
        // Stale/kept must cover every copied file, not just .xml — a
        // removed non-XML file or an orphan .md5 sidecar would otherwise
        // survive every save.
        // A list failure means stale files get fresh sidecars — fail the
        // save instead of silently merging. A missing destination has no
        // stale files by definition.
        let stale = if dest.exists() {
            list_tree(dest)?
        } else {
            Vec::new()
        };
        // A failed source list would empty `kept` and delete every file at
        // dest — fail the save instead.
        // Compare on lowercase keys: the filesystem resolves
        // case-insensitively, so dest/a.xml is covered by source/A.xml —
        // a case-sensitive compare would delete the file it just copied.
        let kept: std::collections::HashSet<String> = list_tree(source)?
            .into_iter()
            .map(|rel| rel.to_lowercase())
            .collect();
        copy_tree(source, dest, 0)?;
        for rel in stale
            .iter()
            .filter(|rel| !kept.contains(&rel.to_lowercase()))
        {
            if let Ok(stale) = under(dest, rel) {
                // A deletion that fails leaves the stale file in the tree —
                // and commit_integrity would then certify it with a fresh
                // sidecar as part of the saved configuration. Same failure
                // contract the stale listing carries: refuse the save
                // instead of silently merging. NotFound is the desired end
                // state already (a concurrent cleanup), not a failure.
                for victim in [stale.clone(), sidecar_path(&stale)] {
                    match fs::remove_file(&victim) {
                        Ok(()) => {}
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                        Err(err) => {
                            return Err(format!(
                                "Could not remove stale {}: {err}",
                                victim.display()
                            ))
                        }
                    }
                }
            }
        }
    } else if !dest.exists() {
        fs::create_dir_all(dest).map_err(|err| err.to_string())?;
    }
    for (rel, xml) in &writes {
        let target = under(dest, rel)?;
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
        }
        scan_kit_core::atomic_write(&target, xml.as_bytes())
            .map_err(|err| format!("Could not write {}: {err}", target.display()))?;
    }
    let refreshed = commit_integrity(dest)?;
    let dest_text = dest.to_string_lossy().to_string();
    let _ = with_store(db, |conn| {
        store::set_config_settings(conn, Some(&dest_text), hide)
    });
    Ok(json!({
        "path": dest_text,
        "files": list_xml(dest)?,
        "sidecars": refreshed,
    }))
}

pub fn tune(input: &Value) -> Result<Value, String> {
    let workflow = text(input, "workflow")?;
    let mut xml = text(input, "xml")?.to_owned();
    if let Some(form) = input.get("form") {
        xml = apply_form(&xml, form)?;
    }
    let data_dir = match input.get("data_dir") {
        None | Some(Value::Null) => String::new(),
        Some(value) => value
            .as_str()
            .ok_or("data_dir must be a string")?
            .trim()
            .to_owned(),
    };
    let session_ids = strings(input, "session_ids")?;
    if session_ids.is_empty() {
        return Err("Select at least one session.".into());
    }
    if data_dir.is_empty() {
        return Err("Enter the folder containing session data.".into());
    }
    let root = Path::new(&data_dir);
    if !root.is_dir() {
        return Err("Session data folder is not a directory.".into());
    }
    let mut found = Vec::new();
    let mut warnings = Vec::new();
    for session_id in &session_ids {
        if session_present(root, session_id) {
            found.push(session_id.clone());
        } else {
            warnings.push(format!(
                "Session {session_id} was not found under {data_dir}."
            ));
        }
    }
    if found.is_empty() {
        return Err(format!("No selected sessions were found under {data_dir}."));
    }
    let mut seen = std::collections::HashSet::new();
    found.retain(|id| seen.insert(id.clone()));
    let params = input.get("params").cloned().unwrap_or_else(|| json!({}));
    if !params.is_object() {
        return Err("params must be an object".to_owned());
    }
    // The catalog declares only "spot" and "timeslice" — a typo must not
    // silently read spot rows instead of timeslices.
    let timeslice = workflow == "position_offset_tuning" && {
        match params.get("data_source") {
            None | Some(Value::Null) => false,
            Some(value) => match value.as_str() {
                Some("spot") => false,
                Some("timeslice") => true,
                _ => return Err("data_source must be \"spot\" or \"timeslice\"".into()),
            },
        }
    };
    let spots = load_spots(root, &found, timeslice, &mut warnings);
    let label = if found.len() == 1 {
        found[0].clone()
    } else {
        format!("{} sessions", found.len())
    };
    let mut result = run_tune(workflow, &xml, &spots, &params, &label)?;
    if let Some(list) = result.get_mut("warnings").and_then(Value::as_array_mut) {
        for warning in warnings.into_iter().rev() {
            list.insert(0, json!(warning));
        }
    }
    Ok(result)
}

/// Read-only whole-tree diff: the loaded config folder vs each selected
/// session's `config/` tree (map2map, dcs, nozzle), one column per session.
pub fn diff(input: &Value) -> Result<Value, String> {
    let config_dir = match input.get("config_dir") {
        None | Some(Value::Null) => "",
        Some(value) => value.as_str().ok_or("config_dir must be a string")?.trim(),
    };
    if config_dir.is_empty() {
        return Err("Open a configuration folder.".into());
    }
    let loaded_dir = Path::new(config_dir);
    if !loaded_dir.is_dir() {
        return Err(format!(
            "Configuration folder is not a directory: {}",
            loaded_dir.display()
        ));
    }
    let data_dir = match input.get("data_dir") {
        None | Some(Value::Null) => String::new(),
        Some(value) if !value.is_string() => return Err("data_dir must be a string".into()),
        Some(value) => value.as_str().unwrap_or("").trim().to_owned(),
    };
    let session_ids = strings(input, "session_ids")?;
    if session_ids.is_empty() {
        return Err("Select at least one session.".into());
    }
    let root = Path::new(&data_dir);
    if data_dir.is_empty() || !root.is_dir() {
        return Err("Session data folder is not a directory.".into());
    }
    let mut warnings = Vec::new();
    let mut found = Vec::new();
    for session_id in &session_ids {
        if session_present(root, session_id) {
            found.push(session_id.clone());
        } else {
            warnings.push(format!(
                "Session {session_id} was not found under {data_dir}."
            ));
        }
    }
    if found.is_empty() {
        return Err(format!("No selected sessions were found under {data_dir}."));
    }
    let mut seen = std::collections::HashSet::new();
    found.retain(|id| seen.insert(id.clone()));
    let base_root = diff_root(loaded_dir);
    let mut base_files = walk_files(&base_root)?;
    // The open file diffs its in-memory text (form edits applied) so pending
    // changes are visible; every other file diffs on disk.
    let mut edited = String::new();
    let file_raw = match input.get("file") {
        None | Some(Value::Null) => "",
        Some(value) => value.as_str().ok_or("file must be a string")?,
    };
    let file_rel = file_raw.trim();
    if !file_rel.is_empty() {
        let Some(xml) = input
            .get("xml")
            .and_then(Value::as_str)
            .filter(|xml| !xml.is_empty())
        else {
            return Err("a file diff needs the open file's pending text".into());
        };
        let mut text = xml.to_owned();
        if let Some(form) = input.get("form") {
            text = apply_form(&text, form)?;
        }
        // file_rel must normalize like the walked keys — a
        // backslash/dot-dot spelling would land as a phantom "added"
        // rel while the real file diffs stale bytes unflagged.
        let mut parts = Vec::new();
        for component in std::path::Path::new(file_rel).components() {
            let std::path::Component::Normal(part) = component else {
                return Err(format!("file {file_rel:?} is not inside the config tree"));
            };
            parts.push(part.to_string_lossy().into_owned());
        }
        if parts.is_empty() {
            return Err("file must name a config file".to_owned());
        }
        let file_rel = parts.join("/");
        let rel = match loaded_dir.strip_prefix(&base_root) {
            Ok(sub) if !sub.as_os_str().is_empty() => {
                format!("{}/{file_rel}", relative(&base_root, loaded_dir))
            }
            _ => file_rel.to_owned(),
        };
        let bytes = text.into_bytes();
        if base_files.get(&rel) != Some(&bytes) {
            base_files.insert(rel.clone(), bytes);
            edited = rel;
        }
    }
    let base_key = folder_key(&base_root);
    let mut sessions = Vec::new();
    let mut summary_parts = Vec::new();
    for session_id in &found {
        let session_root = discover::session_directory(root, session_id).join("config");
        // With pending edits the self column still shows the unsaved changes.
        if edited.is_empty()
            && session_root.is_dir()
            && !session_root.is_symlink()
            && folder_key(&session_root) == base_key
        {
            sessions.push(json!({
                "id": session_id,
                "self": true,
                "files": [],
            }));
            summary_parts.push(format!("{session_id}: its own config"));
            continue;
        }
        if !session_root.is_dir() || session_root.is_symlink() {
            sessions.push(json!({
                "id": session_id,
                "warning": format!("No config/ tree in session {session_id}."),
                "files": [],
            }));
            summary_parts.push(format!("{session_id}: no config"));
            continue;
        }
        let session_files = match walk_files(&session_root) {
            Ok(files) => files,
            Err(err) => {
                // One unreadable tree must not sink the other sessions'
                // columns - same downgrade the missing-tree case applies.
                sessions.push(json!({
                    "id": session_id,
                    "warning": format!("Config tree in session {session_id} could not be read: {err}"),
                    "files": [],
                }));
                summary_parts.push(format!("{session_id}: unreadable"));
                continue;
            }
        };
        let files = diff_trees(&base_files, &session_files, &edited);
        let changed = files.iter().filter(|file| file["status"] != "same").count();
        let total = files.len();
        summary_parts.push(format!("{session_id}: {changed} of {total} differ"));
        sessions.push(json!({
            "id": session_id,
            "root": session_root.to_string_lossy(),
            "files": files,
        }));
    }
    Ok(json!({
        "base": base_root.to_string_lossy(),
        "edited": edited,
        "summary": summary_parts.join(" · "),
        "warnings": warnings,
        "sessions": sessions,
        "changed": false,
        "columns": [],
        "rows": [],
    }))
}

/// The innermost `config/` ancestor of the loaded folder, so a loaded
/// `config/map2map` diffs the whole `config/` tree. A folder outside any
/// `config/` tree diffs as-is (a plain copy still path-matches session trees).
fn diff_root(dir: &Path) -> PathBuf {
    for ancestor in dir.ancestors().skip(1) {
        if ancestor
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("config"))
        {
            return ancestor.to_path_buf();
        }
    }
    dir.to_path_buf()
}

// A config tree is XML/MD5 sidecars — nothing in it legitimately approaches
// 64 MiB per file or 256 MiB total. The caps keep `config_diff` pointed at a
// session tree or home directory from buffering gigabytes into memory.
const MAX_FILE_BYTES: u64 = 64 << 20;
const MAX_WALK_BYTES: u64 = 256 << 20;

fn walk_files(root: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut files = BTreeMap::new();
    walk_files_at(root, root, 0, &mut files, &mut 0)?;
    Ok(files)
}

fn walk_files_at(
    root: &Path,
    dir: &Path,
    depth: usize,
    files: &mut BTreeMap<String, Vec<u8>>,
    total: &mut u64,
) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!(
            "config tree is deeper than {} levels under {}",
            MAX_WALK_DEPTH,
            root.display()
        ));
    }
    for entry in fs::read_dir(dir).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let kind = entry.file_type().map_err(|err| err.to_string())?;
        // file_type() does not follow symlinks — a linked directory would pull
        // files from outside the config tree into the diff.
        if kind.is_symlink() {
            continue;
        }
        let path = entry.path();
        if kind.is_dir() {
            walk_files_at(root, &path, depth + 1, files, total)?;
            continue;
        }
        if !kind.is_file() {
            // A FIFO/socket/device is not a config file — reading one can
            // block the walk.
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.ends_with(".md5") {
            continue;
        }
        let over = entry
            .metadata()
            .map(|meta| meta.len() > MAX_FILE_BYTES)
            .unwrap_or(false);
        if over {
            // Present-but-unreadable must not diffs as absent.
            return Err(format!(
                "config file {} exceeds the file cap",
                path.display()
            ));
        }
        {
            let bytes = {
                use std::io::Read;
                let mut file = fs::File::open(&path).map_err(|err| err.to_string())?;
                let mut buf = Vec::new();
                file.by_ref()
                    .take(MAX_FILE_BYTES + 1)
                    .read_to_end(&mut buf)
                    .map_err(|err| err.to_string())?;
                if buf.len() as u64 > MAX_FILE_BYTES {
                    return Err(format!(
                        "config file {} exceeds the file cap",
                        path.display()
                    ));
                }
                buf
            };
            *total = total.saturating_add(bytes.len() as u64);
            if *total > MAX_WALK_BYTES {
                return Err(format!(
                    "config tree under {} exceeds the walk cap",
                    root.display()
                ));
            }
            files.insert(relative(root, &path), bytes);
        }
    }
    Ok(())
}

const DIFF_MAX_BYTES: usize = 1_500_000;
const DIFF_MAX_LINES: usize = 2_000;
const DIFF_CONTEXT: usize = 3;

/// Flat line rows for the diff view: "context" | "add" | "del" carry `old_no`
/// and `new_no` (1-based) plus `text`; "gap" carries `count` of folded lines.
fn diff_trees(
    base: &BTreeMap<String, Vec<u8>>,
    theirs: &BTreeMap<String, Vec<u8>>,
    edited: &str,
) -> Vec<Value> {
    let paths: std::collections::BTreeSet<&String> = base.keys().chain(theirs.keys()).collect();
    let mut files: Vec<(u8, Value)> = Vec::new();
    for rel in paths {
        let ours = base.get(rel);
        let other = theirs.get(rel);
        let (status, lines) = match (ours, other) {
            (None, Some(bytes)) => ("added", whole_file(bytes, "add")),
            (Some(bytes), None) => ("removed", whole_file(bytes, "del")),
            (Some(ours), Some(other)) if ours == other => ("same", Vec::new()),
            (Some(ours), Some(other)) => match diff_lines(ours, other) {
                Some(emitted) => ("changed", emitted),
                None if ours.len() > DIFF_MAX_BYTES || other.len() > DIFF_MAX_BYTES => {
                    ("large", Vec::new())
                }
                None if text_lines(ours).is_none() || text_lines(other).is_none() => {
                    ("binary", Vec::new())
                }
                // Text that diverges past the edit-script cap is changed,
                // not binary — the view just gets no hunks.
                None => ("changed", Vec::new()),
            },
            (None, None) => continue,
        };
        let rank = match status {
            "changed" => 0,
            "added" => 1,
            "removed" => 2,
            "same" => 4,
            _ => 3,
        };
        files.push((
            rank,
            json!({
                "rel": rel,
                "status": status,
                "edited": rel == edited,
                "adds": lines.iter().filter(|line| line["kind"] == "add").count(),
                "dels": lines.iter().filter(|line| line["kind"] == "del").count(),
                "lines": lines,
            }),
        ));
    }
    files.sort_by(|(a, left), (b, right)| {
        a.cmp(b).then(
            left["rel"]
                .as_str()
                .unwrap_or("")
                .cmp(right["rel"].as_str().unwrap_or("")),
        )
    });
    files.into_iter().map(|(_, file)| file).collect()
}

fn text_lines(bytes: &[u8]) -> Option<String> {
    if bytes.len() > DIFF_MAX_BYTES || bytes[..bytes.len().min(8192)].contains(&0) {
        return None;
    }
    Some(String::from_utf8_lossy(bytes).into_owned())
}

fn whole_file(bytes: &[u8], kind: &str) -> Vec<Value> {
    let Some(text) = text_lines(bytes) else {
        return Vec::new();
    };
    let total = text.lines().count();
    let mut lines = Vec::new();
    for (index, text) in text.lines().enumerate() {
        if index >= DIFF_MAX_LINES {
            // Truncating to zero rows read as an empty file — fold the
            // remainder into a gap like the hunk path does.
            lines.push(json!({ "kind": "gap", "count": total - index }));
            break;
        }
        let no = index + 1;
        lines.push(if kind == "add" {
            json!({ "kind": kind, "new_no": no, "text": text })
        } else {
            json!({ "kind": kind, "old_no": no, "text": text })
        });
    }
    lines
}

enum LineOp {
    Equal { old: usize, new: usize },
    Delete { old: usize },
    Insert { new: usize },
}

fn diff_lines(ours: &[u8], theirs: &[u8]) -> Option<Vec<Value>> {
    let old = text_lines(ours)?;
    let new = text_lines(theirs)?;
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let ops = line_ops(&old_lines, &new_lines)?;
    hunk_lines(&ops, &old_lines, &new_lines)
}

/// Shortest line edit script. `ponytail:` aborts past 2_000 edits (the diff
/// view already refuses a longer row list). A longer config with a small edit
/// still returns; a full rewrite comes back as binary.
fn line_ops(old: &[&str], new: &[&str]) -> Option<Vec<LineOp>> {
    let n = old.len() as isize;
    let m = new.len() as isize;
    if n == 0 && m == 0 {
        return Some(Vec::new());
    }
    let limit = (n + m).min(DIFF_MAX_LINES as isize);
    let offset = limit + 1;
    let idx = |k: isize| (k + offset) as usize;
    let mut frontier = vec![0isize; (2 * limit + 3) as usize];
    let mut trace = Vec::new();
    for d in 0..=limit {
        let mut k = -d;
        while k <= d {
            let mut x = if k == -d || (k != d && frontier[idx(k - 1)] < frontier[idx(k + 1)]) {
                frontier[idx(k + 1)]
            } else {
                frontier[idx(k - 1)] + 1
            };
            let mut y = x - k;
            while x < n && y < m && old[x as usize] == new[y as usize] {
                x += 1;
                y += 1;
            }
            frontier[idx(k)] = x;
            if x >= n && y >= m {
                trace.push(frontier.clone());
                return Some(backtrack(&trace, n, m, offset));
            }
            k += 2;
        }
        trace.push(frontier.clone());
    }
    None
}

fn backtrack(trace: &[Vec<isize>], n: isize, m: isize, offset: isize) -> Vec<LineOp> {
    let idx = |k: isize| (k + offset) as usize;
    let mut x = n;
    let mut y = m;
    let mut out = Vec::new();
    for d in (0..trace.len()).rev() {
        let frontier = &trace[d];
        let d = d as isize;
        let k = x - y;
        let prev_k = if k == -d || (k != d && frontier[idx(k - 1)] < frontier[idx(k + 1)]) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = frontier[idx(prev_k)];
        let prev_y = prev_x - prev_k;
        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            out.push(LineOp::Equal {
                old: x as usize,
                new: y as usize,
            });
        }
        if d > 0 {
            if x == prev_x {
                y -= 1;
                out.push(LineOp::Insert { new: y as usize });
            } else {
                x -= 1;
                out.push(LineOp::Delete { old: x as usize });
            }
        }
    }
    out.reverse();
    out
}

fn hunk_lines(ops: &[LineOp], old: &[&str], new: &[&str]) -> Option<Vec<Value>> {
    if ops.iter().all(|op| matches!(op, LineOp::Equal { .. })) {
        return Some(Vec::new());
    }
    let mut ranges = Vec::new();
    let mut cursor = 0;
    while cursor < ops.len() {
        if matches!(ops[cursor], LineOp::Equal { .. }) {
            cursor += 1;
            continue;
        }
        let mut start = cursor;
        let mut before = 0;
        while start > 0 && before < DIFF_CONTEXT && matches!(ops[start - 1], LineOp::Equal { .. }) {
            start -= 1;
            before += 1;
        }
        let mut end = cursor;
        loop {
            while end < ops.len() && !matches!(ops[end], LineOp::Equal { .. }) {
                end += 1;
            }
            let equals_at = end;
            let mut equals = 0;
            while end + equals < ops.len()
                && matches!(ops[end + equals], LineOp::Equal { .. })
                && equals <= DIFF_CONTEXT * 2
            {
                equals += 1;
            }
            let next = end + equals;
            if equals <= DIFF_CONTEXT * 2 && next < ops.len() {
                end = next;
                continue;
            }
            end = equals_at + equals.min(DIFF_CONTEXT);
            break;
        }
        if let Some((_, last_end)) = ranges.last_mut() {
            if start <= *last_end {
                *last_end = (*last_end).max(end);
                cursor = *last_end;
                continue;
            }
        }
        ranges.push((start, end));
        cursor = end;
    }

    let mut lines = Vec::new();
    let mut previous_old = 0usize;
    for (hunk_index, (start, end)) in ranges.iter().copied().enumerate() {
        let old_start = old_pos(ops, start, old.len());
        if hunk_index > 0 {
            let gap = old_start.saturating_sub(previous_old);
            if gap > 0 {
                lines.push(json!({ "kind": "gap", "count": gap }));
                if lines.len() > DIFF_MAX_LINES {
                    return None;
                }
            }
        }
        for op in &ops[start..end] {
            lines.push(match *op {
                LineOp::Equal {
                    old: old_at,
                    new: new_at,
                } => json!({
                    "kind": "context",
                    "old_no": old_at + 1,
                    "new_no": new_at + 1,
                    "text": old[old_at],
                }),
                LineOp::Delete { old: old_at } => json!({
                    "kind": "del",
                    "old_no": old_at + 1,
                    "text": old[old_at],
                }),
                LineOp::Insert { new: new_at } => json!({
                    "kind": "add",
                    "new_no": new_at + 1,
                    "text": new[new_at],
                }),
            });
            if lines.len() > DIFF_MAX_LINES {
                return None;
            }
        }
        previous_old = ops[start..end]
            .iter()
            .rev()
            .find_map(|op| match op {
                LineOp::Equal { old, .. } | LineOp::Delete { old } => Some(old + 1),
                LineOp::Insert { .. } => None,
            })
            .unwrap_or(old_start);
    }
    Some(lines)
}

fn old_pos(ops: &[LineOp], index: usize, old_len: usize) -> usize {
    ops[index..]
        .iter()
        .find_map(|op| match op {
            LineOp::Equal { old, .. } | LineOp::Delete { old } => Some(*old),
            LineOp::Insert { .. } => None,
        })
        .unwrap_or(old_len)
}

pub fn integrity(path: &Path) -> Value {
    let _io = FILE_IO.lock().unwrap_or_else(|err| err.into_inner());
    integrity_value(path)
}

fn load_spots(
    root: &Path,
    sessions: &[String],
    timeslice: bool,
    warnings: &mut Vec<String>,
) -> TuneSpots {
    let mut spots = TuneSpots {
        energy: Vec::new(),
        weight: Vec::new(),
        plan_x: Vec::new(),
        plan_y: Vec::new(),
        measured: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        error: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        sigma: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        mu: [Vec::new(), Vec::new(), Vec::new()],
        charge: Vec::new(),
    };
    for session_id in sessions {
        let table = if timeslice {
            slice_table(root, session_id)
        } else {
            tune_spot_table(root, session_id)
        };
        let n = table.get("energy").map(Vec::len).unwrap_or(0);
        if n == 0 {
            warnings.push(format!(
                "No {} data in {session_id}.",
                if timeslice { "timeslice" } else { "spot" }
            ));
            continue;
        }
        extend_column(&mut spots.energy, &table, "energy", n);
        extend_column(&mut spots.weight, &table, "target_mu", n);
        // Delivered charge is not commanded MU — no table column carries it,
        // so NaN rather than a wrong-semantics duplicate.
        extend_named(&mut spots.charge, &table, "charge", n);
        extend_column(&mut spots.plan_x, &table, "plan_x", n);
        extend_column(&mut spots.plan_y, &table, "plan_y", n);
        for index in 0..4 {
            extend_column(&mut spots.measured[index], &table, MEASURED[index], n);
            extend_named(&mut spots.error[index], &table, ERRORS[index], n);
            let raw = format!("{}_raw", SIGMA[index]);
            let key = if table
                .get(&raw)
                .is_some_and(|values| values.iter().any(|value| value.is_finite()))
            {
                raw
            } else {
                SIGMA[index].to_string()
            };
            extend_column(&mut spots.sigma[index], &table, &key, n);
        }
        for index in 0..3 {
            extend_named(&mut spots.mu[index], &table, DOSE[index], n);
        }
    }
    spots
}

fn extend_column(dest: &mut Vec<f64>, table: &BTreeMap<String, Vec<f32>>, key: &str, n: usize) {
    let values = table.get(key).map(Vec::as_slice).unwrap_or(&[]);
    dest.extend((0..n).map(|index| finite(values.get(index).copied())));
}

fn extend_named(dest: &mut Vec<f64>, table: &BTreeMap<String, Vec<f32>>, key: &str, n: usize) {
    if table.contains_key(key) {
        extend_column(dest, table, key, n);
    } else {
        dest.extend(std::iter::repeat_n(f64::NAN, n));
    }
}

fn finite(value: Option<f32>) -> f64 {
    value
        .map(|value| value as f64)
        .filter(|value| value.is_finite())
        .unwrap_or(f64::NAN)
}

fn session_config_dir(data_dir: &str, session_id: &str) -> Option<PathBuf> {
    let data_dir = data_dir.trim();
    let session_id = session_id.trim();
    if data_dir.is_empty() || session_id.is_empty() {
        return None;
    }
    let session = discover::session_directory(Path::new(data_dir), session_id);
    let dir = session.join("config").join("map2map");
    // Same refusal diff applies — a link at config/ or the session dir
    // would serve files outside the session tree.
    let linked = dir.ancestors().take(2).any(|a| a.is_symlink()) || session.is_symlink();
    (dir.is_dir() && !linked).then_some(dir)
}

fn session_present(root: &Path, session_id: &str) -> bool {
    // Err is present-but-unreadable, never absence — a faulted probe must
    // not emit a false "session not found".
    for name in ["input_map.csv", "spot_data.csv"] {
        match discover::try_read_session_file(root, session_id, name) {
            Ok(Some(_)) | Err(_) => return true,
            Ok(None) => {}
        }
    }
    // Timeslice files live under layer-N/run-M/, not the root —
    // a session holding only nested timeslices is still present.
    // ponytail: list_timeslice_paths cannot tell a walk fault from an empty
    // session — a timeslice-only session behind a read_dir error still reads
    // absent. Thread the walk's failed flag through if that shows up.
    !discover::list_timeslice_paths(&discover::session_directory(root, session_id)).is_empty()
}

const MAX_WALK_DEPTH: usize = 32;

fn list_xml(root: &Path) -> Result<Vec<String>, String> {
    let mut files = Vec::new();
    walk_xml(root, root, 0, &mut files)?;
    files.sort();
    Ok(files)
}

fn walk_xml(root: &Path, dir: &Path, depth: usize, files: &mut Vec<String>) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!(
            "config tree is deeper than {} levels under {}",
            MAX_WALK_DEPTH,
            root.display()
        ));
    }
    for entry in fs::read_dir(dir).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let kind = entry.file_type().map_err(|err| err.to_string())?;
        // file_type() does not follow symlinks — a linked directory could also
        // loop the walk or list files from outside the config tree.
        if kind.is_symlink() {
            continue;
        }
        let path = entry.path();
        if kind.is_dir() {
            walk_xml(root, &path, depth + 1, files)?;
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if kind.is_file() && name.ends_with(".xml") {
            files.push(relative(root, &path));
        }
    }
    Ok(())
}

/// Every regular file under `dir`, rel-keyed like [`walk_xml`] but without
/// the `.xml` filter — save cleanup needs the non-XML and sidecar view too.
fn walk_list(root: &Path, dir: &Path, depth: usize, files: &mut Vec<String>) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!(
            "config tree is deeper than {} levels under {}",
            MAX_WALK_DEPTH,
            root.display()
        ));
    }
    for entry in fs::read_dir(dir).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let kind = entry.file_type().map_err(|err| err.to_string())?;
        if kind.is_symlink() {
            continue;
        }
        let path = entry.path();
        if kind.is_dir() {
            walk_list(root, &path, depth + 1, files)?;
            continue;
        }
        if kind.is_file() {
            files.push(relative(root, &path));
        }
    }
    Ok(())
}

fn list_tree(root: &Path) -> Result<Vec<String>, String> {
    let mut files = Vec::new();
    walk_list(root, root, 0, &mut files)?;
    Ok(files)
}

fn commit_integrity(root: &Path) -> Result<usize, String> {
    let files = list_xml(root)?;
    for rel in &files {
        commit_file(&under(root, rel)?)?;
    }
    Ok(files.len())
}

fn commit_file(path: &Path) -> Result<(), String> {
    // Same cap read_form enforces — an integrity pass on a giant file must
    // error, not buffer it.
    let mut file = fs::File::open(path).map_err(|err| err.to_string())?;
    let bytes =
        crate::discover::read_capped(&mut file, &path.display().to_string(), MAX_FILE_BYTES)?;
    let salt = random_salt();
    let digest = hex_digest(&bytes, salt);
    let mtime = pyramid_mtime(path)?;
    let sidecar = sidecar_path(path);
    scan_kit_core::atomic_write(&sidecar, &pack_sidecar(&digest, salt, mtime)?)
        .map_err(|err| format!("Could not write {}: {err}", sidecar.display()))
}

fn integrity_value(path: &Path) -> Value {
    let (status, label) = verify_file(path);
    json!({ "status": status, "label": label })
}

fn verify_file(path: &Path) -> (&'static str, String) {
    if !path.is_file() {
        return ("SOURCE_FILE_NOT_EXIST", "Data file missing".into());
    }
    let sidecar = sidecar_path(path);
    if !sidecar.is_file() {
        return ("HASH_FILE_NOT_EXIST", "No .md5 sidecar".into());
    }
    let bytes = match fs::read(&sidecar) {
        Ok(bytes) => bytes,
        Err(_) => return ("READ_ERR", "Sidecar unreadable or corrupt".into()),
    };
    let (digest, salt, stored) = match parse_sidecar(&bytes) {
        Ok(parsed) => parsed,
        Err(_) => return ("READ_ERR", "Sidecar unreadable or corrupt".into()),
    };
    let file = match fs::File::open(path)
        .map_err(|err| err.to_string())
        .and_then(|mut file| {
            crate::discover::read_capped(&mut file, &path.display().to_string(), MAX_FILE_BYTES)
        }) {
        Ok(bytes) => bytes,
        Err(_) => return ("OPEN_ERR", "Open error".into()),
    };
    if hex_digest(&file, salt) != digest {
        return ("HASH_ERR", "Digest mismatch".into());
    }
    match pyramid_mtime(path) {
        Ok(actual) if actual == stored => ("OK", "OK — sidecar matches file".into()),
        Ok(_) => ("TIMESTAMP_ERR", "Timestamp mismatch".into()),
        Err(_) => ("TIMESTAMP_ERR", "Timestamp mismatch".into()),
    }
}

fn hex_digest(bytes: &[u8], salt: i32) -> String {
    let mut hasher = Md5::new();
    hasher.update(bytes);
    hasher.update(salt.to_string().as_bytes());
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn pack_sidecar(digest: &str, salt: i32, mtime: i64) -> Result<Vec<u8>, String> {
    if digest.len() != 32 {
        return Err(format!("digest must be 32 hex chars, got {}", digest.len()));
    }
    let mut out = Vec::with_capacity(52);
    out.extend_from_slice(&32u64.to_le_bytes());
    out.extend_from_slice(&(salt as u32).to_le_bytes());
    out.extend_from_slice(digest.as_bytes());
    out.extend_from_slice(&mtime.to_le_bytes());
    Ok(out)
}

fn parse_sidecar(data: &[u8]) -> Result<(String, i32, i64), String> {
    if data.len() < 52 {
        return Err(format!("sidecar too short ({} bytes)", data.len()));
    }
    let hex_len = u64::from_le_bytes(data[0..8].try_into().unwrap());
    if hex_len > 1024 {
        return Err(format!("implausible digest length {hex_len}"));
    }
    let salt = i32::from_le_bytes(data[8..12].try_into().unwrap());
    let end = 12 + hex_len as usize;
    if data.len() < end + 8 {
        return Err("sidecar truncated".into());
    }
    let digest = std::str::from_utf8(&data[12..end])
        .map_err(|_| "digest is not ASCII".to_owned())?
        .to_owned();
    let mtime = i64::from_le_bytes(data[end..end + 8].try_into().unwrap());
    Ok((digest, salt, mtime))
}

// ponytail: mirrors the Pyramid .md5 sidecar convention — the stored mtime
// carries the local offset at commit time, so a DST switch or timezone move
// re-verifies an untouched file as TIMESTAMP_ERR. Recopying the sidecar heals
// it; the format is fixed for compatibility.
fn pyramid_mtime(path: &Path) -> Result<i64, String> {
    let modified = fs::metadata(path)
        .and_then(|meta| meta.modified())
        .map_err(|err| err.to_string())?;
    let unix = modified
        .duration_since(UNIX_EPOCH)
        .map_err(|err| err.to_string())?
        .as_secs() as i64;
    let naive = chrono::DateTime::from_timestamp(unix, 0)
        .ok_or_else(|| "mtime is out of range".to_owned())?
        .naive_utc();
    match Local.from_local_datetime(&naive) {
        chrono::LocalResult::Single(local) => Ok(local.timestamp()),
        chrono::LocalResult::Ambiguous(earliest, _) => Ok(earliest.timestamp()),
        chrono::LocalResult::None => Ok(unix),
    }
}

fn random_salt() -> i32 {
    static TICK: AtomicU64 = AtomicU64::new(1);
    let tick = TICK.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let mixed = nanos ^ tick.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (mixed as u32 & 0x7fff_ffff) as i32
}

fn sidecar_path(path: &Path) -> PathBuf {
    // Append at the OsStr level — `display()` mojibake's non-UTF-8 names and
    // two distinct files would stamp the same mangled sidecar.
    let mut name = path.as_os_str().to_os_string();
    name.push(".md5");
    PathBuf::from(name)
}

fn relative(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn under(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let path = Path::new(rel);
    // Normal components only: ParentDir escapes, and on Windows a rooted or
    // prefixed component is not absolute but still replaces the joined root
    // — the same check materialize uses in location.rs.
    if !path
        .components()
        .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(format!("config path escapes the folder: {rel}"));
    }
    // A DOS device stem (`con`, `nul.xml`) is a Normal component but the
    // write resolves to the device — client_name guards device names the
    // same way.
    let dos = |stem: &std::ffi::OsStr| {
        matches!(
            stem.to_string_lossy().to_ascii_uppercase().as_str(),
            "CON"
                | "PRN"
                | "AUX"
                | "NUL"
                | "COM1"
                | "COM2"
                | "COM3"
                | "COM4"
                | "COM5"
                | "COM6"
                | "COM7"
                | "COM8"
                | "COM9"
                | "LPT1"
                | "LPT2"
                | "LPT3"
                | "LPT4"
                | "LPT5"
                | "LPT6"
                | "LPT7"
                | "LPT8"
                | "LPT9"
        )
    };
    if path
        .components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part),
            _ => None,
        })
        .any(|part| {
            let text = part.to_string_lossy();
            let stem = text
                .trim_end_matches(['.', ' '])
                .split('.')
                .next()
                .unwrap_or_default();
            dos(std::ffi::OsStr::new(stem))
        })
    {
        return Err(format!("config path uses a reserved name: {rel}"));
    }
    Ok(root.join(path))
}

fn folder_key(path: &Path) -> String {
    // Canonicalize the deepest existing ancestor — a missing parent leaves a
    // typed spelling (no verbatim prefix, no on-disk case) that misses the
    // source-inside-dest checks entirely.
    let mut probe = path;
    let mut tail = Vec::new();
    let normalized = loop {
        if probe.exists() {
            break probe.canonicalize().unwrap_or_else(|_| probe.to_path_buf());
        }
        match (probe.parent(), probe.file_name()) {
            (Some(parent), Some(name)) => {
                tail.push(name.to_os_string());
                probe = parent;
            }
            _ => break probe.to_path_buf(),
        }
    };
    let normalized = tail
        .iter()
        .rev()
        .fold(normalized, |acc, name| acc.join(name));
    // A relative tail keeps the key relative and slips past the
    // source-inside-dest prefix checks — anchor it at the cwd.
    let normalized = if normalized.is_absolute() {
        normalized
    } else {
        std::env::current_dir().unwrap_or_default().join(normalized)
    };
    normalized
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_owned()
}

fn copy_tree(source: &Path, dest: &Path, depth: usize) -> Result<(), String> {
    if depth > MAX_WALK_DEPTH {
        return Err(format!(
            "config tree is deeper than {} levels under {}",
            MAX_WALK_DEPTH,
            source.display()
        ));
    }
    fs::create_dir_all(dest).map_err(|err| err.to_string())?;
    for entry in fs::read_dir(source).map_err(|err| err.to_string())? {
        let entry = entry.map_err(|err| err.to_string())?;
        let kind = entry.file_type().map_err(|err| err.to_string())?;
        // file_type() does not follow symlinks — copying a link's target would
        // pull outside content into the saved tree and a link loop recurses.
        if kind.is_symlink() {
            continue;
        }
        let from = entry.path();
        let to = dest.join(entry.file_name());
        if kind.is_dir() {
            copy_tree(&from, &to, depth + 1)?;
        } else if kind.is_file() {
            let mut file = fs::File::open(&from)
                .map_err(|err| format!("Could not copy {}: {err}", from.display()))?;
            let bytes = crate::discover::read_capped(
                &mut file,
                &from.display().to_string(),
                MAX_FILE_BYTES,
            )
            .map_err(|err| format!("Could not copy {}: {err}", from.display()))?;
            scan_kit_core::atomic_write(&to, &bytes)
                .map_err(|err| format!("Could not copy {}: {err}", from.display()))?;
        }
    }
    Ok(())
}

fn text<'a>(input: &'a Value, key: &str) -> Result<&'a str, String> {
    input
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{key} is required"))
}

fn strings(input: &Value, key: &str) -> Result<Vec<String>, String> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(value) => value
            .as_array()
            .ok_or_else(|| format!("{key} must be an array"))?
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::trim)
                    .map(str::to_owned)
                    .ok_or_else(|| format!("{key} must be an array of strings"))
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|items| items.into_iter().filter(|item| !item.is_empty()).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // [req:SK-CYB-004]
    #[test]
    fn an_oversized_config_file_is_refused() {
        let dir = std::env::temp_dir().join(format!("sk_cfg_big_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("big.xml");
        let file = std::fs::File::create(&path).unwrap();
        file.set_len(MAX_FILE_BYTES + 1).unwrap();
        drop(file);
        assert!(read_form(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // [req:SK-SFTW-045]
    #[test]
    fn a_sidecar_round_trip_is_52_bytes() {
        let packed = pack_sidecar(&"a".repeat(32), 12345, 0x6A1F_D124).unwrap();
        assert_eq!(packed.len(), 52);
        let (digest, salt, mtime) = parse_sidecar(&packed).unwrap();
        assert_eq!(digest, "a".repeat(32));
        assert_eq!(salt, 12345);
        assert_eq!(mtime, 0x6A1F_D124);
    }

    // [req:SK-SFTW-033] [req:SK-SFTW-045]
    #[test]
    fn commit_then_verify_matches_the_file() {
        let dir = std::env::temp_dir().join(format!("scan-kit-md5-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let xml = dir.join("devices.xml");
        fs::write(&xml, b"<devices/>\n").unwrap();
        commit_file(&xml).unwrap();
        assert_eq!(verify_file(&xml).0, "OK");
        let _ = fs::remove_dir_all(&dir);
    }

    // [req:SK-SFTW-045]
    #[test]
    fn saving_a_folder_copies_the_tree_and_refreshes_sidecars() {
        let root = std::env::temp_dir().join(format!("scan-kit-cfg-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let source = root.join("source");
        let dest = root.join("dest");
        fs::create_dir_all(source.join("map2map")).unwrap();
        fs::write(
            source.join("map2map/devices.xml"),
            b"<devices><keep/></devices>\n",
        )
        .unwrap();
        fs::write(source.join("map2map/other.xml"), b"<other/>\n").unwrap();
        let db = root.join("test.sqlite");
        let saved = save_folder(
            &db,
            &source,
            &dest,
            &json!([{ "rel": "map2map/devices.xml", "xml": "<devices><edited/></devices>\n" }]),
            Some(true),
        )
        .unwrap();
        let written = fs::read_to_string(dest.join("map2map/devices.xml")).unwrap();
        assert!(written.contains("<edited"));
        assert!(dest.join("map2map/other.xml").is_file());
        assert!(dest.join("map2map/devices.xml.md5").is_file());
        assert!(dest.join("map2map/other.xml.md5").is_file());
        assert_eq!(verify_file(&dest.join("map2map/devices.xml")).0, "OK");
        assert_eq!(saved["sidecars"], 2);
        let _ = fs::remove_dir_all(&root);
    }

    // Needs developer-mode/admin privilege to create symlinks on Windows.
    #[test]
    #[ignore = "needs symlink privilege on Windows"]
    fn a_config_walk_does_not_follow_symlinked_dirs() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-cfglink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        let source = root.join("source");
        let outside = root.join("outside");
        fs::create_dir_all(source.join("map2map")).unwrap();
        fs::create_dir_all(outside.join("secret")).unwrap();
        fs::write(source.join("map2map/devices.xml"), b"<devices/>\n").unwrap();
        fs::write(outside.join("secret/leak.xml"), b"<leak/>\n").unwrap();
        // Symlink creation needs extra privilege on Windows — the test is
        // #[ignore]'d so a privilege refusal can't masquerade as coverage.
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, source.join("linked"));
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_dir(&outside, source.join("linked"));
        #[cfg(not(any(unix, windows)))]
        let linked: std::io::Result<()> = Ok(());
        linked.expect("symlink privilege is required for this test");

        assert_eq!(list_xml(&source).unwrap(), ["map2map/devices.xml"]);
        assert_eq!(walk_files(&source).unwrap().len(), 1);
        copy_tree(&source, &root.join("dest"), 0).unwrap();
        assert!(!root.join("dest/linked/secret/leak.xml").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unreadable_session_archive_is_present_not_absent() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-present-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        // A faulted probe must not emit a false "session not found".
        let bad = root.join("sess.zip");
        fs::write(&bad, b"not a zip archive at all").unwrap();
        assert!(session_present(&bad, "sess"));
        // A readable store without the session's files is genuinely absent.
        assert!(!session_present(&root, "sess"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_sigma_tune_uses_spot_rows_from_the_session_folder() {
        let root = std::env::temp_dir().join(format!("scan-kit-tune-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let session = root.join("sess");
        fs::create_dir_all(&session).unwrap();
        fs::write(
            session.join("input_map.csv"),
            "energy,charge_req,x_position,y_position\n100,0.02,0,0\n100,0.02,0,0\n100,0.02,0,0\n",
        )
        .unwrap();
        fs::write(
            session.join("spot_data.csv"),
            "ic1_total_dose_spot,r_ic1_x_spot_sigma\n0.02,2\n0.02,2.5\n0.02,3\n",
        )
        .unwrap();
        let xml = r#"<devices><ion_chamber><device name="IC_1_X"/><beam_sigma_conversions in_units="MEV" out_units="mm" min_energy="70" max_energy="250" K0="1" K1="0" K2="0" K3="0"/></ion_chamber></devices>"#;
        let result = tune(&json!({
            "workflow": "sigma_tuning",
            "xml": xml,
            "data_dir": root.to_string_lossy(),
            "session_ids": ["sess"],
            "params": {}
        }))
        .unwrap();
        assert_eq!(result["changed"], true);
        assert!(result["summary"].as_str().unwrap().contains("from sess"));
        assert!(!result["xml"].as_str().unwrap().contains("K0=\"1\""));
        let cells = preview_row(&result, "IC_1", "70").as_array().unwrap();
        // K0 rewrites (change); the new band holds 2 of 3 samples (the largest
        // escapes past the top edge), up from 0 of 3 — improved but below
        // 100%, so warn.
        assert_eq!(cells[4]["tone"], "change");
        assert_eq!(cells[5]["text"], "0.0%");
        assert_eq!(cells[5]["tone"], "bad");
        assert_eq!(cells[6]["text"], "66.7%");
        assert_eq!(cells[6]["tone"], "warn");
        assert!(cells[3].get("tone").is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sigma_tuning_prefers_raw_spot_sigma() {
        let root = std::env::temp_dir().join(format!("scan-kit-tune-raw-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let session = root.join("sess");
        fs::create_dir_all(&session).unwrap();
        fs::write(
            session.join("input_map.csv"),
            "energy,charge_req,x_position,y_position\n100,0.02,0,0\n100,0.02,10,0\n100,0.02,-10,0\n",
        )
        .unwrap();
        fs::write(
            session.join("spot_data.csv"),
            "ic1_total_dose_spot,r_ic1_x_spot_sigma,r_ic1_x_spot_sigma_raw\n0.02,4,1.4\n0.02,5,1.5\n0.02,6,1.6\n",
        )
        .unwrap();
        let xml = r#"<devices><ion_chamber><device name="IC_1_X"/><beam_sigma_conversions in_units="MEV" out_units="mm" min_energy="70" max_energy="250" K0="1" K1="0" K2="0" K3="0"/></ion_chamber></devices>"#;
        let result = tune(&json!({
            "workflow": "sigma_tuning",
            "xml": xml,
            "data_dir": root.to_string_lossy(),
            "session_ids": ["sess"],
            "params": {}
        }))
        .unwrap();
        let after = preview_number(&result, "IC_1", "70", 4);
        // raw 1.4 mm ×2 = 2.8 min; 1% headroom below it, then the ±20% band.
        assert!(
            (after - 3.465).abs() < 0.02,
            "K0 {after} followed the processed sigma column"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn an_unknown_data_source_is_rejected() {
        let root = std::env::temp_dir().join(format!("scan-kit-ds-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let session = root.join("sess");
        fs::create_dir_all(&session).unwrap();
        fs::write(session.join("input_map.csv"), "energy\n100\n").unwrap();
        let xml = r#"<devices><ion_chamber><device name="IC_1_Y"/><zero_offset_at_iso_mm>1.0</zero_offset_at_iso_mm></ion_chamber></devices>"#;
        let tune_with = |source: Value| {
            tune(&json!({
                "workflow": "position_offset_tuning",
                "xml": xml,
                "data_dir": root.to_string_lossy(),
                "session_ids": ["sess"],
                "params": { "data_source": source }
            }))
        };
        // A typo errors instead of silently reading spot rows.
        assert!(tune_with(json!("timeslic")).is_err());
        assert!(tune_with(json!(5)).is_err());
        // The declared sources and an absent param still run.
        for source in [json!("spot"), json!("timeslice"), Value::Null] {
            assert!(tune_with(source).is_ok());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    #[ignore = "diagnostic: needs test_data/logs, which is not committed"]
    fn session_1093436476_tunes_its_map2map_devices() {
        let logs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data/logs");
        let devices = logs.join("1093436476/1093436476/config/map2map/devices.xml");
        if !devices.is_file() {
            return;
        }
        let db = std::env::temp_dir().join(format!(
            "scan-kit-tune-1093436476-{}.sqlite",
            std::process::id()
        ));
        let _ = fs::remove_file(&db);
        let opened =
            open_folder(&db, None, Some(&logs.to_string_lossy()), Some("1093436476")).unwrap();
        let path = opened["path"].as_str().unwrap().replace('\\', "/");
        assert!(
            path.ends_with("1093436476/1093436476/config/map2map"),
            "{path}"
        );
        assert!(opened["files"]
            .as_array()
            .unwrap()
            .iter()
            .any(|file| file.as_str() == Some("devices.xml")));

        let xml = fs::read_to_string(&devices).unwrap();
        let form = config_form(&xml).unwrap();
        assert!(form_has(&form, "IC 1 X", true));

        let sigma = tune(&json!({
            "workflow": "sigma_tuning",
            "xml": &xml,
            "data_dir": logs.to_string_lossy(),
            "session_ids": ["1093436476"],
            "params": {}
        }))
        .unwrap();
        assert_eq!(sigma["changed"], true, "{sigma}");
        let k0 = preview_number(&sigma, "IC_1", "179.5", 4);
        assert!(
            (2.0..6.0).contains(&k0),
            "180 MeV K0 {k0} is outside the raw-sigma band"
        );

        for workflow in ["position_offset_tuning", "ic_distance_tuning", "kmu_tuning"] {
            let result = tune(&json!({
                "workflow": workflow,
                "xml": &xml,
                "data_dir": logs.to_string_lossy(),
                "session_ids": ["1093436476"],
                "params": {}
            }))
            .unwrap_or_else(|err| panic!("{workflow}: {err}"));
            assert_eq!(result["changed"], true, "{workflow}: {}", result["summary"]);
        }
        let _ = fs::remove_file(&db);
    }

    #[test]
    #[ignore = "diagnostic: needs test_data/, which is not committed"]
    fn known_fixture_digests_match_when_the_files_are_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../test_data/1943968267/1943968267/config/map2map");
        if !root.is_dir() {
            return;
        }
        let known = [
            (
                "tolerances.xml",
                "590c408d80858321baae5d070f384f85",
                0x0425_5B44_i32,
            ),
            (
                "Input.xml",
                "7c132b67956e13f28ab75081d22982a2",
                0xDD0C_1658_u32 as i32,
            ),
            (
                "Database.xml",
                "e0f6de7f3cc46c2a194f5bc7b8a0b63d",
                0xDA29_3505_u32 as i32,
            ),
            (
                "devices.xml",
                "0d15ddb0df181a9696b1c3a8233c8eff",
                0xC70E_F424_u32 as i32,
            ),
        ];
        for (name, digest, salt) in known {
            let path = root.join(name);
            if !path.is_file() {
                continue;
            }
            let bytes = fs::read(sidecar_path(&path)).unwrap();
            let (found, found_salt, _) = parse_sidecar(&bytes).unwrap();
            assert_eq!(found, digest, "{name}");
            assert_eq!(found_salt, salt, "{name}");
            let file = fs::read(&path).unwrap();
            assert_eq!(hex_digest(&file, found_salt), digest, "{name}");
        }
    }

    // [req:SK-SFTW-045]
    #[test]
    fn a_config_diff_covers_the_whole_config_tree() {
        let root = std::env::temp_dir().join(format!("scan-kit-diff-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let loaded = root.join("loaded/config/map2map");
        fs::create_dir_all(&loaded).unwrap();
        fs::write(loaded.join("devices.xml"), "<devices><a/></devices>\n").unwrap();
        fs::write(loaded.join("devices.xml.md5"), b"sidecar").unwrap();
        fs::write(root.join("loaded/config/extra.xml"), "<extra/>\n").unwrap();
        fs::create_dir_all(root.join("loaded/config/nozzle")).unwrap();
        fs::write(root.join("loaded/config/nozzle/n.json"), "{\"a\":1}\n").unwrap();
        let session = root.join("sess");
        fs::create_dir_all(session.join("config/dcs")).unwrap();
        fs::create_dir_all(session.join("config/map2map")).unwrap();
        fs::create_dir_all(session.join("config/nozzle")).unwrap();
        fs::write(session.join("input_map.csv"), "energy\n100\n").unwrap();
        fs::write(
            session.join("config/map2map/devices.xml"),
            "<devices><b/></devices>\n",
        )
        .unwrap();
        fs::write(session.join("config/dcs/x.xml"), "<x/>\n").unwrap();
        fs::write(session.join("config/nozzle/n.json"), "{\"a\":1}\n").unwrap();

        let result = diff(&json!({
            "config_dir": loaded.to_string_lossy(),
            "file": "devices.xml",
            "xml": "<devices><edited/></devices>\n",
            "data_dir": root.to_string_lossy(),
            "session_ids": ["sess"],
        }))
        .unwrap();

        assert!(result["base"]
            .as_str()
            .unwrap()
            .replace('\\', "/")
            .ends_with("loaded/config"));
        assert_eq!(result["edited"], "map2map/devices.xml");
        let files = result["sessions"][0]["files"].as_array().unwrap();
        let status = |rel: &str| {
            files
                .iter()
                .find(|file| file["rel"] == rel)
                .unwrap_or_else(|| panic!("no {rel} in {files:?}"))
        };
        assert_eq!(status("map2map/devices.xml")["status"], "changed");
        assert_eq!(status("map2map/devices.xml")["edited"], true);
        assert!(status("map2map/devices.xml")["lines"]
            .as_array()
            .unwrap()
            .iter()
            .any(|line| line["kind"] == "del" && line["text"] == "<devices><edited/></devices>"));
        assert_eq!(status("dcs/x.xml")["status"], "added");
        assert_eq!(status("extra.xml")["status"], "removed");
        assert_eq!(status("nozzle/n.json")["status"], "same");
        assert!(files
            .iter()
            .all(|file| file["rel"] != "map2map/devices.xml.md5"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_missing_session_config_is_a_warning_not_an_error() {
        let root = std::env::temp_dir().join(format!("scan-kit-diff-miss-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let loaded = root.join("loaded/map2map");
        fs::create_dir_all(&loaded).unwrap();
        fs::write(loaded.join("devices.xml"), "<devices/>\n").unwrap();
        let session = root.join("sess");
        fs::create_dir_all(&session).unwrap();
        fs::write(session.join("input_map.csv"), "energy\n100\n").unwrap();

        let result = diff(&json!({
            "config_dir": loaded.to_string_lossy(),
            "file": "",
            "data_dir": root.to_string_lossy(),
            "session_ids": ["sess"],
        }))
        .unwrap();
        assert!(result["sessions"][0]["warning"]
            .as_str()
            .unwrap()
            .contains("No config/"));
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-033]
    #[test]
    fn a_diff_against_the_owning_session_is_flagged_self() {
        let root = std::env::temp_dir().join(format!("scan-kit-diff-self-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let loaded = root.join("sess/config/map2map");
        fs::create_dir_all(&loaded).unwrap();
        fs::write(loaded.join("devices.xml"), "<devices/>\n").unwrap();
        fs::write(root.join("sess/input_map.csv"), "energy\n100\n").unwrap();

        // The desktop always sends the open file's text; identical content
        // must not defeat the self check.
        let result = diff(&json!({
            "config_dir": loaded.to_string_lossy(),
            "file": "devices.xml",
            "xml": "<devices/>\n",
            "data_dir": root.to_string_lossy(),
            "session_ids": ["sess"],
        }))
        .unwrap();
        assert_eq!(result["sessions"][0]["self"], true);
        assert!(result["sessions"][0]["files"]
            .as_array()
            .unwrap()
            .is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_line_diff_keeps_three_lines_of_context_and_folds_the_middle() {
        let old = (0..20).map(|i| format!("l{i}\n")).collect::<String>();
        let new = (0..20)
            .map(|i| {
                if i == 1 || i == 12 {
                    format!("x{i}\n")
                } else {
                    format!("l{i}\n")
                }
            })
            .collect::<String>();
        let lines = super::diff_lines(old.as_bytes(), new.as_bytes()).unwrap();
        assert_eq!(
            lines
                .iter()
                .map(|row| row["kind"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "context", "del", "add", "context", "context", "context", "gap", "context",
                "context", "context", "del", "add", "context", "context", "context",
            ]
        );
        assert_eq!(lines[1]["text"], "l1");
        assert_eq!(lines[1]["old_no"], 2);
        assert_eq!(lines[2]["text"], "x1");
        assert_eq!(lines[2]["new_no"], 2);
        assert_eq!(lines[6]["count"], 4);
        assert_eq!(lines[10]["old_no"], 13);
        assert_eq!(lines[11]["new_no"], 13);
    }

    #[test]
    fn a_line_diff_numbers_inserts_deletes_and_an_empty_side() {
        let edited = super::diff_lines(b"a\nb\nc\n", b"a\nx\nb\n").unwrap();
        assert_eq!(edited[0]["kind"], "context");
        assert_eq!(edited[0]["old_no"], 1);
        assert_eq!(edited[0]["new_no"], 1);
        assert_eq!(edited[1]["kind"], "add");
        assert_eq!(edited[1]["text"], "x");
        assert_eq!(edited[1]["new_no"], 2);
        assert_eq!(edited[2]["text"], "b");
        assert_eq!(edited[2]["old_no"], 2);
        assert_eq!(edited[2]["new_no"], 3);
        assert_eq!(edited[3]["kind"], "del");
        assert_eq!(edited[3]["text"], "c");
        assert_eq!(edited[3]["old_no"], 3);

        let added = super::diff_lines(b"", b"a\nb\n").unwrap();
        assert_eq!(added.len(), 2);
        assert_eq!(added[0]["kind"], "add");
        assert_eq!(added[0]["new_no"], 1);
        assert_eq!(added[1]["text"], "b");

        let removed = super::diff_lines(b"a\nb\n", b"").unwrap();
        assert_eq!(removed.len(), 2);
        assert_eq!(removed[0]["kind"], "del");
        assert_eq!(removed[1]["old_no"], 2);
        assert_eq!(removed[1]["text"], "b");
    }

    fn preview_row<'a>(result: &'a Value, device: &str, energy: &str) -> &'a Value {
        let rows = result["rows"].as_array().expect("preview rows");
        rows.iter()
            .find(|row| {
                let cells = row.as_array().expect("row");
                cells.first().and_then(|cell| cell["text"].as_str()) == Some(device)
                    && cells
                        .get(1)
                        .and_then(|cell| cell["text"].as_str())
                        .is_some_and(|text| text.starts_with(energy))
            })
            .unwrap_or_else(|| panic!("no {device} row starting {energy} in {result}"))
    }

    fn preview_number(result: &Value, device: &str, energy: &str, column: usize) -> f64 {
        preview_row(result, device, energy).as_array().unwrap()[column]["text"]
            .as_str()
            .unwrap()
            .split(' ')
            .next()
            .unwrap()
            .parse()
            .unwrap()
    }

    #[test]
    fn an_oversized_whole_file_folds_into_a_gap_row() {
        let text = "line\n".repeat(3000);
        let rows = whole_file(text.as_bytes(), "add");
        assert_eq!(rows.len(), DIFF_MAX_LINES + 1);
        assert_eq!(rows[DIFF_MAX_LINES]["kind"], "gap");
        assert_eq!(rows[DIFF_MAX_LINES]["count"], 1000);
    }

    #[test]
    fn a_save_removes_stale_non_xml_files_and_orphan_sidecars() {
        let dir = std::env::temp_dir().join(format!("sk_r24_stale_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(source.join("nozzle")).unwrap();
        std::fs::create_dir_all(dest.join("nozzle")).unwrap();
        std::fs::write(source.join("a.xml"), "<a/>").unwrap();
        std::fs::write(dest.join("nozzle/old.json"), "{}").unwrap();
        std::fs::write(dest.join("gone.xml.md5"), "deadbeef").unwrap();
        let files = json!([{ "rel": "a.xml", "xml": "<a/>" }]);
        save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).unwrap();
        assert!(!dest.join("nozzle/old.json").exists());
        assert!(!dest.join("gone.xml.md5").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stale_file_that_cannot_be_deleted_fails_the_save() {
        // A removal error used to be ignored — the stale file then received
        // a fresh sidecar certifying it as part of the saved configuration.
        // The sidecar path as a directory fails remove_file on every
        // platform (std clears read-only attributes, so a read-only file
        // is not portable failure injection).
        let dir = std::env::temp_dir().join(format!("sk_r9_stalelock_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(dest.join("old.xml.md5")).unwrap();
        std::fs::write(source.join("a.xml"), "<a/>").unwrap();
        std::fs::write(dest.join("old.xml"), "<old/>").unwrap();
        std::fs::write(dest.join("old.xml.md5/keep"), "x").unwrap();
        let files = json!([{ "rel": "a.xml", "xml": "<a/>" }]);
        assert!(save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_write_naming_a_directory_fails_before_any_file_lands() {
        let dir = std::env::temp_dir().join(format!("sk_r24_dir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(dest.join("sub")).unwrap();
        let files = json!([
            { "rel": "sub", "xml": "<x/>" },
            { "rel": "other.xml", "xml": "<y/>" }
        ]);
        assert!(save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).is_err());
        // The invalid target must be caught before any write persists.
        assert!(!dest.join("other.xml").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_write_under_a_regular_file_fails_before_any_file_lands() {
        let dir = std::env::temp_dir().join(format!("sk_r29_file_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(&dest).unwrap();
        // "sub" is a file at the destination, so sub/x.xml fails mid-write.
        std::fs::write(dest.join("sub"), "not a dir").unwrap();
        let files = json!([
            { "rel": "sub/x.xml", "xml": "<x/>" },
            { "rel": "other.xml", "xml": "<y/>" }
        ]);
        assert!(save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).is_err());
        assert!(!dest.join("other.xml").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn under_rejects_anchored_and_prefixed_paths() {
        let root = std::path::Path::new(if cfg!(windows) { "C:\\lib" } else { "/lib" });
        assert!(under(root, "a/b.xml").is_ok());
        assert!(under(root, "../x.xml").is_err());
        // Windows-only components: a rooted path and a drive-prefixed one
        // both replaced the joined root even though neither is_absolute().
        if cfg!(windows) {
            assert!(under(root, "\\escape.xml").is_err());
            assert!(under(root, "C:evil.xml").is_err());
        }
    }

    #[test]
    fn under_rejects_dos_device_stems() {
        let root = std::path::Path::new(if cfg!(windows) { "C:\\lib" } else { "/lib" });
        assert!(under(root, "con.xml").is_err());
        assert!(under(root, "sub/nul").is_err());
        assert!(under(root, "COM1.xml").is_err());
        assert!(under(root, "lpt9.cfg").is_err());
        assert!(under(root, "console.xml").is_ok());
        assert!(under(root, "auxiliary.xml").is_ok());
    }

    #[test]
    fn a_write_naming_a_source_directory_fails_before_any_file_lands() {
        // The tree copy materializes the source shape into dest first — a
        // rel that is a directory in the SOURCE must fail validation before
        // any file persists, or the write errors mid-save on a half-copied
        // destination.
        let dir = std::env::temp_dir().join(format!("sk_r33_src_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(source.join("sub")).unwrap();
        std::fs::create_dir_all(&dest).unwrap();
        let files = json!([
            { "rel": "sub", "xml": "<x/>" },
            { "rel": "other.xml", "xml": "<y/>" }
        ]);
        assert!(save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).is_err());
        assert!(!dest.join("other.xml").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_bom_prefixed_xml_file_is_still_xml() {
        // BOM-emitting editors produce files that read fine — save_folder's
        // XML check must not refuse to write them back.
        let dir = std::env::temp_dir().join(format!("sk_r33_bom_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(&source).unwrap();
        let files = json!([{ "rel": "a.xml", "xml": "\u{feff}<a/>" }]);
        save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).unwrap();
        assert!(dest.join("a.xml").is_file());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_empty_rel_is_rejected_before_any_file_lands() {
        let dir = std::env::temp_dir().join(format!("sk_r33_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("src");
        let dest = dir.join("dst");
        std::fs::create_dir_all(&source).unwrap();
        std::fs::create_dir_all(&dest).unwrap();
        let files = json!([
            { "rel": "", "xml": "<x/>" },
            { "rel": "other.xml", "xml": "<y/>" }
        ]);
        assert!(save_folder(&dir.join("db.sqlite"), &source, &dest, &files, None).is_err());
        assert!(!dest.join("other.xml").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
    fn form_has(node: &Value, title: &str, collapsible: bool) -> bool {
        let titled = node.get("title").and_then(Value::as_str) == Some(title);
        let folds = node.get("collapsible").and_then(Value::as_bool) == Some(true);
        if titled && (!collapsible || folds) {
            return true;
        }
        node.get("nodes")
            .and_then(Value::as_array)
            .is_some_and(|nodes| {
                nodes
                    .iter()
                    .any(|child| form_has(child, title, collapsible))
            })
    }
    #[test]
    fn saving_into_a_parent_of_the_source_is_rejected() {
        // The stale-file pass lists dest-relative paths — with source inside
        // dest the source's own files were listed as stale and deleted.
        let root = std::env::temp_dir().join(format!("scan-kit-cfg-anc-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let source = root.join("cfg");
        fs::create_dir_all(source.join("map2map")).unwrap();
        fs::write(
            source.join("map2map/devices.xml"),
            b"<devices/>
",
        )
        .unwrap();
        let db = root.join("test.sqlite");
        let result = save_folder(&db, &source, &root, &json!([]), None);
        assert!(result.is_err(), "source inside dest must not be saved");
        assert!(
            source.join("map2map/devices.xml").exists(),
            "source survived"
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn saving_two_levels_under_source_is_rejected() {
        // The inside-source check must hold when dest's parent does not exist
        // yet — the typed path alone slips past a plain canonicalize.
        let root = std::env::temp_dir().join(format!("scan-kit-cfg-deep-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let source = root.join("cfg");
        fs::create_dir_all(source.join("map2map")).unwrap();
        fs::write(source.join("map2map/devices.xml"), b"<devices/>\n").unwrap();
        let db = root.join("test.sqlite");
        let dest = source.join("a/b");
        let result = save_folder(&db, &source, &dest, &json!([]), None);
        assert!(result.is_err(), "dest inside source must not be saved");
        let _ = fs::remove_dir_all(&root);
    }
}
