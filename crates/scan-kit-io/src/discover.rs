//! Session discovery. Archives are read in memory and not unpacked.
//!
//! A library walk classifies each directory once. A session or a DICOM exam is
//! not walked further. Anything else is a container, up to eight levels.
//! Symlinks are not followed. A file walk inside one session is separate.
//!
//! ponytail: directory walks inside a session stop at depth 6, which covers
//! `layer-N/run-M`. A session laid out deeper than that needs a longer walk.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;

pub(crate) type ZipCache = HashMap<PathBuf, (String, i64, i64)>;

pub(crate) fn io_workers(items: usize) -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(items.max(1))
}

pub(crate) const ARCHIVE_SUFFIXES: &[(&str, &str)] = &[
    (".tar.gz", "tar"),
    (".tar.bz2", "tar"),
    (".tar.xz", "tar"),
    (".tgz", "tar"),
    (".tar", "tar"),
    (".zip", "zip"),
];

#[derive(Clone, Debug)]
pub struct Discovered {
    pub session_id: String,
    pub storage_path: PathBuf,
    pub kind: &'static str,
}

#[derive(Clone, Debug)]
pub(crate) struct ExamHit {
    pub study_uid: String,
    pub folder_name: String,
    pub storage_path: PathBuf,
    pub patient_name: String,
    pub patient_id: String,
    pub study_date: String,
    pub study_description: String,
    pub file_count: i64,
}

pub(crate) struct Found {
    pub entries: Vec<Discovered>,
    pub skipped: Vec<String>,
    pub exams: Vec<ExamHit>,
    /// Some directories could not be listed — the index must not treat the
    /// missing entries as deleted.
    pub walk_failed: bool,
}

#[cfg(test)]
pub(crate) fn discover(
    root: &Path,
    keep: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<Found, String> {
    discover_with_cache(root, &HashMap::new(), keep)
}

pub(crate) fn discover_with_cache(
    root: &Path,
    zip_cache: &ZipCache,
    keep: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<Found, String> {
    let text = root.to_string_lossy();
    if crate::location::is_remote_location(&text) {
        return crate::location::discover_remote(&text, keep);
    }
    if !keep(0, 0) {
        return Err("cancelled".into());
    }
    let mut entries = Vec::new();
    let mut seen_ids = HashSet::new();
    let mut skipped = Vec::new();
    let mut pending_archives = Vec::new();
    let mut exams = Vec::new();
    let mut seen_exams = HashSet::new();
    let mut walk_failed = false;
    if is_unpacked_session(root, &mut walk_failed) {
        if let Some(session_id) = file_name(root) {
            add_directory_seen(
                &mut entries,
                &mut seen_ids,
                &mut skipped,
                Discovered {
                    session_id,
                    storage_path: root.to_path_buf(),
                    kind: "directory",
                },
                "",
            );
        }
    } else if let Some(exam) = exam_in(root, &mut walk_failed, keep) {
        add_exam_seen(&mut exams, &mut seen_exams, &mut skipped, exam, "");
    } else {
        walk_local(
            root,
            root,
            0,
            &mut entries,
            &mut seen_ids,
            &mut skipped,
            &mut pending_archives,
            &mut exams,
            &mut seen_exams,
            &mut walk_failed,
            keep,
        )?;
    }
    let archives = resolve_archives(pending_archives, zip_cache, keep)?;
    add_archives_seen(&mut entries, &mut seen_ids, &mut skipped, archives);
    exams.sort_by(|left, right| left.folder_name.cmp(&right.folder_name));
    Ok(Found {
        entries,
        skipped,
        exams,
        walk_failed,
    })
}

struct PendingArchive {
    path: PathBuf,
    rel: String,
    stem: String,
    kind: &'static str,
}

fn resolve_one_archive(item: PendingArchive, zip_cache: &ZipCache) -> (Discovered, String) {
    let session_id = if item.kind == "zip" {
        cached_zip_id(&item.path, zip_cache)
            .or_else(|| zip_session_dir(&item.path))
            .unwrap_or(item.stem)
    } else {
        item.stem
    };
    (
        Discovered {
            session_id,
            storage_path: item.path,
            kind: item.kind,
        },
        item.rel,
    )
}

fn cached_zip_id(path: &Path, zip_cache: &ZipCache) -> Option<String> {
    let (cached_id, cached_mtime, cached_size) = zip_cache.get(path)?;
    let (mtime, size) = file_fingerprint(path)?;
    (mtime == *cached_mtime && size == *cached_size).then(|| cached_id.clone())
}

fn resolve_archives(
    pending: Vec<PendingArchive>,
    zip_cache: &ZipCache,
    keep: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<Vec<(Discovered, String)>, String> {
    let zip_count = pending.iter().filter(|item| item.kind == "zip").count();
    if zip_count < 4 {
        let mut out = Vec::with_capacity(pending.len());
        for item in pending {
            if !keep(0, 0) {
                return Err("cancelled".into());
            }
            out.push(resolve_one_archive(item, zip_cache));
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(pending.len());
    let mut iter = pending.into_iter();
    loop {
        let chunk: Vec<PendingArchive> = iter.by_ref().take(64).collect();
        if chunk.is_empty() {
            break;
        }
        if !keep(0, 0) {
            return Err("cancelled".into());
        }
        let workers = io_workers(chunk.len());
        let cursor = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<(Discovered, String)>>> =
            (0..chunk.len()).map(|_| Mutex::new(None)).collect();
        thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let idx = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = chunk.get(idx) else { break };
                    let session_id = if item.kind == "zip" {
                        cached_zip_id(&item.path, zip_cache)
                            .or_else(|| zip_session_dir(&item.path))
                            .unwrap_or_else(|| item.stem.clone())
                    } else {
                        item.stem.clone()
                    };
                    let resolved = (
                        Discovered {
                            session_id,
                            storage_path: item.path.clone(),
                            kind: item.kind,
                        },
                        item.rel.clone(),
                    );
                    *slots[idx].lock().unwrap_or_else(|err| err.into_inner()) = Some(resolved);
                });
            }
        });
        for slot in slots {
            if let Some(resolved) = slot.into_inner().unwrap_or_else(|err| err.into_inner()) {
                out.push(resolved);
            }
        }
    }
    Ok(out)
}

fn walk_local(
    library: &Path,
    dir: &Path,
    depth: u32,
    entries: &mut Vec<Discovered>,
    seen_ids: &mut HashSet<String>,
    skipped: &mut Vec<String>,
    archives: &mut Vec<PendingArchive>,
    exams: &mut Vec<ExamHit>,
    seen_exams: &mut HashSet<String>,
    walk_failed: &mut bool,
    keep: &mut dyn FnMut(u64, u64) -> bool,
) -> Result<(), String> {
    if depth >= crate::location::NEST_DEPTH {
        // An unvisited subtree is not an empty one — flag it like an
        // unreadable dir so delete_missing can't prune below the cap.
        *walk_failed = true;
        return Ok(());
    }
    // The remote walk honours keep at every recursion — a slow local share
    // needs the same cancel path. Returning Err matters: a partial Found
    // would look like mass deletion to delete_missing.
    if !keep(0, 0) {
        return Err("cancelled".into());
    }
    let Ok(read) = fs::read_dir(dir) else {
        // An unreadable dir is not an empty one — a partial listing must not
        // look like "every session was deleted" to delete_missing.
        *walk_failed = true;
        skipped.push(relative(library, dir));
        return Ok(());
    };
    // An errored entry or failed file_type() must not look like a deleted
    // session — delete_missing prunes rows for ids absent from the walk.
    let mut children = Vec::new();
    for entry in read {
        match entry {
            Ok(entry) => children.push(entry),
            Err(_) => *walk_failed = true,
        }
    }
    children.sort_by_key(|entry| entry.file_name());
    let mut dir_paths = Vec::new();
    let mut file_paths = Vec::new();
    for child in children {
        let Ok(kind) = child.file_type() else {
            *walk_failed = true;
            continue;
        };
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            dir_paths.push(child.path());
        } else if kind.is_file() {
            file_paths.push(child.path());
        }
    }
    let session_flags = probe_unpacked_sessions(&dir_paths, walk_failed);
    let mut sessions = HashSet::new();
    for (idx, path) in dir_paths.iter().enumerate() {
        if !session_flags[idx] {
            continue;
        }
        let Some(session_id) = file_name(path) else {
            continue;
        };
        let rel = relative(library, path);
        add_directory_seen(
            entries,
            seen_ids,
            skipped,
            Discovered {
                session_id,
                storage_path: path.clone(),
                kind: "directory",
            },
            &rel,
        );
        sessions.insert(idx);
    }
    for path in file_paths {
        let Some(name) = file_name(&path) else {
            continue;
        };
        let Some((stem, kind)) = archive_kind(&name) else {
            continue;
        };
        let rel = relative(library, &path);
        archives.push(PendingArchive {
            path,
            rel,
            stem,
            kind,
        });
    }
    for (idx, path) in dir_paths.into_iter().enumerate() {
        // A leftover download staging dir holds a bare "session/" tree that
        // would catalog as a ghost session — it is not real storage.
        if sessions.contains(&idx)
            || path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with(".session_staging-"))
        {
            continue;
        }
        if !keep(0, 0) {
            return Err("cancelled".into());
        }
        if let Some(exam) = exam_in(&path, walk_failed, keep) {
            add_exam_seen(exams, seen_exams, skipped, exam, &relative(library, &path));
            continue;
        }
        walk_local(
            library,
            &path,
            depth + 1,
            entries,
            seen_ids,
            skipped,
            archives,
            exams,
            seen_exams,
            walk_failed,
            keep,
        )?;
    }
    Ok(())
}

fn probe_unpacked_sessions(dirs: &[PathBuf], walk_failed: &mut bool) -> Vec<bool> {
    if dirs.len() < 16 {
        return dirs
            .iter()
            .map(|path| is_unpacked_session(path, walk_failed))
            .collect();
    }
    let workers = io_workers(dirs.len());
    let cursor = AtomicUsize::new(0);
    let any_failed = AtomicBool::new(false);
    let flags: Vec<AtomicBool> = (0..dirs.len()).map(|_| AtomicBool::new(false)).collect();
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = cursor.fetch_add(1, Ordering::Relaxed);
                let Some(path) = dirs.get(idx) else { break };
                let mut failed = false;
                if is_unpacked_session(path, &mut failed) {
                    flags[idx].store(true, Ordering::Relaxed);
                }
                if failed {
                    any_failed.store(true, Ordering::Relaxed);
                }
            });
        }
    });
    if any_failed.load(Ordering::Relaxed) {
        *walk_failed = true;
    }
    flags.into_iter().map(AtomicBool::into_inner).collect()
}

/// True when an unpacked session lives anywhere below `dir` within the
/// discovery depth — such a directory is a container, never an exam.
fn holds_session(
    dir: &Path,
    depth: u32,
    walk_failed: &mut bool,
    keep: &mut dyn FnMut(u64, u64) -> bool,
) -> bool {
    // A cancelled probe answers false; the walk's next keep check aborts.
    if depth >= crate::location::NEST_DEPTH || !keep(0, 0) {
        return false;
    }
    if is_unpacked_session(dir, walk_failed) {
        return true;
    }
    let Ok(read) = fs::read_dir(dir) else {
        // An unlistable dir might hold a session — never an exam candidate.
        *walk_failed = true;
        return true;
    };
    for entry in read {
        let Ok(entry) = entry else {
            *walk_failed = true;
            return true;
        };
        let Ok(kind) = entry.file_type() else {
            *walk_failed = true;
            return true;
        };
        if kind.is_dir()
            && !kind.is_symlink()
            && holds_session(&entry.path(), depth + 1, walk_failed, keep)
        {
            return true;
        }
    }
    false
}

fn is_non_dicom_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "zip"
            | "tar"
            | "gz"
            | "tgz"
            | "bz2"
            | "xz"
            | "csv"
            | "txt"
            | "json"
            | "xml"
            | "md5"
            | "sqlite"
            | "sqlite-wal"
            | "sqlite-shm"
            | "log"
            | "pdf"
            | "png"
            | "jpg"
            | "jpeg"
            | "webp"
            | "svg"
            | "html"
            | "md"
            | "ini"
            | "cfg"
            | "yaml"
            | "yml"
            | "toml"
    )
}

fn exam_in(
    dir: &Path,
    walk_failed: &mut bool,
    keep: &mut dyn FnMut(u64, u64) -> bool,
) -> Option<ExamHit> {
    if !keep(0, 0) {
        return None;
    }
    let folder_name = file_name(dir)?;
    let mut files = Vec::new();
    let mut count = 0i64;
    let Ok(read) = fs::read_dir(dir) else {
        *walk_failed = true;
        return None;
    };
    for entry in read {
        let Ok(entry) = entry else {
            *walk_failed = true;
            return None;
        };
        let Ok(kind) = entry.file_type() else {
            *walk_failed = true;
            return None;
        };
        if kind.is_symlink() {
            continue;
        }
        if kind.is_file() {
            count += 1;
            files.push(entry.path());
        }
    }
    if files.is_empty() {
        return None;
    }
    files.sort();
    let sample = files
        .into_iter()
        .find(|path| !is_non_dicom_extension(path) && scan_kit_dicom::file_is_dicom(path))?;
    // A stray .dcm beside session folders does not make this an exam — the
    // walk must keep descending or the nested sessions disappear.
    if holds_session(dir, 0, walk_failed, keep) || !keep(0, 0) {
        return None;
    }
    let peek = scan_kit_dicom::peek_file(&sample);
    // An unreadable or non-DICOM sample is not an exam - a folder-name uid
    // fabricates a phantom record, and classifying here stops the walk
    // from ever reaching archives nested under the directory.
    if peek.study_uid.is_empty() {
        return None;
    }
    let study_uid = peek.study_uid;
    Some(ExamHit {
        study_uid,
        folder_name,
        storage_path: dir.to_path_buf(),
        patient_name: peek.patient_name,
        patient_id: peek.patient_id,
        study_date: peek.study_date,
        study_description: peek.study_description,
        file_count: count,
    })
}

pub(crate) fn add_exam(
    exams: &mut Vec<ExamHit>,
    skipped: &mut Vec<String>,
    exam: ExamHit,
    rel: &str,
) {
    if exams.iter().any(|have| have.study_uid == exam.study_uid) {
        skipped.push(format!("{} ({rel})", exam.study_uid));
        return;
    }
    exams.push(exam);
}

pub(crate) fn add_exam_seen(
    exams: &mut Vec<ExamHit>,
    seen: &mut HashSet<String>,
    skipped: &mut Vec<String>,
    exam: ExamHit,
    rel: &str,
) {
    if !seen.insert(exam.study_uid.clone()) {
        skipped.push(format!("{} ({rel})", exam.study_uid));
        return;
    }
    exams.push(exam);
}

pub(crate) fn add_directory(
    entries: &mut Vec<Discovered>,
    skipped: &mut Vec<String>,
    entry: Discovered,
    rel: &str,
) {
    if !valid_session_id(&entry.session_id) {
        skipped.push(format!("{} ({rel})", entry.session_id));
        return;
    }
    if entries
        .iter()
        .any(|have| have.session_id == entry.session_id)
    {
        skipped.push(format!("{} ({rel})", entry.session_id));
        return;
    }
    entries.push(entry);
}

pub(crate) fn add_directory_seen(
    entries: &mut Vec<Discovered>,
    seen: &mut HashSet<String>,
    skipped: &mut Vec<String>,
    entry: Discovered,
    rel: &str,
) {
    if !valid_session_id(&entry.session_id) {
        skipped.push(format!("{} ({rel})", entry.session_id));
        return;
    }
    if !seen.insert(entry.session_id.clone()) {
        skipped.push(format!("{} ({rel})", entry.session_id));
        return;
    }
    entries.push(entry);
}

pub(crate) fn add_archives(
    entries: &mut Vec<Discovered>,
    skipped: &mut Vec<String>,
    archives: Vec<(Discovered, String)>,
) {
    let mut seen: HashSet<String> = entries.iter().map(|have| have.session_id.clone()).collect();
    add_archives_seen(entries, &mut seen, skipped, archives);
}

pub(crate) fn add_archives_seen(
    entries: &mut Vec<Discovered>,
    seen: &mut HashSet<String>,
    skipped: &mut Vec<String>,
    archives: Vec<(Discovered, String)>,
) {
    for (entry, rel) in archives {
        if !seen.insert(entry.session_id.clone()) {
            skipped.push(format!("{} ({rel})", entry.session_id));
            continue;
        }
        entries.push(entry);
    }
    entries.sort_by(|left, right| left.session_id.cmp(&right.session_id));
    skipped.sort();
}

fn relative(library: &Path, path: &Path) -> String {
    path.strip_prefix(library)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn file_fingerprint(path: &Path) -> Option<(i64, i64)> {
    let meta = fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let nanos = modified
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    Some((nanos as u64 as i64, meta.len() as i64))
}

fn local_session_root(storage: &Path, session_id: &str) -> PathBuf {
    if !valid_session_id(session_id) {
        return storage.join("\0invalid");
    }
    let flat = storage.join(session_id);
    if unlinked_dir(&flat) {
        let nested = flat.join(session_id);
        if unlinked_dir(&nested) && marker_file(&nested.join("input_map.csv")) {
            return nested;
        }
        if marker_file(&flat.join("input_map.csv")) {
            return flat;
        }
    }
    if storage.file_name().is_some_and(|name| name == session_id)
        && marker_file(&storage.join("input_map.csv"))
    {
        return storage.to_path_buf();
    }
    flat
}

fn dir_fingerprint(storage: &Path, root: &Path) -> Option<(i64, i64)> {
    let nested = root != storage;
    let served = root.join("termination_summary.txt");
    let outer = storage.join("termination_summary.txt");
    let served_rows = root.join("input_map.csv");
    let outer_rows = storage.join("input_map.csv");
    let mut probe_paths = Vec::with_capacity(6);
    for base in [root, storage] {
        probe_paths.push(base.join("input_map.csv"));
        probe_paths.push(base.join("spot_data.csv"));
    }
    probe_paths.push(served.clone());
    probe_paths.push(outer.clone());
    probe_paths.sort();
    probe_paths.dedup();

    // Stat each distinct candidate once — the metadata answers both is_file()
    // target selection and the extra-probe mix.
    let probed: Vec<(PathBuf, Option<fs::Metadata>)> = probe_paths
        .into_iter()
        .map(|path| {
            let meta = fs::metadata(&path).ok();
            (path, meta)
        })
        .collect();
    let meta_of = |candidate: &Path| -> Option<&fs::Metadata> {
        probed
            .binary_search_by(|(p, _)| p.as_path().cmp(candidate))
            .ok()
            .and_then(|idx| probed[idx].1.as_ref())
    };
    let is_file = |candidate: &Path| meta_of(candidate).is_some_and(fs::Metadata::is_file);

    let (target, root_meta_owned) = if is_file(&served) {
        (served, None)
    } else if !nested && is_file(&outer) {
        (outer, None)
    } else if is_file(&served_rows) {
        (served_rows, None)
    } else if !nested && is_file(&outer_rows) {
        (outer_rows, None)
    } else {
        // Still capturing: the inner session dir changes, the outer does not.
        (root.to_path_buf(), fs::metadata(root).ok())
    };
    let meta = match root_meta_owned.as_ref() {
        Some(meta) => meta,
        None => meta_of(&target)?,
    };
    let modified = meta.modified().ok()?;
    let mut nanos = modified
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let mut size = meta.len();
    for (probe, probe_meta) in &probed {
        // Mix rather than max: a rewrite that does not take the newest mtime
        // still moves the fingerprint. The combine must not be commutative
        // or self-cancelling — xor lets two same-stamp probes cancel out and
        // a later pair of equal rewrites cancel identically, hiding the
        // change. Multiply-add is order-dependent and never cancels.
        if *probe != target {
            if let Some(meta) = probe_meta {
                if let Some(extra) = meta
                    .modified()
                    .ok()
                    .and_then(|stamp| stamp.duration_since(std::time::UNIX_EPOCH).ok())
                {
                    nanos = nanos
                        .wrapping_mul(0x9E3779B97F4A7C15)
                        .wrapping_add(extra.as_nanos());
                    size = size
                        .wrapping_mul(0x9E3779B97F4A7C15)
                        .wrapping_add(meta.len());
                }
            }
        }
    }
    // Mixed probes are opaque equality tokens, not real timestamps — xor or
    // multiply-add combinations carry no magnitude meaning. Truncate rather
    // than range-check: try_from would read a high-bit mix as "no
    // fingerprint" and leave the row permanently retryable.
    Some((nanos as u64 as i64, size as i64))
}

pub(crate) fn entry_fingerprint(entry: &Discovered) -> Option<(i64, i64)> {
    let text = entry.storage_path.to_string_lossy();
    if crate::location::is_remote_location(&text) {
        return crate::location::remote_fingerprint(&text, &entry.session_id);
    }
    if entry.kind == "directory" {
        let root = local_session_root(&entry.storage_path, &entry.session_id);
        dir_fingerprint(&entry.storage_path, &root)
    } else {
        file_fingerprint(&entry.storage_path)
    }
}

pub fn storage_fingerprint(storage: &Path, session_id: &str) -> Option<(i64, i64)> {
    let text = storage.to_string_lossy();
    if crate::location::is_remote_location(&text) {
        return crate::location::remote_fingerprint(&text, session_id);
    }
    if storage.is_dir() {
        let root = session_directory(storage, session_id);
        dir_fingerprint(storage, &root)
    } else {
        file_fingerprint(storage)
    }
}

/// Lossy wrapper — callers that cannot act on read failure treat it as absence.
/// Hydrate uses the tri-state form so a transient failure never seals.
pub fn read_session_file(storage: &Path, session_id: &str, filename: &str) -> Option<Vec<u8>> {
    try_read_session_file(storage, session_id, filename)
        .ok()
        .flatten()
}

fn read_dir_file(root: &Path, filename: &str) -> Result<Option<Vec<u8>>, String> {
    // Links are refused the same way the walk refuses them — a planted
    // spot_data.csv symlink must not read outside the session dir.
    let path = root.join(filename);
    let meta = match std::fs::symlink_metadata(&path) {
        Ok(meta) => meta,
        // Absent is definitive; anything else (permissions, transient
        // filesystem faults) is present-but-unclassifiable — not absence.
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(format!("{}: {err}", path.display())),
    };
    // A non-regular leaf (including the refused symlink) is deliberately
    // not session data — that is a structural absence, not a failure.
    if !meta.file_type().is_file() {
        return Ok(None);
    }
    // symlink_metadata only inspects the leaf — a symlinked `config/` or
    // `ic_hv_toggle/` component reads outside the session dir too.
    if path
        .ancestors()
        .skip(1)
        .take_while(|ancestor| *ancestor != root)
        .any(|ancestor| ancestor.is_symlink())
    {
        return Ok(None);
    }
    // The leaf is a present regular file — open/read failure is a
    // transient or permission fault, never absence.
    let mut file = fs::File::open(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    read_capped(&mut file, filename, MAX_MEMBER_BYTES).map(Some)
}

fn pick_archive_member(
    members: &[(String, Vec<u8>)],
    roots: &std::collections::BTreeSet<String>,
    session_id: &str,
    filename: &str,
) -> Option<Vec<u8>> {
    let primary = format!("{session_id}/{filename}");
    let nested = format!("/{session_id}/{filename}");
    let suffix = format!("/{filename}");
    if let Some((_, bytes)) = members
        .iter()
        .find(|(name, _)| normalize_member(name) == primary)
    {
        return Some(bytes.clone());
    }
    // An immediate parent equal to the session id is explicit even inside a
    // wrapper (`outer/sess/file`), so sibling trees cannot steal that member.
    if let Some((_, bytes)) = members.iter().find(|(name, _)| {
        let name = normalize_member(name);
        name.ends_with(&nested) && name.split('/').count() <= 3
    }) {
        return Some(bytes.clone());
    }
    // Bare-name and shallow suffix matches are only safe when the archive
    // holds one unlabelled tree — a stray root-level file can't stand in
    // for a sibling's.
    if roots.len() > 1 {
        return None;
    }
    if let Some((_, bytes)) = members
        .iter()
        .find(|(name, _)| normalize_member(name) == filename)
    {
        return Some(bytes.clone());
    }
    members.iter().find_map(|(name, bytes)| {
        let name = normalize_member(name);
        (name.ends_with(&suffix) && name.split('/').count() <= 2).then(|| bytes.clone())
    })
}

fn matches_hydrate_target(name: &str) -> bool {
    const TARGETS: &[&str] = &["termination_summary.txt", "input_map.csv", "spot_data.csv"];
    TARGETS.iter().any(|target| {
        name == *target
            || (name.len() > target.len()
                && name.ends_with(target)
                && name.as_bytes()[name.len() - target.len() - 1] == b'/')
    })
}

/// Open a local session (directory, zip, or tar) once and serve hydrate reads
/// on demand without re-opening or re-decompressing the archive per file.
pub(crate) fn with_local_session_files<T>(
    entry: &Discovered,
    body: impl FnOnce(&mut dyn FnMut(&str) -> Result<Option<Vec<u8>>, String>) -> T,
) -> T {
    if entry.kind == "directory" {
        let root = local_session_root(&entry.storage_path, &entry.session_id);
        let mut read = |filename: &str| read_dir_file(&root, filename);
        return body(&mut read);
    }
    if entry.kind == "zip" {
        let opened = File::open(&entry.storage_path)
            .map_err(|err| format!("{}: {err}", entry.storage_path.display()))
            .and_then(|file| {
                zip::ZipArchive::new(BufReader::new(file))
                    .map_err(|err| format!("{}: {err}", entry.storage_path.display()))
            });
        match opened {
            Err(err) => {
                let mut read = |_: &str| Err(err.clone());
                return body(&mut read);
            }
            Ok(mut archive) => {
                let mut roots = std::collections::BTreeSet::new();
                // Last-wins dedup per normalized name matching read_zip.
                let mut candidates: Vec<(String, Vec<usize>)> = Vec::new();
                for index in 0..archive.len() {
                    let Some(Ok(raw)) = archive.name_for_index(index) else {
                        continue;
                    };
                    if raw.ends_with('/') || raw.ends_with('\\') {
                        continue;
                    }
                    let name = normalize_member(&raw);
                    if let Some(root) = member_root(&name) {
                        roots.insert(root);
                    }
                    if matches_hydrate_target(&name) {
                        if let Some((_, list)) =
                            candidates.iter_mut().find(|(have, _)| *have == name)
                        {
                            list.push(index);
                        } else {
                            candidates.push((name, vec![index]));
                        }
                    }
                }
                let session_id = entry.session_id.as_str();
                let mut read = |filename: &str| -> Result<Option<Vec<u8>>, String> {
                    let primary = format!("{session_id}/{filename}");
                    let nested = format!("/{session_id}/{filename}");
                    let suffix = format!("/{filename}");
                    let mut read_last = |indices: &[usize]| -> Result<Option<Vec<u8>>, String> {
                        for &idx in indices.iter().rev() {
                            let mut member = archive
                                .by_index(idx)
                                .map_err(|err| format!("{filename}: {err}"))?;
                            if member.is_dir() {
                                continue;
                            }
                            return read_capped(&mut member, filename, MAX_MEMBER_BYTES)
                                .map(Some)
                                .map_err(|err| format!("{filename}: {err}"));
                        }
                        Ok(None)
                    };
                    if let Some((_, indices)) = candidates.iter().find(|(name, _)| *name == primary)
                    {
                        if let Some(bytes) = read_last(indices)? {
                            return Ok(Some(bytes));
                        }
                    }
                    if let Some((_, indices)) = candidates
                        .iter()
                        .find(|(name, _)| name.ends_with(&nested) && name.split('/').count() <= 3)
                    {
                        if let Some(bytes) = read_last(indices)? {
                            return Ok(Some(bytes));
                        }
                    }
                    if roots.len() > 1 {
                        return Ok(None);
                    }
                    if let Some((_, indices)) =
                        candidates.iter().find(|(name, _)| *name == filename)
                    {
                        if let Some(bytes) = read_last(indices)? {
                            return Ok(Some(bytes));
                        }
                    }
                    for (name, indices) in &candidates {
                        if name.ends_with(&suffix) && name.split('/').count() <= 2 {
                            if let Some(bytes) = read_last(indices)? {
                                return Ok(Some(bytes));
                            }
                        }
                    }
                    Ok(None)
                };
                return body(&mut read);
            }
        }
    }
    let tar_result = read_tar(&entry.storage_path, &matches_hydrate_target, true)
        .map_err(|err| format!("{}: {err}", entry.storage_path.display()));
    match tar_result {
        Err(err) => {
            let mut read = |_: &str| Err(err.clone());
            body(&mut read)
        }
        Ok((members, roots)) => {
            let session_id = entry.session_id.as_str();
            let mut read =
                |filename: &str| Ok(pick_archive_member(&members, &roots, session_id, filename));
            body(&mut read)
        }
    }
}

/// Tri-state read: `Ok(None)` is definitively absent (or deliberately refused),
/// `Ok(Some)` is read, `Err` is present-but-unreadable or a corrupt store.
/// Callers that certify metadata must not treat `Err` as absence.
pub fn try_read_session_file(
    storage: &Path,
    session_id: &str,
    filename: &str,
) -> Result<Option<Vec<u8>>, String> {
    let text = storage.to_string_lossy();
    if crate::location::is_remote_location(&text) {
        return crate::location::try_read_remote_session_file(&text, session_id, filename);
    }
    if storage.is_dir() {
        let root = directory_session_root(storage, session_id);
        return read_dir_file(&root, filename);
    }
    let primary = format!("{session_id}/{filename}");
    let suffix = format!("/{filename}");
    // An archive that cannot be read at all is corrupt/unreadable storage —
    // every member is present-but-unreadable, not absent.
    let (members, roots) = archive_members_strict(storage, &|name| {
        let name = normalize_member(name);
        name == primary || name == filename || name.ends_with(&suffix)
    })
    .map_err(|err| format!("{}: {err}", storage.display()))?;
    Ok(pick_archive_member(&members, &roots, session_id, filename))
}

/// Timeslice files scoped to `session_id`. A directory storage walks only
/// `session_directory` (never the library root for a foreign id). In an
/// archive, members must live under `{session_id}/`, or the archive must
/// hold a single session tree — the same rule read_session_file uses for
/// its suffix fallback, so a multi-session zip cannot merge a sibling
/// session's rows under this id. `Err` means the store could not be read,
/// not that the session has no timeslices — callers that report "no
/// columns" must not mistake a fault for absence.
pub fn try_read_timeslices_for(storage: &Path, session_id: &str) -> Result<Vec<Vec<u8>>, String> {
    let text = storage.to_string_lossy();
    if crate::location::is_remote_location(&text) {
        // Remote timeslice listing is not wired — the empty answer is a
        // capability gap, not a fault.
        return Ok(Vec::new());
    }
    if storage.is_dir() {
        let root = session_directory(storage, session_id);
        if !root.is_dir() {
            return Ok(Vec::new());
        }
        let mut found = Vec::new();
        if walk_files(&root, &root, 0, &is_timeslice, &mut found) {
            return Err(format!(
                "{}: timeslice files could not be read",
                root.display()
            ));
        }
        found.sort_by_key(|member| timeslice_key(&member.0));
        return Ok(found.into_iter().map(|(_, bytes)| bytes).collect());
    }
    let (members, roots) =
        archive_members_strict(storage, &|name| is_timeslice(&normalize_member(name)))?;
    let mut members = scope_archive_timeslices(members, &roots, session_id);
    members.sort_by_key(|member| timeslice_key(&member.0));
    Ok(members.into_iter().map(|(_, bytes)| bytes).collect())
}

/// Timeslice files in layer/run order. The index is the `layer-N` folder, or
/// `-1` when the path has no layer folder.
pub fn read_timeslice_frames(storage: &Path, session_id: &str) -> Vec<(i64, Vec<u8>)> {
    try_read_timeslice_frames(storage, session_id).unwrap_or_default()
}

/// Strict timeslice frames — same fault contract as
/// [`try_read_timeslices_for`].
pub fn try_read_timeslice_frames(
    storage: &Path,
    session_id: &str,
) -> Result<Vec<(i64, Vec<u8>)>, String> {
    let text = storage.to_string_lossy();
    if crate::location::is_remote_location(&text) {
        return Ok(Vec::new());
    }
    let mut members = if storage.is_dir() {
        // Resolve the same way read_timeslices_for does — a library root +
        // id must not merge sibling sessions' timeslices under one id.
        let root = session_directory(storage, session_id);
        if !root.is_dir() {
            return Ok(Vec::new());
        }
        let mut found = Vec::new();
        if walk_files(&root, &root, 0, &is_timeslice, &mut found) {
            return Err(format!(
                "{}: timeslice files could not be read",
                root.display()
            ));
        }
        found
    } else {
        // The dir branch already walks only the session dir; the archive
        // branch needs the same rule read_timeslices_for uses — a single
        // tree, or members under the session's own prefix.
        let (members, roots) =
            archive_members_strict(storage, &|name| is_timeslice(&normalize_member(name)))?;
        scope_archive_timeslices(members, &roots, session_id)
    };
    members.sort_by_key(|member| timeslice_key(&member.0));
    Ok(members
        .into_iter()
        .map(|(name, bytes)| (timeslice_frame_index(&name), bytes))
        .collect())
}

fn timeslice_frame_index(name: &str) -> i64 {
    let dir_end = name.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    let dir = &name[..dir_end];
    if dir
        .split(['/', '\\'])
        .any(|part| part.starts_with("layer-"))
    {
        number_after(dir, "layer-")
    } else {
        -1
    }
}

/// `is_file` without following links — the walk refuses symlinks, so a
/// `input_map.csv -> elsewhere` must not admit a fake session either.
pub(crate) fn marker_file(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|meta| meta.is_file())
}

/// `is_dir` without following links — a junction'd session dir resolves to
/// files outside the library root, so it is not a session dir.
pub(crate) fn unlinked_dir(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|meta| meta.is_dir() && !meta.file_type().is_symlink())
}

/// Metadata for a walk probe. NotFound is a definitive absence; any other
/// error flags the walk so delete_missing cannot prune on an unprobed path.
fn probe_meta(path: &Path, failed: &mut bool) -> Option<std::fs::Metadata> {
    match path.symlink_metadata() {
        Ok(meta) => Some(meta),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
        Err(_) => {
            *failed = true;
            None
        }
    }
}

fn is_unpacked_session(folder: &Path, stat_failed: &mut bool) -> bool {
    let Some(name) = folder.file_name() else {
        return false;
    };
    let nested = folder.join(name);
    let nested_session = probe_meta(&nested, stat_failed)
        .is_some_and(|meta| meta.is_dir() && !meta.file_type().is_symlink())
        && probe_meta(&nested.join("input_map.csv"), stat_failed)
            .is_some_and(|meta| meta.is_file());
    nested_session
        || probe_meta(&folder.join("input_map.csv"), stat_failed).is_some_and(|meta| meta.is_file())
}

/// Directory that holds one session's files.
///
/// Unpacked logs use either `library/<id>/input_map.csv` or
/// `library/<id>/<id>/input_map.csv`. A miss stays on that session folder.
/// It does not fall back to the library, which would read every other session.
pub fn session_directory(library: &Path, session_id: &str) -> PathBuf {
    if !valid_session_id(session_id) {
        // Never resolve: the library root would read every other session.
        return library.join("\0invalid");
    }
    let flat = library.join(session_id);
    // A junction at `flat` escapes the library — its leaf metadata is fine, so
    // both levels are checked without following links.
    let flat_dir = unlinked_dir(&flat);
    let nested = flat.join(session_id);
    if flat_dir && unlinked_dir(&nested) && marker_file(&nested.join("input_map.csv")) {
        return nested;
    }
    if flat_dir && marker_file(&flat.join("input_map.csv")) {
        return flat;
    }
    if let Some(recorded) = crate::location::recorded_directory(library, session_id) {
        return recorded;
    }
    if let Some(catalog) = crate::location::catalog_directory(library, session_id) {
        return catalog;
    }
    // The root resolves only for the session it actually is — a data dir
    // that is itself a session must not answer every session id with its
    // files (a foreign id reaching here reads the wrong session's map).
    // It runs before recorded_anywhere: that helper parses the "a · b"
    // display-key form, and a real folder literally named "a · b" must not
    // be split onto a different session's directory.
    if library.file_name().is_some_and(|name| name == session_id)
        && marker_file(&library.join("input_map.csv"))
    {
        return library.to_path_buf();
    }
    if let Some(recorded) = crate::location::recorded_anywhere(session_id) {
        return recorded;
    }
    flat
}

fn directory_session_root(folder: &Path, session_id: &str) -> PathBuf {
    session_directory(folder, session_id)
}

pub(crate) fn archive_kind(name: &str) -> Option<(String, &'static str)> {
    let lower = name.to_ascii_lowercase();
    for (suffix, kind) in ARCHIVE_SUFFIXES {
        if lower.ends_with(suffix) {
            let session_id = name[..name.len() - suffix.len()].to_owned();
            if !valid_session_id(&session_id) {
                return None;
            }
            return Some((session_id, *kind));
        }
    }
    None
}

pub(crate) fn archive_identity(path: &Path) -> Option<(String, &'static str)> {
    let (stem, kind) = archive_kind(&file_name(path)?)?;
    // The zip filename is whatever the user typed (`session.zip`); the real
    // session id is the folder wrapped inside. Peeking at a zip's central
    // directory is cheap — a tar would stream the whole archive, so tars
    // keep the filename stem.
    if kind == "zip" {
        if let Some(id) = zip_session_dir(path) {
            return Some((id, kind));
        }
    }
    Some((stem, kind))
}

/// The session folder wrapped inside a zip: the single top-level directory,
/// or the one holding a session marker when extra entries are present.
fn zip_session_dir(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let archive = zip::ZipArchive::new(BufReader::new(file)).ok()?;
    let mut tops = std::collections::HashSet::new();
    let mut markers = std::collections::HashSet::new();
    let mut flat = false;
    for raw in archive.file_names() {
        let Ok(raw) = raw else {
            continue;
        };
        let name = normalize_member(&raw);
        let Some((top, _)) = name.split_once('/') else {
            flat = true;
            continue;
        };
        if !valid_session_id(top) {
            continue;
        }
        tops.insert(top.to_owned());
        if name.ends_with("/input_map.csv") || name.ends_with("/termination_summary.txt") {
            markers.insert(top.to_owned());
        }
    }
    if markers.len() == 1 {
        return markers.into_iter().next();
    }
    // The single-top heuristic means "the session was wrapped in a folder".
    // Root-level files alongside the dir mean a flat-layout archive instead —
    // the lone dir is layer-N, not a session id.
    if tops.len() == 1 && !flat {
        return tops.into_iter().next();
    }
    None
}

fn file_name(path: &Path) -> Option<String> {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
}

pub(crate) use scan_kit_core::valid_session_id;

fn is_timeslice(name: &str) -> bool {
    // Run-index prefixes ("000_timeslice_...") are real frame names —
    // match the leaf's suffix.
    normalize_member(name).ends_with("timeslice_data_device_units.csv")
}

fn timeslice_tree_owner(name: &str) -> Option<String> {
    let normalized = normalize_member(name);
    let parts: Vec<&str> = normalized.split('/').collect();
    parts.windows(2).find_map(|pair| {
        let owner = pair[0];
        let next = pair[1];
        (valid_session_id(owner)
            && !owner.starts_with("layer-")
            && !owner.starts_with("run-")
            && (next.starts_with("layer-")
                || next.starts_with("run-")
                || next == "timeslice_data_device_units.csv"))
            .then(|| owner.to_owned())
    })
}

fn scope_archive_timeslices(
    mut members: Vec<(String, Vec<u8>)>,
    roots: &std::collections::BTreeSet<String>,
    session_id: &str,
) -> Vec<(String, Vec<u8>)> {
    if members
        .iter()
        .any(|(name, _)| timeslice_tree_owner(name).as_deref() == Some(session_id))
    {
        members.retain(|(name, _)| timeslice_tree_owner(name).as_deref() == Some(session_id));
    } else if members
        .iter()
        .any(|(name, _)| timeslice_tree_owner(name).is_some())
        || roots.len() > 1
    {
        // A labelled foreign tree must not fall through the single-tree
        // fallback just because its outer wrapper shares this session's name.
        members.clear();
    }
    members
}

fn timeslice_key(name: &str) -> (i64, i64, String) {
    // Markers live in directory components - a filename containing
    // "layer-9" must not hijack the layer index.
    let dir_end = name.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    let dir = &name[..dir_end];
    (
        if dir
            .split(['/', '\\'])
            .any(|part| part.starts_with("layer-"))
        {
            number_after(dir, "layer-")
        } else {
            -1
        },
        number_after(dir, "run-"),
        normalize_member(name),
    )
}

pub(crate) fn number_after(path: &str, marker: &str) -> i64 {
    // Only a path component that starts with the marker counts — a session
    // named "player-2" or "rerun-3" is not a numbered layer or run.
    let Some(tail) = path
        .split(['/', '\\'])
        .rev()
        .find_map(|part| part.strip_prefix(marker))
    else {
        return 0;
    };
    let digits: String = tail.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    // "layer-x" / "layer-2b" / a digit overflow is not a numbered layer -
    // collapsing it into 0 merges unrelated folders into layer 0.
    if digits.is_empty()
        || tail[digits.len()..]
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphanumeric())
    {
        return -1;
    }
    digits.parse().unwrap_or(-1)
}

fn normalize_member(name: &str) -> String {
    let name = name.replace('\\', "/");
    let name = name.trim_start_matches("./");
    // An absolute member is a second tree member_root cannot see — the
    // suffix matcher would still serve it.
    if name.starts_with('/') {
        return String::new();
    }
    // A mid-path `..` escapes the tree — the member must not bind to a file
    // it only reaches by traversal.
    if name.split('/').any(|part| part == "..") {
        return String::new();
    }
    name.to_owned()
}

/// `true` when the walk or a member read faulted — callers that must not
/// mistake a fault for an empty session check it; the lossy readers drop it.
fn walk_files(
    root: &Path,
    dir: &Path,
    depth: u8,
    want: &dyn Fn(&str) -> bool,
    out: &mut Vec<(String, Vec<u8>)>,
) -> bool {
    // The archive branch caps members and the aggregate; a local session tree
    // is the same trust boundary — bound both before the bytes land.
    // ponytail: a tree over the cap drops the rest silently, and the archive
    // readers do the same — a tail-truncated session still parses as complete.
    let mut total = 0u64;
    let mut failed = false;
    let mut io_failed = false;
    visit_files(
        root,
        dir,
        depth,
        want,
        &mut |name, path| {
            if total >= MAX_MEMBER_BYTES {
                return;
            }
            let Ok(mut file) = fs::File::open(path) else {
                io_failed = true;
                return;
            };
            match read_capped(&mut file, name, MAX_MEMBER_BYTES - total) {
                Ok(bytes) => {
                    total += bytes.len() as u64;
                    out.push((name.to_string(), bytes));
                }
                Err(_) => io_failed = true,
            }
        },
        &mut |_| {},
        &mut failed,
    );
    failed | io_failed
}

/// Timeslice files in layer/run order, without reading them.
///
/// The ordered list stays with the stamp, so a later poll does not walk the
/// session again.
pub(crate) fn list_timeslice_paths(storage: &Path) -> Vec<(i64, PathBuf)> {
    if !storage.is_dir() {
        return Vec::new();
    }
    refresh_slice(storage).1
}

struct SliceWatch {
    dirs: Vec<(PathBuf, u128)>,
    files: Vec<(PathBuf, u128)>,
    paths: Vec<(i64, PathBuf)>,
    stamp: u128,
}

fn slice_watches() -> &'static Mutex<HashMap<PathBuf, SliceWatch>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, SliceWatch>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Length and mtime of each timeslice, or of the archive itself.
///
/// An unchanged session restats the files and layer directories from the last
/// walk. A changed layer directory, or a changed file, walks again.
///
/// ponytail: metadata only, so a same-size rewrite in the same timestamp tick
/// is missed. Hash a prefix if that shows up. 32 sessions stay remembered.
pub fn timeslice_stamp(storage: &Path) -> u128 {
    refresh_slice(storage).0
}

fn refresh_slice(storage: &Path) -> (u128, Vec<(i64, PathBuf)>) {
    if !storage.is_dir() {
        return (meta_stamp(storage), Vec::new());
    }
    let key = storage.to_path_buf();
    if let Some(hit) = slice_watches()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&key)
    {
        if hit
            .dirs
            .iter()
            .all(|(path, stamp)| meta_stamp(path) == *stamp)
            && hit
                .files
                .iter()
                .all(|(path, stamp)| meta_stamp(path) == *stamp)
        {
            return (hit.stamp, hit.paths.clone());
        }
    }
    let mut found = Vec::new();
    let mut failed = false;
    let mut dirs = vec![(storage.to_path_buf(), meta_stamp(storage))];
    // Stamp every directory the walk visits, not just ancestors of matches —
    // a layer dir created after a poll must itself bump the stamp or a
    // timeslice written inside it is never noticed.
    visit_files(
        storage,
        storage,
        0,
        &is_timeslice,
        &mut |name, path| {
            found.push((name.to_string(), path.to_path_buf(), meta_stamp(path)));
        },
        &mut |dir| {
            if dirs.iter().all(|(have, _)| have != dir) {
                dirs.push((dir.to_path_buf(), meta_stamp(dir)));
            }
        },
        &mut failed,
    );
    found.sort_by_key(|item| timeslice_key(&item.0));
    let paths: Vec<(i64, PathBuf)> = found
        .iter()
        .map(|(name, path, _)| {
            let dir_end = name.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
            let dir = &name[..dir_end];
            let index = if dir
                .split(['/', '\\'])
                .any(|part| part.starts_with("layer-"))
            {
                number_after(dir, "layer-")
            } else {
                -1
            };
            (index, path.clone())
        })
        .collect();
    let files = found
        .into_iter()
        .map(|(_, path, stamp)| (path, stamp))
        .collect::<Vec<_>>();
    let mut stamp = 0x9e3779b97f4a7c15u128;
    let mut count = 0u128;
    for (_, file_stamp) in &files {
        count += 1;
        stamp ^= file_stamp.wrapping_mul(count | 1);
    }
    stamp ^= count.rotate_left(17);
    // A partial listing is a wrong answer, not a stable one — caching it
    // would freeze the missing subtree out until the recorded paths change,
    // and for a finished session they never do.
    if failed {
        return (stamp, paths);
    }
    let mut cache = slice_watches()
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    if cache.len() >= 32 {
        if let Some(drop) = cache.keys().next().cloned() {
            cache.remove(&drop);
        }
    }
    cache.insert(
        key,
        SliceWatch {
            dirs,
            files,
            paths: paths.clone(),
            stamp,
        },
    );
    (stamp, paths)
}

pub(crate) fn meta_stamp(path: &Path) -> u128 {
    let Ok(meta) = fs::metadata(path) else {
        return 0;
    };
    let ns = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|time| time.as_nanos())
        .unwrap_or(0);
    ns ^ u128::from(meta.len())
}

fn visit_files(
    root: &Path,
    dir: &Path,
    depth: u8,
    want: &dyn Fn(&str) -> bool,
    visit: &mut dyn FnMut(&str, &Path),
    dirs: &mut dyn FnMut(&Path),
    failed: &mut bool,
) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        *failed = true;
        return;
    };
    let mut children = Vec::new();
    for entry in entries {
        match entry {
            Ok(entry) => children.push(entry),
            Err(_) => *failed = true,
        }
    }
    children.sort_by_key(|entry| entry.file_name());
    for child in children {
        let path = child.path();
        // `is_dir`/`is_file` follow links; the library walk does not. A session
        // symlink must not pull timeslice files in from outside the session.
        let Ok(kind) = child.file_type() else {
            *failed = true;
            continue;
        };
        if kind.is_symlink() {
            continue;
        }
        if kind.is_dir() {
            dirs(&path);
            visit_files(root, &path, depth + 1, want, visit, dirs, failed);
        } else if kind.is_file() {
            let name = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            if want(&name) {
                visit(&name, &path);
            }
        }
    }
}

type Members = (Vec<(String, Vec<u8>)>, std::collections::BTreeSet<String>);

fn member_root(name: &str) -> Option<String> {
    // Flat members carry no tree root — a flat zip is one tree, not one
    // root per filename.
    let name = normalize_member(name);
    name.split('/')
        .next()
        .filter(|root| {
            name.contains('/')
                && !root.is_empty()
                // Flat session trees use structural layer/run directories;
                // they are not independent session roots.
                && !root.starts_with("layer-")
                && !root.starts_with("run-")
                && *root != "config"
                && *root != "ic_hv_toggle"
        })
        .map(str::to_owned)
}

fn archive_members_strict(path: &Path, want: &dyn Fn(&str) -> bool) -> Result<Members, String> {
    archive_members_mode(path, want, true)
}

fn archive_members_mode(
    path: &Path,
    want: &dyn Fn(&str) -> bool,
    strict: bool,
) -> Result<Members, String> {
    let name = file_name(path).unwrap_or_default().to_ascii_lowercase();
    if name.ends_with(".zip") {
        read_zip(path, want, strict)
    } else {
        read_tar(path, want, strict)
    }
}

fn read_zip(path: &Path, want: &dyn Fn(&str) -> bool, strict: bool) -> Result<Members, String> {
    let file = File::open(path).map_err(|err| err.to_string())?;
    let mut archive = zip::ZipArchive::new(BufReader::new(file)).map_err(|err| err.to_string())?;
    let mut out = Vec::new();
    let mut roots = std::collections::BTreeSet::new();
    let mut wanted = Vec::new();
    for index in 0..archive.len() {
        let Some(Ok(raw)) = archive.name_for_index(index) else {
            continue;
        };
        if raw.ends_with('/') || raw.ends_with('\\') {
            continue;
        }
        // Dedup and `want` must see the same normalized name the consumers
        // do — raw-name dedup let "a\b" and "a/b" survive as two entries
        // and served the stale first instead of the winning last.
        let name = normalize_member(&raw);
        if let Some(root) = member_root(&name) {
            roots.insert(root);
        }
        if want(&name) {
            // A writer updating in place can carry the member twice — decode
            // only the winning last copy, like extraction semantics.
            if let Some(existing) = wanted.iter().position(|(_, have)| *have == name) {
                wanted[existing].0 = index;
            } else {
                wanted.push((index, name));
            }
        }
    }
    let mut total = 0u64;
    for (index, name) in wanted {
        // One unsupported-compression or undecodable member must not brick
        // every read — the discovery peek skips them the same way.
        let mut entry = match archive.by_index(index) {
            Ok(entry) => entry,
            Err(err) if strict => return Err(format!("{name}: {err}")),
            Err(_) => continue,
        };
        if entry.is_dir() {
            continue;
        }
        // Bound the allocation by the remaining aggregate budget — reading a
        // full member first would spend the cap twice over. A corrupt member
        // loses only itself; zip entries decode independently.
        let bytes = match read_capped(&mut entry, &name, MAX_MEMBER_BYTES.saturating_sub(total)) {
            Ok(bytes) => bytes,
            Err(err) if strict => return Err(err),
            Err(_) => continue,
        };
        total = total.saturating_add(bytes.len() as u64);
        out.push((name, bytes));
    }
    Ok((out, roots))
}

fn read_tar(path: &Path, want: &dyn Fn(&str) -> bool, strict: bool) -> Result<Members, String> {
    read_tar_capped(path, want, strict, MAX_MEMBER_BYTES)
}

fn read_tar_capped(
    path: &Path,
    want: &dyn Fn(&str) -> bool,
    strict: bool,
    cap: u64,
) -> Result<Members, String> {
    let file = BufReader::new(File::open(path).map_err(|err| err.to_string())?);
    let name = file_name(path).unwrap_or_default().to_ascii_lowercase();
    let decoder: Box<dyn Read> = if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        Box::new(flate2::read::GzDecoder::new(file))
    } else if name.ends_with(".tar.bz2") {
        Box::new(bzip2::read::BzDecoder::new(file))
    } else if name.ends_with(".tar.xz") {
        Box::new(xz2::read::XzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let mut archive = tar::Archive::new(decoder);
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    let mut roots = std::collections::BTreeSet::new();
    let mut total = 0u64;
    let entries = archive.entries().map_err(|err| err.to_string())?;
    for entry in entries {
        // Same rule as the zip reader — one undecodable member must not
        // brick every read. A failed entry may leave the stream desynced,
        // so keep what was read and stop; a bad path skips just the member.
        let mut entry = match entry {
            Ok(entry) => entry,
            Err(err) if strict => return Err(err.to_string()),
            Err(_) => break,
        };
        let kind = entry.header().entry_type();
        if !kind.is_file() && kind != tar::EntryType::Link {
            continue;
        }
        let path = match entry.path() {
            Ok(path) => path,
            Err(err) if strict => return Err(err.to_string()),
            Err(_) => continue,
        };
        let name = normalize_member(&path.to_string_lossy());
        if let Some(root) = member_root(&name) {
            roots.insert(root);
        }
        if !want(&name) {
            continue;
        }
        // A hardlink member carries no bytes — clone the linked target's.
        // GNU tar writes the target first, so it is already in `out`.
        if kind == tar::EntryType::Link {
            let target = entry
                .link_name()
                .ok()
                .flatten()
                .map(|t| normalize_member(&t.to_string_lossy()))
                .unwrap_or_default();
            if let Some((_, bytes)) = out.iter().find(|(n, _)| *n == target) {
                // The clone is real memory — a thousand hardlinks to one large
                // member are a thousand copies, so they count against the same
                // aggregate budget as regular members.
                let len = bytes.len() as u64;
                if len > cap.saturating_sub(total) {
                    if strict {
                        return Err(format!("{name} expands the archive past {cap} bytes"));
                    }
                    break;
                }
                let bytes = bytes.clone();
                total = total.saturating_add(len);
                out.push((name, bytes));
            }
            continue;
        }
        // A mid-entry read failure can leave the tar stream desynced —
        // keep what was read and stop rather than drop the whole archive.
        let bytes = match read_capped(&mut entry, &name, cap.saturating_sub(total)) {
            Ok(bytes) => bytes,
            Err(err) if strict => return Err(err),
            Err(_) => break,
        };
        total = total.saturating_add(bytes.len() as u64);
        if let Some((_, have)) = out.iter_mut().find(|(have, _)| *have == name) {
            *have = bytes;
        } else {
            out.push((name, bytes));
        }
    }
    Ok((out, roots))
}

/// Session members are CSV/XML/JSON — none legitimately approach this. A
/// crafted archive inflating past it is a decompression bomb, not a session.
pub(crate) const MAX_MEMBER_BYTES: u64 = 4 << 30;

pub(crate) fn read_capped(member: &mut impl Read, name: &str, max: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    member
        .take(max.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|err| err.to_string())?;
    if bytes.len() as u64 > max {
        return Err(format!("{name} expands past {max} bytes"));
    }
    Ok(bytes)
}

#[cfg(test)]
pub fn write_zip(path: &Path, members: &[(&str, &[u8])]) -> Result<(), String> {
    use std::io::Write;

    let file = File::create(path).map_err(|err| err.to_string())?;
    let mut zip = zip::ZipWriter::new(file);
    let options =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, bytes) in members {
        zip.start_file(*name, options)
            .map_err(|err| err.to_string())?;
        zip.write_all(bytes).map_err(|err| err.to_string())?;
    }
    zip.finish().map_err(|err| err.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    // [req:SK-CYB-004]
    #[test]
    fn a_member_with_a_mid_path_traversal_binds_to_nothing() {
        // "sess/../evil/input_map.csv" must not satisfy the single-tree
        // suffix fallback — it escapes the session tree it claims.
        assert_eq!(super::normalize_member("sess/../evil/input_map.csv"), "");
        assert_eq!(super::normalize_member("a/b/../c"), "");
        assert_eq!(
            super::normalize_member("sess/input_map.csv"),
            "sess/input_map.csv"
        );
    }

    use super::*;

    #[test]
    fn a_directory_with_an_invalid_session_id_is_skipped() {
        // An id that fails valid_session_id could never be trashed or deleted
        // — browsing it would trap the row in the catalog.
        let mut entries = Vec::new();
        let mut skipped = Vec::new();
        add_directory(
            &mut entries,
            &mut skipped,
            Discovered {
                session_id: "not:a:session".into(),
                storage_path: PathBuf::from("/lib/not:a:session"),
                kind: "directory",
            },
            "not:a:session",
        );
        assert!(entries.is_empty());
        assert_eq!(skipped.len(), 1);
    }

    // [req:SK-CYB-004]
    #[test]
    fn an_over_cap_member_errors_instead_of_eating_memory() {
        let payload = vec![b'x'; 16];
        let mut reader = std::io::Cursor::new(payload.clone());
        assert_eq!(read_capped(&mut reader, "m.csv", 16).unwrap(), payload);
        let mut reader = std::io::Cursor::new(payload);
        let err = read_capped(&mut reader, "m.csv", 15).unwrap_err();
        assert!(err.contains("expands past"), "{err}");
    }

    // [req:SK-CYB-004]
    #[test]
    fn a_walk_stops_at_eight_levels() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-nest-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        let mut seen = root.clone();
        for index in 0..7 {
            seen.push(format!("n{index}"));
        }
        seen.push("seen");
        fs::create_dir_all(&seen).unwrap();
        fs::write(seen.join("input_map.csv"), b"energy\n1\n").unwrap();
        let mut miss = root.clone();
        for index in 0..8 {
            miss.push(format!("n{index}"));
        }
        miss.push("miss");
        fs::create_dir_all(&miss).unwrap();
        fs::write(miss.join("input_map.csv"), b"energy\n1\n").unwrap();

        let ids = discover(&root, &mut |_, _| true)
            .unwrap()
            .entries
            .into_iter()
            .map(|entry| entry.session_id)
            .collect::<Vec<_>>();
        assert!(ids.contains(&"seen".to_owned()), "{ids:?}");
        assert!(!ids.contains(&"miss".to_owned()), "{ids:?}");
        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn a_staging_dir_does_not_catalog_as_a_ghost_session() {
        // A leftover download staging dir holds a bare "session/" tree —
        // without the skip it catalogs a ghost id that can then be trashed.
        let root = std::env::temp_dir().join(format!(
            "scan-kit-staging-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        let ghost = root.join(".session_staging-123/session");
        fs::create_dir_all(&ghost).unwrap();
        fs::write(
            ghost.join("input_map.csv"),
            b"energy
1
",
        )
        .unwrap();
        fs::create_dir_all(root.join("real")).unwrap();
        fs::write(
            root.join("real/input_map.csv"),
            b"energy
1
",
        )
        .unwrap();
        let ids = discover(&root, &mut |_, _| true)
            .unwrap()
            .entries
            .into_iter()
            .map(|entry| entry.session_id)
            .collect::<Vec<_>>();
        assert_eq!(ids, ["real"], "{ids:?}");
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-031]
    #[test]
    fn a_session_library_root_answers_only_its_own_id() {
        // A data dir that is itself a session must not resolve a foreign
        // valid id to its own input_map.csv.
        let root = std::env::temp_dir().join(format!(
            "scan-kit-rootid-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let library = root.join("sess");
        fs::create_dir_all(&library).unwrap();
        fs::write(
            library.join("input_map.csv"),
            b"energy
1
",
        )
        .unwrap();
        assert_eq!(session_directory(&library, "sess"), library);
        let foreign = session_directory(&library, "other");
        assert!(
            foreign != library,
            "foreign id resolved to the root session"
        );
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-028]
    #[test]
    fn try_read_distinguishes_absent_present_and_corrupt() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-tristate-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let session = root.join("sess");
        fs::create_dir_all(&session).unwrap();
        // Absent is definitive — Ok(None), not an error.
        assert_eq!(
            try_read_session_file(&session, "sess", "input_map.csv").unwrap(),
            None
        );
        // Present and readable — Ok(Some).
        fs::write(
            session.join("input_map.csv"),
            "energy
70
",
        )
        .unwrap();
        assert!(matches!(
            try_read_session_file(&session, "sess", "input_map.csv"),
            Ok(Some(_))
        ));
        // A corrupt archive is present-but-unreadable — Err, never absence.
        let zip = root.join("bad.zip");
        fs::write(&zip, b"not a zip archive at all").unwrap();
        assert!(try_read_session_file(&zip, "bad", "input_map.csv").is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_corrupt_zip_member_is_not_reported_as_absent() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-zipcorrupt-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let zip = root.join("sess.zip");
        write_zip(
            &zip,
            &[("sess/spot_data.csv", b"unique corruptible payload")],
        )
        .unwrap();
        let mut bytes = fs::read(&zip).unwrap();
        let needle = b"unique corruptible payload";
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .unwrap();
        bytes[at] ^= 1;
        fs::write(&zip, bytes).unwrap();
        assert!(try_read_session_file(&zip, "sess", "spot_data.csv").is_err());
        let entry = Discovered {
            session_id: "sess".into(),
            storage_path: zip,
            kind: "zip",
        };
        let hydrated = with_local_session_files(&entry, |read| read("spot_data.csv"));
        assert!(hydrated.is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn only_the_last_duplicate_zip_member_is_decoded() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-zipdup-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let corrupt = |zip: &Path, needle: &[u8]| {
            let mut bytes = fs::read(zip).unwrap();
            let at = bytes
                .windows(needle.len())
                .position(|window| window == needle)
                .unwrap();
            bytes[at] ^= 1;
            fs::write(zip, bytes).unwrap();
        };
        let zip = root.join("sess.zip");
        let write_duplicate = |first: &[u8], second: &[u8]| {
            // zip::ZipWriter refuses duplicate names, so write an equal-length
            // alias and patch both header spellings like an external writer can.
            write_zip(
                &zip,
                &[
                    ("sess/spot_data.csv", first),
                    ("sess/spot_data.csw", second),
                ],
            )
            .unwrap();
            let mut bytes = fs::read(&zip).unwrap();
            let alias = b"sess/spot_data.csw";
            let name = b"sess/spot_data.csv";
            for at in 0..=bytes.len() - alias.len() {
                if bytes[at..at + alias.len()] == *alias {
                    bytes[at..at + alias.len()].copy_from_slice(name);
                }
            }
            fs::write(&zip, bytes).unwrap();
        };
        write_duplicate(b"stale corrupt payload", b"current payload");
        corrupt(&zip, b"stale corrupt payload");
        assert_eq!(
            try_read_session_file(&zip, "sess", "spot_data.csv").unwrap(),
            Some(b"current payload".to_vec())
        );

        write_duplicate(b"stale valid payload", b"current corrupt payload");
        corrupt(&zip, b"current corrupt payload");
        assert!(try_read_session_file(&zip, "sess", "spot_data.csv").is_err());
        assert!(read_session_file(&zip, "sess", "spot_data.csv").is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_truncated_tar_member_is_not_reported_as_absent() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-tarcorrupt-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let mut bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut bytes);
            for (name, data) in [
                ("sess/input_map.csv", b"energy\n70\n".as_slice()),
                ("sess/spot_data.csv", vec![b'x'; 2000].as_slice()),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append_data(&mut header, name, data).unwrap();
            }
            builder.finish().unwrap();
        }
        bytes.truncate(2500);
        let tar = root.join("sess.tar");
        fs::write(&tar, bytes).unwrap();
        assert!(try_read_session_file(&tar, "sess", "spot_data.csv").is_err());
        let entry = Discovered {
            session_id: "sess".into(),
            storage_path: tar,
            kind: "tar",
        };
        let hydrated = with_local_session_files(&entry, |read| read("spot_data.csv"));
        assert!(hydrated.is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_corrupt_zip_timeslice_is_a_read_fault_not_absence() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-tszip-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let zip = root.join("sess.zip");
        write_zip(
            &zip,
            &[(
                "sess/layer-1/run-1/timeslice_data_device_units.csv",
                b"unique corruptible timeslice payload",
            )],
        )
        .unwrap();
        let mut bytes = fs::read(&zip).unwrap();
        let needle = b"unique corruptible timeslice payload";
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .unwrap();
        bytes[at] ^= 1;
        fs::write(&zip, bytes).unwrap();
        assert!(try_read_timeslice_frames(&zip, "sess").is_err());
        assert!(try_read_timeslices_for(&zip, "sess").is_err());
        // The lossy wrapper keeps its contract — a caller that cannot act on
        // the fault still gets an empty list, never a panic.
        assert!(read_timeslice_frames(&zip, "sess").is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_truncated_tar_timeslice_is_a_read_fault_not_absence() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-tstar-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let mut bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut bytes);
            for (name, data) in [
                ("sess/input_map.csv", b"energy\n70\n".as_slice()),
                (
                    "sess/layer-1/run-1/timeslice_data_device_units.csv",
                    vec![b'x'; 2000].as_slice(),
                ),
            ] {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append_data(&mut header, name, data).unwrap();
            }
            builder.finish().unwrap();
        }
        bytes.truncate(2500);
        let tar = root.join("sess.tar");
        fs::write(&tar, bytes).unwrap();
        assert!(try_read_timeslice_frames(&tar, "sess").is_err());
        assert!(try_read_timeslices_for(&tar, "sess").is_err());
        assert!(read_timeslice_frames(&tar, "sess").is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tar_hardlinks_count_against_the_archive_budget() {
        // Ten hardlinks to one 100-byte member are ten real 100-byte copies —
        // a small injected cap of 300 bytes must stop the fourth clone.
        let root = std::env::temp_dir().join(format!(
            "scan-kit-tarlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let mut bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut bytes);
            let data = vec![b'x'; 100];
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            builder
                .append_data(&mut header, "sess/input_map.csv", data.as_slice())
                .unwrap();
            for index in 0..10 {
                let mut link = tar::Header::new_gnu();
                link.set_entry_type(tar::EntryType::Link);
                link.set_size(0);
                link.set_cksum();
                builder
                    .append_link(
                        &mut link,
                        format!("sess/link{index}.csv"),
                        "sess/input_map.csv",
                    )
                    .unwrap();
            }
            builder.finish().unwrap();
        }
        let tar = root.join("sess.tar");
        fs::write(&tar, bytes).unwrap();
        let error = read_tar_capped(&tar, &|_| true, true, 300).unwrap_err();
        assert!(error.contains("past 300 bytes"), "{error}");
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-017]
    #[test]
    fn a_zip_named_session_takes_the_wrapped_session_id() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-zipid-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        write_zip(
            &root.join("session.zip"),
            &[
                ("2131261153/input_map.csv", b"energy\n70\n"),
                (
                    "2131261153/termination_summary.txt",
                    b"Primary total dose: 5.0\n",
                ),
            ],
        )
        .unwrap();

        let found = discover(&root, &mut |_, _| true).unwrap();
        assert_eq!(found.entries.len(), 1);
        let entry = &found.entries[0];
        assert_eq!(entry.session_id, "2131261153");
        let summary = read_session_file(
            &entry.storage_path,
            &entry.session_id,
            "termination_summary.txt",
        )
        .unwrap();
        assert!(summary.starts_with(b"Primary total dose"));
        let _ = fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-031]
    #[test]
    fn a_sibling_tree_in_the_archive_is_not_served_as_this_session() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-ziptwo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        write_zip(
            &root.join("bundle.zip"),
            &[
                (
                    "sessA/input_map.csv",
                    b"energy
70
",
                ),
                (
                    "other/spot_data.csv",
                    b"s
2
",
                ),
            ],
        )
        .unwrap();
        let storage = root.join("bundle.zip");
        // The single-tree suffix fallback must count every member's root —
        // a sibling tree means the archive is multi-session and no file may
        // resolve across the boundary.
        assert!(read_session_file(&storage, "sessA", "spot_data.csv").is_none());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn nested_archive_siblings_do_not_merge_under_this_session() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-zipnest-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let zip = root.join("bundle.zip");
        write_zip(
            &zip,
            &[
                ("sess/sess/input_map.csv", b"energy\n70\n"),
                ("sess/other/input_map.csv", b"energy\n99\n"),
                (
                    "sess/sess/layer-0/run-0/timeslice_data_device_units.csv",
                    b"target\n1\n",
                ),
                (
                    "sess/other/layer-9/run-0/timeslice_data_device_units.csv",
                    b"foreign\n9\n",
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            read_session_file(&zip, "sess", "input_map.csv"),
            Some(b"energy\n70\n".to_vec())
        );
        let frames = read_timeslice_frames(&zip, "sess");
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert!(String::from_utf8_lossy(&frames[0].1).contains("target"));

        write_zip(
            &zip,
            &[
                ("sess/other/input_map.csv", b"energy\n99\n"),
                (
                    "sess/other/layer-9/run-0/timeslice_data_device_units.csv",
                    b"foreign\n9\n",
                ),
            ],
        )
        .unwrap();
        assert!(read_session_file(&zip, "sess", "input_map.csv").is_none());
        assert!(read_timeslice_frames(&zip, "sess").is_empty());

        write_zip(
            &zip,
            &[
                ("input_map.csv", b"energy\n70\n"),
                ("config/dcs/RCI.xml", b"<xml/>\n"),
                ("ic_hv_toggle/IX256_1_HCC.csv", b"hv\n1\n"),
                (
                    "layer-0/run-0/timeslice_data_device_units.csv",
                    b"flat\n1\n",
                ),
                (
                    "layer-1/run-0/timeslice_data_device_units.csv",
                    b"flat\n2\n",
                ),
            ],
        )
        .unwrap();
        assert_eq!(
            read_session_file(&zip, "sess", "input_map.csv"),
            Some(b"energy\n70\n".to_vec())
        );
        assert_eq!(read_timeslice_frames(&zip, "sess").len(), 2);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn traversal_members_do_not_become_the_session_id() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-ziptrav-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        write_zip(
            &root.join("bundle.zip"),
            &[("../../evil/input_map.csv", b"energy\n70\n")],
        )
        .unwrap();

        let found = discover(&root, &mut |_, _| true).unwrap();
        assert_eq!(found.entries.len(), 1);
        assert_eq!(found.entries[0].session_id, "bundle");
        assert!(crate::location::session_storage_paths(&root.to_string_lossy(), "..").is_err());
        // Invalid ids must never resolve to the library root — that would
        // read every other session.
        for id in ["..", ".", "a/b", "a\\b"] {
            let dir = session_directory(&root, id);
            assert_ne!(dir, root);
            assert!(!dir.starts_with(&root) || !dir.is_dir());
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_stray_inner_dir_does_not_steal_a_flat_session() {
        // A flattened session keeps a stray <id>/<id>/ dir — the storage-dir
        // lookup must not resolve into it and miss input_map.csv.
        let root = std::env::temp_dir().join(format!("scan-kit-stray-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let sess = root.join("sess");
        fs::create_dir_all(sess.join("sess")).unwrap();
        fs::write(
            sess.join("input_map.csv"),
            "energy
70
",
        )
        .unwrap();
        assert_eq!(session_directory(&sess, "sess"), sess);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_dot_prefixed_archive_is_not_a_session() {
        assert_eq!(archive_kind("..zip"), None);
        assert_eq!(archive_kind(".zip"), None);
        assert_eq!(archive_kind("..tar.bz2"), None);
        assert_eq!(archive_kind("logs.zip"), Some(("logs".to_owned(), "zip")));
    }

    #[test]
    fn a_session_walk_does_not_follow_symlinked_dirs() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-symlink-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        let session = root.join("sess");
        let outside = root.join("outside");
        fs::create_dir_all(session.join("layer-0")).unwrap();
        fs::create_dir_all(outside.join("layer-9")).unwrap();
        fs::write(
            session.join("layer-0/timeslice_data_device_units.csv"),
            b"a\n",
        )
        .unwrap();
        fs::write(
            outside.join("layer-9/timeslice_data_device_units.csv"),
            b"b\n",
        )
        .unwrap();
        // Symlink creation needs extra privilege on Windows; skip when refused.
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, session.join("linked"));
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_dir(&outside, session.join("linked"));
        #[cfg(not(any(unix, windows)))]
        let linked: std::io::Result<()> = Ok(());
        let Ok(()) = linked else {
            eprintln!("skipping: symlink_dir needs a privileged context");
            let _ = fs::remove_dir_all(&root);
            return;
        };

        let frames = read_timeslice_frames(&root, "sess");
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert_eq!(frames[0].0, 0);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_write_inside_a_previously_empty_layer_dir_bumps_the_stamp() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-slice-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&root);
        let storage = root.join("sess");
        fs::create_dir_all(storage.join("layer-0")).unwrap();
        let dir_mtime = fs::metadata(storage.join("layer-0"))
            .ok()
            .and_then(|meta| meta.modified().ok());
        let first = timeslice_stamp(&storage);
        // The watch is mtime-based — wait only until the filesystem clock
        // advances past `dir_mtime` (a few ms on NTFS/ext4, up to 1.2s on
        // 1-second filesystems).
        let tick_probe = root.join(".tick");
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(1200);
        while std::time::Instant::now() < deadline {
            let _ = fs::write(&tick_probe, b"");
            let now_mtime = fs::metadata(&tick_probe)
                .ok()
                .and_then(|meta| meta.modified().ok());
            let _ = fs::remove_file(&tick_probe);
            if now_mtime.is_some() && now_mtime != dir_mtime {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        fs::create_dir_all(storage.join("layer-0/run-0")).unwrap();
        fs::write(
            storage.join("layer-0/run-0/timeslice_data_device_units.csv"),
            b"a,b\n1,2\n",
        )
        .unwrap();
        assert_ne!(timeslice_stamp(&storage), first);
        assert_eq!(list_timeslice_paths(&storage).len(), 1);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cancelled_local_walk_errors_instead_of_returning_a_partial_listing() {
        // A partial Found looks like mass deletion to delete_missing —
        // cancellation must surface as an error, like the remote walk.
        let root =
            std::env::temp_dir().join(format!("scan-kit-discover-cancel-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("child")).unwrap();
        std::fs::write(
            root.join("child").join("keep.csv"),
            "a
",
        )
        .unwrap();
        let mut calls = 0u32;
        let err = discover(&root, &mut |_, _| {
            calls += 1;
            calls == 1
        })
        .err()
        .unwrap();
        assert!(err.contains("cancelled"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn timeslices_from_a_sibling_session_are_not_merged() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-scope-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for session in ["sess-a", "sess-b"] {
            let layer = root.join(session).join("layer-1");
            fs::create_dir_all(&layer).unwrap();
            fs::write(root.join(session).join("input_map.csv"), "spot_no\n1\n").unwrap();
            fs::write(
                layer.join("timeslice_data_device_units.csv"),
                format!("session\n{session}\n"),
            )
            .unwrap();
        }
        let files = try_read_timeslices_for(&root, "sess-a").unwrap();
        assert_eq!(files.len(), 1);
        assert!(String::from_utf8_lossy(&files[0]).contains("sess-a"));
        let _ = fs::remove_dir_all(&root);
    }
}
