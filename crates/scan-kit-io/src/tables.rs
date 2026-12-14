//! Spot and timeslice columns shared by the analysis scenes and the tuners.
//!
//! ponytail: sigma expected values on the spot frame come from a string scan of
//! devices.xml. Timeslice isocenter position uses that same strip geometry, and
//! the spot-file strip-to-mm fit when the device file is missing. A repeated
//! `spot_no` starts that controller's own block, and the `.1` suffix matches pandas.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::discover;
use scan_kit_core::{
    column_scale_factor, dose_error_pct, dose_per_mu, dose_ratio_pct, finite_minmax, g2_ic2_mm,
    linear_fit, median_unstable, percentile_linear, radial_mm, remap_g2_raw, remap_g3_raw,
    remap_g3_raw_reversed, remove_mean, scale_column, sigma_error_pct,
};

#[derive(Clone, Default)]
pub(crate) struct Sheet {
    pub(crate) num: BTreeMap<String, Vec<f32>>,
    pub(crate) wide: BTreeMap<String, Vec<f64>>,
    /// Header block of each kept column. A new block starts at each repeated
    /// `spot_no`, so IC1, IC2, IC3, and the other controllers do not share a clock.
    pub(crate) block: BTreeMap<String, u32>,
}

fn empty_sheet() -> Sheet {
    Sheet {
        num: BTreeMap::new(),
        wide: BTreeMap::new(),
        block: BTreeMap::new(),
    }
}

/// Rows published in one slice of a long file. A short file is one slice.
pub const SLICE_ROWS: usize = 4_096;

/// How a poll limits one session. Other sessions load in full.
#[derive(Clone, Copy)]
pub enum SliceTake {
    /// This many leading timeslice files, then this many rows of the next file.
    Timeslice { files: usize, tail_rows: usize },
    /// This many rows of `spot_data.csv`.
    Spot { rows: usize },
}

pub struct SessionPieces {
    pub timeslice: bool,
    pub sizes: Vec<u64>,
}

/// File sizes for one session. Timeslice sessions list each file. Anything else is the spot file.
pub fn session_pieces(root: &Path, session: &str) -> SessionPieces {
    let dir = discover::session_directory(root, session);
    if dir.is_dir() {
        let paths = discover::list_timeslice_paths(&dir);
        if !paths.is_empty() {
            return SessionPieces {
                timeslice: true,
                sizes: paths.iter().map(|(_, path)| file_len(path)).collect(),
            };
        }
    }
    SessionPieces {
        timeslice: false,
        sizes: vec![file_len(&dir.join("spot_data.csv"))],
    }
}

fn file_len(path: &Path) -> u64 {
    std::fs::metadata(path)
        .map(|meta| meta.len())
        .unwrap_or(1)
        .max(1)
}

#[derive(Clone)]
pub(crate) struct BoundSlice {
    session: String,
    dir: PathBuf,
    take: SliceTake,
    tail_done: Arc<AtomicBool>,
}

// The binding is the reader's own context: a stage binds, reads, and clears on
// one thread per poll, so a process-global would let a concurrent stage clobber
// the window (or leak it into another caller's drain). One binding per thread;
// scoped workers inherit a copy inside the bound window and share its EOF flag.
thread_local! {
    static BOUND: RefCell<Option<BoundSlice>> = const { RefCell::new(None) };
}

/// Snapshot of the bound slice for a scoped worker to install.
pub(crate) fn inherit_slice() -> Option<BoundSlice> {
    BOUND.with(|bound| bound.borrow().clone())
}

/// Installs an inherited binding on a scoped worker, restoring on drop. The
/// tail_done flag is shared, so the worker's EOF publish reaches the binder.
pub(crate) struct BoundScope(Option<BoundSlice>);

impl BoundScope {
    pub(crate) fn install(bound: BoundSlice) -> Self {
        Self(BOUND.with(|cell| cell.borrow_mut().replace(bound)))
    }
}

impl Drop for BoundScope {
    fn drop(&mut self) {
        BOUND.with(|cell| *cell.borrow_mut() = self.0.take());
    }
}

pub fn bind_slice(root: &Path, session: &str, take: SliceTake) {
    let dir = crate::discover::session_directory(root, session);
    BOUND.with(|bound| {
        *bound.borrow_mut() = Some(BoundSlice {
            session: session.to_owned(),
            dir,
            take,
            tail_done: Arc::new(AtomicBool::new(false)),
        });
    });
}

pub fn clear_slice() {
    BOUND.with(|bound| *bound.borrow_mut() = None);
}

pub fn slice_tail_done() -> bool {
    BOUND.with(|bound| {
        bound
            .borrow()
            .as_ref()
            .is_some_and(|bound| bound.tail_done.load(Ordering::Relaxed))
    })
}

pub(crate) fn slice_is_bound() -> bool {
    BOUND.with(|bound| bound.borrow().is_some())
}

fn slice_for(session: &str) -> Option<SliceTake> {
    BOUND.with(|bound| {
        bound
            .borrow()
            .as_ref()
            .filter(|bound| bound.session == session)
            .map(|bound| bound.take)
    })
}

thread_local! {
    static PUBLISH_TAIL: Cell<bool> = const { Cell::new(true) };
    #[cfg(test)]
    static DISK_READS: Cell<u32> = const { Cell::new(0) };
}

fn note_disk_read(_path: &Path) {
    #[cfg(test)]
    DISK_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
}

/// A finished file parsed beside the partial file must not publish end-of-file.
struct QuietTail {
    restore: bool,
}

impl QuietTail {
    fn suppress() -> Self {
        let restore = PUBLISH_TAIL.with(Cell::get);
        PUBLISH_TAIL.with(|flag| flag.set(false));
        Self { restore }
    }
}

impl Drop for QuietTail {
    fn drop(&mut self) {
        if self.restore {
            PUBLISH_TAIL.with(|flag| flag.set(true));
        }
    }
}

/// Publish only for the bound session. A parallel load of another session
/// finishes its own file and must not move this flag.
/// Publish only for the bound session's own files. Matching on the session
/// directory instead of a name component — a session named `run-0` must not
/// take the EOF of another session's `layer-0/run-0` file.
fn set_tail_done(done: bool, path: &Path) {
    if !PUBLISH_TAIL.with(Cell::get) {
        return;
    }
    BOUND.with(|bound| {
        if let Some(bound) = bound.borrow().as_ref() {
            if path.starts_with(&bound.dir) {
                bound.tail_done.store(done, Ordering::Relaxed);
            }
        }
    });
}

pub(crate) type Table = std::sync::Arc<BTreeMap<String, Vec<f32>>>;

pub(crate) fn map_sessions<T: Send>(
    session_ids: &[String],
    load: impl Fn(&str) -> T + Sync,
) -> Vec<T> {
    if session_ids.len() < 2 {
        return session_ids.iter().map(|id| load(id)).collect();
    }
    std::thread::scope(|scope| {
        let load = &load;
        let mut joins = Vec::with_capacity(session_ids.len());
        for session in session_ids {
            let inherit = inherit_slice();
            joins.push(scope.spawn(move || {
                let _slice = inherit.map(BoundScope::install);
                load(session)
            }));
        }
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    })
}

pub(crate) fn spot_table(root: &Path, session: &str) -> Table {
    session_columns(root, session, Grain::Spot, &["ic1_dose"])
}

/// Spot table for configuration tuning.
///
/// Analysis sigma stays in `ic1_sig_x`. The raw column is `ic1_sig_x_raw`.
pub(crate) fn tune_spot_table(root: &Path, session: &str) -> Table {
    session_columns(root, session, Grain::Spot, &["ic1_sig_x_raw"])
}

pub(crate) fn slice_table(root: &Path, session: &str) -> Table {
    session_columns(root, session, Grain::Sample, &["ic1_x"])
}

pub(crate) fn timeslice_metric(root: &Path, session: &str, metric: &str) -> Table {
    session_columns(
        root,
        session,
        metric_grain(metric),
        &[metric_column(metric)],
    )
}

/// Current, confidence, peak, field, and amplifier columns from one timeslice read.
pub(crate) fn timeslice_signals(root: &Path, session: &str) -> Table {
    // The signals producer also fills current, so this is one family read.
    session_columns(
        root,
        session,
        Grain::Sample,
        &["ic1_x_confidence", "ic1_x_peak", "amp_x", "field_x"],
    )
}

fn produce_signals(root: &Path, session: &str) -> Table {
    cached_timeslice(root, session, "signals", false, Family::Signals, |frames| {
        let mut parts = vec![current_from(
            &frames.sheets,
            &frames.map,
            &frames.energies,
            &frames.layers,
            frames.prior,
        )];
        for metric in [
            "fit_confidence",
            "peak_amplitude",
            "amplifier_error",
            "probe_field",
        ] {
            parts.push(signal_from(
                &frames.sheets,
                &frames.map,
                &frames.energies,
                &frames.layers,
                metric,
                frames.prior,
            ));
        }
        let mut out = BTreeMap::new();
        absorb(&mut out, parts.iter());
        out
    })
}

/// The beam-gate column, in every reader's order. A file carrying several
/// of these reports the same beam state on the spot and timeslice tables.
const GATE_NAMES: &[&str] = &["rci_in_trigger", "r_beamOk", "beam_on"];

/// Which row clock a column belongs to.
///
/// Spot and sample rows are not the same length. Current ratios are one row
/// per timeslice file. Chamber position is a separate frame so `ic1_x` on the
/// isocenter frame stays isocenter millimetres.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Grain {
    Spot,
    SpotChamber,
    Sample,
    SampleChamber,
    Layer,
}

const FILL_CURRENT: u8 = 1;
const FILL_SIGNALS: u8 = 2;
const FILL_GEOMETRY: u8 = 4;
const FILL_RATIO: u8 = 8;
const FILL_SPOT: u8 = 16;

struct HeldColumns {
    span: (u8, usize, usize),
    /// Governing-file fingerprint; an unbound slice never changes `span`, so
    /// the merged columns must still re-check the files behind them.
    stamp: u128,
    parts: Vec<(u8, Table)>,
    merged: Table,
    /// Spot delivery time was included. A later ask can reuse this table.
    points: bool,
}

/// ponytail: retained (session × grain) column tables grow unbounded — an
/// eviction here would drop accumulated `parts` mid-fill and break the Arc
/// sharing callers rely on, so a cap is the bigger hazard, not a fix.
fn column_store() -> &'static Mutex<HashMap<(PathBuf, Grain), HeldColumns>> {
    static STORE: OnceLock<Mutex<HashMap<(PathBuf, Grain), HeldColumns>>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn span_of(session: &str) -> (u8, usize, usize) {
    match slice_for(session) {
        Some(SliceTake::Timeslice { files, tail_rows }) => (1, files, tail_rows),
        Some(SliceTake::Spot { rows }) => (2, rows, 0),
        None => (0, 0, 0),
    }
}

fn metric_grain(metric: &str) -> Grain {
    if metric == "current_ratio" {
        Grain::Layer
    } else {
        Grain::Sample
    }
}

fn metric_column(metric: &str) -> &'static str {
    match metric {
        "current_ratio" => "ic21_ratio",
        "fit_confidence" => "ic1_x_confidence",
        "peak_amplitude" => "ic1_x_peak",
        "amplifier_error" => "amp_x",
        "probe_field" => "field_x",
        _ => "ic1_current",
    }
}

fn sample_fill(name: &str) -> u8 {
    if matches!(name, "ic1_current" | "ic2_current" | "ic3_current") {
        FILL_CURRENT
    } else if matches!(
        name,
        "ic1_x"
            | "ic1_y"
            | "ic2_x"
            | "ic2_y"
            | "plan_x"
            | "plan_y"
            | "ic1_x_err"
            | "ic1_y_err"
            | "ic2_x_err"
            | "ic2_y_err"
            | "ic1_x_err_rel"
            | "ic1_y_err_rel"
            | "ic2_x_err_rel"
            | "ic2_y_err_rel"
            | "ic1_r_err"
            | "ic1_r_err_rel"
            | "ic2_r_err"
            | "ic2_r_err_rel"
            | "ic1_sig_x"
            | "ic1_sig_y"
            | "ic2_sig_x"
            | "ic2_sig_y"
            | "ic1_sig_x_err"
            | "ic1_sig_y_err"
            | "ic2_sig_x_err"
            | "ic2_sig_y_err"
            | "ic1_sig_x_err_pct"
            | "ic1_sig_y_err_pct"
            | "ic2_sig_x_err_pct"
            | "ic2_sig_y_err_pct"
            | "ic12_x_diff"
            | "ic12_y_diff"
    ) {
        FILL_GEOMETRY
    } else if name.contains("confidence")
        || name.contains("peak")
        || name.starts_with("amp_")
        || name.starts_with("field_")
    {
        FILL_SIGNALS
    } else {
        FILL_CURRENT
    }
}

fn fills_for(grain: Grain, names: &[&str]) -> u8 {
    match grain {
        Grain::Layer => FILL_RATIO,
        Grain::Spot | Grain::SpotChamber => FILL_SPOT,
        Grain::Sample | Grain::SampleChamber => {
            let mut bits = 0;
            for name in names {
                bits |= sample_fill(name);
            }
            if bits == 0 {
                FILL_CURRENT
            } else {
                bits
            }
        }
    }
}

fn wants_point_time(names: &[&str]) -> bool {
    names
        .iter()
        .any(|name| matches!(*name, "spot_time" | "beam_on_time" | "overhead_time"))
}

fn produce_fill(root: &Path, session: &str, grain: Grain, fill: u8, points: bool) -> Table {
    match fill {
        FILL_CURRENT => load_timeslice(root, session, "ic_current"),
        FILL_SIGNALS => produce_signals(root, session),
        FILL_GEOMETRY => load_slice_metric(
            root,
            session,
            "position_error",
            grain == Grain::SampleChamber,
        ),
        FILL_RATIO => load_timeslice(root, session, "current_ratio"),
        FILL_SPOT => load_spot(root, session, grain == Grain::SpotChamber, points, false),
        _ => Arc::new(BTreeMap::new()),
    }
}

fn absorb<'a>(
    map: &mut BTreeMap<String, Vec<f32>>,
    parts: impl IntoIterator<Item = &'a BTreeMap<String, Vec<f32>>>,
) {
    // The widest part sets the join width, not whichever part was asked for
    // first — a shorter lead part used to drop every longer part's columns.
    let parts: Vec<&BTreeMap<String, Vec<f32>>> = parts.into_iter().collect();
    let width = parts
        .iter()
        .flat_map(|part| part.values().map(Vec::len))
        .chain(map.values().map(Vec::len))
        .max()
        .unwrap_or(0);
    for values in map.values_mut() {
        values.resize(width, f32::NAN);
    }
    for part in parts {
        for (key, values) in part {
            map.entry(key.clone()).or_insert_with(|| {
                let mut padded = values.clone();
                padded.resize(width, f32::NAN);
                padded
            });
        }
    }
}

/// Columns for one session grain.
///
/// A repeat ask returns the same table. A new column runs only its producer
/// and is stored beside the columns already filled for this slice.
pub(crate) fn session_columns(root: &Path, session: &str, grain: Grain, names: &[&str]) -> Table {
    let need = fills_for(grain, names);
    let points = matches!(grain, Grain::Spot | Grain::SpotChamber) && wants_point_time(names);
    let span = span_of(session);
    let dir = discover::session_directory(root, session);
    // device/point files feed spot and geometry builds — the inner cache
    // keys watch them but are unreachable while this gate passes.
    let stamp = discover::meta_stamp(&dir.join("spot_data.csv"))
        ^ discover::meta_stamp(&dir.join("input_map.csv")).rotate_left(64)
        ^ discover::timeslice_stamp(&dir).rotate_left(32)
        ^ discover::meta_stamp(&dir.join("config/map2map/devices.xml"))
            .wrapping_add(discover::meta_stamp(
                &dir.join("config/map2map/scan_dose_system.xml"),
            ))
            .rotate_left(16)
        ^ point_time_stamp(&dir).rotate_left(48);
    let key = (dir, grain);
    let mut produced = Vec::new();
    {
        let store = column_store().lock().unwrap_or_else(|err| err.into_inner());
        if let Some(held) = store.get(&key) {
            let have = held.parts.iter().fold(0u8, |bits, (fill, _)| bits | fill);
            if held.span == span
                && held.stamp == stamp
                && (have & need) == need
                && (!points || held.points)
            {
                return Arc::clone(&held.merged);
            }
        }
    }
    for fill in [
        FILL_CURRENT,
        FILL_SIGNALS,
        FILL_GEOMETRY,
        FILL_RATIO,
        FILL_SPOT,
    ] {
        if need & fill != 0 {
            let ask_points = points && fill == FILL_SPOT;
            produced.push((fill, produce_fill(root, session, grain, fill, ask_points)));
        }
    }
    let mut store = column_store().lock().unwrap_or_else(|err| err.into_inner());
    let held = store.entry(key).or_insert_with(|| HeldColumns {
        span,
        stamp,
        parts: Vec::new(),
        merged: Arc::new(BTreeMap::new()),
        points: false,
    });
    if held.span != span || held.stamp != stamp {
        held.span = span;
        held.stamp = stamp;
        held.parts.clear();
        held.merged = Arc::new(BTreeMap::new());
        held.points = false;
    }
    if points {
        held.points = true;
    }
    let mut changed = held.merged.as_ref().is_empty();
    for (fill, part) in produced {
        if let Some(slot) = held.parts.iter_mut().find(|(have, _)| *have == fill) {
            if Arc::ptr_eq(&slot.1, &part) {
                continue;
            }
            slot.1 = part;
        } else {
            held.parts.push((fill, part));
        }
        changed = true;
    }
    if changed {
        if held.parts.len() == 1 {
            held.merged = Arc::clone(&held.parts[0].1);
        } else {
            let mut map = BTreeMap::new();
            absorb(&mut map, held.parts.iter().map(|(_, part)| part.as_ref()));
            held.merged = Arc::new(map);
        }
    }
    Arc::clone(&held.merged)
}

// ponytail: keyed by spot/map length and mtime. Past 16 entries the map is
// cleared. A same-size rewrite in the same timestamp tick is missed.
const SPOT_CACHE_CAP: usize = 16;

#[derive(Hash, PartialEq, Eq)]
struct SpotCacheKey {
    dir: PathBuf,
    chamber: bool,
    spot_stamp: u128,
    map_stamp: u128,
    device_stamp: u128,
    point_stamp: u128,
    points: bool,
    raw_sigma: bool,
}

fn spot_cache() -> &'static std::sync::Mutex<HashMap<SpotCacheKey, Table>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<SpotCacheKey, Table>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Parsed timeslice frames shared by every metric.
///
/// ponytail: four sessions stay parsed. Past that one entry is dropped, so a
/// session that is still loading is not thrown out with the rest. The files
/// are the expensive part; the derived tables below are the cheap repeat.
const FRAME_CACHE_CAP: usize = 4;
const TABLE_CACHE_CAP: usize = 32;

struct Frames {
    energies: Vec<f32>,
    layers: Vec<i64>,
    sheets: Vec<Arc<Sheet>>,
    map: Arc<Sheet>,
    /// `(complete files, rows of the next file)` already folded into the
    /// previous partial table. `None` builds every loaded row.
    prior: Option<(usize, usize)>,
}

fn evict_one<K, V>(map: &mut HashMap<K, V>)
where
    K: Eq + std::hash::Hash,
{
    let mut first = true;
    map.retain(|_, _| {
        let drop_this = first;
        first = false;
        !drop_this
    });
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Family {
    /// Beam current, the gate, and `layer_id`. The default binned picture.
    Current,
    Signals,
    Geometry,
    All,
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct FrameKey {
    dir: PathBuf,
    map_stamp: u128,
    slice_stamp: u128,
    family: Family,
}

#[derive(Hash, PartialEq, Eq)]
struct TableKey {
    frames: FrameKey,
    spot_stamp: u128,
    device_stamp: u128,
    kind: String,
}

fn frame_cache() -> &'static Mutex<HashMap<FrameKey, Arc<Frames>>> {
    static CACHE: OnceLock<Mutex<HashMap<FrameKey, Arc<Frames>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn table_cache() -> &'static Mutex<HashMap<TableKey, Table>> {
    static CACHE: OnceLock<Mutex<HashMap<TableKey, Table>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn frame_key(root: &Path, session: &str, family: Family) -> FrameKey {
    let dir = discover::session_directory(root, session);
    FrameKey {
        map_stamp: discover::meta_stamp(&dir.join("input_map.csv")),
        slice_stamp: discover::timeslice_stamp(&dir),
        family,
        dir,
    }
}

fn cached_timeslice(
    root: &Path,
    session: &str,
    kind: &str,
    spot: bool,
    family: Family,
    build: impl FnOnce(&Frames) -> BTreeMap<String, Vec<f32>>,
) -> Table {
    let frames = frame_key(root, session, family);
    let map_stamp = frames.map_stamp;
    let slice_stamp = frames.slice_stamp;
    // device_axes reads devices.xml + scan_dose_system.xml for the iso
    // metrics — the same stamp SpotCacheKey carries, or an edit serves a
    // stale strip fit.
    let device_stamp = discover::meta_stamp(&frames.dir.join("config/map2map/devices.xml"))
        .wrapping_add(discover::meta_stamp(
            &frames.dir.join("config/map2map/scan_dose_system.xml"),
        ));
    let key = TableKey {
        spot_stamp: if spot {
            discover::meta_stamp(&frames.dir.join("spot_data.csv"))
        } else {
            0
        },
        device_stamp,
        kind: kind.to_string(),
        frames,
    };
    let partial = match slice_for(session) {
        Some(SliceTake::Timeslice { files, tail_rows }) => Some((files, tail_rows)),
        _ => None,
    };
    if partial.is_none() {
        if let Some(hit) = table_cache()
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .get(&key)
        {
            return Arc::clone(hit);
        }
    }
    let dir = discover::session_directory(root, session);
    let spot_stamp = if spot {
        discover::meta_stamp(&dir.join("spot_data.csv"))
    } else {
        0
    };
    if let Some((files, tail_rows)) = partial {
        match take_grown(
            &dir,
            kind,
            files,
            tail_rows,
            spot_stamp,
            map_stamp,
            slice_stamp,
            device_stamp,
        ) {
            GrownHit::Same(table) => return table,
            GrownHit::More(previous) => {
                let _ = take_full_table();
                let extra = open_frames(root, session, family)
                    .map(|mut frames| {
                        if let Some(inner) = Arc::get_mut(&mut frames) {
                            inner.prior = Some((previous.files, previous.tail_rows));
                        }
                        build(&frames)
                    })
                    .unwrap_or_default();
                let table = if take_full_table() {
                    Arc::new(extra)
                } else {
                    let mut table = previous.table;
                    let grown = Arc::make_mut(&mut table);
                    extend_columns(grown, extra);
                    // The tail's clock starts at 0. The combined table counts from its first row.
                    restamp_sample_time(grown);
                    table
                };
                store_growth(
                    &dir,
                    kind,
                    files,
                    tail_rows,
                    spot_stamp,
                    map_stamp,
                    slice_stamp,
                    device_stamp,
                    Arc::clone(&table),
                );
                return table;
            }
            GrownHit::Miss => {}
        }
    }
    let _ = take_full_table();
    let table = Arc::new(
        open_frames(root, session, family)
            .map(|frames| build(&frames))
            .unwrap_or_default(),
    );
    let _ = take_full_table();
    if let Some((files, tail_rows)) = partial {
        store_growth(
            &dir,
            kind,
            files,
            tail_rows,
            spot_stamp,
            map_stamp,
            slice_stamp,
            device_stamp,
            Arc::clone(&table),
        );
        return table;
    }
    let mut cache = table_cache().lock().unwrap_or_else(|err| err.into_inner());
    if cache.len() >= TABLE_CACHE_CAP {
        evict_one(&mut cache);
    }
    cache.insert(key, Arc::clone(&table));
    table
}

/// Rows already published for this slice. The next poll appends the tail.
struct Grown {
    files: usize,
    tail_rows: usize,
    spot_stamp: u128,
    map_stamp: u128,
    slice_stamp: u128,
    device_stamp: u128,
    table: Table,
}

fn growth_cache() -> &'static Mutex<HashMap<(PathBuf, String), Grown>> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, String), Grown>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

thread_local! {
    static FULL_TABLE: Cell<bool> = const { Cell::new(false) };
}

fn mark_full_table() {
    FULL_TABLE.with(|flag| flag.set(true));
}

fn take_full_table() -> bool {
    FULL_TABLE.with(|flag| flag.replace(false))
}

enum GrownHit {
    Same(Table),
    More(Grown),
    Miss,
}

fn take_grown(
    dir: &Path,
    kind: &str,
    files: usize,
    tail_rows: usize,
    spot_stamp: u128,
    map_stamp: u128,
    slice_stamp: u128,
    device_stamp: u128,
) -> GrownHit {
    let key = (dir.to_path_buf(), kind.to_string());
    let mut cache = growth_cache().lock().unwrap_or_else(|err| err.into_inner());
    let Some(have) = cache.get(&key) else {
        return GrownHit::Miss;
    };
    if have.spot_stamp != spot_stamp
        || have.map_stamp != map_stamp
        || have.slice_stamp != slice_stamp
        || have.device_stamp != device_stamp
    {
        cache.remove(&key);
        return GrownHit::Miss;
    }
    if have.files == files && have.tail_rows == tail_rows {
        return GrownHit::Same(Arc::clone(&have.table));
    }
    if files < have.files || (files == have.files && tail_rows < have.tail_rows) {
        cache.remove(&key);
        return GrownHit::Miss;
    }
    cache
        .remove(&key)
        .map(GrownHit::More)
        .unwrap_or(GrownHit::Miss)
}

fn store_growth(
    dir: &Path,
    kind: &str,
    files: usize,
    tail_rows: usize,
    spot_stamp: u128,
    map_stamp: u128,
    slice_stamp: u128,
    device_stamp: u128,
    table: Table,
) {
    let mut cache = growth_cache().lock().unwrap_or_else(|err| err.into_inner());
    if cache.len() >= TABLE_CACHE_CAP {
        evict_one(&mut cache);
    }
    cache.insert(
        (dir.to_path_buf(), kind.to_string()),
        Grown {
            files,
            tail_rows,
            spot_stamp,
            map_stamp,
            slice_stamp,
            device_stamp,
            table,
        },
    );
}

fn extend_columns(base: &mut BTreeMap<String, Vec<f32>>, extra: BTreeMap<String, Vec<f32>>) {
    // The frame widths are the widest columns — merged timeslice frames
    // carry no canonical "energy" column to key on.
    let width = base.values().map(Vec::len).max().unwrap_or(0);
    let extra_width = extra.values().map(Vec::len).max().unwrap_or(0);
    for (key, values) in extra {
        if let Some(have) = base.get_mut(&key) {
            have.extend(values);
        } else if extra_width > 0 && values.len() == extra_width {
            let mut padded = vec![f32::NAN; width];
            padded.extend(values);
            base.insert(key, padded);
        }
        // A column whose length matches neither base nor extra can't be
        // aligned to either — leave it out rather than misalign rows.
    }
}

/// First sample of `index` that is not already in the previous partial table.
fn row_origin(index: usize, prior: Option<(usize, usize)>) -> Option<usize> {
    let Some((files, tail)) = prior else {
        return Some(0);
    };
    if index < files {
        None
    } else if index == files {
        Some(tail)
    } else {
        Some(0)
    }
}

fn open_frames(root: &Path, session: &str, family: Family) -> Option<Arc<Frames>> {
    if let Some(SliceTake::Timeslice { files, tail_rows }) = slice_for(session) {
        return frames_limited(root, session, family, files, tail_rows);
    }
    let key = frame_key(root, session, family);
    if let Some(hit) = frame_cache()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&key)
    {
        return Some(Arc::clone(hit));
    }
    let map = map_sheet(root, session);
    let energies = unique_seen(column(&map, "energy", &[]));
    let (kind, keep) = family_parse(family);
    // ponytail: timeslice read faults still surface as empty frames — walk
    // and archive errors are not threaded through the frame/table caches,
    // so a corrupt session reads as missing columns, not a read error.
    let (layers, sheets) = if key.dir.is_dir() {
        let listed = discover::list_timeslice_paths(&key.dir);
        if listed.is_empty() {
            return None;
        }
        let layers = listed.iter().map(|(index, _)| *index).collect();
        (layers, parse_paths(&listed, kind, keep))
    } else {
        // key.dir is a recorded archive path when one exists; when `path`
        // itself was the archive, session_directory returns a join that
        // cannot exist and the storage root is the archive to read.
        let storage = if key.dir.exists() {
            key.dir.as_path()
        } else {
            root
        };
        let listed = discover::read_timeslice_frames(storage, session);
        if listed.is_empty() {
            return None;
        }
        let layers = listed.iter().map(|(index, _)| *index).collect();
        let files: Vec<Vec<u8>> = listed.into_iter().map(|(_, bytes)| bytes).collect();
        (layers, read_sheets(&files, keep))
    };
    let frames = Arc::new(Frames {
        energies,
        layers,
        sheets,
        map,
        prior: None,
    });
    let mut cache = frame_cache().lock().unwrap_or_else(|err| err.into_inner());
    if cache.len() >= FRAME_CACHE_CAP {
        evict_one(&mut cache);
    }
    cache.insert(key, Arc::clone(&frames));
    Some(frames)
}

fn frames_limited(
    root: &Path,
    session: &str,
    family: Family,
    files: usize,
    tail_rows: usize,
) -> Option<Arc<Frames>> {
    let dir = discover::session_directory(root, session);
    if !dir.is_dir() {
        return None;
    }
    let listed = discover::list_timeslice_paths(&dir);
    if listed.is_empty() {
        set_tail_done(true, &dir);
        return None;
    }
    let map = map_sheet(root, session);
    let energies = unique_seen(column(&map, "energy", &[]));
    let (kind, keep) = family_parse(family);
    let full = files.min(listed.len());
    let tail = (full < listed.len() && tail_rows > 0).then(|| listed[full].clone());
    let no_tail = tail.is_none();
    let (sheets, layers) = std::thread::scope(|scope| {
        let tail_job = tail.map(|(index, path)| {
            let inherit = inherit_slice();
            (
                index,
                scope.spawn(move || {
                    let _slice = inherit.map(BoundScope::install);
                    sheet_rows(&path, kind, keep, tail_rows)
                }),
            )
        });
        let mut sheets = if full == 0 {
            Vec::new()
        } else {
            parse_paths(&listed[..full], kind, keep)
        };
        let mut layers: Vec<i64> = listed.iter().take(full).map(|(index, _)| *index).collect();
        if let Some((index, job)) = tail_job {
            sheets.push(job.join().unwrap());
            layers.push(index);
        }
        (sheets, layers)
    });
    if no_tail && full >= listed.len() {
        set_tail_done(true, &dir);
    }
    Some(Arc::new(Frames {
        energies,
        layers,
        sheets,
        map,
        prior: None,
    }))
}

/// `is_file()` follows links — session-dir reads use the link's own metadata
/// so a planted symlink cannot feed a file outside the session tree.
fn plain_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
}

fn map_sheet(root: &Path, session: &str) -> Arc<Sheet> {
    let path = discover::session_directory(root, session).join("input_map.csv");
    if plain_file(&path) {
        return sheet_all(&path, Keep::Map, |_| true);
    }
    Arc::new(
        discover::read_session_file(root, session, "input_map.csv")
            .map(|bytes| read_sheet(&bytes))
            .unwrap_or_else(empty_sheet),
    )
}

/// Planned `(x, y)` coordinates directly from `input_map.csv`, independent of
/// `spot_data.csv` or timeslice join keys.
pub(crate) fn plan_positions(root: &Path, session: &str) -> Option<(Vec<f32>, Vec<f32>)> {
    let map = map_sheet(root, session);
    let xs = column(&map, "x_position", &["position_x", "X_POSITION", "x_pos"]);
    let ys = column(&map, "y_position", &["position_y", "Y_POSITION", "y_pos"]);
    let mut ox = Vec::new();
    let mut oy = Vec::new();
    for (x, y) in xs.iter().zip(ys) {
        if x.is_finite() && y.is_finite() {
            ox.push(*x);
            oy.push(*y);
        }
    }
    (!ox.is_empty()).then_some((ox, oy))
}

pub(crate) fn merged_timeslice(root: &Path, session: &str) -> Table {
    cached_timeslice(root, session, "merged", false, Family::All, |frames| {
        let mut merged: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut rows = 0usize;
        for (index, sheet) in frames.sheets.iter().enumerate() {
            let Some(start) = row_origin(index, frames.prior) else {
                continue;
            };
            let mut sheet_rows = 0usize;
            for (name, values) in &sheet.num {
                let slice = values.get(start..).unwrap_or(&[]);
                if slice.is_empty() {
                    continue;
                }
                sheet_rows = sheet_rows.max(slice.len());
                // A column first seen in a later file needs NaN padding
                // for the earlier rows or it index-shifts against every
                // sibling column.
                let column = merged.entry(name.clone()).or_default();
                if column.len() < rows {
                    column.resize(rows, f32::NAN);
                }
                column.extend_from_slice(slice);
            }
            rows += sheet_rows;
            // Columns this sheet lacks must pad too — same alignment rule.
            for column in merged.values_mut() {
                if column.len() < rows {
                    column.resize(rows, f32::NAN);
                }
            }
        }
        merged
    })
}

pub(crate) fn load_spot(
    root: &Path,
    session: &str,
    chamber: bool,
    points: bool,
    raw_sigma: bool,
) -> Table {
    let dir = discover::session_directory(root, session);
    let spot_path = dir.join("spot_data.csv");
    let map_path = dir.join("input_map.csv");
    let rows = match slice_for(session) {
        Some(SliceTake::Spot { rows }) => Some(rows),
        _ => None,
    };
    let key = (rows.is_none() && spot_path.is_file() && map_path.is_file()).then(|| SpotCacheKey {
        spot_stamp: discover::meta_stamp(&spot_path),
        map_stamp: discover::meta_stamp(&map_path),
        device_stamp: discover::meta_stamp(&dir.join("config/map2map/devices.xml")).wrapping_add(
            discover::meta_stamp(&dir.join("config/map2map/scan_dose_system.xml")),
        ),
        point_stamp: point_time_stamp(&dir),
        dir,
        chamber,
        points,
        raw_sigma,
    });
    if let Some(key) = &key {
        let cache = spot_cache().lock().unwrap_or_else(|err| err.into_inner());
        if let Some(hit) = cache.get(key) {
            return Arc::clone(hit);
        }
    }
    let table = Arc::new(build_spot(root, session, chamber, points, raw_sigma, rows));
    if let Some(key) = key {
        let mut cache = spot_cache().lock().unwrap_or_else(|err| err.into_inner());
        if cache.len() >= SPOT_CACHE_CAP {
            evict_one(&mut cache);
        }
        cache.insert(key, Arc::clone(&table));
    }
    table
}

fn build_spot(
    root: &Path,
    session: &str,
    chamber: bool,
    points: bool,
    raw_sigma: bool,
    rows: Option<usize>,
) -> BTreeMap<String, Vec<f32>> {
    let dir = discover::session_directory(root, session);
    let map_path = dir.join("input_map.csv");
    let map = if plain_file(&map_path) {
        sheet_all(&map_path, Keep::Map, |_| true)
    } else if let Some(bytes) = discover::read_session_file(root, session, "input_map.csv") {
        Arc::new(read_sheet(&bytes))
    } else {
        if rows.is_some() {
            set_tail_done(true, &dir);
        }
        return BTreeMap::new();
    };
    let path = dir.join("spot_data.csv");
    let spot = if let Some(rows) = rows {
        sheet_rows(&path, Keep::Spot, spot_keep, rows)
    } else if plain_file(&path) {
        sheet_all(&path, Keep::Spot, spot_keep)
    } else {
        let Some(spot_bytes) = discover::read_session_file(root, session, "spot_data.csv") else {
            return BTreeMap::new();
        };
        Arc::new(read_sheet_where(&spot_bytes, spot_keep))
    };
    // ponytail: spot_delivery_ms sorts every timestamp in a layer, so a new row
    // can change a neighbor. The derived columns are rebuilt from this parsed
    // sheet instead of a suffix. The sheet itself is not read from disk again.
    let energy = column(&map, "energy", &[]);
    let dose = column(
        &spot,
        "ic1_total_dose",
        &["ic1_total_dose_spot", "ic1_dose"],
    );
    let n = energy.len().min(if dose.is_empty() {
        energy.len()
    } else {
        dose.len()
    });
    if n == 0 {
        return BTreeMap::new();
    }
    let target = column(&map, "charge_req", &["target_mu", "MU", "mu"]);
    let plan_x = column(&map, "x_position", &["position_x", "X_POSITION", "x_pos"]);
    let plan_y = column(&map, "y_position", &["position_y", "Y_POSITION", "y_pos"]);
    let plan_lookup = spot_plan(&map, plan_x, plan_y);
    let mut doses = Vec::new();
    for (concept, key) in [
        ("ic1_total_dose", "ic1_dose"),
        ("ic2_total_dose", "ic2_dose"),
        ("ic3_total_dose", "ic3_dose"),
    ] {
        let values = column(&spot, concept, &[key]);
        if values.len() >= n {
            doses.push((key, values));
        }
    }
    // Commanded strip per axis, recovered from the control-point tolerance
    // bands: a symmetric band centres on the command. The same midpoints give
    // `spot_positions` a same-frame reference for unit detection and give
    // `store_positions` a plan substitute when no plan map was logged.
    let strip_mid: [Option<Vec<f32>>; 4] = std::array::from_fn(|index| {
        let (ic, letter) = [("ic1", "b"), ("ic1", "a"), ("ic2", "b"), ("ic2", "a")][index];
        let lo = column(&map, &format!("{ic}_position_{letter}_min"), &[]);
        let hi = column(&map, &format!("{ic}_position_{letter}_max"), &[]);
        if lo.len() < n || hi.len() < n {
            return None;
        }
        Some(
            lo[..n]
                .iter()
                .zip(&hi[..n])
                .map(|(lo, hi)| (lo + hi) * 0.5)
                .collect(),
        )
    });
    let (mask_pos, finite_pos, mm_pos) =
        spot_positions(&spot, chamber, n, plan_lookup.as_ref(), &strip_mid);
    let sigma = spot_sigma(&spot, raw_sigma || chamber, n);
    let mut mask_cols: Vec<&[f32]> = vec![energy];
    let mut finite_cols: Vec<&[f32]> = Vec::new();
    if target.len() >= n {
        mask_cols.push(target);
    }
    // Commanded millimetre positions can legitimately read -1.0 — the
    // -1/-10000 sentinel rule belongs to device readings, not plan
    // coordinates. Measured positions stay in the sentinel mask: a raw -1
    // strip reading is itself the sentinel.
    if plan_x.len() >= n {
        finite_cols.push(plan_x);
    }
    if plan_y.len() >= n {
        finite_cols.push(plan_y);
    }
    for (_, values) in &doses {
        mask_cols.push(*values);
    }
    for values in &mask_pos {
        mask_cols.push(*values);
    }
    for values in &finite_pos {
        finite_cols.push(*values);
    }
    // Same row rule as the Python loader: a NaN, -1, or -10000 in sigma drops the spot.
    for (_, values) in &sigma {
        mask_cols.push(*values);
    }
    let keep = keep_mask(&mask_cols, n);
    let keep_finite = keep_mask_finite(&finite_cols, n);
    let keep: Vec<bool> = keep
        .iter()
        .zip(&keep_finite)
        .map(|(a, b)| *a && *b)
        .collect();
    if !keep.iter().any(|row| *row) {
        return BTreeMap::new();
    }
    let mut table = BTreeMap::new();
    table.insert("energy".to_string(), take_kept(energy, &keep));
    if target.len() >= n {
        table.insert("target_mu".to_string(), take_kept(target, &keep));
    }
    // The control-point map records the commanded dose per chamber — dose
    // error uses each chamber's own target when one is logged, and the shared
    // MU request only as the fallback.
    for (ic, dose_key) in [
        ("ic1", "ic1_dose"),
        ("ic2", "ic2_dose"),
        ("ic3", "ic3_dose"),
    ] {
        let named = format!("{ic}_dose_target");
        let mut values = column(&spot, &named, &[]);
        if values.len() < n {
            values = column(&map, &named, &[]);
        }
        let scale = if values.len() >= n {
            // The measured dose columns are still in `doses` — they enter the
            // table below this loop.
            doses
                .iter()
                .find(|(key, _)| *key == dose_key)
                .map(|(_, dose)| dose_unit_scale(dose, values))
                .unwrap_or(1.0)
        } else if target.len() >= n {
            values = target;
            1.0
        } else {
            continue;
        };
        table.insert(
            format!("{ic}_dose_tgt"),
            take_kept(&scale_column(values, scale), &keep),
        );
    }
    if plan_x.len() >= n && plan_y.len() >= n {
        let x = take_kept(plan_x, &keep);
        let y = take_kept(plan_y, &keep);
        table.insert(
            "radius".to_string(),
            x.iter()
                .zip(&y)
                .map(|(x, y)| (x * x + y * y).sqrt())
                .collect(),
        );
        table.insert("plan_x".to_string(), x);
        table.insert("plan_y".to_string(), y);
    }
    for (key, values) in &doses {
        table.insert((*key).to_string(), take_kept(values, &keep));
    }
    let mut derived = Vec::new();
    for (out, left, right, combine) in [
        (
            "ic1_dose_err_pct",
            "ic1_dose",
            "ic1_dose_tgt",
            dose_error_pct as fn(&[f32], &[f32]) -> Vec<f32>,
        ),
        (
            "ic2_dose_err_pct",
            "ic2_dose",
            "ic2_dose_tgt",
            dose_error_pct,
        ),
        (
            "ic3_dose_err_pct",
            "ic3_dose",
            "ic3_dose_tgt",
            dose_error_pct,
        ),
        ("ic1_dose_per_mu", "ic1_dose", "target_mu", dose_per_mu),
        ("ic2_dose_per_mu", "ic2_dose", "target_mu", dose_per_mu),
        ("ic3_dose_per_mu", "ic3_dose", "target_mu", dose_per_mu),
    ] {
        if let Some(values) = paired(&table, left, right, combine) {
            derived.push((out, values));
        }
    }
    if let Some(values) = paired(&table, "ic2_dose", "ic1_dose", dose_ratio_pct) {
        derived.push(("ic21_ratio", values));
        if let Some(values) = paired(&table, "ic3_dose", "ic1_dose", dose_ratio_pct) {
            derived.push(("ic31_ratio", values));
        }
        if let Some(values) = paired(&table, "ic3_dose", "ic2_dose", dose_ratio_pct) {
            derived.push(("ic32_ratio", values));
        }
    }
    for (key, values) in derived {
        table.insert(key.to_string(), values);
    }
    let mm = mm_pos.map(|column| column.map(|column| take_kept(column.as_slice(), &keep)));
    // The tolerance bands are channel counts, so they move through the same
    // strip-to-mm map as the measured axis before standing in for the plan.
    let strip_plan: [Option<Vec<f32>>; 4] = std::array::from_fn(|index| {
        strip_mid[index]
            .as_ref()
            .map(|target| take_kept(&g3_mm(target, AXIS_REVERSED[index]), &keep))
    });
    store_positions(&mut table, mm, &strip_plan);
    for (key, values) in sigma {
        table.insert(
            key.to_string(),
            map_kept(values, &keep, |value| value * 2.0),
        );
    }
    for (ic, axis, key) in [
        ("ic1", "x", "ic1_sig_x"),
        ("ic1", "y", "ic1_sig_y"),
        ("ic2", "x", "ic2_sig_x"),
        ("ic2", "y", "ic2_sig_y"),
    ] {
        let Some((_, values)) = column_suffix(&spot, ic, axis, &["spot_sigma_raw"]) else {
            continue;
        };
        if values.len() < n {
            continue;
        }
        table.insert(
            format!("{key}_raw"),
            map_kept(&values[..n], &keep, |value| value * 2.0),
        );
    }
    if let Ok(xml) = capped_text(&dir.join("config/map2map/devices.xml")) {
        add_sigma_error(&mut table, &xml);
    }
    let layer = num_named(&spot, "layer_id")
        .and_then(|key| spot.num.get(key))
        .or_else(|| num_named(&map, "layer_id").and_then(|key| map.num.get(key)));
    let spot_no = num_named(&spot, "spot_no")
        .and_then(|key| spot.num.get(key))
        .filter(|values| values.len() >= n);
    let time_ms = spot_time_ms(&spot, n);
    if let (Some(time), Some(layer)) = (time_ms.as_ref(), layer.filter(|v| v.len() >= n)) {
        let ms = spot_delivery_ms(&take_kept(time, &keep), &take_kept(layer, &keep));
        table.insert("spot_time".to_string(), ms);
        let point = ["point_time(ms)", "point_time_ms", "point_time"]
            .iter()
            .find_map(|name| num_clock(&spot, name, "ms"))
            .filter(|(values, _)| values.len() >= n)
            .map(|(values, scale)| {
                values
                    .iter()
                    .map(|value| value * scale)
                    .collect::<Vec<f32>>()
            })
            .map(|values| take_kept(&values, &keep))
            .or_else(|| {
                if !points {
                    return None;
                }
                let spots = spot_no?;
                let layers = layer;
                Some(lookup_point_time(
                    &dir,
                    &take_kept(spots, &keep),
                    &take_kept(layers, &keep),
                ))
            });
        if let Some(beam) = point.filter(|values| values.iter().any(|value| value.is_finite())) {
            let overhead = beam
                .iter()
                .zip(&table["spot_time"])
                .map(|(beam, total)| {
                    if beam.is_finite() && total.is_finite() {
                        (total - beam).max(0.0)
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            table.insert("beam_on_time".to_string(), beam);
            table.insert("overhead_time".to_string(), overhead);
        }
    }
    if table.contains_key("energy") && table.contains_key("target_mu") {
        if let Some(time) = wall_time(&spot, n) {
            add_dose_rate(&mut table, &take_kept(&time, &keep));
        }
    }
    if let Some(beam) = column_any(&spot, GATE_NAMES) {
        if beam.len() >= n {
            table.insert("beam_on".to_string(), take_kept(beam, &keep));
        }
    }
    if let Some(layer) = num_named(&spot, "layer_id")
        .and_then(|key| spot.num.get(key))
        .filter(|values| values.len() >= n)
    {
        let kept = take_kept(layer, &keep);
        if kept.len() == table.get("energy").map(Vec::len).unwrap_or(0) {
            table.insert("layer_id".to_string(), kept);
        }
    }
    stamp_spot_clock(&mut table, &spot, n, &keep);
    table
}

/// Seconds from the first finite wall stamp. A missing stamp leaves the column out.
fn stamp_spot_clock(table: &mut BTreeMap<String, Vec<f32>>, spot: &Sheet, n: usize, keep: &[bool]) {
    let rows = table.get("energy").map(Vec::len).unwrap_or(0);
    if rows == 0 {
        return;
    }
    let Some(stamps) = wall_time(spot, n) else {
        return;
    };
    let kept = take_kept(&stamps, keep);
    if kept.len() != rows {
        return;
    }
    if let Some(elapsed) = elapsed_seconds(&kept) {
        table.insert("time_s".to_string(), elapsed);
    }
}

fn elapsed_seconds(stamps: &[f64]) -> Option<Vec<f32>> {
    // A sentinel epoch like an unset RTC's 1970-01-01 parses to a finite 0.0 —
    // reject it only on epoch-scale clocks. A relative clock legitimately
    // starts at 0.0; filtering it NaNs the first delivered spot.
    let epoch_scale = stamps.iter().copied().fold(f64::NEG_INFINITY, f64::max) > 1e9;
    let ok = |value: f64| value.is_finite() && (!epoch_scale || value > 0.0);
    // A stray small stamp (a mislabeled counter in an epoch column) must
    // not become the origin — a session lasts hours, so an epoch clock's
    // real stamps sit within days of the max.
    let max = stamps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let plausible = |value: f64| !epoch_scale || value >= max - 30.0 * 86_400.0;
    let origin = stamps
        .iter()
        .copied()
        .find(|value| ok(*value) && plausible(*value))
        .or_else(|| stamps.iter().copied().find(|value| ok(*value)))?;
    Some(
        stamps
            .iter()
            .map(|value| {
                if ok(*value) && plausible(*value) {
                    (*value - origin) as f32
                } else {
                    f32::NAN
                }
            })
            .collect(),
    )
}

/// Epoch-scale clocks (a datetime column, an unset-RTC epoch, a host
/// uptime) must not leak the absolute clock into delivery times — rebase to
/// the first finite reading like elapsed_seconds does.
fn rebase_epoch_ms(times: &mut [f64]) {
    let epoch_scale = times.iter().copied().fold(f64::NEG_INFINITY, f64::max) > 1e12;
    if !epoch_scale {
        return;
    }
    let Some(origin) = times.iter().copied().find(|value| value.is_finite()) else {
        return;
    };
    for value in times.iter_mut() {
        if value.is_finite() {
            *value -= origin;
        }
    }
}

fn spot_time_ms(spot: &Sheet, n: usize) -> Option<Vec<f64>> {
    // Same fallback chain as wall_time so spot_time and time_s share a clock:
    // datetime (epoch seconds) covers files that log no ms timestamp at all.
    if let Some((time, scale)) = wide_clock(spot, "datetime", "s") {
        if time.len() >= n && time.iter().take(n).any(|value| value.is_finite()) {
            let mut ms: Vec<f64> = time[..n]
                .iter()
                .map(|value| value * scale * 1000.0)
                .collect();
            rebase_epoch_ms(&mut ms);
            return Some(ms);
        }
    }
    if let Some((seconds, s_scale)) = wide_clock(spot, "time_s", "s") {
        if seconds.len() >= n {
            // A time_ns column shorter than time_s would silently quantize
            // only the tail rows - fall back to uniform seconds.
            let nanos = wide_clock(spot, "time_ns", "ns").filter(|(values, _)| values.len() >= n);
            let time: Vec<f64> = seconds
                .iter()
                .take(n)
                .enumerate()
                .map(|(index, seconds)| {
                    let frac = nanos
                        .and_then(|(values, scale)| values.get(index).map(|v| v * scale / 1e6))
                        .unwrap_or(0.0);
                    seconds * s_scale * 1000.0 + frac
                })
                .collect();
            if time.iter().any(|value| value.is_finite()) {
                let mut time = time;
                rebase_epoch_ms(&mut time);
                return Some(time);
            }
        }
    }
    if let Some((time, scale)) = wide_clock(spot, "timestamp", "ms") {
        if time.len() >= n && time.iter().take(n).any(|value| value.is_finite()) {
            let mut ms: Vec<f64> = time[..n].iter().map(|value| value * scale).collect();
            rebase_epoch_ms(&mut ms);
            return Some(ms);
        }
    }
    None
}

/// Parenthesized unit a header carried before normalization dropped it:
/// `timestamp(s)`. None means the header had no unit suffix.
pub(crate) fn header_unit(key: &str) -> Option<&str> {
    let inner = key.trim_end().strip_suffix(')')?;
    inner.rfind('(').map(|index| &inner[index + 1..])
}

/// Seconds per unit for the clock units sheets write.
pub(crate) fn unit_seconds(unit: &str) -> Option<f64> {
    Some(match unit.to_ascii_lowercase().as_str() {
        "ns" => 1e-9,
        "us" | "µs" => 1e-6,
        "ms" => 1e-3,
        "s" => 1.0,
        "min" => 60.0,
        "h" => 3600.0,
        _ => return None,
    })
}

/// A wide clock column plus the factor that scales it into `unit`. A header
/// carrying a different `(unit)` - `time_s(min)` - still resolves; one with a
/// unit we cannot convert does not, instead of reading minutes as seconds.
pub(crate) fn wide_clock<'a>(sheet: &'a Sheet, name: &str, unit: &str) -> Option<(&'a [f64], f64)> {
    let key = wide_named(sheet, name)?;
    let factor = unit_seconds(header_unit(key).unwrap_or(unit))? / unit_seconds(unit)?;
    Some((sheet.wide.get(key)?.as_slice(), factor))
}

/// `wide_clock` for the f32 sheets.
pub(crate) fn num_clock<'a>(sheet: &'a Sheet, name: &str, unit: &str) -> Option<(&'a [f32], f32)> {
    let key = num_named(sheet, name)?;
    let factor = unit_seconds(header_unit(key).unwrap_or(unit))? / unit_seconds(unit)?;
    Some((sheet.num.get(key)?.as_slice(), factor as f32))
}

fn row_ok(value: f32) -> bool {
    value.is_finite() && value != -1.0 && value != -10000.0
}

/// Finite-only variant of `keep_mask` for columns where -1/-10000 are real
/// values (millimetre positions), not device sentinels.
fn keep_mask_finite(columns: &[&[f32]], n: usize) -> Vec<bool> {
    let mut keep = vec![true; n];
    for column in columns {
        if column.len() < n {
            continue;
        }
        for (slot, value) in keep.iter_mut().zip(*column) {
            if !value.is_finite() {
                *slot = false;
            }
        }
    }
    keep
}

fn keep_mask(columns: &[&[f32]], n: usize) -> Vec<bool> {
    let mut keep = vec![true; n];
    for column in columns {
        if column.len() < n {
            continue;
        }
        for (slot, value) in keep.iter_mut().zip(*column) {
            if !row_ok(*value) {
                *slot = false;
            }
        }
    }
    keep
}

fn take_kept<T: Copy>(values: &[T], keep: &[bool]) -> Vec<T> {
    values
        .iter()
        .zip(keep)
        .filter(|(_, keep)| **keep)
        .map(|(value, _)| *value)
        .collect()
}

fn map_kept(values: &[f32], keep: &[bool], mut map: impl FnMut(f32) -> f32) -> Vec<f32> {
    values
        .iter()
        .zip(keep)
        .filter(|(_, keep)| **keep)
        .map(|(value, _)| map(*value))
        .collect()
}

fn paired(
    table: &BTreeMap<String, Vec<f32>>,
    left: &str,
    right: &str,
    combine: fn(&[f32], &[f32]) -> Vec<f32>,
) -> Option<Vec<f32>> {
    Some(combine(table.get(left)?, table.get(right)?))
}

enum Measured<'a> {
    Same(&'a [f32]),
    Owned(Vec<f32>),
}

impl Measured<'_> {
    fn as_slice(&self) -> &[f32] {
        match self {
            Measured::Same(values) => values,
            Measured::Owned(values) => values,
        }
    }
}

/// `input_map` plan positions keyed by `(layer_id, spot_no)`, for fitting raw
/// strip positions to plan millimetres when no processed column was logged.
struct SpotPlan<'a> {
    rows: HashMap<(u32, u32), usize>,
    x: &'a [f32],
    y: &'a [f32],
}

fn spot_plan<'a>(map: &'a Sheet, x: &'a [f32], y: &'a [f32]) -> Option<SpotPlan<'a>> {
    let spots = num_named(map, "spot_no").and_then(|key| map.num.get(key))?;
    let layers = num_named(map, "layer_id").and_then(|key| map.num.get(key))?;
    let rows = spots
        .iter()
        .zip(layers)
        .enumerate()
        .map(|(row, (spot, layer))| ((layer.to_bits(), spot.to_bits()), row))
        .collect();
    Some(SpotPlan { rows, x, y })
}

/// Least-squares strip → plan mm for a raw-only session. The fit residual is
/// the delivery error itself, so unlike `fit_strip_iso` there is no tight
/// error gate — only a plausible slope and enough pairs.
fn plan_fit_axis(
    raw: &[f32],
    clock: &str,
    sheet: &Sheet,
    plan: &SpotPlan<'_>,
    x_axis: bool,
    n: usize,
) -> Option<(f32, f32)> {
    // The raw column's own controller block owns its clock — block 0's
    // spot_no pairs IC2 strips with the wrong plan rows.
    let (spots, layers) = clock_columns(sheet, Some(clock));
    let (spots, layers) = (spots?, layers?);
    let len = n.min(spots.len()).min(layers.len());
    let mut observed = HashMap::new();
    record_clock_keys(Some(&layers[..len]), Some(&spots[..len]), &mut observed);
    let mins = plan_min_spots(&plan.rows);
    let shift = infer_spot_shift(&observed, &plan.rows, &mins);
    let mut strips = Vec::new();
    let mut isos = Vec::new();
    for row in 0..len {
        let shifted = spots[row] + shift;
        let key = (layers[row].to_bits(), shifted.to_bits());
        let Some(&index) = plan.rows.get(&key) else {
            continue;
        };
        let planned = if x_axis {
            plan.x.get(index)
        } else {
            plan.y.get(index)
        };
        let (Some(&planned), Some(&strip)) = (planned, raw.get(row)) else {
            continue;
        };
        if !strip.is_finite() || !planned.is_finite() || strip <= 1.0 || strip >= 128.0 {
            continue;
        }
        strips.push(strip);
        isos.push(planned);
    }
    if strips.len() < 10 {
        return None;
    }
    let (slope, intercept) = linear_fit(&strips, &isos)?;
    (slope.abs() > 0.5 && slope.abs() < 10.0).then_some((slope, intercept))
}

fn store_positions(
    table: &mut BTreeMap<String, Vec<f32>>,
    mm: [Option<Vec<f32>>; 4],
    strip_plan: &[Option<Vec<f32>>; 4],
) {
    let keys = [
        ("ic1_x", "ic1_x_err", "plan_x"),
        ("ic1_y", "ic1_y_err", "plan_y"),
        ("ic2_x", "ic2_x_err", "plan_x"),
        ("ic2_y", "ic2_y_err", "plan_y"),
    ];
    let mut errors = Vec::new();
    for (index, ((_, err_key, plan_key), measured)) in keys.into_iter().zip(mm.iter()).enumerate() {
        let Some(measured) = measured else {
            continue;
        };
        let plan = table
            .get(plan_key)
            .map(Vec::as_slice)
            .or(strip_plan[index].as_deref());
        let Some(plan) = plan else {
            continue;
        };
        if plan.len() == measured.len() {
            errors.push((
                err_key,
                measured
                    .iter()
                    .zip(plan)
                    .map(|(measured, plan)| measured - plan)
                    .collect::<Vec<_>>(),
            ));
        }
    }
    for (key, values) in errors {
        table.insert(key.to_string(), values);
    }
    let x_diff = match (mm[0].as_deref(), mm[2].as_deref()) {
        (Some(ic1), Some(ic2)) => column_diff(ic1, ic2),
        _ => Vec::new(),
    };
    let y_diff = match (mm[1].as_deref(), mm[3].as_deref()) {
        (Some(ic1), Some(ic2)) => column_diff(ic1, ic2),
        _ => Vec::new(),
    };
    for ((pos_key, _, _), measured) in keys.into_iter().zip(mm) {
        let Some(measured) = measured else {
            continue;
        };
        table.insert(pos_key.to_string(), measured);
    }
    if !x_diff.is_empty() {
        table.insert("ic12_x_diff".to_string(), x_diff);
    }
    if !y_diff.is_empty() {
        table.insert("ic12_y_diff".to_string(), y_diff);
    }
    attach_position_derived(table);
}

/// Radial plan-frame error, and the same axes with one nozzle offset removed.
///
/// The offset is the mean of the finite samples on that chamber and axis.
fn attach_position_derived(table: &mut BTreeMap<String, Vec<f32>>) {
    for (x_key, y_key, radial, x_rel, y_rel, radial_rel) in [
        (
            "ic1_x_err",
            "ic1_y_err",
            "ic1_r_err",
            "ic1_x_err_rel",
            "ic1_y_err_rel",
            "ic1_r_err_rel",
        ),
        (
            "ic2_x_err",
            "ic2_y_err",
            "ic2_r_err",
            "ic2_x_err_rel",
            "ic2_y_err_rel",
            "ic2_r_err_rel",
        ),
    ] {
        let (Some(x), Some(y)) = (table.get(x_key).cloned(), table.get(y_key).cloned()) else {
            continue;
        };
        table.insert(radial.to_string(), radial_mm(&x, &y));
        let x_residual = remove_mean(&x);
        let y_residual = remove_mean(&y);
        table.insert(radial_rel.to_string(), radial_mm(&x_residual, &y_residual));
        table.insert(x_rel.to_string(), x_residual);
        table.insert(y_rel.to_string(), y_residual);
    }
}

fn attach_sigma_percent(table: &mut BTreeMap<String, Vec<f32>>) {
    let mut made = Vec::new();
    for (measured, error, out) in [
        ("ic1_sig_x", "ic1_sig_x_err", "ic1_sig_x_err_pct"),
        ("ic1_sig_y", "ic1_sig_y_err", "ic1_sig_y_err_pct"),
        ("ic2_sig_x", "ic2_sig_x_err", "ic2_sig_x_err_pct"),
        ("ic2_sig_y", "ic2_sig_y_err", "ic2_sig_y_err_pct"),
    ] {
        let (Some(measured), Some(error)) = (table.get(measured), table.get(error)) else {
            continue;
        };
        made.push((out, sigma_error_pct(measured, error)));
    }
    for (key, values) in made {
        table.insert(key.to_string(), values);
    }
}

/// Strip sign per axis in `g3_mm`: ic1 x and ic2 y run with the strip index,
/// the other two run against it. Shared by the chamber frame and the iso
/// fallback so both agree on direction.
const AXIS_REVERSED: [bool; 4] = [false, true, true, false];

/// Channel counts or millimetres: the control-point bands name the commanded
/// strip in the chamber's own channel frame, so a measured axis that tracks
/// them one-to-one is in channels while a slope near the 2 mm pitch is
/// already millimetres. Without a trustworthy reference, signed or
/// out-of-register values must be millimetres — channel counts stay in 1–128.
fn axis_in_mm(measured: &[f32], target: &[f32]) -> bool {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (m, t) in measured.iter().zip(target) {
        if row_ok(*m) && t.is_finite() {
            xs.push(*t);
            ys.push(*m);
        }
    }
    if xs.len() >= 10 {
        if let Some((slope, intercept)) = linear_fit(&xs, &ys) {
            let rms = (xs
                .iter()
                .zip(&ys)
                .map(|(x, y)| {
                    let err = y - (slope * x + intercept);
                    err * err
                })
                .sum::<f32>()
                / xs.len() as f32)
                .sqrt();
            if rms < 1.5 {
                if (slope.abs() - 1.0).abs() < 0.25 {
                    return false;
                }
                if (slope.abs() - 2.0).abs() < 0.6 {
                    return true;
                }
            }
        }
    }
    // ponytail: with no plan/strip reference the channels-vs-mm call is a
    // range guess, and positive-only mm (10..120) is indistinguishable from
    // channels - the rack's reported frame wins ties the wrong way there.
    measured
        .iter()
        .any(|value| row_ok(*value) && (*value < 0.0 || *value > 129.0))
}

/// Measured axis in chamber mm: raw channel counts go through the strip
/// pitch; a rack that already reports millimetres is kept as read.
fn axis_measured<'a>(raw: &'a [f32], target: Option<&[f32]>, index: usize) -> Measured<'a> {
    if axis_in_mm(raw, target.unwrap_or(&[])) {
        Measured::Same(raw)
    } else {
        Measured::Owned(g3_mm(raw, AXIS_REVERSED[index]))
    }
}

/// Columns that participate in the row mask, plus mm positions when the frame resolves.
fn spot_positions<'a>(
    spot: &'a Sheet,
    chamber: bool,
    n: usize,
    plan: Option<&SpotPlan<'_>>,
    strip_mid: &[Option<Vec<f32>>; 4],
) -> (Vec<&'a [f32]>, Vec<&'a [f32]>, [Option<Measured<'a>>; 4]) {
    if chamber {
        if let Some(raw) = four_slices(spot, "spot_position_raw", n) {
            let mm = std::array::from_fn(|index| {
                Some(axis_measured(
                    raw[index],
                    strip_mid[index].as_deref(),
                    index,
                ))
            });
            return (raw.to_vec(), Vec::new(), mm);
        }
        if let Some(raw) = four_slices(spot, "spot_raw", n) {
            let ic1_x = raw[0].iter().copied().map(remap_g2_raw).collect::<Vec<_>>();
            let ic1_y = raw[1].iter().copied().map(remap_g2_raw).collect::<Vec<_>>();
            let ic2_x = g2_ic2_mm(&ic1_x, raw[2]);
            let ic2_y = g2_ic2_mm(&ic1_y, raw[3]);
            return (
                raw.to_vec(),
                Vec::new(),
                [
                    Some(Measured::Owned(ic1_x)),
                    Some(Measured::Owned(ic1_y)),
                    Some(Measured::Owned(ic2_x)),
                    Some(Measured::Owned(ic2_y)),
                ],
            );
        }
    }
    let mut mask = Vec::new();
    let mut finite = Vec::new();
    let mut mm = [None, None, None, None];
    for (index, (ic, axis)) in [("ic1", "x"), ("ic1", "y"), ("ic2", "x"), ("ic2", "y")]
        .into_iter()
        .enumerate()
    {
        if let Some((_, values)) = column_suffix(spot, ic, axis, &["spot_position", "spot"]) {
            if values.len() < n {
                continue;
            }
            let values = &values[..n];
            // These are millimetres already — the -1/-10000 rule is for raw
            // device readings; a spot at exactly -1 mm is a real spot.
            finite.push(values);
            mm[index] = Some(Measured::Same(values));
            continue;
        }
        // Raw-only sessions have strips, not millimetres: fit them against the
        // plan so the iso-frame quantities still resolve.
        let Some((raw_name, raw)) =
            column_suffix(spot, ic, axis, &["spot_position_raw", "spot_raw"])
        else {
            continue;
        };
        if raw.len() < n {
            continue;
        }
        mask.push(&raw[..n]);
        if let Some((slope, intercept)) =
            plan.and_then(|plan| plan_fit_axis(raw, raw_name, spot, plan, axis == "x", n))
        {
            mm[index] = Some(Measured::Owned(
                raw[..n]
                    .iter()
                    .map(|value| slope * value + intercept)
                    .collect(),
            ));
        } else {
            // No plan to fit against: normalise the reported frame instead —
            // channels go through the strip pitch, millimetres stay as read.
            mm[index] = Some(axis_measured(&raw[..n], strip_mid[index].as_deref(), index));
        }
    }
    (mask, finite, mm)
}

/// Channels are 1-indexed 1..=128 — a stuck 0 or garbage 200 is an invalid
/// reading, not a position two millimetres past the physical edge.
fn g3_strip_mm(raw: f32, axis: usize) -> f32 {
    if !(1.0..=128.0).contains(&raw) {
        return f32::NAN;
    }
    if AXIS_REVERSED[axis] {
        remap_g3_raw_reversed(raw)
    } else {
        remap_g3_raw(raw)
    }
}

fn g3_mm(raw: &[f32], reversed: bool) -> Vec<f32> {
    // G3 strips are 1-indexed at a 2 mm pitch — the ±128 map is the G2
    // calibration and reads ~0.8% long everywhere (a full mm at the edges).
    let map = if reversed {
        remap_g3_raw_reversed
    } else {
        remap_g3_raw
    };
    raw.iter()
        .copied()
        .map(|value| {
            if (1.0..=128.0).contains(&value) {
                map(value)
            } else {
                f32::NAN
            }
        })
        .collect()
}

fn spot_sigma(spot: &Sheet, prefer_raw: bool, n: usize) -> Vec<(&'static str, &[f32])> {
    let order: &[&str] = if prefer_raw {
        &["spot_sigma_raw", "spot_sigma"]
    } else {
        &["spot_sigma", "spot_sigma_raw"]
    };
    let mut out = Vec::new();
    for (ic, axis, key) in [
        ("ic1", "x", "ic1_sig_x"),
        ("ic1", "y", "ic1_sig_y"),
        ("ic2", "x", "ic2_sig_x"),
        ("ic2", "y", "ic2_sig_y"),
    ] {
        let Some((_, values)) = column_suffix(spot, ic, axis, order) else {
            continue;
        };
        if values.len() >= n {
            out.push((key, &values[..n]));
        }
    }
    out
}

fn four_slices<'a>(spot: &'a Sheet, suffix: &str, n: usize) -> Option<[&'a [f32]; 4]> {
    let mut out = Vec::new();
    for (ic, axis) in [("ic1", "x"), ("ic1", "y"), ("ic2", "x"), ("ic2", "y")] {
        let (_, values) = column_suffix(spot, ic, axis, &[suffix])?;
        if values.len() < n {
            return None;
        }
        out.push(&values[..n]);
    }
    Some([out[0], out[1], out[2], out[3]])
}

fn column_suffix<'a>(
    spot: &'a Sheet,
    ic: &str,
    axis: &str,
    suffixes: &[&str],
) -> Option<(&'a str, &'a [f32])> {
    for suffix in suffixes {
        let with_r = format!("r_{ic}_{axis}_{suffix}");
        let plain = format!("{ic}_{axis}_{suffix}");
        if let Some(name) = num_named(spot, &with_r).or_else(|| num_named(spot, &plain)) {
            return spot.num.get(name).map(|values| (name, values.as_slice()));
        }
    }
    None
}

fn lookup_point_time(dir: &Path, spot_no: &[f32], layer: &[f32]) -> Vec<f32> {
    let found = layer_point_times(dir);
    spot_no
        .iter()
        .zip(layer)
        .map(|(spot, layer)| {
            found
                .get(&(spot.to_bits(), layer.to_bits()))
                .copied()
                .unwrap_or(f32::NAN)
        })
        .collect()
}

/// Stamp over the point-time files the spot build reads, keyed by position
/// in the layer tree so a changed file or a new layer invalidates the cache.
pub(crate) fn point_time_stamp(dir: &Path) -> u128 {
    let mut stamp = 0u128;
    let mut layers: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| !entry.file_type().is_ok_and(|kind| kind.is_symlink()))
                .map(|entry| entry.path())
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("layer-"))
                })
                .collect()
        })
        .unwrap_or_default();
    layers.sort();
    for layer in layers {
        let mut runs: Vec<PathBuf> = std::fs::read_dir(&layer)
            .map(|entries| {
                entries
                    .flatten()
                    .filter(|entry| !entry.file_type().is_ok_and(|kind| kind.is_symlink()))
                    .map(|entry| entry.path())
                    .filter(|path| {
                        path.file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| name.starts_with("run-"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        // run-10 sorts before run-2 lexicographically — sort numerically so
        // many-run sessions can't change which file feeds the lookup.
        runs.sort_by_key(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(|name| crate::discover::number_after(name, "run-"))
        });
        for run in runs {
            if let Some(path) = point_time_file(&run) {
                stamp = stamp.wrapping_add(discover::meta_stamp(&path));
            }
        }
    }
    stamp
}

fn layer_point_times(dir: &Path) -> HashMap<(u32, u32), f32> {
    let mut found = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return found;
    };
    let mut layers: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .filter(|entry| !entry.file_type().is_ok_and(|kind| kind.is_symlink()))
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("layer-"))
        })
        .collect();
    layers.sort();
    for layer_dir in layers {
        let Ok(entries) = std::fs::read_dir(&layer_dir) else {
            continue;
        };
        let mut runs: Vec<PathBuf> = entries
            .filter_map(|entry| entry.ok())
            .filter(|entry| !entry.file_type().is_ok_and(|kind| kind.is_symlink()))
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("run-"))
            })
            .collect();
        // run-10 sorts before run-2 lexicographically — sort numerically so
        // many-run sessions can't change which file feeds the lookup.
        runs.sort_by_key(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .map(|name| crate::discover::number_after(name, "run-"))
        });
        for run in runs {
            if let Some(path) = point_time_file(&run) {
                let bytes = std::fs::File::open(&path)
                    .map_err(|err| err.to_string())
                    .and_then(|mut file| {
                        discover::read_capped(&mut file, "point times", discover::MAX_MEMBER_BYTES)
                    });
                if let Ok(bytes) = bytes {
                    // A re-scanned layer delivers spots the first run's file
                    // never saw - merge every run instead of stopping at one.
                    insert_point_times(&mut found, &read_sheet(&bytes));
                }
            }
        }
    }
    found
}

fn point_time_file(run: &Path) -> Option<PathBuf> {
    for name in [
        "FX4_spot_data.csv",
        "IX256_1_spot_data.csv",
        "IX256_2_spot_data.csv",
        "RCI_spot_data.csv",
    ] {
        let path = run.join(name);
        if plain_file(&path) {
            return Some(path);
        }
    }
    let Ok(entries) = std::fs::read_dir(run) else {
        return None;
    };
    let mut others: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .filter(|entry| !entry.file_type().is_ok_and(|kind| kind.is_symlink()))
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("_spot_data.csv") && name != "TX2_spot_data.csv")
        })
        .collect();
    others.sort();
    others.into_iter().next()
}

fn insert_point_times(found: &mut HashMap<(u32, u32), f32>, sheet: &Sheet) {
    let Some(spots) = column_any(sheet, &["spot_no"]) else {
        return;
    };
    let Some(layers) = column_any(sheet, &["layer_id"]) else {
        return;
    };
    let Some((point, scale)) = ["point_time(ms)", "point_time_ms", "point_time"]
        .iter()
        .find_map(|name| num_clock(sheet, name, "ms"))
    else {
        return;
    };
    for ((spot, layer), point) in spots.iter().zip(layers).zip(point) {
        if spot.is_finite() && layer.is_finite() && point.is_finite() {
            found.insert((spot.to_bits(), layer.to_bits()), *point * scale);
        }
    }
}

fn add_sigma_error(table: &mut BTreeMap<String, Vec<f32>>, xml: &str) {
    let bands = parse_sigma_bands(xml);
    let mut made = Vec::new();
    for (key, device) in [
        ("ic1_sig_x", "IC_1_X"),
        ("ic1_sig_y", "IC_1_Y"),
        ("ic2_sig_x", "IC_2_X"),
        ("ic2_sig_y", "IC_2_Y"),
    ] {
        let (Some(energy), Some(measured)) = (table.get("energy"), table.get(key)) else {
            continue;
        };
        let mut error = Vec::with_capacity(measured.len());
        let mut pairs = Vec::new();
        for (sample, energy) in measured.iter().zip(energy) {
            match expected_mm(&bands, device, f64::from(*energy)) {
                Some(expected) if sample.is_finite() => {
                    pairs.push(*energy);
                    pairs.push(expected as f32);
                    error.push(sample - expected as f32);
                }
                _ => error.push(f32::NAN),
            }
        }
        // The expected band is per device - flattening all four into one
        // column stamped the first device's guides on every sigma panel.
        if !pairs.is_empty() {
            table.insert(format!("expected_sigma_{key}"), pairs);
        }
        made.push((format!("{key}_err"), error));
    }
    for (key, error) in made {
        table.insert(key, error);
    }
    attach_sigma_percent(table);
}

fn add_dose_rate(table: &mut BTreeMap<String, Vec<f32>>, time: &[f64]) {
    let energy = &table["energy"];
    let charge = &table["target_mu"];
    let n = energy.len().min(charge.len()).min(time.len());
    if n == 0 {
        return;
    }
    let mu_total: f64 = charge
        .iter()
        .take(n)
        .filter(|value| value.is_finite())
        .map(|value| f64::from(*value))
        .sum();
    let mut t_min = f64::MAX;
    let mut t_max = f64::MIN;
    let mut t_count = 0usize;
    for stamp in time.iter().take(n) {
        if stamp.is_finite() {
            t_min = t_min.min(*stamp);
            t_max = t_max.max(*stamp);
            t_count += 1;
        }
    }
    let span = t_max - t_min;
    if t_count < 2 || span < 0.05 || mu_total <= 0.0 {
        return;
    }
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for index in 0..n {
        if energy[index].is_finite() {
            groups
                .entry(energy[index].to_bits())
                .or_default()
                .push(index);
        }
    }
    let mut rows = Vec::new();
    for (bits, indices) in groups {
        let mut mu = 0.0f64;
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        let mut count = 0usize;
        for index in indices {
            if charge[index].is_finite() {
                mu += f64::from(charge[index]);
            }
            if time[index].is_finite() {
                lo = lo.min(time[index]);
                hi = hi.max(time[index]);
                count += 1;
            }
        }
        let duration = hi - lo;
        if count >= 2 && duration >= 0.05 && mu > 0.0 {
            rows.push((f32::from_bits(bits), (mu / duration) as f32));
        }
    }
    if rows.is_empty() {
        return;
    }
    rows.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    table.insert(
        "rate_energy".to_string(),
        rows.iter().map(|row| row.0).collect(),
    );
    table.insert(
        "mu_rate".to_string(),
        rows.iter().map(|row| row.1).collect(),
    );
    table.insert(
        "session_avg_rate".to_string(),
        vec![(mu_total / span) as f32],
    );
}

fn wall_time(spot: &Sheet, n: usize) -> Option<Vec<f64>> {
    if let Some((stamp, scale)) = wide_clock(spot, "datetime", "s") {
        if stamp.iter().take(n).any(|value| value.is_finite()) {
            return Some(stamp.iter().take(n).map(|value| value * scale).collect());
        }
    }
    if let Some((seconds, s_scale)) = wide_clock(spot, "time_s", "s") {
        let nanos = wide_clock(spot, "time_ns", "ns");
        let n = n.min(seconds.len());
        return Some(
            (0..n)
                .map(|index| {
                    // scale converts to ns — bring it to seconds like
                    // spot_time_ms's / 1e6, or the fraction dwarfs the
                    // whole-second part by 1e9.
                    let frac = nanos
                        .and_then(|(values, scale)| values.get(index).map(|v| v * scale / 1e9))
                        .unwrap_or(0.0);
                    seconds[index] * s_scale + frac
                })
                .collect(),
        );
    }
    let (stamp, scale) = wide_clock(spot, "timestamp", "ms")?;
    Some(
        stamp
            .iter()
            .take(n)
            .map(|value| value * scale / 1000.0)
            .collect(),
    )
}

pub(crate) fn load_slice_metric(root: &Path, session: &str, _metric: &str, chamber: bool) -> Table {
    let kind = if chamber {
        "slice-chamber"
    } else {
        "slice-iso"
    };
    cached_timeslice(root, session, kind, true, Family::Geometry, |frames| {
        build_slice_metric(root, session, chamber, frames)
    })
}

fn build_slice_metric(
    root: &Path,
    session: &str,
    chamber: bool,
    frames: &Frames,
) -> BTreeMap<String, Vec<f32>> {
    let spot_path = discover::session_directory(root, session).join("spot_data.csv");
    let spot = if plain_file(&spot_path) {
        Some(sheet_all(&spot_path, Keep::Spot, spot_keep))
    } else {
        discover::read_session_file(root, session, "spot_data.csv")
            .map(|bytes| Arc::new(read_sheet_where(&bytes, spot_keep)))
    };
    let plan = plan_xy(&frames.map);
    let previous = frames
        .prior
        .and_then(|span| recall_pos(root, session, chamber, span));
    let mut samples = previous
        .as_ref()
        .map(|state| state.samples.clone())
        .unwrap_or_else(|| std::array::from_fn(|_| HashMap::new()));
    let ingest_from = if previous.is_some() {
        frames.prior
    } else {
        None
    };
    if plan_spans(&plan) {
        for (index, sheet) in frames.sheets.iter().enumerate() {
            let Some(start) = row_origin(index, ingest_from) else {
                continue;
            };
            ingest_targets(sheet, &mut samples, start);
        }
    }
    let fitted = plan_spans(&plan)
        .then(|| fit_samples(&samples, &plan))
        .flatten();
    let strips = spot
        .as_deref()
        .map(strip_axes)
        .unwrap_or([None, None, None, None]);
    let (mut axes, mut shifts, shift_known) = if let Some((fitted, shifts)) = fitted {
        let mut axes = strips;
        let mut out = [0.0; 4];
        let mut known = [false; 4];
        for index in 0..4 {
            if fitted[index].is_some() {
                axes[index] = fitted[index];
                out[index] = shifts[index];
                known[index] = true;
            }
        }
        (axes, out, known)
    } else {
        (strips, [0.0; 4], [false; 4])
    };
    // Sessions without target columns (G2, older G3) or without spatial span
    // (parked / single-spot layers) still offset 1-based timeslice spot_no
    // against 0-based input_map spot_no — infer the shift from key coverage.
    let plan_shift = resolve_clock_shifts(&frames.sheets, &plan, &mut shifts, &shift_known);
    // A parked map has no span, so the strip fit cannot run. devices.xml is the
    // conversion that wrote the spot file's millimetre columns.
    if !chamber {
        let device = device_axes(&discover::session_directory(root, session));
        for (axis, device) in axes.iter_mut().zip(device) {
            if axis.is_none() {
                if let Some(device) = device {
                    *axis = Some(device);
                }
            }
        }
    }
    let gains = if chamber {
        [1.0; 4]
    } else {
        sigma_gain(spot.as_deref())
    };
    let append = previous
        .as_ref()
        .is_some_and(|state| !chamber && same_fit(&state.axes, &axes, &state.shifts, &shifts));
    if frames.prior.is_some() && !append {
        mark_full_table();
    }
    let row_from = if append { frames.prior } else { None };
    let rows = frames
        .sheets
        .iter()
        .map(|sheet| {
            num_col(sheet, "rci_in_trigger")
                .or_else(|| num_col(sheet, "r_beamOk"))
                .map(<[f32]>::len)
                .unwrap_or(0)
        })
        .sum();
    let mut energy = Vec::with_capacity(rows);
    let mut beam = Vec::with_capacity(rows);
    let mut plan_xs = Vec::with_capacity(rows);
    let mut plan_ys = Vec::with_capacity(rows);
    let mut ic1_x = Vec::with_capacity(rows);
    let mut ic1_y = Vec::with_capacity(rows);
    let mut ic2_x = Vec::with_capacity(rows);
    let mut ic2_y = Vec::with_capacity(rows);
    let mut ic1_x_mm = Vec::with_capacity(rows);
    let mut ic1_y_mm = Vec::with_capacity(rows);
    let mut ic2_x_mm = Vec::with_capacity(rows);
    let mut ic2_y_mm = Vec::with_capacity(rows);
    let mut sig: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(rows));
    let mut sig_err: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(rows));
    let config = SliceGeometry {
        plan: &plan,
        axes: &axes,
        shifts: &shifts,
        plan_shift,
        chamber,
        gains,
    };
    // Files do not share rows once the fit is known. Join before the table is published.
    let parts = std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for (file_index, sheet) in frames.sheets.iter().enumerate() {
            let Some(start) = row_origin(file_index, row_from) else {
                continue;
            };
            let tagged = frame_energy(
                sheet,
                &frames.map,
                &frames.energies,
                &frames.layers,
                frames.layers.get(file_index).copied().unwrap_or(-1),
                file_index,
            );
            jobs.push(scope.spawn(move || sheet_metric(sheet, &config, tagged, start)));
        }
        jobs.into_iter()
            .filter_map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    for part in parts {
        energy.extend(part.energy);
        beam.extend(part.beam);
        plan_xs.extend(part.plan_x);
        plan_ys.extend(part.plan_y);
        let [e0, e1, e2, e3] = part.err;
        ic1_x.extend(e0);
        ic1_y.extend(e1);
        ic2_x.extend(e2);
        ic2_y.extend(e3);
        let [m0, m1, m2, m3] = part.mm;
        ic1_x_mm.extend(m0);
        ic1_y_mm.extend(m1);
        ic2_x_mm.extend(m2);
        ic2_y_mm.extend(m3);
        for (into, values) in sig.iter_mut().zip(part.sig) {
            into.extend(values);
        }
        for (into, values) in sig_err.iter_mut().zip(part.sig_err) {
            into.extend(values);
        }
    }
    if chamber {
        if ic2_closer_reversed(&ic1_x_mm, &ic2_x_mm) {
            flip_chamber_error(&mut ic2_x, &ic2_x_mm);
            negate_finite(&mut ic2_x_mm);
        }
        if ic2_closer_reversed(&ic1_y_mm, &ic2_y_mm) {
            flip_chamber_error(&mut ic2_y, &ic2_y_mm);
            negate_finite(&mut ic2_y_mm);
        }
    }
    let mut table = BTreeMap::new();
    if energy.is_empty() {
        remember_pos(root, session, chamber, samples, axes, shifts);
        return table;
    }
    table.insert("energy".to_string(), energy);
    table.insert("beam_on".to_string(), beam);
    table.insert("ic1_x_err".to_string(), ic1_x);
    table.insert("ic1_y_err".to_string(), ic1_y);
    table.insert("ic2_x_err".to_string(), ic2_x);
    table.insert("ic2_y_err".to_string(), ic2_y);
    for (key, values) in [
        ("ic1_sig_x", std::mem::take(&mut sig[0])),
        ("ic1_sig_y", std::mem::take(&mut sig[1])),
        ("ic2_sig_x", std::mem::take(&mut sig[2])),
        ("ic2_sig_y", std::mem::take(&mut sig[3])),
        ("ic1_sig_x_err", std::mem::take(&mut sig_err[0])),
        ("ic1_sig_y_err", std::mem::take(&mut sig_err[1])),
        ("ic2_sig_x_err", std::mem::take(&mut sig_err[2])),
        ("ic2_sig_y_err", std::mem::take(&mut sig_err[3])),
    ] {
        table.insert(key.to_string(), values);
    }
    let gap = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .map(|(ic2, ic1)| ic2 - ic1)
            .collect::<Vec<_>>()
    };
    let x_diff = gap(&ic2_x_mm, &ic1_x_mm);
    let y_diff = gap(&ic2_y_mm, &ic1_y_mm);
    table.insert("ic1_x".to_string(), ic1_x_mm);
    table.insert("ic1_y".to_string(), ic1_y_mm);
    table.insert("ic2_x".to_string(), ic2_x_mm);
    table.insert("ic2_y".to_string(), ic2_y_mm);
    table.insert("ic12_x_diff".to_string(), x_diff);
    table.insert("ic12_y_diff".to_string(), y_diff);
    if row_from.is_some() || plan_xs.iter().any(|value| value.is_finite()) {
        table.insert("plan_x".to_string(), plan_xs);
        table.insert("plan_y".to_string(), plan_ys);
    }
    attach_position_derived(&mut table);
    attach_sigma_percent(&mut table);
    stamp_sample_time(&mut table);
    remember_pos(root, session, chamber, samples, axes, shifts);
    table
}

struct PosState {
    files: usize,
    tail_rows: usize,
    samples: [HashMap<(u32, u32), f32>; 4],
    axes: [Option<(f32, f32)>; 4],
    shifts: [f32; 4],
}

fn pos_cache() -> &'static Mutex<HashMap<(PathBuf, bool), PosState>> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, bool), PosState>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn recall_pos(root: &Path, session: &str, chamber: bool, span: (usize, usize)) -> Option<PosState> {
    let key = (discover::session_directory(root, session), chamber);
    let mut cache = pos_cache().lock().unwrap_or_else(|err| err.into_inner());
    let state = cache.get(&key)?;
    if state.files != span.0 || state.tail_rows != span.1 {
        cache.remove(&key);
        return None;
    }
    cache.remove(&key)
}

fn remember_pos(
    root: &Path,
    session: &str,
    chamber: bool,
    samples: [HashMap<(u32, u32), f32>; 4],
    axes: [Option<(f32, f32)>; 4],
    shifts: [f32; 4],
) {
    let Some(SliceTake::Timeslice { files, tail_rows }) = slice_for(session) else {
        return;
    };
    let mut cache = pos_cache().lock().unwrap_or_else(|err| err.into_inner());
    if cache.len() >= TABLE_CACHE_CAP {
        evict_one(&mut cache);
    }
    cache.insert(
        (discover::session_directory(root, session), chamber),
        PosState {
            files,
            tail_rows,
            samples,
            axes,
            shifts,
        },
    );
}

fn same_fit(
    left: &[Option<(f32, f32)>; 4],
    right: &[Option<(f32, f32)>; 4],
    left_shift: &[f32; 4],
    right_shift: &[f32; 4],
) -> bool {
    left_shift == right_shift
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| match (left, right) {
                (Some((left_slope, left_intercept)), Some((right_slope, right_intercept))) => {
                    left_slope.to_bits() == right_slope.to_bits()
                        && left_intercept.to_bits() == right_intercept.to_bits()
                }
                (None, None) => true,
                _ => false,
            })
}

struct AxisCols<'a> {
    raw: Option<&'a [f32]>,
    spot: Option<&'a [f32]>,
    layer: Option<&'a [f32]>,
    gate: Option<&'a [f32]>,
    confidence: Option<&'a [f32]>,
    error_code: Option<&'a [f32]>,
    sigma: Option<&'a [f32]>,
    sigma_target: Option<&'a [f32]>,
}

/// Exact key first, then a normalized-name pass so unit-suffixed headers
/// (`r_ic1_x(ch)`) written by older captures still resolve.
/// Devices log dose in nC but the commanded dose target in C — the columns
/// agree once the target is scaled. Any other unit pair is left as read.
pub(crate) fn dose_unit_scale(measured: &[f32], target: &[f32]) -> f32 {
    let m = median_abs(measured) as f32;
    let t = median_abs(target) as f32;
    if m <= 0.0 || t <= 0.0 {
        return 1.0;
    }
    let decades = (m / t).log10();
    if (8.0..10.0).contains(&decades) {
        1e9
    } else {
        1.0
    }
}

fn median_abs(values: &[f32]) -> f64 {
    let mut finite: Vec<f64> = values
        .iter()
        .filter(|v| v.is_finite() && **v != 0.0)
        .map(|v| v.abs() as f64)
        .collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(f64::total_cmp);
    finite[finite.len() / 2]
}

fn wide_named<'a>(sheet: &'a Sheet, name: &str) -> Option<&'a str> {
    if let Some((key, _)) = sheet.wide.get_key_value(name) {
        return Some(key.as_str());
    }
    let want = scan_kit_core::normalize_column_name(name);
    sheet
        .wide
        .keys()
        .find(|key| scan_kit_core::normalize_column_name(key) == want)
        .map(String::as_str)
}

fn num_named<'a>(sheet: &'a Sheet, name: &str) -> Option<&'a str> {
    if let Some((key, _)) = sheet.num.get_key_value(name) {
        return Some(key.as_str());
    }
    let want = scan_kit_core::normalize_column_name(name);
    sheet
        .num
        .keys()
        .find(|key| scan_kit_core::normalize_column_name(key) == want)
        .map(String::as_str)
}

fn num_col<'a>(sheet: &'a Sheet, name: &str) -> Option<&'a [f32]> {
    num_named(sheet, name).and_then(|name| sheet.num.get(name).map(Vec::as_slice))
}

fn bind_axis<'a>(sheet: &'a Sheet, ic: &str, axis: &str) -> AxisCols<'a> {
    let position = format!("r_{ic}_{axis}_position");
    let spot_position = format!("r_{ic}_{axis}_spot_position");
    let bare = format!("r_{ic}_{axis}");
    let spot_bare = format!("r_{ic}_{axis}_spot");
    let gates = [
        format!("{ic}_{axis}_fit_ok"),
        format!("r_{ic}_{axis}_spot_position_ok"),
        format!("r_{ic}_{axis}_position_ok"),
    ];
    let raw_name = num_named(sheet, &position)
        .or_else(|| num_named(sheet, &spot_position))
        .or_else(|| num_named(sheet, &bare))
        .or_else(|| num_named(sheet, &spot_bare))
        .map(str::to_owned);
    let (spot, layer) = clock_columns(sheet, raw_name.as_deref());
    AxisCols {
        raw: raw_name
            .as_ref()
            .and_then(|name| sheet.num.get(name))
            .map(Vec::as_slice),
        spot,
        layer,
        gate: gates.iter().find_map(|name| num_col(sheet, name)),
        confidence: num_col(sheet, &format!("r_{ic}_{axis}_confidence")),
        error_code: num_col(sheet, &format!("r_{ic}_{axis}_spot_error_code")),
        sigma: num_col(sheet, &format!("r_{ic}_{axis}_sigma")),
        sigma_target: num_col(sheet, &format!("{ic}_sigma_{axis}_target")),
    }
}

/// First controller block in `sheet` that owns both `spot_no` and `layer_id`.
/// Used when plan lookup cannot borrow a clock from any chamber axis.
fn first_clock_columns(sheet: &Sheet) -> (Option<&[f32]>, Option<&[f32]>) {
    let mut blocks: Vec<u32> = sheet.block.values().copied().collect();
    blocks.sort_unstable();
    blocks.dedup();
    for block in blocks {
        let spot = column_on_block(sheet, "spot_no", block);
        let layer = column_on_block(sheet, "layer_id", block);
        if spot.is_some() && layer.is_some() {
            return (spot, layer);
        }
    }
    (
        shared_column(sheet, "spot_no"),
        shared_column(sheet, "layer_id"),
    )
}

/// Spot and layer written by the same controller as `column`.
///
/// Controllers log side by side and stay a spot or two apart. The block is the
/// repeated `spot_no` that owns this column. A file with one spot column still
/// shares that clock.
fn clock_columns<'a>(
    sheet: &'a Sheet,
    column: Option<&str>,
) -> (Option<&'a [f32]>, Option<&'a [f32]>) {
    let block = column.and_then(|name| sheet.block.get(name)).copied();
    let spot = block
        .and_then(|block| column_on_block(sheet, "spot_no", block))
        .or_else(|| shared_column(sheet, "spot_no"));
    let layer = block
        .and_then(|block| column_on_block(sheet, "layer_id", block))
        .or_else(|| shared_column(sheet, "layer_id"));
    (spot, layer)
}

fn column_on_block<'a>(sheet: &'a Sheet, base: &str, block: u32) -> Option<&'a [f32]> {
    let name = sheet.block.iter().find_map(|(name, clock)| {
        (*clock == block && header_base(name).eq_ignore_ascii_case(base)).then_some(name.as_str())
    })?;
    sheet.num.get(name).map(Vec::as_slice)
}

fn shared_column<'a>(sheet: &'a Sheet, base: &str) -> Option<&'a [f32]> {
    let mut found = None;
    for name in sheet.num.keys() {
        if !header_base(name).eq_ignore_ascii_case(base) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(name.as_str());
    }
    found.and_then(|name| sheet.num.get(name).map(Vec::as_slice))
}

struct SheetMetric {
    energy: Vec<f32>,
    beam: Vec<f32>,
    plan_x: Vec<f32>,
    plan_y: Vec<f32>,
    err: [Vec<f32>; 4],
    mm: [Vec<f32>; 4],
    sig: [Vec<f32>; 4],
    sig_err: [Vec<f32>; 4],
}

#[derive(Clone, Copy)]
struct SliceGeometry<'a> {
    plan: &'a HashMap<(u32, u32), (f32, f32)>,
    axes: &'a [Option<(f32, f32)>; 4],
    shifts: &'a [f32; 4],
    plan_shift: f32,
    chamber: bool,
    gains: [f32; 4],
}

fn sheet_metric(
    sheet: &Sheet,
    config: &SliceGeometry<'_>,
    tagged: f32,
    start: usize,
) -> Option<SheetMetric> {
    let SliceGeometry {
        plan,
        axes,
        shifts,
        plan_shift: fallback_plan_shift,
        chamber,
        gains,
    } = *config;
    let trigger = column_any(sheet, GATE_NAMES);
    // Trigger-less files still emit geometry - align on the longest column
    // like sample_len rather than dropping the metric entirely.
    let n = trigger.map_or_else(
        || sheet.num.values().map(Vec::len).max().unwrap_or(0),
        |trigger| trigger.len(),
    );
    if start >= n {
        return None;
    }
    let count = n - start;
    let bound = [
        bind_axis(sheet, "ic1", "x"),
        bind_axis(sheet, "ic1", "y"),
        bind_axis(sheet, "ic2", "x"),
        bind_axis(sheet, "ic2", "y"),
    ];
    let (plan_layer, plan_spot, plan_shift) = bound
        .iter()
        .zip(shifts.iter().copied())
        .find_map(|(axis, shift)| {
            (axis.layer.is_some() && axis.spot.is_some()).then_some((axis.layer, axis.spot, shift))
        })
        .unwrap_or_else(|| {
            let (spot, layer) = first_clock_columns(sheet);
            (layer, spot, fallback_plan_shift)
        });
    let plan_x = [true, false, true, false];
    let mut energy = Vec::with_capacity(count);
    let mut beam = Vec::with_capacity(count);
    let mut planned_x = Vec::with_capacity(count);
    let mut planned_y = Vec::with_capacity(count);
    let mut err: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(count));
    let mut mm: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(count));
    let mut sig: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(count));
    let mut sig_err: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(count));
    // One timeslice spot is thousands of rows. The plan key stays put.
    let mut plan_clock_hit: Option<(u32, u32, Option<(f32, f32)>)> = None;
    let mut plan_hit: [Option<(u32, u32, Option<(f32, f32)>)>; 4] = [None; 4];
    for row in start..n {
        let on = trigger.is_none_or(|trigger| trigger[row] > 0.5);
        beam.push(if on { 1.0 } else { 0.0 });
        energy.push(tagged);
        let planned_pt = plan_cached(
            plan,
            plan_layer,
            plan_spot,
            row,
            plan_shift,
            &mut plan_clock_hit,
        );
        let (x, y) = planned_pt.unwrap_or((f32::NAN, f32::NAN));
        planned_x.push(x);
        planned_y.push(y);
        let mut position = [f32::NAN; 4];
        let mut accepted = [false; 4];
        for index in 0..4 {
            let axis = &bound[index];
            let raw = at(axis.raw, row);
            accepted[index] = axis_passes(axis, row);
            position[index] = if !accepted[index] {
                f32::NAN
            } else if chamber {
                if raw.is_finite() && raw >= 0.0 {
                    // Same strips as the spot files — ic1_y and ic2_x run
                    // reversed there too.
                    g3_strip_mm(raw, index)
                } else {
                    f32::NAN
                }
            } else if let Some((slope, intercept)) = axes[index] {
                // Channels are 1-indexed — g3_strip_mm's contract: a 0 or a
                // 200 is a missing reading, not a position.
                if raw.is_finite() && (1.0..=128.0).contains(&raw) {
                    slope * raw + intercept
                } else {
                    f32::NAN
                }
            } else {
                f32::NAN
            };
            let planned = plan_cached(
                plan,
                axis.layer,
                axis.spot,
                row,
                shifts[index],
                &mut plan_hit[index],
            )
            .map(|xy| if plan_x[index] { xy.0 } else { xy.1 })
            .unwrap_or(f32::NAN);
            let delta = if position[index].is_finite() && planned.is_finite() {
                position[index] - planned
            } else {
                f32::NAN
            };
            err[index].push(delta);
            mm[index].push(position[index]);
        }
        for (index, axis) in bound.iter().enumerate() {
            let gain = if chamber { 1.0 } else { gains[index] };
            let value = at(axis.sigma, row);
            let value = if !value.is_finite() || value <= 0.0 || value > 20.0 || !accepted[index] {
                f32::NAN
            } else {
                value * gain
            };
            sig[index].push(value);
            let target = at(axis.sigma_target, row);
            sig_err[index].push(if value.is_finite() && target.is_finite() && target > 0.0 {
                value - target * gain
            } else {
                f32::NAN
            });
        }
    }
    Some(SheetMetric {
        energy,
        beam,
        plan_x: planned_x,
        plan_y: planned_y,
        err,
        mm,
        sig,
        sig_err,
    })
}

fn plan_cached(
    plan: &HashMap<(u32, u32), (f32, f32)>,
    layer: Option<&[f32]>,
    spot: Option<&[f32]>,
    row: usize,
    shift: f32,
    hit: &mut Option<(u32, u32, Option<(f32, f32)>)>,
) -> Option<(f32, f32)> {
    let layer = at(layer, row);
    let spot = at(spot, row) + shift;
    if !layer.is_finite() || !spot.is_finite() {
        return None;
    }
    let key = (layer.to_bits(), spot.to_bits());
    if let Some((have_layer, have_spot, xy)) = *hit {
        if have_layer == key.0 && have_spot == key.1 {
            return xy;
        }
    }
    let xy = plan.get(&key).copied();
    *hit = Some((key.0, key.1, xy));
    xy
}

fn at(column: Option<&[f32]>, row: usize) -> f32 {
    column
        .and_then(|values| values.get(row))
        .copied()
        .unwrap_or(f32::NAN)
}

fn axis_passes(axis: &AxisCols<'_>, row: usize) -> bool {
    if let Some(values) = axis.gate {
        let value = values.get(row).copied().unwrap_or(f32::NAN);
        if !value.is_finite() || value == 0.0 {
            return false;
        }
    }
    if let Some(values) = axis.confidence {
        let value = values.get(row).copied().unwrap_or(f32::NAN);
        if !value.is_finite() || value < 80.0 {
            return false;
        }
    }
    if let Some(values) = axis.error_code {
        let value = values.get(row).copied().unwrap_or(f32::NAN);
        if !value.is_finite() || value != 0.0 {
            return false;
        }
    }
    true
}

fn ic2_closer_reversed(ic1_mm: &[f32], ic2_mm: &[f32]) -> bool {
    let mut forward = Vec::new();
    let mut reversed = Vec::new();
    for (ic1, ic2) in ic1_mm.iter().zip(ic2_mm) {
        if ic1.is_finite() && ic2.is_finite() {
            forward.push((ic1 - ic2).abs());
            reversed.push((ic1 + ic2).abs());
        }
    }
    if forward.is_empty() {
        return false;
    }
    median(&reversed) < median(&forward)
}

fn negate_finite(values: &mut [f32]) {
    for value in values {
        if value.is_finite() {
            *value = -*value;
        }
    }
}

fn flip_chamber_error(err: &mut [f32], forward_mm: &[f32]) {
    for (err, mm) in err.iter_mut().zip(forward_mm) {
        if err.is_finite() && mm.is_finite() {
            let planned = *mm - *err;
            *err = -*mm - planned;
        }
    }
}

fn plan_xy(map: &Sheet) -> HashMap<(u32, u32), (f32, f32)> {
    let mut out = HashMap::new();
    let layer = column(map, "layer_id", &["layer_id"]);
    let spot = column(map, "spot_no", &["spot_no"]);
    let x = column(map, "x_position", &["position_x", "X_POSITION", "x_pos"]);
    let y = column(map, "y_position", &["position_y", "Y_POSITION", "y_pos"]);
    for (((layer, spot), x), y) in layer.iter().zip(spot).zip(x).zip(y) {
        out.insert((layer.to_bits(), spot.to_bits()), (*x, *y));
    }
    out
}

fn plan_min_spots<V>(plan: &HashMap<(u32, u32), V>) -> HashMap<u32, f32> {
    let mut mins: HashMap<u32, f32> = HashMap::new();
    for &(layer, spot) in plan.keys() {
        let spot = f32::from_bits(spot);
        if !spot.is_finite() {
            continue;
        }
        mins.entry(layer)
            .and_modify(|have| *have = have.min(spot))
            .or_insert(spot);
    }
    mins
}

fn record_clock_keys(
    layer: Option<&[f32]>,
    spot: Option<&[f32]>,
    observed: &mut HashMap<(u32, u32), usize>,
) {
    let (Some(layer), Some(spot)) = (layer, spot) else {
        return;
    };
    let mut current: Option<((u32, u32), usize)> = None;
    for (&l, &s) in layer.iter().zip(spot) {
        if !l.is_finite() || !s.is_finite() {
            continue;
        }
        let key = (l.to_bits(), s.to_bits());
        match &mut current {
            Some((have, count)) if *have == key => *count += 1,
            Some((have, count)) => {
                *observed.entry(*have).or_insert(0) += *count;
                *have = key;
                *count = 1;
            }
            None => current = Some((key, 1)),
        }
    }
    if let Some((key, count)) = current {
        *observed.entry(key).or_insert(0) += count;
    }
}

fn infer_spot_shift<V>(
    observed: &HashMap<(u32, u32), usize>,
    plan: &HashMap<(u32, u32), V>,
    mins: &HashMap<u32, f32>,
) -> f32 {
    if observed.is_empty() || plan.is_empty() {
        return 0.0;
    }
    let mut best: Option<((usize, usize, usize, i32, i32), f32)> = None;
    for shift in -2i32..=2 {
        let mut unique_hits = 0usize;
        let mut row_hits = 0usize;
        let mut min_hits = HashSet::new();
        for (&(layer, spot), &rows) in observed {
            let shifted = f32::from_bits(spot) + shift as f32;
            if !shifted.is_finite() {
                continue;
            }
            let key = (layer, shifted.to_bits());
            if plan.contains_key(&key) {
                unique_hits += 1;
                row_hits += rows;
                if mins.get(&layer).is_some_and(|&min| min.to_bits() == key.1) {
                    min_hits.insert(layer);
                }
            }
        }
        if unique_hits == 0 {
            continue;
        }
        let rank = (unique_hits, min_hits.len(), row_hits, -shift.abs(), shift);
        if best.as_ref().is_none_or(|(have, _)| rank > *have) {
            best = Some((rank, shift as f32));
        }
    }
    best.map_or(0.0, |(_, shift)| shift)
}

fn resolve_clock_shifts(
    sheets: &[Arc<Sheet>],
    plan: &HashMap<(u32, u32), (f32, f32)>,
    shifts: &mut [f32; 4],
    known: &[bool; 4],
) -> f32 {
    if plan.is_empty() {
        return 0.0;
    }
    let mins = plan_min_spots(plan);
    let axes = [("ic1", "x"), ("ic1", "y"), ("ic2", "x"), ("ic2", "y")];
    let mut any_axis_clock = false;
    for (index, (ic, axis)) in axes.into_iter().enumerate() {
        if known[index] {
            any_axis_clock = true;
            continue;
        }
        let mut observed = HashMap::new();
        for sheet in sheets {
            let bound = bind_axis(sheet, ic, axis);
            if bound.layer.is_some() && bound.spot.is_some() {
                any_axis_clock = true;
                record_clock_keys(bound.layer, bound.spot, &mut observed);
            }
        }
        if !observed.is_empty() {
            shifts[index] = infer_spot_shift(&observed, plan, &mins);
        }
    }
    if any_axis_clock {
        return shifts[0];
    }
    let mut observed = HashMap::new();
    for sheet in sheets {
        let (spot, layer) = first_clock_columns(sheet);
        record_clock_keys(layer, spot, &mut observed);
    }
    infer_spot_shift(&observed, plan, &mins)
}

fn plan_spans(plan: &HashMap<(u32, u32), (f32, f32)>) -> bool {
    let mut x_lo = f32::MAX;
    let mut x_hi = f32::MIN;
    let mut y_lo = f32::MAX;
    let mut y_hi = f32::MIN;
    for (x, y) in plan.values() {
        if x.is_finite() {
            x_lo = x_lo.min(*x);
            x_hi = x_hi.max(*x);
        }
        if y.is_finite() {
            y_lo = y_lo.min(*y);
            y_hi = y_hi.max(*y);
        }
    }
    x_hi - x_lo >= 0.1 || y_hi - y_lo >= 0.1
}

/// Each target is keyed by the spot and layer in that target's own controller
/// block. IC2 can be on the next spot while IC1 is still on the previous one.
/// ponytail: the first finite target per spot stands in for the per-spot median.
fn ingest_targets(sheet: &Sheet, samples: &mut [HashMap<(u32, u32), f32>; 4], start: usize) {
    let names = [
        "ic1_position_x_target",
        "ic1_position_y_target",
        "ic2_position_x_target",
        "ic2_position_y_target",
    ];
    for (index, name) in names.iter().enumerate() {
        let Some(name) = num_named(sheet, name) else {
            continue;
        };
        let values = &sheet.num[name];
        let (spots, layers) = clock_columns(sheet, Some(name));
        for row in start..values.len() {
            let sample = values[row];
            let layer = at(layers, row);
            let spot = at(spots, row);
            if !sample.is_finite() || !layer.is_finite() || !spot.is_finite() {
                continue;
            }
            samples[index]
                .entry((layer.to_bits(), spot.to_bits()))
                .or_insert(sample);
        }
    }
}

fn fit_samples(
    samples: &[HashMap<(u32, u32), f32>; 4],
    plan: &HashMap<(u32, u32), (f32, f32)>,
) -> Option<([Option<(f32, f32)>; 4], [f32; 4])> {
    let mut axes = [None; 4];
    let mut shifts = [0.0; 4];
    let mut any = false;
    for index in 0..4 {
        let Some((axis, shift)) = fit_target_axis(&samples[index], plan, index % 2 == 0) else {
            continue;
        };
        axes[index] = Some(axis);
        shifts[index] = shift;
        any = true;
    }
    any.then_some((axes, shifts))
}

fn fit_target_axis(
    samples: &HashMap<(u32, u32), f32>,
    plan: &HashMap<(u32, u32), (f32, f32)>,
    x_axis: bool,
) -> Option<((f32, f32), f32)> {
    let mut best: Option<((usize, i32, i32), (f32, f32), f32)> = None;
    for shift in -2i32..=2 {
        let mut strips = Vec::new();
        let mut isos = Vec::new();
        for ((layer, spot), sample) in samples {
            let shifted = f32::from_bits(*spot) + shift as f32;
            let Some(planned) = plan.get(&(*layer, shifted.to_bits())) else {
                continue;
            };
            strips.push(*sample);
            isos.push(if x_axis { planned.0 } else { planned.1 });
        }
        if strips.len() < 10 {
            continue;
        }
        let Some(axis) = fit_strip_iso(&strips, &isos) else {
            continue;
        };
        let rank = (strips.len(), -shift.abs(), shift);
        if best.as_ref().is_none_or(|(have, _, _)| rank > *have) {
            best = Some((rank, axis, shift as f32));
        }
    }
    best.map(|(_, axis, shift)| (axis, shift))
}

fn strip_axes(spot: &Sheet) -> [Option<(f32, f32)>; 4] {
    let mut axes = [None, None, None, None];
    for (index, (ic, axis)) in [("ic1", "x"), ("ic1", "y"), ("ic2", "x"), ("ic2", "y")]
        .into_iter()
        .enumerate()
    {
        let Some((_, strip)) = column_suffix(spot, ic, axis, &["spot_position_raw", "spot_raw"])
        else {
            continue;
        };
        let Some((_, iso)) = column_suffix(spot, ic, axis, &["spot_position", "spot"]) else {
            continue;
        };
        axes[index] = fit_strip_iso(strip, iso);
    }
    axes
}

fn fit_strip_iso(strip: &[f32], iso: &[f32]) -> Option<(f32, f32)> {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (strip, iso) in strip.iter().zip(iso) {
        if strip.is_finite() && iso.is_finite() && *strip > 1.0 && *strip < 128.0 {
            xs.push(*strip);
            ys.push(*iso);
        }
    }
    if xs.len() < 10 {
        return None;
    }
    let (slope, intercept) = linear_fit(&xs, &ys)?;
    if slope.abs() < 0.01 {
        return None;
    }
    let span =
        ys.iter().copied().fold(f32::MIN, f32::max) - ys.iter().copied().fold(f32::MAX, f32::min);
    if span < 0.1 {
        return None;
    }
    let mut resid = 0.0f32;
    for (x, y) in xs.iter().zip(&ys) {
        let err = y - (slope * x + intercept);
        resid += err * err;
    }
    if (resid / xs.len() as f32).sqrt() > 0.05 {
        return None;
    }
    Some((slope, intercept))
}

/// Strip → isocenter mm from `devices.xml` and `scan_dose_system.xml`.
///
/// Magnification is virtual SAD over source-to-device distance. The sign carries
/// `reverse_strips`. Missing chambers stay unset so the strip fit can still run.
fn device_axes(dir: &Path) -> [Option<(f32, f32)>; 4] {
    let Ok(devices) = capped_text(&dir.join("config/map2map/devices.xml")) else {
        return [None; 4];
    };
    let Ok(system) = capped_text(&dir.join("config/map2map/scan_dose_system.xml")) else {
        return [None; 4];
    };
    let Some(sad) = tag_float(&system, "source_to_isocenter_distance") else {
        return [None; 4];
    };
    if !(sad > 0.0 && sad <= 1.0e5) {
        return [None; 4];
    }
    let mut axes = [None; 4];
    for (index, name) in ["IC_1_X", "IC_1_Y", "IC_2_X", "IC_2_Y"]
        .into_iter()
        .enumerate()
    {
        axes[index] = chamber_axis(&devices, name, sad);
    }
    axes
}

fn chamber_axis(xml: &str, name: &str, sad: f32) -> Option<(f32, f32)> {
    let needle = format!("name=\"{name}\"");
    let at = xml.find(&needle)?;
    let start = xml[..at].rfind("<ion_chamber")?;
    let rest = &xml[at..];
    let end = at + rest.find("</ion_chamber>")?;
    let body = &xml[start..end];
    let mut pitch = tag_float(body, "strip_to_mm")?;
    let count = tag_float(body, "strip_count")?;
    let sdd = tag_float(body, "source_to_device_distance_mm")?;
    if sdd.abs() <= 1.0e-4 || count <= 0.0 {
        return None;
    }
    if pitch.abs() < 0.1 {
        pitch = 1.0;
    }
    let offset = tag_float(body, "zero_offset_at_iso_mm").unwrap_or(0.0);
    let reverse = tag_text(body, "reverse_strips")
        .is_some_and(|text| text != "0" && !text.eq_ignore_ascii_case("false"));
    let sign = if reverse { -1.0 } else { 1.0 };
    let slope = sign * pitch * (sad / sdd);
    // Strips are 1-indexed 1..=count like the fitted axes — the center is
    // (count + 1) / 2, not the 0-indexed midpoint.
    let center = count / 2.0 + 0.5;
    Some((slope, offset - slope * center))
}

fn tag_text<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let start = xml.find(&open)? + open.len();
    let rest = &xml[start..];
    let end = rest.find('<')?;
    Some(rest[..end].trim())
}

fn tag_float(xml: &str, tag: &str) -> Option<f32> {
    tag_text(xml, tag)?.parse().ok()
}

/// Millimetres per strip for timeslice sigma.
///
/// Modern logs store `r_*_sigma` in strips. The spot file's processed/raw pair
/// is the conversion already applied to that session. A log without the pair
/// keeps the recorded number.
fn sigma_gain(spot: Option<&Sheet>) -> [f32; 4] {
    let mut gain = [1.0; 4];
    let Some(spot) = spot else {
        return gain;
    };
    for (index, (ic, axis)) in [("ic1", "x"), ("ic1", "y"), ("ic2", "x"), ("ic2", "y")]
        .into_iter()
        .enumerate()
    {
        let Some((_, raw)) = column_suffix(spot, ic, axis, &["spot_sigma_raw"]) else {
            continue;
        };
        let Some((_, iso)) = column_suffix(spot, ic, axis, &["spot_sigma"]) else {
            continue;
        };
        let mut ratios = Vec::new();
        for (raw, iso) in raw.iter().zip(iso) {
            if *raw > 0.2 && iso.is_finite() && *iso > 0.0 {
                ratios.push(*iso / *raw);
            }
        }
        if ratios.len() < 10 {
            continue;
        }
        let ratio = median(&ratios);
        if ratio > 1.5 && ratio < 20.0 {
            gain[index] = ratio;
        }
    }
    gain
}

pub(crate) fn load_timeslice(root: &Path, session: &str, metric: &str) -> Table {
    // The default picture plots beam current. Amplifier, field, and peak
    // columns stay out of this parse.
    let family = if matches!(metric, "ic_current" | "current_ratio") {
        Family::Current
    } else {
        Family::Signals
    };
    cached_timeslice(
        root,
        session,
        &format!("metric:{metric}"),
        false,
        family,
        |frames| {
            if metric == "current_ratio" {
                if frames.prior.is_some() {
                    mark_full_table();
                }
                return current_ratio_from(
                    &frames.sheets,
                    &frames.map,
                    &frames.energies,
                    &frames.layers,
                );
            }
            if matches!(
                metric,
                "fit_confidence" | "peak_amplitude" | "amplifier_error" | "probe_field"
            ) {
                return signal_from(
                    &frames.sheets,
                    &frames.map,
                    &frames.energies,
                    &frames.layers,
                    metric,
                    frames.prior,
                );
            }
            current_from(
                &frames.sheets,
                &frames.map,
                &frames.energies,
                &frames.layers,
                frames.prior,
            )
        },
    )
}

/// Column names from the first line of the files for one grain.
///
/// The body stays unread. The picker uses these names and does not open a file.
///
/// ponytail: 32 header lists. A repeat plot (glyph, bins, filter) stats the same
/// files and skips the directory walk. A changed length or mtime reads the line
/// again. A timeslice file that is not there yet is not cached, so the next
/// call still looks.
const HEADER_CACHE_CAP: usize = 32;

#[derive(Hash, PartialEq, Eq)]
struct HeaderKey {
    dir: PathBuf,
    timeslice: bool,
}

struct HeaderEntry {
    watched: Vec<(PathBuf, u128)>,
    columns: Vec<String>,
}

fn header_cache() -> &'static Mutex<HashMap<HeaderKey, HeaderEntry>> {
    static CACHE: OnceLock<Mutex<HashMap<HeaderKey, HeaderEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn grain_columns(root: &Path, session: &str, timeslice: bool) -> Vec<String> {
    let dir = discover::session_directory(root, session);
    let key = HeaderKey {
        dir: dir.clone(),
        timeslice,
    };
    if let Some(hit) = header_cache()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&key)
    {
        if hit
            .watched
            .iter()
            .all(|(path, stamp)| discover::meta_stamp(path) == *stamp)
        {
            return hit.columns.clone();
        }
    }
    let (columns, watched, cacheable) = read_grain_headers(&dir, timeslice);
    if cacheable {
        let mut cache = header_cache().lock().unwrap_or_else(|err| err.into_inner());
        if cache.len() >= HEADER_CACHE_CAP {
            evict_one(&mut cache);
        }
        cache.insert(
            key,
            HeaderEntry {
                watched,
                columns: columns.clone(),
            },
        );
    }
    columns
}

/// `true` when the session folder holds this grain's file. Archives and
/// remote sessions are not probed — they report present so nothing is hidden.
pub(crate) fn grain_present(root: &Path, session: &str, timeslice: bool) -> bool {
    let dir = discover::session_directory(root, session);
    if !dir.is_dir() {
        return true;
    }
    if timeslice {
        first_named(&dir, |name| {
            name.ends_with("timeslice_data_device_units.csv")
        })
        .is_some()
    } else {
        plain_file(&dir.join("spot_data.csv"))
    }
}

fn read_grain_headers(dir: &Path, timeslice: bool) -> (Vec<String>, Vec<(PathBuf, u128)>, bool) {
    let mut names = Vec::new();
    let mut watched = Vec::new();
    let mut cacheable = true;
    if timeslice {
        let (files, dirs) = named_files(dir, &|name| {
            name.ends_with("timeslice_data_device_units.csv")
        });
        for path in &files {
            for name in header_columns(path) {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
            watched.push(watch(path));
        }
        // A later device's file lands under one of these dirs — watching them
        // makes a late arrival invalidate the cached header set instead of
        // hiding its columns.
        for sub in dirs {
            watched.push(watch(&sub));
        }
        if files.is_empty() {
            cacheable = false;
        }
    } else {
        let path = dir.join("spot_data.csv");
        names.extend(header_columns(&path));
        watched.push(watch(&path));
    }
    let map = dir.join("input_map.csv");
    names.extend(header_columns(&map));
    watched.push(watch(&map));
    (names, watched, cacheable)
}

fn watch(path: &Path) -> (PathBuf, u128) {
    let stamp = discover::meta_stamp(path);
    (path.to_path_buf(), stamp)
}

fn header_columns(path: &Path) -> Vec<String> {
    if !plain_file(path) {
        return Vec::new();
    }
    let Ok(file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    // A header line is short — cap the read so a crafted unbounded first
    // line cannot inflate memory. Banner lines skip like read_sheet's
    // header_span or the picker reports the comment as the schema.
    let limited = std::io::Read::take(file, 1 << 20);
    let mut reader = std::io::BufReader::new(limited);
    let mut line = String::new();
    loop {
        line.clear();
        let Ok(read) = std::io::BufRead::read_line(&mut reader, &mut line) else {
            return Vec::new();
        };
        if read == 0 {
            return Vec::new();
        }
        if let Some(first) = line.bytes().find(|byte| !byte.is_ascii_whitespace()) {
            if first != b'#' || crate::columns::hash_header_line(line.as_bytes()) {
                break;
            }
        }
    }
    let line = line.trim_end_matches(['\r', '\n']);
    let mut names = Vec::new();
    let mut cursor = 0usize;
    while let Some((start, end, next)) = next_cell(line, cursor) {
        if next <= cursor {
            break;
        }
        let name = cell_owned(line, start, end);
        if !name.is_empty() {
            names.push(name);
        }
        cursor = next;
    }
    names
}

fn first_named(dir: &Path, pred: impl Fn(&str) -> bool) -> Option<PathBuf> {
    fn walk(dir: &Path, pred: &impl Fn(&str) -> bool, depth: u8) -> Option<PathBuf> {
        let mut files = Vec::new();
        let mut dirs = Vec::new();
        for entry in std::fs::read_dir(dir).ok()?.flatten() {
            // file_type only answers the link question — on DT_UNKNOWN
            // filesystems its is_file/is_dir are both false, so the real type
            // still goes through a stat. Links are refused either way.
            if entry.file_type().is_ok_and(|kind| kind.is_symlink()) {
                continue;
            }
            let path = entry.path();
            if path.is_file() {
                files.push(path);
            } else if path.is_dir() && depth < 6 {
                dirs.push(path);
            }
        }
        files.sort();
        for path in files {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            if pred(name) {
                return Some(path);
            }
        }
        dirs.sort();
        for child in dirs {
            if let Some(found) = walk(&child, pred, depth + 1) {
                return Some(found);
            }
        }
        None
    }
    walk(dir, &pred, 0)
}

/// Every file matching `pred` under `dir` (depth ≤ 6) plus every directory
/// visited — callers watch the dirs so a file landing later invalidates.
fn named_files(dir: &Path, pred: &impl Fn(&str) -> bool) -> (Vec<PathBuf>, Vec<PathBuf>) {
    fn walk(
        dir: &Path,
        pred: &impl Fn(&str) -> bool,
        depth: u8,
        files: &mut Vec<PathBuf>,
        dirs: &mut Vec<PathBuf>,
    ) {
        dirs.push(dir.to_path_buf());
        let Some(read) = std::fs::read_dir(dir).ok() else {
            return;
        };
        let mut found = Vec::new();
        let mut children = Vec::new();
        for entry in read.flatten() {
            // Same rule as first_named: file_type answers only the link
            // question; DT_UNKNOWN filesystems still need the stat.
            if entry.file_type().is_ok_and(|kind| kind.is_symlink()) {
                continue;
            }
            let path = entry.path();
            if path.is_file() {
                found.push(path);
            } else if path.is_dir() && depth < 6 {
                children.push(path);
            }
        }
        found.sort();
        files.extend(found.into_iter().filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(pred)
        }));
        for child in children {
            walk(&child, pred, depth + 1, files, dirs);
        }
    }
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    walk(dir, pred, 0, &mut files, &mut dirs);
    (files, dirs)
}

pub(crate) fn timeslice_energy_only(metric: &str) -> bool {
    matches!(
        metric,
        "fit_confidence" | "peak_amplitude" | "amplifier_error" | "probe_field"
    )
}

/// The file's own layer_id tags its energy from the input map when every
/// row agrees — a repainted energy in `layer-2` or 1-indexed folders then
/// cannot borrow a sibling's energy. Only then does `layer-N` pick the Nth
/// unique energy; a path with no layer folder uses the file's order.
fn frame_energy(
    sheet: &Sheet,
    map: &Sheet,
    energies: &[f32],
    layers: &[i64],
    layer_idx: i64,
    file_index: usize,
) -> f32 {
    if let Some(tag) = sheet_layer_energy(sheet, map) {
        return tag;
    }
    let index = if layer_idx >= 0 {
        // The Nth delivered layer picks the Nth unique energy — folder
        // numbers are not positional (1-indexed or non-contiguous).
        let mut order: Vec<i64> = layers.to_vec();
        order.sort_unstable();
        order.dedup();
        order
            .iter()
            .position(|layer| *layer == layer_idx)
            .unwrap_or(usize::MAX)
    } else {
        file_index
    };
    energies.get(index).copied().unwrap_or(f32::NAN)
}

/// Energy of the single layer a timeslice file reports, joined through the
/// input map's own layer rows.
fn sheet_layer_energy(sheet: &Sheet, map: &Sheet) -> Option<f32> {
    let layers = column_any(sheet, &["layer_id"])?;
    let layer = *layers.iter().find(|value| value.is_finite())?;
    if !layers
        .iter()
        .all(|value| !value.is_finite() || *value == layer)
    {
        return None;
    }
    let map_layers = column_any(map, &["layer_id"])?;
    let energies = column_any(map, &["energy"])?;
    let mut found = None;
    for (map_layer, energy) in map_layers.iter().zip(energies) {
        if map_layer.is_finite() && energy.is_finite() && *map_layer == layer {
            // Per-spot maps repeat the layer's energy per row - only a
            // disagreeing second row is ambiguous and falls to the folder
            // index.
            if found.is_some_and(|have| !same(have, *energy)) {
                return None;
            }
            found = Some(*energy);
        }
    }
    found
}

#[cfg(test)]
pub(crate) fn signal_table(
    files: &[Vec<u8>],
    energies: &[f32],
    layers: &[i64],
    metric: &str,
) -> BTreeMap<String, Vec<f32>> {
    signal_from(
        &read_sheets(files, signal_column),
        &empty_sheet(),
        energies,
        layers,
        metric,
        None,
    )
}

fn signal_from(
    sheets: &[Arc<Sheet>],
    map: &Sheet,
    energies: &[f32],
    layers: &[i64],
    metric: &str,
    prior: Option<(usize, usize)>,
) -> BTreeMap<String, Vec<f32>> {
    let spec: &[(&str, &str)] = match metric {
        "fit_confidence" => &[
            ("ic1_x_confidence", "r_ic1_x_confidence"),
            ("ic1_y_confidence", "r_ic1_y_confidence"),
            ("ic2_x_confidence", "r_ic2_x_confidence"),
            ("ic2_y_confidence", "r_ic2_y_confidence"),
        ],
        "peak_amplitude" => &[
            ("ic1_x_peak", "ic1_x_peak_amplitude"),
            ("ic1_y_peak", "ic1_y_peak_amplitude"),
            ("ic2_x_peak", "ic2_x_peak_amplitude"),
            ("ic2_y_peak", "ic2_y_peak_amplitude"),
        ],
        "probe_field" => &[("field_x", "mag_field_x"), ("field_y", "mag_field_y")],
        _ => &[],
    };
    let mut energy = Vec::new();
    let mut beam = Vec::new();
    if metric == "amplifier_error" {
        let mut stored = vec![Vec::new(); 6];
        for (index, sheet) in sheets.iter().enumerate() {
            let Some(start) = row_origin(index, prior) else {
                continue;
            };
            let tag = frame_energy(
                sheet,
                map,
                energies,
                layers,
                layers.get(index).copied().unwrap_or(-1),
                index,
            );
            let cmd_x = concept_col(sheet, "amplifier_cmd_x");
            let read_x = concept_col(sheet, "amplifier_readback_x");
            let cmd_y = concept_col(sheet, "amplifier_cmd_y");
            let read_y = concept_col(sheet, "amplifier_readback_y");
            let diff_x = column_diff(cmd_x, read_x);
            let diff_y = column_diff(cmd_y, read_y);
            let columns = [
                diff_x.as_slice(),
                diff_y.as_slice(),
                cmd_x,
                read_x,
                cmd_y,
                read_y,
            ];
            append_samples(
                sheet,
                tag,
                &columns,
                start,
                &mut energy,
                &mut beam,
                &mut stored,
            );
        }
        return signal_rows(
            energy,
            beam,
            &[
                ("amp_x", &stored[0]),
                ("amp_y", &stored[1]),
                ("amp_cmd_x", &stored[2]),
                ("amp_read_x", &stored[3]),
                ("amp_cmd_y", &stored[4]),
                ("amp_read_y", &stored[5]),
            ],
        );
    }
    let mut stored = vec![Vec::new(); spec.len()];
    for (index, sheet) in sheets.iter().enumerate() {
        let Some(start) = row_origin(index, prior) else {
            continue;
        };
        let tag = frame_energy(
            sheet,
            map,
            energies,
            layers,
            layers.get(index).copied().unwrap_or(-1),
            index,
        );
        let columns: Vec<&[f32]> = spec
            .iter()
            .map(|(_, concept)| concept_col(sheet, concept))
            .collect();
        append_samples(
            sheet,
            tag,
            &columns,
            start,
            &mut energy,
            &mut beam,
            &mut stored,
        );
    }
    let pairs: Vec<(&str, &Vec<f32>)> = spec
        .iter()
        .zip(&stored)
        .map(|((key, _), values)| (*key, values))
        .collect();
    signal_rows(energy, beam, &pairs)
}

fn concept_col<'a>(sheet: &'a Sheet, concept: &str) -> &'a [f32] {
    find_header(sheet, concept, &[])
        .and_then(|name| sheet.num.get(name))
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Readback minus command. An axis is absent when either column is missing.
fn column_diff(command: &[f32], readback: &[f32]) -> Vec<f32> {
    if command.is_empty() || readback.is_empty() {
        return Vec::new();
    }
    command
        .iter()
        .zip(readback)
        .map(|(command, readback)| {
            if command.is_finite() && readback.is_finite() {
                readback - command
            } else {
                f32::NAN
            }
        })
        .collect()
}

/// Trigger length, or the longest requested column when the file has no trigger.
fn sample_len(sheet: &Sheet, columns: &[&[f32]]) -> usize {
    column_any(sheet, GATE_NAMES)
        .map(|values| values.len())
        .filter(|n| *n > 0)
        .unwrap_or_else(|| columns.iter().map(|column| column.len()).max().unwrap_or(0))
}

fn append_samples(
    sheet: &Sheet,
    tag: f32,
    columns: &[&[f32]],
    start: usize,
    energy: &mut Vec<f32>,
    beam_out: &mut Vec<f32>,
    series_out: &mut [Vec<f32>],
) {
    let n = sample_len(sheet, columns);
    if n == 0 || start >= n {
        return;
    }
    let gate = column_any(sheet, GATE_NAMES);
    for sample in start..n {
        energy.push(tag);
        for (out, column) in series_out.iter_mut().zip(columns) {
            out.push(column.get(sample).copied().unwrap_or(f32::NAN));
        }
        beam_out.push(
            gate.and_then(|values| values.get(sample).copied())
                .unwrap_or(1.0),
        );
    }
}

fn signal_rows(
    energy: Vec<f32>,
    beam: Vec<f32>,
    pairs: &[(&str, &Vec<f32>)],
) -> BTreeMap<String, Vec<f32>> {
    let mut table = BTreeMap::new();
    if energy.is_empty() {
        return table;
    }
    table.insert("energy".to_string(), energy);
    table.insert("beam_on".to_string(), beam);
    for (key, values) in pairs {
        if values.iter().any(|value| value.is_finite()) {
            table.insert((*key).to_string(), (*values).clone());
        }
    }
    stamp_sample_time(&mut table);
    table
}

fn current_from(
    sheets: &[Arc<Sheet>],
    map: &Sheet,
    energies: &[f32],
    layers: &[i64],
    prior: Option<(usize, usize)>,
) -> BTreeMap<String, Vec<f32>> {
    let mut out_energy = Vec::new();
    let mut ic1 = Vec::new();
    let mut ic2 = Vec::new();
    let mut ic3 = Vec::new();
    let mut beam = Vec::new();
    let mut any_ic3 = false;
    for (index, sheet) in sheets.iter().enumerate() {
        let Some(start) = row_origin(index, prior) else {
            continue;
        };
        let tag = frame_energy(
            sheet,
            map,
            energies,
            layers,
            layers.get(index).copied().unwrap_or(-1),
            index,
        );
        let a = scaled_current(sheet, "ic1");
        let b = scaled_current(sheet, "ic2");
        let c = ic3_current(sheet);
        let gate = column_any(sheet, GATE_NAMES);
        let n = sample_len(sheet, &[a.as_slice(), b.as_slice(), c.as_slice()]);
        for sample in start..n {
            out_energy.push(tag);
            ic1.push(*a.get(sample).unwrap_or(&f32::NAN));
            ic2.push(*b.get(sample).unwrap_or(&f32::NAN));
            let part = *c.get(sample).unwrap_or(&f32::NAN);
            if part.is_finite() {
                any_ic3 = true;
            }
            ic3.push(part);
            beam.push(gate.and_then(|v| v.get(sample).copied()).unwrap_or(1.0));
        }
    }
    let mut table = BTreeMap::new();
    if !out_energy.is_empty() {
        table.insert("energy".to_string(), out_energy);
        table.insert("ic1_current".to_string(), ic1);
        table.insert("ic2_current".to_string(), ic2);
        if any_ic3 {
            table.insert("ic3_current".to_string(), ic3);
        }
        table.insert("beam_on".to_string(), beam);
        stamp_sample_time(&mut table);
    }
    table
}

/// Timeslice rows are 1 ms apart, the same clock Timeline draws.
pub(crate) const SAMPLE_S: f32 = 0.001;

fn stamp_sample_time(table: &mut BTreeMap<String, Vec<f32>>) {
    let Some(n) = table.get("energy").map(Vec::len).filter(|n| *n > 0) else {
        return;
    };
    table.insert(
        "time_s".to_string(),
        (0..n).map(|index| index as f32 * SAMPLE_S).collect(),
    );
}

fn restamp_sample_time(table: &mut BTreeMap<String, Vec<f32>>) {
    if table.contains_key("time_s") {
        stamp_sample_time(table);
    }
}

/// Layer-change times for the scrubber. Timeslice uses the 1 ms file clock.
/// Spot rows use the wall clock already stored on `time_s`.
pub(crate) fn timeline_layers(root: &Path, sessions: &[String], timeslice: bool) -> Vec<f32> {
    let mut marks = Vec::new();
    for session in sessions {
        if timeslice {
            marks.extend(timeslice_layer_marks(root, session));
        } else {
            marks.extend(spot_layer_marks(root, session));
        }
    }
    marks.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    marks.dedup_by(|left, right| left.to_bits() == right.to_bits());
    marks
}

fn spot_layer_marks(root: &Path, session: &str) -> Vec<f32> {
    let table = load_spot(root, session, false, false, false);
    scan_kit_core::layer_edges(
        table.get("time_s").map(Vec::as_slice).unwrap_or(&[]),
        table.get("layer_id").map(Vec::as_slice).unwrap_or(&[]),
    )
}

fn timeslice_layer_marks(root: &Path, session: &str) -> Vec<f32> {
    let Some(frames) = open_frames(root, session, Family::Current) else {
        return Vec::new();
    };
    let mut marks = Vec::new();
    let mut cursor = 0.0f32;
    let mut previous: Option<i64> = None;
    for (index, sheet) in frames.sheets.iter().enumerate() {
        let rows = clock_rows(sheet);
        let folder = frames.layers.get(index).copied().unwrap_or(-1);
        let column = num_named(sheet, "layer_id")
            .and_then(|key| sheet.num.get(key))
            .filter(|values| values.iter().any(|value| value.is_finite()));
        if let Some(ids) = column {
            for row in 0..rows {
                let Some(id) = ids.get(row).copied().filter(|value| value.is_finite()) else {
                    continue;
                };
                if id.abs() >= 9e18 {
                    continue;
                }
                note_layer(
                    &mut marks,
                    &mut previous,
                    id as i64,
                    cursor + row as f32 * SAMPLE_S,
                );
            }
        } else if folder >= 0 && rows > 0 {
            note_layer(&mut marks, &mut previous, folder, cursor);
        }
        cursor += rows as f32 * SAMPLE_S;
    }
    marks
}

fn clock_rows(sheet: &Sheet) -> usize {
    let triggered = sample_len(sheet, &[]);
    if triggered > 0 {
        triggered
    } else {
        sheet.num.values().map(Vec::len).max().unwrap_or(0)
    }
}

fn note_layer(marks: &mut Vec<f32>, previous: &mut Option<i64>, id: i64, at: f32) {
    if previous.is_some_and(|seen| seen != id) && at > 0.0 {
        marks.push(at);
    }
    *previous = Some(id);
}

fn current_ratio_from(
    sheets: &[Arc<Sheet>],
    map: &Sheet,
    energies: &[f32],
    layers: &[i64],
) -> BTreeMap<String, Vec<f32>> {
    let mut out_energy = Vec::new();
    let mut ic21 = Vec::new();
    let mut ic31 = Vec::new();
    let mut ic32 = Vec::new();
    let mut clock = Vec::new();
    let mut cursor = 0.0f32;
    let mut any_ic3 = false;
    for (index, sheet) in sheets.iter().enumerate() {
        let tag = frame_energy(
            sheet,
            map,
            energies,
            layers,
            layers.get(index).copied().unwrap_or(-1),
            index,
        );
        let a = scaled_current(sheet, "ic1");
        let b = scaled_current(sheet, "ic2");
        let c = ic3_current(sheet);
        let gate = column_any(sheet, GATE_NAMES);
        let plateau = |values: &[f32]| plateau_mean(values, gate);
        let left = plateau(&a);
        let right = plateau(&b);
        let third = plateau(&c);
        let n = sample_len(sheet, &[a.as_slice(), b.as_slice(), c.as_slice()]);
        if n == 0 {
            continue;
        }
        cursor += n as f32 * SAMPLE_S;
        clock.push(cursor);
        out_energy.push(tag);
        ic21.push(sym_pct(right, left));
        if third.is_finite() {
            any_ic3 = true;
        }
        ic31.push(sym_pct(third, left));
        ic32.push(sym_pct(third, right));
    }
    let mut table = BTreeMap::new();
    if !out_energy.is_empty() {
        let rows = out_energy.len();
        table.insert("energy".to_string(), out_energy);
        table.insert("beam_on".to_string(), vec![1.0; rows]);
        table.insert("time_s".to_string(), clock);
        table.insert("ic21_ratio".to_string(), ic21);
        if any_ic3 {
            table.insert("ic31_ratio".to_string(), ic31);
            table.insert("ic32_ratio".to_string(), ic32);
        }
    }
    table
}

fn plateau_mean(values: &[f32], gate: Option<&[f32]>) -> f32 {
    let on: Vec<f32> = values
        .iter()
        .enumerate()
        .filter_map(|(index, value)| {
            let passed = gate
                .map(|gate| gate.get(index).copied().unwrap_or(0.0) > 0.5)
                .unwrap_or(true);
            (passed && value.is_finite()).then_some(*value)
        })
        .collect();
    if on.len() < 10 {
        return f32::NAN;
    }
    // The plateau cut follows the data - a hard nA floor dropped whole
    // quiet layers from the ratio with no sign they were thresholded out.
    let p95 = percentile(&on, 0.95);
    let floor = 0.75 * p95;
    let kept: Vec<f32> = on.into_iter().filter(|value| *value >= floor).collect();
    if kept.len() < 3 {
        f32::NAN
    } else {
        (kept.iter().map(|v| f64::from(*v)).sum::<f64>() / kept.len() as f64) as f32
    }
}

fn sym_pct(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || (a + b).abs() < 1e-12 {
        f32::NAN
    } else {
        (a - b) / ((a + b) / 2.0) * 100.0
    }
}

fn scaled_current(sheet: &Sheet, ic: &str) -> Vec<f32> {
    let fallback = [
        format!("r_{ic}_current_dose"),
        format!("{ic}_current_dose"),
        format!("r_{ic}_current"),
        format!("{ic}_current"),
    ];
    let extra: Vec<&str> = fallback.iter().map(String::as_str).collect();
    let Some(header) = find_header(sheet, &format!("{ic}_current"), &extra) else {
        return Vec::new();
    };
    let Some(values) = sheet.num.get(header) else {
        return Vec::new();
    };
    let factor = column_scale_factor(header).unwrap_or(1.0) as f32;
    scale_column(values, factor)
}

pub(crate) fn ic3_current(sheet: &Sheet) -> Vec<f32> {
    let mut sum = Vec::new();
    for (concept, part) in [
        ("ic3_current_a", "a"),
        ("ic3_current_b", "b"),
        ("ic3_current_c", "c"),
        ("ic3_current_d", "d"),
    ] {
        let values = if let Some(header) = find_header(sheet, concept, &[]) {
            let factor = column_scale_factor(header).unwrap_or(1.0) as f32;
            sheet
                .num
                .get(header)
                .map(|values| scale_column(values, factor))
                .unwrap_or_default()
        } else {
            scaled_current(sheet, &format!("ic3_{part}"))
        };
        if values.is_empty() {
            continue;
        }
        if sum.is_empty() {
            sum = values;
        } else {
            // Parts shorter than the sum leave their tail a partial sum;
            // a longer part's uncovered rows have no quadrant total.
            sum.resize(sum.len().max(values.len()), f32::NAN);
            for (slot, value) in sum.iter_mut().zip(&values) {
                if value.is_finite() {
                    *slot = if slot.is_finite() {
                        *slot + value
                    } else {
                        *value
                    };
                }
            }
            for slot in &mut sum[values.len()..] {
                *slot = f32::NAN;
            }
        }
    }
    if sum.is_empty() {
        scaled_current(sheet, "ic3")
    } else {
        sum
    }
}

fn find_header<'a>(sheet: &'a Sheet, concept: &str, extra: &[&str]) -> Option<&'a str> {
    if let Some(name) = header_named(sheet, concept) {
        return Some(name);
    }
    for candidate in scan_kit_core::concept_column_candidates(concept, None) {
        if let Some(name) = header_named(sheet, &candidate) {
            return Some(name);
        }
    }
    extra.iter().find_map(|name| header_named(sheet, name))
}

fn header_named<'a>(sheet: &'a Sheet, requested: &str) -> Option<&'a str> {
    if let Some((name, _)) = sheet.num.get_key_value(requested) {
        return Some(name);
    }
    let want = scan_kit_core::normalize_column_name(requested);
    sheet
        .num
        .keys()
        .find(|name| scan_kit_core::normalize_column_name(name) == want)
        .map(String::as_str)
}

pub(crate) fn column<'a>(sheet: &'a Sheet, concept: &str, extra: &[&str]) -> &'a [f32] {
    find_header(sheet, concept, extra)
        .and_then(|name| sheet.num.get(name))
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn column_any<'a>(sheet: &'a Sheet, names: &[&str]) -> Option<&'a [f32]> {
    names
        .iter()
        .find_map(|name| num_named(sheet, name))
        .and_then(|name| sheet.num.get(name).map(Vec::as_slice))
}

pub(crate) fn same(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * (1.0 + a.abs().max(b.abs()))
}

pub(crate) fn span(values: &[f32]) -> (f32, f32) {
    let Some((lo, hi)) = finite_minmax(values) else {
        return (0.0, 1.0);
    };
    if (hi - lo).abs() < 1e-6 {
        return (lo - 1.0, hi + 1.0);
    }
    let pad = (hi - lo) * 0.05;
    ((lo - pad).max(-f32::MAX), (hi + pad).min(f32::MAX))
}

pub(crate) fn median(values: &[f32]) -> f32 {
    let mut values = values.to_vec();
    median_unstable(&mut values)
}

pub(crate) fn percentile(sorted_or_not: &[f32], q: f64) -> f32 {
    let mut values = sorted_or_not.to_vec();
    percentile_linear(&mut values, q)
}

fn unique_seen(values: &[f32]) -> Vec<f32> {
    // Consecutive-equal collapse only: a per-spot map column repeats the
    // layer's energy, but a re-scanned layer is its own delivery and must
    // keep its slot so layer-N picks the Nth delivered energy.
    let mut out: Vec<f32> = Vec::new();
    for value in values {
        if !value.is_finite() {
            continue;
        }
        if out.last().is_some_and(|have| *have == *value) {
            continue;
        }
        out.push(*value);
    }
    out
}

pub(crate) fn spot_delivery_ms(timestamp: &[f64], layer: &[f32]) -> Vec<f32> {
    let n = timestamp.len().min(layer.len());
    let mut out = vec![f32::NAN; n];
    let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for index in 0..n {
        if timestamp[index].is_finite() && layer[index].is_finite() {
            let rounded = layer[index].round();
            // A value past i64 range saturates the cast — distinct layers
            // would merge into one group.
            if rounded.abs() >= 9e18 {
                continue;
            }
            groups.entry(rounded as i64).or_default().push(index);
        }
    }
    let mut ordered: Vec<Vec<usize>> = groups.into_values().collect();
    for indices in &mut ordered {
        indices.sort_by(|&a, &b| {
            timestamp[a]
                .partial_cmp(&timestamp[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    // "Previous" is the group delivered before, not the previous layer id —
    // a re-scanned layer delivers out of id order.
    ordered.retain(|indices| !indices.is_empty());
    ordered.sort_by(|a, b| {
        timestamp[a[0]]
            .partial_cmp(&timestamp[b[0]])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut previous: Option<f64> = None;
    for indices in ordered {
        let first = timestamp[indices[0]];
        out[indices[0]] = match previous {
            // Interleaved groups can overlap — clamp like overhead_time.
            Some(last) => (first - last).max(0.0) as f32,
            None => first as f32,
        };
        for pair in indices.windows(2) {
            out[pair[1]] = (timestamp[pair[1]] - timestamp[pair[0]]) as f32;
        }
        // Interleaved groups can overlap - the next gap measures from the
        // furthest activity seen, not this group's own end.
        previous = indices
            .last()
            .map(|&last| timestamp[last].max(previous.unwrap_or(f64::MIN)));
    }
    out
}

struct Band {
    device: String,
    min: f64,
    max: f64,
    k: [f64; 4],
}

fn parse_sigma_bands(xml: &str) -> Vec<Band> {
    let mut bands = Vec::new();
    let mut device = String::new();
    let mut rest = xml;
    while let Some(start) = rest.find('<') {
        rest = &rest[start + 1..];
        let tag = rest.split('>').next().unwrap_or("");
        if tag == "device" || tag.starts_with("device ") {
            if let Some(name) = xml_attr(tag, "name") {
                device = name;
            }
        } else if tag.starts_with("beam_sigma_conversions")
            && xml_attr(tag, "in_units")
                .unwrap_or_default()
                .eq_ignore_ascii_case("MEV")
            && xml_attr(tag, "out_units")
                .unwrap_or_default()
                .eq_ignore_ascii_case("mm")
        {
            bands.push(Band {
                device: device.clone(),
                min: xml_attr(tag, "min_energy")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(f64::MIN),
                max: xml_attr(tag, "max_energy")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(f64::MAX),
                k: [
                    xml_attr(tag, "K0")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0),
                    xml_attr(tag, "K1")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0),
                    xml_attr(tag, "K2")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0),
                    xml_attr(tag, "K3")
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.0),
                ],
            });
        }
    }
    bands
}

pub(crate) fn interlock_sigma_mm(xml: &str, device: &str, energy: f64) -> Option<f64> {
    expected_mm(&parse_sigma_bands(xml), device, energy)
}

fn expected_mm(bands: &[Band], device: &str, energy: f64) -> Option<f64> {
    let band = bands
        .iter()
        .find(|band| band.device == device && energy >= band.min && energy <= band.max)?;
    let e = energy;
    let sigma = band.k[0] + band.k[1] * e + band.k[2] * e * e + band.k[3] * e * e * e;
    sigma.is_finite().then_some(sigma)
}

/// Index to resume an attribute scan at after the `=` at `eq`: past the
/// quoted value it introduces, or `eq + 1` when it introduces none. `name=`
/// text inside the quotes is data, not an attribute.
pub(crate) fn quoted_value_end(bytes: &[u8], eq: usize) -> usize {
    let mut i = eq + 1;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i == bytes.len() || (bytes[i] != b'"' && bytes[i] != b'\'') {
        return eq + 1;
    }
    let quote = bytes[i];
    i += 1;
    while i < bytes.len() && bytes[i] != quote {
        i += 1;
    }
    (i + 1).min(bytes.len())
}

fn xml_attr(tag: &str, name: &str) -> Option<String> {
    // Attributes are whitespace-separated — without the boundary "name="
    // matches inside "long_name=", and quoted values are skipped whole so
    // the same text inside one cannot match either.
    let key = format!("{name}=");
    let bytes = tag.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i > 0 && bytes[i - 1].is_ascii_whitespace() && bytes[i..].starts_with(key.as_bytes()) {
            let rest = tag[i + key.len()..].trim_start();
            let quote = rest.chars().next()?;
            if quote != '"' && quote != '\'' {
                return None;
            }
            let body = &rest[1..];
            return Some(body.split(quote).next()?.to_string());
        }
        i = if bytes[i] == b'=' {
            quoted_value_end(bytes, i)
        } else {
            i + 1
        };
    }
    None
}

fn header_base(name: &str) -> &str {
    let base = name.split('.').next().unwrap_or(name);
    // "time_s(min)" must resolve like "time_s" — the keep predicates and
    // Kind classification match base names; the unit belongs to
    // header_unit's own parse. Same rule as normalize_column_name: only a
    // trailing (…) is a suffix.
    match base.strip_suffix(')') {
        Some(text) => text.rsplit_once('(').map(|(head, _)| head).unwrap_or(base),
        None => base,
    }
}

fn timeslice_keep(name: &str) -> bool {
    timeline_column(name) || slice_column(name)
}

fn timeline_column(name: &str) -> bool {
    current_column(name) || signal_column(name)
}

fn current_column(name: &str) -> bool {
    let lower = header_base(name).to_ascii_lowercase();
    lower == "layer_id"
        || lower == "rci_in_trigger"
        || lower == "r_beamok"
        || lower == "beam_on"
        || lower.contains("current")
        || lower.contains("primary_channel")
}

fn signal_column(name: &str) -> bool {
    let lower = header_base(name).to_ascii_lowercase();
    if lower == "layer_id"
        || lower == "rci_in_trigger"
        || lower == "r_beamok"
        || lower == "beam_on"
        || lower == "c_x"
        || lower == "c_y"
        || lower.contains("confidence")
        || lower.contains("peak")
    {
        return true;
    }
    const NAMES: &[&str] = &[
        "amplifier_x_target",
        "amplifier_cmd_x",
        "amplifier_y_target",
        "amplifier_cmd_y",
        "amplifier_x_readback",
        "r_xi",
        "r_xv",
        "amplifier_readback_x",
        "amplifier_y_readback",
        "r_yi",
        "r_yv",
        "amplifier_readback_y",
        "r_tx2_probe_x",
        "field_c_x",
        "r_xb",
        "mag_field_x",
        "field_x",
        "b_field_x",
        "r_tx2_probe_y",
        "field_c_y",
        "r_yb",
        "mag_field_y",
        "field_y",
        "b_field_y",
    ];
    NAMES.contains(&lower.as_str())
}

fn slice_column(name: &str) -> bool {
    let lower = header_base(name).to_ascii_lowercase();
    lower == "layer_id"
        || lower == "spot_no"
        || lower == "rci_in_trigger"
        || lower == "r_beamok"
        || lower == "beam_on"
        || lower.contains("position")
        || lower.contains("sigma")
        || lower.contains("fit_ok")
        || lower.contains("confidence")
        || lower.contains("error_code")
        || matches!(
            lower.as_str(),
            "r_ic1_x"
                | "r_ic1_y"
                | "r_ic2_x"
                | "r_ic2_y"
                | "r_ic1_x_spot"
                | "r_ic1_y_spot"
                | "r_ic2_x_spot"
                | "r_ic2_y_spot"
        )
}

fn family_parse(family: Family) -> (Keep, fn(&str) -> bool) {
    match family {
        Family::Current => (Keep::Current, current_column),
        Family::Signals => (Keep::Signals, timeline_column),
        Family::Geometry => (Keep::Geometry, slice_column),
        Family::All => (Keep::All, timeslice_keep),
    }
}

fn spot_keep(name: &str) -> bool {
    let lower = header_base(name).to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "layer_id"
            | "spot_no"
            | "beam_on"
            | "rci_in_trigger"
            | "r_beamok"
            | "datetime"
            | "timestamp"
            | "time_s"
            | "time_ns"
    ) || lower.contains("dose")
        || lower.contains("point_time")
        || lower.contains("spot_position")
        || lower.contains("spot_raw")
        || lower.contains("spot_sigma")
        || lower.contains("_spot")
        || lower.contains("_position")
        || lower.contains("_sigma")
}

fn parse_paths(listed: &[(i64, PathBuf)], kind: Keep, keep: fn(&str) -> bool) -> Vec<Arc<Sheet>> {
    if listed.is_empty() {
        return Vec::new();
    }
    if listed.len() < 2 {
        let _quiet = QuietTail::suppress();
        return vec![sheet_all(&listed[0].1, kind, keep)];
    }
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .clamp(1, listed.len());
    let chunk = listed.len().div_ceil(workers);
    let mut sheets = Vec::with_capacity(listed.len());
    std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for piece in listed.chunks(chunk) {
            joins.push(scope.spawn(move || {
                let _quiet = QuietTail::suppress();
                piece
                    .iter()
                    .map(|(_, path)| sheet_all(path, kind, keep))
                    .collect::<Vec<_>>()
            }));
        }
        for join in joins {
            sheets.extend(join.join().unwrap());
        }
    });
    sheets
}

// ponytail: a few chunks, not a pool. Tens of timeslice files, not thousands.
fn read_sheets(files: &[Vec<u8>], keep: fn(&str) -> bool) -> Vec<Arc<Sheet>> {
    if files.len() < 2 {
        return files
            .iter()
            .map(|bytes| Arc::new(read_sheet_where(bytes, keep)))
            .collect();
    }
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .clamp(1, files.len());
    let chunk = files.len().div_ceil(workers);
    let mut sheets = Vec::with_capacity(files.len());
    std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for piece in files.chunks(chunk) {
            joins.push(scope.spawn(move || {
                piece
                    .iter()
                    .map(|bytes| Arc::new(read_sheet_where(bytes, keep)))
                    .collect::<Vec<_>>()
            }));
        }
        for join in joins {
            sheets.extend(join.join().unwrap());
        }
    });
    sheets
}

enum Slot {
    Skip,
    Num(Vec<f32>),
    Wide(Vec<f64>),
    Clock(Vec<f64>),
}

enum Num {
    Nan,
    Value(f64),
    Std,
}

pub(crate) fn read_sheet(bytes: &[u8]) -> Sheet {
    read_sheet_where(bytes, |_| true)
}

/// A few megabytes. Smaller files stay on one thread; the bench can move this.
const PARALLEL_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy)]
enum Kind {
    Skip,
    Num,
    Wide,
    Clock,
}

/// Parse a device CSV without a `String` per cell.
///
/// ponytail: the decimal scanner handles the padded fixed-point form these logs
/// use. Scientific notation and non-finite tokens fall back to `str::parse`.
/// `keep` drops columns a caller will not read. Strip columns stay dropped.
/// A large file is split on newlines and parsed in row ranges.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Keep {
    Current,
    Signals,
    Geometry,
    All,
    Spot,
    Map,
}

#[derive(PartialEq, Eq, Hash)]
struct SheetKey {
    path: PathBuf,
    stamp: u128,
    keep: Keep,
}

#[derive(Clone)]
struct Layout {
    names: Vec<Option<String>>,
    kinds: Vec<Kind>,
    block: BTreeMap<String, u32>,
}

struct Tail {
    stamp: u128,
    sheet: Arc<Sheet>,
    rows: usize,
    cursor: usize,
    done: bool,
    /// The header line, including its newline, so a later window can resume.
    header: Vec<u8>,
    layout: Option<Layout>,
    file: Option<std::fs::File>,
    /// Read buffers, moved in. A later family joins them. The first family does not copy.
    pieces: Vec<Arc<Vec<u8>>>,
    joined: Option<Arc<Vec<u8>>>,
    /// Record bytes held back because the chunk ended inside a quoted cell.
    /// Prepended to the next chunk so the record parses whole.
    pending: Vec<u8>,
}

struct FileWindow {
    stamp: u128,
    bytes: Arc<Vec<u8>>,
    rows: usize,
    done: bool,
}

struct ParsedWindow {
    stamp: u128,
    rows: usize,
    sheet: Arc<Sheet>,
}

fn file_sheets() -> &'static Mutex<HashMap<SheetKey, Arc<Sheet>>> {
    static CACHE: OnceLock<Mutex<HashMap<SheetKey, Arc<Sheet>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn tails() -> &'static Mutex<HashMap<(PathBuf, Keep), Arc<Mutex<Tail>>>> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, Keep), Arc<Mutex<Tail>>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

const FILE_SHEET_CAP: usize = 64;
const TAIL_CAP: usize = 256;

fn sheet_key(path: &Path, stamp: u128, keep: Keep) -> SheetKey {
    SheetKey {
        path: path.to_path_buf(),
        stamp,
        keep,
    }
}

fn cached_sheet(key: &SheetKey) -> Option<Arc<Sheet>> {
    file_sheets()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(key)
        .map(Arc::clone)
}

fn store_sheet(key: SheetKey, sheet: &Arc<Sheet>) {
    let mut cache = file_sheets().lock().unwrap_or_else(|err| err.into_inner());
    if cache.len() >= FILE_SHEET_CAP {
        evict_one(&mut cache);
    }
    cache.insert(key, Arc::clone(sheet));
}

/// Session XML/CSV files get the archive member cap — a directory source
/// is not inherently safer than a zip member.
pub(crate) fn capped_text(path: &Path) -> Result<String, String> {
    // Same gate as read_session_file — a symlinked session file must not
    // pull outside content into a parse.
    if !std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file()) {
        return Err(format!("{} is not a plain file", path.display()));
    }
    let mut file = std::fs::File::open(path).map_err(|err| err.to_string())?;
    let bytes = discover::read_capped(
        &mut file,
        &path.to_string_lossy(),
        discover::MAX_MEMBER_BYTES,
    )?;
    String::from_utf8(bytes).map_err(|err| err.to_string())
}

fn read_and_cache(
    path: &Path,
    stamp: u128,
    keep: Keep,
    pred: fn(&str) -> bool,
) -> Option<Arc<Sheet>> {
    let key = sheet_key(path, stamp, keep);
    if let Some(hit) = cached_sheet(&key) {
        return Some(hit);
    }
    let (bytes, fresh) = if let Some(window) = window_of(path, stamp).filter(|window| window.done) {
        (window.bytes, false)
    } else {
        note_disk_read(path);
        match std::fs::File::open(path)
            .map_err(|err| err.to_string())
            .and_then(|mut file| {
                // A directory source gets the archive member cap too.
                discover::read_capped(&mut file, "session file", discover::MAX_MEMBER_BYTES)
            }) {
            Ok(bytes) => (Arc::new(bytes), true),
            Err(_) => return None,
        }
    };
    let sheet = Arc::new(read_sheet_where(&bytes, pred));
    if fresh {
        remember_window(path, stamp, Arc::clone(&bytes), finished_rows(&sheet), true);
    }
    store_sheet(key, &sheet);
    Some(sheet)
}

fn sheet_all(path: &Path, keep: Keep, pred: fn(&str) -> bool) -> Arc<Sheet> {
    let stamp = discover::meta_stamp(path);
    let key = sheet_key(path, stamp, keep);
    if let Some(hit) = cached_sheet(&key) {
        return hit;
    }
    let resume = tails()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&(path.to_path_buf(), keep))
        .is_some_and(|tail| {
            let tail = tail.lock().unwrap_or_else(|err| err.into_inner());
            tail.stamp == stamp && !tail.done && tail.rows > 0
        });
    if resume {
        // This read serves a different grain than the bound take — publishing
        // tail_done here would settle the bound family's tail file early.
        let _quiet = QuietTail::suppress();
        return sheet_rows(path, keep, pred, usize::MAX);
    }
    read_and_cache(path, stamp, keep, pred).unwrap_or_else(|| Arc::new(read_sheet_where(&[], pred)))
}

/// `want` rows already cover this file.
///
/// ponytail: a row shorter than 64 bytes is treated as covered without a
/// sample, then clipped to `want`. Timeslice rows are ~1 KB, so a 4096-row
/// window still does not open a long file. Sample every file if a dense log
/// shows up under that floor.
fn file_fits_window(path: &Path, want: usize) -> bool {
    if want == usize::MAX {
        return true;
    }
    let Ok(len) = std::fs::metadata(path).map(|meta| meta.len()) else {
        return false;
    };
    if len == 0 {
        return true;
    }
    let floor = (want as u64).saturating_add(1).saturating_mul(64);
    if len <= floor {
        return true;
    }
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64 * 1024];
    let Ok(n) = file.read(&mut buf) else {
        return false;
    };
    if n == 0 {
        return true;
    }
    let lines = buf[..n]
        .iter()
        .filter(|byte| **byte == b'\n')
        .count()
        .max(1);
    let per = (n as u64).div_ceil(lines as u64).max(1);
    len.div_ceil(per) <= want as u64 + 1
}

fn empty_tail(stamp: u128) -> Tail {
    Tail {
        stamp,
        sheet: Arc::new(empty_sheet()),
        rows: 0,
        cursor: 0,
        done: false,
        header: Vec::new(),
        layout: None,
        file: None,
        pieces: Vec::new(),
        joined: None,
        pending: Vec::new(),
    }
}

fn tail_bytes(tail: &mut Tail) -> Arc<Vec<u8>> {
    if tail.pieces.len() == 1 {
        return Arc::clone(&tail.pieces[0]);
    }
    if let Some(joined) = &tail.joined {
        return Arc::clone(joined);
    }
    let mut all = Vec::with_capacity(tail.pieces.iter().map(|piece| piece.len()).sum());
    for piece in &tail.pieces {
        all.extend_from_slice(piece);
    }
    let joined = Arc::new(all);
    tail.pieces.clear();
    tail.pieces.push(Arc::clone(&joined));
    tail.joined = Some(Arc::clone(&joined));
    joined
}

fn windows() -> &'static Mutex<HashMap<PathBuf, FileWindow>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, FileWindow>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn parsed_windows() -> &'static Mutex<HashMap<(PathBuf, Keep), ParsedWindow>> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, Keep), ParsedWindow>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

const WINDOW_CAP: usize = 32;

fn remember_window(path: &Path, stamp: u128, bytes: Arc<Vec<u8>>, rows: usize, done: bool) {
    if bytes.is_empty() {
        return;
    }
    let mut cache = windows().lock().unwrap_or_else(|err| err.into_inner());
    let key = path.to_path_buf();
    if cache.len() >= WINDOW_CAP && !cache.contains_key(&key) {
        evict_one(&mut cache);
    }
    cache.insert(
        key,
        FileWindow {
            stamp,
            bytes,
            rows,
            done,
        },
    );
}

/// Bytes already read for this path. The tail lock is not held across the map lock.
fn window_of(path: &Path, stamp: u128) -> Option<FileWindow> {
    {
        let cache = windows().lock().unwrap_or_else(|err| err.into_inner());
        if let Some(hit) = cache.get(path) {
            if hit.stamp == stamp && !hit.bytes.is_empty() {
                return Some(FileWindow {
                    stamp: hit.stamp,
                    bytes: Arc::clone(&hit.bytes),
                    rows: hit.rows,
                    done: hit.done,
                });
            }
        }
    }
    let slots: Vec<Arc<Mutex<Tail>>> = {
        let held = tails().lock().unwrap_or_else(|err| err.into_inner());
        held.iter()
            .filter(|((have, _), _)| have == path)
            .map(|(_, tail)| Arc::clone(tail))
            .collect()
    };
    let mut best: Option<(Arc<Mutex<Tail>>, usize)> = None;
    for slot in slots {
        let tail = slot.lock().unwrap_or_else(|err| err.into_inner());
        if tail.stamp != stamp || tail.rows == 0 || tail.pieces.is_empty() {
            continue;
        }
        let take = best.as_ref().is_none_or(|(_, rows)| tail.rows > *rows);
        if take {
            best = Some((Arc::clone(&slot), tail.rows));
        }
    }
    let (slot, _) = best?;
    let mut tail = slot.lock().unwrap_or_else(|err| err.into_inner());
    if tail.stamp != stamp || tail.pieces.is_empty() {
        return None;
    }
    Some(FileWindow {
        stamp,
        bytes: tail_bytes(&mut tail),
        rows: tail.rows,
        done: tail.done,
    })
}

fn keep_is_open(path: &Path, keep: Keep, stamp: u128) -> bool {
    tails()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&(path.to_path_buf(), keep))
        .is_some_and(|tail| {
            let tail = tail.lock().unwrap_or_else(|err| err.into_inner());
            tail.stamp == stamp && tail.rows > 0
        })
}

fn sheet_from_window(
    path: &Path,
    stamp: u128,
    keep: Keep,
    pred: fn(&str) -> bool,
    want: usize,
) -> Option<Arc<Sheet>> {
    if keep_is_open(path, keep, stamp) {
        return None;
    }
    let window = window_of(path, stamp)?;
    if window.bytes.is_empty() || (!window.done && window.rows < want) {
        return None;
    }
    let key = (path.to_path_buf(), keep);
    if let Some(hit) = parsed_windows()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&key)
    {
        if hit.stamp == stamp && hit.rows == window.rows {
            let have = finished_rows(&hit.sheet);
            if window.done && want >= have {
                set_tail_done(true, path);
            }
            return Some(shared_rows(&hit.sheet, want.min(have), have));
        }
    }
    let sheet = Arc::new(read_sheet_where(&window.bytes, pred));
    let have = finished_rows(&sheet);
    if window.done {
        store_sheet(sheet_key(path, stamp, keep), &sheet);
        if want >= have {
            set_tail_done(true, path);
        }
    } else {
        let mut cache = parsed_windows()
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if cache.len() >= WINDOW_CAP && !cache.contains_key(&key) {
            evict_one(&mut cache);
        }
        cache.insert(
            key,
            ParsedWindow {
                stamp,
                rows: window.rows,
                sheet: Arc::clone(&sheet),
            },
        );
    }
    Some(shared_rows(&sheet, want.min(have), have))
}

/// Index of the `n`th newline, if it is in `bytes`.
fn nth_newline(bytes: &[u8], n: usize) -> Option<usize> {
    if n == 0 {
        return None;
    }
    let mut seen = 0usize;
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let word = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        let xor = word ^ 0x0a0a_0a0a_0a0a_0a0a;
        let mut mask = xor.wrapping_sub(0x0101_0101_0101_0101) & !xor & 0x8080_8080_8080_8080;
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            let index = i + bit / 8;
            if bytes[index] == b'\n' {
                seen += 1;
                if seen == n {
                    return Some(index);
                }
            }
            mask &= mask - 1;
        }
        i += 8;
    }
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            seen += 1;
            if seen == n {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn trim_newlines(file: &mut std::fs::File, mut buf: Vec<u8>, newlines: usize) -> (Vec<u8>, bool) {
    let Some(at) = nth_newline(&buf, newlines) else {
        return (buf, true);
    };
    let cut = at + 1;
    let extra = buf.len() - cut;
    buf.truncate(cut);
    if extra > 0 {
        let _ = file.seek(SeekFrom::Current(-(extra as i64)));
    }
    (buf, false)
}

/// Width used before any row has been seen. A measured width replaces it.
const UNREAD_WIDTH: usize = 1024;

/// Bytes through `newlines` line breaks. The file stays where the window ends.
///
/// One read covers the guess. Bytes past the last newline are seeked back. A
/// short guess keeps reading and is not treated as the end of the file.
fn read_more(file: &mut std::fs::File, newlines: usize, bytes_per_row: usize) -> (Vec<u8>, bool) {
    if newlines == 0 {
        return (Vec::new(), false);
    }
    let pos = file.stream_position().unwrap_or(0);
    let end = file.metadata().map(|meta| meta.len()).unwrap_or(pos);
    let remain = usize::try_from(end.saturating_sub(pos)).unwrap_or(usize::MAX);
    if remain == 0 {
        return (Vec::new(), true);
    }
    let per = bytes_per_row.max(1);
    // The unread guess stays padded. A measured width is the average so far,
    // plus 64 KB for a longer last line.
    let cover = if per == UNREAD_WIDTH {
        newlines.saturating_mul(per.saturating_mul(5) / 4)
    } else {
        newlines.saturating_mul(per).saturating_add(64 * 1024)
    }
    .max(1)
    .min(remain);
    let mut buf = vec![0u8; cover];
    let mut filled = 0usize;
    let mut failed = false;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    buf.truncate(filled);
    if buf.is_empty() {
        return (buf, !failed);
    }
    // A short fill is not the end of the file — a transient short read or a
    // partial fill before an error must fall through and keep reading, or the
    // truncated table gets cached as complete.
    if nth_newline(&buf, newlines).is_some() {
        return trim_newlines(file, buf, newlines);
    }
    let mut tmp = vec![0u8; 8 * 1024 * 1024];
    loop {
        match file.read(&mut tmp) {
            Ok(0) => {
                // EOF ends the file even mid-line: the unterminated tail is
                // the last row, not a fragment. Rewinding it retried forever
                // on a finished file — tail.done never set and the row never
                // emitted. A file still being appended re-reads whole under
                // its new stamp on the next poll.
                return (buf, true);
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => {
                // A mid-line read error must not fold the partial tail in as
                // a row - rewind to the last full line like trim_newlines.
                let cut = buf
                    .iter()
                    .rposition(|byte| *byte == b'\n')
                    .map(|at| at + 1)
                    .unwrap_or(0);
                let extra = buf.len() - cut;
                buf.truncate(cut);
                if extra > 0 {
                    let _ = file.seek(SeekFrom::Current(-(extra as i64)));
                }
                return (buf, false);
            }
            Ok(count) => buf.extend_from_slice(&tmp[..count]),
        }
        if nth_newline(&buf, newlines).is_some() {
            return trim_newlines(file, buf, newlines);
        }
    }
}

/// Read `newlines` and fold them. Past one step, the previous piece is parsed
/// while the next piece is read. The pieces are joined before this returns.
fn pull_window(
    file: &mut std::fs::File,
    tail: &mut Tail,
    newlines: usize,
    per: usize,
    pred: fn(&str) -> bool,
) {
    const STEP: usize = 16_384;
    if newlines <= STEP {
        let (chunk, eof) = read_more(file, newlines, per);
        fold_window(tail, chunk, pred, eof);
        return;
    }
    let (mut chunk, mut eof) = read_more(file, STEP, per);
    let mut left = newlines - STEP;
    while !eof && left > 0 {
        let take = STEP.min(left);
        let next = std::thread::scope(|scope| {
            let job = scope.spawn(|| fold_window(tail, chunk, pred, false));
            let next = read_more(file, take, per);
            job.join().unwrap();
            next
        });
        chunk = next.0;
        eof = next.1;
        left -= take;
    }
    fold_window(tail, chunk, pred, eof);
}

fn sheet_rows(path: &Path, keep: Keep, pred: fn(&str) -> bool, want: usize) -> Arc<Sheet> {
    // An earlier file in this same picture may have hit EOF. Only this file's end counts.
    set_tail_done(false, path);
    let stamp = discover::meta_stamp(path);
    let key = sheet_key(path, stamp, keep);
    if let Some(hit) = cached_sheet(&key) {
        let rows = finished_rows(&hit);
        if want >= rows {
            set_tail_done(true, path);
            return hit;
        }
        return Arc::new(clip_sheet(&hit, want));
    }
    if let Some(hit) = sheet_from_window(path, stamp, keep, pred, want) {
        return hit;
    }
    let resume = tails()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&(path.to_path_buf(), keep))
        .is_some_and(|tail| {
            let tail = tail.lock().unwrap_or_else(|err| err.into_inner());
            tail.stamp == stamp && !tail.done && tail.rows > 0
        });
    // A 128-window picture is wider than one timeslice file. Parse it like a
    // one-shot read instead of pulling it through the row window.
    if !resume && file_fits_window(path, want) {
        let Some(sheet) = read_and_cache(path, stamp, keep, pred) else {
            return Arc::new(read_sheet_where(&[], pred));
        };
        let have = finished_rows(&sheet);
        if want >= have {
            set_tail_done(true, path);
            return sheet;
        }
        return Arc::new(clip_sheet(&sheet, want));
    }
    let map_key = (path.to_path_buf(), keep);
    // The map lock only finds the file. Parsing holds that file's lock, so
    // other sessions read at the same time.
    let slot = {
        let mut held = tails().lock().unwrap_or_else(|err| err.into_inner());
        if !held.contains_key(&map_key) && held.len() >= TAIL_CAP {
            // Only a finished tail is safe to drop — its parsed sheet lives
            // on in file_sheets. Evicting a live one loses the read position.
            if let Some((key, _)) = held
                .iter()
                .find(|(_, tail)| tail.lock().map(|tail| tail.done).unwrap_or(true))
                .map(|(key, tail)| (key.clone(), Arc::clone(tail)))
            {
                held.remove(&key);
            }
        }
        Arc::clone(
            held.entry(map_key)
                .or_insert_with(|| Arc::new(Mutex::new(empty_tail(stamp)))),
        )
    };
    let mut tail = slot.lock().unwrap_or_else(|err| err.into_inner());
    if tail.stamp != stamp {
        *tail = empty_tail(stamp);
    }
    if !tail.done && tail.rows < want {
        if tail.file.is_none() {
            // An open/seek failure leaves the tail undecided: the partial rows
            // stay unfinished and the next call retries.
            if let Ok(mut file) = std::fs::File::open(path) {
                note_disk_read(path);
                let swapped = tail.cursor > 0
                    && tail.pieces.first().is_some_and(|head| {
                        let n = head.len().min(512);
                        let mut probe = vec![0u8; n];
                        file.read_exact(&mut probe)
                            .map(|_| probe != head[..n])
                            .unwrap_or(true)
                    });
                if swapped {
                    *tail = empty_tail(stamp);
                }
                if file.seek(SeekFrom::Start(tail.cursor as u64)).is_ok() {
                    tail.file = Some(file);
                }
            }
        }
        if !tail.done {
            let add = want - tail.rows;
            let newlines = if tail.cursor == 0 { add + 1 } else { add };
            let per = tail
                .cursor
                .checked_div(tail.rows)
                .unwrap_or(UNREAD_WIDTH)
                .clamp(64, 8 * 1024);
            if let Some(mut file) = tail.file.take() {
                pull_window(&mut file, &mut tail, newlines.max(1), per, pred);
                if !tail.done {
                    tail.file = Some(file);
                }
            }
        }
    }
    if tail.done {
        if tail.pieces.len() == 1 {
            remember_window(path, stamp, Arc::clone(&tail.pieces[0]), tail.rows, true);
        }
        set_tail_done(true, path);
        tail.file = None;
        let finished = Arc::clone(&tail.sheet);
        let have = tail.rows;
        drop(tail);
        let mut cache = file_sheets().lock().unwrap_or_else(|err| err.into_inner());
        if cache.len() >= FILE_SHEET_CAP {
            evict_one(&mut cache);
        }
        cache.insert(
            SheetKey {
                path: path.to_path_buf(),
                stamp,
                keep,
            },
            Arc::clone(&finished),
        );
        return shared_rows(&finished, want.min(have), have);
    }
    let shown = tail.rows.min(want);
    shared_rows(&tail.sheet, shown, tail.rows)
}

fn shared_rows(sheet: &Arc<Sheet>, rows: usize, have: usize) -> Arc<Sheet> {
    if rows >= have {
        Arc::clone(sheet)
    } else {
        Arc::new(clip_sheet(sheet, rows))
    }
}

fn finished_rows(sheet: &Sheet) -> usize {
    sheet
        .num
        .values()
        .map(Vec::len)
        .chain(sheet.wide.values().map(Vec::len))
        .max()
        .unwrap_or(0)
}

fn clip_sheet(sheet: &Sheet, rows: usize) -> Sheet {
    Sheet {
        num: sheet
            .num
            .iter()
            .map(|(name, values)| (name.clone(), values.iter().take(rows).copied().collect()))
            .collect(),
        wide: sheet
            .wide
            .iter()
            .map(|(name, values)| (name.clone(), values.iter().take(rows).copied().collect()))
            .collect(),
        block: sheet.block.clone(),
    }
}

fn extend_sheet(dest: &mut Sheet, extra: &Sheet) {
    if dest.block.is_empty() {
        dest.block.clone_from(&extra.block);
    }
    for (name, values) in &extra.num {
        dest.num
            .entry(name.clone())
            .or_default()
            .extend_from_slice(values);
    }
    for (name, values) in &extra.wide {
        dest.wide
            .entry(name.clone())
            .or_default()
            .extend(values.iter().copied());
    }
}

// Returns (header line start, body start) - banner or comment lines before
// the schema are not the header.
fn header_span(bytes: &[u8]) -> (usize, usize) {
    let mut at = 0;
    loop {
        let end = bytes[at..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|index| at + index + 1)
            .unwrap_or(bytes.len());
        let line = &bytes[at..end.min(bytes.len())];
        if let Some(first) = line.iter().find(|byte| !byte.is_ascii_whitespace()) {
            if *first != b'#' || crate::columns::hash_header_line(line) {
                return (at, end);
            }
        }
        if end >= bytes.len() {
            return (end, end);
        }
        at = end;
    }
}

fn fold_window(tail: &mut Tail, chunk: Vec<u8>, pred: fn(&str) -> bool, file_eof: bool) {
    if chunk.is_empty() {
        tail.done = file_eof;
        return;
    }
    tail.joined = None;
    let end = if tail.header.is_empty() {
        // A banner longer than the first window puts the header in a later
        // chunk - keep scanning until the first data line shows.
        let (start, end) = header_span(&chunk);
        tail.header = chunk[start..end].to_vec();
        end
    } else {
        0
    };
    let len = chunk.len();
    tail.pieces.push(Arc::new(chunk));
    adopt_layout(tail, pred);
    let Some(layout) = tail.layout.clone() else {
        tail.cursor += len;
        // No layout yet means no data line has been seen - done only at EOF,
        // not because the first chunk was all banner.
        tail.done = file_eof;
        return;
    };
    let stored = tail.pieces.last().unwrap();
    let body = if end == 0 {
        stored.as_slice()
    } else {
        &stored[end..]
    };
    // A chunk boundary can land inside a quoted cell — its `\n`s are cell
    // text, not record breaks. Hold the unterminated tail for the next
    // chunk instead of publishing it split across two rows.
    let mut held = Vec::new();
    let body: &[u8] = if tail.pending.is_empty() {
        body
    } else {
        held.extend_from_slice(&tail.pending);
        held.extend_from_slice(body);
        tail.pending.clear();
        &held
    };
    let text = String::from_utf8_lossy(body);
    let text = text.as_ref();
    let hold = if file_eof {
        None
    } else {
        unterminated_record_start(text)
    };
    let extra = sheet_from(
        layout.names,
        slots_from_body(&text[..hold.unwrap_or(text.len())], &layout.kinds),
        layout.block,
    );
    if let Some(at) = hold {
        tail.pending.extend_from_slice(&text.as_bytes()[at..]);
    }
    tail.rows += finished_rows(&extra);
    extend_shared(&mut tail.sheet, &extra);
    tail.cursor += len;
    tail.done = file_eof;
}

fn adopt_layout(tail: &mut Tail, pred: fn(&str) -> bool) {
    if tail.layout.is_some() {
        return;
    }
    let header = std::str::from_utf8(&tail.header).unwrap_or("");
    let header = header.trim_end_matches(['\r', '\n']);
    if header.is_empty() {
        return;
    }
    let (names, kinds, block) = header_schema(header, &pred);
    tail.layout = Some(Layout {
        names,
        kinds,
        block,
    });
}

fn extend_shared(dest: &mut Arc<Sheet>, extra: &Sheet) {
    extend_sheet(Arc::make_mut(dest), extra);
}

fn read_sheet_where(bytes: &[u8], keep: impl Fn(&str) -> bool + Sync) -> Sheet {
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => std::borrow::Cow::Borrowed(text),
        Err(_) => String::from_utf8_lossy(bytes),
    };
    // The header is the first non-blank, non-"#" line - a banner before the
    // schema used to read as the schema itself.
    let (header, body) = {
        let mut rest = text.as_ref();
        loop {
            let (line, tail) = rest.split_once('\n').unwrap_or((rest, ""));
            let header = line.trim_end_matches('\r');
            if header.trim().is_empty()
                || (header.trim_start().starts_with('#')
                    && !crate::columns::hash_header_line(header.trim_start().as_bytes()))
            {
                if tail.is_empty() {
                    return empty_sheet();
                }
                rest = tail;
            } else {
                break (header, tail);
            }
        }
    };
    let (names, kinds, block) = header_schema(header, &keep);
    sheet_from(names, slots_from_body(body, &kinds), block)
}

fn slots_from_body(body: &str, kinds: &[Kind]) -> Vec<Slot> {
    let parts = body_parts(body);
    if parts.len() < 2 {
        let mut slots = fresh_slots(kinds);
        fill_rows(body, &mut slots);
        return slots;
    }
    let mut slots = Vec::new();
    std::thread::scope(|scope| {
        let mut joins = Vec::new();
        for part in parts {
            joins.push(scope.spawn(move || {
                let mut slots = fresh_slots(kinds);
                fill_rows(part, &mut slots);
                slots
            }));
        }
        for join in joins {
            let part = join.join().unwrap();
            if slots.is_empty() {
                slots = part;
            } else {
                append_slots(&mut slots, part);
            }
        }
    });
    slots
}

fn header_schema(
    header: &str,
    keep: &impl Fn(&str) -> bool,
) -> (Vec<Option<String>>, Vec<Kind>, BTreeMap<String, u32>) {
    let mut used = HashMap::<String, ()>::new();
    let mut names = Vec::new();
    let mut kinds = Vec::new();
    let mut block_of = BTreeMap::new();
    let mut block = 0u32;
    let mut spots = 0u32;
    let mut cursor = 0usize;
    while let Some((start, end, next)) = next_cell(header, cursor) {
        let name = cell_owned(header, start, end);
        let base = header_base(&name);
        if base.eq_ignore_ascii_case("spot_no") {
            if spots > 0 {
                block += 1;
            }
            spots += 1;
        }
        // ponytail: strip columns are not a binned metric. Stop skipping them if one is.
        if name.is_empty() || base.to_ascii_lowercase().contains("strip") || !keep(&name) {
            names.push(None);
            kinds.push(Kind::Skip);
        } else {
            let key = unique_header(&name, &mut used);
            let lower = base.to_ascii_lowercase();
            let kind = if lower == "datetime" {
                Kind::Clock
            } else if matches!(lower.as_str(), "timestamp" | "time_s" | "time_ns") {
                Kind::Wide
            } else {
                Kind::Num
            };
            block_of.insert(key.clone(), block);
            names.push(Some(key));
            kinds.push(kind);
        }
        if next <= cursor {
            break;
        }
        cursor = next;
    }
    (names, kinds, block_of)
}

fn fresh_slots(kinds: &[Kind]) -> Vec<Slot> {
    kinds
        .iter()
        .map(|kind| match kind {
            Kind::Skip => Slot::Skip,
            Kind::Num => Slot::Num(Vec::new()),
            Kind::Wide => Slot::Wide(Vec::new()),
            Kind::Clock => Slot::Clock(Vec::new()),
        })
        .collect()
}

fn body_parts(body: &str) -> Vec<&str> {
    let workers = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
        .clamp(2, 8);
    if body.len() < PARALLEL_BYTES {
        return vec![body];
    }
    let bytes = body.as_bytes();
    let mut starts = vec![0usize];
    let step = body.len() / workers;
    if body.contains('"') {
        // A `\n` inside a quoted cell is cell text — splitting there opens
        // the next part mid-record. Land each start on a record boundary.
        let mut pos = 0usize;
        let mut index = 1usize;
        while index < workers && pos < bytes.len() {
            if pos >= index * step {
                if pos > *starts.last().unwrap_or(&0) {
                    starts.push(pos);
                }
                index += 1;
            }
            pos = scan_record(bytes, pos).0;
        }
    } else {
        for index in 1..workers {
            let mut at = index * step;
            while at < bytes.len() && bytes[at] != b'\n' {
                at += 1;
            }
            if at < bytes.len() {
                at += 1;
            }
            if at > *starts.last().unwrap_or(&0) && at < bytes.len() {
                starts.push(at);
            }
        }
    }
    let mut parts = Vec::new();
    for pair in starts.windows(2) {
        parts.push(&body[pair[0]..pair[1]]);
    }
    parts.push(&body[*starts.last().unwrap_or(&0)..]);
    parts
}

fn fill_rows(body: &str, slots: &mut [Slot]) {
    if slots
        .iter()
        .all(|slot| matches!(slot, Slot::Skip | Slot::Num(_)))
        && fill_plain(body.as_bytes(), slots)
    {
        return;
    }
    fill_rows_general(body, slots);
}

/// Unquoted numeric rows. Returns false when a quote means the general parser
/// has to see the whole body. `slots` is cleared on that failure.
fn fill_plain(bytes: &[u8], slots: &mut [Slot]) -> bool {
    // Any quote sends the body to the record-aware parser: one in a surplus
    // column sits past `slots.len()`, where the per-line cell scan never
    // looks, and its embedded `\n` would split into phantom rows.
    if bytes.contains(&b'"') {
        return false;
    }
    let mut seen = vec![0u32; slots.len()];
    let mut row = 1u32;
    let mut i = 0usize;
    while i < bytes.len() {
        let end = bytes[i..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|at| i + at)
            .unwrap_or(bytes.len());
        let line = &bytes[i..end];
        i = if end < bytes.len() { end + 1 } else { end };
        if line.iter().all(|byte| byte.is_ascii_whitespace()) {
            continue;
        }
        let mut cursor = 0usize;
        let mut index = 0usize;
        while index < slots.len() {
            let Some((cell, next)) = take_plain(line, cursor) else {
                break;
            };
            match &mut slots[index] {
                Slot::Skip => {}
                Slot::Num(values) => values.push(f32_bytes(cell)),
                Slot::Wide(_) | Slot::Clock(_) => {
                    clear_slots(slots);
                    return false;
                }
            }
            seen[index] = row;
            index += 1;
            if next <= cursor {
                break;
            }
            cursor = next;
        }
        close_row(slots, &mut seen, &mut row);
    }
    true
}

fn take_plain(line: &[u8], start: usize) -> Option<(&[u8], usize)> {
    if start > line.len() {
        return None;
    }
    if start == line.len() {
        if start > 0 && line[start - 1] == b',' {
            return Some((&line[start..start], start + 1));
        }
        return None;
    }
    let mut i = start;
    while i < line.len() && line[i] != b',' {
        i += 1;
    }
    let next = if i < line.len() { i + 1 } else { i };
    Some((&line[start..i], next))
}

fn clear_slots(slots: &mut [Slot]) {
    for slot in slots {
        match slot {
            Slot::Skip => {}
            Slot::Num(values) => values.clear(),
            Slot::Wide(values) | Slot::Clock(values) => values.clear(),
        }
    }
}

/// End (just past the `\n`) of the CSV record starting at `start`, and
/// whether the input ended inside an unclosed quote. Quote rules match
/// `next_cell`: `"` opens a cell only at a cell start, `""` inside quotes is
/// an escaped quote, and a `\n` inside quotes is cell text, not a record
/// break.
fn scan_record(bytes: &[u8], start: usize) -> (usize, bool) {
    let mut i = start;
    // `cell` is a cell start, where `"` opens a quoted cell; `junk` is past
    // a closing quote, skipped to the next `,` the way next_cell does.
    let mut cell = true;
    let mut quoted = false;
    let mut junk = false;
    while i < bytes.len() {
        let byte = bytes[i];
        if quoted {
            if byte == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                quoted = false;
                junk = true;
            }
            i += 1;
            continue;
        }
        if byte == b'\n' {
            return (i + 1, false);
        }
        if junk {
            if byte == b',' {
                junk = false;
                cell = true;
            }
            i += 1;
            continue;
        }
        if cell {
            cell = false;
            if byte == b'"' {
                quoted = true;
                i += 1;
                continue;
            }
        }
        if byte == b',' {
            cell = true;
        }
        i += 1;
    }
    (bytes.len(), quoted)
}

/// One CSV record per item — the physical lines `str::lines` yields, except
/// a `\n` inside an unclosed quote joins the record instead of ending it.
/// The record's line ending is not included.
fn records(body: &str) -> impl Iterator<Item = &str> + '_ {
    let mut rest = body;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let bytes = rest.as_bytes();
        // `"` is the only byte that can keep a record open past its line
        // break — a line without one ends at its `\n`.
        let line_end = rest.find('\n').map(|at| at + 1).unwrap_or(rest.len());
        let end = if rest[..line_end].contains('"') {
            scan_record(bytes, 0).0
        } else {
            line_end
        };
        let mut content_end = end;
        if content_end > 0 && bytes[content_end - 1] == b'\n' {
            content_end -= 1;
        }
        if content_end > 0 && bytes[content_end - 1] == b'\r' {
            content_end -= 1;
        }
        let record = &rest[..content_end];
        rest = &rest[end..];
        Some(record)
    })
}

/// Where the last record starts when `body` ends inside an unclosed quote —
/// the bytes a streaming reader holds for the next chunk. `None` when the
/// body ends on a record boundary.
fn unterminated_record_start(body: &str) -> Option<usize> {
    if !body.contains('"') {
        return None;
    }
    let bytes = body.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let (end, open) = scan_record(bytes, pos);
        if open {
            return Some(pos);
        }
        pos = end;
    }
    None
}

fn fill_rows_general(body: &str, slots: &mut [Slot]) {
    let mut seen = vec![0u32; slots.len()];
    let mut row = 1u32;
    for record in records(body) {
        if record.trim().is_empty() {
            continue;
        }
        let mut cursor = 0usize;
        let mut index = 0usize;
        while index < slots.len() {
            let Some((start, end, next)) = next_cell(record, cursor) else {
                break;
            };
            push_cell(&mut slots[index], record, start, end);
            seen[index] = row;
            index += 1;
            if next <= cursor {
                break;
            }
            cursor = next;
        }
        close_row(slots, &mut seen, &mut row);
    }
}

fn close_row(slots: &mut [Slot], seen: &mut [u32], row: &mut u32) {
    for (index, slot) in slots.iter_mut().enumerate() {
        if seen[index] != *row {
            push_nan(slot);
        }
    }
    *row = row.wrapping_add(1);
    if *row == 0 {
        *row = 1;
        seen.fill(0);
    }
}

fn append_slots(base: &mut [Slot], extra: Vec<Slot>) {
    for (slot, more) in base.iter_mut().zip(extra) {
        match (slot, more) {
            (Slot::Num(values), Slot::Num(more)) => values.extend(more),
            (Slot::Wide(values), Slot::Wide(more) | Slot::Clock(more)) => values.extend(more),
            (Slot::Clock(values), Slot::Clock(more) | Slot::Wide(more)) => values.extend(more),
            _ => {}
        }
    }
}

fn sheet_from(names: Vec<Option<String>>, slots: Vec<Slot>, block: BTreeMap<String, u32>) -> Sheet {
    let mut num = BTreeMap::new();
    let mut wide = BTreeMap::new();
    for (name, slot) in names.into_iter().zip(slots) {
        let Some(name) = name else {
            continue;
        };
        match slot {
            Slot::Skip => {}
            Slot::Num(values) => {
                num.insert(name, values);
            }
            Slot::Wide(values) | Slot::Clock(values) => {
                wide.insert(name, values);
            }
        }
    }
    Sheet { num, wide, block }
}

fn unique_header(name: &str, used: &mut HashMap<String, ()>) -> String {
    if !used.contains_key(name) {
        used.insert(name.to_string(), ());
        return name.to_string();
    }
    let mut n = 1;
    loop {
        let candidate = format!("{name}.{n}");
        if !used.contains_key(&candidate) {
            used.insert(candidate.clone(), ());
            return candidate;
        }
        n += 1;
    }
}

fn next_cell(line: &str, start: usize) -> Option<(usize, usize, usize)> {
    let bytes = line.as_bytes();
    if start > bytes.len() {
        return None;
    }
    if start == bytes.len() {
        if start > 0 && bytes[start - 1] == b',' {
            return Some((start, start, start + 1));
        }
        return None;
    }
    if bytes[start] == b'"' {
        let mut i = start + 1;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                i += 1;
                break;
            }
            i += 1;
        }
        let end = i;
        // Junk between the closing quote and the delimiter is garbage inside
        // this cell - swallowing it keeps the row aligned; starting a new
        // cell here shifts every later column right.
        while i < bytes.len() && bytes[i] != b',' {
            i += 1;
        }
        let next = if i < bytes.len() { i + 1 } else { i };
        return Some((start, end, next));
    }
    let mut i = start;
    while i < bytes.len() && bytes[i] != b',' {
        i += 1;
    }
    let next = if i < bytes.len() { i + 1 } else { i };
    Some((start, i, next))
}

fn cell_owned(line: &str, start: usize, end: usize) -> String {
    let cell = &line[start..end];
    // Only headers reach this reader — match clean_header's BOM/trim so an
    // Excel-saved CSV still lands its first column.
    let owned = if cell.as_bytes().first() == Some(&b'"') {
        strip_quotes(cell)
    } else {
        cell.to_string()
    };
    owned.trim_start_matches('\u{feff}').trim().to_owned()
}

/// Drop the surrounding quotes and keep a doubled quote as one quote.
/// `replace('"', "")` deleted the quotes a name is allowed to contain.
fn strip_quotes(cell: &str) -> String {
    let mut chars = cell.chars();
    if chars.next() != Some('"') {
        return cell.to_string();
    }
    let mut out = String::with_capacity(cell.len().saturating_sub(2));
    while let Some(ch) = chars.next() {
        if ch == '"' {
            if chars.as_str().starts_with('"') {
                chars.next();
                out.push('"');
                continue;
            }
            break;
        }
        out.push(ch);
    }
    out
}

fn push_cell(slot: &mut Slot, line: &str, start: usize, end: usize) {
    match slot {
        Slot::Skip => {}
        Slot::Num(values) => values.push(cell_f32(line, start, end)),
        Slot::Wide(values) => values.push(cell_f64(line, start, end)),
        Slot::Clock(values) => values.push(cell_datetime(line, start, end)),
    }
}

fn push_nan(slot: &mut Slot) {
    match slot {
        Slot::Skip => {}
        Slot::Num(values) => values.push(f32::NAN),
        Slot::Wide(values) | Slot::Clock(values) => values.push(f64::NAN),
    }
}

fn cell_f32(line: &str, start: usize, end: usize) -> f32 {
    let cell = &line[start..end];
    if cell.as_bytes().first() == Some(&b'"') {
        let mut buf = [0u8; 64];
        if let Some(raw) = unquote_stack(cell, &mut buf) {
            return f32_bytes(raw);
        }
        return f32_bytes(strip_quotes(cell).as_bytes());
    }
    f32_bytes(cell.as_bytes())
}

/// Copy a short quoted cell into `buf` without allocating.
/// A cell longer than the buffer returns `None`.
fn unquote_stack<'a>(cell: &str, buf: &'a mut [u8; 64]) -> Option<&'a [u8]> {
    let bytes = cell.as_bytes();
    let mut n = 0usize;
    let mut i = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                if n == buf.len() {
                    return None;
                }
                buf[n] = b'"';
                n += 1;
                i += 2;
                continue;
            }
            break;
        }
        if n == buf.len() {
            return None;
        }
        buf[n] = bytes[i];
        n += 1;
        i += 1;
    }
    Some(&buf[..n])
}

/// Fallback for cells the fast scanner declined: scientific notation and the
/// `true`/`false` flags the devices write.
fn std_num(text: &str) -> Option<f64> {
    let text = text.trim();
    match text {
        "true" | "True" | "TRUE" => Some(1.0),
        "false" | "False" | "FALSE" => Some(0.0),
        _ => text.parse::<f64>().ok().filter(|v| v.is_finite()),
    }
}

fn f32_bytes(bytes: &[u8]) -> f32 {
    match parse_decimal(bytes) {
        Num::Nan => f32::NAN,
        Num::Value(value) => value as f32,
        Num::Std => std::str::from_utf8(bytes)
            .ok()
            .and_then(std_num)
            .map(|value| value as f32)
            .unwrap_or(f32::NAN),
    }
}

fn cell_f64(line: &str, start: usize, end: usize) -> f64 {
    let cell = &line[start..end];
    if cell.as_bytes().first() == Some(&b'"') {
        let mut buf = [0u8; 64];
        if let Some(raw) = unquote_stack(cell, &mut buf) {
            return f64_bytes(raw);
        }
        return f64_bytes(strip_quotes(cell).as_bytes());
    }
    f64_bytes(cell.as_bytes())
}

fn f64_bytes(bytes: &[u8]) -> f64 {
    match parse_decimal(bytes) {
        Num::Nan => f64::NAN,
        Num::Value(value) => value,
        Num::Std => std::str::from_utf8(bytes)
            .ok()
            .and_then(std_num)
            .unwrap_or(f64::NAN),
    }
}

fn cell_datetime(line: &str, start: usize, end: usize) -> f64 {
    let cell = &line[start..end];
    if cell.as_bytes().first() == Some(&b'"') {
        let mut buf = [0u8; 64];
        if let Some(raw) = unquote_stack(cell, &mut buf) {
            let text = std::str::from_utf8(raw).unwrap_or("");
            return parse_datetime(text).unwrap_or(f64::NAN);
        }
        return parse_datetime(&strip_quotes(cell)).unwrap_or(f64::NAN);
    }
    parse_datetime(cell).unwrap_or(f64::NAN)
}

fn parse_decimal(bytes: &[u8]) -> Num {
    let n = bytes.len();
    let mut i = 0;
    while i < n && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= n {
        return Num::Nan;
    }
    if bytes[i] != b'+' && bytes[i] != b'-' && bytes[i] != b'.' && !bytes[i].is_ascii_digit() {
        return Num::Std;
    }
    let neg = if bytes[i] == b'+' || bytes[i] == b'-' {
        let minus = bytes[i] == b'-';
        i += 1;
        minus
    } else {
        false
    };
    let mut value = 0u64;
    let mut saw = false;
    while i < n && bytes[i].is_ascii_digit() {
        let digit = u64::from(bytes[i] - b'0');
        if value > (u64::MAX - digit) / 10 {
            return Num::Std;
        }
        value = value * 10 + digit;
        saw = true;
        i += 1;
    }
    let mut scale = 1u64;
    if i < n && bytes[i] == b'.' {
        i += 1;
        while i < n && bytes[i].is_ascii_digit() {
            let digit = u64::from(bytes[i] - b'0');
            if scale > u64::MAX / 10 || value > (u64::MAX - digit) / 10 {
                return Num::Std;
            }
            value = value * 10 + digit;
            scale *= 10;
            saw = true;
            i += 1;
        }
    }
    if !saw {
        return Num::Nan;
    }
    if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
        return Num::Std;
    }
    while i < n && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i != n {
        return Num::Std;
    }
    let mut out = value as f64 / scale as f64;
    if neg {
        out = -out;
    }
    Num::Value(out)
}

pub(crate) fn parse_datetime(text: &str) -> Option<f64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let (date, time) = text.split_once(['T', ' ']).unwrap_or((text, "00:00:00"));
    // A tz suffix ("Z", "+02:00", "-05:00") reads as naive local — without
    // the strip it corrupts the seconds field to 0.
    let time = time
        .split(['Z', 'z', '+', '-'])
        .next()
        .unwrap_or(time)
        .trim();
    let mut date_parts = date.split('-');
    let year: i32 = date_parts.next()?.parse().ok()?;
    let month: u32 = date_parts.next()?.parse().ok()?;
    let day: u32 = date_parts.next()?.parse().ok()?;
    // A garbage time field must read as NaN like a garbage date does —
    // "30 UTC" silently parsing as 0 drops the seconds.
    let mut clock = time.split(':');
    let hour: u32 = clock.next().unwrap_or("0").parse().ok()?;
    let minute: u32 = clock.next().unwrap_or("0").parse().ok()?;
    let second: f64 = clock.next().unwrap_or("0").parse().ok()?;
    if hour >= 24 || minute >= 60 || !(0.0..62.0).contains(&second) {
        return None;
    }
    let days = days_from_civil(year, month, day)?;
    Some(days as f64 * 86400.0 + f64::from(hour) * 3600.0 + f64::from(minute) * 60.0 + second)
}

pub(crate) fn days_from_civil(mut year: i32, month: u32, day: u32) -> Option<i64> {
    // A |year| beyond a million is garbage input — reject it before the
    // arithmetic, which overflows near i32::MIN.
    if !(-1_000_000..=1_000_000).contains(&year)
        || !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
    {
        return None;
    }
    if month <= 2 {
        year -= 1;
    }
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = (year - era * 400) as u32;
    let month_prime = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * month_prime + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(i64::from(era) * 146097 + i64::from(doe) - 719468)
}

fn days_in_month(year: i32, month: u32) -> u32 {
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    match month {
        2 => 28 + u32::from(leap),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unterminated_final_row_is_emitted_at_eof() {
        // A finished file's last line has no newline — it is still a row.
        // Rewinding it retried forever: tail.done never set and the row
        // never emitted.
        let dir = std::env::temp_dir().join(format!("sk_tail_eof_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("live.csv");
        std::fs::write(&path, "a,b\n1,2\n3,45").unwrap();
        let mut file = std::fs::File::open(&path).unwrap();
        let (buf, eof) = read_more(&mut file, 10, 64);
        assert!(eof, "EOF is final even without a trailing newline");
        assert_eq!(buf, b"a,b\n1,2\n3,45");
        // A file still being written re-reads whole under its new stamp —
        // the next poll sees the completed row.
        use std::io::Write as _;
        let mut out = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        out.write_all(b"6\n").unwrap();
        drop(out);
        let mut file = std::fs::File::open(&path).unwrap();
        let (buf, eof) = read_more(&mut file, 10, 64);
        assert!(eof);
        assert_eq!(buf, b"a,b\n1,2\n3,456\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn banner_lines_before_the_schema_are_not_the_header() {
        // Files that open with a comment banner used to read the banner as
        // the column schema and lose every real column.
        let sheet = read_sheet(
            b"# recorded on site A

name,x
a,1
b,2
",
        );
        assert_eq!(sheet.num.get("x"), Some(&vec![1.0, 2.0]));
    }

    #[test]
    fn a_minus_one_millimetre_position_survives_the_row_mask() {
        // The -1/-10000 sentinels belong to channel readings — a real plan
        // coordinate of -1.0 mm must not drop the row.
        let positions = [-1.0f32, -10000.0, 3.5, 0.0];
        let channel = [-1.0f32, 5.0, 6.0, -10000.0];
        let finite = keep_mask_finite(&[&positions[..]], 4);
        assert_eq!(finite, [true, true, true, true]);
        let sentinel = keep_mask(&[&channel[..]], 4);
        assert_eq!(sentinel, [false, true, true, false]);
    }

    /// `bind_slice` is one slot per thread. The tests that use it take turns.
    fn slice_gate() -> &'static Mutex<()> {
        static GATE: OnceLock<Mutex<()>> = OnceLock::new();
        GATE.get_or_init(|| Mutex::new(()))
    }

    #[test]
    fn an_extreme_year_is_rejected_before_the_civil_math() {
        // i32::MIN overflows `year -= 1` — a garbage year must read as no
        // date, not a panic (debug) or a wrapped day count (release).
        assert_eq!(days_from_civil(i32::MIN, 1, 1), None);
        assert_eq!(days_from_civil(-2_000_000_000, 6, 15), None);
    }

    #[test]
    fn column_any_normalizes_headers_like_num_col() {
        // A "(unit)"-suffixed gate header exact-missed while the geometry
        // table's num_col found it — every sample then reported beam-on.
        let mut num = BTreeMap::new();
        num.insert("rci_in_trigger(ch)".to_owned(), vec![0.0, 1.0]);
        let sheet = Sheet {
            num,
            ..empty_sheet()
        };
        assert!(column_any(&sheet, &["rci_in_trigger"]).is_some());
    }

    #[test]
    fn header_named_and_num_named_agree_on_the_first_match() {
        // Two stored headers can normalize identically — last-wins here
        // and first-wins in num_named resolved to different columns.
        let mut num = BTreeMap::new();
        num.insert("r_ic1_x (ch)".to_owned(), vec![1.0]);
        num.insert("r_ic1_x(ch)".to_owned(), vec![2.0]);
        let sheet = Sheet {
            num,
            ..empty_sheet()
        };
        assert_eq!(
            header_named(&sheet, "r_ic1_x"),
            num_named(&sheet, "r_ic1_x")
        );
    }

    // [req:SK-SFTW-021]
    #[test]
    fn extend_columns_keeps_delta_only_columns_without_an_energy_frame() {
        // merged_timeslice frames carry no "energy" column — the pad gate
        // keyed on it, so a column first seen in the growth delta was
        // dropped where a full rebuild keeps it.
        let mut base = BTreeMap::new();
        base.insert("ic1".to_owned(), vec![1.0, 2.0]);
        let mut extra = BTreeMap::new();
        extra.insert("ic1".to_owned(), vec![3.0]);
        extra.insert("ic2".to_owned(), vec![4.0]);
        extend_columns(&mut base, extra);
        assert_eq!(base["ic1"], vec![1.0, 2.0, 3.0]);
        let ic2 = &base["ic2"];
        assert!(
            ic2[0].is_nan() && ic2[1].is_nan() && ic2[2] == 4.0,
            "{ic2:?}"
        );
    }

    #[test]
    fn xml_attr_needs_a_word_boundary() {
        // "name=" bare-matched inside "long_name=" — the chamber key then
        // never equalled a queried device and every sigma band went NaN.
        let tag = "device long_name=\"IC One\" name=\"IC_1_X\"";
        assert_eq!(xml_attr(tag, "name").as_deref(), Some("IC_1_X"));
        let tag = "beam_sigma_conversions SIGMA_K0=\"9\" K0=\"1\"";
        assert_eq!(xml_attr(tag, "K0").as_deref(), Some("1"));
    }

    #[test]
    fn xml_attr_ignores_a_key_inside_a_quoted_value() {
        // note="see K0='9'" used to answer K0=9 — the sigma polynomial then
        // ran on a comment's digits instead of the real coefficient, and a
        // name= decoy renamed the device every band lookup missed.
        let tag = "device note=\"see name='decoy'\" name=\"IC_1_X\"";
        assert_eq!(xml_attr(tag, "name").as_deref(), Some("IC_1_X"));
        let xml = "<device name=\"IC_1_X\"/>\
                   <beam_sigma_conversions in_units=\"MEV\" out_units=\"mm\" \
                   note=\"see K0='9' units\" min_energy=\"0\" max_energy=\"300\" \
                   K0=\"2\" K1=\"0\" K2=\"0\" K3=\"0\"/>";
        assert_eq!(interlock_sigma_mm(xml, "IC_1_X", 100.0), Some(2.0));
    }

    #[test]
    fn interleaved_layers_do_not_report_negative_delivery() {
        // Groups order by first stamp; an overlapping group's handoff
        // gap used to go negative — a delivery time can't.
        let got = spot_delivery_ms(&[1000.0, 1500.0, 2000.0], &[1.0, 2.0, 1.0]);
        assert_eq!(got, vec![1000.0, 0.0, 1000.0]);
    }

    #[test]
    fn civil_1970_is_unix_zero() {
        assert_eq!(days_from_civil(1970, 1, 1), Some(0));
    }

    #[test]
    fn impossible_calendar_days_do_not_parse() {
        assert_eq!(days_from_civil(2023, 2, 29), None);
        assert_eq!(days_from_civil(1900, 2, 29), None);
        assert_eq!(days_from_civil(2023, 4, 31), None);
        assert_eq!(days_from_civil(2023, 11, 31), None);
        assert!(days_from_civil(2024, 2, 29).is_some());
        assert!(days_from_civil(2000, 2, 29).is_some());
    }

    #[test]
    fn an_epoch_sentinel_does_not_poison_elapsed_seconds() {
        // An unset RTC writes epoch 0 — a missing stamp, not the origin.
        let elapsed = elapsed_seconds(&[0.0, 1_700_000_000.0, 1_700_000_001.5]).unwrap();
        assert!(elapsed[0].is_nan());
        assert_eq!(elapsed[1], 0.0);
        assert!((elapsed[2] - 1.5).abs() < 1e-3);
        assert!(parse_datetime("1970-01-01 00:00:00").unwrap().abs() < 1e-6);
    }

    #[test]
    fn a_garbage_clock_reads_as_no_datetime() {
        // Out-of-range clock fields must fail like a garbage date does —
        // "25:99:99" is not a timestamp 26 hours late.
        assert!(parse_datetime("2024-01-01 25:99:99").is_none());
        assert!(parse_datetime("2024-01-01 10:61:00").is_none());
        assert!(parse_datetime("2024-01-01 10:00:99").is_none());
        assert!(parse_datetime("2024-01-01 23:59:59").is_some());
    }

    #[test]
    fn a_tz_suffixed_datetime_keeps_its_seconds() {
        // Without the strip the suffix corrupts the seconds field to 0.
        let naive = parse_datetime("2024-03-01 10:20:30").unwrap();
        assert_eq!(parse_datetime("2024-03-01T10:20:30Z").unwrap(), naive);
        assert_eq!(parse_datetime("2024-03-01T10:20:30+02:00").unwrap(), naive);
        assert_eq!(parse_datetime("2024-03-01T10:20:30-05:00").unwrap(), naive);
        let expect = days_from_civil(2024, 3, 1).unwrap() as f64 * 86400.0
            + 10.0 * 3600.0
            + 20.0 * 60.0
            + 30.0;
        assert!((naive - expect).abs() < 1e-6);
    }

    #[test]
    fn a_bom_header_still_names_its_first_column() {
        let (names, _, _) = header_schema("\u{feff}spot_no,energy\n", &|_| true);
        assert_eq!(names[0].as_deref(), Some("spot_no"));
        let (names, _, _) = header_schema(" spot_no ,energy\n", &|_| true);
        assert_eq!(names[0].as_deref(), Some("spot_no"));
    }
    #[test]
    fn first_spot_in_a_layer_keeps_its_timestamp() {
        let ms = spot_delivery_ms(&[1000.0, 1004.0, 1010.0], &[1.0, 1.0, 1.0]);
        assert_eq!(ms, vec![1000.0, 4.0, 6.0]);
    }
    #[test]
    fn a_replayed_layer_is_delivery_ordered_not_id_ordered() {
        // Layer 2 was delivered before layer 1 (a re-scan) — "previous" is the
        // group delivered before, so both spots keep a sane clock. Id order
        // would give layer 2 a negative elapsed time.
        let ms = spot_delivery_ms(&[2000.0, 1000.0], &[1.0, 2.0]);
        assert_eq!(ms, vec![1000.0, 1000.0]);
    }
    #[test]
    fn g3_strips_convert_at_the_two_mm_pitch() {
        // G3 channels are 1-indexed: 64.5 is iso, edges read ±127 mm — the old
        // ±128 G2-style map read a full millimetre long at the edge.
        assert_eq!(g3_mm(&[64.5], false), vec![0.0]);
        assert_eq!(g3_mm(&[1.0, 128.0], false), vec![-127.0, 127.0]);
        assert_eq!(g3_mm(&[1.0, 128.0], true), vec![127.0, -127.0]);
        assert_eq!(g3_strip_mm(1.0, 1), 127.0); // ic1_y runs reversed
        assert_eq!(g3_strip_mm(1.0, 0), -127.0);
        // Channels are 1-indexed — a stuck 0 or a garbage 200 is a missing
        // reading, not a position past the physical edge.
        assert!(g3_mm(&[0.0, 200.0], false).iter().all(|v| v.is_nan()));
        assert!(g3_strip_mm(0.0, 0).is_nan());
    }
    #[test]
    fn a_negative_one_millimetre_spot_is_real() {
        // Millimetre spot positions are not raw device readings — -1 mm is a
        // spot, not the "no reading" sentinel.
        let mut sheet = empty_sheet();
        sheet
            .num
            .insert("ic1_x_spot_position".to_owned(), vec![-1.0, 2.0, f32::NAN]);
        let (mask, finite, mm) = spot_positions(&sheet, false, 3, None, &[None, None, None, None]);
        assert!(mask.is_empty());
        assert_eq!(finite.len(), 1);
        let Some(Measured::Same(values)) = mm[0] else {
            panic!("expected measured millimetres");
        };
        assert_eq!(values[..2], [-1.0, 2.0]);
        assert!(values[2].is_nan());
    }
    #[test]
    fn duplicate_headers_keep_the_first_column() {
        let sheet = read_sheet(b"energy,energy,charge_req\n70,999,1\n");
        assert_eq!(sheet.num["energy"], vec![70.0]);
        assert_eq!(sheet.num["charge_req"], vec![1.0]);
    }
    #[test]
    fn sheet_cells_keep_alignment() {
        let sheet = read_sheet(
            b"energy,ic1_strip_sum,energy,dose,timestamp,datetime\n\"70.5\",9,1.5e-3,2,826.0233764648437500,1970-01-01 00:00:00\n3\n",
        );
        assert!((sheet.num["energy"][0] - 70.5).abs() < 1e-4);
        assert!((sheet.num["energy.1"][0] - 0.0015).abs() < 1e-6);
        assert!((sheet.num["dose"][0] - 2.0).abs() < 1e-6);
        assert!((sheet.num["energy"][1] - 3.0).abs() < 1e-6);
        assert!(sheet.num["energy.1"][1].is_nan());
        assert!(sheet.num["dose"][1].is_nan());
        assert!(!sheet.num.contains_key("ic1_strip_sum"));
        let expected: f64 = "826.0233764648437500".parse().unwrap();
        assert!((sheet.wide["timestamp"][0] - expected).abs() <= 1e-6);
        assert!(sheet.wide["timestamp"][1].is_nan());
        assert!(sheet.wide["datetime"][0].abs() < 1e-6);
        assert!(sheet.wide["datetime"][1].is_nan());
    }
    #[test]
    fn padded_log_numbers_stay_finite() {
        let sheet = read_sheet(
            b"ENERGY,CHARGE_REQ,ic1_total_dose_spot\n250.0,0.005,     0.0055517933338228\n",
        );
        assert!((sheet.num["ENERGY"][0] - 250.0).abs() < 1e-3);
        assert!((sheet.num["ic1_total_dose_spot"][0] - 0.005551793).abs() < 1e-6);
        let quoted = read_sheet(b"energy,dose\r\n\"70.5\",2\r\n3\r\n");
        assert!((quoted.num["energy"][0] - 70.5).abs() < 1e-4);
        assert!((quoted.num["dose"][0] - 2.0).abs() < 1e-6);
        assert!((quoted.num["energy"][1] - 3.0).abs() < 1e-6);
        assert!(quoted.num["dose"][1].is_nan());
        let (names, _, _) = header_schema(r#""spot ""A""",dose"#, &|_| true);
        assert_eq!(names[0].as_deref(), Some(r#"spot "A""#));
    }

    #[test]
    fn a_quoted_cell_keeps_its_embedded_newlines_in_one_record() {
        // RFC-4180: a `\n` inside quotes is cell text. Splitting on every
        // physical line used to publish the continuation as a phantom row
        // and shift every later column.
        let sheet = read_sheet(
            b"name,note,x\nalpha,\"line one\nline two\",7\nbeta,\"say \"\"hi\"\"\nthere\",8\n",
        );
        assert_eq!(sheet.num["x"], vec![7.0, 8.0]);
        assert_eq!(sheet.num["name"].len(), 2);
        assert_eq!(sheet.num["note"].len(), 2);
    }

    #[test]
    fn a_quoted_surplus_cell_keeps_the_numeric_fast_path_honest() {
        // fill_plain scans only slots.len() cells per physical line — a
        // quote in a surplus column slipped past take_plain on BOTH halves
        // of the record (leading commas on the continuation push the
        // closing quote past the scanned cells too), and the embedded `\n`
        // published a phantom row. Any quote now sends the body to the
        // record-aware parser.
        let sheet = read_sheet(b"a,b\n1,2,\"AAA\n,B,CCC\",4\n5,6,\"D\n,E,F\",7\n");
        assert_eq!(sheet.num["a"], vec![1.0, 5.0]);
        assert_eq!(sheet.num["b"], vec![2.0, 6.0]);
    }

    #[test]
    fn a_quoted_cell_spanning_a_parallel_split_stays_one_record() {
        // body_parts must not cut inside a quoted cell — a split on the
        // cell's embedded `\n` opens the next part mid-record. The cell
        // covers the middle of the body so every worker count puts a split
        // inside it.
        let pre = "1,2,3\n".repeat(80_000);
        let cell = format!("\"{}\"", "y\n".repeat(1_800_000));
        let mut text = String::from("a,b,c\n");
        text.push_str(&pre);
        text.push_str("9,");
        text.push_str(&cell);
        text.push_str(",8\n");
        text.push_str(&pre);
        assert!(text.len() > PARALLEL_BYTES);
        let sheet = read_sheet(text.as_bytes());
        let rows = 2 * 80_000 + 1;
        assert_eq!(sheet.num["a"].len(), rows);
        assert_eq!(sheet.num["a"][80_000], 9.0);
        assert_eq!(sheet.num["c"][80_000], 8.0);
        assert_eq!(sheet.num["b"].len(), rows);
    }

    #[test]
    fn a_chunk_ending_inside_a_quoted_cell_holds_the_record_for_the_next_chunk() {
        // The incremental reader counts physical `\n`s — one can land inside
        // a quoted cell. The unterminated tail waits for the next chunk
        // instead of publishing a phantom row.
        let mut tail = empty_tail(0);
        fold_window(&mut tail, b"a,b\n1,\"x\n".to_vec(), |_| true, false);
        assert_eq!(tail.rows, 0, "the split record is held, not parsed");
        fold_window(&mut tail, b"y\",2\n3,4\n".to_vec(), |_| true, true);
        assert_eq!(tail.rows, 2);
        assert_eq!(
            tail.sheet.num.get("a").map(Vec::as_slice),
            Some([1.0, 3.0].as_slice())
        );
        // The held record is `1,"x\ny",2` — b is the quoted text cell
        // (non-numeric), and the trailing `2` has no third column.
        let b = tail.sheet.num.get("b").map(Vec::as_slice).unwrap();
        assert!(b[0].is_nan());
        assert_eq!(b[1], 4.0);
    }

    #[test]
    fn a_rewritten_timeslice_is_read_again() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-ts-cache-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("sess");
        let file = session
            .join("layer-0")
            .join("run-0")
            .join("timeslice_data_device_units.csv");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(session.join("input_map.csv"), "energy\n70\n").unwrap();
        std::fs::write(&file, "r_ic1_current_dose,rci_in_trigger\n1,1\n").unwrap();
        let first = merged_timeslice(&root, "sess");
        assert_eq!(
            first.get("r_ic1_current_dose").map(Vec::as_slice),
            Some([1.0].as_slice())
        );
        assert_eq!(
            merged_timeslice(&root, "sess")
                .get("r_ic1_current_dose")
                .map(Vec::as_slice),
            Some([1.0].as_slice())
        );
        std::fs::write(&file, "r_ic1_current_dose,rci_in_trigger\n4,1\n5,1\n").unwrap();
        assert_eq!(
            merged_timeslice(&root, "sess")
                .get("r_ic1_current_dose")
                .map(Vec::as_slice),
            Some([4.0, 5.0].as_slice())
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_rewritten_header_is_read_again() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-header-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("sess");
        std::fs::create_dir_all(&session).unwrap();
        let spot = session.join("spot_data.csv");
        std::fs::write(&spot, "energy,ic1_total_dose\n").unwrap();
        let first = grain_columns(&root, "sess", false);
        assert!(first.iter().any(|name| name == "energy"));
        assert!(first.iter().all(|name| name != "r_ic1_x_spot_sigma"));
        std::fs::write(&spot, "energy,ic1_total_dose,r_ic1_x_spot_sigma\n").unwrap();
        let second = grain_columns(&root, "sess", false);
        assert!(second.iter().any(|name| name == "r_ic1_x_spot_sigma"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_large_spot_file_parses_in_order() {
        let row = "1.5,2.5\n";
        let rows = PARALLEL_BYTES / row.len() + 8;
        let mut text = String::from("a,b\n");
        for _ in 0..rows {
            text.push_str(row);
        }
        let sheet = read_sheet(text.as_bytes());
        let column = sheet.num.get("a").map(Vec::as_slice).unwrap_or(&[]);
        assert_eq!(column.len(), rows);
        assert!(column.iter().all(|value| (*value - 1.5).abs() < 1.0e-5));
        assert_eq!(sheet.num.get("b").map(Vec::len), Some(rows));
    }

    #[test]
    fn timeslice_position_error_uses_each_controllers_spot() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-slice-clock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let session = root.join("sess");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        let mut map = String::from("energy,layer_id,spot_no,position_x,position_y\n");
        for spot in 0..16 {
            map.push_str(&format!("70,1,{spot},{spot},{}\n", spot as f32 * 0.5));
        }
        std::fs::write(session.join("input_map.csv"), map).unwrap();
        // IC3 leads, then IC1, then IC2. On one row IC2 is three spots ahead of IC1,
        // and IC3's layer is not the layer either chamber is delivering.
        let mut slice = String::from(
            "spot_no,layer_id,spot_no,layer_id,r_ic1_x_position,r_ic1_y_position,ic1_position_x_target,ic1_position_y_target,spot_no,layer_id,r_ic2_x_position,r_ic2_y_position,ic2_position_x_target,ic2_position_y_target,rci_in_trigger\n",
        );
        for spot in 0..12 {
            let ic2 = spot + 3;
            let ic1_x = spot as f32 + 64.5;
            let ic1_y = spot as f32 * 0.5 + 64.5;
            let ic2_x = ic2 as f32 + 64.5;
            let ic2_y = ic2 as f32 * 0.5 + 64.5;
            slice.push_str(&format!(
                "0,99,{spot},1,{ic1_x},{ic1_y},{ic1_x},{ic1_y},{ic2},1,{ic2_x},{ic2_y},{ic2_x},{ic2_y},1\n"
            ));
        }
        std::fs::write(
            session.join("layer-0/run-0/timeslice_data_device_units.csv"),
            slice,
        )
        .unwrap();
        let table = load_slice_metric(&root, "sess", "position_error", false);
        let near = |values: &[f32]| {
            values
                .iter()
                .all(|value| value.is_finite() && value.abs() < 1e-2)
        };
        assert!(near(table.get("ic1_x_err").unwrap()));
        assert!(near(table.get("ic1_y_err").unwrap()));
        assert!(near(table.get("ic2_x_err").unwrap()));
        assert!(near(table.get("ic2_y_err").unwrap()));
        assert!(near(table.get("ic1_x_err_rel").unwrap()));
        assert!(near(table.get("ic1_r_err").unwrap()));
        assert!(near(table.get("ic2_r_err_rel").unwrap()));
        let plan_x = table.get("plan_x").unwrap();
        let plan_y = table.get("plan_y").unwrap();
        assert!((plan_x[5] - 5.0).abs() < 1e-3);
        assert!((plan_y[5] - 2.5).abs() < 1e-3);
        let _ = std::fs::remove_dir_all(&root);
    }

    // [req:SK-SFTW-020]
    #[test]
    fn sk_req_035_spot_table_removes_one_nozzle_offset() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-nozzle-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("sess");
        std::fs::create_dir_all(&session).unwrap();
        std::fs::write(
            session.join("input_map.csv"),
            "energy,charge_req,position_x,position_y\n70,1,0,0\n70,2,0,0\n",
        )
        .unwrap();
        std::fs::write(
            session.join("spot_data.csv"),
            "ic1_total_dose,ic1_x_spot_position,ic1_y_spot_position\n1,1,0\n2,3,0\n",
        )
        .unwrap();
        let table = load_spot(&root, "sess", false, false, false);
        let near = |values: &[f32], expected: &[f32]| {
            assert_eq!(values.len(), expected.len());
            for (value, expected) in values.iter().zip(expected) {
                assert!((value - expected).abs() < 1e-4, "{value} {expected}");
            }
        };
        near(table.get("ic1_x_err").unwrap(), &[1.0, 3.0]);
        near(table.get("ic1_x_err_rel").unwrap(), &[-1.0, 1.0]);
        near(table.get("ic1_y_err_rel").unwrap(), &[0.0, 0.0]);
        near(table.get("ic1_r_err").unwrap(), &[1.0, 3.0]);
        near(table.get("ic1_r_err_rel").unwrap(), &[1.0, 1.0]);
        near(table.get("ic1_dose_per_mu").unwrap(), &[1.0, 1.0]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn raw_only_spots_fall_back_to_chamber_millimetres() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-raw-pos-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("sess");
        std::fs::create_dir_all(&session).unwrap();
        // Live-capture shape: strip positions and sigmas, no processed mm, no
        // plan positions in the map. The control-point bands still carry the
        // commanded strip as a symmetric tolerance midpoint.
        std::fs::write(
            session.join("input_map.csv"),
            concat!(
                "energy,spot_no,layer_id,",
                "ic1_position_b_min,ic1_position_b_max,",
                "ic1_position_a_min,ic1_position_a_max,",
                "ic2_position_b_min,ic2_position_b_max,",
                "ic2_position_a_min,ic2_position_a_max\n",
                "165,1,1,49.0,50.8,48.6,50.2,77.4,79.0,77.6,79.0\n",
                "165,2,1,50.9,52.7,48.6,50.2,75.6,77.3,77.6,79.0\n"
            ),
        )
        .unwrap();
        std::fs::write(
            session.join("spot_data.csv"),
            concat!(
                "ic1_total_dose_spot_raw,spot_no,layer_id,",
                "r_ic1_x_spot_position_raw,r_ic1_x_spot_sigma_raw,",
                "r_ic1_y_spot_position_raw,r_ic1_y_spot_sigma_raw,",
                "r_ic2_x_spot_position_raw,r_ic2_x_spot_sigma_raw,",
                "r_ic2_y_spot_position_raw,r_ic2_y_spot_sigma_raw\n",
                "0.4,1,1,49.9,1.59,113.4,1.56,78.2,1.51,78.3,1.48\n",
                "0.4,2,1,50.0,1.60,113.4,1.57,78.3,1.50,78.4,1.49\n"
            ),
        )
        .unwrap();
        let table = load_spot(&root, "sess", false, false, false);
        let near = |values: &[f32], expected: &[f32]| {
            assert_eq!(values.len(), expected.len());
            for (value, expected) in values.iter().zip(expected) {
                assert!((value - expected).abs() < 1e-4, "{value} {expected}");
            }
        };
        // Literal mm — expected values computed by g3_mm itself would let a
        // wrong pitch or endpoint shift actual and expected together.
        // (strip-64.5)*2 forward, (64.5-strip)*2 reversed.
        near(table.get("ic1_x").unwrap(), &[-29.2, -29.0]);
        near(table.get("ic1_y").unwrap(), &[-97.8, -97.8]);
        near(table.get("ic2_x").unwrap(), &[-27.4, -27.6]);
        near(table.get("ic2_y").unwrap(), &[27.6, 27.8]);
        near(table.get("ic12_x_diff").unwrap(), &[1.8, 1.4]);
        near(table.get("ic1_sig_x").unwrap(), &[3.18, 3.20]);
        // The tolerance-band midpoints stand in for the command: b tracks it
        // (≈0 err), the stuck a-axis reads ~64 strips high (≈-129 mm err).
        let x_err = [0.0, -3.6];
        let y_err = [-128.0; 2];
        near(table.get("ic1_x_err").unwrap(), &x_err);
        near(table.get("ic1_y_err").unwrap(), &y_err);
        near(
            table.get("ic1_r_err").unwrap(),
            &[x_err[0].hypot(y_err[0]), x_err[1].hypot(y_err[1])],
        );
        // A strip sentinel still drops the row instead of plotting -1 mm.
        std::fs::write(
            session.join("spot_data.csv"),
            concat!(
                "ic1_total_dose_spot_raw,spot_no,layer_id,",
                "r_ic1_x_spot_position_raw,r_ic1_x_spot_sigma_raw,",
                "r_ic1_y_spot_position_raw,r_ic1_y_spot_sigma_raw,",
                "r_ic2_x_spot_position_raw,r_ic2_x_spot_sigma_raw,",
                "r_ic2_y_spot_position_raw,r_ic2_y_spot_sigma_raw\n",
                "0.4,1,1,-1,1.59,113.4,1.56,78.2,1.51,78.3,1.48\n"
            ),
        )
        .unwrap();
        let table = load_spot(&root, "sess", false, false, false);
        assert!(table.is_empty());
        // A rack that already reports millimetres: the values track the same
        // commands at the 2 mm pitch with a signed range, so they pass
        // through instead of taking the channel conversion a second time.
        std::fs::write(
            session.join("spot_data.csv"),
            concat!(
                "ic1_total_dose_spot_raw,spot_no,layer_id,",
                "r_ic1_x_spot_position_raw,r_ic1_x_spot_sigma_raw,",
                "r_ic1_y_spot_position_raw,r_ic1_y_spot_sigma_raw,",
                "r_ic2_x_spot_position_raw,r_ic2_x_spot_sigma_raw,",
                "r_ic2_y_spot_position_raw,r_ic2_y_spot_sigma_raw\n",
                "0.4,1,1,-29.2,1.59,-30.4,1.56,-27.4,1.51,27.6,1.48\n",
                "0.4,2,1,-25.4,1.60,-30.4,1.57,-23.9,1.50,27.6,1.49\n"
            ),
        )
        .unwrap();
        let table = load_spot(&root, "sess", false, false, false);
        near(table.get("ic1_x").unwrap(), &[-29.2, -25.4]);
        near(
            table.get("ic1_x_err").unwrap(),
            &[-29.2 - (-29.2), -25.4 - (-25.4)],
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_long_timeslice_keeps_every_sample() {
        let root = std::env::temp_dir().join(format!("scan-kit-slice-all-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let session = root.join("sess");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        std::fs::write(session.join("input_map.csv"), "energy,layer_id\n70,1\n").unwrap();
        let rows = 80_001usize;
        let mut text = String::from(
            "layer_id,rci_in_trigger,r_ic1_x_position,r_ic1_x_confidence,ic1_x_fit_ok,r_ic1_x_spot_error_code,ic1_primary_channel\n",
        );
        for _ in 0..rows {
            text.push_str("1,1,64,100,1,0,12\n");
        }
        std::fs::write(
            session.join("layer-0/run-0/timeslice_data_device_units.csv"),
            text,
        )
        .unwrap();
        let position = load_slice_metric(&root, "sess", "position_error", true);
        assert_eq!(position.get("ic1_x").map(Vec::len), Some(rows));
        let current = load_timeslice(&root, "sess", "ic_current");
        assert_eq!(current.get("ic1_current").map(Vec::len), Some(rows));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sample_spot_and_layer_clocks_start_where_the_playhead_does() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-clock-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("sess");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        std::fs::create_dir_all(session.join("layer-1/run-0")).unwrap();
        std::fs::write(
            session.join("input_map.csv"),
            "energy,charge_req,position_x,position_y,layer_id\n70,1,0,0,1\n90,2,1,0,1\n",
        )
        .unwrap();
        std::fs::write(
            session.join("layer-0/run-0/timeslice_data_device_units.csv"),
            "r_ic1_current_dose,rci_in_trigger\n1,1\n1,1\n1,1\n1,1\n",
        )
        .unwrap();
        std::fs::write(
            session.join("layer-1/run-0/timeslice_data_device_units.csv"),
            "r_ic1_current_dose,rci_in_trigger\n1,1\n1,1\n",
        )
        .unwrap();
        let samples = load_timeslice(&root, "sess", "ic_current");
        let time = samples.get("time_s").unwrap();
        assert_eq!(time.len(), 6);
        assert_eq!(time[0], 0.0);
        assert!((time[5] - 0.005).abs() < 1e-6);

        let layers = load_timeslice(&root, "sess", "current_ratio");
        let layer_time = layers.get("time_s").unwrap();
        assert_eq!(layer_time.len(), 2);
        assert!((layer_time[0] - 0.004).abs() < 1e-6);
        assert!((layer_time[1] - 0.006).abs() < 1e-6);

        std::fs::write(
            session.join("spot_data.csv"),
            "ic1_total_dose,timestamp,layer_id\n1,1000,1\n2,2500,2\n",
        )
        .unwrap();
        let spots = load_spot(&root, "sess", false, false, false);
        let spot_time = spots.get("time_s").unwrap();
        assert_eq!(spot_time.len(), 2);
        assert_eq!(spot_time[0], 0.0);
        assert!((spot_time[1] - 1.5).abs() < 1e-4);
        let slice_marks = timeslice_layer_marks(&root, "sess");
        assert_eq!(slice_marks.len(), 1);
        assert!((slice_marks[0] - 0.004).abs() < 1e-6);
        let spot_marks = spot_layer_marks(&root, "sess");
        assert_eq!(spot_marks.len(), 1);
        assert!((spot_marks[0] - 1.5).abs() < 1e-4);

        let bare = root.join("nostamp");
        std::fs::create_dir_all(&bare).unwrap();
        std::fs::write(
            bare.join("input_map.csv"),
            "energy,charge_req,position_x,position_y,layer_id\n70,1,0,0,1\n90,2,1,0,1\n",
        )
        .unwrap();
        std::fs::write(
            bare.join("spot_data.csv"),
            "ic1_total_dose,layer_id\n1,1\n2,1\n",
        )
        .unwrap();
        let untimed = load_spot(&root, "nostamp", false, false, false);
        assert!(untimed.get("energy").is_some());
        assert!(untimed.get("time_s").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_slice_keeps_a_prefix_then_the_rest_of_the_file() {
        let _gate = slice_gate().lock().unwrap_or_else(|err| err.into_inner());
        let root = std::env::temp_dir().join(format!(
            "scan-kit-slice-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        // Other tests load a session named "sess" and would publish this slice's tail.
        let session = root.join("slice");
        std::fs::create_dir_all(&session).unwrap();
        std::fs::write(
            session.join("input_map.csv"),
            "energy,charge_req,position_x,position_y\n70,1,0,0\n90,2,4,1\n110,3,8,2\n",
        )
        .unwrap();
        std::fs::write(
            session.join("spot_data.csv"),
            "ic1_total_dose,ic2_total_dose,position_x,position_y\n1,1,0,0\n2,2,4,1\n3,3,8,2\n",
        )
        .unwrap();
        bind_slice(&root, "slice", SliceTake::Spot { rows: 2 });
        let prefix = load_spot(&root, "slice", false, false, false);
        assert_eq!(prefix.get("ic1_dose").map(Vec::len), Some(2));
        assert!(!slice_tail_done());
        clear_slice();
        bind_slice(&root, "slice", SliceTake::Spot { rows: 8 });
        let rest = load_spot(&root, "slice", false, false, false);
        assert_eq!(
            rest.get("ic1_dose").map(Vec::as_slice),
            Some([1.0, 2.0, 3.0].as_slice())
        );
        assert!(slice_tail_done());
        clear_slice();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_growing_timeslice_matches_the_full_table() {
        let _gate = slice_gate().lock().unwrap_or_else(|err| err.into_inner());
        let root = std::env::temp_dir().join(format!(
            "scan-kit-grow-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("grow");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        std::fs::create_dir_all(session.join("layer-1/run-0")).unwrap();
        std::fs::write(session.join("input_map.csv"), "energy\n70\n90\n").unwrap();
        for (layer, values) in [(0, "1\n2\n3\n4\n"), (1, "5\n6\n7\n8\n")] {
            std::fs::write(
                session.join(format!(
                    "layer-{layer}/run-0/timeslice_data_device_units.csv"
                )),
                format!("r_ic1_current_dose\n{values}"),
            )
            .unwrap();
        }
        for (files, tail_rows) in [(0, 2), (0, 4), (1, 2), (2, 1)] {
            bind_slice(&root, "grow", SliceTake::Timeslice { files, tail_rows });
            let _ = load_timeslice(&root, "grow", "ic_current");
            let _ = timeslice_signals(&root, "grow");
            let _ = load_slice_metric(&root, "grow", "position_error", false);
        }
        let grown = load_timeslice(&root, "grow", "ic_current");
        let signals = timeslice_signals(&root, "grow");
        let position = load_slice_metric(&root, "grow", "position_error", false);
        clear_slice();
        let full = load_timeslice(&root, "grow", "ic_current");
        let full_signals = timeslice_signals(&root, "grow");
        let full_position = load_slice_metric(&root, "grow", "position_error", false);
        let same = |left: &BTreeMap<String, Vec<f32>>, right: &BTreeMap<String, Vec<f32>>| {
            left.len() == right.len()
                && left.iter().all(|(key, values)| {
                    right.get(key).is_some_and(|other| {
                        values.len() == other.len()
                            && values
                                .iter()
                                .zip(other)
                                .all(|(left, right)| left.to_bits() == right.to_bits())
                    })
                })
        };
        assert!(same(grown.as_ref(), full.as_ref()));
        assert!(same(signals.as_ref(), full_signals.as_ref()));
        assert!(same(position.as_ref(), full_position.as_ref()));
        assert_eq!(full.get("ic1_current").map(Vec::len), Some(8));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_scoped_tail_job_publishes_end_of_file() {
        let _gate = slice_gate().lock().unwrap_or_else(|err| err.into_inner());
        let root = std::env::temp_dir().join(format!(
            "scan-kit-tail-job-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("tailjob");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        std::fs::create_dir_all(session.join("layer-1/run-0")).unwrap();
        std::fs::write(
            session.join("input_map.csv"),
            "energy
70
90
",
        )
        .unwrap();
        for (layer, values) in [
            (
                0, "1
2
",
            ),
            (
                1, "3
4
",
            ),
        ] {
            std::fs::write(
                session.join(format!(
                    "layer-{layer}/run-0/timeslice_data_device_units.csv"
                )),
                format!(
                    "r_ic1_current_dose
{values}"
                ),
            )
            .unwrap();
        }
        // files=1 parses one boundary file in-process and runs the tail file on
        // a scoped worker — the EOF publish must still reach the binder.
        bind_slice(
            &root,
            "tailjob",
            SliceTake::Timeslice {
                files: 1,
                tail_rows: 2,
            },
        );
        let _ = load_timeslice(&root, "tailjob", "ic_current");
        assert!(slice_tail_done());
        clear_slice();
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `SCAN_KIT_SESSION` is the session folder that contains `input_map.csv`.
    ///
    /// ```text
    /// cargo test -p scan-kit-io --release --lib -- --ignored session_load_bench --nocapture
    /// ```
    #[test]
    #[ignore]
    fn session_load_bench() {
        let dir = std::path::PathBuf::from(
            std::env::var("SCAN_KIT_SESSION").expect("set SCAN_KIT_SESSION to a session folder"),
        );
        let session = dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let root = dir.parent().expect("session folder has a parent");
        let spot_path = dir.join("spot_data.csv");
        let paths = crate::discover::list_timeslice_paths(&dir);
        let started = std::time::Instant::now();
        let spot_bytes = std::fs::read(&spot_path).unwrap_or_default();
        let mut slice_files = Vec::with_capacity(paths.len());
        let mut slice_bytes = 0usize;
        for (_, path) in &paths {
            let bytes = std::fs::read(path).unwrap_or_default();
            slice_bytes += bytes.len();
            slice_files.push(bytes);
        }
        let read = started.elapsed();
        let started = std::time::Instant::now();
        let spot_sheet = read_sheet_where(&spot_bytes, spot_keep);
        let parse_spot = started.elapsed();
        let started = std::time::Instant::now();
        let _signals = read_sheets(&slice_files, timeline_column);
        let parse_signals = started.elapsed();
        let started = std::time::Instant::now();
        let _geometry = read_sheets(&slice_files, slice_column);
        let parse_geometry = started.elapsed();
        let started = std::time::Instant::now();
        let spot = load_spot(root, &session, false, false, false);
        let cold_spot = started.elapsed();
        let started = std::time::Instant::now();
        let current = load_timeslice(root, &session, "ic_current");
        let cold_current = started.elapsed();
        let started = std::time::Instant::now();
        let position = load_slice_metric(root, &session, "position_error", false);
        let cold_position = started.elapsed();
        let started = std::time::Instant::now();
        let _ = load_spot(root, &session, false, false, false);
        let hit_spot = started.elapsed();
        let started = std::time::Instant::now();
        let _ = load_timeslice(root, &session, "ic_current");
        let hit_current = started.elapsed();
        let started = std::time::Instant::now();
        let _ = load_slice_metric(root, &session, "position_error", false);
        let hit_position = started.elapsed();
        let mb = |bytes: usize, time: std::time::Duration| {
            if time.as_secs_f64() == 0.0 {
                0.0
            } else {
                bytes as f64 / time.as_secs_f64() / 1.0e6
            }
        };
        println!(
            "spot bytes {} columns {} rows {} | timeslice files {} bytes {}",
            spot_bytes.len(),
            spot_sheet.num.len(),
            spot_sheet.num.values().map(Vec::len).max().unwrap_or(0),
            paths.len(),
            slice_bytes
        );
        println!(
            "read {:.1} ms ({:.0} MB/s)",
            read.as_secs_f64() * 1.0e3,
            mb(spot_bytes.len() + slice_bytes, read)
        );
        println!(
            "parse spot {:.1} ms ({:.0} MB/s), signals {:.1} ms ({:.0} MB/s), geometry {:.1} ms ({:.0} MB/s)",
            parse_spot.as_secs_f64() * 1.0e3,
            mb(spot_bytes.len(), parse_spot),
            parse_signals.as_secs_f64() * 1.0e3,
            mb(slice_bytes, parse_signals),
            parse_geometry.as_secs_f64() * 1.0e3,
            mb(slice_bytes, parse_geometry)
        );
        println!(
            "cold spot {:.1} ms rows {} | current {:.1} ms rows {} | position {:.1} ms rows {}",
            cold_spot.as_secs_f64() * 1.0e3,
            spot.get("energy").map(Vec::len).unwrap_or(0),
            cold_current.as_secs_f64() * 1.0e3,
            current.get("energy").map(Vec::len).unwrap_or(0),
            cold_position.as_secs_f64() * 1.0e3,
            position.get("energy").map(Vec::len).unwrap_or(0)
        );
        println!(
            "cache hit spot {:.3} ms | current {:.3} ms | position {:.3} ms",
            hit_spot.as_secs_f64() * 1.0e3,
            hit_current.as_secs_f64() * 1.0e3,
            hit_position.as_secs_f64() * 1.0e3
        );
    }

    #[test]
    fn a_long_window_keeps_row_order_across_the_read_ahead_split() {
        let path = std::env::temp_dir().join(format!(
            "scan-kit-window-{}-{}.csv",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let pad = "x".repeat(64);
        let mut body = String::from("layer_id,ic1_current,pad\n");
        for row in 0..40_000 {
            body.push_str(&format!("0,{row},{pad}\n"));
        }
        std::fs::write(&path, body).unwrap();
        // End-of-file is process-global. This test only checks row order.
        let _quiet = QuietTail::suppress();
        let prefix = sheet_rows(&path, Keep::Current, current_column, 4_096);
        let mid = sheet_rows(&path, Keep::Current, current_column, 24_096);
        let rest = sheet_rows(&path, Keep::Current, current_column, 80_000);
        let same = |sheet: &Sheet, rows: usize, indexes: &[usize]| {
            let column = &sheet.num["ic1_current"];
            assert_eq!(column.len(), rows);
            for index in indexes {
                assert_eq!(column[*index], *index as f32);
            }
        };
        same(&prefix, 4_096, &[0, 4_095]);
        same(&mid, 24_096, &[16_383, 16_384, 20_479, 20_480]);
        same(&rest, 40_000, &[32_767, 32_768, 39_999]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn two_views_share_one_stored_column() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-store-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("share");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        std::fs::write(session.join("input_map.csv"), "energy,layer_id\n70,1\n").unwrap();
        std::fs::write(
            session.join("layer-0/run-0/timeslice_data_device_units.csv"),
            "layer_id,rci_in_trigger,r_ic1_current_dose,r_ic1_x_position\n1,1,4,10\n1,1,5,11\n",
        )
        .unwrap();
        let first = session_columns(&root, "share", Grain::Sample, &["ic1_current"]);
        let second = session_columns(&root, "share", Grain::Sample, &["ic1_current"]);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(first.get("ic1_current").map(Vec::len), Some(2));
        let position = session_columns(&root, "share", Grain::Sample, &["ic1_x"]);
        let again = session_columns(&root, "share", Grain::Sample, &["ic1_current", "ic1_x"]);
        assert!(Arc::ptr_eq(&position, &again));
        assert!(again.get("ic1_current").is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_blank_signal_row_stays_on_the_trigger_clock() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-blank-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = root.join("blank");
        std::fs::create_dir_all(session.join("layer-0/run-0")).unwrap();
        std::fs::write(session.join("input_map.csv"), "energy,layer_id\n70,1\n").unwrap();
        std::fs::write(
            session.join("layer-0/run-0/timeslice_data_device_units.csv"),
            "r_ic1_x_confidence,rci_in_trigger\n1,1\n,1\n3,1\n",
        )
        .unwrap();
        let table = load_timeslice(&root, "blank", "fit_confidence");
        let column = table.get("ic1_x_confidence").expect("confidence");
        assert_eq!(column.len(), 3);
        assert!(column[1].is_nan());
        assert_eq!(column[0], 1.0);
        assert_eq!(column[2], 3.0);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_later_family_parses_the_window_already_read() {
        let _quiet = QuietTail::suppress();
        let path = std::env::temp_dir().join(format!(
            "scan-kit-bytes-{}-{}.csv",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut body =
            String::from("layer_id,rci_in_trigger,r_ic1_current_dose,r_ic1_x_position\n");
        for row in 0..8_000 {
            body.push_str(&format!("1,1,{row},{row}\n"));
        }
        std::fs::write(&path, &body).unwrap();
        DISK_READS.with(|reads| reads.set(0));
        let current = sheet_rows(&path, Keep::Current, current_column, 32);
        assert_eq!(current.num["r_ic1_current_dose"].len(), 32);
        let reads = DISK_READS.with(Cell::get);
        assert!(reads >= 1);
        let geometry = sheet_rows(&path, Keep::Geometry, slice_column, 32);
        assert_eq!(DISK_READS.with(Cell::get), reads);
        assert_eq!(geometry.num["r_ic1_x_position"].len(), 32);
        assert_eq!(geometry.num["r_ic1_x_position"][31], 31.0);
        let held = tails().lock().unwrap_or_else(|err| err.into_inner());
        assert!(held.get(&(path.clone(), Keep::Geometry)).is_none());
        drop(held);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_first_spot_of_a_layer_measures_the_gap() {
        // An absolute clock at every layer boundary read as a giant overhead
        // outlier — the column must stay a delivery gap end to end.
        let ms = spot_delivery_ms(&[1000.0, 1100.0, 5000.0], &[0.0, 0.0, 1.0]);
        assert_eq!(ms, vec![1000.0, 100.0, 3900.0]);
    }

    #[test]
    fn a_span_of_extreme_finite_samples_stays_finite() {
        // The pad overflows to inf; the clamp, not luck, keeps the span finite.
        assert_eq!(span(&[-f32::MAX, f32::MAX]), (-f32::MAX, f32::MAX));
    }

    #[test]
    fn a_garbage_time_component_reads_as_no_datetime() {
        // A tz text suffix used to zero the seconds; a garbage field used
        // to read as midnight. Both must now be no-datetime, like a bad date.
        assert_eq!(parse_datetime("2024-03-01 junk"), None);
        assert_eq!(parse_datetime("2024-03-01 10:20:30 UTC"), None);
        assert!(parse_datetime("2024-03-01 10:20").is_some());
    }

    #[test]
    fn a_unit_suffixed_clock_scales_to_the_canonical_unit() {
        // `point_time(s)` used to bind through normalized-name lookup and read
        // seconds as milliseconds — a 1000x quiet scale error.
        let file = b"spot_no,layer_id,point_time(s)
1,0,0.5
"
        .to_vec();
        let sheets = read_sheets(&[file], |_| true);
        let (values, scale) = num_clock(&sheets[0], "point_time(ms)", "ms").unwrap();
        assert!((values[0] * scale - 500.0).abs() < 1e-3);
        // A unit we cannot convert is refused instead of misread.
        let file = b"spot_no,layer_id,point_time(furlongs)
1,0,0.5
"
        .to_vec();
        let sheets = read_sheets(&[file], |_| true);
        assert!(num_clock(&sheets[0], "point_time(ms)", "ms").is_none());
    }

    #[test]
    fn a_relative_clock_keeps_its_zero_origin() {
        // A session clock legitimately starts at 0.0 — only an epoch-scale
        // series may treat 0.0 as the unset-RTC sentinel.
        let elapsed = elapsed_seconds(&[0.0, 1500.0, 3000.0]).unwrap();
        assert_eq!(elapsed, vec![0.0, 1500.0, 3000.0]);
        let epoch = elapsed_seconds(&[0.0, 1.7e9, 1.7e9 + 1.5]).unwrap();
        assert!(epoch[0].is_nan());
        assert!((epoch[2] - 1.5).abs() < 1e-3);
    }

    #[test]
    fn a_short_fill_pads_to_the_union_width_instead_of_vanishing() {
        let mut map = BTreeMap::from([("energy".to_string(), vec![70.0, 90.0])]);
        let part = BTreeMap::from([("ic1".to_string(), vec![1.0])]);
        absorb(&mut map, std::iter::once(&part));
        assert_eq!(map["ic1"].len(), 2);
        assert!(map["ic1"][1].is_nan());
        // A part longer than the clock widens the join — the other columns
        // pad rather than the new columns vanishing.
        let part = BTreeMap::from([("ic2".to_string(), vec![1.0, 2.0, 3.0])]);
        absorb(&mut map, std::iter::once(&part));
        assert_eq!(map["ic2"].len(), 3);
        assert_eq!(map["energy"].len(), 3);
        assert!(map["energy"][2].is_nan());
    }

    #[test]
    fn a_repainted_layer_tags_from_the_files_own_layer_id() {
        let map = Sheet {
            num: BTreeMap::from([
                ("energy".to_string(), vec![70.0, 90.0, 90.0]),
                ("layer_id".to_string(), vec![0.0, 1.0, 2.0]),
            ]),
            wide: BTreeMap::new(),
            block: BTreeMap::new(),
        };
        let sheet = Sheet {
            num: BTreeMap::from([("layer_id".to_string(), vec![2.0, 2.0])]),
            wide: BTreeMap::new(),
            block: BTreeMap::new(),
        };
        let energies = unique_seen(&[70.0, 90.0, 90.0]);
        // Folder layer-2 has no third unique energy - the file's own
        // layer_id still finds its repainted 90.
        assert_eq!(
            frame_energy(&sheet, &map, &energies, &[0, 1, 2], 2, 0),
            90.0
        );
        // An ambiguous map layer (two rows claim it) keeps the folder order.
        let ambiguous = Sheet {
            num: BTreeMap::from([
                ("energy".to_string(), vec![180.0, 70.0]),
                ("layer_id".to_string(), vec![9.0, 9.0]),
            ]),
            wide: BTreeMap::new(),
            block: BTreeMap::new(),
        };
        let sheet = Sheet {
            num: BTreeMap::from([("layer_id".to_string(), vec![9.0])]),
            wide: BTreeMap::new(),
            block: BTreeMap::new(),
        };
        assert_eq!(
            frame_energy(&sheet, &ambiguous, &[180.0, 70.0], &[0, 1], 1, 0),
            70.0
        );
    }

    #[test]
    fn the_column_picker_skips_a_comment_banner() {
        let dir = std::env::temp_dir().join(format!("sk-cols-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("spot_data.csv");
        std::fs::write(
            &path,
            b"# recorded on site A
energy,dose
70,1
",
        )
        .unwrap();
        assert_eq!(header_columns(&path), vec!["energy", "dose"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
