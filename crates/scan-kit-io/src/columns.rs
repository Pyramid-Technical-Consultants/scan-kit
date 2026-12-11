//! One typed column per requested field. Alias resolution and the G2 scale
//! happen here. The result is not a table of rows.

use std::collections::HashSet;
use std::path::Path;

use scan_kit_core::{
    column_is_integer, column_scale_factor, concept_of, normalize_column_name,
    resolve_concept_column, resolve_requested_column, DERIVED_SUMS, IC3_QUAD_ZERO_FILL,
};
use serde_json::{json, Number, Value};

use super::discover::{self, Discovered};

pub fn load_columns(
    storage: &Path,
    session_id: &str,
    requested: &[String],
) -> Result<Value, String> {
    if requested.is_empty() {
        return Err("columns is required".to_owned());
    }
    // rows x requested materializes into `series` — cap the fan-out so a
    // caller cannot turn a capped input file into an unbounded output.
    if requested.len() > 256 {
        return Err("at most 256 columns can be requested".to_owned());
    }
    if !storage.exists() {
        return Err(format!("{} does not exist", storage.display()));
    }
    // A faulted read is not an absent column — collect it so the error can
    // say "unreadable" instead of "no session csv contained".
    let mut faults = Vec::new();
    let timeslices = match discover::try_read_timeslices_for(storage, session_id) {
        Ok(files) => files,
        Err(err) => {
            faults.push(err);
            Vec::new()
        }
    };
    let map = match discover::try_read_session_file(storage, session_id, "input_map.csv") {
        Ok(bytes) => bytes,
        Err(err) => {
            faults.push(err);
            None
        }
    };
    let spots = match discover::try_read_session_file(storage, session_id, "spot_data.csv") {
        Ok(bytes) => bytes,
        Err(err) => {
            faults.push(err);
            None
        }
    };
    // Score the union of timeslice headers — a column that only appears in a
    // later file must not route the load to a table that lacks it.
    let timeslice_score = requested
        .iter()
        .filter(|name| {
            timeslices.iter().any(|bytes| {
                header_of(bytes)
                    .is_ok_and(|headers| !matches!(source_for(&headers, name), Source::Missing))
            })
        })
        .count();
    let map_score = map
        .as_ref()
        .map(|bytes| score(bytes, requested))
        .unwrap_or(0);
    let spot_score = spots
        .as_ref()
        .map(|bytes| score(bytes, requested))
        .unwrap_or(0);

    if timeslice_score > 0 && timeslice_score >= map_score && timeslice_score >= spot_score {
        project_files(&timeslices, requested)
    } else if map_score > 0 && map_score >= spot_score {
        project_files(std::slice::from_ref(map.as_ref().unwrap()), requested)
    } else if spot_score > 0 {
        project_files(std::slice::from_ref(spots.as_ref().unwrap()), requested)
    } else if !timeslices.is_empty() {
        project_files(&timeslices, requested)
    } else if let Some(bytes) = map.as_ref() {
        project_files(std::slice::from_ref(bytes), requested)
    } else if let Some(bytes) = spots.as_ref() {
        project_files(std::slice::from_ref(bytes), requested)
    } else if faults.is_empty() {
        Err(no_columns_message(requested))
    } else {
        Err(format!(
            "session csv could not be read: {}",
            faults.join("; ")
        ))
    }
}

/// Geometry from the input/spot maps, plus whether any read failed
/// transiently — a failure means the absence of geometry certifies nothing.
pub fn map_geom_from_spots(entry: &Discovered) -> (Option<f64>, Option<i32>, bool) {
    let mut extent = None;
    let mut layers = None;
    let mut reads_failed = false;
    for name in ["input_map.csv", "spot_data.csv"] {
        if extent.is_some() && layers.is_some() {
            break;
        }
        let bytes =
            match discover::try_read_session_file(&entry.storage_path, &entry.session_id, name) {
                Ok(Some(bytes)) => bytes,
                Ok(None) => continue,
                Err(_) => {
                    reads_failed = true;
                    continue;
                }
            };
        let (file_extent, file_layers) = geom_from_csv(&bytes);
        if extent.is_none() {
            extent = file_extent;
        }
        if layers.is_none() {
            layers = file_layers;
        }
    }
    (extent, layers, reads_failed)
}

pub(crate) fn geom_from_csv(bytes: &[u8]) -> (Option<f64>, Option<i32>) {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(strip_csv_banner(bytes));
    let Ok(raw_headers) = reader.headers() else {
        return (None, None);
    };
    let headers: Vec<String> = raw_headers.iter().map(clean_header).collect();
    let energy_idx =
        resolve_concept_column(&headers, "energy").and_then(|name| header_index(&headers, name));
    let x_idx = resolve_concept_column(&headers, "x_position")
        .and_then(|name| header_index(&headers, name));
    let y_idx = resolve_concept_column(&headers, "y_position")
        .and_then(|name| header_index(&headers, name));
    let layer_idx =
        resolve_concept_column(&headers, "layer_id").and_then(|name| header_index(&headers, name));
    let col_count = usize::from(energy_idx.is_some())
        + usize::from(x_idx.is_some())
        + usize::from(y_idx.is_some())
        + usize::from(layer_idx.is_some());
    if col_count == 0 {
        return (None, None);
    }
    const MAX_CELLS: usize = 1 << 27;
    let mut cells = 0usize;
    let mut seen_layers = HashSet::new();
    let mut seen_energies = HashSet::new();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut record = csv::StringRecord::new();
    loop {
        match reader.read_record(&mut record) {
            Ok(true) => {}
            Ok(false) => break,
            Err(_) => return (None, None),
        }
        cells += col_count;
        if cells > MAX_CELLS {
            return (None, None);
        }
        if let Some(idx) = layer_idx {
            if let Some(value) = record.get(idx).and_then(parse_cell) {
                if value.is_finite() {
                    let canonical = if value == 0.0 { 0.0 } else { value };
                    seen_layers.insert(canonical.to_bits());
                }
            }
        }
        if let Some(idx) = energy_idx {
            if let Some(value) = record.get(idx).and_then(parse_cell) {
                if value.is_finite() {
                    let canonical = if value == 0.0 { 0.0 } else { value };
                    seen_energies.insert(canonical.to_bits());
                }
            }
        }
        if let Some(idx) = x_idx {
            if let Some(value) = record.get(idx).and_then(parse_cell) {
                if value.is_finite() {
                    x_min = x_min.min(value);
                    x_max = x_max.max(value);
                }
            }
        }
        if let Some(idx) = y_idx {
            if let Some(value) = record.get(idx).and_then(parse_cell) {
                if value.is_finite() {
                    y_min = y_min.min(value);
                    y_max = y_max.max(value);
                }
            }
        }
    }
    // layer_id is the identity the rest of the pipeline counts — a
    // same-energy multi-layer plan undercounts under an energy tally.
    let layers = if !seen_layers.is_empty() {
        i32::try_from(seen_layers.len()).ok()
    } else if !seen_energies.is_empty() {
        i32::try_from(seen_energies.len()).ok()
    } else {
        None
    };
    let mut extent: Option<f64> = None;
    for (min, max) in [(x_min, x_max), (y_min, y_max)] {
        if min <= max {
            let span = max - min;
            if span.is_finite() {
                extent = Some(match extent {
                    Some(prev) => prev.max(span),
                    None => span,
                });
            }
        }
    }
    (extent, layers)
}

fn score(bytes: &[u8], requested: &[String]) -> usize {
    let Ok(headers) = header_of(bytes) else {
        return 0;
    };
    requested
        .iter()
        .filter(|name| !matches!(source_for(&headers, name), Source::Missing))
        .count()
}

fn no_columns_message(requested: &[String]) -> String {
    let shown: Vec<&str> = requested.iter().take(8).map(String::as_str).collect();
    let more = requested.len().saturating_sub(shown.len());
    format!(
        "no session csv contained the requested columns: {}{}",
        shown.join(", "),
        if more > 0 {
            format!(" (+{more} more)")
        } else {
            String::new()
        }
    )
}

fn project_files(files: &[Vec<u8>], requested: &[String]) -> Result<Value, String> {
    if files.is_empty() {
        return Err(no_columns_message(requested));
    }
    // Headers differ between files — a column is missing only when every
    // file lacks it, not just the first.
    let mut seen = vec![false; requested.len()];
    let mut series = vec![Vec::new(); requested.len()];
    let mut series_cells = 0_usize;
    let mut failures = 0_usize;
    for file in files {
        // One corrupt file must not fail columns the healthy files cover —
        // routing already tolerated the same failure via `is_ok_and`.
        let Ok(file_headers) = header_of(file) else {
            failures += 1;
            continue;
        };
        let file_sources: Vec<Source> = requested
            .iter()
            .map(|name| source_for(&file_headers, name))
            .collect();
        let mut indexes = Vec::new();
        for source in &file_sources {
            if let Some(list) = source.indexes() {
                for index in list {
                    if !indexes.contains(&index) {
                        indexes.push(index);
                    }
                }
            }
        }
        let (loaded, rows) = if indexes.is_empty() {
            match count_rows(file) {
                Ok(rows) => (Vec::new(), rows),
                Err(_) => {
                    failures += 1;
                    continue;
                }
            }
        } else {
            match read_indexed(file, &indexes) {
                Ok(indexed) => {
                    let rows = indexed.columns.first().map(Vec::len).unwrap_or(0);
                    (indexed.columns, rows)
                }
                Err(_) => {
                    failures += 1;
                    continue;
                }
            }
        };
        for (column, source) in file_sources.iter().enumerate() {
            if !matches!(source, Source::Missing) {
                seen[column] = true;
            }
        }
        // `series` gets rows x requested cells per file — bound the total
        // like read_indexed bounds its own materialization.
        series_cells = series_cells.saturating_add(rows.saturating_mul(requested.len()));
        if series_cells > 1 << 27 {
            return Err("the table is too large".into());
        }
        let mut index_slot = std::collections::HashMap::<usize, usize>::new();
        for (slot, index) in indexes.iter().enumerate() {
            index_slot.insert(*index, slot);
        }
        for row in 0..rows {
            for (column, source) in file_sources.iter().enumerate() {
                series[column].push(value_at(source, &loaded, &index_slot, row));
            }
        }
    }
    if seen.iter().all(|present| !present) {
        if failures > 0 {
            return Err("no session csv was readable".into());
        }
        return Err(no_columns_message(requested));
    }
    let mut columns = Vec::new();
    let mut missing = Vec::new();
    for (index, name) in requested.iter().enumerate() {
        if !seen[index] {
            missing.push(name.clone());
            continue;
        }
        let concept = concept_of(name).unwrap_or(name);
        // f32 rounding silently drops timestamp precision (ms past ~4.7 h,
        // ns entirely) and finite values past ~3.4e38 — emit f64 when the
        // concept or the data needs it.
        let wide = matches!(concept, "timestamp" | "time_ns")
            || series[index]
                .iter()
                .flatten()
                .any(|v| v.is_finite() && !(*v as f32).is_finite());
        columns.push(column_json(
            name,
            column_is_integer(concept),
            wide,
            &series[index],
        ));
    }
    let rows = series.iter().map(Vec::len).max().unwrap_or(0);
    Ok(json!({
        "rows": rows,
        "columns": columns,
        "missing": missing,
    }))
}

fn column_json(name: &str, integer: bool, wide: bool, values: &[Option<f64>]) -> Value {
    if integer {
        json!({
            "name": name,
            "dtype": "i32",
            "values": values.iter().map(|value| {
                value.and_then(|number| {
                    // A fractional value in an integer column is malformed
                    // input — null it rather than silently flooring a join key.
                    if number.is_finite() && number.fract() == 0.0 {
                        i32::try_from(number as i64).ok()
                    } else {
                        None
                    }
                }).map(|number| json!(number)).unwrap_or(Value::Null)
            }).collect::<Vec<_>>(),
        })
    } else if wide {
        json!({
            "name": name,
            "dtype": "f64",
            "values": values.iter().map(|value| match value {
                Some(number) if number.is_finite() => Value::from(*number),
                _ => Value::Null,
            }).collect::<Vec<_>>(),
        })
    } else {
        json!({
            "name": name,
            "dtype": "f32",
            "values": values.iter().map(|value| match value {
                Some(number) if number.is_finite() => Number::from_f64((*number as f32) as f64).map(Value::Number).unwrap_or(Value::Null),
                _ => Value::Null,
            }).collect::<Vec<_>>(),
        })
    }
}

fn value_at(
    source: &Source,
    loaded: &[Vec<Option<f64>>],
    index_slot: &std::collections::HashMap<usize, usize>,
    row: usize,
) -> Option<f64> {
    match source {
        Source::Index { index, scale } => {
            let slot = index_slot.get(index)?;
            loaded
                .get(*slot)?
                .get(row)
                .copied()
                .flatten()
                .map(|value| value * scale)
        }
        Source::Derived { indexes, scales } => {
            let mut sum = 0.0;
            for (index, scale) in indexes.iter().zip(scales) {
                let slot = index_slot.get(index)?;
                sum += loaded.get(*slot)?.get(row).copied().flatten()? * scale;
            }
            Some(sum)
        }
        Source::Zeros => Some(0.0),
        Source::Missing => None,
    }
}

enum Source {
    Index {
        index: usize,
        scale: f64,
    },
    Derived {
        indexes: Vec<usize>,
        scales: Vec<f64>,
    },
    Zeros,
    Missing,
}

impl Source {
    fn indexes(&self) -> Option<Vec<usize>> {
        match self {
            Self::Index { index, .. } => Some(vec![*index]),
            Self::Derived { indexes, .. } => Some(indexes.clone()),
            Self::Zeros | Self::Missing => None,
        }
    }
}

fn source_for(headers: &[String], requested: &str) -> Source {
    if let Some(raw) = resolve_concept_column(headers, requested)
        .or_else(|| resolve_requested_column(headers, requested))
    {
        if let Some(index) = header_index(headers, raw) {
            let scale = column_scale_factor(raw).unwrap_or(1.0);
            return Source::Index { index, scale };
        }
    }
    if let Some(derived) = DERIVED_SUMS
        .iter()
        .find(|item| concept_of(requested) == Some(item.target))
    {
        let mut indexes = Vec::new();
        let mut raws = Vec::new();
        for source in derived.sources {
            let Some(raw) = resolve_requested_column(headers, source) else {
                indexes.clear();
                break;
            };
            let Some(index) = header_index(headers, raw) else {
                indexes.clear();
                break;
            };
            indexes.push(index);
            raws.push(raw);
        }
        if indexes.len() == derived.sources.len() {
            // The r_ prefix marks raw coulombs needing derived.scale; a
            // resolved source without it (G3 names are already nA) must
            // not inherit the 1e12 factor — per component, so a mixed
            // header applies the right factor per term.
            return Source::Derived {
                indexes,
                scales: raws
                    .iter()
                    .map(|raw| {
                        if normalize_column_name(raw).starts_with("r_") {
                            derived.scale
                        } else {
                            1.0
                        }
                    })
                    .collect(),
            };
        }
    }
    if IC3_QUAD_ZERO_FILL
        .iter()
        .any(|name| normalize_column_name(name) == normalize_column_name(requested))
        && resolve_concept_column(headers, "ic3_current_a").is_some()
    {
        return Source::Zeros;
    }
    Source::Missing
}

fn header_index(headers: &[String], raw: &str) -> Option<usize> {
    headers.iter().position(|header| header == raw)
}

/// Instrument exports sometimes banner a file with leading `#` lines —
/// those are comments before the header. The csv comment option can't be
/// used: it would also drop a `#`-prefixed header line and any data row
/// whose first field starts with `#`.
pub(crate) fn strip_csv_banner(mut bytes: &[u8]) -> &[u8] {
    while bytes.first() == Some(&b'#') {
        let end = bytes
            .iter()
            .position(|&b| b == b'\n')
            .unwrap_or(bytes.len());
        if hash_header_line(&bytes[..end]) {
            break;
        }
        bytes = match end == bytes.len() {
            true => &bytes[bytes.len()..],
            false => &bytes[end + 1..],
        };
    }
    bytes
}

/// A `#`-leading line can be the schema itself (`#NO,ENERGY(MeV),...`): it is
/// comma-separated, has no prose spacing, and carries no numeric fields. A
/// `#`-first data row or a real banner comment does not match.
pub(crate) fn hash_header_line(line: &[u8]) -> bool {
    line.len() > 1
        && line.contains(&b',')
        && !line.contains(&b' ')
        && line[1..]
            .split(|&b| b == b',')
            .filter(|field| !field.is_empty())
            .all(|field| {
                std::str::from_utf8(field)
                    .ok()
                    .and_then(|f| f.parse::<f64>().ok())
                    .is_none()
            })
}

fn header_of(bytes: &[u8]) -> Result<Vec<String>, String> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(strip_csv_banner(bytes));
    let headers = reader.headers().map_err(|err| err.to_string())?;
    Ok(headers.iter().map(clean_header).collect())
}

struct IndexedCsv {
    columns: Vec<Vec<Option<f64>>>,
}

fn read_indexed(bytes: &[u8], indexes: &[usize]) -> Result<IndexedCsv, String> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(strip_csv_banner(bytes));
    // The header row is consumed so the records below are data.
    reader.headers().map_err(|err| err.to_string())?;
    let mut columns = vec![Vec::new(); indexes.len()];
    // A dense 4 GiB CSV expands ~8x into Option<f64> cells — bound the
    // materialized total before it allocates tens of GB.
    const MAX_CELLS: usize = 1 << 27;
    let mut cells = 0usize;
    for record in reader.records() {
        let record = record.map_err(|err| err.to_string())?;
        cells += indexes.len();
        if cells > MAX_CELLS {
            return Err("the table is too large".into());
        }
        for (slot, index) in indexes.iter().enumerate() {
            let cell = record.get(*index).and_then(parse_cell);
            columns[slot].push(cell);
        }
    }
    Ok(IndexedCsv { columns })
}

fn count_rows(bytes: &[u8]) -> Result<usize, String> {
    let mut reader = csv::ReaderBuilder::new()
        .flexible(true)
        .from_reader(strip_csv_banner(bytes));
    let mut rows = 0;
    for record in reader.records() {
        record.map_err(|err| err.to_string())?;
        rows += 1;
    }
    Ok(rows)
}

fn clean_header(text: &str) -> String {
    text.trim().trim_start_matches('\u{feff}').trim().to_owned()
}

fn parse_cell(text: &str) -> Option<f64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if text.eq_ignore_ascii_case("true") {
        return Some(1.0);
    }
    if text.eq_ignore_ascii_case("false") {
        return Some(0.0);
    }
    text.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_integer_column_keeps_nan_null_instead_of_reporting_zero() {
        let column = column_json("spot_no", true, false, &[Some(3.0), Some(f64::NAN), None]);
        assert_eq!(column["values"], json!([3, null, null]));
    }

    #[test]
    fn a_fractional_value_in_an_integer_column_is_null_not_floored() {
        let column = column_json("spot_no", true, false, &[Some(3.7), Some(-3.7), Some(4.0)]);
        assert_eq!(column["values"], serde_json::json!([null, null, 4]));
    }

    // [req:SK-SFTW-028]
    #[test]
    fn a_corrupt_file_does_not_fail_columns_the_healthy_file_covers() {
        let good = b"energy,x_position\n70.5,1.0\n80.0,2.0\n".to_vec();
        let bad = vec![0xff, 0xfe, 0x00, b'a'];
        let loaded = project_files(
            &[good, bad],
            &["energy".to_owned(), "x_position".to_owned()],
        )
        .unwrap();
        assert_eq!(loaded["rows"], 2);
        assert!(loaded["missing"].as_array().unwrap().is_empty());
    }

    #[test]
    fn an_unreadable_set_of_files_errors_instead_of_a_missing_column_list() {
        let bad = vec![vec![0xff, 0xfe]];
        let err = project_files(&bad, &["energy".to_owned()]).unwrap_err();
        assert!(err.contains("readable"), "{err}");
    }

    #[test]
    fn a_faulted_session_read_is_not_reported_as_missing_columns() {
        let root = std::env::temp_dir().join(format!(
            "scan-kit-cols-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let zip = root.join("sess.zip");
        discover::write_zip(&zip, &[("sess/spot_data.csv", b"energy\n70\n")]).unwrap();
        let mut bytes = std::fs::read(&zip).unwrap();
        let needle = b"energy\n70\n";
        let at = bytes
            .windows(needle.len())
            .position(|window| window == needle)
            .unwrap();
        bytes[at] ^= 1;
        std::fs::write(&zip, bytes).unwrap();
        let err = load_columns(&zip, "sess", &["energy".to_owned()]).unwrap_err();
        assert!(err.contains("could not be read"), "{err}");
        assert!(!err.contains("no session csv contained"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_alias_of_an_integer_concept_stays_integer_typed() {
        // "layer" resolves to the layer_id concept — the dtype must follow
        // the data, not the caller's spelling.
        let files = vec![b"layer,energy\n1,70.5\n2,80.0\n".to_vec()];
        let loaded = project_files(&files, &["layer".to_owned()]).unwrap();
        assert_eq!(loaded["columns"][0]["dtype"], "i32");
    }

    #[test]
    fn a_timestamp_concept_column_keeps_f64_precision() {
        // f32 rounds ms past ~4.7 h — the timestamp concept declares f64.
        let files = vec![b"timestamp,energy\n1e12,70.5\n".to_vec()];
        let loaded = project_files(&files, &["timestamp".to_owned()]).unwrap();
        assert_eq!(loaded["columns"][0]["dtype"], "f64");
        assert_eq!(loaded["columns"][0]["values"][0], json!(1e12));
    }

    #[test]
    fn a_finite_value_past_f32_range_is_f64_not_null() {
        let files = vec![b"energy\n1e40\n".to_vec()];
        let loaded = project_files(&files, &["energy".to_owned()]).unwrap();
        assert_eq!(loaded["columns"][0]["dtype"], "f64");
        assert_eq!(loaded["columns"][0]["values"][0], json!(1e40));
    }

    #[test]
    fn a_derived_sum_without_the_r_prefix_is_not_scaled_to_nanoamps() {
        // G3 names are already nA — the resolved (non-r_) source must not
        // inherit the 1e12 coulombs factor.
        let files = vec![b"ic1_x_strip_sum,ic1_y_strip_sum\n3.0,4.0\n".to_vec()];
        let loaded = project_files(&files, &["ic1_strip_sum".to_owned()]).unwrap();
        assert_eq!(loaded["columns"][0]["values"][0], json!(7.0));
    }

    #[test]
    fn a_derived_sum_on_raw_columns_scales_by_1e12() {
        let files = vec![b"r_ic1_x_strip_sum,r_ic1_y_strip_sum\n3e-12,4e-12\n".to_vec()];
        let loaded = project_files(&files, &["ic1_strip_sum".to_owned()]).unwrap();
        assert_eq!(loaded["columns"][0]["values"][0], json!(7.0));
    }

    #[test]
    fn derived_strip_sum_aliases_reach_the_same_sum() {
        let files = vec![b"r_ic1_x_strip_sum,r_ic1_y_strip_sum
3e-12,4e-12
"
        .to_vec()];
        let requested = vec![
            "ic1_strip_sum".to_owned(),
            "ic1_stripsum".to_owned(),
            "ic1_strip_sum_channel".to_owned(),
            "IC1_STRIPSUM".to_owned(),
        ];
        let loaded = project_files(&files, &requested).unwrap();
        assert!(loaded["missing"].as_array().unwrap().is_empty());
        for column in loaded["columns"].as_array().unwrap() {
            assert_eq!(column["values"][0], json!(7.0), "{column}");
        }
    }

    #[test]
    fn the_zero_fill_check_matches_the_normalized_request() {
        // "ic3_current_B" resolves the same concept as "ic3_current_b" —
        // case must not change seen-vs-missing.
        let files = vec![b"ic3_current_a,energy\n1.0,70.5\n".to_vec()];
        let loaded = project_files(&files, &["ic3_current_B".to_owned()]).unwrap();
        assert!(loaded["missing"].as_array().unwrap().is_empty());
        assert_eq!(loaded["columns"][0]["values"][0], json!(0.0));
    }
}
