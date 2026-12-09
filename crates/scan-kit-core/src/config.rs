//! Configuration form: labels, the map2map field catalog, and the editable tree.

use serde_json::{json, Value};

use crate::xml_dom::{parse_xml, write_xml, Elem};

const INLINE_ATTRS: usize = 2;

pub fn humanize_xml_label(name: &str) -> String {
    let mut text = name.trim();
    if let Some(rest) = text.strip_prefix('@') {
        text = rest;
    }
    let mut rows_suffix = String::new();
    if let Some((head, tail)) = split_suffix(text, " rows)") {
        if let Some(open) = head.rfind(" (") {
            let count = &head[open + 2..];
            if count.chars().all(|ch| ch.is_ascii_digit()) && tail == " rows)" {
                rows_suffix = format!(" ({count} rows)");
                text = head[..open].trim();
            }
        }
    }
    let mut index_suffix = String::new();
    if let Some(open) = text.rfind(" [") {
        if text.ends_with(']') {
            let count = &text[open + 2..text.len() - 1];
            if count.chars().all(|ch| ch.is_ascii_digit()) {
                index_suffix = format!(" [{count}]");
                text = text[..open].trim();
            }
        }
    }
    if text.eq_ignore_ascii_case("value") {
        return format!("Value{index_suffix}{rows_suffix}");
    }
    if text.contains(" / ") {
        let joined = text
            .split(" / ")
            .map(|part| humanize_xml_label(part.trim()))
            .collect::<Vec<_>>()
            .join(" / ");
        return format!("{joined}{rows_suffix}{index_suffix}");
    }
    let parts: Vec<&str> = text.split('_').filter(|part| !part.is_empty()).collect();
    if parts.is_empty() {
        return name.to_owned();
    }
    let humanized = parts
        .iter()
        .enumerate()
        .map(|(index, part)| humanize_token(part, index == 0))
        .collect::<Vec<_>>()
        .join(" ");
    format!("{humanized}{index_suffix}{rows_suffix}")
}

fn split_suffix<'a>(text: &'a str, suffix: &'a str) -> Option<(&'a str, &'a str)> {
    text.strip_suffix(suffix).map(|head| (head, suffix))
}

fn humanize_token(token: &str, is_first: bool) -> String {
    if token.is_empty() {
        return String::new();
    }
    let lower = token.to_ascii_lowercase();
    if let Some(special) = special_token(&lower) {
        return special.to_owned();
    }
    if lower.starts_with('k') && lower.len() > 1 && lower[1..].chars().all(|ch| ch.is_ascii_digit())
    {
        return format!("K{}", &token[1..]);
    }
    if token.chars().all(|ch| ch.is_ascii_uppercase()) && token.chars().count() <= 4 {
        return token.to_owned();
    }
    if !is_first
        && matches!(
            lower.as_str(),
            "a" | "an" | "and" | "at" | "by" | "for" | "in" | "of" | "or" | "per" | "to" | "vs"
        )
    {
        return lower;
    }
    if token.chars().all(|ch| ch.is_ascii_digit()) {
        return token.to_owned();
    }
    let mut chars = token.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::new();
    out.extend(first.to_uppercase());
    out.extend(chars.flat_map(|ch| ch.to_lowercase()));
    out
}

fn special_token(lower: &str) -> Option<&'static str> {
    Some(match lower {
        "ic" => "IC",
        "ic1" => "IC1",
        "ic2" => "IC2",
        "ic3" => "IC3",
        "hcc" => "HCC",
        "mev" => "MeV",
        "mu" => "MU",
        "gp" => "gP",
        "hv" => "HV",
        "mm" => "mm",
        "iso" => "ISO",
        "xml" => "XML",
        "dcs" => "DCS",
        "sc" => "SC",
        "rci" => "RCI",
        "k0" => "K0",
        "k1" => "K1",
        "k2" => "K2",
        "k3" => "K3",
        "k_mu" => "K MU",
        _ => return None,
    })
}

struct Field {
    name: &'static str,
    scope: &'static str,
    role: &'static str,
    note: &'static str,
    site: &'static str,
    units: Option<&'static str>,
}

const FIELDS: &[Field] = &[
    Field { name: "source_to_device_distance_mm", scope: "ion_chamber", role: "effective", note: "denominator of the strip-to-isocenter magnification factor, and the only per-chamber scale knob", site: "ion_chamber.cpp set_mag_factor", units: None },
    Field { name: "source_to_axis_distance_mm", scope: "ion_chamber", role: "overwritten", note: "seeds the magnification factor at parse time, then set_mag_factors replaces it with source_to_isocenter_distance from scan_dose_system.xml", site: "engine::load_configuration, last statement", units: None },
    Field { name: "zero_offset_at_iso_mm", scope: "ion_chamber", role: "effective", note: "added to converted positions at isocenter; not applied to spot sizes", site: "ion_chamber.hpp convert_strips", units: None },
    Field { name: "zero_offset_mm", scope: "ion_chamber", role: "unused", note: "only zero_offset_at_iso_mm is loaded", site: "ion_chamber.cpp set_data", units: None },
    Field { name: "source_to_isocenter_distance", scope: "geometry", role: "effective", note: "numerator of the magnification factor for every ion chamber, overriding each chamber's own source_to_axis_distance_mm", site: "engine.cpp load_system, devices.cpp set_mag_factors", units: None },
    Field { name: "source_to_x_axis_distance", scope: "geometry", role: "validated_only", note: "stored as m_geom.sad_x and bounds-checked, but no code reads it", site: "engine.cpp load_system", units: None },
    Field { name: "source_to_y_axis_distance", scope: "geometry", role: "validated_only", note: "stored as m_geom.sad_y and bounds-checked, but no code reads it", site: "engine.cpp load_system", units: None },
    Field { name: "magnet_axis_to_iso_distance_mm", scope: "scan_magnet", role: "magnet_effective", note: "the magnet's own SAD, used for the tangent term in dose conversions; unaffected by source_to_isocenter_distance", site: "scan_magnet.cpp set_data, engine.cpp get_sad", units: None },
    Field { name: "e0", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "e1", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "e2", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "c1", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "c3", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "d2", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "d4", scope: "gain_conversion", role: "unused", note: "no xmlattr getter anywhere in scan_dose", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "m2", scope: "gain_conversion", role: "unused", note: "parsed but only ever written to the debug log", site: "scan_magnet.cpp sc_gain_conversion", units: None },
    Field { name: "b0", scope: "gain_conversion", role: "unused", note: "stored on volts rows, but cross-coupling reads the kilogauss row", site: "engine.cpp get_cross_correction_factor", units: Some("volts") },
    Field { name: "b1", scope: "gain_conversion", role: "unused", note: "stored on volts rows, but cross-coupling reads the kilogauss row", site: "engine.cpp get_cross_correction_factor", units: Some("volts") },
];

fn lookup<'a>(name: &str, scope: Option<&str>) -> Option<&'a Field> {
    if let Some(scope) = scope {
        if let Some(field) = FIELDS
            .iter()
            .find(|field| field.scope == scope && field.name == name)
        {
            return Some(field);
        }
    }
    let matches: Vec<&Field> = FIELDS.iter().filter(|field| field.name == name).collect();
    if matches.len() == 1 {
        Some(matches[0])
    } else {
        None
    }
}

fn tooltip(name: &str, scope: Option<&str>) -> String {
    let Some(field) = lookup(name, scope) else {
        return String::new();
    };
    let prefix = match field.role {
        "effective" => "Used by map2map",
        "magnet_effective" => "Used by map2map (scan magnet)",
        "overwritten" => "Parsed, then overwritten — no runtime effect",
        "validated_only" => "Range-checked at load, then never read",
        "unused" => "Never read by map2map",
        _ => "map2map",
    };
    format!("{prefix}: {} ({})", field.note, field.site)
}

fn is_dead(elem: &Elem, name: &str) -> bool {
    let Some(field) = FIELDS
        .iter()
        .find(|field| field.scope == elem.name && field.name == name)
    else {
        return false;
    };
    if field.role != "unused" {
        return false;
    }
    match field.units {
        Some(units) => elem
            .attr("units")
            .is_some_and(|value| value.eq_ignore_ascii_case(units)),
        None => true,
    }
}

fn child_is_dead(parent: &Elem, child_tag: &str) -> bool {
    FIELDS.iter().any(|field| {
        field.scope == parent.name && field.name == child_tag && field.role == "unused"
    })
}

pub fn config_form(xml: &str) -> Result<Value, String> {
    let root = parse_xml(xml)?;
    Ok(json!({
        "root": root.name,
        "nodes": build_element(None, &root, &[], &root.name, true),
    }))
}

pub fn apply_form(xml: &str, form: &Value) -> Result<String, String> {
    let mut root = parse_xml(xml)?;
    let nodes = form
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or("form nodes are required")?;
    apply_nodes(&mut root, nodes)?;
    Ok(write_xml(&root))
}

fn apply_nodes(root: &mut Elem, nodes: &[Value]) -> Result<(), String> {
    for node in nodes {
        if let Some(children) = node.get("nodes").and_then(Value::as_array) {
            apply_nodes(root, children)?;
        }
        if let Some(fields) = node.get("fields").and_then(Value::as_array) {
            for field in fields {
                let id = field
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or("field id is required")?;
                let value = field.get("value").map(cell_text).unwrap_or_default();
                write_field(root, id, &value)?;
            }
        }
        if node.get("kind").and_then(Value::as_str) == Some("table") {
            write_table(root, node)?;
        }
    }
    Ok(())
}

/// Stringify a form/table value the way `normalize_options` does — a JSON
/// number or bool writes its text form, null writes empty. Coercing silently
/// to "" would blank the attribute instead.
fn cell_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn write_field(root: &mut Elem, id: &str, value: &str) -> Result<(), String> {
    if !legal_xml_text(value) {
        return Err(format!(
            "value for {id} carries a control character XML cannot represent"
        ));
    }
    let (path, which) = split_id(id)?;
    let elem = root
        .at_mut(&path)
        .ok_or_else(|| format!("missing XML node {id}"))?;
    if let Some(attr) = which.strip_prefix('@') {
        if !valid_name(attr) {
            return Err(format!("bad field id {id}"));
        }
        elem.set_attr(attr, value);
    } else if which == "#text" {
        elem.text = value.to_owned();
    } else {
        // A `#table` id addresses a table node, not a scalar field — writing
        // element text here would silently corrupt the wrong node.
        return Err(format!("bad field id {id}"));
    }
    Ok(())
}

/// XML 1.0 forbids every C0 control but tab/newline/return anywhere in the
/// document — not even as a character reference — so a value carrying one
/// could never be written without corrupting the file for conformant readers.
fn legal_xml_text(value: &str) -> bool {
    value
        .chars()
        .all(|ch| ch as u32 >= 0x20 || matches!(ch, '\t' | '\n' | '\r'))
}

/// XML names admit letters, digits, and `_:.-` — anything else would be
/// written raw into the attribute position and corrupt the document.
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-' | '.'))
}

fn write_table(root: &mut Elem, node: &Value) -> Result<(), String> {
    let id = node
        .get("id")
        .and_then(Value::as_str)
        .ok_or("table id is required")?;
    let (path, _) = split_id(id)?;
    let parent = root
        .at_mut(&path)
        .ok_or_else(|| format!("missing XML table {id}"))?;
    let indices: Vec<usize> = node
        .get("indices")
        .and_then(Value::as_array)
        .ok_or("table indices are required")?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| "table index must be an integer".to_owned())
                .map(|index| index as usize)
        })
        .collect::<Result<_, _>>()?;
    let columns: Vec<&str> = node
        .get("columns")
        .and_then(Value::as_array)
        .ok_or("table columns are required")?
        .iter()
        .map(|value| {
            value
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| valid_name(name))
                .ok_or_else(|| "table column name is required".to_owned())
        })
        .collect::<Result<_, _>>()?;
    let rows = node
        .get("rows")
        .and_then(Value::as_array)
        .ok_or("table rows are required")?;
    if rows.len() != indices.len() {
        return Err("table row count does not match the XML".into());
    }
    // The row tag comes from the table id — the read side emits `path#tag`
    // precisely so a drifted or crafted indices array cannot redefine what a
    // row IS. Deriving it from the first indexed element made that element
    // its own oracle: a single wrong index (or several wrong indices of the
    // same type) passed validation and stamped row attributes onto non-row
    // XML.
    let row_tag = id
        .split_once('#')
        .map(|(_, frag)| frag)
        .filter(|frag| !frag.is_empty() && *frag != "text")
        .map(str::to_owned)
        .ok_or_else(|| format!("table id {id} does not name its row tag"))?;
    if indices
        .first()
        .and_then(|index| parent.children.get(*index))
        .is_none()
    {
        return Err(format!("missing table row in {id}"));
    }
    for (index, row) in indices.iter().zip(rows) {
        let cells = row
            .as_array()
            .ok_or_else(|| "table row must be an array".to_owned())?;
        let child = parent
            .children
            .get_mut(*index)
            .ok_or_else(|| format!("missing table row {index}"))?;
        if child.name != row_tag {
            return Err(format!(
                "table row {index} is a <{}>, expected <{row_tag}> — refusing to write",
                child.name
            ));
        }
        // zip truncates — a cell count drift would silently drop edits or
        // leave stale attribute values while the apply reports success. The
        // read side emits exactly one cell per column, so anything else is a
        // malformed payload, same class as the row-count check above. null
        // already encodes "leave this cell" — length is not the preserve
        // channel.
        if cells.len() != columns.len() {
            return Err(format!(
                "table row {index} carries {} cells for {} columns",
                cells.len(),
                columns.len()
            ));
        }
        for (column, cell) in columns.iter().zip(cells) {
            if cell.is_null() {
                continue;
            }
            let text = cell_text(cell);
            if !legal_xml_text(&text) {
                return Err(format!(
                    "table cell {column} carries a control character XML cannot represent"
                ));
            }
            child.set_attr(column, &text);
        }
    }
    Ok(())
}

fn split_id(id: &str) -> Result<(Vec<usize>, String), String> {
    let (path, which) = if let Some((path, attr)) = id.split_once('@') {
        (path, format!("@{attr}"))
    } else if let Some(path) = id.strip_suffix("#text") {
        (path, "#text".to_owned())
    } else if id.contains("#text") {
        // #text is a suffix, not a prefix: 0#textjunk or 0#text#row are
        // malformed, not text writes.
        return Err(format!("bad field id {id}"));
    } else if let Some((path, _)) = id.split_once('#') {
        (path, String::new())
    } else {
        return Err(format!("bad field id {id}"));
    };
    if path.is_empty() {
        return Ok((Vec::new(), which));
    }
    let indexes = path
        .split('.')
        .map(|part| {
            part.parse::<usize>()
                .map_err(|_| format!("bad field id {id}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((indexes, which))
}

fn path_id(path: &[usize]) -> String {
    path.iter()
        .map(|index| index.to_string())
        .collect::<Vec<_>>()
        .join(".")
}

fn build_element(
    parent: Option<&Elem>,
    elem: &Elem,
    path: &[usize],
    title: &str,
    is_root: bool,
) -> Vec<Value> {
    if elem.children.is_empty() {
        return vec![scalar_node(parent, elem, path, title)];
    }
    let groups = child_groups(elem);
    let sole = sole_group(elem, &groups);
    let has_own = !elem.attrs.is_empty() || (is_root && !elem.text.trim().is_empty());
    if is_root {
        if let Some((tag, indexes, kind)) = sole.as_ref() {
            let mut nodes = Vec::new();
            if has_own {
                nodes.push(attribute_fields(elem, path));
            }
            nodes.extend(place_sole(elem, path, title, tag, indexes, kind));
            return nodes;
        }
    }
    if let Some((tag, indexes, kind)) = sole.as_ref() {
        if !has_own {
            let merged = format!("{title} / {tag}");
            return place_sole(elem, path, &merged, tag, indexes, kind);
        }
        let merged = format!("{title} / {tag}");
        let mut inner = vec![attribute_fields(elem, path)];
        inner.extend(place_sole(elem, path, &merged, tag, indexes, kind));
        return vec![section(&humanize_xml_label(&merged), &inner)];
    }
    let mut inner = Vec::new();
    if has_own {
        inner.push(attribute_fields(elem, path));
    }
    inner.extend(add_groups(elem, path, &groups));
    vec![section(&humanize_xml_label(title), &inner)]
}

fn place_sole(
    elem: &Elem,
    path: &[usize],
    title: &str,
    tag: &str,
    indexes: &[usize],
    kind: &str,
) -> Vec<Value> {
    if kind == "table" {
        let label = humanize_xml_label(&format!("{title} ({} rows)", indexes.len()));
        return vec![table_node(elem, path, tag, indexes, &label)];
    }
    let index = indexes[0];
    let child = &elem.children[index];
    let child_path = child_path(path, index);
    if should_flatten(child) {
        return add_groups(child, &child_path, &child_groups(child));
    }
    build_element(Some(elem), child, &child_path, title, false)
}

fn add_groups(elem: &Elem, path: &[usize], groups: &[(String, Vec<usize>)]) -> Vec<Value> {
    let mut nodes = Vec::new();
    let mut index = 0;
    while index < groups.len() {
        let (tag, indexes) = &groups[index];
        if indexes.len() == 1 && is_simple_scalar(&elem.children[indexes[0]]) {
            let mut fields = Vec::new();
            while index < groups.len() {
                let (batch_tag, batch) = &groups[index];
                if batch.len() != 1 || !is_simple_scalar(&elem.children[batch[0]]) {
                    break;
                }
                fields.push(scalar_field(
                    &elem.children[batch[0]],
                    &child_path(path, batch[0]),
                    batch_tag,
                ));
                index += 1;
            }
            nodes.push(json!({ "kind": "fields", "fields": fields.concat() }));
            continue;
        }
        if use_table(elem, indexes) {
            nodes.push(table_node(
                elem,
                path,
                tag,
                indexes,
                &humanize_xml_label(&format!("{tag} ({} rows)", indexes.len())),
            ));
            index += 1;
            continue;
        }
        if is_homogeneous(elem, indexes) {
            for (offset, child_index) in indexes.iter().enumerate() {
                let child = &elem.children[*child_index];
                let row_title = inline_label(child, tag, offset);
                nodes.push(section(
                    &humanize_xml_label(&row_title),
                    &[attribute_fields(child, &child_path(path, *child_index))],
                ));
            }
            index += 1;
            continue;
        }
        if indexes.len() == 1 && elem.children[indexes[0]].children.is_empty() {
            nodes.push(scalar_node(
                Some(elem),
                &elem.children[indexes[0]],
                &child_path(path, indexes[0]),
                tag,
            ));
            index += 1;
            continue;
        }
        if indexes.len() == 1 {
            let child_index = indexes[0];
            let child = &elem.children[child_index];
            let child_path = child_path(path, child_index);
            let title = sibling_title(child, tag, 0, 1);
            if groups.len() == 1 && should_flatten(child) {
                nodes.extend(add_groups(child, &child_path, &child_groups(child)));
            } else {
                nodes.extend(build_element(Some(elem), child, &child_path, &title, false));
            }
            index += 1;
            continue;
        }
        for (offset, child_index) in indexes.iter().enumerate() {
            let child = &elem.children[*child_index];
            let title = sibling_title(child, tag, offset, indexes.len());
            nodes.extend(build_element(
                Some(elem),
                child,
                &child_path(path, *child_index),
                &title,
                false,
            ));
        }
        index += 1;
    }
    nodes
}

fn section(title: &str, nodes: &[Value]) -> Value {
    let collapsible = nodes.iter().any(|node| {
        matches!(
            node.get("kind").and_then(Value::as_str),
            Some("section" | "table")
        )
    });
    json!({
        "kind": "section",
        "title": title,
        "collapsible": collapsible,
        "nodes": nodes,
    })
}

fn scalar_node(parent: Option<&Elem>, elem: &Elem, path: &[usize], title: &str) -> Value {
    let fields = scalar_field(elem, path, title);
    if fields.len() > 1 || elem.attrs.len() >= INLINE_ATTRS {
        json!({
            "kind": "section",
            "title": humanize_xml_label(&inline_label(elem, &elem.name, 0)),
            "collapsible": false,
            "dead": child_dead_flag(parent, elem),
            "nodes": [{ "kind": "fields", "fields": fields }],
        })
    } else {
        json!({ "kind": "fields", "fields": fields })
    }
}

fn scalar_field(elem: &Elem, path: &[usize], title: &str) -> Vec<Value> {
    if elem.attrs.is_empty() {
        return vec![text_field(elem, path, title)];
    }
    // The text is still a value - emit it like attribute_fields does or a
    // <zero_offset_mm units="mm">0.5</zero_offset_mm> leaf is invisible.
    let mut fields = attribute_list(elem, path);
    if !elem.text.trim().is_empty() {
        fields.push(text_field(elem, path, "value"));
    }
    fields
}

fn text_field(elem: &Elem, path: &[usize], title: &str) -> Value {
    let raw = elem.text.trim();
    json!({
        "id": format!("{}#text", path_id(path)),
        "label": humanize_xml_label(title),
        "kind": value_kind(raw),
        "value": raw,
        "dead": false,
        "tooltip": tooltip(&elem.name, None),
    })
}

fn attribute_fields(elem: &Elem, path: &[usize]) -> Value {
    let mut fields = attribute_list(elem, path);
    if !elem.text.trim().is_empty() {
        fields.push(text_field(elem, path, "value"));
    }
    json!({ "kind": "fields", "fields": fields })
}

fn attribute_list(elem: &Elem, path: &[usize]) -> Vec<Value> {
    elem.attrs
        .iter()
        .map(|(name, value)| {
            json!({
                "id": format!("{}@{name}", path_id(path)),
                "label": humanize_xml_label(name),
                "kind": value_kind(value),
                "value": value,
                "dead": is_dead(elem, name),
                "tooltip": tooltip(name, Some(&elem.name)),
            })
        })
        .collect()
}

fn table_node(elem: &Elem, path: &[usize], tag: &str, indexes: &[usize], title: &str) -> Value {
    let columns = table_columns(elem, indexes);
    let scope = elem.children[indexes[0]].name.clone();
    let column_meta: Vec<Value> = columns
        .iter()
        .map(|name| {
            json!({
                "name": name,
                "label": humanize_xml_label(name),
                "dead": is_dead(&elem.children[indexes[0]], name),
                "tooltip": tooltip(name, Some(&scope)),
            })
        })
        .collect();
    let rows: Vec<Vec<Value>> = indexes
        .iter()
        .map(|index| {
            columns
                .iter()
                .map(|name| match elem.children[*index].attr(name) {
                    Some(value) => json!(value),
                    // null = the row lacks the column; write_table must not
                    // mint an empty attribute onto it.
                    None => Value::Null,
                })
                .collect()
        })
        .collect();
    json!({
        "kind": "table",
        "id": format!("{}#{tag}", path_id(path)),
        "title": title,
        "dead": indexes.iter().all(|index| child_is_dead(elem, &elem.children[*index].name)),
        "indices": indexes,
        "columns": column_meta,
        "rows": rows,
    })
}

fn table_columns(elem: &Elem, indexes: &[usize]) -> Vec<String> {
    let mut names = Vec::new();
    for index in indexes {
        for (name, _) in &elem.children[*index].attrs {
            if !names.iter().any(|have| have == name) {
                names.push(name.clone());
            }
        }
    }
    names
}

fn child_groups(elem: &Elem) -> Vec<(String, Vec<usize>)> {
    let mut groups = Vec::new();
    let mut index = 0;
    while index < elem.children.len() {
        let tag = elem.children[index].name.clone();
        let mut indexes = vec![index];
        index += 1;
        while index < elem.children.len() && elem.children[index].name == tag {
            indexes.push(index);
            index += 1;
        }
        groups.push((tag, indexes));
    }
    groups
}

fn sole_group<'a>(
    elem: &Elem,
    groups: &'a [(String, Vec<usize>)],
) -> Option<(&'a str, &'a [usize], &'static str)> {
    if groups.len() != 1 {
        return None;
    }
    let (tag, indexes) = &groups[0];
    if use_table(elem, indexes) {
        return Some((tag, indexes, "table"));
    }
    if indexes.len() == 1 && !elem.children[indexes[0]].children.is_empty() {
        return Some((tag, indexes, "container"));
    }
    None
}

fn use_table(elem: &Elem, indexes: &[usize]) -> bool {
    is_homogeneous(elem, indexes) && indexes.len() > 2
}

fn is_homogeneous(elem: &Elem, indexes: &[usize]) -> bool {
    indexes.len() >= 2
        && indexes.iter().all(|index| {
            let child = &elem.children[*index];
            child.children.is_empty() && child.text.trim().is_empty() && !child.attrs.is_empty()
        })
}

fn is_simple_scalar(elem: &Elem) -> bool {
    if !elem.children.is_empty() {
        return false;
    }
    let attrs = elem.attrs.len();
    let has_text = !elem.text.trim().is_empty();
    if attrs == 0 {
        return has_text;
    }
    !has_text && attrs <= INLINE_ATTRS
}

fn should_flatten(elem: &Elem) -> bool {
    elem.attrs.is_empty()
        && elem.text.trim().is_empty()
        && !elem.children.is_empty()
        && child_groups(elem).len() != 1
}

fn sibling_title(elem: &Elem, tag: &str, index: usize, group_len: usize) -> String {
    if let Some(name) = device_name(elem) {
        return name.to_owned();
    }
    if group_len == 1 {
        tag.to_owned()
    } else {
        format!("{tag} [{}]", index + 1)
    }
}

fn device_name(elem: &Elem) -> Option<&str> {
    let device = elem.child("device")?;
    if !device.children.is_empty() || !device.text.trim().is_empty() {
        return None;
    }
    device.attr("name").filter(|name| !name.is_empty())
}

fn inline_label(elem: &Elem, tag: &str, index: usize) -> String {
    for key in ["name", "in_units", "units", "min_energy", "out_units"] {
        if let Some(value) = elem.attr(key) {
            if !value.is_empty() {
                return format!("{tag} ({value})");
            }
        }
    }
    format!("{tag} [{}]", index + 1)
}

fn child_path(path: &[usize], index: usize) -> Vec<usize> {
    let mut next = path.to_vec();
    next.push(index);
    next
}

fn child_dead_flag(parent: Option<&Elem>, elem: &Elem) -> bool {
    parent.is_some_and(|parent| child_is_dead(parent, &elem.name))
}

fn value_kind(raw: &str) -> &'static str {
    let text = raw.trim();
    if text.is_empty() {
        return "string";
    }
    if text.eq_ignore_ascii_case("true") || text.eq_ignore_ascii_case("false") {
        return "bool";
    }
    let lower = text.to_ascii_lowercase();
    if !lower.contains('.') && !lower.contains('e') && text.parse::<i64>().is_ok() {
        return "int";
    }
    if text.parse::<f64>().is_ok() {
        "float"
    } else {
        "string"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // [req:SK-SFTW-045]
    #[test]
    fn a_form_field_cannot_inject_xml_attribute_names() {
        // The `@name` suffix lands raw in the emitted document — names
        // outside the XML charset must be rejected.
        let xml = "<r><a/></r>";
        assert!(apply_form(
            xml,
            &json!({"nodes":[{"kind":"fields","fields":[
                {"id": "0@x\" injected=\"y", "value": "1"}
            ]}]})
        )
        .is_err());
        assert!(apply_form(
            xml,
            &json!({"nodes":[{"kind":"fields","fields":[
                {"id": "0@x", "value": "1"}
            ]}]})
        )
        .is_ok());
    }

    #[test]
    fn a_form_value_cannot_write_xml_illegal_control_characters() {
        // XML 1.0 forbids C0 controls anywhere in the document, so scan-kit
        // writing one would mint a file conformant readers (the dose engine)
        // reject outright while scan-kit itself keeps opening it.
        let xml = "<r><a x=\"1\"/></r>";
        assert!(apply_form(
            xml,
            &json!({"nodes":[{"kind":"fields","fields":[
                {"id": "0@x", "value": "0.5\u{1}"}
            ]}]})
        )
        .is_err());
        // \t \n \r are legal and now travel as references — they pass.
        assert!(apply_form(
            xml,
            &json!({"nodes":[{"kind":"fields","fields":[
                {"id": "0@x", "value": "0.5\t"}
            ]}]})
        )
        .is_ok());
    }

    #[test]
    fn a_table_cell_cannot_write_xml_illegal_control_characters() {
        let xml = "<t><row a=\"1\"/></t>";
        let node = json!({
            "id": "#row", "indices": [0],
            "columns": [{"name": "a"}],
            "rows": [["x\u{b}"]],
        });
        let mut root = crate::xml_dom::parse_xml(xml).unwrap();
        assert!(write_table(&mut root, &node).is_err());
    }

    #[test]
    fn a_table_write_refuses_a_cell_count_drift() {
        // zip truncates: extra cells would silently drop, missing cells
        // would leave stale attributes — both while reporting success.
        let xml = "<t><row a=\"1\" b=\"2\"/></t>";
        let extra = json!({
            "id": "#row", "indices": [0],
            "columns": [{"name": "a"}, {"name": "b"}],
            "rows": [["9", "8", "7"]],
        });
        let mut root = crate::xml_dom::parse_xml(xml).unwrap();
        assert!(write_table(&mut root, &extra).is_err());
        let missing = json!({
            "id": "#row", "indices": [0],
            "columns": [{"name": "a"}, {"name": "b"}],
            "rows": [["9"]],
        });
        assert!(write_table(&mut root, &missing).is_err());
        // null inside an exact-length row still means "leave this cell".
        let exact = json!({
            "id": "#row", "indices": [0],
            "columns": [{"name": "a"}, {"name": "b"}],
            "rows": [["9", null]],
        });
        assert!(write_table(&mut root, &exact).is_ok());
    }

    #[test]
    fn a_table_write_refuses_a_row_index_that_is_not_a_row_element() {
        // A drifted index would stamp row attributes onto a header element.
        let xml = "<t><hdr/><row a=\"1\"/><row a=\"2\"/></t>";
        let node = json!({
            "id": "#row", "indices": [0, 1],
            "columns": [{"name": "a"}],
            "rows": [["9"], ["8"]],
        });
        let mut root = crate::xml_dom::parse_xml(xml).unwrap();
        assert!(write_table(&mut root, &node).is_err());
        // A single wrong index — or repeated wrong indices of the same wrong
        // type — must fail too: the first-index oracle accepted both because
        // the first element defined the expected tag itself.
        let single = json!({
            "id": "#row", "indices": [0],
            "columns": [{"name": "a"}],
            "rows": [["9"]],
        });
        assert!(write_table(&mut root, &single).is_err());
        let homogeneous = json!({
            "id": "#row", "indices": [0, 0],
            "columns": [{"name": "a"}],
            "rows": [["9"], ["8"]],
        });
        assert!(write_table(&mut root, &homogeneous).is_err());
        let tagless = json!({
            "id": "#", "indices": [1],
            "columns": [{"name": "a"}],
            "rows": [["9"]],
        });
        assert!(write_table(&mut root, &tagless).is_err());
        let ok = json!({
            "id": "#row", "indices": [1, 2],
            "columns": [{"name": "a"}],
            "rows": [["9"], ["8"]],
        });
        write_table(&mut root, &ok).unwrap();
        assert_eq!(root.children[1].attr("a"), Some("9"));
    }

    #[test]
    fn labels_match_the_python_catalog() {
        assert_eq!(humanize_xml_label("min_energy"), "Min Energy");
        assert_eq!(humanize_xml_label("@max_energy"), "Max Energy");
        assert_eq!(
            humanize_xml_label("beam_sigma_conversions"),
            "Beam Sigma Conversions"
        );
        assert_eq!(
            humanize_xml_label("source_to_device_distance_mm"),
            "Source to Device Distance mm"
        );
        assert_eq!(humanize_xml_label("ion_chamber [2]"), "Ion Chamber [2]");
        assert_eq!(
            humanize_xml_label("beam_sigma_conversions (89 rows)"),
            "Beam Sigma Conversions (89 rows)"
        );
        assert_eq!(
            humanize_xml_label("internal / channel (4 rows)"),
            "Internal / Channel (4 rows)"
        );
        assert_eq!(humanize_xml_label("K0"), "K0");
        assert_eq!(
            humanize_xml_label("ion_chamber / gain_conversions"),
            "Ion Chamber / Gain Conversions"
        );
    }

    #[test]
    fn three_attribute_rows_become_a_table_and_a_device_name_is_the_title() {
        let xml = r#"
            <devices>
              <ion_chamber>
                <device name="IC_1_X"/>
                <zero_offset_mm>1</zero_offset_mm>
                <beam_sigma_conversions min_energy="70" K0="1"/>
                <beam_sigma_conversions min_energy="80" K0="2"/>
                <beam_sigma_conversions min_energy="90" K0="3"/>
              </ion_chamber>
            </devices>
        "#;
        let form = config_form(xml).unwrap();
        let text = form.to_string();
        assert!(text.contains("IC_1_X"));
        assert!(text.contains("\"kind\":\"table\""));
        let edited = apply_form(
            xml,
            &json!({
                "nodes": [{
                    "kind": "table",
                    "id": find_table_id(&form),
                    "indices": find_indices(&form),
                    "columns": [{"name": "K0"}],
                    "rows": [["9"], ["8"], ["7"]]
                }]
            }),
        )
        .unwrap();
        assert!(edited.contains("K0=\"9\""));
        assert!(edited.contains("K0=\"7\""));
    }

    fn find_table_id(form: &Value) -> String {
        fn walk(node: &Value) -> Option<String> {
            if node.get("kind").and_then(Value::as_str) == Some("table") {
                return node.get("id").and_then(Value::as_str).map(str::to_owned);
            }
            for child in node
                .get("nodes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(found) = walk(child) {
                    return Some(found);
                }
            }
            None
        }
        walk(form).unwrap()
    }

    fn find_indices(form: &Value) -> Value {
        fn walk(node: &Value) -> Option<Value> {
            if node.get("kind").and_then(Value::as_str) == Some("table") {
                return node.get("indices").cloned();
            }
            for child in node
                .get("nodes")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(found) = walk(child) {
                    return Some(found);
                }
            }
            None
        }
        walk(form).unwrap()
    }

    #[test]
    fn a_table_id_rejected_as_a_scalar_field() {
        let blank = || Elem {
            name: String::new(),
            attrs: Vec::new(),
            text: String::new(),
            children: Vec::new(),
        };
        let mut root = blank();
        root.children.push(Elem {
            name: "table".into(),
            ..blank()
        });
        let err = write_field(&mut root, "0#beam_sigma_conversions", "x").unwrap_err();
        assert!(err.contains("bad field id"), "{err}");
        let err = write_field(&mut root, "0#bogus", "x").unwrap_err();
        assert!(err.contains("bad field id"), "{err}");
        // #text is an exact suffix — prefix-permissive parsing used to treat
        // these as text writes.
        for malformed in ["0#textjunk", "0#text#row", "0#text#text"] {
            let err = write_field(&mut root, malformed, "x").unwrap_err();
            assert!(err.contains("bad field id"), "{malformed}: {err}");
        }
    }
}
