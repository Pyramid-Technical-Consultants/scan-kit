//! Plan Runner status: what the operator may press, and how live IO is shown.
//!
//! The WebSocket session that talks to an RCI lives in scan-kit-io.

use serde_json::{json, Value};

pub const STATE: &str = "rci/rci_controller/state";
pub const PROGRESS: &str = "rci/rci_controller/progress";
pub const POINT_PROGRESS: &str = "rci/rci_controller/point_progress";
pub const CONTROL_POINT_INDEX: &str = "rci/rci_controller/control_point_index";
pub const CONTROL_POINT_COUNT: &str = "rci/rci_controller/control_point_count";
pub const POINT_ENERGY: &str = "rci/rci_controller/point_energy";
pub const POINT_LAYER_ID: &str = "rci/rci_controller/point_layer_id";
pub const TIME_ELAPSED: &str = "rci/rci_controller/time_elapsed";
pub const TREATMENT_ACTIVE: &str = "rci/rci_controller/treatment_active";
pub const READY_PERMIT: &str = "rci/rci_controller/ready_permit";
pub const READY_PERMIT_REASON: &str = "rci/rci_controller/ready_permit/revoke_reason";
pub const POINTS_VALID: &str = "rci/rci_controller/points_valid";
pub const POINTS_LOAD_STATE: &str = "rci/control_point_table/points_load_state";
pub const POINTS_UPLOAD: &str = "rci/control_point_table/points_upload";
pub const POINTS_UPLOAD_TARGET: &str = "rci/control_point_table/points_upload/target";
pub const START_BUTTON: &str = "rci/rci_controller/start_button";
pub const PAUSE_BUTTON: &str = "rci/rci_controller/pause_button";
pub const STOP_BUTTON: &str = "rci/rci_controller/stop_button";
pub const RESET_BUTTON: &str = "rci/rci_controller/reset_button";
pub const COMBINED_STATE: &str = "rci/map_manager/combined_state";
pub const COMBINED_POINTS_OK: &str = "rci/map_manager/combined_points_ok";
pub const COMBINED_START_PERMIT: &str = "rci/map_manager/combined_start_permit";
pub const COMBINED_STOP_PERMIT: &str = "rci/map_manager/combined_stop_permit";
pub const SESSION_DIRECTORY: &str = "admin/storage/session/directory";
pub const DEFAULT_CONTROL_POINTS: &str = "/root/config/control/control_points.csv";
pub const DEFAULT_SESSION_ROOT: &str = "/root/reports/session";
pub const LOAD_STATE_SUCCESS: i64 = 2;

pub const STATUS_PATHS: &[&str] = &[
    STATE,
    PROGRESS,
    POINT_PROGRESS,
    CONTROL_POINT_INDEX,
    CONTROL_POINT_COUNT,
    POINT_ENERGY,
    POINT_LAYER_ID,
    TIME_ELAPSED,
    TREATMENT_ACTIVE,
    READY_PERMIT,
    READY_PERMIT_REASON,
    POINTS_VALID,
    POINTS_LOAD_STATE,
    COMBINED_START_PERMIT,
    COMBINED_STOP_PERMIT,
    COMBINED_STATE,
    COMBINED_POINTS_OK,
];

pub fn field_subscribe_key(io_path: &str) -> String {
    let seg = io_path.trim_matches('/');
    if seg.is_empty() {
        return "/value".into();
    }
    if seg.ends_with("/value") {
        format!("/{seg}")
    } else {
        format!("/{seg}/value")
    }
}

pub fn parse_host(host: &str) -> Result<String, String> {
    let text = host.trim();
    if text.is_empty() {
        return Err("Enter an IP address or hostname.".into());
    }
    let authority = if let Some((_, rest)) = text.split_once("://") {
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        if authority.is_empty() {
            // Never echo the input — it may carry user:password@ userinfo.
            return Err("Invalid host - enter an IP address or hostname.".into());
        }
        authority.rsplit('@').next().unwrap_or(authority)
    } else {
        // Strip userinfo the same way the :// branch does.
        text.split(['/', '?', '#'])
            .next()
            .unwrap_or(text)
            .rsplit('@')
            .next()
            .unwrap_or(text)
    };
    if authority.is_empty()
        || authority
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte == b' ')
        || !valid_authority_port(authority)
    {
        return Err("Invalid host - enter an IP address or hostname.".into());
    }
    Ok(authority.to_owned())
}

/// A `:` port separator must carry digits — `host:abc` or `host:` would
/// sail into the request target verbatim. Bare IPv6 keeps its colons, but
/// only a real literal may carry them; `name:port` and `[v6]:port` carry a
/// port to check, and `name` must be non-empty.
fn valid_authority_port(authority: &str) -> bool {
    let port = if let Some(rest) = authority.strip_prefix('[') {
        let Some(close) = rest.find(']').filter(|close| *close > 0) else {
            return false;
        };
        match rest[close + 1..].strip_prefix(':') {
            Some(port) => port,
            None => return rest[close + 1..].is_empty(),
        }
    } else if authority.matches(':').count() == 1 {
        // `name:port` — `:80` has digits but no host to dial.
        match authority.rsplit_once(':') {
            Some((name, port)) if !name.is_empty() => port,
            _ => return false,
        }
    } else if authority.contains(':') {
        // A multi-colon authority is a bare IPv6 literal or garbage —
        // `host:80:90` would bracket into `[host:80:90]:80` downstream.
        return authority.parse::<std::net::Ipv6Addr>().is_ok();
    } else {
        return true;
    };
    !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit())
}

pub fn normalize_host(host: &str) -> Result<String, String> {
    let host = parse_host(host)?;
    let bracketed = if host.matches(':').count() > 1 && !host.starts_with('[') {
        // An IPv6 literal needs brackets in a URL authority — one that
        // already wears them must not get a second pair.
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    // [::1]:8080 keeps its port; a bare [::1] still needs one — every
    // consumer parses host:port.
    if bracketed.starts_with('[') && !bracketed.contains("]:") {
        Ok(format!("{bracketed}:80"))
    } else if bracketed.contains(':') {
        Ok(bracketed)
    } else {
        Ok(format!("{bracketed}:80"))
    }
}

/// A request-target part: no control bytes or space (header injection), no
/// `?#%` or `\` (URL syntax the hand-rolled client would send verbatim — a
/// backslash also hides a `..` segment from the '/' split), and no `..`
/// segment (traversal out of the /io prefix or the device root).
fn clean_path_part(part: &str) -> bool {
    !part.bytes().any(|byte| {
        byte.is_ascii_control() || byte == b' ' || matches!(byte, b'?' | b'#' | b'%' | b'\\')
    }) && !part.split('/').any(|segment| segment == "..")
}

pub fn io_url(host: &str, path: &str, file_name: &str) -> Result<String, String> {
    // Both parts land verbatim in the HTTP request line — device-supplied
    // text with CR/LF or a space would inject headers past it.
    for part in [path, file_name] {
        if !clean_path_part(part) {
            return Err(format!("invalid device path: {part:?}"));
        }
    }
    let base = format!("http://{}/io", normalize_host(host)?);
    let path = path.trim_matches('/');
    if path.is_empty() {
        Ok(format!("{base}/{file_name}"))
    } else {
        Ok(format!("{base}/{path}/{file_name}"))
    }
}

pub fn device_file_url(host: &str, device_path: &str) -> Result<String, String> {
    // The path lands verbatim in the HTTP request line — device-supplied
    // text with CR/LF or a space would inject headers past it.
    if !clean_path_part(device_path) {
        return Err(format!("invalid device path: {device_path:?}"));
    }
    let path = if device_path.starts_with('/') {
        device_path.to_owned()
    } else {
        format!("/{device_path}")
    };
    Ok(format!("http://{}{path}", normalize_host(host)?))
}

pub fn unwrap_io(value: &Value) -> &Value {
    match value {
        Value::Array(items) if !items.is_empty() => unwrap_io(&items[0]),
        other => other,
    }
}

pub fn io_bool(value: &Value) -> bool {
    match unwrap_io(value) {
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().unwrap_or(0.0) != 0.0,
        Value::String(text) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "true" | "1" | "yes" | "granted"
        ),
        _ => false,
    }
}

pub fn io_number(value: &Value) -> Option<f64> {
    match unwrap_io(value) {
        Value::Number(number) => number.as_f64(),
        Value::String(text) if !text.trim().is_empty() => text.trim().parse().ok(),
        _ => None,
    }
}

pub fn io_text(value: &Value) -> String {
    match unwrap_io(value) {
        Value::Null => String::new(),
        Value::String(text) => text.trim().to_owned(),
        Value::Number(number) => number.to_string(),
        Value::Bool(flag) => flag.to_string(),
        other => other.to_string(),
    }
}

pub fn progress_percent(value: &Value) -> Option<f64> {
    let number = io_number(value)?;
    if (0.0..=1.0).contains(&number) {
        Some(number * 100.0)
    } else {
        Some(number)
    }
}

pub fn control_enables(status: &Value, connected: bool) -> Value {
    if !connected {
        return json!({"start": false, "pause": false, "stop": false, "reset": false});
    }
    let state = io_text(&status[STATE]).to_ascii_lowercase();
    let running = matches!(state.as_str(), "dosing" | "active" | "running");
    let paused = state == "paused";
    json!({
        "start": io_bool(&status[READY_PERMIT]) && !running,
        "pause": running,
        "stop": running || paused,
        "reset": !running,
    })
}

pub fn point_fraction(status: &Value) -> String {
    match (
        display_count(&status[CONTROL_POINT_INDEX]),
        display_count(&status[CONTROL_POINT_COUNT]),
    ) {
        (Some(index), Some(count)) => format!("{index} / {count}"),
        _ => "—".into(),
    }
}

pub fn format_energy(value: &Value) -> String {
    match io_number(value) {
        Some(number) => format!("{number:.2} MeV"),
        None => {
            let raw = unwrap_io(value);
            if raw.is_null() || io_text(raw).is_empty() {
                "—".into()
            } else {
                io_text(raw)
            }
        }
    }
}

pub fn format_elapsed(value: &Value) -> String {
    let Some(mut seconds) = io_number(value) else {
        let raw = unwrap_io(value);
        return if raw.is_null() || io_text(raw).is_empty() {
            "—".into()
        } else {
            io_text(raw)
        };
    };
    if seconds < 0.0 {
        seconds = 0.0;
    }
    if seconds < 60.0 {
        return format!("{seconds:.1} s");
    }
    if !(seconds.is_finite() && seconds < 1e9) {
        return "—".to_owned();
    }
    let total = seconds as u64;
    let hours = total / 3600;
    let minutes = (total % 3600) / 60;
    let secs = total % 60;
    if hours > 0 {
        format!("{hours}:{minutes:02}:{secs:02}")
    } else {
        format!("{minutes}:{secs:02}")
    }
}

pub fn coach_message(connected: bool, has_plan: bool, status: &Value) -> String {
    if !connected {
        return "Enter the RCI IP and click Connect.".into();
    }
    let state = io_text(&status[STATE]).to_ascii_lowercase();
    if matches!(state.as_str(), "dosing" | "active" | "running") {
        return "Running — Pause or Stop if you need to halt.".into();
    }
    if state == "paused" {
        return "Paused. Start to resume, or Stop.".into();
    }
    if matches!(state.as_str(), "fault" | "error") {
        return "Controller fault. Check the RCI, then Reset.".into();
    }
    if state == "completed" {
        return "Run complete. Browse a zip name, then Download.".into();
    }
    if !has_plan {
        return "Connected. Browse to an input_map.csv, then upload it.".into();
    }
    if !io_bool(&status[POINTS_VALID]) && !io_bool(&status[COMBINED_POINTS_OK]) {
        return "CSV selected. Click Upload to RCI to load the plan.".into();
    }
    if io_bool(&status[READY_PERMIT]) {
        return "Start is enabled. Press Start when you are ready to run.".into();
    }
    let reason = io_text(&status[READY_PERMIT_REASON]);
    if !reason.is_empty() {
        return format!("Waiting for ready permit: {reason}");
    }
    "Plan is on the controller. Waiting for the RCI ready permit.".into()
}

pub fn runner_view(status: &Value, connected: bool, has_plan: bool) -> Value {
    let state = io_text(&status[STATE]);
    let combined = unwrap_io(&status[COMBINED_STATE]);
    let mut parts = Vec::new();
    if !combined.is_null() && !io_text(combined).is_empty() && combined != &Value::Bool(false) {
        parts.push(format!("Map manager: {}", io_text(combined)));
    }
    if io_bool(&status[TREATMENT_ACTIVE]) {
        parts.push("Treatment active".into());
    }
    let subtitle = if !connected {
        "Connect, upload a plan, then press Start"
    } else if parts.is_empty() {
        "Waiting for live status"
    } else {
        ""
    };
    let live = status.as_object().is_some_and(|map| !map.is_empty());
    let points = if !live {
        "—"
    } else if io_bool(&status[POINTS_VALID]) || io_bool(&status[COMBINED_POINTS_OK]) {
        "Valid"
    } else {
        "Invalid"
    };
    let permit = if !live {
        "—"
    } else if io_bool(&status[READY_PERMIT]) {
        "Granted"
    } else {
        "Held"
    };
    json!({
        "connected": connected,
        "state": if state.is_empty() { "—".into() } else { state.to_ascii_uppercase() },
        "combined_state": io_text(combined),
        "subtitle": if subtitle.is_empty() { parts.join("  ·  ") } else { subtitle.into() },
        "progress": progress_percent(&status[PROGRESS]),
        "point_progress": progress_percent(&status[POINT_PROGRESS]),
        "point": point_fraction(status),
        "energy": format_energy(&status[POINT_ENERGY]),
        "layer": display_count(&status[POINT_LAYER_ID]).unwrap_or_else(|| "—".into()),
        "elapsed": format_elapsed(&status[TIME_ELAPSED]),
        "permit": permit,
        "points": points,
        "enables": control_enables(status, connected),
        "coach": coach_message(connected, has_plan, status),
    })
}

/// A session download is a local .zip path; remote folders are gone — the
/// capture reads live device tables instead of an on-disk session tree.
pub fn session_zip_dest(dest: &str) -> Option<String> {
    let dest = dest.trim();
    // A bare filename resolves against the process CWD - a saved session
    // must name a real directory or the file lands where nobody looks.
    // Both separator spellings count; Path::parent would read a Windows
    // path as one filename on a Unix build. The absolute gate is host
    // semantics on purpose: `D:/out` is CWD-relative on a Unix host, and
    // accepting it would write exactly the ambient-CWD file this refuses.
    let no_dir = !dest.contains('/') && !dest.contains('\\');
    if dest.is_empty()
        || dest.starts_with("/root/")
        || !dest.to_ascii_lowercase().ends_with(".zip")
        || no_dir
        || !std::path::Path::new(dest).is_absolute()
    {
        return None;
    }
    Some(dest.to_owned())
}

pub fn default_session_zip_path(current: &str, last_folder: &str, session_id: &str) -> String {
    let stem = session_id.trim();
    let stem = if crate::session::valid_session_id(stem) {
        stem
    } else {
        "session"
    };
    let name = format!("{stem}.zip");
    let current = current.trim();
    let folder = last_folder.trim();
    if current.to_ascii_lowercase().ends_with(".zip") {
        return current.to_owned();
    }
    if !current.is_empty() {
        return join_folder(current, &name);
    }
    join_folder(folder, &name)
}

pub fn session_download_hint(session_id: &str) -> String {
    let id = session_id.trim();
    if id.is_empty() {
        "Captures the last session's live device tables into a zip.".into()
    } else {
        format!("Captures session {id} — live tables from the RCI and its devices.")
    }
}

pub fn control_button(action: &str) -> Result<&'static str, String> {
    match action {
        "start" => Ok(START_BUTTON),
        "pause" => Ok(PAUSE_BUTTON),
        "stop" => Ok(STOP_BUTTON),
        "reset" => Ok(RESET_BUTTON),
        _ => Err(format!("unknown run action {action}")),
    }
}

fn display_count(value: &Value) -> Option<String> {
    let raw = unwrap_io(value);
    if raw.is_null() || io_text(raw).is_empty() {
        return None;
    }
    match io_number(raw) {
        Some(number) if number.fract() == 0.0 && number.abs() < 1e15 => {
            Some(format!("{}", number as i64))
        }
        Some(_) => Some(io_text(raw)),
        None => Some(io_text(raw)),
    }
}

fn join_folder(folder: &str, name: &str) -> String {
    if folder.is_empty() {
        return name.to_owned();
    }
    let folder = folder.trim_end_matches(['/', '\\']);
    if folder.contains('\\') {
        format!("{folder}\\{name}")
    } else {
        format!("{folder}/{name}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts_drop_the_browser_path_and_gain_port_80() {
        assert_eq!(parse_host("192.168.100.184").unwrap(), "192.168.100.184");
        assert_eq!(
            parse_host("http://192.168.100.184/io/").unwrap(),
            "192.168.100.184"
        );
        assert_eq!(
            parse_host("http://192.168.100.184:8080/io/").unwrap(),
            "192.168.100.184:8080"
        );
        assert_eq!(normalize_host("192.168.1.1").unwrap(), "192.168.1.1:80");
        assert_eq!(
            io_url("10.0.0.1", "admin/version", "value.json").unwrap(),
            "http://10.0.0.1:80/io/admin/version/value.json"
        );
        assert_eq!(
            device_file_url("10.0.0.1", "/root/config/control_points.csv").unwrap(),
            "http://10.0.0.1:80/root/config/control_points.csv"
        );
        assert_eq!(field_subscribe_key("admin/version"), "/admin/version/value");
    }

    #[test]
    fn device_text_cannot_inject_into_the_request_line() {
        for bad in ["/a\r\nInjected: 1", "/a\n\nGET /x", "/a b", "/a\u{7}"] {
            assert!(device_file_url("10.0.0.1", bad).is_err(), "{bad:?}");
            assert!(io_url("10.0.0.1", bad, "value.json").is_err(), "{bad:?}");
        }
        for bad in ["10.0.0.1\r\nX: 1", "10.0 .0.1", "10.0.0.1\u{7}"] {
            assert!(parse_host(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn pairs_unwrap_and_progress_scales_a_fraction() {
        assert_eq!(unwrap_io(&json!([[true, 1.0], [false, 2.0]])), &json!(true));
        assert_eq!(progress_percent(&json!(0.25)), Some(25.0));
        assert_eq!(progress_percent(&json!(45.0)), Some(45.0));
        assert_eq!(progress_percent(&json!([0.4, 99.0])), Some(40.0));
        assert_eq!(point_fraction(&json!({})), "—");
        assert_eq!(
            point_fraction(&json!({CONTROL_POINT_INDEX: 3, CONTROL_POINT_COUNT: 7600})),
            "3 / 7600"
        );
        assert!(io_bool(&json!("granted")));
        assert!(!io_bool(&json!("false")));
        assert_eq!(io_number(&json!([226.5, 1.0])), Some(226.5));
        assert_eq!(format_energy(&json!([226.5, 1.0])), "226.50 MeV");
        assert_eq!(format_elapsed(&json!(12.3)), "12.3 s");
        assert_eq!(format_elapsed(&json!([75.2, 1.0])), "1:15");
        assert_eq!(format_elapsed(&json!(3725)), "1:02:05");
    }

    #[test]
    fn start_follows_the_permit_and_a_run_locks_reset() {
        let ready = json!({READY_PERMIT: true});
        assert_eq!(control_enables(&ready, true)["start"], true);
        let dosing = json!({STATE: "dosing", READY_PERMIT: true, POINTS_VALID: true});
        let enables = control_enables(&dosing, true);
        assert_eq!(enables["start"], false);
        assert_eq!(enables["pause"], true);
        assert_eq!(enables["reset"], false);
        let paused = json!({STATE: ["paused", 1.0], READY_PERMIT: [true, 1.0]});
        let enables = control_enables(&paused, true);
        assert_eq!(enables["start"], true);
        assert_eq!(enables["stop"], true);
        assert!(control_enables(&json!({}), false)["start"] == false);
    }

    #[test]
    fn the_coach_names_the_next_action() {
        assert!(coach_message(false, false, &json!({})).contains("Connect"));
        assert!(coach_message(true, false, &json!({})).contains("Browse"));
        assert!(coach_message(true, true, &json!({POINTS_VALID: false})).contains("Upload"));
        assert!(
            coach_message(true, true, &json!({POINTS_VALID: true, READY_PERMIT: true}))
                .contains("Start is enabled")
        );
        assert!(coach_message(true, true, &json!({STATE: "dosing"})).starts_with("Running"));
        assert!(coach_message(true, true, &json!({STATE: "completed"})).contains("Download"));
        assert!(coach_message(
            true,
            true,
            &json!({POINTS_VALID: true, READY_PERMIT: false, READY_PERMIT_REASON: ["Door open", 1.0]})
        )
        .contains("Door open"));
        #[cfg(windows)]
        assert_eq!(
            session_zip_dest(r"C:\data\abc.zip").unwrap(),
            r"C:\data\abc.zip"
        );
        #[cfg(not(windows))]
        assert_eq!(session_zip_dest("/data/abc.zip").unwrap(), "/data/abc.zip");
        assert!(session_zip_dest("/root/reports/session/abc").is_none());
        assert!(session_zip_dest(r"C:\data\abc").is_none());
        assert_eq!(default_session_zip_path("", "", ""), "session.zip");
        assert_eq!(default_session_zip_path("", "", "2131"), "2131.zip");
        assert_eq!(
            default_session_zip_path(r"C:\data", r"C:\folder", "42"),
            r"C:\data\42.zip"
        );
        assert!(session_download_hint("42").contains("42"));
        assert!(!session_download_hint("").contains("session "));
    }

    // [req:SK-SFTW-016] [req:SK-CYB-002]
    #[test]
    fn parse_host_strips_bare_userinfo_like_the_scheme_form() {
        assert_eq!(
            parse_host("user:pass@10.0.0.1:8500").unwrap(),
            "10.0.0.1:8500"
        );
        assert_eq!(parse_host("user@host").unwrap(), "host");
    }

    #[test]
    fn a_bare_filename_is_not_a_zip_dest() {
        // "session.zip" resolves against the process CWD - the saved file
        // must name a real directory.
        assert!(session_zip_dest("session.zip").is_none());
        // The positive case is host-absolute: a drive path on Windows, a
        // root path elsewhere — `D:/out` is CWD-relative on a Unix host.
        #[cfg(windows)]
        assert!(session_zip_dest("D:/out/session.zip").is_some());
        #[cfg(not(windows))]
        assert!(session_zip_dest("/out/session.zip").is_some());
    }

    #[test]
    fn a_bracketed_ipv6_host_stays_bracketed() {
        // Brackets alone are not a usable authority — the port is required.
        assert_eq!(normalize_host("[::1]").unwrap(), "[::1]:80");
        assert_eq!(normalize_host("::1").unwrap(), "[::1]:80");
        assert_eq!(normalize_host("[::1]:8080").unwrap(), "[::1]:8080");
    }

    #[test]
    fn a_non_numeric_or_empty_port_is_rejected() {
        for bad in [
            "host:abc",
            "host:",
            "10.0.0.1:http",
            "http://host:abc/io",
            "[::1]:",
            "[::1]:abc",
            "[::1]x",
            "[::1",
            "[]",
            "[]:80",
            // Digits but no host, and multi-colon text that is not IPv6.
            ":80",
            ":8080",
            "host:80:90",
            "1::2::3",
            // A zone id is not a valid URL authority either.
            "fe80::1%eth0",
        ] {
            assert!(parse_host(bad).is_err(), "{bad:?}");
            assert!(normalize_host(bad).is_err(), "{bad:?}");
        }
        // Ports that already worked keep working, IPv6 included.
        assert_eq!(normalize_host("host:8080").unwrap(), "host:8080");
        assert_eq!(normalize_host("host").unwrap(), "host:80");
        assert_eq!(normalize_host("[::1]:8080").unwrap(), "[::1]:8080");
        assert_eq!(normalize_host("::1").unwrap(), "[::1]:80");
        assert_eq!(normalize_host("::1:8080").unwrap(), "[::1:8080]:80");
        assert_eq!(normalize_host("2001:db8::1").unwrap(), "[2001:db8::1]:80");
        assert_eq!(
            normalize_host("192.168.1.1:9100").unwrap(),
            "192.168.1.1:9100"
        );
        assert_eq!(normalize_host("192.168.1.1").unwrap(), "192.168.1.1:80");
    }

    #[test]
    fn device_paths_cannot_smuggle_url_syntax_or_traversal() {
        for bad in [
            "/a?x=1",
            "/a#frag",
            "/a%2e%2e/b",
            "/a/../b",
            "..",
            "a/..",
            "/root/../etc",
            // A backslash hides `..` from the '/' segment split.
            "a\\..\\b",
            "/a\\b",
            "..\\x",
        ] {
            assert!(device_file_url("10.0.0.1", bad).is_err(), "{bad:?}");
            assert!(io_url("10.0.0.1", bad, "value.json").is_err(), "{bad:?}");
        }
        for bad in ["v?1.json", "a#b", "100%.json", ".."] {
            assert!(io_url("10.0.0.1", "admin/version", bad).is_err(), "{bad:?}");
        }
        // A name that merely contains dots is not a `..` segment.
        assert!(io_url("10.0.0.1", "a.b/c..d", "v1..json").is_ok());
        assert_eq!(
            io_url("10.0.0.1", "admin/version", "value.json").unwrap(),
            "http://10.0.0.1:80/io/admin/version/value.json"
        );
        assert_eq!(
            device_file_url("10.0.0.1", "/root/config/control_points.csv").unwrap(),
            "http://10.0.0.1:80/root/config/control_points.csv"
        );
    }
}
