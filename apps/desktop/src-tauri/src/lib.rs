use serde_json::{json, Value};

/// A command whose JSON object uses each argument name as the key.
macro_rules! forward {
    ($name:ident) => {
        #[tauri::command]
        async fn $name() -> Result<Value, String> {
            // Sync commands run inline on the wry main thread — spawn_blocking
            // keeps network and file IO off the event loop.
            tauri::async_runtime::spawn_blocking(|| {
                scan_kit_io::invoke(stringify!($name), &json!({})).map_err(|err| err.to_string())
            })
            .await
            .map_err(|err| err.to_string())?
        }
    };
    ($name:ident ( $($arg:ident : $ty:ty),+ $(,)? )) => {
        #[tauri::command]
        async fn $name($($arg: $ty),+) -> Result<Value, String> {
            tauri::async_runtime::spawn_blocking(move || {
                scan_kit_io::invoke(stringify!($name), &json!({ $(stringify!($arg): $arg),+ }))
                    .map_err(|err| err.to_string())
            })
            .await
            .map_err(|err| err.to_string())?
        }
    };
}

#[tauri::command]
fn scan_kit_remember_password(path: String, password: String) {
    scan_kit_io::remember_password(&path, &password);
}
forward!(scan_kit_set_note(path: String, session_id: String, note: String));
forward!(scan_kit_session_storage_paths(path: String, session_id: String));
forward!(scan_kit_trash_session(path: String, session_id: String));
forward!(scan_kit_select_sessions(path: String, session_ids: Vec<String>));
forward!(scan_kit_associate(path: String, study: String, session_ids: Vec<String>));
forward!(scan_kit_data_dirs);
forward!(scan_kit_read_catalog);
forward!(scan_kit_forget_data_dir(path: String));
forward!(scan_kit_plan_catalog);
forward!(scan_kit_config_catalog);
forward!(scan_kit_config_form(path: String));
forward!(scan_kit_config_apply(xml: String, form: Value));
forward!(scan_kit_config_hide(hide_unused: bool));
forward!(scan_kit_phantom_catalog);
forward!(scan_kit_phantom_preview(params: Value));
forward!(scan_kit_write_phantom(parent: String, params: Value));
forward!(scan_kit_runner_catalog);
forward!(scan_kit_runner_connect(host: String));
forward!(scan_kit_runner_disconnect);
forward!(scan_kit_runner_upload(path: String));
forward!(scan_kit_runner_control(action: String));
forward!(scan_kit_runner_remember(file_dir: String));
forward!(scan_kit_discover_subnet(subnet: String));
forward!(scan_kit_scanners(action: String, folder: Option<String>));
forward!(scan_kit_bdls(action: String, file: Option<String>));

#[tauri::command]
fn scan_kit_about() -> Result<Value, String> {
    scan_kit_core::invoke("scan_kit_about", &Value::Null).map_err(|err| err.to_string())
}

// These look trivial but every one blocks on the store lock — which a
// library index holds for seconds — so they must not run on the main thread.
#[tauri::command]
async fn scan_kit_window_geometry() -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(scan_kit_io::read_window_geometry)
        .await
        .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_set_window_geometry(
    width: i32,
    height: i32,
    x: i32,
    y: i32,
) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        scan_kit_io::write_window_geometry(width, height, x, y)
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_last_main_tab() -> Result<Option<String>, String> {
    tauri::async_runtime::spawn_blocking(scan_kit_io::read_last_main_tab)
        .await
        .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_set_last_main_tab(tab: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || scan_kit_io::write_last_main_tab(&tab))
        .await
        .map_err(|err| err.to_string())?
}

// The dose/report exports run as `write_dose`/`write_report` tasks so the
// transport reports history progress through scan_kit_poll instead of
// blocking one invoke until every history finishes.

/// Start a progressive task. The webview polls it and draws each payload itself.
#[tauri::command]
async fn scan_kit_start(
    view: String,
    path: String,
    session_ids: Vec<String>,
    options: Value,
    background: Vec<f32>,
    foreground: Vec<f32>,
    palette: Vec<Vec<f32>>,
) -> Result<Value, String> {
    let background = color4(&background, [0.11, 0.11, 0.12, 1.0]);
    let foreground = color4(&foreground, [0.92, 0.92, 0.93, 1.0]);
    let palette: Vec<[f32; 4]> = palette
        .iter()
        .map(|row| color4(row, [0.9, 0.9, 0.9, 1.0]))
        .collect();
    tauri::async_runtime::spawn_blocking(move || {
        scan_kit_compute::start_task(
            &view,
            std::path::Path::new(&path),
            &session_ids,
            &options,
            background,
            foreground,
            &palette,
        )
    })
    .await
    .map_err(|err| err.to_string())?
}

/// One slice of a task: a progress report and, when this slice drew something, its payload.
#[tauri::command]
async fn scan_kit_poll(task: u64, generation: u64) -> Result<tauri::ipc::Response, String> {
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        scan_kit_compute::poll_task(task, Some(generation))
    })
    .await
    .map_err(|err| err.to_string())??;
    Ok(tauri::ipc::Response::new(bytes))
}

#[tauri::command]
async fn scan_kit_cancel(task: u64, generation: u64) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        scan_kit_compute::cancel_task(task, Some(generation))
    })
    .await
    .map_err(|err| err.to_string())
}

#[tauri::command]
async fn scan_kit_plan_preview(
    csv: String,
    background: Vec<f32>,
    foreground: Vec<f32>,
    palette: Vec<Vec<f32>>,
) -> Result<tauri::ipc::Response, String> {
    let background = color4(&background, [0.11, 0.11, 0.12, 1.0]);
    let foreground = color4(&foreground, [0.92, 0.92, 0.93, 1.0]);
    let palette: Vec<[f32; 4]> = palette
        .iter()
        .map(|row| color4(row, [0.9, 0.9, 0.9, 1.0]))
        .collect();
    let bytes = tauri::async_runtime::spawn_blocking(move || {
        scan_kit_compute::plan_preview(&csv, background, foreground, &palette)
    })
    .await
    .map_err(|err| err.to_string())??;
    Ok(tauri::ipc::Response::new(bytes))
}

#[tauri::command]
async fn scan_kit_open_study(path: String) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        scan_kit_dicom::invoke("scan_kit_open_study", &json!({ "path": path }))
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_synthesize_plan(
    template: String,
    params: Value,
    path: Option<String>,
    csv: Option<String>,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut body = json!({ "template": template, "params": params });
        if let Some(path) = path {
            body["path"] = json!(path);
        }
        if let Some(csv) = csv {
            body["csv"] = json!(csv);
        }
        scan_kit_io::invoke("scan_kit_synthesize_plan", &body).map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_config_open(
    path: Option<String>,
    data_dir: Option<String>,
    session_id: Option<String>,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut body = json!({});
        if let Some(path) = path.filter(|text| !text.is_empty()) {
            body["path"] = json!(path);
        }
        if let Some(data_dir) = data_dir.filter(|text| !text.is_empty()) {
            body["data_dir"] = json!(data_dir);
        }
        if let Some(session_id) = session_id.filter(|text| !text.is_empty()) {
            body["session_id"] = json!(session_id);
        }
        scan_kit_io::invoke("scan_kit_config_open", &body).map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_config_save(
    source: String,
    dest: String,
    files: Value,
    hide_unused: Option<bool>,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut body = json!({ "source": source, "dest": dest, "files": files });
        if let Some(hide_unused) = hide_unused {
            body["hide_unused"] = json!(hide_unused);
        }
        scan_kit_io::invoke("scan_kit_config_save", &body).map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_config_tune(
    workflow: String,
    xml: String,
    form: Option<Value>,
    data_dir: String,
    session_ids: Vec<String>,
    params: Value,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut body = json!({
            "workflow": workflow,
            "xml": xml,
            "data_dir": data_dir,
            "session_ids": session_ids,
            "params": params,
        });
        if let Some(form) = form {
            body["form"] = form;
        }
        scan_kit_io::invoke("scan_kit_config_tune", &body).map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_config_diff(
    config_dir: String,
    file: Option<String>,
    xml: Option<String>,
    form: Option<Value>,
    data_dir: String,
    session_ids: Vec<String>,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut body = json!({
            "config_dir": config_dir,
            "data_dir": data_dir,
            "session_ids": session_ids,
        });
        if let Some(file) = file.filter(|text| !text.is_empty()) {
            body["file"] = json!(file);
        }
        if let Some(xml) = xml.filter(|text| !text.is_empty()) {
            body["xml"] = json!(xml);
        }
        if let Some(form) = form {
            body["form"] = form;
        }
        scan_kit_io::invoke("scan_kit_config_diff", &body).map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_runner_status(
    has_plan: Option<bool>,
    dest: Option<String>,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        scan_kit_io::invoke(
            "scan_kit_runner_status",
            &json!({ "has_plan": has_plan.unwrap_or(false), "dest": dest.unwrap_or_default() }),
        )
        .map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

#[tauri::command]
async fn scan_kit_reveal(path: String) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        let target = std::path::PathBuf::from(&path);
        if !target.exists() {
            return Err(format!("Nothing at {path}"));
        }
        // Canonicalize so parent() is never "" for a bare relative name —
        // xdg-open "" would exit nonzero while spawn() still reports Ok.
        let target = std::fs::canonicalize(&target).unwrap_or(target);
        // explorer.exe often exits nonzero after the window is already open.
        let mut command = std::process::Command::new(reveal_program());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // explorer parses its own command line - the args already carry
            // their quote enclosure, so they must not be re-escaped.
            for arg in reveal_args(&target) {
                command.raw_arg(arg);
            }
        }
        #[cfg(not(windows))]
        command.args(reveal_args(&target));
        command
            .spawn()
            .map(|mut child| {
                // Dropping a Child does not reap it — xdg-open/`open -R`
                // exit right after handoff and would sit as zombies until
                // the app exits. explorer.exe persists on Windows, so reap
                // on a thread instead of waiting inline.
                std::thread::spawn(move || {
                    let _ = child.wait();
                });
            })
            .map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| err.to_string())?
}

fn reveal_program() -> &'static str {
    #[cfg(windows)]
    {
        "explorer"
    }
    #[cfg(target_os = "macos")]
    {
        "open"
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        "xdg-open"
    }
}

fn reveal_args(path: &std::path::Path) -> Vec<std::ffi::OsString> {
    #[cfg(windows)]
    {
        // explorer treats both `,` and `=` as field separators in EVERY
        // argument, and Command's auto-quoting only covers spaces - the path
        // goes out inside explicit quotes regardless (these args are passed
        // with raw_arg so the enclosure survives verbatim). A trailing
        // backslash would escape the closing quote in explorer's parser, so
        // roots like `D:\` go out as `D:`.
        let cleaned = scan_kit_io::strip_verbatim(path);
        let cleaned = cleaned.trim_end_matches('\\');
        if path.is_dir() {
            vec![std::ffi::OsString::from(format!("\"{cleaned}\""))]
        } else {
            // canonicalize hands back a verbatim path explorer cannot parse.
            vec![std::ffi::OsString::from(format!("/select,\"{cleaned}\""))]
        }
    }
    #[cfg(target_os = "macos")]
    {
        vec![
            std::ffi::OsString::from("-R"),
            path.as_os_str().to_os_string(),
        ]
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        // xdg-open can't select inside a folder — for a file open its
        // parent, for a directory open the directory itself like the
        // Windows arm. Root has no parent — `.` would open the app's cwd.
        let folder = if path.is_dir() {
            path
        } else {
            path.parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(std::path::Path::new("/"))
        };
        vec![folder.as_os_str().to_os_string()]
    }
}

fn color4(values: &[f32], fallback: [f32; 4]) -> [f32; 4] {
    // A short or non-finite array must not blend channels with the
    // fallback — take it whole or not at all.
    if values.len() == 4 && values.iter().all(|v| v.is_finite()) {
        return [values[0], values[1], values[2], values[3]];
    }
    fallback
}

/// Release builds have no console, so a panic is appended to the crash log for support.
fn log_panics() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let path = scan_kit_io::crash_log_path();
        let seconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_secs());
        let entry = format!(
            "unix {seconds}, Scan Kit {}: {info}\n",
            scan_kit_core::version()
        );
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .and_then(|mut file| std::io::Write::write_all(&mut file, entry.as_bytes()));
        default(info);
    }));
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    log_panics();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            scan_kit_about,
            scan_kit_remember_password,
            scan_kit_set_note,
            scan_kit_session_storage_paths,
            scan_kit_trash_session,
            scan_kit_select_sessions,
            scan_kit_associate,
            scan_kit_data_dirs,
            scan_kit_read_catalog,
            scan_kit_forget_data_dir,
            scan_kit_window_geometry,
            scan_kit_set_window_geometry,
            scan_kit_last_main_tab,
            scan_kit_set_last_main_tab,
            scan_kit_start,
            scan_kit_poll,
            scan_kit_cancel,
            scan_kit_open_study,
            scan_kit_plan_catalog,
            scan_kit_synthesize_plan,
            scan_kit_plan_preview,
            scan_kit_config_catalog,
            scan_kit_config_open,
            scan_kit_config_form,
            scan_kit_config_apply,
            scan_kit_config_save,
            scan_kit_config_tune,
            scan_kit_config_diff,
            scan_kit_config_hide,
            scan_kit_phantom_catalog,
            scan_kit_phantom_preview,
            scan_kit_write_phantom,
            scan_kit_runner_catalog,
            scan_kit_runner_connect,
            scan_kit_runner_disconnect,
            scan_kit_runner_status,
            scan_kit_runner_upload,
            scan_kit_runner_control,
            scan_kit_runner_remember,
            scan_kit_discover_subnet,
            scan_kit_scanners,
            scan_kit_bdls,
            scan_kit_reveal
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

#[cfg(test)]
mod reveal_tests {
    use super::reveal_args;

    #[test]
    fn a_file_is_selected_and_a_folder_is_opened() {
        let file = std::env::temp_dir().join("scan-kit-not-a-dir.csv");
        assert!(!reveal_args(&file).is_empty());
        assert!(!reveal_args(&std::env::temp_dir()).is_empty());
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            // xdg-open cannot select; it opens the containing folder.
            let file_arg = reveal_args(&file)[0].to_string_lossy().into_owned();
            assert_eq!(file_arg, file.parent().unwrap().display().to_string());
            let dir_arg = reveal_args(&std::env::temp_dir())[0]
                .to_string_lossy()
                .into_owned();
            assert_eq!(
                dir_arg,
                std::env::temp_dir().parent().unwrap().display().to_string()
            );
        }
        #[cfg(target_os = "macos")]
        {
            assert_eq!(reveal_args(&file)[0].to_string_lossy(), "-R");
            assert_eq!(reveal_args(&file)[1].as_os_str(), file.as_os_str());
        }
        #[cfg(windows)]
        {
            let file_arg = reveal_args(&file)[0].to_string_lossy().into_owned();
            assert!(file_arg.starts_with("/select,"));
            assert!(file_arg.contains("scan-kit-not-a-dir.csv"));
            assert!(!reveal_args(&std::env::temp_dir())[0]
                .to_string_lossy()
                .starts_with("/select,"));
            // canonicalize hands back verbatim paths explorer cannot parse.
            let verbatim = reveal_args(std::path::Path::new(r"\\?\C:\dir\file.csv"))[0]
                .to_string_lossy()
                .into_owned();
            // The path is quoted — commas/equals inside it must not split
            // explorer's argument parsing.
            assert_eq!(verbatim, r#"/select,"C:\dir\file.csv""#);
            for arg in reveal_args(std::path::Path::new(r"\\?\C:\dir\with,comma\file.csv")) {
                assert!(!arg.to_string_lossy().contains(r"\\?\"));
            }
        }
    }
}

#[cfg(test)]
mod crash_log_tests {
    // env vars and the panic hook are process-global — serialize and restore
    // them so a failure cannot leak state into sibling tests.
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct Restore {
        vars: Vec<(&'static str, Option<std::ffi::OsString>)>,
    }

    impl Restore {
        fn save(keys: &[&'static str]) -> Self {
            Self {
                vars: keys
                    .iter()
                    .map(|key| (*key, std::env::var_os(key)))
                    .collect(),
            }
        }
    }

    impl Drop for Restore {
        fn drop(&mut self) {
            for (key, value) in self.vars.drain(..) {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }

    #[test]
    fn a_panic_is_appended_to_the_crash_log() {
        let _lock = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let _restore = Restore::save(&["USERPROFILE", "HOME"]);
        let home = std::env::temp_dir().join("scan-kit-crash-log-test");
        let _ = std::fs::remove_dir_all(&home);
        std::env::set_var("USERPROFILE", &home);
        std::env::set_var("HOME", &home);
        let previous_hook = std::panic::take_hook();
        super::log_panics();
        let probed = std::panic::catch_unwind(|| panic!("probe panic"));
        std::panic::set_hook(previous_hook);
        assert!(probed.is_err());
        let text = std::fs::read_to_string(scan_kit_io::crash_log_path()).unwrap();
        assert!(text.contains("probe panic"));
        assert!(text.contains(scan_kit_core::version()));
        let _ = std::fs::remove_dir_all(&home);
    }
}

#[cfg(test)]
mod associate_command_tests {
    // [req:SK-SFTW-001]
    #[test]
    fn scan_kit_associate_forwards_to_the_io_catalog() {
        // A nonexistent study errors inside scan_kit_io::invoke — proof the
        // command routed — rather than failing to compile or parse args.
        let result = tauri::async_runtime::block_on(super::scan_kit_associate(
            "no-such-folder".into(),
            "no-such-study".into(),
            vec!["no-such-session".into()],
        ));
        let err = result.expect_err("a missing study must error");
        assert!(!err.contains("unknown command"), "{err}");
    }

    #[test]
    fn every_frontend_invoke_has_a_registered_handler() {
        // The analysis view drives scan_kit_associate — a forward! line that
        // is missing from generate_handler! fails at runtime, not compile
        // time. Diff the two spellings in the sources themselves.
        let desktop = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../src");
        let mut invoked = std::collections::BTreeSet::new();
        let mut stack = vec![desktop];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    if path.file_name().unwrap() != "wasm" {
                        stack.push(path);
                    }
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if name.contains(".test.") || !(name.ends_with(".ts") || name.ends_with(".tsx")) {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                let mut rest = text.as_str();
                while let Some(at) = rest.find("\"scan_kit_") {
                    rest = &rest[at + 1..];
                    let end = rest
                        .find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
                        .unwrap();
                    if end > "scan_kit_".len() && rest.as_bytes()[end] == b'"' {
                        invoked.insert(rest[..end].to_string());
                    }
                    rest = &rest[end..];
                }
            }
        }
        let lib = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs"),
        )
        .unwrap();
        let handler = lib.split("generate_handler![").nth(1).unwrap();
        let handler = handler.split(']').next().unwrap();
        let registered: std::collections::BTreeSet<&str> =
            handler.split(',').map(|name| name.trim()).collect();
        assert!(
            invoked.contains("scan_kit_associate"),
            "the scanner itself found no scan_kit_associate call: {invoked:?}"
        );
        for name in &invoked {
            assert!(
                registered.contains(name.as_str()),
                "{name} is invoked but not registered"
            );
        }
    }
}
