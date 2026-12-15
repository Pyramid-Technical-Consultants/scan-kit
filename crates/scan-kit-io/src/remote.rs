//! Remote readers. A fixture stands in for a server in tests.
//!
//! SFTP is synchronous `ssh2`. FTP and FTPS use `suppaftp`. An http URL is one
//! archive. `smb://` is turned into a UNC path before this module sees it.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use crate::location::{self, Remote};

pub(crate) struct Item {
    pub name: String,
    pub dir: bool,
    pub size: u64,
    pub mtime_ns: i64,
}

pub(crate) struct Stat {
    pub dir: bool,
    pub size: u64,
    pub mtime_ns: i64,
}

pub(crate) trait Fs {
    fn list(&mut self, path: &str) -> Result<Vec<Item>, String>;
    fn read(&mut self, path: &str) -> Result<Option<Vec<u8>>, String>;
    fn stat(&mut self, path: &str) -> Result<Option<Stat>, String>;
    fn copy_to(&mut self, path: &str, dest: &Path) -> Result<(), String>;

    /// Delete the object at `path`, recursing into directories. Remote
    /// deletes are permanent — there is no trash on a remote host.
    fn remove(&mut self, path: &str) -> Result<(), String>;

    /// ponytail: FTP and HTTP download the object and then keep `max` bytes.
    /// SFTP overrides this and stops the read at `max`.
    fn read_prefix(&mut self, path: &str, max: usize) -> Result<Option<Vec<u8>>, String> {
        let Some(bytes) = self.read(path)? else {
            return Ok(None);
        };
        Ok(Some(bytes.into_iter().take(max).collect()))
    }

    /// List with the count of entries dropped as unparseable. Only FTP can
    /// drop a LIST line — every other connector either parses or errors.
    fn list_with_dropped(&mut self, path: &str) -> Result<(Vec<Item>, usize), String> {
        Ok((self.list(path)?, 0))
    }
}

/// ponytail: a session deeper than this is not fully copied. Raise the constant.
const COPY_DEPTH: u32 = 32;

/// Total bytes one remote session copy may write. Per-file reads are capped
/// already; without an aggregate bound a deep listing still fills the disk.
const MAX_COPY_BYTES: u64 = 4 << 30;

/// A remote name that cannot be spliced into a command path — separators
/// escape the tree, and a control byte can split the command/reply stream.
pub(crate) fn unsafe_remote_name(name: &str) -> bool {
    name.contains(['/', '\\']) || name.bytes().any(|b| b.is_ascii_control())
}

/// A remote entry name that cannot become a Windows file or dir: illegal
/// characters, DOS device stems, and trailing dots/spaces. Skipping mirrors
/// the separator guard — the alternative is a create that can only fail.
pub(crate) fn unsafe_local_name(name: &str) -> bool {
    name.bytes().any(|byte| byte.is_ascii_control())
        || name.contains(['/', '\\', ':', '?', '*', '"', '<', '>', '|'])
        || name != name.trim_end_matches(['.', ' '])
        || matches!(
            name.split('.')
                .next()
                .unwrap_or(name)
                .to_ascii_lowercase()
                .as_str(),
            "con"
                | "prn"
                | "aux"
                | "nul"
                | "com1"
                | "com2"
                | "com3"
                | "com4"
                | "com5"
                | "com6"
                | "com7"
                | "com8"
                | "com9"
                | "lpt1"
                | "lpt2"
                | "lpt3"
                | "lpt4"
                | "lpt5"
                | "lpt6"
                | "lpt7"
                | "lpt8"
                | "lpt9"
        )
}
const FAKE_MTIME_NS: i64 = 1_000_000_000;

struct Fixture {
    files: BTreeMap<String, Vec<u8>>,
    auth: bool,
    copies: u32,
    errors: std::collections::BTreeSet<String>,
}

fn fixtures() -> &'static Mutex<BTreeMap<String, Fixture>> {
    static FIXTURES: OnceLock<Mutex<BTreeMap<String, Fixture>>> = OnceLock::new();
    FIXTURES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[cfg(test)]
pub(crate) fn install_fixture(canonical: &str, root: &str, files: &[(&str, &[u8])], auth: bool) {
    let mut stored = BTreeMap::new();
    for (relative, bytes) in files {
        let relative = relative.trim_start_matches('/');
        let full = format!("{}/{}", root.trim_end_matches('/'), relative);
        stored.insert(full, bytes.to_vec());
    }
    fixtures()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .insert(
            canonical.to_owned(),
            Fixture {
                files: stored,
                auth,
                copies: 0,
                errors: std::collections::BTreeSet::new(),
            },
        );
}

#[cfg(test)]
pub(crate) fn fixture_copies(canonical: &str) -> u32 {
    fixtures()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(canonical)
        .map(|fixture| fixture.copies)
        .unwrap_or(0)
}

#[cfg(test)]
pub(crate) fn fail_fixture_read(canonical: &str, path: &str) {
    if let Some(fixture) = fixtures()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get_mut(canonical)
    {
        fixture.errors.insert(path.trim_end_matches('/').to_owned());
    }
}

pub(crate) fn connect(remote: &Remote, password: &str) -> Result<Box<dyn Fs>, String> {
    if let Some(key) = fixture_key(&remote.canonical) {
        let auth = fixtures()
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .get(&key)
            .is_some_and(|fixture| fixture.auth);
        if auth && password.is_empty() {
            return Err(location::auth_error("password required"));
        }
        return Ok(Box::new(MemoryFs { key }));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        net::connect(remote, password)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (remote, password);
        Err("remote locations are not available in this build".into())
    }
}

fn fixture_key(canonical: &str) -> Option<String> {
    let map = fixtures().lock().unwrap_or_else(|err| err.into_inner());
    if map.contains_key(canonical) {
        return Some(canonical.to_owned());
    }
    map.keys()
        .filter(|key| crate::location::under_root(canonical, key))
        .max_by_key(|key| key.len())
        .cloned()
}

struct MemoryFs {
    key: String,
}

impl MemoryFs {
    fn fail_path(&self, path: &str) -> Result<(), String> {
        let failed = fixtures()
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .get(&self.key)
            .is_some_and(|fixture| fixture.errors.contains(path.trim_end_matches('/')));
        if failed {
            Err(format!("fixture read failed for {path}"))
        } else {
            Ok(())
        }
    }
}

impl Fs for MemoryFs {
    fn list(&mut self, path: &str) -> Result<Vec<Item>, String> {
        let files = self.files()?;
        Ok(list_memory(&files, path))
    }

    fn read(&mut self, path: &str) -> Result<Option<Vec<u8>>, String> {
        self.fail_path(path)?;
        let files = self.files()?;
        Ok(files.get(path.trim_end_matches('/')).cloned())
    }

    fn read_prefix(&mut self, path: &str, max: usize) -> Result<Option<Vec<u8>>, String> {
        let Some(bytes) = self.read(path)? else {
            return Ok(None);
        };
        Ok(Some(bytes.into_iter().take(max).collect()))
    }

    fn stat(&mut self, path: &str) -> Result<Option<Stat>, String> {
        self.fail_path(path)?;
        let files = self.files()?;
        Ok(stat_memory(&files, path))
    }

    fn copy_to(&mut self, path: &str, dest: &Path) -> Result<(), String> {
        let files = {
            let mut map = fixtures().lock().unwrap_or_else(|err| err.into_inner());
            let fixture = map
                .get_mut(&self.key)
                .ok_or_else(|| "the remote fixture is gone".to_owned())?;
            fixture.copies += 1;
            fixture.files.clone()
        };
        let path = path.trim_end_matches('/');
        if let Some(bytes) = files.get(path) {
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            }
            fs::write(dest, bytes).map_err(|err| err.to_string())?;
            return Ok(());
        }
        let prefix = format!("{path}/");
        let mut wrote = false;
        for (file, bytes) in &files {
            let Some(relative) = file.strip_prefix(&prefix) else {
                continue;
            };
            let target = dest.join(relative);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|err| err.to_string())?;
            }
            fs::write(target, bytes).map_err(|err| err.to_string())?;
            wrote = true;
        }
        if !wrote {
            return Err(format!("nothing to copy from {path}"));
        }
        Ok(())
    }

    fn remove(&mut self, path: &str) -> Result<(), String> {
        let mut map = fixtures().lock().unwrap_or_else(|err| err.into_inner());
        let fixture = map
            .get_mut(&self.key)
            .ok_or_else(|| "the remote fixture is gone".to_owned())?;
        let path = path.trim_end_matches('/');
        let prefix = format!("{path}/");
        fixture
            .files
            .retain(|key, _| key != path && !key.starts_with(&prefix));
        Ok(())
    }
}

impl MemoryFs {
    fn files(&self) -> Result<BTreeMap<String, Vec<u8>>, String> {
        fixtures()
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .get(&self.key)
            .map(|fixture| fixture.files.clone())
            .ok_or_else(|| "the remote fixture is gone".to_owned())
    }
}

fn list_memory(files: &BTreeMap<String, Vec<u8>>, dir: &str) -> Vec<Item> {
    let dir = dir.trim_end_matches('/');
    let prefix = format!("{dir}/");
    let mut seen = BTreeMap::<String, bool>::new();
    for key in files.keys() {
        let Some(rest) = key.strip_prefix(&prefix) else {
            continue;
        };
        let (name, dir) = match rest.split_once('/') {
            Some((name, _)) => (name, true),
            None => (rest, false),
        };
        if name.is_empty() {
            continue;
        }
        seen.entry(name.to_owned())
            .and_modify(|is_dir| {
                if dir {
                    *is_dir = true;
                }
            })
            .or_insert(dir);
    }
    seen.into_iter()
        .map(|(name, dir)| Item {
            name,
            dir,
            size: 0,
            mtime_ns: 0,
        })
        .collect()
}

fn stat_memory(files: &BTreeMap<String, Vec<u8>>, path: &str) -> Option<Stat> {
    let path = path.trim_end_matches('/');
    if let Some(bytes) = files.get(path) {
        return Some(Stat {
            dir: false,
            size: bytes.len() as u64,
            mtime_ns: FAKE_MTIME_NS,
        });
    }
    let prefix = format!("{path}/");
    if files.keys().any(|key| key.starts_with(&prefix)) {
        return Some(Stat {
            dir: true,
            size: 0,
            mtime_ns: FAKE_MTIME_NS,
        });
    }
    None
}

#[cfg(not(target_arch = "wasm32"))]
mod net {
    use std::fs;
    use std::io::Read;
    use std::net::ToSocketAddrs;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::{copy_file_to, unsafe_remote_name, Fs, Item, Stat, COPY_DEPTH};
    use crate::location::{self, Remote, Scheme};

    /// A session archive is at most gigabytes. Anything bigger is a hostile
    /// server trying to exhaust memory, not a session.
    const MAX_OBJECT_BYTES: u64 = 4 << 30;

    /// The LIST data channel is not the object body — a server streaming an
    /// endless listing grows line buffers with no per-read trip. Same
    /// hostile-server class as MAX_OBJECT_BYTES.
    const MAX_LIST_BYTES: u64 = 64 << 20;
    /// Entries in one remote directory.
    const MAX_LIST_ENTRIES: usize = 100_000;
    /// stat() falls back to a parent listing when MLST fails; a server
    /// without MLST recurses once per path component — a deep path is a
    /// stack overflow, not an error.
    const STAT_DEPTH: u32 = 32;
    /// A stall timeout bounds each read syscall, but a peer trickling one
    /// byte per window still pins the transfer — and the process-global
    /// copy lock behind it — forever.
    /// ponytail: generous ceiling; the biggest allowed copy fits it at
    /// ~2.4 MB/s, and real stalls still fail on the per-read timeout.
    const TRANSFER_BUDGET: Duration = Duration::from_secs(30 * 60);

    struct DeadlineRead<'a> {
        inner: &'a mut dyn Read,
        deadline: Instant,
    }

    impl Read for DeadlineRead<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if Instant::now() >= self.deadline {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "transfer deadline exceeded",
                ));
            }
            self.inner.read(buf)
        }
    }

    pub(super) fn connect(remote: &Remote, password: &str) -> Result<Box<dyn Fs>, String> {
        match remote.scheme {
            Scheme::Sftp => Ok(Box::new(SftpFs::connect(remote, password)?)),
            Scheme::Ftp => Ok(Box::new(FtpFs::connect(remote, password, false)?)),
            Scheme::Ftps => Ok(Box::new(FtpFs::connect(remote, password, true)?)),
            Scheme::Http | Scheme::Https => Ok(Box::new(HttpFs {
                url: location::request_url(remote),
                username: remote.username.clone(),
                password: password.to_owned(),
                own_path: remote.path.clone(),
            })),
            Scheme::Smb => Err("an smb URL opens as a Windows UNC path".into()),
        }
    }

    struct SftpFs {
        session: ssh2::Session,
    }

    impl SftpFs {
        fn connect(remote: &Remote, password: &str) -> Result<Self, String> {
            let port = remote.port.unwrap_or(22);
            let tcp = connect_any(&remote.host, port)?;
            let _ = tcp.set_read_timeout(Some(location::connect_timeout()));
            let _ = tcp.set_write_timeout(Some(location::connect_timeout()));
            let mut session = ssh2::Session::new().map_err(|err| err.to_string())?;
            session.set_timeout(20_000);
            session.set_tcp_stream(tcp);
            session.handshake().map_err(|err| err.to_string())?;
            check_host_key(&session, &remote.host, port)?;
            let user = if remote.username.is_empty() {
                "anonymous"
            } else {
                remote.username.as_str()
            };
            session
                .userauth_password(user, password)
                .map_err(|err| match err.code() {
                    // LIBSSH2_ERROR_AUTHENTICATION_FAILED (-18, a stable
                    // libssh2 ABI code) is the only failure a retry with a
                    // new password can fix — timeouts, expired passwords,
                    // and unsupported methods must surface their own error.
                    ssh2::ErrorCode::Session(-18) => {
                        location::auth_error("the sftp server refused the password")
                    }
                    _ => err.to_string(),
                })?;
            if !session.authenticated() {
                return Err(location::auth_error("the sftp server refused the password"));
            }
            Ok(Self { session })
        }

        fn sftp(&self) -> Result<ssh2::Sftp, String> {
            self.session.sftp().map_err(|err| err.to_string())
        }
    }

    /// Trust-on-first-use against `~/.ssh/known_hosts`, checked before the
    /// password goes out. An unknown host is learned; a changed key refuses —
    /// that is the MITM case worth failing closed for.
    fn check_host_key(session: &ssh2::Session, host: &str, port: u16) -> Result<(), String> {
        // The read-add-write of known_hosts is not atomic — serialize it or
        // two concurrent connects clobber each other's learned keys.
        // ponytail: cross-process lost updates remain possible.
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|err| err.into_inner());
        let Some((key, key_type)) = session.host_key() else {
            return Err("the sftp server presented no host key".into());
        };
        let mut known_hosts = session.known_hosts().map_err(|err| err.to_string())?;
        let file = location::home_dir().join(".ssh").join("known_hosts");
        if file.is_file() {
            known_hosts
                .read_file(&file, ssh2::KnownHostFileKind::OpenSSH)
                .map_err(|err| format!("{}: {err}", file.display()))?;
        }
        let result = if port == 22 {
            known_hosts.check(host, key)
        } else {
            known_hosts.check_port(host, port, key)
        };
        match result {
            ssh2::CheckResult::Match => Ok(()),
            ssh2::CheckResult::NotFound => {
                let name = if port == 22 {
                    host.to_owned()
                } else {
                    format!("[{host}]:{port}")
                };
                known_hosts
                    .add(&name, key, "scan-kit", key_type.into())
                    .map_err(|err| err.to_string())?;
                if let Some(parent) = file.parent() {
                    fs::create_dir_all(parent).map_err(|err| err.to_string())?;
                }
                let tmp = file.with_extension("tmp");
                if let Err(err) = known_hosts.write_file(&tmp, ssh2::KnownHostFileKind::OpenSSH) {
                    let _ = fs::remove_file(&tmp);
                    return Err(format!("{}: {err}", tmp.display()));
                }
                if let Err(err) = fs::rename(&tmp, &file) {
                    let _ = fs::remove_file(&tmp);
                    return Err(format!("{}: {err}", file.display()));
                }
                Ok(())
            }
            ssh2::CheckResult::Mismatch => Err(format!(
                "the host key for {host} changed — refusing to connect; \
                 remove the stale entry from {}",
                file.display()
            )),
            ssh2::CheckResult::Failure => Err("the known-hosts check failed".into()),
        }
    }

    fn read_sftp(
        fs: &mut SftpFs,
        path: &str,
        max: Option<usize>,
    ) -> Result<Option<Vec<u8>>, String> {
        let sftp = fs.sftp()?;
        // stat/list treat symlinks as absent, but open() follows them
        // server-side — a symlinked marker file must not be served. The
        // lstat size doubles as the under-delivery check below.
        let mut remote_size = None;
        match sftp.lstat(Path::new(path)) {
            Ok(stat) if stat.file_type().is_symlink() => return Ok(None),
            Ok(stat) => remote_size = stat.size,
            Err(err) if missing_sftp(&err) => return Ok(None),
            _ => {}
        }
        match sftp.open(Path::new(path)) {
            Ok(mut file) => {
                let deadline = Instant::now() + TRANSFER_BUDGET;
                if let Some(max) = max {
                    let mut bytes = vec![0u8; max];
                    let mut filled = 0;
                    while filled < max {
                        if Instant::now() >= deadline {
                            return Err(format!(
                                "{path} did not finish within the transfer budget"
                            ));
                        }
                        match file.read(&mut bytes[filled..]) {
                            Ok(0) => break,
                            Ok(n) => filled += n,
                            Err(err) => return Err(err.to_string()),
                        }
                    }
                    bytes.truncate(filled);
                    return Ok(Some(bytes));
                }
                let mut bytes = Vec::new();
                let mut capped = file.take(MAX_OBJECT_BYTES + 1);
                DeadlineRead {
                    inner: &mut capped,
                    deadline,
                }
                .read_to_end(&mut bytes)
                .map_err(|err| err.to_string())?;
                if bytes.len() as u64 > MAX_OBJECT_BYTES {
                    return Err(format!("{path} is bigger than {MAX_OBJECT_BYTES} bytes"));
                }
                // Same rule copy_to applies: a clean close mid-transfer is
                // indistinguishable from EOF — under-delivery is corruption.
                // (< not !=: a still-capturing session legitimately grows.)
                if let Some(size) = remote_size {
                    if (bytes.len() as u64) < size {
                        return Err(format!(
                            "{path} truncated: {} of {size} bytes",
                            bytes.len()
                        ));
                    }
                }
                Ok(Some(bytes))
            }
            Err(err) if missing_sftp(&err) => Ok(None),
            Err(err) => Err(map_sftp(err)),
        }
    }

    fn name_is_dot(path: &Path) -> bool {
        path.as_os_str()
            .to_str()
            .is_some_and(|name| name == "." || name == "..")
    }

    impl Fs for SftpFs {
        fn list(&mut self, path: &str) -> Result<Vec<Item>, String> {
            let sftp = self.sftp()?;
            // Stream the listing one entry at a time. The convenience readdir
            // collects the whole vector before returning, so the cap would
            // trip only after the allocation it exists to prevent — and a
            // server that never ends its listing would never trip it at all.
            let mut items = Vec::new();
            let mut listed = 0usize;
            let mut listed_bytes = 0u64;
            let deadline = Instant::now() + TRANSFER_BUDGET;
            let mut dir = sftp.opendir(Path::new(path)).map_err(map_sftp)?;
            // libssh2 error codes — the ssh2 crate keeps its raw module
            // private, so these literals mirror its own convenience readdir.
            const END_OF_LISTING: i32 = -16; // LIBSSH2_ERROR_FILE
            const EAGAIN: i32 = -37; // LIBSSH2_ERROR_EAGAIN
            loop {
                // The session timeout bounds one blocking read; a peer
                // trickling entries inside that window holds the listing —
                // and the copy lock behind it — open-endedly without a budget.
                if Instant::now() > deadline {
                    return Err(format!("listing {path} exceeded the transfer budget"));
                }
                let (entry, stat) = match dir.readdir() {
                    Ok(pair) => pair,
                    Err(err) if err.code() == ssh2::ErrorCode::Session(END_OF_LISTING) => break,
                    Err(err) if err.code() == ssh2::ErrorCode::Session(EAGAIN) => continue,
                    Err(err) => return Err(map_sftp(err)),
                };
                // Every wire entry counts, dots included — a server streaming
                // "." forever must still trip the cap — and every wire name
                // pays its bytes: 100k entries of tens of KiB each would
                // otherwise retain gigabytes before the count ever mattered.
                listed += 1;
                listed_bytes += entry.as_os_str().len() as u64;
                if listed > MAX_LIST_ENTRIES {
                    return Err(format!("{path} lists more than {MAX_LIST_ENTRIES} entries"));
                }
                if listed_bytes > MAX_LIST_BYTES {
                    return Err(format!(
                        "{path} lists more than {MAX_LIST_BYTES} bytes of names"
                    ));
                }
                if name_is_dot(&entry) {
                    continue;
                }
                if stat.file_type().is_symlink() {
                    continue;
                }
                // file_name() would truncate a wire name at its own
                // separator (`a\b` -> `b`); take it whole so the
                // separator guards see the real name.
                let Some(name) = entry.as_os_str().to_str() else {
                    // A name scan-kit cannot represent must fail the listing,
                    // not vanish from it — a silent skip would let a recursive
                    // copy stamp an incomplete tree as complete.
                    return Err(format!(
                        "{path} holds an entry whose name is not valid UTF-8 — unsupported"
                    ));
                };
                items.push(Item {
                    name: name.to_owned(),
                    dir: stat.is_dir(),
                    size: stat.size.unwrap_or(0),
                    mtime_ns: i64::try_from(stat.mtime.unwrap_or(0))
                        .unwrap_or(0)
                        .saturating_mul(1_000_000_000),
                });
            }
            Ok(items)
        }

        fn read(&mut self, path: &str) -> Result<Option<Vec<u8>>, String> {
            read_sftp(self, path, None)
        }

        fn read_prefix(&mut self, path: &str, max: usize) -> Result<Option<Vec<u8>>, String> {
            read_sftp(self, path, Some(max))
        }

        fn stat(&mut self, path: &str) -> Result<Option<Stat>, String> {
            let sftp = self.sftp()?;
            match sftp.lstat(Path::new(path)) {
                Ok(stat) if stat.file_type().is_symlink() => Ok(None),
                Ok(stat) => Ok(Some(Stat {
                    dir: stat.is_dir(),
                    size: stat.size.unwrap_or(0),
                    mtime_ns: i64::try_from(stat.mtime.unwrap_or(0))
                        .unwrap_or(0)
                        .saturating_mul(1_000_000_000),
                })),
                Err(err) if missing_sftp(&err) => Ok(None),
                Err(err) => Err(map_sftp(err)),
            }
        }

        fn copy_to(&mut self, path: &str, dest: &Path) -> Result<(), String> {
            let stat = self.stat(path)?.ok_or_else(|| format!("missing {path}"))?;
            if stat.dir {
                copy_sftp_dir(self, path, dest, 0, &mut 0)
            } else {
                let bytes = self.read(path)?.ok_or_else(|| format!("missing {path}"))?;
                // A clean close mid-transfer is indistinguishable from EOF —
                // under-delivery is corruption and must not stamp the cache.
                // (< not !=: a still-capturing session legitimately grows.)
                if (bytes.len() as u64) < stat.size {
                    return Err(format!(
                        "{path} truncated: {} of {} bytes",
                        bytes.len(),
                        stat.size
                    ));
                }
                copy_file_to(dest, &bytes)
            }
        }

        fn remove(&mut self, path: &str) -> Result<(), String> {
            self.remove_depth(path, 0)
        }
    }

    impl SftpFs {
        fn remove_depth(&mut self, path: &str, depth: u32) -> Result<(), String> {
            if depth > COPY_DEPTH {
                return Err(format!(
                    "remote tree deeper than {COPY_DEPTH} levels: {path}"
                ));
            }
            let stat = self.stat(path)?.ok_or_else(|| format!("missing {path}"))?;
            if stat.dir {
                for item in self.list(path)? {
                    // A hostile or buggy server can return names holding path
                    // separators — splicing one in deletes outside the tree.
                    if unsafe_remote_name(&item.name) {
                        continue;
                    }
                    self.remove_depth(
                        &format!("{}/{}", path.trim_end_matches('/'), item.name),
                        depth + 1,
                    )?;
                }
                self.sftp()?.rmdir(Path::new(path)).map_err(map_sftp)
            } else {
                self.sftp()?.unlink(Path::new(path)).map_err(map_sftp)
            }
        }
    }

    fn copy_sftp_dir(
        fs: &mut SftpFs,
        path: &str,
        dest: &Path,
        depth: u32,
        total: &mut u64,
    ) -> Result<(), String> {
        if depth > COPY_DEPTH {
            return Err(format!(
                "remote tree deeper than {COPY_DEPTH} levels: {path}"
            ));
        }
        let items = fs.list(path)?;
        fs::create_dir_all(dest).map_err(|err| err.to_string())?;
        for item in items {
            // A remote name is one entry on the server but can hold
            // characters that are path separators locally — `..\x` is a
            // legal unix filename and a traversal on Windows.
            // Skipping a member silently would stamp an incomplete
            // session cache as complete - fail the copy loudly.
            if super::unsafe_local_name(&item.name) {
                return Err(format!(
                    "remote name {} cannot be written locally",
                    item.name
                ));
            }
            let remote = format!("{}/{}", path.trim_end_matches('/'), item.name);
            let local = dest.join(&item.name);
            if item.dir {
                copy_sftp_dir(fs, &remote, &local, depth + 1, total)?;
            } else {
                // The listing just proved this file exists - a None read is a
                // refusal, not absence, and must not stamp a partial copy.
                let bytes = fs
                    .read(&remote)?
                    .ok_or_else(|| format!("{remote} could not be read during copy"))?;
                if (bytes.len() as u64) < item.size {
                    return Err(format!(
                        "{remote} truncated: {} of {} bytes",
                        bytes.len(),
                        item.size
                    ));
                }
                *total = total.saturating_add(bytes.len() as u64);
                if *total > super::MAX_COPY_BYTES {
                    return Err(format!(
                        "remote copy of {path} exceeds {} bytes",
                        super::MAX_COPY_BYTES
                    ));
                }
                copy_file_to(&local, &bytes)?;
            }
        }
        Ok(())
    }

    fn missing_sftp(err: &ssh2::Error) -> bool {
        matches!(err.code(), ssh2::ErrorCode::SFTP(2))
    }

    fn map_sftp(err: ssh2::Error) -> String {
        // Server text can contain "auth"/"password" in a path or deny
        // message — only the auth-failed code justifies a prompt.
        match err.code() {
            ssh2::ErrorCode::Session(-18) => {
                location::auth_error("the sftp server refused the password")
            }
            _ => err.to_string(),
        }
    }

    struct FtpFs {
        client: FtpClient,
        probe_depth: u32,
    }

    enum FtpClient {
        Plain(suppaftp::FtpStream),
        Tls(suppaftp::RustlsFtpStream),
    }

    impl FtpFs {
        fn connect(remote: &Remote, password: &str, tls: bool) -> Result<Self, String> {
            let port = remote.port.unwrap_or(21);
            let user = if remote.username.is_empty() {
                "anonymous"
            } else {
                remote.username.as_str()
            };
            let secret = if password.is_empty() && user == "anonymous" {
                "anonymous@"
            } else {
                password
            };
            // connect_timeout only bounds the handshake — without socket
            // timeouts a silent or stalled server hangs every command and
            // transfer forever. Same pattern as SftpFs::connect.
            let control = connect_any(&remote.host, port)?;
            let _ = control.set_read_timeout(Some(location::connect_timeout()));
            let _ = control.set_write_timeout(Some(location::connect_timeout()));
            let data = |addr: std::net::SocketAddr| {
                let socket =
                    std::net::TcpStream::connect_timeout(&addr, location::connect_timeout())
                        .map_err(suppaftp::FtpError::ConnectionError)?;
                let _ = socket.set_read_timeout(Some(location::connect_timeout()));
                let _ = socket.set_write_timeout(Some(location::connect_timeout()));
                Ok(socket)
            };
            let client = if tls {
                let config = tls_config()?;
                let mut stream = suppaftp::RustlsFtpStream::connect_with_stream(control)
                    .map_err(map_ftp)?
                    .passive_stream_builder(data)
                    .into_secure(
                        suppaftp::RustlsConnector::from(Arc::new(config)),
                        remote.host.trim_matches(['[', ']']),
                    )
                    .map_err(map_ftp)?;
                login_tls(&mut stream, user, secret)?;
                // Refusing TYPE I would leave downloads in ASCII mode, where the
                // server rewrites line endings and corrupts the payload.
                stream
                    .transfer_type(suppaftp::types::FileType::Binary)
                    .map_err(map_ftp)?;
                FtpClient::Tls(stream)
            } else {
                let mut stream = suppaftp::FtpStream::connect_with_stream(control)
                    .map_err(map_ftp)?
                    .passive_stream_builder(data);
                login_plain(&mut stream, user, secret)?;
                stream
                    .transfer_type(suppaftp::types::FileType::Binary)
                    .map_err(map_ftp)?;
                FtpClient::Plain(stream)
            };
            Ok(Self {
                client,
                probe_depth: 0,
            })
        }
    }

    fn login_plain(
        ftp: &mut suppaftp::FtpStream,
        user: &str,
        password: &str,
    ) -> Result<(), String> {
        ftp.login(user, password).map_err(map_ftp_auth)
    }

    fn login_tls(
        ftp: &mut suppaftp::RustlsFtpStream,
        user: &str,
        password: &str,
    ) -> Result<(), String> {
        ftp.login(user, password).map_err(map_ftp_auth)
    }

    impl FtpFs {
        fn list_strict(&mut self, path: &str) -> Result<Vec<Item>, String> {
            self.list_inner(path, true).map(|(items, _)| items)
        }

        fn list_inner(&mut self, path: &str, strict: bool) -> Result<(Vec<Item>, usize), String> {
            // ftp.list() streams the data channel uncapped — a peer feeding
            // an endless LIST exhausts memory like an uncapped body.
            let lines = match &mut self.client {
                FtpClient::Plain(ftp) => list_bounded(ftp, path),
                FtpClient::Tls(ftp) => list_bounded(ftp, path),
            }
            .map_err(map_ftp)?;
            parse_ftp_list(&lines, path, strict)
        }
    }

    /// Parse the lines of one LIST reply into entries plus the count of
    /// lines that would not parse. Non-strict callers tolerate a partial
    /// reply but must see the drop count — a dropped line is a live entry
    /// hidden from whatever the listing feeds.
    pub(crate) fn parse_ftp_list(
        lines: &[String],
        path: &str,
        strict: bool,
    ) -> Result<(Vec<Item>, usize), String> {
        let mut items = Vec::new();
        let mut failed = 0usize;
        for line in lines {
            // A unix LIST reply can open with a "total N" banner — not
            // an entry, and not a parse failure either: strict copies
            // and empty dirs ("total 0") must not error on it.
            if line.starts_with("total ") && line[6..].trim().bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
            // File::try_from's mlsx fallback accepts almost any string as
            // a name - a banner or "total N" line would become a phantom
            // entry whose read then fails mid-copy. Only feed the parser
            // lines shaped like a posix `ls -l` or DOS LIST row.
            let bytes = line.as_bytes();
            let posix = bytes.len() >= 10
                && matches!(bytes[0], b'-' | b'b' | b'c' | b'd' | b'l' | b'p' | b's')
                && bytes[1..10]
                    .iter()
                    .all(|b| matches!(b, b'r' | b'w' | b'x' | b's' | b'S' | b't' | b'T' | b'-'));
            let dos = line.len() >= 8
                && line.bytes().take(8).enumerate().all(|(i, b)| match i {
                    2 | 5 => b == b'-',
                    _ => b.is_ascii_digit(),
                });
            if !posix && !dos {
                failed += 1;
                continue;
            }
            let Ok(file) = suppaftp::list::File::try_from(line.as_str()) else {
                failed += 1;
                continue;
            };
            if file.is_symlink() {
                continue;
            }
            // Leading/trailing spaces are legal in FTP names — trimming
            // would silently rename the entry the server reported.
            let name = file.name();
            if name.is_empty() || name == "." || name == ".." {
                continue;
            }
            items.push(Item {
                name: name.to_owned(),
                dir: file.is_directory(),
                size: file.size() as u64,
                mtime_ns: file
                    .modified()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|span| i64::try_from(span.as_nanos()).unwrap_or(i64::MAX))
                    .unwrap_or(0),
            });
        }
        // Every line unparseable means the whole reply format went
        // unrecognized - an empty Vec would read as an empty directory
        // and let discovery prune every session row blind.
        if !lines.is_empty() && failed == lines.len() {
            return Err(format!("unparseable LIST reply for {path}"));
        }
        // A copy stamps its result as complete — a single dropped line
        // there is data loss, where discovery marks the walk partial so
        // delete_missing will not prune live rows.
        if strict && failed > 0 {
            return Err(format!(
                    "{failed} unparseable LIST line(s) for {path} - refusing to copy an incomplete listing"
                ));
        }
        if items.len() > MAX_LIST_ENTRIES {
            return Err(format!(
                "{path} lists {} entries - more than {MAX_LIST_ENTRIES}",
                items.len()
            ));
        }
        Ok((items, failed))
    }

    impl Fs for FtpFs {
        fn list(&mut self, path: &str) -> Result<Vec<Item>, String> {
            self.list_inner(path, false).map(|(items, _)| items)
        }

        fn list_with_dropped(&mut self, path: &str) -> Result<(Vec<Item>, usize), String> {
            self.list_inner(path, false)
        }

        fn read(&mut self, path: &str) -> Result<Option<Vec<u8>>, String> {
            let mut bytes = Vec::new();
            let deadline = Instant::now() + TRANSFER_BUDGET;
            let mut read_all = |reader: &mut dyn Read| {
                DeadlineRead {
                    inner: reader,
                    deadline,
                }
                .take(MAX_OBJECT_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(suppaftp::FtpError::ConnectionError)
            };
            // retr reads the stream and finishes the transfer in one call,
            // reporting the reader's error before the finalize's.
            let result = match &mut self.client {
                FtpClient::Plain(ftp) => ftp.retr(path, &mut read_all),
                FtpClient::Tls(ftp) => ftp.retr(path, &mut read_all),
            };
            // A 550 after the data channel opened (abort, quota) is a
            // failed transfer of an existing file — only a 550 with zero
            // bytes delivered is "missing". The oversize check runs before
            // the match or finish()'s abort reply shadows it.
            if bytes.len() as u64 > MAX_OBJECT_BYTES {
                return Err(format!("{path} is bigger than {MAX_OBJECT_BYTES} bytes"));
            }
            match result {
                Ok(_) => {}
                Err(err) if missing_ftp(&err) && bytes.is_empty() => return Ok(None),
                Err(err) => return Err(map_ftp(err)),
            }
            Ok(Some(bytes))
        }

        fn stat(&mut self, path: &str) -> Result<Option<Stat>, String> {
            if self.probe_depth >= STAT_DEPTH {
                return Err(format!("{path} is too deep to probe"));
            }
            self.probe_depth += 1;
            let listed = match &mut self.client {
                FtpClient::Plain(ftp) => ftp.mlst(Some(path)),
                FtpClient::Tls(ftp) => ftp.mlst(Some(path)),
            };
            let out = match listed {
                // An unparseable reply is not "file missing" — treating it as
                // None silently vanishes a real object from stat consumers.
                // A symlink reply is absent by contract, like sftp.
                // MLST facts end at the first space - matching inside the
                // filename would vanish a real file named *type=slink*.
                Ok(line)
                    if line.split(' ').next().is_some_and(|facts| {
                        let facts = facts.to_ascii_lowercase();
                        facts.contains("type=os.unix=slink")
                            || facts.contains("type=os.unix=symlink")
                            || facts.contains("type=slink")
                            || facts.contains("type=link")
                    }) =>
                {
                    Ok(None)
                }
                Ok(line) => stat_mlst(&line)
                    .map(Some)
                    .ok_or_else(|| format!("unparseable MLST reply: {line}")),
                // 550 also means permission denied on common servers — the
                // list fallback decides: present-but-unstatable is an error,
                // genuinely absent stays None so rows are not pruned blind.
                Err(err) if missing_ftp(&err) => stat_from_list(self, path).and_then(|found| {
                    if found.is_some() {
                        Err(format!("{path} is present but not statable"))
                    } else {
                        Ok(None)
                    }
                }),
                Err(_) => stat_from_list(self, path),
            };
            self.probe_depth -= 1;
            out
        }

        fn copy_to(&mut self, path: &str, dest: &Path) -> Result<(), String> {
            let stat = self.stat(path)?.ok_or_else(|| format!("missing {path}"))?;
            if stat.dir {
                copy_ftp_dir(self, path, dest, 0, &mut 0)
            } else {
                let bytes = self.read(path)?.ok_or_else(|| format!("missing {path}"))?;
                // A clean close mid-transfer is indistinguishable from EOF —
                // under-delivery is corruption and must not stamp the cache.
                // (< not !=: a still-capturing session legitimately grows.)
                if (bytes.len() as u64) < stat.size {
                    return Err(format!(
                        "{path} truncated: {} of {} bytes",
                        bytes.len(),
                        stat.size
                    ));
                }
                copy_file_to(dest, &bytes)
            }
        }

        fn remove(&mut self, path: &str) -> Result<(), String> {
            self.remove_depth(path, 0)
        }
    }

    impl FtpFs {
        fn remove_depth(&mut self, path: &str, depth: u32) -> Result<(), String> {
            if depth > COPY_DEPTH {
                return Err(format!(
                    "remote tree deeper than {COPY_DEPTH} levels: {path}"
                ));
            }
            let stat = self.stat(path)?.ok_or_else(|| format!("missing {path}"))?;
            if stat.dir {
                // A dropped LIST line would skip a live child and rmdir
                // would then fail or, worse, the skip would go unnoticed —
                // strict parsing fails loudly instead.
                for item in self.list_strict(path)? {
                    // A hostile or buggy server can return names holding path
                    // separators — splicing one in deletes outside the tree.
                    if unsafe_remote_name(&item.name) {
                        continue;
                    }
                    self.remove_depth(
                        &format!("{}/{}", path.trim_end_matches('/'), item.name),
                        depth + 1,
                    )?;
                }
                match &mut self.client {
                    FtpClient::Plain(ftp) => ftp.rmdir(path),
                    FtpClient::Tls(ftp) => ftp.rmdir(path),
                }
                .map_err(map_ftp)
            } else {
                match &mut self.client {
                    FtpClient::Plain(ftp) => ftp.rm(path),
                    FtpClient::Tls(ftp) => ftp.rm(path),
                }
                .map_err(map_ftp)
            }
        }
    }

    fn copy_ftp_dir(
        fs: &mut FtpFs,
        path: &str,
        dest: &Path,
        depth: u32,
        total: &mut u64,
    ) -> Result<(), String> {
        if depth > COPY_DEPTH {
            return Err(format!(
                "remote tree deeper than {COPY_DEPTH} levels: {path}"
            ));
        }
        let items = fs.list_strict(path)?;
        fs::create_dir_all(dest).map_err(|err| err.to_string())?;
        for item in items {
            // Skipping a member silently would stamp an incomplete
            // session cache as complete - fail the copy loudly.
            if super::unsafe_local_name(&item.name) {
                return Err(format!(
                    "remote name {} cannot be written locally",
                    item.name
                ));
            }
            let remote = format!("{}/{}", path.trim_end_matches('/'), item.name);
            let local = dest.join(&item.name);
            if item.dir {
                copy_ftp_dir(fs, &remote, &local, depth + 1, total)?;
            } else {
                let bytes = fs
                    .read(&remote)?
                    .ok_or_else(|| format!("{remote} could not be read during copy"))?;
                if (bytes.len() as u64) < item.size {
                    return Err(format!(
                        "{remote} truncated: {} of {} bytes",
                        bytes.len(),
                        item.size
                    ));
                }
                *total = total.saturating_add(bytes.len() as u64);
                if *total > super::MAX_COPY_BYTES {
                    return Err(format!(
                        "remote copy of {path} exceeds {} bytes",
                        super::MAX_COPY_BYTES
                    ));
                }
                copy_file_to(&local, &bytes)?;
            }
        }
        Ok(())
    }

    fn list_bounded<T: suppaftp::TlsStream>(
        ftp: &mut suppaftp::ImplFtpStream<T>,
        path: &str,
    ) -> suppaftp::FtpResult<Vec<String>> {
        // Same wire text and expected reply as ftp.list() — only the read
        // is bounded. finish() always runs so the control channel stays
        // synchronized even when the cap trips mid-line.
        let (_, mut stream) = ftp.custom_data_command(
            format!("LIST {path}"),
            &[suppaftp::Status::AboutToSend, suppaftp::Status::AlreadyOpen],
        )?;
        let mut deadline = DeadlineRead {
            inner: &mut stream,
            deadline: Instant::now() + TRANSFER_BUDGET,
        };
        let mut bytes = Vec::new();
        let read = (&mut deadline)
            .take(MAX_LIST_BYTES + 1)
            .read_to_end(&mut bytes);
        let finish = stream.finish();
        read.map_err(suppaftp::FtpError::ConnectionError)?;
        if bytes.len() as u64 > MAX_LIST_BYTES {
            return Err(suppaftp::FtpError::ConnectionError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("listing for {path} exceeds {MAX_LIST_BYTES} bytes"),
            )));
        }
        // finish already ran above — its 426 abort reply must not shadow
        // the clearer cap error checked before this propagation.
        finish?;
        Ok(bytes
            .split(|byte| *byte == b'\n')
            .filter_map(|line| {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                (!line.is_empty()).then(|| String::from_utf8_lossy(line).into_owned())
            })
            .collect())
    }

    fn stat_from_list(fs: &mut dyn Fs, path: &str) -> Result<Option<Stat>, String> {
        let path = path.trim_end_matches('/');
        if path.is_empty() {
            return Ok(Some(Stat {
                dir: true,
                size: 0,
                mtime_ns: 0,
            }));
        }
        let Some((parent, name)) = path.rfind('/').map(|index| {
            let parent = if index == 0 { "/" } else { &path[..index] };
            (parent, &path[index + 1..])
        }) else {
            return Ok(None);
        };
        // LIST<dir> errors conflate missing and denied in one 550 - probe
        // the parent: genuinely absent is None, anything else is Err.
        let (items, dropped) = match fs.list_with_dropped(parent) {
            Ok(pair) => pair,
            Err(err) => match fs.stat(parent) {
                Ok(None) => return Ok(None),
                _ => return Err(err),
            },
        };
        if dropped > 0 {
            return Err(format!(
                "{parent} listing dropped {dropped} entr{} - cannot certify whether {path} exists",
                if dropped == 1 { "y" } else { "ies" }
            ));
        }
        // Case-folding servers (IIS FTP) may list a different case
        // than the request sent — but an exact match anywhere in the
        // listing must win over an earlier entry that differs only by
        // case, or a case-sensitive server's same-named sibling stats
        // the wrong file.
        let matched = items.iter().find(|item| item.name == name).or_else(|| {
            items
                .iter()
                .find(|item| item.name.eq_ignore_ascii_case(name))
        });
        Ok(matched.map(|item| Stat {
            dir: item.dir,
            size: item.size,
            mtime_ns: item.mtime_ns,
        }))
    }

    /// `None` for a symlink — not a plain file this connector may read.
    pub(crate) fn stat_mlst(line: &str) -> Option<Stat> {
        let mut dir = false;
        let mut size = 0u64;
        let mut mtime_ns = 0i64;
        // RFC 3659: "fact=v;…; SP name" — facts end at the first space, so a
        // name containing ";type=dir" must not be parsed as a fact.
        // RFC 3659: facts SP pathname — no delimiter or an empty name is a
        // malformed reply, not a file stat.
        let (head, name) = line.trim_start().split_once(' ')?;
        if name.trim().is_empty() {
            return None;
        }
        for fact in head.split(';') {
            let Some((key, value)) = fact.split_once('=') else {
                continue;
            };
            match key.trim().to_ascii_lowercase().as_str() {
                "type" => {
                    let kind = value.trim().to_ascii_lowercase();
                    dir = kind == "dir" || kind == "cdir" || kind == "pdir";
                    if kind.starts_with("os.unix=slink") || kind == "slink" {
                        return None;
                    }
                }
                // A malformed size is a malformed reply, not a 0-byte file.
                "size" => size = value.trim().parse().ok()?,

                "modify" => mtime_ns = modify_ns(value.trim()),
                _ => {}
            }
        }
        Some(Stat {
            dir,
            size,
            mtime_ns,
        })
    }

    fn modify_ns(text: &str) -> i64 {
        if text.len() < 14 || !text.bytes().take(14).all(|byte| byte.is_ascii_digit()) {
            return 0;
        }
        let year: i64 = text[0..4].parse().unwrap_or(0);
        let month: i64 = text[4..6].parse().unwrap_or(0);
        let day: i64 = text[6..8].parse().unwrap_or(0);
        let hour: i64 = text[8..10].parse().unwrap_or(0);
        let minute: i64 = text[10..12].parse().unwrap_or(0);
        let second: i64 = text[12..14].parse().unwrap_or(0);
        // Out-of-range fields are a malformed reply, not a plausible date.
        let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
        let days_in_month = match month {
            2 => 28 + i64::from(leap),
            4 | 6 | 9 | 11 => 30,
            _ => 31,
        };
        if !(1..=12).contains(&month)
            || !(1..=days_in_month).contains(&day)
            || hour > 23
            || minute > 59
            || second > 60
        {
            return 0;
        }
        // RFC 3659 permits ".frac" — honor it and reject anything else.
        let frac_ns: i64 = match text[14..].strip_prefix('.') {
            Some(digits)
                if !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()) =>
            {
                let mut padded = digits[..digits.len().min(9)].to_owned();
                while padded.len() < 9 {
                    padded.push('0');
                }
                padded.parse().unwrap_or(0)
            }
            None if text.len() == 14 => 0,
            _ => return 0,
        };
        let days = days_from_civil(year, month, day);
        // A server-supplied modify year can overflow the nanosecond multiply.
        (days * 86_400 + hour * 3_600 + minute * 60 + second)
            .saturating_mul(1_000_000_000)
            .saturating_add(frac_ns)
    }

    /// RFC 9110 IMF-fixdate: "Wed, 21 Oct 2015 07:28:00 GMT" → ns since
    /// the epoch. Anything else answers 0 (no stamp), the pre-existing
    /// behavior for a missing Last-Modified.
    fn http_date_ns(text: &str) -> i64 {
        let Some(rest) = text.trim().split_once(',').map(|(_, tail)| tail.trim()) else {
            return 0;
        };
        let mut parts = rest.split_whitespace();
        let (Some(day), Some(month), Some(year), Some(clock)) = (
            parts.next().and_then(|v| v.parse::<i64>().ok()),
            parts.next(),
            parts.next().and_then(|v| v.parse::<i64>().ok()),
            parts.next(),
        ) else {
            return 0;
        };
        let month = match month {
            "Jan" => 1,
            "Feb" => 2,
            "Mar" => 3,
            "Apr" => 4,
            "May" => 5,
            "Jun" => 6,
            "Jul" => 7,
            "Aug" => 8,
            "Sep" => 9,
            "Oct" => 10,
            "Nov" => 11,
            "Dec" => 12,
            _ => return 0,
        };
        let mut hms = clock.split(':');
        let (Some(hour), Some(minute), Some(second)) = (
            hms.next().and_then(|v| v.parse::<i64>().ok()),
            hms.next().and_then(|v| v.parse::<i64>().ok()),
            hms.next().and_then(|v| v.parse::<i64>().ok()),
        ) else {
            return 0;
        };
        if !(1..=31).contains(&day)
            || !(1900..=9999).contains(&year)
            || hour > 23
            || minute > 59
            || second > 60
        {
            return 0;
        }
        (days_from_civil(year, month, day) * 86_400 + hour * 3_600 + minute * 60 + second)
            .saturating_mul(1_000_000_000)
    }

    fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
        let year = if month <= 2 { year - 1 } else { year };
        let era = if year >= 0 { year } else { year - 399 } / 400;
        let yoe = year - era * 400;
        let month_index = if month > 2 { month - 3 } else { month + 9 };
        let doy = (153 * month_index + 2) / 5 + day - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146_097 + doe - 719_468
    }

    fn missing_ftp(err: &suppaftp::FtpError) -> bool {
        match err {
            // 450 is a transient "file busy" — treating it as missing makes a
            // locked file silently vanish from discovery.
            suppaftp::FtpError::UnexpectedResponse(response) => {
                matches!(response.status as u32, 550)
            }
            _ => false,
        }
    }

    fn map_ftp_auth(err: suppaftp::FtpError) -> String {
        if ftp_auth(&err) {
            location::auth_error("the ftp server refused the password")
        } else {
            err.to_string()
        }
    }

    fn map_ftp(err: suppaftp::FtpError) -> String {
        if ftp_auth(&err) {
            location::auth_error("the ftp server refused the password")
        } else {
            err.to_string()
        }
    }

    fn ftp_auth(err: &suppaftp::FtpError) -> bool {
        match err {
            // 421 is "service not available" (a busy/restarting server), not a
            // credential failure — mapping it to an auth prompt can never win.
            suppaftp::FtpError::UnexpectedResponse(response) => {
                matches!(response.status as u32, 332 | 430 | 530)
            }
            // A banner or deny message containing "password" is not a
            // credential refusal - only the numeric codes are.
            _ => false,
        }
    }

    fn tls_config() -> Result<suppaftp::rustls::ClientConfig, String> {
        let mut roots = suppaftp::rustls::RootCertStore::empty();
        let loaded = rustls_native_certs::load_native_certs();
        if loaded.certs.is_empty() {
            let detail = loaded
                .errors
                .first()
                .map(|err| err.to_string())
                .unwrap_or_else(|| {
                    "the system certificate store has no certificates for FTPS".into()
                });
            return Err(detail);
        }
        for cert in loaded.certs {
            roots.add(cert).map_err(|err| err.to_string())?;
        }
        let provider = Arc::new(suppaftp::rustls::crypto::ring::default_provider());
        Ok(
            suppaftp::rustls::ClientConfig::builder_with_provider(provider)
                .with_protocol_versions(suppaftp::rustls::DEFAULT_VERSIONS)
                .map_err(|err| err.to_string())?
                .with_root_certificates(roots)
                .with_no_client_auth(),
        )
    }

    struct HttpFs {
        url: String,
        username: String,
        password: String,
        own_path: String,
    }

    impl HttpFs {
        // The connector sees one archive URL: its own path, or an ancestor
        // probe like  — never a child or sibling that would fabricate.
        fn owns(&self, path: &str) -> bool {
            let path = path.trim_end_matches('/');
            let own = self.own_path.trim_end_matches('/');
            path.is_empty() || own == path || own.starts_with(&format!("{path}/"))
        }
    }

    impl Fs for HttpFs {
        fn list(&mut self, _path: &str) -> Result<Vec<Item>, String> {
            Err("an http location is one archive, not a folder".into())
        }

        fn read(&mut self, path: &str) -> Result<Option<Vec<u8>>, String> {
            // Same contract as stat — answering for a sibling/child path
            // fabricates objects (e.g. a nested-marker gate) that do not
            // exist. An ancestor probe answers for the archive it roots.
            if !self.owns(path) {
                return Ok(None);
            }
            let bytes = http_get(&self.url, &self.username, &self.password)?;
            Ok(Some(bytes))
        }

        fn stat(&mut self, path: &str) -> Result<Option<Stat>, String> {
            // The connector can only see its archive URL — answering Some
            // for a child path fabricates objects that do not exist.
            if path.trim_end_matches('/') != self.own_path.trim_end_matches('/') {
                return Ok(None);
            }
            Ok(Some(http_stat(&self.url, &self.username, &self.password)?))
        }

        fn copy_to(&mut self, path: &str, dest: &Path) -> Result<(), String> {
            if !self.owns(path) {
                return Err("an http location can only copy its own archive".into());
            }
            let bytes = http_get(&self.url, &self.username, &self.password)?;
            // A close-delimited or truncated body has no Content-Length
            // contract — compare against HEAD like sftp/ftp do. A failed
            // HEAD must not skip the check: that is exactly when a truncated
            // body needs catching.
            if let Some(stat) = self.stat(path)? {
                if stat.size > 0 && (bytes.len() as u64) < stat.size {
                    return Err(format!(
                        "{path} truncated: {} of {} bytes",
                        bytes.len(),
                        stat.size
                    ));
                }
            }
            copy_file_to(dest, &bytes)
        }

        fn remove(&mut self, _path: &str) -> Result<(), String> {
            Err("an http location is read-only".into())
        }
    }

    fn http_agent() -> Result<ureq::Agent, String> {
        // The agent owns the connection pool — materialize pays stamp HEAD +
        // copy GET, and a per-call agent pays a fresh handshake each time.
        static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
        if let Some(agent) = AGENT.get() {
            return Ok(agent.clone());
        }
        let timeout = Some(location::connect_timeout());
        let config = ureq::Agent::config_builder()
            .timeout_connect(timeout)
            .timeout_send_request(timeout)
            .timeout_recv_response(timeout)
            // recv_body is a TOTAL budget from response headers — the 20 s
            // connect timeout can never fit a large archive. per_read keeps
            // stall detection instead.
            .timeout_recv_body(None)
            .timeout_per_read(timeout)
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .provider(ureq::tls::TlsProvider::NativeTls)
                    .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                    .build(),
            )
            .build();
        let agent: ureq::Agent = config.into();
        Ok(AGENT.get_or_init(|| agent.clone()).clone())
    }

    fn http_get(url: &str, username: &str, password: &str) -> Result<Vec<u8>, String> {
        let mut response = authed(http_agent()?.get(url), username, password)?
            .call()
            .map_err(map_http)?;
        let mut bytes = Vec::new();
        let mut body = response.body_mut().as_reader();
        DeadlineRead {
            inner: &mut body,
            deadline: Instant::now() + TRANSFER_BUDGET,
        }
        .take(MAX_OBJECT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| err.to_string())?;
        if bytes.len() as u64 > MAX_OBJECT_BYTES {
            return Err(format!("{url} is bigger than {MAX_OBJECT_BYTES} bytes"));
        }
        Ok(bytes)
    }

    fn http_stat(url: &str, username: &str, password: &str) -> Result<Stat, String> {
        // ponytail: a server that rejects HEAD keeps a zero stamp and the
        // archive re-downloads on every materialize — safe, just slow.
        let response = authed(http_agent()?.head(url), username, password)?.call();
        let response = match response {
            Ok(response) => response,
            Err(ureq::Error::StatusCode(405)) | Err(ureq::Error::StatusCode(501)) => {
                return Ok(Stat {
                    dir: false,
                    size: 0,
                    mtime_ns: 0,
                })
            }
            Err(err) => return Err(map_http(err)),
        };
        let size = response
            .headers()
            .get("content-length")
            .and_then(|value| value.to_str().ok())
            .and_then(|text| text.parse().ok())
            .unwrap_or(0);
        // Last-Modified gives the stamp cache a real mtime — without it
        // every materialize re-downloads the archive under the COPY lock.
        let mtime_ns = response
            .headers()
            .get("last-modified")
            .and_then(|value| value.to_str().ok())
            .map(http_date_ns)
            .unwrap_or(0);
        Ok(Stat {
            dir: false,
            size,
            mtime_ns,
        })
    }

    fn authed<B>(
        request: ureq::RequestBuilder<B>,
        username: &str,
        password: &str,
    ) -> Result<ureq::RequestBuilder<B>, String> {
        if username.is_empty() && password.is_empty() {
            return Ok(request);
        }
        Ok(request.header("Authorization", &basic_auth(username, password)?))
    }

    fn basic_auth(username: &str, password: &str) -> Result<String, String> {
        // The first colon is the wire delimiter — a colon-bearing username
        // silently authenticates as a different pair.
        if username.contains(':') {
            return Err("username cannot contain a colon".into());
        }
        let raw = format!("{username}:{password}");
        Ok(format!("Basic {}", base64(raw.as_bytes())))
    }

    fn base64(bytes: &[u8]) -> String {
        const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        let mut index = 0;
        while index + 3 <= bytes.len() {
            let value = ((bytes[index] as u32) << 16)
                | ((bytes[index + 1] as u32) << 8)
                | bytes[index + 2] as u32;
            out.push(TABLE[((value >> 18) & 63) as usize] as char);
            out.push(TABLE[((value >> 12) & 63) as usize] as char);
            out.push(TABLE[((value >> 6) & 63) as usize] as char);
            out.push(TABLE[(value & 63) as usize] as char);
            index += 3;
        }
        let rest = bytes.len() - index;
        if rest == 1 {
            let value = (bytes[index] as u32) << 16;
            out.push(TABLE[((value >> 18) & 63) as usize] as char);
            out.push(TABLE[((value >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        } else if rest == 2 {
            let value = ((bytes[index] as u32) << 16) | ((bytes[index + 1] as u32) << 8);
            out.push(TABLE[((value >> 18) & 63) as usize] as char);
            out.push(TABLE[((value >> 12) & 63) as usize] as char);
            out.push(TABLE[((value >> 6) & 63) as usize] as char);
            out.push('=');
        }
        out
    }

    fn map_http(err: ureq::Error) -> String {
        match err {
            ureq::Error::StatusCode(401) => {
                location::auth_error("the archive URL refused the password")
            }
            other => other.to_string(),
        }
    }

    fn resolve(host: &str, port: u16) -> Result<Vec<std::net::SocketAddr>, String> {
        let host = host.trim_matches(['[', ']']);
        let text = if host.contains(':') {
            format!("[{host}]:{port}")
        } else {
            format!("{host}:{port}")
        };
        // ponytail: getaddrinfo has no stdlib timeout — a dead resolver or
        // VPN drop blocks past connect_timeout, and callers hold the
        // process-global COPY lock while it stalls. Bounding it needs a
        // helper thread + recv_timeout; until then every timeout below
        // starts only after resolution returns.
        let addrs: Vec<_> = text
            .to_socket_addrs()
            .map_err(|err| err.to_string())?
            .collect();
        if addrs.is_empty() {
            return Err(format!("could not resolve {text}"));
        }
        Ok(addrs)
    }

    /// Every resolved record gets a shot — a dead first address should not
    /// wedge the connect when a sibling A/AAAA answers.
    fn connect_any(host: &str, port: u16) -> Result<std::net::TcpStream, String> {
        let mut last_err = String::new();
        for addr in resolve(host, port)? {
            match std::net::TcpStream::connect_timeout(&addr, location::connect_timeout()) {
                Ok(tcp) => return Ok(tcp),
                Err(err) => last_err = err.to_string(),
            }
        }
        Err(last_err)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        struct ListFs {
            items: Vec<Item>,
            dropped: usize,
        }

        impl Fs for ListFs {
            fn list(&mut self, _path: &str) -> Result<Vec<Item>, String> {
                Ok(self
                    .items
                    .iter()
                    .map(|item| Item {
                        name: item.name.clone(),
                        dir: item.dir,
                        size: item.size,
                        mtime_ns: item.mtime_ns,
                    })
                    .collect())
            }

            fn list_with_dropped(&mut self, path: &str) -> Result<(Vec<Item>, usize), String> {
                Ok((self.list(path)?, self.dropped))
            }

            fn read(&mut self, _path: &str) -> Result<Option<Vec<u8>>, String> {
                Ok(None)
            }

            fn stat(&mut self, _path: &str) -> Result<Option<Stat>, String> {
                Ok(None)
            }

            fn copy_to(&mut self, _path: &str, _dest: &Path) -> Result<(), String> {
                Err("unused".into())
            }

            fn remove(&mut self, _path: &str) -> Result<(), String> {
                Err("unused".into())
            }
        }

        fn listed(name: &str, size: u64) -> Item {
            Item {
                name: name.to_owned(),
                dir: false,
                size,
                mtime_ns: 0,
            }
        }

        #[test]
        fn stat_from_list_prefers_the_exact_case_over_an_earlier_variant() {
            // A case-sensitive server can hold both `Sess` and `sess` — the
            // single-pass icase match used to stat `Sess` for `sess`.
            let mut fs = ListFs {
                items: vec![listed("Sess", 100), listed("sess", 200)],
                dropped: 0,
            };
            let exact = stat_from_list(&mut fs, "/root/sess").unwrap().unwrap();
            assert_eq!(exact.size, 200);
            // No exact spelling anywhere: the case-insensitive fallback
            // still serves case-folding servers.
            let folded = stat_from_list(&mut fs, "/root/SESS").unwrap().unwrap();
            assert_eq!(folded.size, 100);
            assert!(stat_from_list(&mut fs, "/root/absent").unwrap().is_none());
        }

        #[test]
        fn stat_from_list_errors_when_the_parent_listing_is_partial() {
            // The target may be the dropped line itself; an incomplete parent
            // listing cannot certify absence as Ok(None).
            let mut fs = ListFs {
                items: Vec::new(),
                dropped: 1,
            };
            let err = stat_from_list(&mut fs, "/root/input_map.csv")
                .err()
                .expect("a partial listing cannot certify absence");
            assert!(err.contains("dropped"), "{err}");
        }

        #[test]
        fn parse_ftp_list_counts_dropped_lines_and_strict_refuses_them() {
            let lines = vec![
                "total 2".to_owned(),
                "-rw-r--r-- 1 user group 1234 Nov 5 13:46 example.txt".to_owned(),
                "drwxr-xr-x 2 user group 4096 Nov 5 13:46 subdir".to_owned(),
                "this line is not a listing entry at all".to_owned(),
            ];
            let (items, failed) = parse_ftp_list(&lines, "/x", false).unwrap();
            // The banner is neither an entry nor a failure; the noise line
            // is one drop out of four.
            assert_eq!(failed, 1);
            assert_eq!(items.len(), 2);
            assert_eq!(items[0].name, "example.txt");
            assert!(!items[0].dir);
            assert_eq!(items[0].size, 1234);
            assert!(items[1].dir);
            assert!(parse_ftp_list(&lines, "/x", true).is_err());
            // Every line noise is an unrecognized reply format, not an
            // empty directory.
            let noise = vec!["noise".to_owned(), "more noise".to_owned()];
            assert!(parse_ftp_list(&noise, "/x", false).is_err());
        }

        #[test]
        fn listing_facts_and_base64_cover_the_helpers() {
            let dir = stat_mlst("type=dir;size=4;modify=19700101000000; name").unwrap();
            assert!(dir.dir);
            assert_eq!(dir.size, 4);
            assert_eq!(dir.mtime_ns, 0);
            let file = stat_mlst("type=file;size=12;modify=not-a-time; junk").unwrap();
            assert!(!file.dir);
            assert_eq!(file.size, 12);
            // A filename containing ";type=dir" must not inject a fact.
            let inject = stat_mlst("type=file;size=4;modify=20200102150403; a;type=dir").unwrap();
            assert!(!inject.dir);
            // A symlink is absent to this connector — RETR would follow it
            // to an arbitrary target on the server.
            assert!(stat_mlst("type=OS.unix=slink:/etc/passwd;size=1; name").is_none());
            assert_eq!(modify_ns("short"), 0);
            assert_eq!(
                modify_ns("20200102150403"),
                days_from_civil(2020, 1, 2) * 86_400 * 1_000_000_000
                    + (15 * 3_600 + 4 * 60 + 3) * 1_000_000_000
            );
            assert_eq!(days_from_civil(1970, 1, 1), 0);
            assert!(days_from_civil(1969, 12, 31) < 0);
            assert_eq!(modify_ns("20230229120000"), 0);
            assert_eq!(modify_ns("20230431235959"), 0);
            assert!(modify_ns("20240229120000") > 0);
            assert_eq!(resolve("127.0.0.1", 9).unwrap()[0].port(), 9);
            assert_eq!(resolve("[::1]", 9).unwrap()[0].port(), 9);
            assert!(tls_config().is_ok());
            assert_eq!(base64(b"a"), "YQ==");
            assert_eq!(base64(b"ab"), "YWI=");
            assert_eq!(base64(b"abc"), "YWJj");
            assert!(basic_auth("ada", "secret").unwrap().starts_with("Basic "));
            assert!(basic_auth("ada:x", "secret").is_err());
        }
    }
}

fn copy_file_to(dest: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|err| err.to_string())?;
    }
    let mut file = File::create(dest).map_err(|err| err.to_string())?;
    file.write_all(bytes).map_err(|err| err.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::location::Scheme;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    // [req:SK-CYB-003] [req:SK-CYB-004]
    #[test]
    fn windows_unsafe_remote_names_are_rejected() {
        for bad in [
            "a?b", "x:y", "con", "NUL.txt", "com1", "lpt9", "trail ", "trail.", "a/b", "a\\b",
        ] {
            assert!(crate::remote::unsafe_local_name(bad), "{bad}");
        }
        for ok in ["spot_data.csv", "layer-0", "run_1", "annulus"] {
            assert!(!crate::remote::unsafe_local_name(ok), "{ok}");
        }
    }

    fn remote(
        canonical: &str,
        scheme: Scheme,
        host: &str,
        port: Option<u16>,
    ) -> crate::location::Remote {
        crate::location::Remote {
            canonical: canonical.to_owned(),
            query: String::new(),
            scheme,
            username: String::new(),
            password: None,
            host: host.to_owned(),
            port,
            path: "/root".into(),
        }
    }

    fn serve(status: &'static [u8]) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for _ in 0..8 {
                let Ok((mut sock, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let _ = sock.read(&mut buf);
                let _ = sock.write_all(status);
            }
        });
        port
    }

    #[test]
    fn a_memory_tree_lists_reads_and_copies() {
        let canonical = format!("fixture://memory/{}", std::process::id());
        install_fixture(
            &canonical,
            "/root",
            &[("a.txt", b"hello"), ("dir/b.txt", b"yo")],
            true,
        );
        let spec = remote(&canonical, Scheme::Http, "", None);
        assert!(connect(&spec, "").is_err());
        let mut fs = connect(&spec, "secret").unwrap();
        let names = fs.list("/root").unwrap();
        assert!(names.iter().any(|item| item.name == "a.txt" && !item.dir));
        assert!(names.iter().any(|item| item.name == "dir" && item.dir));
        assert_eq!(fs.read("/root/a.txt").unwrap().unwrap(), b"hello");
        assert!(fs.read("/root/missing").unwrap().is_none());
        assert_eq!(fs.read_prefix("/root/a.txt", 2).unwrap().unwrap(), b"he");
        assert!(fs.read_prefix("/root/missing", 2).unwrap().is_none());
        let file = fs.stat("/root/a.txt").unwrap().unwrap();
        assert!(!file.dir && file.size == 5);
        assert!(fs.stat("/root").unwrap().unwrap().dir);
        assert!(fs.stat("/root/missing").unwrap().is_none());
        let dest = std::env::temp_dir().join(format!("scan-kit-remote-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dest);
        fs.copy_to("/root/a.txt", &dest.join("a.txt")).unwrap();
        assert_eq!(fs::read(dest.join("a.txt")).unwrap(), b"hello");
        fs.copy_to("/root", &dest.join("tree")).unwrap();
        assert_eq!(fs::read(dest.join("tree/dir/b.txt")).unwrap(), b"yo");
        assert!(fs.copy_to("/root/absent", &dest.join("absent")).is_err());
        assert!(fixture_copies(&canonical) >= 2);
        let mut child = spec.clone();
        child.canonical = format!("{canonical}/nested");
        assert!(connect(&child, "secret").is_ok());
        let smb = remote("smb://share", Scheme::Smb, "share", None);
        match connect(&smb, "") {
            Err(message) => assert!(message.contains("UNC")),
            Ok(_) => panic!("an smb url is a local path"),
        }
        let _ = fs::remove_dir_all(&dest);
    }

    // [req:SK-SFTW-003]
    #[test]
    fn an_http_archive_reads_stats_and_copies() {
        let ok = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndata";
        let port = serve(ok);
        let url = format!("http://127.0.0.1:{port}/archive.bin");
        let mut spec = remote(&url, Scheme::Http, "127.0.0.1", Some(port));
        spec.username = "ada".into();
        let mut fs = connect(&spec, "secret").unwrap();
        match fs.list("/") {
            Err(message) => assert!(message.contains("one archive")),
            Ok(_) => panic!("http is one archive"),
        }
        assert_eq!(fs.read("/").unwrap().unwrap(), b"data");
        assert_eq!(fs.read_prefix("/", 2).unwrap().unwrap(), b"da");
        // Only the archive's own path stats - a child probe must not
        // fabricate an object the server does not hold.
        let stat = fs.stat("/root").unwrap().unwrap();
        assert!(!stat.dir && stat.size == 4);
        assert!(fs.stat("/root/sess.zip").unwrap().is_none());
        let dest = std::env::temp_dir().join(format!("scan-kit-http-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dest);
        fs.copy_to("/", &dest.join("nested/archive.bin")).unwrap();
        assert_eq!(fs::read(dest.join("nested/archive.bin")).unwrap(), b"data");
        let denied = serve(b"HTTP/1.1 401 NO\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let denied_url = format!("http://127.0.0.1:{denied}/archive.bin");
        let denied_spec = remote(&denied_url, Scheme::Https, "127.0.0.1", Some(denied));
        let mut denied_fs = connect(&denied_spec, "").unwrap();
        assert!(denied_fs.read("/").unwrap_err().contains("password"));
        let head = serve(b"HTTP/1.1 405 NO\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let head_url = format!("http://127.0.0.1:{head}/archive.bin");
        let head_spec = remote(&head_url, Scheme::Http, "127.0.0.1", Some(head));
        let mut head_fs = connect(&head_spec, "").unwrap();
        let missing = head_fs.stat("/root").unwrap().unwrap();
        assert_eq!(missing.size, 0);
        let _ = fs::remove_dir_all(&dest);
    }

    #[test]
    fn an_http_copy_fails_when_the_head_probe_fails() {
        // GET serves the archive but HEAD answers 500 — the truncation check
        // must not be silently skipped on a probe error.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        thread::spawn(move || {
            for _ in 0..8 {
                let Ok((mut sock, _)) = listener.accept() else {
                    break;
                };
                let mut buf = [0u8; 2048];
                let count = sock.read(&mut buf).unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..count]).to_string();
                let response: &[u8] = if request.starts_with("HEAD") {
                    b"HTTP/1.1 500 Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                } else {
                    b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndata"
                };
                let _ = sock.write_all(response);
            }
        });
        let url = format!("http://127.0.0.1:{port}/archive.bin");
        let spec = remote(&url, Scheme::Http, "127.0.0.1", Some(port));
        let mut fs = connect(&spec, "").unwrap();
        let dest =
            std::env::temp_dir().join(format!("scan-kit-http-head-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dest);
        assert!(fs.copy_to("/root", &dest.join("archive.bin")).is_err());
        let _ = fs::remove_dir_all(&dest);
    }

    #[test]
    fn a_malformed_mlst_reply_stats_as_absent() {
        // stat_mlst returns None for both absent and unparseable — callers
        // would silently skip a real object.
        assert!(super::net::stat_mlst("type=file;size=abc; name").is_none());
        assert!(super::net::stat_mlst("type=file;size=12; name").is_some());
    }
}
