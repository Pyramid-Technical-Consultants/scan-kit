//! The plot renderer. Natively it draws offscreen and reads RGBA back for MCP
//! and tests. Built for `wasm32`, the desktop webview draws the same marks into
//! its canvas with WebGPU or WebGL2.

#[cfg(any(test, all(target_arch = "wasm32", feature = "canary-heap")))]
mod canary;
mod dose;
mod payload;
mod render;
mod text;
#[cfg(target_arch = "wasm32")]
mod web;

// Diagnostic heap-canary allocator — wasm dev builds only, never the native
// shell or a default wasm build. The canary module docs cover the build flag.
#[cfg(all(target_arch = "wasm32", feature = "canary-heap"))]
#[global_allocator]
static CANARY_HEAP: canary::CanaryAlloc = canary::CanaryAlloc;

pub use payload::{encode_plot, encode_plot_quality, encode_plot_reusing, plot_header, PlotHeader};
#[cfg(not(target_arch = "wasm32"))]
pub use render::render_plot;
pub use render::{compile_plot_shader, plot_shader_source, Plot, PlotFrame, PlotInput};

#[derive(Debug)]
pub enum GpuError {
    NoAdapter,
    Message(String),
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAdapter => write!(f, "no GPU adapter"),
            Self::Message(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Default adapter and device. Kernels and the offscreen plot both use it.
pub async fn request_device() -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .map_err(|err| match err {
            wgpu::RequestAdapterError::NotFound { .. } => GpuError::NoAdapter,
            other => GpuError::Message(other.to_string()),
        })?;
    let mut limits = wgpu::Limits::default();
    let reported = adapter.limits().max_texture_dimension_3d;
    if reported > limits.max_texture_dimension_3d {
        limits.max_texture_dimension_3d = reported;
    }
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        })
        .await
        .map_err(|err| GpuError::Message(err.to_string()))
}

/// The process-wide offscreen plot device, or `NoAdapter` for the CPU picture.
#[cfg(not(target_arch = "wasm32"))]
fn native_gpu() -> Result<&'static render::PlotGpu, GpuError> {
    // Cache only successes — a transient request_device failure must not be
    // remembered as NoAdapter for the rest of the process. Serialize the
    // cold-start init so parallel callers/tests do not build N duplicate
    // GPU devices at once.
    static GPU: std::sync::OnceLock<render::PlotGpu> = std::sync::OnceLock::new();
    static OPENING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if let Some(gpu) = GPU.get() {
        return Ok(gpu);
    }
    let _opening = OPENING.lock().unwrap_or_else(|err| err.into_inner());
    if let Some(gpu) = GPU.get() {
        return Ok(gpu);
    }
    let gpu = block_on(request_device())
        .and_then(|result| result.ok())
        .and_then(|(device, queue)| {
            render::PlotGpu::new(device, queue, wgpu::TextureFormat::Rgba8Unorm).ok()
        })
        .ok_or(GpuError::NoAdapter)?;
    Ok(GPU.get_or_init(|| gpu))
}

#[cfg(not(target_arch = "wasm32"))]
fn block_on<T>(future: impl std::future::Future<Output = T>) -> Option<T> {
    // A failed runtime build (fd exhaustion) must degrade to the CPU
    // fallback, not panic inside get_or_init.
    Some(
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .ok()?
            .block_on(future),
    )
}
