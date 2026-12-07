//! Intel XeSS 2 complete backend: XeSS Super Resolution (XMX on Intel Arc),
//! XeSS Frame Generation (`xefg_swapchain` in `libxess_fg.dll`), and Intel Xe
//! Low Latency (`libxell.dll`). Loaded dynamically at run time from the user's
//! Intel XeSS SDK folder; Intel's DLLs are never stored in this repository.
//!
//! Switches:
//! - `VICTORY_XESS=1`: replaces the title's FidelityFX upscaling with Intel
//!   XeSS-SR (XMX on Arc Battlemage/Alchemist).
//! - `VICTORY_XESS_MODE`: `native` (or `dlaa`/`aa`), `ultraqualityplus`,
//!   `ultraquality`, `quality`, `balanced`, `performance`, `ultraperformance`.
//! - `VICTORY_XESS_FRAMEGEN=1`: wraps our swap chain with Intel XeSS-FG
//!   (`libxess_fg.dll`) and pairs it with XeLL (`libxell.dll`) for latency
//!   reduction. Supports 2x (and 3x/4x via `VICTORY_XESS_FRAMEGEN_FRAMES` or
//!   `VICTORY_FRAMEGEN_FRAMES` where the GPU/driver reports support).
//! - `VICTORY_XELL=1`: enables Intel XeLL low-latency markers standalone
//!   (enabled automatically whenever `VICTORY_XESS_FRAMEGEN=1`).
//! - `VICTORY_XELL_SLEEP=1`: calls `xellSleep` at frame start.
//! - `VICTORY_XESS_DIR`: folder containing `libxess.dll`, `libxess_fg.dll`,
//!   and `libxell.dll` (default: a `xess` folder beside our executable).
//! - `VICTORY_XESS_JITTER` / `VICTORY_XESS_MV`: optional `[x, y]` sign/scale
//!   multipliers (default `[1.0, 1.0]`).
//! - `VICTORY_XESS_REACTIVE=0`: omits the responsive pixel mask.
//! - `VICTORY_XESS_HUDLESS=0`: omits HUD-less tagging for XeSS-FG.

#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use super::{COLOUR, DEPTH, EXPOSURE, Library, MOTION, OUTPUT, Planes, REACTIVE, Textures, Upscale, plan};

const XESS_DLL: &str = "libxess.dll";
const XESS_FG_DLL: &str = "libxess_fg.dll";
const XELL_DLL: &str = "libxell.dll";

// ---------------------------------------------------------------------------
// Official Intel XeSS 2/3 C ABI (`xess.h`, `xess_d3d12.h`, `xefg_swapchain.h`,
// `xefg_swapchain_d3d12.h`, `xell.h`, `xell_d3d12.h`, all `#pragma pack(8)`).
// ---------------------------------------------------------------------------

#[allow(dead_code)]
pub(crate) mod abi {
    use std::ffi::c_void;
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Dxgi::{DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FULLSCREEN_DESC};
    use windows::core::GUID;

    // XeSS-SR quality settings (`xess_quality_settings_t`).
    pub const QUALITY_ULTRA_PERFORMANCE: i32 = 100;
    pub const QUALITY_PERFORMANCE: i32 = 101;
    pub const QUALITY_BALANCED: i32 = 102;
    pub const QUALITY_QUALITY: i32 = 103;
    pub const QUALITY_ULTRA_QUALITY: i32 = 104;
    pub const QUALITY_ULTRA_QUALITY_PLUS: i32 = 105;
    pub const QUALITY_AA: i32 = 106;

    // XeSS-SR init flags (`xess_init_flags_t`).
    pub const INIT_HIGH_RES_MV: u32 = 1 << 0;
    pub const INIT_INVERTED_DEPTH: u32 = 1 << 1;
    pub const INIT_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
    pub const INIT_RESPONSIVE_PIXEL_MASK: u32 = 1 << 3;
    pub const INIT_LDR_INPUT_COLOR: u32 = 1 << 6;
    pub const INIT_JITTERED_MV: u32 = 1 << 7;
    pub const INIT_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

    // XeSS-FG init flags (`xefg_swapchain_init_flags_t`).
    pub const FG_INIT_INVERTED_DEPTH: u32 = 1 << 0;

    // XeSS-FG resource types (`xefg_swapchain_resource_type_t`).
    pub const FG_RES_HUDLESS_COLOR: u32 = 0;
    pub const FG_RES_DEPTH: u32 = 1;
    pub const FG_RES_MOTION_VECTOR: u32 = 2;
    pub const FG_RES_UI: u32 = 3;
    pub const FG_RES_BACKBUFFER: u32 = 4;

    // XeSS-FG resource validity (`xefg_swapchain_resource_validity_t`).
    pub const FG_RV_UNTIL_NEXT_PRESENT: u32 = 0;
    pub const FG_RV_ONLY_NOW: u32 = 1;

    // XeSS-FG UI modes & composition state.
    pub const FG_UI_MODE_AUTO: u32 = 0;
    pub const FG_UI_COMPOSITION_DISABLED: u32 = 0;
    pub const FG_UI_COMPOSITION_ENABLED: u32 = 1;

    // XeLL marker types (`xell_latency_marker_type_t`).
    pub const XELL_SIMULATION_START: u32 = 0;
    pub const XELL_SIMULATION_END: u32 = 1;
    pub const XELL_RENDERSUBMIT_START: u32 = 2;
    pub const XELL_RENDERSUBMIT_END: u32 = 3;
    pub const XELL_PRESENT_START: u32 = 4;
    pub const XELL_PRESENT_END: u32 = 5;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default)]
    pub struct Version {
        pub major: u16,
        pub minor: u16,
        pub patch: u16,
        pub reserved: u16,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Dim2d {
        pub x: u32,
        pub y: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct XessD3d12InitParams {
        pub output_resolution: Dim2d,
        pub quality_setting: i32,
        pub init_flags: u32,
        pub creation_node_mask: u32,
        pub visible_node_mask: u32,
        pub p_temp_buffer_heap: *mut c_void,
        pub buffer_heap_offset: u64,
        pub p_temp_texture_heap: *mut c_void,
        pub texture_heap_offset: u64,
        pub p_pipeline_library: *mut c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct XessD3d12ExecuteParams {
        pub p_color_texture: *mut c_void,
        pub p_velocity_texture: *mut c_void,
        pub p_depth_texture: *mut c_void,
        pub p_exposure_scale_texture: *mut c_void,
        pub p_responsive_pixel_mask_texture: *mut c_void,
        pub p_output_texture: *mut c_void,
        pub jitter_offset_x: f32,
        pub jitter_offset_y: f32,
        pub exposure_scale: f32,
        pub reset_history: u32,
        pub input_width: u32,
        pub input_height: u32,
        pub input_color_base: Dim2d,
        pub input_motion_vector_base: Dim2d,
        pub input_depth_base: Dim2d,
        pub input_responsive_mask_base: Dim2d,
        pub reserved0: Dim2d,
        pub output_color_base: Dim2d,
        pub p_descriptor_heap: *mut c_void,
        pub descriptor_heap_offset: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct XellSleepParams {
        pub minimum_interval_us: u32,
        /// bit 0: bLowLatencyMode, bit 1: bLowLatencyBoost, bits 2..32: reserved
        pub flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct XefgD3d12InitParams {
        pub p_application_swap_chain: *mut c_void,
        pub init_flags: u32,
        pub max_interpolated_frames: u32,
        pub creation_node_mask: u32,
        pub visible_node_mask: u32,
        pub p_temp_buffer_heap: *mut c_void,
        pub buffer_heap_offset: u64,
        pub p_temp_texture_heap: *mut c_void,
        pub texture_heap_offset: u64,
        pub p_pipeline_library: *mut c_void,
        pub ui_mode: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct XefgD3d12ResourceData {
        pub kind: u32,
        pub validity: u32,
        pub resource_base: Dim2d,
        pub resource_size: Dim2d,
        pub p_resource: *mut c_void,
        pub incoming_state: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct XefgFrameConstants {
        pub view_matrix: [f32; 16],
        pub projection_matrix: [f32; 16],
        pub jitter_offset_x: f32,
        pub jitter_offset_y: f32,
        pub motion_vector_scale_x: f32,
        pub motion_vector_scale_y: f32,
        pub reset_history: u32,
        pub frame_render_time: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct XefgProperties {
        pub required_descriptor_count: u32,
        pub temp_buffer_heap_size: u64,
        pub temp_texture_heap_size: u64,
        pub constant_buffer_size: u64,
        pub max_supported_interpolations: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct XefgPresentStatus {
        pub frames_presented: u32,
        pub frame_gen_result: i32,
        pub is_frame_gen_enabled: u32,
    }

    // Compile-time ABI size assertions matching x86_64 `#pragma pack(push, 8)`.
    const _: () = assert!(size_of::<Version>() == 8);
    const _: () = assert!(size_of::<Dim2d>() == 8);
    const _: () = assert!(size_of::<XessD3d12InitParams>() == 64);
    const _: () = assert!(size_of::<XessD3d12ExecuteParams>() == 136);
    const _: () = assert!(size_of::<XellSleepParams>() == 8);
    const _: () = assert!(size_of::<XefgD3d12InitParams>() == 72);
    const _: () = assert!(size_of::<XefgD3d12ResourceData>() == 40);
    const _: () = assert!(size_of::<XefgFrameConstants>() == 152);
    const _: () = assert!(size_of::<XefgProperties>() == 40);
    const _: () = assert!(size_of::<XefgPresentStatus>() == 12);

    // Logging levels shared by `xess_logging_level_t` and `xefg_swapchain_logging_level_t`.
    pub const LOG_WARNING: i32 = 2;
    pub const LOG_ERROR: i32 = 3;

    // Function pointer signatures — XeSS-SR (`libxess.dll`).
    pub type XessAppLogCallback = unsafe extern "C" fn(*const std::ffi::c_char, i32);
    pub type XessGetVersion = unsafe extern "C" fn(*mut Version) -> i32;
    pub type XessD3d12CreateContext = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
    pub type XessSetLoggingCallback = unsafe extern "C" fn(*mut c_void, i32, Option<XessAppLogCallback>) -> i32;
    pub type XessD3d12Init = unsafe extern "C" fn(*mut c_void, *const XessD3d12InitParams) -> i32;
    pub type XessD3d12Execute = unsafe extern "C" fn(*mut c_void, *mut c_void, *const XessD3d12ExecuteParams) -> i32;
    pub type XessDestroyContext = unsafe extern "C" fn(*mut c_void) -> i32;
    pub type XessGetOptimalInputResolution =
        unsafe extern "C" fn(*mut c_void, *const Dim2d, i32, *mut Dim2d, *mut Dim2d, *mut Dim2d) -> i32;
    pub type XessSetVelocityScale = unsafe extern "C" fn(*mut c_void, f32, f32) -> i32;
    pub type XessSetJitterScale = unsafe extern "C" fn(*mut c_void, f32, f32) -> i32;

    // Function pointer signatures — XeLL (`libxell.dll`).
    pub type XellGetVersion = unsafe extern "C" fn(*mut Version) -> i32;
    pub type XellD3d12CreateContext = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
    pub type XellSetSleepMode = unsafe extern "C" fn(*mut c_void, *const XellSleepParams) -> i32;
    pub type XellSleep = unsafe extern "C" fn(*mut c_void, u32) -> i32;
    pub type XellAddMarkerData = unsafe extern "C" fn(*mut c_void, u32, u32) -> i32;
    pub type XellDestroyContext = unsafe extern "C" fn(*mut c_void) -> i32;

    // Function pointer signatures — XeSS-FG (`libxess_fg.dll`).
    pub type XefgAppLogCallback = unsafe extern "C" fn(*const std::ffi::c_char, i32, *mut c_void);
    pub type XefgGetVersion = unsafe extern "C" fn(*mut Version) -> i32;
    pub type XefgD3d12CreateContext = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
    pub type XefgSetLoggingCallback = unsafe extern "C" fn(*mut c_void, i32, Option<XefgAppLogCallback>, *mut c_void) -> i32;
    pub type XefgGetProperties = unsafe extern "C" fn(*mut c_void, *mut XefgProperties) -> i32;
    pub type XefgSetLatencyReduction = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
    pub type XefgD3d12InitFromSwapChainDesc = unsafe extern "C" fn(
        *mut c_void,
        HWND,
        *const DXGI_SWAP_CHAIN_DESC1,
        *const DXGI_SWAP_CHAIN_FULLSCREEN_DESC,
        *mut c_void,
        *mut c_void,
        *const XefgD3d12InitParams,
    ) -> i32;
    pub type XefgD3d12GetSwapChainPtr = unsafe extern "C" fn(*mut c_void, *const GUID, *mut *mut c_void) -> i32;
    pub type XefgSetEnabled = unsafe extern "C" fn(*mut c_void, u32) -> i32;
    pub type XefgSetPresentId = unsafe extern "C" fn(*mut c_void, u32) -> i32;
    pub type XefgTagFrameConstants = unsafe extern "C" fn(*mut c_void, u32, *const XefgFrameConstants) -> i32;
    pub type XefgD3d12TagFrameResource = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const XefgD3d12ResourceData) -> i32;
    pub type XefgGetLastPresentStatus = unsafe extern "C" fn(*mut c_void, *mut XefgPresentStatus) -> i32;
    pub type XefgSetUiCompositionState = unsafe extern "C" fn(*mut c_void, u32) -> i32;
    pub type XefgDestroy = unsafe extern "C" fn(*mut c_void) -> i32;

    pub fn result_name(code: i32) -> &'static str {
        match code {
            0 => "SUCCESS",
            1 => "WARNING_NONEXISTING_FOLDER",
            2 => "WARNING_OLD_DRIVER",
            3 => "WARNING_TOO_FEW_FRAMES",
            4 => "WARNING_FRAMES_ID_MISMATCH",
            5 => "WARNING_MISSING_PRESENT_STATUS",
            6 => "WARNING_RESOURCE_SIZES_MISMATCH",
            -1 => "ERROR_UNSUPPORTED_DEVICE",
            -2 => "ERROR_UNSUPPORTED_DRIVER",
            -3 => "ERROR_UNINITIALIZED",
            -4 => "ERROR_INVALID_ARGUMENT",
            -5 => "ERROR_DEVICE_OUT_OF_MEMORY",
            -6 => "ERROR_DEVICE",
            -7 => "ERROR_NOT_IMPLEMENTED",
            -8 => "ERROR_INVALID_CONTEXT",
            -9 => "ERROR_OPERATION_IN_PROGRESS",
            -10 => "ERROR_UNSUPPORTED",
            -11 => "ERROR_CANT_LOAD_LIBRARY",
            -12 => "ERROR_WRONG_CALL_ORDER_OR_MISMATCH_INPUT",
            -13 => "ERROR_INCORRECT_OUTPUT_RESOURCES",
            -14 => "ERROR_INCORRECT_INPUT_RESOURCES",
            -15 => "ERROR_LATENCY_REDUCTION_UNSUPPORTED",
            -16 => "ERROR_LATENCY_REDUCTION_FUNCTION_MISSING",
            -17 => "ERROR_HRESULT_FAILURE",
            -18 => "ERROR_DXGI_INVALID_CALL",
            -19 => "ERROR_POINTER_STILL_IN_USE",
            -20 => "ERROR_INVALID_DESCRIPTOR_HEAP",
            -21 => "ERROR_WRONG_CALL_ORDER",
            _ => "ERROR_UNKNOWN",
        }
    }
}

/// Switches for Intel XeSS 2, read from the environment once.
#[derive(Clone, Debug)]
pub struct Asked {
    pub sr: bool,
    pub fg: bool,
    pub xell: bool,
    pub xell_sleep: bool,
    pub dir: PathBuf,
    pub mode: plan::Mode,
    pub fg_frames: u32,
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
    pub reactive: bool,
    pub hudless: bool,
}

impl Asked {
    pub fn from_env() -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).ok();
        let on = |name: &str| var(name).is_some_and(|v| v.trim() == "1");
        let sr = on("VICTORY_XESS");
        let fg = on("VICTORY_XESS_FRAMEGEN");
        let xell = fg || on("VICTORY_XELL");
        let mode_var = var("VICTORY_XESS_MODE").or_else(|| var("VICTORY_DLSS_MODE"));
        let mode = match mode_var {
            Some(name) => plan::Mode::from_name(&name).ok_or_else(|| {
                format!(
                    "VICTORY_XESS_MODE={name}: not one of native/dlaa, ultraqualityplus, ultraquality, quality, balanced, performance, ultraperformance"
                )
            })?,
            None if fg && !sr => plan::Mode::Dlaa,
            None => plan::Mode::Quality,
        };
        let fg_frames = var("VICTORY_XESS_FRAMEGEN_FRAMES")
            .or_else(|| var("VICTORY_FRAMEGEN_FRAMES"))
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|n| (2..=4).contains(n))
            .unwrap_or(2);
        let hudless = var("VICTORY_XESS_HUDLESS")
            .or_else(|| var("VICTORY_FRAMEGEN_HUDLESS"))
            .is_none_or(|v| v.trim() != "0");
        Ok(Asked {
            sr,
            fg,
            xell,
            xell_sleep: on("VICTORY_XELL_SLEEP"),
            dir: dir_from_env(),
            mode,
            fg_frames,
            jitter: plan::pair(var("VICTORY_XESS_JITTER").as_deref()),
            mvec: plan::pair(var("VICTORY_XESS_MV").as_deref()),
            reactive: var("VICTORY_XESS_REACTIVE").is_none_or(|v| v.trim() != "0"),
            hudless,
        })
    }

    pub fn any(&self) -> bool {
        self.sr || self.fg || self.xell
    }
}

/// What [`init`] loaded for Intel XeSS 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Available {
    pub sr: bool,
    pub fg: bool,
    pub xell: bool,
}

pub(crate) fn dir_from_env() -> PathBuf {
    if let Ok(dir) = std::env::var("VICTORY_XESS_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("xess")))
        .unwrap_or_else(|| PathBuf::from("xess"))
}

pub(crate) fn fg_asked_from_env() -> bool {
    std::env::var("VICTORY_XESS_FRAMEGEN").is_ok_and(|v| v.trim() == "1")
}

// ---------------------------------------------------------------------------
// Loaded DLL tables and runtime state.
// ---------------------------------------------------------------------------

struct XessLib {
    _library: Library,
    get_version: abi::XessGetVersion,
    create_context: abi::XessD3d12CreateContext,
    set_logging: Option<abi::XessSetLoggingCallback>,
    init: abi::XessD3d12Init,
    execute: abi::XessD3d12Execute,
    destroy: abi::XessDestroyContext,
    get_optimal: Option<abi::XessGetOptimalInputResolution>,
    set_velocity_scale: Option<abi::XessSetVelocityScale>,
    set_jitter_scale: Option<abi::XessSetJitterScale>,
}

struct XellLib {
    _library: Library,
    get_version: Option<abi::XellGetVersion>,
    create_context: abi::XellD3d12CreateContext,
    set_sleep_mode: abi::XellSetSleepMode,
    sleep: abi::XellSleep,
    add_marker: abi::XellAddMarkerData,
    destroy: abi::XellDestroyContext,
}

struct XefgLib {
    _library: Library,
    get_version: Option<abi::XefgGetVersion>,
    create_context: abi::XefgD3d12CreateContext,
    set_logging: Option<abi::XefgSetLoggingCallback>,
    get_properties: Option<abi::XefgGetProperties>,
    set_latency_reduction: abi::XefgSetLatencyReduction,
    init_from_desc: abi::XefgD3d12InitFromSwapChainDesc,
    get_swap_chain_ptr: abi::XefgD3d12GetSwapChainPtr,
    set_enabled: abi::XefgSetEnabled,
    set_present_id: abi::XefgSetPresentId,
    tag_constants: abi::XefgTagFrameConstants,
    tag_resource: abi::XefgD3d12TagFrameResource,
    get_status: Option<abi::XefgGetLastPresentStatus>,
    set_ui_composition: Option<abi::XefgSetUiCompositionState>,
    destroy: abi::XefgDestroy,
}

struct SrState {
    ctx: *mut c_void,
    /// Persistent D3D12 pipeline library passed to `xessD3D12Init`; declared
    /// before `_pipeline_blob` so the COM object drops while the backing bytes
    /// are still alive.
    pipeline_library: Option<ID3D12PipelineLibrary>,
    _pipeline_blob: Vec<u8>,
    initialized: Option<([u32; 2], i32, u32)>,
    last_velocity_scale: Option<[f32; 2]>,
    last_jitter_scale: Option<[f32; 2]>,
}

fn xess_pipeline_cache_path() -> Option<PathBuf> {
    std::env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("victory").join("cache").join("xess-pso.bin"))
}

fn open_xess_pipeline_library(device: &ID3D12Device) -> Option<(ID3D12PipelineLibrary, Vec<u8>)> {
    let dev1: ID3D12Device1 = device.cast().ok()?;
    if let Some(path) = xess_pipeline_cache_path()
        && let Ok(bytes) = std::fs::read(&path)
        && !bytes.is_empty()
    {
        // SAFETY: `bytes` is returned alongside the library and kept alive for
        // its entire lifetime in `SrState`.
        match unsafe { dev1.CreatePipelineLibrary::<ID3D12PipelineLibrary>(&bytes) } {
            Ok(lib) => {
                tracing::info!(
                    bytes = bytes.len(),
                    path = %path.display(),
                    "Intel XeSS-SR: pipeline library loaded from cache"
                );
                return Some((lib, bytes));
            }
            Err(e) => {
                tracing::info!(
                    error = %e,
                    "Intel XeSS-SR: cached pipeline library rejected (driver/SDK changed); starting empty"
                );
            }
        }
    }
    let mut out = std::ptr::null_mut();
    // SAFETY: null pointer with zero length requests a fresh empty pipeline
    // library; a successful call transfers one owned COM reference into `out`.
    let hr = unsafe {
        (Interface::vtable(&dev1).CreatePipelineLibrary)(
            dev1.as_raw(),
            std::ptr::null(),
            0,
            &ID3D12PipelineLibrary::IID,
            &mut out,
        )
    };
    if hr.is_ok() && !out.is_null() {
        // SAFETY: `out` is a valid `ID3D12PipelineLibrary` returned by D3D12.
        let lib = unsafe { ID3D12PipelineLibrary::from_raw(out) };
        Some((lib, Vec::new()))
    } else {
        None
    }
}

fn save_xess_pipeline_library(lib: &ID3D12PipelineLibrary) {
    let Some(path) = xess_pipeline_cache_path() else {
        return;
    };
    // SAFETY: live `ID3D12PipelineLibrary`.
    let size = unsafe { lib.GetSerializedSize() };
    if size == 0 {
        return;
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: `bytes` has exact capacity `GetSerializedSize()`.
    if let Err(e) = unsafe { lib.Serialize(&mut bytes) } {
        tracing::warn!(error = %e, "Intel XeSS-SR: failed to serialize pipeline library");
        return;
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("bin.tmp");
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        tracing::warn!(error = %e, path = %tmp.display(), "Intel XeSS-SR: failed to write pipeline cache");
        return;
    }
    if std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::rename(&tmp, &path);
    }
    tracing::info!(bytes = size, path = %path.display(), "Intel XeSS-SR: saved pipeline library cache");
}

// SAFETY: XeSS context is only accessed while holding `SR_STATE`'s mutex.
unsafe impl Send for SrState {}

struct XellState {
    ctx: *mut c_void,
}

// SAFETY: XeLL context is only accessed while holding `XELL_STATE`'s mutex.
unsafe impl Send for XellState {}

struct FgState {
    ctx: *mut c_void,
    swap_chain_ready: bool,
    ui_enabled: bool,
    enabled: bool,
    simulating: Option<u32>,
    bars: super::fg_rect::Bars,
    /// `(frame_id, want_enable)` already tagged on the present copy command
    /// list in [`before_present`], consumed by [`present_begins`].
    tagged_frame: Option<(u32, bool)>,
    /// Last `(render, back_buffer)` dimensions tagged, to force `reset_history`
    /// on resolution changes.
    last_sizes: Option<([u32; 2], [u32; 2])>,
}

// SAFETY: XeFG swap chain handle is only accessed under `FG_STATE`'s mutex.
unsafe impl Send for FgState {}

static ASKED: OnceLock<Asked> = OnceLock::new();
static XESS: OnceLock<XessLib> = OnceLock::new();
static XELL: OnceLock<XellLib> = OnceLock::new();
static XEFG: OnceLock<XefgLib> = OnceLock::new();

static SR_STATE: Mutex<Option<SrState>> = Mutex::new(None);
static XELL_STATE: Mutex<Option<XellState>> = Mutex::new(None);
static FG_STATE: Mutex<Option<FgState>> = Mutex::new(None);

static SR_READY: AtomicBool = AtomicBool::new(false);
static XELL_READY: AtomicBool = AtomicBool::new(false);
static FG_READY: AtomicBool = AtomicBool::new(false);
static FG_SWAP_CHAIN: AtomicBool = AtomicBool::new(false);

static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FG_ON: AtomicU64 = AtomicU64::new(0);
static FG_OFF: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN: AtomicU64 = AtomicU64::new(0);

// Ring of frames whose XeLL title-side markers were already sent.
const RING: usize = 8;
static XELL_MARKED: [[AtomicU32; RING]; 4] = [const { [const { AtomicU32::new(0) }; RING] }; 4];

fn xell_marked(slot: usize, frame: u32) -> bool {
    XELL_MARKED[slot][frame as usize % RING].load(Relaxed) == frame
}

fn load_module(path: &Path, label: &str) -> Result<Library, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    let full = std::path::absolute(path).map_err(|e| e.to_string())?;
    if !full.is_file() {
        return Err(format!("no {label} at {} (VICTORY_XESS_DIR)", full.display()));
    }
    if std::env::var_os("VICTORY_XESS_ALLOW_UNSIGNED").is_none_or(|v| v != "1") {
        super::verify_signature(&full)?;
    }
    let wide = super::wide(&full);
    // SAFETY: NUL-terminated absolute path.
    let module =
        unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) };
    if module.is_null() {
        return Err(format!("{label} did not load ({})", std::io::Error::last_os_error()));
    }
    Ok(Library(module))
}

fn find_sym(lib: &Library, name: &CStr, label: &str) -> Result<*const c_void, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    // SAFETY: live module handle and NUL-terminated ASCII name.
    unsafe { GetProcAddress(lib.0, name.as_ptr().cast()) }
        .map(|f| f as *const c_void)
        .ok_or_else(|| format!("{label} has no {}", name.to_string_lossy()))
}

fn load_xess(dir: &Path) -> Result<XessLib, String> {
    let lib = load_module(&dir.join(XESS_DLL), XESS_DLL)?;
    macro_rules! req {
        ($n:literal, $t:ty) => {
            // SAFETY: export matches Intel's `xess.h` / `xess_d3d12.h`.
            unsafe { std::mem::transmute::<*const c_void, $t>(find_sym(&lib, $n, XESS_DLL)?) }
        };
    }
    macro_rules! opt {
        ($n:literal, $t:ty) => {
            find_sym(&lib, $n, XESS_DLL)
                .ok()
                .map(|p| unsafe { std::mem::transmute::<*const c_void, $t>(p) })
        };
    }
    let xess = XessLib {
        get_version: req!(c"xessGetVersion", abi::XessGetVersion),
        create_context: req!(c"xessD3D12CreateContext", abi::XessD3d12CreateContext),
        set_logging: opt!(c"xessSetLoggingCallback", abi::XessSetLoggingCallback),
        init: req!(c"xessD3D12Init", abi::XessD3d12Init),
        execute: req!(c"xessD3D12Execute", abi::XessD3d12Execute),
        destroy: req!(c"xessDestroyContext", abi::XessDestroyContext),
        get_optimal: opt!(c"xessGetOptimalInputResolution", abi::XessGetOptimalInputResolution),
        set_velocity_scale: opt!(c"xessSetVelocityScale", abi::XessSetVelocityScale),
        set_jitter_scale: opt!(c"xessSetJitterScale", abi::XessSetJitterScale),
        _library: lib,
    };
    let mut ver = abi::Version::default();
    // SAFETY: out pointer to Version.
    if unsafe { (xess.get_version)(&mut ver) } == 0 {
        tracing::info!(
            version = %format!("{}.{}.{}", ver.major, ver.minor, ver.patch),
            folder = %dir.display(),
            "Intel XeSS Super Resolution loaded"
        );
    }
    Ok(xess)
}

fn load_xell(dir: &Path) -> Result<XellLib, String> {
    let lib = load_module(&dir.join(XELL_DLL), XELL_DLL)?;
    macro_rules! req {
        ($n:literal, $t:ty) => {
            // SAFETY: export matches Intel's `xell.h` / `xell_d3d12.h`.
            unsafe { std::mem::transmute::<*const c_void, $t>(find_sym(&lib, $n, XELL_DLL)?) }
        };
    }
    macro_rules! opt {
        ($n:literal, $t:ty) => {
            find_sym(&lib, $n, XELL_DLL)
                .ok()
                .map(|p| unsafe { std::mem::transmute::<*const c_void, $t>(p) })
        };
    }
    let xell = XellLib {
        get_version: opt!(c"xellGetVersion", abi::XellGetVersion),
        create_context: req!(c"xellD3D12CreateContext", abi::XellD3d12CreateContext),
        set_sleep_mode: req!(c"xellSetSleepMode", abi::XellSetSleepMode),
        sleep: req!(c"xellSleep", abi::XellSleep),
        add_marker: req!(c"xellAddMarkerData", abi::XellAddMarkerData),
        destroy: req!(c"xellDestroyContext", abi::XellDestroyContext),
        _library: lib,
    };
    if let Some(get_ver) = xell.get_version {
        let mut ver = abi::Version::default();
        // SAFETY: out pointer to Version.
        if unsafe { get_ver(&mut ver) } == 0 {
            tracing::info!(
                version = %format!("{}.{}.{}", ver.major, ver.minor, ver.patch),
                "Intel XeLL (Xe Low Latency) loaded"
            );
        }
    }
    Ok(xell)
}

fn load_xefg(dir: &Path) -> Result<XefgLib, String> {
    let lib = load_module(&dir.join(XESS_FG_DLL), XESS_FG_DLL)?;
    macro_rules! req {
        ($n:literal, $t:ty) => {
            // SAFETY: export matches Intel's `xefg_swapchain.h` / `xefg_swapchain_d3d12.h`.
            unsafe { std::mem::transmute::<*const c_void, $t>(find_sym(&lib, $n, XESS_FG_DLL)?) }
        };
    }
    macro_rules! opt {
        ($n:literal, $t:ty) => {
            find_sym(&lib, $n, XESS_FG_DLL)
                .ok()
                .map(|p| unsafe { std::mem::transmute::<*const c_void, $t>(p) })
        };
    }
    let xefg = XefgLib {
        get_version: opt!(c"xefgSwapChainGetVersion", abi::XefgGetVersion),
        create_context: req!(c"xefgSwapChainD3D12CreateContext", abi::XefgD3d12CreateContext),
        set_logging: opt!(c"xefgSwapChainSetLoggingCallback", abi::XefgSetLoggingCallback),
        get_properties: opt!(c"xefgSwapChainGetProperties", abi::XefgGetProperties),
        set_latency_reduction: req!(c"xefgSwapChainSetLatencyReduction", abi::XefgSetLatencyReduction),
        init_from_desc: req!(c"xefgSwapChainD3D12InitFromSwapChainDesc", abi::XefgD3d12InitFromSwapChainDesc),
        get_swap_chain_ptr: req!(c"xefgSwapChainD3D12GetSwapChainPtr", abi::XefgD3d12GetSwapChainPtr),
        set_enabled: req!(c"xefgSwapChainSetEnabled", abi::XefgSetEnabled),
        set_present_id: req!(c"xefgSwapChainSetPresentId", abi::XefgSetPresentId),
        tag_constants: req!(c"xefgSwapChainTagFrameConstants", abi::XefgTagFrameConstants),
        tag_resource: req!(c"xefgSwapChainD3D12TagFrameResource", abi::XefgD3d12TagFrameResource),
        get_status: opt!(c"xefgSwapChainGetLastPresentStatus", abi::XefgGetLastPresentStatus),
        set_ui_composition: opt!(c"xefgSwapChainSetUiCompositionState", abi::XefgSetUiCompositionState),
        destroy: req!(c"xefgSwapChainDestroy", abi::XefgDestroy),
        _library: lib,
    };
    if let Some(get_ver) = xefg.get_version {
        let mut ver = abi::Version::default();
        // SAFETY: out pointer to Version.
        if unsafe { get_ver(&mut ver) } == 0 {
            tracing::info!(
                version = %format!("{}.{}.{}", ver.major, ver.minor, ver.patch),
                "Intel XeSS-FG (Frame Generation SwapChain) loaded"
            );
        }
    }
    Ok(xefg)
}

/// Loads whichever Intel XeSS 2 DLLs `asked` requests; fails soft with a
/// warning if the SDK folder or any DLL is absent.
pub fn init(asked: &Asked) -> Available {
    let _ = ASKED.set(asked.clone());
    if !asked.any() {
        return Available::default();
    }
    let mut avail = Available::default();
    if asked.sr {
        match load_xess(&asked.dir) {
            Ok(lib) => {
                let _ = XESS.set(lib);
                avail.sr = true;
            }
            Err(why) => tracing::warn!(folder = %asked.dir.display(), "Intel XeSS-SR: {why}; stays off"),
        }
    }
    if asked.xell {
        match load_xell(&asked.dir) {
            Ok(lib) => {
                let _ = XELL.set(lib);
                avail.xell = true;
            }
            Err(why) => tracing::warn!(folder = %asked.dir.display(), "Intel XeLL: {why}; stays off"),
        }
    }
    if asked.fg {
        if !super::line_asked() {
            tracing::warn!("Intel XeSS-FG needs the line of submissions (VICTORY_THIN=1 or VICTORY_ASYNC_SUBMIT=1); stays off");
        } else if !avail.xell {
            tracing::warn!("Intel XeSS-FG requires libxell.dll (XeLL), which did not load; XeSS-FG stays off");
        } else {
            match load_xefg(&asked.dir) {
                Ok(lib) => {
                    let _ = XEFG.set(lib);
                    avail.fg = true;
                }
                Err(why) => tracing::warn!(folder = %asked.dir.display(), "Intel XeSS-FG: {why}; stays off"),
            }
        }
    }
    avail
}

/// Whether Intel XeSS-SR is loaded and armed to replace the title's upscaler.
pub fn upscaling() -> bool {
    XESS.get().is_some()
}

/// Whether Intel XeSS-SR or XeSS-FG needs the title's FidelityFX calls interposed.
pub fn serving() -> bool {
    XESS.get().is_some() || XEFG.get().is_some()
}

/// Whether Intel XeSS-SR is ready on the live device.
pub fn sr_ready() -> bool {
    SR_READY.load(Acquire)
}

/// Whether Intel XeSS-FG is armed (needs upscaling inputs noted per frame).
pub fn fg_noting() -> bool {
    XEFG.get().is_some() && FG_READY.load(Acquire)
}

/// Whether Intel XeSS-FG owns the swap chain.
pub fn fg_active() -> bool {
    FG_SWAP_CHAIN.load(Acquire)
}

unsafe extern "C" fn xess_log_cb(message: *const std::ffi::c_char, level: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: NUL-terminated UTF-8 string valid for the duration of the callback.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    if level >= abi::LOG_ERROR {
        tracing::error!(xess = %text, "Intel XeSS-SR");
    } else {
        tracing::warn!(xess = %text, "Intel XeSS-SR");
    }
}

unsafe extern "C" fn xefg_log_cb(message: *const std::ffi::c_char, level: i32, _user_data: *mut c_void) {
    if message.is_null() {
        return;
    }
    // SAFETY: NUL-terminated UTF-8 string valid for the duration of the callback.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    if level >= abi::LOG_ERROR {
        tracing::error!(xefg = %text, "Intel XeSS-FG");
    } else {
        tracing::warn!(xefg = %text, "Intel XeSS-FG");
    }
}

/// Called once when the host D3D12 device is created: creates XeSS-SR, XeLL,
/// and XeSS-FG contexts on `device` and links XeLL into XeSS-FG.
pub(crate) fn device_made(device: &ID3D12Device) {
    let Some(asked) = ASKED.get() else { return };
    if let Some(xess) = XESS.get() {
        let mut ctx = std::ptr::null_mut();
        // SAFETY: valid D3D12 device pointer and out handle.
        let code = unsafe { (xess.create_context)(device.as_raw(), &mut ctx) };
        if code == 0 && !ctx.is_null() {
            if let Some(set_log) = xess.set_logging {
                // SAFETY: live XeSS context and thread-safe callback.
                unsafe { set_log(ctx, abi::LOG_WARNING, Some(xess_log_cb)) };
            }
            let (pipeline_library, _pipeline_blob) = match open_xess_pipeline_library(device) {
                Some((lib, blob)) => (Some(lib), blob),
                None => (None, Vec::new()),
            };
            *SR_STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(SrState {
                ctx,
                pipeline_library,
                _pipeline_blob,
                initialized: None,
                last_velocity_scale: None,
                last_jitter_scale: None,
            });
            SR_READY.store(true, Release);
            tracing::info!("Intel XeSS-SR: D3D12 context ready (XMX acceleration on Intel Arc)");
        } else {
            tracing::warn!(code, result = abi::result_name(code), "Intel XeSS-SR: xessD3D12CreateContext failed; stays off");
        }
    }

    let mut xell_ctx_raw: *mut c_void = std::ptr::null_mut();
    if let Some(xell) = XELL.get() {
        // SAFETY: valid D3D12 device pointer and out handle.
        let code = unsafe { (xell.create_context)(device.as_raw(), &mut xell_ctx_raw) };
        if code == 0 && !xell_ctx_raw.is_null() {
            let params = abi::XellSleepParams {
                minimum_interval_us: 0,
                flags: 1, // bLowLatencyMode = 1
            };
            // SAFETY: live XeLL context and filled params.
            let mode_code = unsafe { (xell.set_sleep_mode)(xell_ctx_raw, &params) };
            *XELL_STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(XellState { ctx: xell_ctx_raw });
            XELL_READY.store(true, Release);
            tracing::info!(
                mode_code,
                result = abi::result_name(mode_code),
                sleep = asked.xell_sleep,
                "Intel XeLL: low-latency context ready"
            );
        } else {
            tracing::warn!(code, result = abi::result_name(code), "Intel XeLL: xellD3D12CreateContext failed; stays off");
            xell_ctx_raw = std::ptr::null_mut();
        }
    }

    if let Some(xefg) = XEFG.get()
        && !xell_ctx_raw.is_null()
    {
        let mut fg_ctx = std::ptr::null_mut();
        // SAFETY: valid D3D12 device pointer and out handle.
        let code = unsafe { (xefg.create_context)(device.as_raw(), &mut fg_ctx) };
        if code == 0 && !fg_ctx.is_null() {
            if let Some(set_log) = xefg.set_logging {
                // SAFETY: live XeFG context and thread-safe callback.
                unsafe { set_log(fg_ctx, abi::LOG_WARNING, Some(xefg_log_cb), std::ptr::null_mut()) };
            }
            // SAFETY: live XeFG and XeLL handles.
            let lr_code = unsafe { (xefg.set_latency_reduction)(fg_ctx, xell_ctx_raw) };
            if lr_code == 0 {
                let mut max_interp = 1u32;
                if let Some(get_props) = xefg.get_properties {
                    let mut props = abi::XefgProperties::default();
                    // SAFETY: live XeFG handle and out struct.
                    if unsafe { get_props(fg_ctx, &mut props) } == 0 && props.max_supported_interpolations > 0 {
                        max_interp = props.max_supported_interpolations;
                    }
                }
                *FG_STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some(FgState {
                    ctx: fg_ctx,
                    swap_chain_ready: false,
                    ui_enabled: false,
                    enabled: false,
                    simulating: None,
                    bars: super::fg_rect::Bars::new(),
                    tagged_frame: None,
                    last_sizes: None,
                });
                FG_READY.store(true, Release);
                tracing::info!(
                    max_supported_interpolations = max_interp,
                    asked_frames = asked.fg_frames,
                    "Intel XeSS-FG: D3D12 context ready with XeLL attached"
                );
            } else {
                tracing::warn!(
                    code = lr_code,
                    result = abi::result_name(lr_code),
                    "Intel XeSS-FG: xefgSwapChainSetLatencyReduction failed; stays off"
                );
                // SAFETY: cleaning up failed context.
                unsafe { (xefg.destroy)(fg_ctx) };
            }
        } else {
            tracing::warn!(code, result = abi::result_name(code), "Intel XeSS-FG: xefgSwapChainD3D12CreateContext failed; stays off");
        }
    }
}

// ---------------------------------------------------------------------------
// XeSS Super Resolution execution
// ---------------------------------------------------------------------------

pub fn xess_quality_for_mode(mode: plan::Mode) -> i32 {
    match mode {
        plan::Mode::Dlaa => abi::QUALITY_AA,
        plan::Mode::UltraQualityPlus => abi::QUALITY_ULTRA_QUALITY_PLUS,
        plan::Mode::UltraQuality => abi::QUALITY_ULTRA_QUALITY,
        plan::Mode::Quality => abi::QUALITY_QUALITY,
        plan::Mode::Balanced => abi::QUALITY_BALANCED,
        plan::Mode::Performance => abi::QUALITY_PERFORMANCE,
        plan::Mode::UltraPerformance => abi::QUALITY_ULTRA_PERFORMANCE,
    }
}

pub fn xess_quality_name(q: i32) -> &'static str {
    match q {
        abi::QUALITY_AA => "Native AA",
        abi::QUALITY_ULTRA_QUALITY_PLUS => "Ultra Quality Plus",
        abi::QUALITY_ULTRA_QUALITY => "Ultra Quality",
        abi::QUALITY_QUALITY => "Quality",
        abi::QUALITY_BALANCED => "Balanced",
        abi::QUALITY_PERFORMANCE => "Performance",
        abi::QUALITY_ULTRA_PERFORMANCE => "Ultra Performance",
        _ => "?",
    }
}

fn pick_xess_quality(xess: &XessLib, ctx: *mut c_void, render: [u32; 2], output: [u32; 2], preferred: plan::Mode) -> i32 {
    let pref = xess_quality_for_mode(preferred);
    let Some(get_opt) = xess.get_optimal else {
        return pref;
    };
    let out_dim = abi::Dim2d { x: output[0], y: output[1] };
    let fits = |q: i32| -> Option<u64> {
        let (mut opt, mut min_d, mut max_d) = (abi::Dim2d::default(), abi::Dim2d::default(), abi::Dim2d::default());
        // SAFETY: live XeSS context and valid out pointers.
        let code = unsafe { get_opt(ctx, &out_dim, q, &mut opt, &mut min_d, &mut max_d) };
        if code == 0 && render[0] >= min_d.x && render[1] >= min_d.y && render[0] <= max_d.x && render[1] <= max_d.y {
            let dx = (opt.x as i64 - render[0] as i64).abs() as u64;
            let dy = (opt.y as i64 - render[1] as i64).abs() as u64;
            Some(dx + dy)
        } else {
            None
        }
    };
    if fits(pref).is_some() {
        return pref;
    }
    const ALL: [i32; 7] = [
        abi::QUALITY_AA,
        abi::QUALITY_ULTRA_QUALITY_PLUS,
        abi::QUALITY_ULTRA_QUALITY,
        abi::QUALITY_QUALITY,
        abi::QUALITY_BALANCED,
        abi::QUALITY_PERFORMANCE,
        abi::QUALITY_ULTRA_PERFORMANCE,
    ];
    ALL.into_iter()
        .filter_map(|q| fits(q).map(|dist| (q, dist)))
        .min_by_key(|&(_, dist)| dist)
        .map_or(pref, |(q, _)| q)
}

fn xess_init_flags(camera: &plan::Camera, textures: &Textures) -> u32 {
    let mut flags = 0u32;
    if camera.display_motion_vectors() {
        flags |= abi::INIT_HIGH_RES_MV;
    }
    if camera.depth_inverted() {
        flags |= abi::INIT_INVERTED_DEPTH;
    }
    if textures[EXPOSURE].is_some() {
        flags |= abi::INIT_EXPOSURE_SCALE_TEXTURE;
    } else {
        flags |= abi::INIT_ENABLE_AUTOEXPOSURE;
    }
    if textures[REACTIVE].is_some() {
        flags |= abi::INIT_RESPONSIVE_PIXEL_MASK;
    }
    if camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE == 0 {
        flags |= abi::INIT_LDR_INPUT_COLOR;
    }
    if camera.flags & plan::FFX_MOTION_VECTORS_JITTER_CANCELLATION != 0 {
        flags |= abi::INIT_JITTERED_MV;
    }
    flags
}

/// Evaluates Intel XeSS-SR in place of the title's FidelityFX upscaling,
/// recording directly into `host.list`. Returns whether XeSS recorded.
pub(crate) fn evaluate(host: &crate::host::HostList, up: &Upscale, id: u64) -> bool {
    let (Some(xess), Some(asked)) = (XESS.get(), ASKED.get()) else {
        return false;
    };
    let camera = up.camera;
    let fail = |why: &str| {
        FAILED.fetch_add(1, Relaxed);
        tracing::warn!(id, "Intel XeSS-SR: upscaling not recorded: {why}");
        false
    };

    let used = |i: usize| {
        !up.resources[i].0.is_null()
            && (i != REACTIVE || asked.reactive)
            && (i != EXPOSURE || camera.flags & plan::FFX_AUTO_EXPOSURE == 0)
    };
    const NON_PIXEL_SRV: u32 = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;
    const UAV: u32 = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;

    let mut textures: Textures = Default::default();
    for i in [COLOUR, DEPTH, MOTION, EXPOSURE, REACTIVE, OUTPUT] {
        if !used(i) {
            continue;
        }
        let (resource, _) = up.resources[i];
        if i != OUTPUT && crate::external::prepare_input(host, resource).is_none() {
            return fail("an input texture could not be prepared");
        }
        let wanted = if i == OUTPUT { UAV } else { NON_PIXEL_SRV };
        let Some((texture, legal)) = crate::external::host_texture(host, resource, wanted) else {
            return fail("a texture has no host copy");
        };
        if legal != wanted {
            return fail("a texture cannot transition to the state XeSS requires");
        }
        textures[i] = Some((texture, legal));
    }

    let mut guard = SR_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut() else {
        return fail("XeSS context not initialized");
    };

    let quality = pick_xess_quality(xess, state.ctx, camera.render, camera.output, asked.mode);
    let init_flags = xess_init_flags(&camera, &textures);
    let want_key = (camera.output, quality, init_flags);
    let changed = state.initialized != Some(want_key);
    if changed {
        if state.initialized.is_some() {
            // Re-initializing XeSS requires pending command lists using it to finish.
            crate::host::settle_now(crate::host::WHY_SYNC);
        }
        let init_params = abi::XessD3d12InitParams {
            output_resolution: abi::Dim2d { x: camera.output[0], y: camera.output[1] },
            quality_setting: quality,
            init_flags,
            creation_node_mask: 0,
            visible_node_mask: 0,
            p_temp_buffer_heap: std::ptr::null_mut(),
            buffer_heap_offset: 0,
            p_temp_texture_heap: std::ptr::null_mut(),
            texture_heap_offset: 0,
            p_pipeline_library: state
                .pipeline_library
                .as_ref()
                .map_or(std::ptr::null_mut(), Interface::as_raw),
        };
        // SAFETY: live XeSS context and valid init params.
        let code = unsafe { (xess.init)(state.ctx, &init_params) };
        if code != 0 {
            return fail(&format!("xessD3D12Init failed: {} ({code})", abi::result_name(code)));
        }
        if let Some(lib) = state.pipeline_library.as_ref() {
            save_xess_pipeline_library(lib);
        }
        state.initialized = Some(want_key);
        state.last_velocity_scale = None;
        state.last_jitter_scale = None;
    }

    // FidelityFX passes motion_scale in render/motion pixels; apply user multiplier.
    let vscale = [camera.motion_scale[0] * asked.mvec[0], camera.motion_scale[1] * asked.mvec[1]];
    if let Some(set_vel) = xess.set_velocity_scale
        && state.last_velocity_scale != Some(vscale)
    {
        // SAFETY: live initialized XeSS context.
        let _ = unsafe { set_vel(state.ctx, vscale[0], vscale[1]) };
        state.last_velocity_scale = Some(vscale);
    }
    if let Some(set_jit) = xess.set_jitter_scale
        && state.last_jitter_scale != Some(asked.jitter)
    {
        // SAFETY: live initialized XeSS context.
        let _ = unsafe { set_jit(state.ctx, asked.jitter[0], asked.jitter[1]) };
        state.last_jitter_scale = Some(asked.jitter);
    }

    let raw = |i: usize| textures[i].as_ref().map_or(std::ptr::null_mut(), |(t, _)| t.as_raw());
    let exec_params = abi::XessD3d12ExecuteParams {
        p_color_texture: raw(COLOUR),
        p_velocity_texture: raw(MOTION),
        p_depth_texture: raw(DEPTH),
        p_exposure_scale_texture: raw(EXPOSURE),
        p_responsive_pixel_mask_texture: raw(REACTIVE),
        p_output_texture: raw(OUTPUT),
        jitter_offset_x: camera.jitter[0],
        jitter_offset_y: camera.jitter[1],
        exposure_scale: if up.pre_exposure > 0.0 && up.pre_exposure.is_finite() { up.pre_exposure } else { 1.0 },
        reset_history: u32::from(camera.reset),
        input_width: camera.render[0],
        input_height: camera.render[1],
        input_color_base: abi::Dim2d::default(),
        input_motion_vector_base: abi::Dim2d::default(),
        input_depth_base: abi::Dim2d::default(),
        input_responsive_mask_base: abi::Dim2d::default(),
        reserved0: abi::Dim2d::default(),
        output_color_base: abi::Dim2d::default(),
        p_descriptor_heap: std::ptr::null_mut(),
        descriptor_heap_offset: 0,
    };
    #[cfg(feature = "diagnostics")]
    host.note_op(|| "xess_sr execute".to_string());
    // SAFETY: live XeSS context, open D3D12 command list, and resources in required states.
    let code = unsafe { (xess.execute)(state.ctx, host.list.as_raw(), &exec_params) };
    if code != 0 {
        return fail(&format!("xessD3D12Execute failed: {} ({code})", abi::result_name(code)));
    }
    host.mark_uav_dirty();
    drop(guard);

    crate::external::output_written(up.resources[OUTPUT].0);
    let total = EVALUATED.fetch_add(1, Relaxed) + 1;
    if total == 1 || changed {
        tracing::info!(
            render = ?camera.render,
            output = ?camera.output,
            quality = xess_quality_name(quality),
            asked = asked.mode.name(),
            hdr = camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0,
            depth_inverted = camera.depth_inverted(),
            auto_exposure = textures[EXPOSURE].is_none(),
            reactive = textures[REACTIVE].is_some(),
            high_res_mv = camera.display_motion_vectors(),
            velocity_scale = ?vscale,
            jitter = ?camera.jitter,
            evaluations = total,
            "Intel XeSS-SR: upscaling recorded in place of the title's FidelityFX"
        );
    }
    true
}

// ---------------------------------------------------------------------------
// Intel XeSS-FG Swap Chain & XeLL Low Latency lifecycle
// ---------------------------------------------------------------------------

/// Creates the Intel XeSS-FG wrapped swap chain (`IDXGISwapChain3`) when
/// `VICTORY_XESS_FRAMEGEN=1` and `libxess_fg.dll` + `libxell.dll` initialized.
pub(crate) fn fg_swap_chain(
    factory: &IDXGIFactory2,
    queue: &ID3D12CommandQueue,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> Option<IDXGISwapChain3> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let (Some(xefg), Some(asked)) = (XEFG.get(), ASKED.get()) else {
        return None;
    };
    let mut guard = FG_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let state = guard.as_mut()?;

    let mut max_interp = asked.fg_frames.saturating_sub(1).max(1);
    if let Some(get_props) = xefg.get_properties {
        let mut props = abi::XefgProperties::default();
        // SAFETY: live XeFG handle.
        if unsafe { get_props(state.ctx, &mut props) } == 0 && props.max_supported_interpolations > 0 {
            max_interp = max_interp.min(props.max_supported_interpolations);
        }
    }

    let init_params = abi::XefgD3d12InitParams {
        p_application_swap_chain: std::ptr::null_mut(),
        init_flags: abi::FG_INIT_INVERTED_DEPTH,
        max_interpolated_frames: max_interp,
        creation_node_mask: 0,
        visible_node_mask: 0,
        p_temp_buffer_heap: std::ptr::null_mut(),
        buffer_heap_offset: 0,
        p_temp_texture_heap: std::ptr::null_mut(),
        texture_heap_offset: 0,
        p_pipeline_library: std::ptr::null_mut(),
        ui_mode: abi::FG_UI_MODE_AUTO,
    };

    // SAFETY: live XeFG handle, valid HWND, swap chain desc, queue, and factory.
    let code = unsafe {
        (xefg.init_from_desc)(
            state.ctx,
            hwnd,
            desc,
            std::ptr::null(),
            queue.as_raw(),
            factory.as_raw(),
            &init_params,
        )
    };
    if code != 0 {
        tracing::warn!(
            code,
            result = abi::result_name(code),
            "Intel XeSS-FG: xefgSwapChainD3D12InitFromSwapChainDesc failed; falling back to standard swap chain"
        );
        FG_READY.store(false, Release);
        return None;
    }

    let mut raw_sc = std::ptr::null_mut();
    // SAFETY: live initialized XeFG swap chain handle.
    let ptr_code = unsafe { (xefg.get_swap_chain_ptr)(state.ctx, &IDXGISwapChain3::IID, &mut raw_sc) };
    if ptr_code != 0 || raw_sc.is_null() {
        tracing::warn!(
            code = ptr_code,
            result = abi::result_name(ptr_code),
            "Intel XeSS-FG: xefgSwapChainD3D12GetSwapChainPtr failed; falling back"
        );
        FG_READY.store(false, Release);
        return None;
    }

    // SAFETY: `get_swap_chain_ptr` returns an AddRef'd COM pointer to IDXGISwapChain3.
    let swap_chain = unsafe { IDXGISwapChain3::from_raw(raw_sc) };
    state.swap_chain_ready = true;
    FG_SWAP_CHAIN.store(true, Release);
    super::set_hudless_wanted(asked.hudless);
    tracing::info!(
        interpolated_frames = max_interp,
        hudless = asked.hudless,
        "Intel XeSS-FG: frame-generation swap chain active (with XeLL)"
    );
    Some(swap_chain)
}

fn send_xell_marker(frame: u32, marker: u32) {
    if !XELL_READY.load(Acquire) {
        return;
    }
    let Some(xell) = XELL.get() else { return };
    let guard = XELL_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(state) = guard.as_ref() {
        // SAFETY: live XeLL context.
        unsafe { (xell.add_marker)(state.ctx, frame, marker) };
    }
}

fn mark_xell_title(slot: usize, marker: u32, frame: u32) {
    if !XELL_READY.load(Acquire) || xell_marked(slot, frame) {
        return;
    }
    send_xell_marker(frame, marker);
    XELL_MARKED[slot][frame as usize % RING].store(frame, Relaxed);
}

pub(crate) fn title_frame_begins(presented: u64) {
    if !XELL_READY.load(Acquire) {
        return;
    }
    let frame = presented.wrapping_add(1) as u32;
    if ASKED.get().is_some_and(|a| a.xell_sleep)
        && let Some(xell) = XELL.get()
    {
        let guard = XELL_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = guard.as_ref() {
            // SAFETY: live XeLL context.
            unsafe { (xell.sleep)(state.ctx, frame) };
        }
    }
    mark_xell_title(0, abi::XELL_SIMULATION_START, frame);
}

pub(crate) fn title_submits(presented: u64) {
    if !XELL_READY.load(Acquire) {
        return;
    }
    let frame = presented.wrapping_add(1) as u32;
    if xell_marked(2, frame) {
        return;
    }
    mark_xell_title(0, abi::XELL_SIMULATION_START, frame);
    mark_xell_title(1, abi::XELL_SIMULATION_END, frame);
    mark_xell_title(2, abi::XELL_RENDERSUBMIT_START, frame);
}

pub(crate) fn title_presents(frame: u64) {
    if !XELL_READY.load(Acquire) {
        return;
    }
    let frame = frame as u32;
    if xell_marked(2, frame) {
        mark_xell_title(3, abi::XELL_RENDERSUBMIT_END, frame);
    }
}

fn fg_copy_now() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_XESS_FG_COPY_NOW").is_none_or(|v| v != "0"))
}

fn tag_fg_frame(
    xefg: &XefgLib,
    asked: &Asked,
    state: &mut FgState,
    cmd_list: Option<&ID3D12GraphicsCommandList>,
    frame_u32: u32,
    planes: &Planes<'_>,
) -> bool {
    let hudless = if planes.overlay.is_none() && super::hudless_wanted() {
        super::hudless_for(planes.base.0)
    } else {
        None
    };

    let Some(inputs) = super::fresh_inputs() else {
        return false;
    };

    let camera = inputs.camera.planes_in_order();
    let aspect = camera.render[0].max(1) as f32 / camera.render[1].max(1) as f32;
    let proj = plan::projection(camera.near, camera.far, camera.fov_y, aspect, camera.depth_inverted());
    let flatten = |m: [[f32; 4]; 4]| -> [f32; 16] {
        [
            m[0][0], m[0][1], m[0][2], m[0][3], m[1][0], m[1][1], m[1][2], m[1][3], m[2][0], m[2][1], m[2][2], m[2][3], m[3][0],
            m[3][1], m[3][2], m[3][3],
        ]
    };
    let sizes = (camera.render, planes.size);
    let size_changed = state.last_sizes != Some(sizes);
    state.last_sizes = Some(sizes);
    // Reset history on the first frame after FG was off (menus, cutscenes, resize)
    // or whenever render/output dimensions change, so XeSS-FG never interpolates
    // against a stale pre-menu frame.
    let reset = camera.reset || !state.enabled || size_changed;
    let mv_scale = [camera.motion_scale[0] * asked.mvec[0], camera.motion_scale[1] * asked.mvec[1]];
    let constants = abi::XefgFrameConstants {
        view_matrix: flatten(plan::IDENTITY),
        projection_matrix: flatten(proj),
        jitter_offset_x: camera.jitter[0] * asked.jitter[0],
        jitter_offset_y: camera.jitter[1] * asked.jitter[1],
        motion_vector_scale_x: mv_scale[0],
        motion_vector_scale_y: mv_scale[1],
        reset_history: u32::from(reset),
        frame_render_time: if inputs.frame_ms > 0.0 && inputs.frame_ms.is_finite() { inputs.frame_ms } else { 33.333 },
    };
    // SAFETY: live XeFG handle and filled frame constants.
    let c_code = unsafe { (xefg.tag_constants)(state.ctx, frame_u32, &constants) };
    if c_code != 0 {
        once!(warn, code = c_code, result = abi::result_name(c_code), "Intel XeSS-FG: xefgSwapChainTagFrameConstants failed");
    }

    let copy_now = cmd_list.is_some() && fg_copy_now();
    let list_ptr = if copy_now { cmd_list.unwrap().as_raw() } else { std::ptr::null_mut() };
    let validity = if copy_now { abi::FG_RV_ONLY_NOW } else { abi::FG_RV_UNTIL_NEXT_PRESENT };

    let tag = |kind: u32, res: *mut c_void, res_state: u32, base: [u32; 2], size: [u32; 2]| {
        let data = abi::XefgD3d12ResourceData {
            kind,
            validity,
            resource_base: abi::Dim2d { x: base[0], y: base[1] },
            resource_size: abi::Dim2d { x: size[0], y: size[1] },
            p_resource: res,
            incoming_state: res_state,
        };
        // SAFETY: live XeFG handle, optional open D3D12 command list, and live D3D12 resource in `res_state`.
        let rc = unsafe { (xefg.tag_resource)(state.ctx, list_ptr, frame_u32, &data) };
        if rc != 0 {
            once!(warn, kind, code = rc, result = abi::result_name(rc), "Intel XeSS-FG: xefgSwapChainD3D12TagFrameResource failed");
        }
    };

    tag(abi::FG_RES_DEPTH, inputs.depth.0.as_raw(), inputs.depth.1, [0, 0], camera.render);
    tag(abi::FG_RES_MOTION_VECTOR, inputs.motion.0.as_raw(), inputs.motion.1, [0, 0], camera.motion_size());

    // Since `host.rs` already composes the overlay onto the back buffer before
    // Present, tag HUD-less color alone (matching `fsr.rs`) and keep XeFG's
    // own UI composition disabled so UI is never double-composited or
    // alternated between frames.
    let mut has_hudless = false;
    if planes.overlay.is_some() {
        // SAFETY: live texture.
        let desc = unsafe { planes.base.0.GetDesc() };
        if [desc.Width as u32, desc.Height] == planes.size {
            tag(abi::FG_RES_HUDLESS_COLOR, planes.base.0.as_raw(), planes.base.1, [0, 0], planes.size);
            has_hudless = true;
        }
    } else if let Some(copy) = &hudless {
        // SAFETY: live texture.
        let desc = unsafe { copy.GetDesc() };
        if [desc.Width as u32, desc.Height] == planes.size {
            tag(
                abi::FG_RES_HUDLESS_COLOR,
                copy.as_raw(),
                D3D12_RESOURCE_STATE_COPY_DEST.0 as u32,
                [0, 0],
                planes.size,
            );
            has_hudless = true;
        }
    }

    if let Some(set_ui) = xefg.set_ui_composition
        && state.ui_enabled
    {
        // SAFETY: live XeFG handle.
        let _ = unsafe { set_ui(state.ctx, abi::FG_UI_COMPOSITION_DISABLED) };
        state.ui_enabled = false;
    }

    // Optional letterbox / active picture band restriction.
    if let Some((y0, y1)) = state.bars.band()
        && y1 > y0
        && y1 <= planes.size[1]
    {
        let data = abi::XefgD3d12ResourceData {
            kind: abi::FG_RES_BACKBUFFER,
            validity: abi::FG_RV_UNTIL_NEXT_PRESENT,
            resource_base: abi::Dim2d { x: 0, y: y0 },
            resource_size: abi::Dim2d { x: planes.size[0], y: y1 - y0 },
            p_resource: std::ptr::null_mut(),
            incoming_state: 0,
        };
        // SAFETY: live XeFG handle.
        let _ = unsafe { (xefg.tag_resource)(state.ctx, std::ptr::null_mut(), frame_u32, &data) };
    }

    once!(
        info,
        render = ?camera.render,
        output = ?camera.output,
        back_buffer = ?planes.size,
        hudless = has_hudless,
        copy_now,
        depth_inverted = camera.depth_inverted(),
        "Intel XeSS-FG: first frame tagged (depth, motion vectors, constants)"
    );
    true
}

/// Records XeSS-FG resource snapshots into the open present `list` right before
/// `list.Close()` and `Present()`, using `FG_RV_ONLY_NOW` so asynchronous
/// `VICTORY_RELAY` submissions cannot overwrite depth/motion/hudless textures
/// before XeSS-FG consumes them.
pub(crate) fn before_present(list: &ID3D12GraphicsCommandList, frame: u64, planes: &Planes<'_>) {
    if !FG_SWAP_CHAIN.load(Acquire) || !crate::queue::line_on() {
        return;
    }
    let (Some(xefg), Some(asked)) = (XEFG.get(), ASKED.get()) else {
        return;
    };
    let mut guard = FG_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().filter(|s| s.swap_chain_ready) else {
        return;
    };
    let frame_u32 = frame as u32;
    let want_enable = tag_fg_frame(xefg, asked, state, Some(list), frame_u32, planes);
    state.tagged_frame = Some((frame_u32, want_enable));
}

/// Before `Present`: ensures depth, motion vectors, HUD-less planes, and frame
/// constants are tagged into XeSS-FG, enables/disables interpolation for this
/// frame, and emits any missing XeLL markers. Returns the `frame_id` if
/// XeLL/XeSS-FG ran.
pub(crate) fn present_begins(frame: u64, planes: &Planes<'_>) -> Option<u32> {
    let fg_on = FG_SWAP_CHAIN.load(Acquire);
    let xell_on = XELL_READY.load(Acquire);
    if !fg_on && !xell_on {
        return None;
    }
    let frame_u32 = frame as u32;

    if xell_on {
        if !xell_marked(0, frame_u32) {
            send_xell_marker(frame_u32, abi::XELL_SIMULATION_START);
        }
        if !xell_marked(1, frame_u32) {
            send_xell_marker(frame_u32, abi::XELL_SIMULATION_END);
        }
        if !xell_marked(2, frame_u32) {
            send_xell_marker(frame_u32, abi::XELL_RENDERSUBMIT_START);
        }
        if !xell_marked(3, frame_u32) {
            send_xell_marker(frame_u32, abi::XELL_RENDERSUBMIT_END);
        }
    }

    if !fg_on {
        return Some(frame_u32);
    }

    let (Some(xefg), Some(asked)) = (XEFG.get(), ASKED.get()) else {
        return Some(frame_u32);
    };
    if !crate::queue::line_on() {
        once!(warn, "Intel XeSS-FG: the line of submissions did not start; frame generation stays off");
        return Some(frame_u32);
    }

    let mut guard = FG_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.as_mut().filter(|s| s.swap_chain_ready) else {
        return Some(frame_u32);
    };
    state.simulating = None;

    let want_enable = match state.tagged_frame.take() {
        Some((tagged_id, enabled)) if tagged_id == frame_u32 => enabled,
        _ => tag_fg_frame(xefg, asked, state, None, frame_u32, planes),
    };

    if state.enabled != want_enable {
        // SAFETY: live XeFG handle.
        let _ = unsafe { (xefg.set_enabled)(state.ctx, u32::from(want_enable)) };
        state.enabled = want_enable;
    }
    // SAFETY: live XeFG handle.
    let _ = unsafe { (xefg.set_present_id)(state.ctx, frame_u32) };

    if want_enable {
        FG_ON.fetch_add(1, Relaxed);
    } else {
        FG_OFF.fetch_add(1, Relaxed);
    }
    Some(frame_u32)
}

pub(crate) fn present_called(frame: Option<u32>) {
    if let Some(f) = frame {
        send_xell_marker(f, abi::XELL_PRESENT_START);
    }
}

pub(crate) fn present_returned(frame: Option<u32>) {
    if let Some(f) = frame {
        send_xell_marker(f, abi::XELL_PRESENT_END);
    }
    if FG_SWAP_CHAIN.load(Acquire)
        && let Some(xefg) = XEFG.get()
        && let Some(get_status) = xefg.get_status
    {
        let guard = FG_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(state) = guard.as_ref().filter(|s| s.swap_chain_ready) {
            let mut status = abi::XefgPresentStatus::default();
            // SAFETY: live XeFG handle and out struct.
            if unsafe { get_status(state.ctx, &mut status) } == 0 && status.is_frame_gen_enabled != 0 {
                FG_SHOWN.fetch_add(u64::from(status.frames_presented), Relaxed);
            }
        }
    }
}

pub(crate) fn present_ends(frame: Option<u32>) {
    if let Some(f) = frame {
        let next = f.wrapping_add(1);
        if !xell_marked(0, next) {
            let mut guard = FG_STATE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = guard.as_mut() {
                state.simulating = Some(next);
            }
        }
    }
}

/// Disables XeSS-FG cleanly before `IDXGISwapChain::ResizeBuffers`.
pub(crate) fn resizing() {
    if !FG_SWAP_CHAIN.load(Acquire) {
        return;
    }
    let Some(xefg) = XEFG.get() else { return };
    let mut guard = FG_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(state) = guard.as_mut().filter(|s| s.swap_chain_ready && s.enabled) {
        // SAFETY: live XeFG handle; pending GPU work was settled before resize.
        let _ = unsafe { (xefg.set_enabled)(state.ctx, 0) };
        state.enabled = false;
    }
}

/// Logs periodic counters for Intel XeSS 2 alongside the frame-rate meter.
#[allow(dead_code)]
pub(crate) fn summary() -> Option<String> {
    let eval = EVALUATED.load(Relaxed);
    let fail = FAILED.load(Relaxed);
    let fg_on = FG_ON.load(Relaxed);
    let fg_shown = FG_SHOWN.load(Relaxed);
    if eval == 0 && fail == 0 && fg_on == 0 {
        return None;
    }
    Some(format!("XeSS-SR={eval} (fail={fail}), XeSS-FG={fg_on} (shown={fg_shown})"))
}

/// Releases XeSS-FG, XeSS-SR, and XeLL contexts cleanly at shutdown.
pub(crate) fn shutdown() {
    FG_SWAP_CHAIN.store(false, Release);
    FG_READY.store(false, Release);
    SR_READY.store(false, Release);
    XELL_READY.store(false, Release);

    if let Some(xefg) = XEFG.get()
        && let Some(state) = FG_STATE.lock().unwrap_or_else(|e| e.into_inner()).take()
    {
        // SAFETY: live XeFG handle; swap chain has been dropped by caller.
        unsafe { (xefg.destroy)(state.ctx) };
    }
    if let Some(xess) = XESS.get()
        && let Some(state) = SR_STATE.lock().unwrap_or_else(|e| e.into_inner()).take()
    {
        // SAFETY: live XeSS handle.
        unsafe { (xess.destroy)(state.ctx) };
    }
    if let Some(xell) = XELL.get()
        && let Some(state) = XELL_STATE.lock().unwrap_or_else(|e| e.into_inner()).take()
    {
        // SAFETY: live XeLL handle.
        unsafe { (xell.destroy)(state.ctx) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_mapping_covers_all_modes() {
        assert_eq!(xess_quality_for_mode(plan::Mode::Dlaa), abi::QUALITY_AA);
        assert_eq!(xess_quality_for_mode(plan::Mode::UltraQualityPlus), abi::QUALITY_ULTRA_QUALITY_PLUS);
        assert_eq!(xess_quality_for_mode(plan::Mode::UltraQuality), abi::QUALITY_ULTRA_QUALITY);
        assert_eq!(xess_quality_for_mode(plan::Mode::Quality), abi::QUALITY_QUALITY);
        assert_eq!(xess_quality_for_mode(plan::Mode::Balanced), abi::QUALITY_BALANCED);
        assert_eq!(xess_quality_for_mode(plan::Mode::Performance), abi::QUALITY_PERFORMANCE);
        assert_eq!(xess_quality_for_mode(plan::Mode::UltraPerformance), abi::QUALITY_ULTRA_PERFORMANCE);
    }

    #[test]
    fn init_flags_follow_camera_and_textures() {
        let cam = plan::Camera {
            jitter: [0.0, 0.0],
            motion_scale: [1.0, 1.0],
            render: [1706, 960],
            output: [2560, 1440],
            near: 0.15,
            far: 10000.0,
            fov_y: 1.0,
            reset: false,
            flags: plan::FFX_HIGH_DYNAMIC_RANGE | plan::FFX_DEPTH_INVERTED | plan::FFX_DISPLAY_RESOLUTION_MOTION_VECTORS,
        };
        let empty: Textures = Default::default();
        let flags = xess_init_flags(&cam, &empty);
        assert_ne!(flags & abi::INIT_HIGH_RES_MV, 0);
        assert_ne!(flags & abi::INIT_INVERTED_DEPTH, 0);
        assert_ne!(flags & abi::INIT_ENABLE_AUTOEXPOSURE, 0);
        assert_eq!(flags & abi::INIT_LDR_INPUT_COLOR, 0);
        assert_eq!(flags & abi::INIT_RESPONSIVE_PIXEL_MASK, 0);
    }

    /// Live hardware smoke test on Intel Arc B580: loads `libxess.dll`,
    /// `libxess_fg.dll`, and `libxell.dll` from `VICTORY_XESS_DIR`, verifies
    /// Authenticode signatures, initializes XeSS-SR (2560x1440 Quality),
    /// executes `xessD3D12Execute` on real D3D12 textures, creates XeLL and
    /// XeSS-FG contexts, links XeLL into XeSS-FG, and tears down cleanly.
    #[test]
    #[ignore = "live Intel XeSS 2 hardware test: set VICTORY_XESS_DIR and run with --ignored --nocapture"]
    fn xess_2_live_smoke_test_on_b580() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let dir = dir_from_env();
        let xess = load_xess(&dir).expect("load libxess.dll");
        let xell = load_xell(&dir).expect("load libxell.dll");
        let xefg = load_xefg(&dir).expect("load libxess_fg.dll");

        let host = crate::host::host().expect("host D3D12 device");
        let device = &host.device;

        // 1. XeSS-SR context, optimal resolution query, init, and real execute.
        let mut sr_ctx = std::ptr::null_mut();
        // SAFETY: live device.
        assert_eq!(unsafe { (xess.create_context)(device.as_raw(), &mut sr_ctx) }, 0);
        assert!(!sr_ctx.is_null());

        let out_res = abi::Dim2d { x: 2560, y: 1440 };
        let quality = pick_xess_quality(&xess, sr_ctx, [1706, 960], [2560, 1440], plan::Mode::Quality);
        eprintln!("XESS-SR picked quality: {} ({quality})", xess_quality_name(quality));

        let init_params = abi::XessD3d12InitParams {
            output_resolution: out_res,
            quality_setting: quality,
            init_flags: abi::INIT_INVERTED_DEPTH | abi::INIT_ENABLE_AUTOEXPOSURE,
            creation_node_mask: 0,
            visible_node_mask: 0,
            p_temp_buffer_heap: std::ptr::null_mut(),
            buffer_heap_offset: 0,
            p_temp_texture_heap: std::ptr::null_mut(),
            texture_heap_offset: 0,
            p_pipeline_library: std::ptr::null_mut(),
        };
        // SAFETY: live context and filled params.
        let init_rc = unsafe { (xess.init)(sr_ctx, &init_params) };
        assert_eq!(init_rc, 0, "xessD3D12Init failed: {} ({init_rc})", abi::result_name(init_rc));

        let make_tex = |w: u32, h: u32, fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain texture creation.
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(w),
                            Height: h,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: fmt,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                            Flags: flags,
                            ..Default::default()
                        },
                        state,
                        None,
                        &mut res,
                    )
                    .expect("CreateCommittedResource");
            }
            res.unwrap()
        };

        let color = make_tex(1706, 960, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let depth = make_tex(1706, 960, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let mv = make_tex(1706, 960, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        let output = make_tex(2560, 1440, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        // SAFETY: live device and command list.
        unsafe {
            let alloc: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let exec_params = abi::XessD3d12ExecuteParams {
                p_color_texture: color.as_raw(),
                p_velocity_texture: mv.as_raw(),
                p_depth_texture: depth.as_raw(),
                p_exposure_scale_texture: std::ptr::null_mut(),
                p_responsive_pixel_mask_texture: std::ptr::null_mut(),
                p_output_texture: output.as_raw(),
                jitter_offset_x: 0.0,
                jitter_offset_y: 0.0,
                exposure_scale: 1.0,
                reset_history: 1,
                input_width: 1706,
                input_height: 960,
                input_color_base: abi::Dim2d::default(),
                input_motion_vector_base: abi::Dim2d::default(),
                input_depth_base: abi::Dim2d::default(),
                input_responsive_mask_base: abi::Dim2d::default(),
                reserved0: abi::Dim2d::default(),
                output_color_base: abi::Dim2d::default(),
                p_descriptor_heap: std::ptr::null_mut(),
                descriptor_heap_offset: 0,
            };
            let exec_rc = (xess.execute)(sr_ctx, list.as_raw(), &exec_params);
            assert_eq!(exec_rc, 0, "xessD3D12Execute failed: {} ({exec_rc})", abi::result_name(exec_rc));
            list.Close().unwrap();
            let cmd: ID3D12CommandList = list.cast().unwrap();
            host.queue().ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let ev = windows::Win32::System::Threading::CreateEventW(None, false, false, None).unwrap();
            host.queue().Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, ev).unwrap();
            windows::Win32::System::Threading::WaitForSingleObject(ev, 10_000);
            let _ = windows::Win32::Foundation::CloseHandle(ev);
            assert_eq!((xess.destroy)(sr_ctx), 0);
        }
        eprintln!("XESS-SR: D3D12 execute 1706x960 -> 2560x1440 succeeded on GPU!");

        // 2. XeLL + XeSS-FG context creation, properties query, and latency-reduction link.
        let mut xell_ctx = std::ptr::null_mut();
        let mut fg_ctx = std::ptr::null_mut();
        // SAFETY: live device.
        unsafe {
            assert_eq!((xell.create_context)(device.as_raw(), &mut xell_ctx), 0);
            assert!(!xell_ctx.is_null());
            let sp = abi::XellSleepParams { minimum_interval_us: 0, flags: 1 };
            assert_eq!((xell.set_sleep_mode)(xell_ctx, &sp), 0);
            assert_eq!((xell.add_marker)(xell_ctx, 1, abi::XELL_SIMULATION_START), 0);
            assert_eq!((xell.add_marker)(xell_ctx, 1, abi::XELL_SIMULATION_END), 0);

            assert_eq!((xefg.create_context)(device.as_raw(), &mut fg_ctx), 0);
            assert!(!fg_ctx.is_null());
            let lr_rc = (xefg.set_latency_reduction)(fg_ctx, xell_ctx);
            assert_eq!(lr_rc, 0, "xefgSwapChainSetLatencyReduction failed: {} ({lr_rc})", abi::result_name(lr_rc));
            if let Some(get_props) = xefg.get_properties {
                let mut props = abi::XefgProperties::default();
                let pr_rc = get_props(fg_ctx, &mut props);
                assert_eq!(pr_rc, 0, "xefgSwapChainGetProperties failed: {} ({pr_rc})", abi::result_name(pr_rc));
                eprintln!(
                    "XESS-FG: max_supported_interpolations={}",
                    props.max_supported_interpolations
                );
            }
            assert_eq!((xefg.destroy)(fg_ctx), 0);
            assert_eq!((xell.destroy)(xell_ctx), 0);
        }
        eprintln!("XESS 2 FULL STACK (XeSS-SR XMX + XeSS-FG + XeLL): ALL PASSED ON INTEL ARC B580!");
    }
}
