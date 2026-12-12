//! Zero-overhead internal GPU timestamp profiler (`VICTORY_GPU_PROF=1`).
//!
//! Works in Release builds without `--features diagnostics` and performs zero
//! allocations or `format!()` calls on the hot recording path. When enabled,
//! each [`super::HostList`] lazily allocates an `ID3D12QueryHeap` + readback
//! buffer and brackets key GPU operations (`ExecuteIndirect`, `Dispatch`,
//! `DispatchMesh`, `card_steps` `CopyBufferRegion` batches) with timestamp
//! pairs `(before, after)`. Results are harvested in [`super::HostList::reset`]
//! once the flight's fence has completed, and a Top-15 summary (by accumulated
//! ms/frame and by max single-call peak ms) is logged every 120 frames.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

pub(crate) const OP_INDIRECT: u8 = 0;
pub(crate) const OP_DISPATCH: u8 = 1;
pub(crate) const OP_MESH: u8 = 2;
pub(crate) const OP_CARD_STEPS: u8 = 3;

const MAX_PAIRS: u32 = 2048;
const MAX_QUERIES: u32 = MAX_PAIRS * 2;
const REPORT_EVERY_FRAMES: u64 = 120;

#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_PROF").is_some_and(|v| v == "1"))
}

struct HeapBuf {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
}

/// Per-`HostList` profiler state (zero heap allocation when `VICTORY_GPU_PROF` is off).
#[derive(Default)]
pub(crate) struct ListProf {
    hw: OnceLock<Option<HeapBuf>>,
    entries: Mutex<Vec<(u8, usize, u32)>>,
}

/// Pipeline name table populated lazily on first sight of each PSO pointer.
static NAMES: LazyLock<RwLock<HashMap<usize, String>>> = LazyLock::new(|| RwLock::new(HashMap::new()));

/// Global accumulator: `(tag, key) -> (count, total_ticks, max_ticks)`.
static ACC: LazyLock<Mutex<HashMap<(u8, usize), (u64, u64, u64)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

static FRAMES: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn register_name(key: usize, name: &str) {
    if !on() || key == 0 {
        return;
    }
    if NAMES.read().unwrap_or_else(|e| e.into_inner()).contains_key(&key) {
        return;
    }
    NAMES
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .entry(key)
        .or_insert_with(|| name.to_owned());
}

impl ListProf {
    fn hw(&self) -> Option<&HeapBuf> {
        if !on() {
            return None;
        }
        self.hw
            .get_or_init(|| {
                let device = &super::host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(MAX_QUERIES) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: standard D3D12 query heap and readback buffer creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: MAX_QUERIES,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some(HeapBuf {
                    heap: heap?,
                    back: back?,
                })
            })
            .as_ref()
    }

    /// Emits the opening timestamp query before a GPU operation. Returns the
    /// query base index `q` if recorded, to be passed to [`Self::end`].
    #[inline]
    pub(crate) fn begin(&self, list: &ID3D12GraphicsCommandList, tag: u8, key: usize) -> Option<u32> {
        let hw = self.hw()?;
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let pair = entries.len() as u32;
        if pair >= MAX_PAIRS {
            return None;
        }
        let q = pair * 2;
        entries.push((tag, key, q));
        drop(entries);
        // SAFETY: `list` is open and `q < MAX_QUERIES`.
        unsafe { list.EndQuery(&hw.heap, D3D12_QUERY_TYPE_TIMESTAMP, q) };
        Some(q)
    }

    /// Emits the closing timestamp query immediately after the GPU operation.
    #[inline]
    pub(crate) fn end(&self, list: &ID3D12GraphicsCommandList, q: Option<u32>) {
        let Some(q) = q else {
            return;
        };
        let Some(hw) = self.hw() else {
            return;
        };
        // SAFETY: `list` is open and `q + 1 < MAX_QUERIES`.
        unsafe { list.EndQuery(&hw.heap, D3D12_QUERY_TYPE_TIMESTAMP, q + 1) };
    }

    /// Resolves all recorded timestamp pairs into the list's readback buffer
    /// right before `list.Close()`.
    pub(crate) fn resolve(&self, list: &ID3D12GraphicsCommandList) {
        if !on() {
            return;
        }
        let count = self.entries.lock().unwrap_or_else(|e| e.into_inner()).len() as u32 * 2;
        if count == 0 {
            return;
        }
        let Some(hw) = self.hw() else {
            return;
        };
        // SAFETY: `list` is open and `count <= MAX_QUERIES`.
        unsafe {
            list.ResolveQueryData(
                &hw.heap,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                count,
                &hw.back,
                0,
            );
        }
    }

    /// Harvests completed GPU timestamps inside `HostList::reset()` (after the
    /// flight's GPU fence has signalled) and clears the list's entries.
    pub(crate) fn collect(&self) {
        if !on() {
            return;
        }
        let entries: Vec<(u8, usize, u32)> = {
            let mut g = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_empty() {
                return;
            }
            std::mem::take(&mut *g)
        };
        let Some(hw) = self.hw() else {
            return;
        };
        let count = entries.len() * 2;
        let mut ptr = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: count * 8,
        };
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        // SAFETY: the flight completed before `HostList::reset()`; read-only map.
        let ok = unsafe { hw.back.Map(0, Some(&range), Some(&mut ptr)).is_ok() };
        if !ok || ptr.is_null() {
            return;
        }
        // SAFETY: mapped `count` u64 timestamps.
        let stamps = unsafe { std::slice::from_raw_parts(ptr.cast::<u64>(), count) };
        {
            let mut acc = ACC.lock().unwrap_or_else(|e| e.into_inner());
            for (tag, key, q) in entries {
                let qi = q as usize;
                let dt = stamps[qi + 1].saturating_sub(stamps[qi]);
                let e = acc.entry((tag, key)).or_insert((0, 0, 0));
                e.0 += 1;
                e.1 += dt;
                if dt > e.2 {
                    e.2 = dt;
                }
            }
        }
        // SAFETY: matches `Map` above.
        unsafe { hw.back.Unmap(0, Some(&empty)) };
    }
}

fn tag_name(tag: u8) -> &'static str {
    match tag {
        OP_INDIRECT => "ExecuteIndirect",
        OP_DISPATCH => "Dispatch",
        OP_MESH => "DispatchMesh",
        OP_CARD_STEPS => "CopyBufferRegion(card_steps)",
        _ => "Op",
    }
}

fn label_for(tag: u8, key: usize, names: &HashMap<usize, String>) -> String {
    if tag == OP_CARD_STEPS {
        return match key {
            0 => "card_steps:reads_to_between".to_owned(),
            1 => "card_steps:writes_from_between".to_owned(),
            _ => format!("card_steps:{key}"),
        };
    }
    names
        .get(&key)
        .cloned()
        .unwrap_or_else(|| format!("pso:{key:#x}"))
}

/// Called once per presented frame; logs Top 15 by accumulated ms/frame and
/// Top 10 by peak single-call ms every 120 frames.
pub(crate) fn on_present(queue: &ID3D12CommandQueue) {
    if !on() {
        return;
    }
    let f = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    if f % REPORT_EVERY_FRAMES != 0 {
        return;
    }
    // SAFETY: live Direct queue.
    let freq = unsafe { queue.GetTimestampFrequency() }.unwrap_or(0);
    if freq == 0 {
        return;
    }
    let snapshot: Vec<((u8, usize), (u64, u64, u64))> = {
        let mut acc = ACC.lock().unwrap_or_else(|e| e.into_inner());
        acc.drain().collect()
    };
    if snapshot.is_empty() {
        return;
    }
    let to_ms = |ticks: u64| ticks as f64 * 1e3 / freq as f64;
    let frames = REPORT_EVERY_FRAMES as f64;
    let names = NAMES.read().unwrap_or_else(|e| e.into_inner());

    let mut by_total = snapshot.clone();
    by_total.sort_unstable_by(|a, b| b.1.1.cmp(&a.1.1));
    let total_sum_ms: f64 = by_total.iter().map(|x| to_ms(x.1.1) / frames).sum();
    tracing::info!(
        "GPU prof ({REPORT_EVERY_FRAMES}f, sum={total_sum_ms:.2} ms/f) Top 15 by total ms/f:"
    );
    for (i, ((tag, key), (cnt, tot, max_t))) in by_total.iter().take(15).enumerate() {
        tracing::info!(
            "  #{:02} {:<16} {:6.2} ms/f ({:6.1}/f, peak {:6.2} ms) {}",
            i + 1,
            tag_name(*tag),
            to_ms(*tot) / frames,
            *cnt as f64 / frames,
            to_ms(*max_t),
            label_for(*tag, *key, &names),
        );
    }

    let mut by_peak = snapshot;
    by_peak.sort_unstable_by(|a, b| b.1.2.cmp(&a.1.2));
    tracing::info!("GPU prof ({REPORT_EVERY_FRAMES}f) Top 10 by single-call peak ms:");
    for (i, ((tag, key), (cnt, tot, max_t))) in by_peak.iter().take(10).enumerate() {
        tracing::info!(
            "  P{:02} {:<16} peak {:6.2} ms ({:6.2} ms/f, {:6.1}/f) {}",
            i + 1,
            tag_name(*tag),
            to_ms(*max_t),
            to_ms(*tot) / frames,
            *cnt as f64 / frames,
            label_for(*tag, *key, &names),
        );
    }
}
