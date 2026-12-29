//! Windows GPU memory snapshots sourced from DXGI's adapter-local budget.

use std::collections::HashMap;

use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    IDXGIAdapter3, IDXGIFactory1,
};
use windows::core::Interface;

#[derive(Clone, Copy)]
pub(super) struct MemorySnapshot {
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
    pub used_bytes: Option<u64>,
}

/// Returns memory readings only for uniquely named DXGI adapters. Wgpu exposes
/// the device name but not its DXGI LUID here, so duplicate names are ambiguous.
pub(super) fn snapshot() -> HashMap<String, MemorySnapshot> {
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return HashMap::new();
    };

    let mut adapters = Vec::new();
    for index in 0..128 {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
            break;
        };
        let Ok(description) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        let end = description
            .Description
            .iter()
            .position(|character| *character == 0)
            .unwrap_or(description.Description.len());
        let name = String::from_utf16_lossy(&description.Description[..end]);
        let total = u64::try_from(description.DedicatedVideoMemory)
            .ok()
            .filter(|bytes| *bytes > 0);
        let (free, used) = total.map_or((None, None), |_| {
            adapter
                .cast::<IDXGIAdapter3>()
                .ok()
                .and_then(|adapter| {
                    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    unsafe {
                        adapter.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                    }
                    .ok()
                    .map(|()| {
                        (
                            Some(info.Budget.saturating_sub(info.CurrentUsage)),
                            Some(info.CurrentUsage),
                        )
                    })
                })
                .unwrap_or((None, None))
        });
        adapters.push((
            normalize_name(&name),
            MemorySnapshot {
                total_bytes: total,
                free_bytes: free,
                used_bytes: used,
            },
        ));
    }

    let mut counts = HashMap::<String, usize>::new();
    for (name, _) in &adapters {
        *counts.entry(name.clone()).or_default() += 1;
    }
    adapters
        .into_iter()
        .filter(|(name, _)| !name.is_empty() && counts.get(name) == Some(&1))
        .collect()
}

pub(super) fn normalize_name(name: &str) -> String {
    name.trim().to_lowercase()
}
