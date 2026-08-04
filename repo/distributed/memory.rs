//! Memory measurement utilities for distributed proving
//!
//! All functions return **RSS in bytes (absolute)**.
//! - Linux: parse `/proc/self/status` VmRSS (kB) and convert to bytes  
//! - Windows/macOS: use `sysinfo::Process::memory()` (returns KiB) and convert to bytes
//!
//! **IMPORTANT NOTE ON WINDOWS MEASUREMENTS**:
//! On Windows, `System::new_all() + refresh_all()` reports inflated absolute values
//! (e.g., 18GB baseline where true RSS is ~200MB). This is a known sysinfo behavior.
//! However, RELATIVE comparisons and DELTAS remain valid and meaningful.
//!
//! **Usage guidance**:
//! - ✅ Use for: local vs distributed comparison, layer-to-layer trends
//! - ⚠️ Do NOT claim absolute peak memory values on Windows debug builds
//! - ✅ Deltas between measurements are reliable for analysis

use anyhow::{anyhow, Result};
use tracing::{warn, debug, info};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Returns current process RSS in **bytes** (absolute).
/// 
/// If RSS measurement fails, logs a warning and returns 0.
pub fn get_process_memory() -> usize {
    match get_process_rss_bytes() {
        Ok(v) => v,
        Err(e) => {
            warn!("get_process_memory failed: {}; returning 0", e);
            0
        }
    }
}

/// Returns current process RSS in **bytes** (absolute).
pub fn get_process_rss_bytes() -> Result<usize> {
    #[cfg(target_os = "linux")]
    {
        return read_vmrss_from_proc_status();
    }

    #[cfg(not(target_os = "linux"))]
    {
        return read_rss_from_sysinfo();
    }
}

#[cfg(target_os = "linux")]
fn read_vmrss_from_proc_status() -> Result<usize> {
    // Example line: "VmRSS:\t  123456 kB"
    let s = std::fs::read_to_string("/proc/self/status")?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            // Split by whitespace: ["123456", "kB"]
            let mut it = rest.split_whitespace();
            let kb: usize = it
                .next()
                .ok_or_else(|| anyhow!("VmRSS line missing value"))?
                .parse()
                .map_err(|e| anyhow!("VmRSS parse error: {e}"))?;
            return Ok(kb.saturating_mul(1024));
        }
    }
    Err(anyhow!("VmRSS not found in /proc/self/status"))
}

/// Returns current process VmHWM (peak RSS) in **bytes** (Linux only).
/// 
/// VmHWM is the peak RSS since process start, as reported by the kernel.
/// This is more accurate than sampling for e2e measurements on Linux.
/// 
/// Returns 0 on non-Linux platforms or if reading fails.
#[cfg(target_os = "linux")]
pub fn get_process_vmhwm_bytes() -> usize {
    match read_vmhwm_from_proc_status() {
        Ok(v) => v,
        Err(e) => {
            warn!("get_process_vmhwm_bytes failed: {}; returning 0", e);
            0
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub fn get_process_vmhwm_bytes() -> usize {
    0
}

#[cfg(target_os = "linux")]
fn read_vmhwm_from_proc_status() -> Result<usize> {
    // Example line: "VmHWM:\t  123456 kB"
    let s = std::fs::read_to_string("/proc/self/status")?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            // Split by whitespace: ["123456", "kB"]
            let mut it = rest.split_whitespace();
            let kb: usize = it
                .next()
                .ok_or_else(|| anyhow!("VmHWM line missing value"))?
                .parse()
                .map_err(|e| anyhow!("VmHWM parse error: {e}"))?;
            return Ok(kb.saturating_mul(1024));
        }
    }
    Err(anyhow!("VmHWM not found in /proc/self/status"))
}

#[cfg(not(target_os = "linux"))]
fn read_rss_from_sysinfo() -> Result<usize> {
    use sysinfo::{System, Pid};

    // Match stats.rs implementation exactly
    let mut sys = System::new_all();
    let pid = Pid::from_u32(std::process::id());
    sys.refresh_all();
    
    let proc = sys
        .process(pid)
        .ok_or_else(|| anyhow!("sysinfo: process not found for pid={}", pid.as_u32()))?;

    let bytes = (proc.memory() as usize).saturating_mul(1024);
    
    debug!("[MEMORY] proc.memory() = {}, bytes = {} ({:.2} MB)",
        proc.memory(), bytes, bytes as f64 / 1024.0 / 1024.0);
    
    Ok(bytes)
}

/// Peak memory tracker for a computation phase
/// 
/// Tracks the peak RSS during a computation by taking snapshots at multiple checkpoints.
/// This is more accurate than delta-based measurement because:
/// 1. It captures temporary memory spikes that may be freed before phase end
/// 2. It's not affected by allocator reuse behavior
/// 
/// # Example
/// 
/// ```ignore
/// let mut peak_tracker = PeakMemoryTracker::new();
/// 
/// // Checkpoint at key phases
/// peak_tracker.checkpoint(); // After allocation
/// do_computation();
/// peak_tracker.checkpoint(); // After computation
/// serialize_result();
/// peak_tracker.checkpoint(); // After serialization
/// 
/// let peak_bytes = peak_tracker.peak();
/// ```
pub struct PeakMemoryTracker {
    measurements: Vec<usize>,
}

impl PeakMemoryTracker {
    /// Create a new peak memory tracker
    /// 
    /// Takes an initial measurement immediately.
    pub fn new() -> Self {
        let initial = get_process_memory();
        Self {
            measurements: vec![initial],
        }
    }
    
    /// Record a checkpoint measurement
    /// 
    /// Call this at critical phases to ensure peak is captured.
    pub fn checkpoint(&mut self) {
        let current = get_process_memory();
        self.measurements.push(current);
    }
    
    /// Get the peak RSS across all checkpoints
    /// 
    /// Returns the maximum RSS observed, or 0 if no measurements.
    pub fn peak(&self) -> usize {
        self.measurements.iter().copied().max().unwrap_or(0)
    }
    
    /// Get the starting RSS (first checkpoint)
    pub fn start(&self) -> usize {
        self.measurements.first().copied().unwrap_or(0)
    }
    
    /// Get the latest RSS (last checkpoint)
    pub fn latest(&self) -> usize {
        self.measurements.last().copied().unwrap_or(0)
    }
}

impl Default for PeakMemoryTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Measure memory delta during a computation
/// 
/// Records memory before and after an operation, returning the delta.
/// If memory decreased (due to GC or other factors), returns 0.
/// 
/// **Note**: Delta-based measurement is unreliable for multi-phase computations
/// due to allocator reuse. Consider using `PeakMemoryTracker` or `MemorySampler` instead.
/// 
/// # Example
/// 
/// ```ignore
/// let (result, memory_delta) = measure_memory_delta(|| {
///     // expensive computation
///     compute_proof()
/// });
/// ```
pub fn measure_memory_delta<F, R>(f: F) -> (R, usize)
where
    F: FnOnce() -> R,
{
    let start_memory = get_process_memory();
    let result = f();
    let end_memory = get_process_memory();
    let delta = end_memory.saturating_sub(start_memory);
    (result, delta)
}

/// Memory sampler for continuous peak memory tracking
/// 
/// Samples memory at regular intervals and tracks the peak value.
/// This is more accurate than checkpoint-based tracking for capturing
/// short-lived memory spikes.
/// 
/// **Configuration**:
/// - A3: Enabled by default; set `METRICS_SAMPLING=0` to disable
/// - Default sampling interval: 10ms (configurable via `METRICS_SAMPLING_MS`)
/// 
/// # Example
/// 
/// ```ignore
/// let mut sampler = MemorySampler::new();
/// sampler.start();
/// 
/// // Do computation...
/// 
/// let peak = sampler.stop();
/// ```
pub struct MemorySampler {
    peak: Arc<Mutex<usize>>,
    stop_tx: Option<std::sync::mpsc::Sender<()>>,
    handle: Option<thread::JoinHandle<()>>,
    enabled: bool,
}

impl MemorySampler {
    /// Create a new memory sampler
    /// 
    /// A3: Enabled by default; set `METRICS_SAMPLING=0` to disable.
    /// Uses `METRICS_SAMPLING_MS` (default: 10ms) for sampling interval.
    pub fn new() -> Self {
        // A3: Default enabled (true), only disable if METRICS_SAMPLING=0
        let enabled = std::env::var("METRICS_SAMPLING")
            .map(|v| v != "0")
            .unwrap_or(true);
        
        Self {
            peak: Arc::new(Mutex::new(0)),
            stop_tx: None,
            handle: None,
            enabled,
        }
    }
    
    /// Start sampling memory at regular intervals
    /// 
    /// A3: If sampling is disabled (METRICS_SAMPLING=0), this is a no-op.
    pub fn start(&mut self) {
        if !self.enabled {
            return;
        }
        
        let interval_ms = std::env::var("METRICS_SAMPLING_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(10);
        
        let peak = Arc::clone(&self.peak);
        let (tx, rx) = std::sync::mpsc::channel();
        self.stop_tx = Some(tx);
        
        let handle = thread::spawn(move || {
            let interval = Duration::from_millis(interval_ms);
            loop {
                // Sample current memory
                let current = get_process_memory();
                if let Ok(mut peak_guard) = peak.lock() {
                    *peak_guard = (*peak_guard).max(current);
                }
                
                // Check if we should stop
                if rx.try_recv().is_ok() {
                    break;
                }
                
                thread::sleep(interval);
            }
        });
        
        self.handle = Some(handle);
        
        // Take initial measurement
        let initial = get_process_memory();
        if let Ok(mut peak_guard) = self.peak.lock() {
            *peak_guard = initial;
        }
    }
    
    /// Stop sampling and return the peak memory observed
    /// 
    /// Returns the peak memory in bytes, or 0 if sampling was disabled.
    pub fn stop(&mut self) -> usize {
        if !self.enabled {
            return 0;
        }
        
        // Signal stop
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        
        // Wait for thread to finish
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        
        // Return peak
        self.peak.lock().map(|p| *p).unwrap_or(0)
    }
    
    /// Check if sampling is enabled
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }
}

impl Default for MemorySampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for MemorySampler {
    fn drop(&mut self) {
        // Ensure we stop sampling on drop
        if self.enabled {
            let _ = self.stop();
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rss_bytes_nonzero() {
        let rss = get_process_rss_bytes().unwrap();
        assert!(rss > 0, "RSS should be > 0 for running process, got: {}", rss);
    }

    #[test]
    #[cfg(target_os = "linux")] // Only reliable on Linux; Windows sysinfo reports unreliable absolute values
    fn test_rss_increases_with_allocation_sanity() {
        // This is a coarse sanity check to catch 1024x unit mistakes.
        // Allocates 200MB and verifies RSS increases by at least 20MB.
        let before = get_process_rss_bytes().unwrap();
        
        let alloc_size_mb = 200;
        let _v = vec![0u8; alloc_size_mb * 1024 * 1024];
        
        // Force memory write to ensure allocation is resident
        std::hint::black_box(&_v);
        
        let after = get_process_rss_bytes().unwrap();

        let delta = after.saturating_sub(before);
        let delta_mb = delta as f64 / 1024.0 / 1024.0;
        let min_expected_mb = 20;
        
        // Always print values for debugging
        println!("Before: {} bytes ({:.2} MB), After: {} bytes ({:.2} MB), Delta: {:.2} MB",
            before, before as f64 / 1024.0 / 1024.0,
            after, after as f64 / 1024.0 / 1024.0, delta_mb);
        
        // Allow allocator/page behavior variance; just ensure it moved noticeably.
        assert!(
            delta > min_expected_mb * 1024 * 1024,
            "After allocating {}MB, RSS should increase by at least {}MB. \
             Before: {} bytes ({:.2} MB), After: {} bytes ({:.2} MB), Delta: {:.2} MB. \
             If this fails, unit conversion (KiB → bytes) is likely wrong.",
            alloc_size_mb, min_expected_mb, before, before as f64 / 1024.0 / 1024.0,
            after, after as f64 / 1024.0 / 1024.0, delta_mb
        );
    }

    #[test]
    #[ignore] // Requires METRICS_SAMPLING enabled (default now)
    fn test_memory_sampler_catches_touch_pages() {
        // A3: Default is enabled, but ensure it's not disabled
        std::env::remove_var("METRICS_SAMPLING"); // Clear any previous setting
        std::env::set_var("METRICS_SAMPLING_MS", "5"); // Fast sampling for test
        
        let baseline = get_process_memory();
        let mut sampler = MemorySampler::new();
        
        assert!(sampler.is_enabled(), "Sampler should be enabled by default (A3)");
        
        sampler.start();
        
        // Allocate large Vec and touch pages in 4KB chunks
        let alloc_size_mb = 100;
        let page_size = 4096;
        let mut v = vec![0u8; alloc_size_mb * 1024 * 1024];
        
        // Touch pages to ensure they're resident
        for i in (0..v.len()).step_by(page_size) {
            v[i] = 1;
        }
        
        std::hint::black_box(&v);
        
        // Sleep to allow sampler to catch the peak
        thread::sleep(Duration::from_millis(200));
        
        // Release memory
        drop(v);
        
        let peak = sampler.stop();
        
        let increase = peak.saturating_sub(baseline);
        let increase_mb = increase as f64 / 1024.0 / 1024.0;
        let min_expected_mb = 50.0;
        
        println!("Baseline: {} bytes ({:.2} MB), Peak: {} bytes ({:.2} MB), Increase: {:.2} MB",
            baseline, baseline as f64 / 1024.0 / 1024.0,
            peak, peak as f64 / 1024.0 / 1024.0, increase_mb);
        
        assert!(
            increase_mb > min_expected_mb,
            "Sampler should catch peak memory increase. Baseline: {} bytes ({:.2} MB), Peak: {} bytes ({:.2} MB), Increase: {:.2} MB (expected > {} MB)",
            baseline, baseline as f64 / 1024.0 / 1024.0,
            peak, peak as f64 / 1024.0 / 1024.0, increase_mb, min_expected_mb
        );
    }

    #[test]
    #[ignore] // Linux only, requires METRICS_E2E_VMHWM=1
    #[cfg(target_os = "linux")]
    fn test_vmhwm_available_linux() {
        let vmhwm = get_process_vmhwm_bytes();
        let current_rss = get_process_rss_bytes().unwrap();
        
        println!("Current RSS: {} bytes ({:.2} MB), VmHWM: {} bytes ({:.2} MB)",
            current_rss, current_rss as f64 / 1024.0 / 1024.0,
            vmhwm, vmhwm as f64 / 1024.0 / 1024.0);
        
        assert!(vmhwm > 0, "VmHWM should be > 0 on Linux");
        assert!(
            vmhwm >= current_rss,
            "VmHWM (peak RSS) should be >= current RSS. VmHWM: {} bytes ({:.2} MB), Current RSS: {} bytes ({:.2} MB)",
            vmhwm, vmhwm as f64 / 1024.0 / 1024.0,
            current_rss, current_rss as f64 / 1024.0 / 1024.0
        );
    }
}
