//! Metrics collection for distributed proving performance analysis
//! 
//! This module defines the data structures for collecting per-layer and end-to-end
//! metrics for comparing local vs distributed proving performance.
//! 
//! ## Memory Measurement Note
//! 
//! Memory metrics are RSS snapshots (absolute) sampled at phase boundaries.
//! They are not true peak RSS unless explicitly stated.
//! 
//! ## Design Principles: Measured vs Derived
//! 
//! **Measured Metrics (directly recorded):**
//! - `prove_time_ms`: Wall-clock time for proving (local or distributed)
//! - `roundtrip_ms`: Master send task → receive result (distributed only)
//! - `serialization_ms`: Serialize task + deserialize result time
//! - `worker_compute_ms`: Pure worker computation time (no I/O)
//! - `master_finalize_ms`: Master-side finalization (transcript, sumcheck)
//! - `proof_size_bytes`: Proof contribution size
//! - `task_bytes`: Master→Worker payload size
//! - `result_bytes`: Worker→Master result size
//! 
//! **Derived Metrics (computed in post-processing, NOT stored in structs):**
//! - `network_ms = max(0, roundtrip_ms - serialization_ms - worker_compute_ms)`
//!   - **NOT a measured field**: No LayerMetrics field for this
//!   - Residual method to isolate network/coordination overhead
//!   - Avoids cross-thread timing skew issues (different machines/clocks)
//!   - More stable than direct measurement
//!   - Paper explanation: "Network overhead computed as residual time"
//! - `dist_overhead_ms = distributed_time - local_time` (per-layer or total)
//! - `comm_ratio = (serialization_ms + network_ms) / roundtrip_ms`
//! 
//! ## For Local Mode:
//! All distributed-only fields (roundtrip_ms, serialization_ms, worker_compute_ms, 
//! master_finalize_ms, task_bytes, result_bytes) are set to 0.
//! 
//! ## Paper-Level Usage:
//! 1. Per-layer comparison: Compare `prove_time_ms` across modes
//! 2. Bottleneck identification: Find layers with high overhead
//! 3. Communication cost: Analyze `task_bytes` and `result_bytes`
//! 4. Network overhead: Compute derived `network_ms` for interpretation

use anyhow::Result;
use serde::{Serialize, Deserialize};
use std::time::Duration;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering};
use once_cell::sync::Lazy;

/// Global CSV write lock to prevent concurrent write interleaving
/// 
/// This lock ensures that all CSV writes are serialized globally across all threads/tasks.
/// Without this lock, concurrent writes can cause line interleaving where one line's end
/// gets concatenated with another line's beginning without a newline separator.
static CSV_WRITE_LOCK: Lazy<Arc<Mutex<()>>> = Lazy::new(|| Arc::new(Mutex::new(())));

/// Global run ID counter to prevent collisions
/// 
/// This counter ensures that even if multiple MetricsCollector instances are created
/// in the same nanosecond, they will have unique run_ids.
static RUN_ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Per-layer metrics for detailed performance analysis
/// 
/// This structure captures metrics for each layer (Dense, Conv, Activation, etc.)
/// to enable per-layer comparison between local and distributed proving.
/// 
/// **Paper Usage:**
/// - Compare prove_time_ms between local and distributed modes
/// - Identify bottleneck layers (especially Convolution)
/// - Analyze distributed overhead (serialization + network time)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerMetrics {
    /// Unique identifier for this proving run
    pub run_id: String,

    /// Trial identifier within the same run (for repeated experiments)
    /// 
    /// If you don't use repeated trials, this should be 0.
    pub trial_id: usize,
    
    /// Proving mode: "local" or "distributed"
    pub mode: String,
    
    /// Layer index in the model (0-based)
    pub layer_idx: usize,
    
    /// Layer type: "Convolution", "Dense", "Activation", "Pooling", etc.
    pub layer_type: String,
    
    /// Total proving time for this layer (milliseconds)
    /// 
    /// **Strict Definition (B. 修改后的定义):**
    /// - **Local mode**: Wall-clock time for local layer proving
    /// - **Distributed mode**: Compute-only time = `worker_compute_ms + master_finalize_ms`
    ///   - 这是纯计算时间，不包含网络传输、等待等开销
    ///   - `roundtrip_ms` 字段保留作为 debug/辅助分析（包含等待时间）
    /// 
    /// **Paper Usage:**
    /// - 用于对比 local vs distributed 的纯计算性能
    /// - `roundtrip_ms` 用于分析端到端延迟（包含网络、等待等）
    pub prove_time_ms: f64,

    /// End-to-end round-trip time for this layer (milliseconds)
    /// 
    /// **B. 修改后的定义：保留作为 debug/辅助分析字段**
    /// - 此字段包含完整的端到端时间（包含等待、网络传输等）
    /// - **不再作为主指标**，主指标改为 `prove_time_ms` (compute-only)
    /// - 用于 debug 和辅助分析（例如：分析网络延迟、等待时间等）
    /// 
    /// **Only meaningful in distributed mode:**
    /// - Time from master sending the task to receiving the result
    /// - Includes serialization, network, worker compute, master finalize, and waiting time
    /// - For local mode: 0.0
    pub roundtrip_ms: f64,
    
    /// Proof size generated by this layer (bytes)
    /// 
    /// This is the size of the proof contribution from this layer.
    /// Used for communication and storage cost analysis.
    pub proof_size_bytes: usize,
    
    /// Worker pure computation time (milliseconds)
    /// 
    /// **Only meaningful in distributed mode:**
    /// - Time spent on worker for pure computation (no transcript operations)
    /// - For local mode: 0.0 or N/A
    pub worker_compute_ms: f64,
    
    /// Master finalize time (milliseconds)
    /// 
    /// **Only meaningful in distributed mode:**
    /// - Time spent on master for finalization (transcript writes, sumcheck proofs)
    /// - For local mode: 0.0 or N/A (included in prove_time_ms)
    pub master_finalize_ms: f64,
    
    /// Serialization time (milliseconds)
    /// 
    /// **LEGACY: 论文主结果不使用此字段**
    /// - 此字段可能包含 A 阶段的序列化时间
    /// - 论文主结果使用 `network_ser_ms_B/C` 代替（仅 B/C 阶段）
    /// - 后续将移除或改为 debug 导出
    /// 
    /// **Only meaningful in distributed mode:**
    /// - Total time for serialization (master) + deserialization (worker)
    /// - For local mode: 0.0 or N/A
    pub serialization_ms: f64,
    
    /// Network transmission time (milliseconds)
    /// 
    /// **LEGACY: 论文主结果不使用此字段**
    /// - 此字段是 derived 指标（计算得出，非直接测量）
    /// - 论文主结果使用 `network_bytes_B/C` 和 `network_ser_ms_B/C` 代替
    /// - 后续将移除或改为 debug 导出
    /// 
    /// **Critical for distributed analysis - Pure network overhead:**
    /// - Computed as: `max(0, roundtrip_ms - serialization_ms - worker_compute_ms - master_finalize_ms)`
    /// - Represents actual data transmission time between master and worker
    /// - This is the fundamental cost introduced by distribution (NOT parallelization benefit)
    /// - For local mode: 0.0
    pub network_transmission_ms: f64,

    /// Payload bytes sent from master to worker for this layer
    /// 
    /// **网络统计口径说明：**
    /// - 仅包含 B 阶段（ExecuteProveTask）的字节数
    /// - **不包含** A 阶段（StageProveTaskPayload）的字节数
    /// - 论文主结果使用：`network_bytes_B = task_bytes`
    /// 
    /// **Only meaningful in distributed mode:**
    /// - Serialized task bytes (after framing)
    /// - For local mode: 0
    pub task_bytes: usize,

    /// Payload bytes sent from worker back to master for this layer
    /// 
    /// **网络统计口径说明：**
    /// - 仅包含 C 阶段（ProveTaskResult）的字节数
    /// - 包括：intermediate_data + new_claim + commit_claims + witness_claims + 控制信息
    /// - 论文主结果使用：`network_bytes_C = result_bytes`
    /// 
    /// **Only meaningful in distributed mode:**
    /// - Serialized result bytes (after framing)
    /// - For local mode: 0
    pub result_bytes: usize,
    
    /// Worker memory increase during task processing (bytes)
    ///
    /// **Delta measurement (end - start):**
    /// - Local: Memory delta for the layer proving phase
    /// - Distributed: Memory delta during worker computation
    ///
    /// This follows the same methodology as stats.rs to measure actual
    /// memory consumption rather than inflated absolute snapshots.
    pub worker_memory_bytes: usize,
    
    /// Master memory increase during finalization (bytes)
    ///
    /// **Delta measurement (end - start):**
    /// - Local: Memory delta (same as worker, same process)
    /// - Distributed: Memory delta during master finalization
    ///
    /// This follows the same methodology as stats.rs to measure actual
    /// memory consumption rather than inflated absolute snapshots.
    pub master_memory_bytes: usize,
}

impl LayerMetrics {
    /// Create a new LayerMetrics instance
    pub fn new(
        run_id: String,
        trial_id: usize,
        mode: String,
        layer_idx: usize,
        layer_type: String,
    ) -> Self {
        Self {
            run_id,
            trial_id,
            mode,
            layer_idx,
            layer_type,
            prove_time_ms: 0.0,
            roundtrip_ms: 0.0,
            proof_size_bytes: 0,
            worker_compute_ms: 0.0,
            master_finalize_ms: 0.0,
            serialization_ms: 0.0,
            network_transmission_ms: 0.0,
            task_bytes: 0,
            result_bytes: 0,
            worker_memory_bytes: 0,
            master_memory_bytes: 0,
        }
    }
    
    /// Convert duration to milliseconds
    pub fn duration_to_ms(duration: Duration) -> f64 {
        duration.as_secs_f64() * 1000.0
    }
    
    /// Get CSV header row
    pub fn csv_header() -> &'static str {
        "run_id,trial_id,mode,layer_idx,layer_type,\
prove_time_ms,proof_size_bytes,\
roundtrip_ms,serialization_ms,network_transmission_ms,worker_compute_ms,master_finalize_ms,\
task_bytes,result_bytes,worker_memory_mb,master_memory_mb"
    }
    
    /// Convert to CSV row
    pub fn to_csv_row(&self) -> String {
        // Convert memory from bytes to MB with 2 decimal places
        let worker_memory_mb = (self.worker_memory_bytes as f64) / (1024.0 * 1024.0);
        let master_memory_mb = (self.master_memory_bytes as f64) / (1024.0 * 1024.0);
        
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.2},{:.2}",
            self.run_id,
            self.trial_id,
            self.mode,
            self.layer_idx,
            self.layer_type,
            self.prove_time_ms,
            self.proof_size_bytes,
            self.roundtrip_ms,
            self.serialization_ms,
            self.network_transmission_ms,
            self.worker_compute_ms,
            self.master_finalize_ms,
            self.task_bytes,
            self.result_bytes,
            worker_memory_mb,
            master_memory_mb
        )
    }
}

/// MODIFIED: Inference result metrics - stores actual argmax results from three versions
#[derive(Debug, Clone)]
pub struct AccuracyMetrics {
    /// PyTorch inference result (argmax index)
    pub pytorch_result: Option<usize>,
    /// Rust Local inference result (argmax index)
    pub rust_local_result: Option<usize>,
    /// Rust Distributed inference result (argmax index)
    pub rust_distributed_result: Option<usize>,
}

/// End-to-end metrics for overall performance comparison
/// 
/// This structure captures metrics for the entire proving run to answer
/// the question: "Is distributed proving worth it?"
/// 
/// **Paper Usage:**
/// - Compare total_prove_time_ms between local and distributed modes
/// - Analyze scalability (num_workers impact)
/// - Evaluate overall proof size
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct E2EMetrics {
    /// Unique identifier for this proving run
    pub run_id: String,

    /// Trial identifier within the same run (for repeated experiments)
    /// 
    /// If you don't use repeated trials, this should be 0.
    pub trial_id: usize,
    
    /// Proving mode: "local" or "distributed"
    pub mode: String,
    
    /// Model name/identifier: "CNN", "MLP", etc.
    pub model_name: String,
    
    /// Number of layers in the model
    pub num_layers: usize,
    
    /// Number of workers used (only meaningful in distributed mode)
    /// 
    /// For local mode: 0 or N/A
    pub num_workers: usize,
    
    /// Total proving time for entire model (milliseconds)
    /// 
    /// **Strict Definition:**
    /// - Wall-clock end-to-end time from start to finish
    /// - **NOT sum of per-layer prove_time_ms** (layers may overlap in parallel execution)
    /// - For local mode: Total time to generate entire proof
    /// - For distributed mode: Total time including all coordination
    /// 
    /// **Paper Usage:**
    /// - Main metric for "total cost" comparison
    /// - Use total_roundtrip_ms, total_serialization_ms etc. for breakdown analysis
    pub total_prove_time_ms: f64,
    
    /// Total proof size (bytes)
    /// 
    /// This is the size of the final proof object.
    pub total_proof_size_bytes: usize,

    /// Sum of per-layer roundtrip_ms over the entire run.
    /// 
    /// **LEGACY: 论文主结果不使用此字段**
    /// - 此字段包含等待时间，不是纯网络传输时间
    /// - 论文主结果使用 `network_bytes_B/C` 和 `network_ser_ms_B/C` 代替
    /// - 后续将移除或改为 debug 导出
    /// 
    /// Note: this may be larger than total_prove_time_ms due to parallelism,
    /// and should be interpreted as "sum of per-layer round-trips", not
    /// wall-clock.
    pub total_roundtrip_ms: f64,

    /// Sum of per-layer serialization_ms over the entire run.
    /// 
    /// **LEGACY: 论文主结果不使用此字段**
    /// - 此字段可能包含 A 阶段的序列化时间
    /// - 论文主结果使用 `network_ser_ms_B/C` 代替（仅 B/C 阶段）
    /// - 后续将移除或改为 debug 导出
    pub total_serialization_ms: f64,

    /// Sum of per-layer worker_compute_ms over the entire run.
    pub total_worker_compute_ms: f64,

    /// Sum of per-layer master_finalize_ms over the entire run.
    pub total_master_finalize_ms: f64,

    /// Sum of per-layer task_bytes over the entire run.
    /// 
    /// **网络统计口径说明：**
    /// - 仅包含 B 阶段（ExecuteProveTask）的总字节数
    /// - **不包含** A 阶段（StageProveTaskPayload）的字节数
    /// - 论文主结果使用：`network_bytes_total_B = total_task_bytes`
    pub total_task_bytes: usize,

    /// Sum of per-layer result_bytes over the entire run.
    /// 
    /// **网络统计口径说明：**
    /// - 仅包含 C 阶段（ProveTaskResult）的总字节数
    /// - 论文主结果使用：`network_bytes_total_C = total_result_bytes`
    pub total_result_bytes: usize,
    
    /// Peak worker memory usage across all layers (bytes)
    /// 
    /// **Aggregation Strategy:**
    /// - Takes the maximum `worker_memory_bytes` across all layers
    /// - Represents the highest RSS observed by worker process during entire proving
    /// - This is the "memory high-water mark" for capacity planning
    
    /// Peak worker RSS snapshot across all layers (bytes)
    /// 
    /// **Aggregation:**
    /// - Takes the maximum worker_memory_bytes across all layers
    /// - Represents highest RSS snapshot observed during entire proving
    /// 
    /// **Note**: This is max of snapshots, not a true peak unless checkpoints are dense.
    pub peak_worker_memory_bytes: usize,
    
    /// Peak master RSS snapshot across all layers (bytes)
    /// 
    /// **Aggregation:**
    /// - Takes the maximum master_memory_bytes across all layers
    /// - Represents highest RSS snapshot observed during entire proving
    /// 
    /// **Note**: This is max of snapshots, not a true peak unless checkpoints are dense.
    pub peak_master_memory_bytes: usize,
    
    /// Data preparation time (milliseconds) - MODIFIED: For two-stage distributed proving
    /// 
    /// **Definition:**
    /// - Time spent in Phase 2: Data Preparation & Staging
    /// - Includes: serialization, network transfer, worker caching
    /// - Only meaningful in distributed mode (0 for local mode)
    /// 
    /// **Paper Usage:**
    /// - Analyze data transfer overhead
    /// - Compare with prove_time_ms to understand time breakdown
    pub data_prep_time_ms: f64,
    
    /// Prove time (milliseconds) - For two-stage distributed proving
    /// 
    /// **Definition:**
    /// - Time spent in Phase 5: Pure validation computation
    /// - Excludes: data preparation, serialization, network transfer
    /// - Pure computation time after all data is staged
    /// 
    /// **Paper Usage:**
    /// - Compare with local proving time to measure parallelization benefit
    /// - Should be <= local_time for effective distributed proving
    pub prove_time_ms: f64,
    
    /// Verify time (milliseconds)
    /// 
    /// **Definition:**
    /// - Time spent verifying the proof
    /// - Includes all verification computation
    /// 
    /// **Paper Usage:**
    /// - Analyze verification overhead
    /// - Compare verification time across different proof sizes
    pub verify_time_ms: f64,
    
    /// MODIFIED: PyTorch inference result (argmax index, None if not available)
    pub pytorch_result: Option<usize>,
    
    /// MODIFIED: Rust Local inference result (argmax index)
    pub rust_local_result: Option<usize>,
    
    /// MODIFIED: Rust Distributed inference result (argmax index)
    pub rust_distributed_result: Option<usize>,
}

impl E2EMetrics {
    /// Create a new E2EMetrics instance
    pub fn new(
        run_id: String,
        mode: String,
        model_name: String,
    ) -> Self {
        Self {
            run_id,
            trial_id: 0,
            mode,
            model_name,
            num_layers: 0,
            num_workers: 0,
            total_prove_time_ms: 0.0,
            total_proof_size_bytes: 0,
            total_roundtrip_ms: 0.0,
            total_serialization_ms: 0.0,
            total_worker_compute_ms: 0.0,
            total_master_finalize_ms: 0.0,
            total_task_bytes: 0,
            total_result_bytes: 0,
            peak_worker_memory_bytes: 0,
            peak_master_memory_bytes: 0,
            data_prep_time_ms: 0.0,
            prove_time_ms: 0.0,
            verify_time_ms: 0.0,
            pytorch_result: None,  // MODIFIED: Initialize inference result fields
            rust_local_result: None,
            rust_distributed_result: None,
        }
    }
    
    /// Get CSV header row
    /// MODIFIED: Added data_prep_time_ms, prove_time_ms, verify_time_ms, and inference results
    pub fn csv_header() -> &'static str {
        "run_id,trial_id,mode,model_name,num_layers,num_workers,\
total_prove_time_ms,total_proof_size_bytes,\
total_roundtrip_ms,total_serialization_ms,total_worker_compute_ms,total_master_finalize_ms,\
total_task_bytes,total_result_bytes,peak_worker_memory_bytes,peak_master_memory_bytes,\
data_prep_time_ms,prove_time_ms,verify_time_ms,pytorch_result,rust_local_result,rust_distributed_result"
    }
    
    /// Convert to CSV row
    /// MODIFIED: Added data_prep_time_ms, prove_time_ms, verify_time_ms, and inference results
    pub fn to_csv_row(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            self.run_id,
            self.trial_id,
            self.mode,
            self.model_name,
            self.num_layers,
            self.num_workers,
            self.total_prove_time_ms,
            self.total_proof_size_bytes,
            self.total_roundtrip_ms,
            self.total_serialization_ms,
            self.total_worker_compute_ms,
            self.total_master_finalize_ms,
            self.total_task_bytes,
            self.total_result_bytes,
            self.peak_worker_memory_bytes,
            self.peak_master_memory_bytes,
            self.data_prep_time_ms,
            self.prove_time_ms,
            self.verify_time_ms,
            self.pytorch_result.map(|v| v.to_string()).unwrap_or_else(|| "".to_string()),
            self.rust_local_result.map(|v| v.to_string()).unwrap_or_else(|| "".to_string()),
            self.rust_distributed_result.map(|v| v.to_string()).unwrap_or_else(|| "".to_string()),
        )
    }
}

/// Derived metrics computed from measured metrics
/// 
/// These metrics are NOT directly measured, but computed from LayerMetrics and E2EMetrics
/// during post-processing (e.g., in Python analysis scripts).
/// 
/// **Paper Usage:**
/// - dist_overhead_time: How much extra time does distributed mode take?
/// - dist_overhead_ratio: What percentage of distributed time is overhead?
/// - comm_ratio: What percentage is communication cost?
/// 
/// **Note:** These are computed metrics, not stored in CSV files.
/// They should be calculated during analysis:
/// 
/// ```python
/// # Example Python computation
/// dist_overhead_time = distributed_total_time - local_total_time
/// dist_overhead_ratio = overhead / distributed_total_time
/// network_ms = max(0, roundtrip_ms - serialization_ms - worker_compute_ms)
/// comm_ratio = (serialization + network_ms) / distributed_total_time
/// ```
pub struct DerivedMetrics {
    /// Distributed overhead time (milliseconds)
    /// 
    /// Computed as: distributed_total_time - local_total_time
    pub dist_overhead_time_ms: f64,
    
    /// Distributed overhead ratio (0.0 to 1.0)
    /// 
    /// Computed as: overhead / distributed_total_time
    pub dist_overhead_ratio: f64,
    
    /// Communication cost ratio (0.0 to 1.0)
    /// 
    /// Computed as: (serialization + network) / distributed_total_time
    pub comm_ratio: f64,
}

/// Run metadata for unified metrics
#[derive(Clone, Debug, Default)]
pub struct RunMeta {
    pub suite_name: String,
    pub experiment_name: String,
    pub model_name: String,
    pub model_type: String,  // MLP/CNN
    pub model_path: String,
    pub kind: String,   // performance/accuracy/equivalence/malicious
    pub mode: String,   // local/distributed
    pub scale: String,  // S/M/L if exists
    pub run_tag: String,
    pub seed: u64,
    pub repeat_idx: usize,
}

/// Metrics collector for Metrics V2 (unified long table format)
/// 
/// This struct collects metrics during proving and exports them in a unified format
/// following METRICS_SPEC_V2.md:
/// - Single unified CSV table (metrics_unified.csv)
/// - Long table format: one row per record (e2e or layer)
/// - Network metrics only count B/C phases (not A)
/// - Local and distributed modes use the same columns
#[derive(Debug, Clone)]
pub struct MetricsCollector {
    /// Per-layer metrics (legacy, for backward compatibility)
    pub layer_metrics: Vec<LayerMetrics>,
    
    /// End-to-end metrics (legacy, for backward compatibility)
    pub e2e_metrics: Option<E2EMetrics>,
    
    /// Unified metrics (Metrics V2: long table format)
    pub unified_metrics: Vec<UnifiedMetrics>,
    
    /// Current run ID
    pub current_run_id: String,
    
    /// Run metadata for filling unified metrics
    run_meta: Option<RunMeta>,
}

impl MetricsCollector {
    /// Create a new metrics collector with a unique run_id
    /// 
    /// **Run ID uniqueness guarantee:**
    /// - Uses nanosecond-precision timestamp + atomic counter
    /// - Ensures strong uniqueness even if multiple collectors are created in the same nanosecond
    /// - Format: "run_{nanos}_{counter}"
    pub fn new() -> Self {
        // Get nanosecond timestamp
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        
        // Get atomic counter (prevents collision even in same nanosecond)
        let counter = RUN_ID_COUNTER.fetch_add(1, Ordering::SeqCst);
        
        // Format: run_{nanos}_{counter}
        let run_id = format!("run_{}_{}", nanos, counter);
        
        Self {
            layer_metrics: Vec::new(),
            e2e_metrics: None,
            unified_metrics: Vec::new(),
            current_run_id: run_id,
            run_meta: None,
        }
    }
    
    /// Set run metadata for filling unified metrics
    pub fn set_run_meta(&mut self, meta: RunMeta) {
        self.run_meta = Some(meta);
    }
    
    /// Add a layer metric
    pub fn add_layer_metric(&mut self, metric: LayerMetrics) {
        self.layer_metrics.push(metric);
    }
    
    /// Record a layer metric (convenience method)
    pub fn record_layer(
        &mut self,
        _layer_id: String,
        layer_type: String,
        prove_time_ms: f64,
        proof_size_bytes: usize,
    ) {
        self.record_layer_with_mode(_layer_id, layer_type, prove_time_ms, proof_size_bytes, "distributed");
    }
    
    /// Record a layer metric with specific mode (convenience method)
    pub fn record_layer_with_mode(
        &mut self,
        _layer_id: String,
        layer_type: String,
        prove_time_ms: f64,
        proof_size_bytes: usize,
        mode: &str,
    ) {
        let layer_idx = self.layer_metrics.len();
        let mut metric = LayerMetrics::new(
            self.current_run_id.clone(),
            0, // trial_id
            mode.to_string(),
            layer_idx,
            layer_type,
        );
        metric.prove_time_ms = prove_time_ms;
        metric.proof_size_bytes = proof_size_bytes;
        self.layer_metrics.push(metric);
    }
    
    /// Record a layer metric with full distributed fields
    pub fn record_layer_with_distributed_details(
        &mut self,
        layer_type: String,
        prove_time_ms: f64,
        proof_size_bytes: usize,
        roundtrip_ms: f64,
        serialization_ms: f64,
        worker_compute_ms: f64,
        master_finalize_ms: f64,
        task_bytes: usize,
        result_bytes: usize,
        worker_memory_bytes: usize,
        master_memory_bytes: usize,
    ) {
        let layer_idx = self.layer_metrics.len();
        let mut metric = LayerMetrics::new(
            self.current_run_id.clone(),
            0, // trial_id
            "distributed".to_string(),
            layer_idx,
            layer_type,
        );
        metric.prove_time_ms = prove_time_ms;
        metric.proof_size_bytes = proof_size_bytes;
        metric.roundtrip_ms = roundtrip_ms;
        metric.serialization_ms = serialization_ms;
        metric.worker_compute_ms = worker_compute_ms;
        metric.master_finalize_ms = master_finalize_ms;
        
        // Calculate network transmission time as residual
        // network_ms = roundtrip - (serialization + worker_compute + master_finalize)
        let network_ms = (roundtrip_ms - serialization_ms - worker_compute_ms - master_finalize_ms).max(0.0);
        metric.network_transmission_ms = network_ms;
        
        metric.task_bytes = task_bytes;
        metric.result_bytes = result_bytes;
        metric.worker_memory_bytes = worker_memory_bytes;
        metric.master_memory_bytes = master_memory_bytes;
        self.layer_metrics.push(metric);
    }
    
    /// Set end-to-end metrics
    pub fn set_e2e_metrics(&mut self, metric: E2EMetrics) {
        self.e2e_metrics = Some(metric);
    }
    
    /// Compute and set end-to-end metrics from collected per-layer metrics.
    ///
    /// This helper is intended to be called once per run, after all
    /// LayerMetrics have been recorded.
    /// 
    /// MODIFIED: Added optional data_prep_time_ms, prove_time_ms, and verify_time_ms for two-stage distributed proving
    pub fn finalize_e2e_from_layers(
        &mut self,
        model_name: &str,
        mode: &str,
        num_workers: usize,
        wallclock_total_ms: f64,
        total_proof_size_bytes: usize,
    ) {
        self.finalize_e2e_from_layers_with_timing(
            model_name,
            mode,
            num_workers,
            wallclock_total_ms,
            total_proof_size_bytes,
            None, // data_prep_time_ms
            None, // prove_time_ms
            None, // verify_time_ms
            None, // accuracy_metrics
        )
    }
    
    /// MODIFIED: Extended version with timing breakdown and accuracy metrics
    pub fn finalize_e2e_from_layers_with_timing(
        &mut self,
        model_name: &str,
        mode: &str,
        num_workers: usize,
        wallclock_total_ms: f64,
        total_proof_size_bytes: usize,
        data_prep_time_ms: Option<f64>,
        prove_time_ms: Option<f64>,
        verify_time_ms: Option<f64>,
        accuracy_metrics: Option<AccuracyMetrics>,
    ) {
        let mut e2e = E2EMetrics::new(self.current_run_id.clone(), mode.to_string(), model_name.to_string());

        // If you need trials, you can plumb a non-zero trial_id here.
        e2e.trial_id = 0;
        e2e.num_workers = num_workers;

        // Aggregate over all layers for this collector.
        e2e.num_layers = self.layer_metrics.len();
        e2e.total_prove_time_ms = wallclock_total_ms;
        e2e.total_proof_size_bytes = total_proof_size_bytes;

        for m in &self.layer_metrics {
            e2e.total_roundtrip_ms += m.roundtrip_ms;
            e2e.total_serialization_ms += m.serialization_ms;
            e2e.total_worker_compute_ms += m.worker_compute_ms;
            e2e.total_master_finalize_ms += m.master_finalize_ms;
            e2e.total_task_bytes += m.task_bytes;
            e2e.total_result_bytes += m.result_bytes;
            // Peak memory is the maximum across all layers
            e2e.peak_worker_memory_bytes = e2e.peak_worker_memory_bytes.max(m.worker_memory_bytes);
            e2e.peak_master_memory_bytes = e2e.peak_master_memory_bytes.max(m.master_memory_bytes);
        }
        
        // MODIFIED: Set two-stage timing breakdown if provided
        if let Some(data_prep) = data_prep_time_ms {
            e2e.data_prep_time_ms = data_prep;
        }
        if let Some(prove_time) = prove_time_ms {
            e2e.prove_time_ms = prove_time;
        }
        if let Some(verify_time) = verify_time_ms {
            e2e.verify_time_ms = verify_time;
        }
        
        // MODIFIED: Set inference result metrics if provided
        if let Some(acc) = accuracy_metrics {
            e2e.pytorch_result = acc.pytorch_result;
            e2e.rust_local_result = acc.rust_local_result;
            e2e.rust_distributed_result = acc.rust_distributed_result;
        }

        self.e2e_metrics = Some(e2e);
    }
    
    /// Write a single row to CSV with global lock protection
    /// 
    /// This function ensures:
    /// 1. Global serialization via CSV_WRITE_LOCK (prevents concurrent write interleaving)
    /// 2. Header is written if file doesn't exist or is empty
    /// 3. Each row is written as a single atomic write_all operation
    /// 4. No BufWriter to avoid buffering issues
    /// 5. Optional blank line after row (for experiment separation)
    /// 
    /// **Critical for correctness**: All CSV writes MUST go through this function
    /// to prevent line interleaving in concurrent scenarios.
    fn write_csv_row_atomic(path: &str, header: &str, row: &str, add_blank_line: bool) -> Result<()> {
        use std::fs::{OpenOptions, metadata};
        use std::io::Write;

        // CRITICAL: Acquire global lock to serialize all CSV writes
        let _guard = CSV_WRITE_LOCK.lock().unwrap();

        // Check if we need to write header
        let file_exists = std::path::Path::new(path).exists();
        let need_header = if !file_exists {
            true
        } else {
            let meta = metadata(path)?;
            meta.len() == 0
        };

        // Open file in append mode
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;

        // Write header if needed (single write_all)
        if need_header {
            let header_line = format!("{}\n", header);
            file.write_all(header_line.as_bytes())?;
            file.flush()?;
        }

        // Write row (single write_all with newline)
        let row_line = if add_blank_line {
            // Add extra newline for experiment separation
            format!("{}\n\n", row)
        } else {
            format!("{}\n", row)
        };
        file.write_all(row_line.as_bytes())?;
        file.flush()?;

        // Lock is automatically released when _guard goes out of scope
        Ok(())
    }
    
    /// Export layer metrics to CSV file
    /// 
    /// - Uses global lock to prevent concurrent write interleaving
    /// - If the file does not exist or is empty, a header row is written first
    /// - Each row is written atomically with a single write_all operation
    pub fn export_layer_metrics_csv(&self, path: &str) -> Result<()> {
        for m in &self.layer_metrics {
            Self::write_csv_row_atomic(path, LayerMetrics::csv_header(), &m.to_csv_row(), false)?;
        }
        Ok(())
    }
    
    /// Export end-to-end metrics to CSV file
    /// 
    /// - Uses global lock to prevent concurrent write interleaving
    /// - If the file does not exist or is empty, a header row is written first
    /// - Each row is written atomically with a single write_all operation
    pub fn export_e2e_metrics_csv(&self, path: &str) -> Result<()> {
        if let Some(ref e2e) = self.e2e_metrics {
            Self::write_csv_row_atomic(path, E2EMetrics::csv_header(), &e2e.to_csv_row(), false)?;
        }
        Ok(())
    }
    
    /// Fill metadata fields for a unified metric row
    fn fill_meta(row: &mut UnifiedMetrics, meta: Option<&RunMeta>) {
        if let Some(m) = meta {
            // Always overwrite if meta is available (even if field is "unknown")
            if row.suite_name.is_empty() || row.suite_name == "unknown" {
                row.suite_name = m.suite_name.clone();
            }
            if row.experiment_name.is_empty() || row.experiment_name == "unknown" {
                row.experiment_name = m.experiment_name.clone();
            }
            if row.model_name.is_empty() || row.model_name == "unknown" {
                row.model_name = m.model_name.clone();
            }
            if row.model_path.is_empty() {
                row.model_path = m.model_path.clone();
            }
            if row.kind.is_empty() || row.kind == "unknown" {
                row.kind = m.kind.clone();
            }
            if row.mode.is_empty() || row.mode == "unknown" {
                row.mode = m.mode.clone();
            }
            if row.scale_label.is_empty() {
                row.scale_label = m.scale.clone();
            }
            if row.run_tag.is_empty() {
                row.run_tag = m.run_tag.clone();
            }
            // Fill model_type from meta
            if row.model_type.is_empty() {
                row.model_type = m.model_type.clone();
            }
            // Fill seed from meta (overwrite default 0)
            if row.seed == 0 {
                row.seed = m.seed;
            }
            // Fill repeat_idx from meta
            if row.repeat_idx == 0 {
                row.repeat_idx = m.repeat_idx;
            }
        }
        
        // Fill with "unknown" if still empty
        if row.suite_name.is_empty() {
            row.suite_name = "unknown".to_string();
        }
        if row.experiment_name.is_empty() {
            row.experiment_name = "unknown".to_string();
        }
        if row.model_name.is_empty() {
            row.model_name = "unknown".to_string();
        }
        if row.kind.is_empty() {
            row.kind = "unknown".to_string();
        }
        if row.mode.is_empty() {
            row.mode = "unknown".to_string();
        }
    }
    
    /// Materialize unified rows from layer_metrics and e2e_metrics
    /// 
    /// This function ensures that even if unified_metrics is empty,
    /// we generate rows from existing layer_metrics and e2e_metrics.
    fn materialize_unified_rows(&self) -> Vec<UnifiedMetrics> {
        let mut rows = self.unified_metrics.clone();
        
        // If unified_metrics is empty or missing layer records, generate from layer_metrics
        if rows.is_empty() || rows.iter().filter(|r| r.granularity == "layer").count() == 0 {
            // Generate layer rows from layer_metrics
            for lm in &self.layer_metrics {
                let mut um = UnifiedMetrics::new(
                    lm.run_id.clone(),
                    lm.trial_id,
                    lm.mode.clone(),
                    "layer".to_string(),
                    lm.layer_idx as i32,
                    lm.layer_type.clone(),
                    "unknown".to_string(),
                );
                
                // Map layer metrics to unified metrics
                um.layer_master_compute_ms = lm.master_finalize_ms;
                um.layer_worker_compute_ms = lm.worker_compute_ms;
                um.layer_peak_mem_bytes = lm.master_memory_bytes.max(lm.worker_memory_bytes);
                um.network_bytes_B = lm.task_bytes;
                um.network_bytes_C = lm.result_bytes;
                um.network_ser_ms_B = lm.serialization_ms / 2.0; // Approximate split
                um.network_ser_ms_C = lm.serialization_ms / 2.0;
                um.proof_size_bytes = lm.proof_size_bytes;
                
                rows.push(um);
            }
            
            // Generate e2e row from e2e_metrics if available
            if let Some(e2e) = &self.e2e_metrics {
                let mut um = UnifiedMetrics::new(
                    e2e.run_id.clone(),
                    e2e.trial_id,
                    e2e.mode.clone(),
                    "e2e".to_string(),
                    -1,
                    "E2E".to_string(),
                    e2e.model_name.clone(),
                );
                
                um.e2e_master_compute_ms = e2e.total_master_finalize_ms;
                um.e2e_worker_compute_ms = e2e.total_worker_compute_ms;
                um.e2e_peak_mem_bytes = e2e.peak_master_memory_bytes.max(e2e.peak_worker_memory_bytes);
                um.network_bytes_B = e2e.total_task_bytes;
                um.network_bytes_C = e2e.total_result_bytes;
                um.network_ser_ms_B = e2e.total_serialization_ms / 2.0;
                um.network_ser_ms_C = e2e.total_serialization_ms / 2.0;
                um.proof_size_bytes = e2e.total_proof_size_bytes;
                um.verify_time_ms = e2e.verify_time_ms;
                um.num_workers = e2e.num_workers;
                
                rows.push(um);
            }
        }
        
        // Fill metadata for all rows
        let meta = self.run_meta.as_ref();
        for r in &mut rows {
            Self::fill_meta(r, meta);
        }
        
        // Stable sort: e2e first, then layers by index
        // Sort by: (suite_name, experiment_name, model_name, repeat_idx, granularity_priority, layer_idx)
        rows.sort_by(|a, b| {
            let granularity_priority = |g: &str| if g == "e2e" { 0 } else { 1 };
            
            (
                &a.suite_name,
                &a.experiment_name,
                &a.model_name,
                a.repeat_idx,
                granularity_priority(&a.granularity),
                a.layer_idx,
            ).cmp(&(
                &b.suite_name,
                &b.experiment_name,
                &b.model_name,
                b.repeat_idx,
                granularity_priority(&b.granularity),
                b.layer_idx,
            ))
        });
        
        rows
    }
    
    /// Export unified metrics to CSV file (Metrics V2: long table format)
    /// 
    /// This is the main export function for Metrics V2:
    /// - Single unified CSV table for both local and distributed modes
    /// - Long table format: one row per record (e2e or layer)
    /// - Network metrics only count B/C phases (not A)
    /// - Automatically generates rows from layer_metrics/e2e_metrics if unified_metrics is empty
    /// - Fills metadata fields and sorts rows deterministically
    /// - **CRITICAL**: Uses global lock to prevent concurrent write interleaving
    /// - Each row is written atomically with a single write_all operation
    /// - **Adds blank line after last row for experiment separation**
    /// 
    /// **A2: Timestamped paths**: Use `make_timestamped_metrics_path()` to generate unique paths per run.
    /// **Stage 1: Path injection**: Accept PathBuf for runner integration.
    pub fn export_unified_metrics_csv(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        let path_str = path.to_str()
            .ok_or_else(|| anyhow::anyhow!("Path contains invalid UTF-8: {}", path.display()))?;

        // Materialize rows from layer_metrics/e2e_metrics if needed
        let rows = self.materialize_unified_rows();
        
        // Write each row atomically with global lock protection
        // Add blank line after the last row for experiment separation
        let total_rows = rows.len();
        for (idx, m) in rows.iter().enumerate() {
            let is_last_row = idx == total_rows - 1;
            Self::write_csv_row_atomic(path_str, UnifiedMetrics::csv_header(), &m.to_csv_row(), is_last_row)?;
        }

        Ok(())
    }
    
    /// Add a unified metric (Metrics V2)
    pub fn add_unified_metric(&mut self, metric: UnifiedMetrics) {
        self.unified_metrics.push(metric);
    }
    
    /// Set verify time for e2e unified metric (Metrics V2)
    /// 
    /// Updates the verify_time_ms field for the most recent e2e unified metric.
    /// This should be called after proof verification is complete.
    pub fn set_verify_time(&mut self, verify_time_ms: f64) {
        // Find the most recent e2e unified metric and update verify_time_ms
        if let Some(e2e_metric) = self.unified_metrics.iter_mut()
            .rev()
            .find(|m| m.granularity == "e2e") {
            e2e_metric.verify_time_ms = verify_time_ms;
        }
    }
}

impl Default for MetricsCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// A2: Generate a timestamped metrics path to avoid overwriting previous runs
/// 
/// Creates a unique path per run using timestamp format: `%Y%m%d_%H%M%S`
/// (no colons, Windows-compatible).
/// 
/// # Example
/// 
/// ```
/// use std::path::PathBuf;
/// let path = make_timestamped_metrics_path("outputs");
/// // Returns: outputs/metrics_20240101_120000/metrics_unified.csv
/// ```
pub fn make_timestamped_metrics_path(base_dir: &str) -> PathBuf {
    use chrono::Local;
    
    // Format: YYYYmmdd_HHMMSS (no colons for Windows compatibility)
    let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
    
    // Create directory structure: base_dir/metrics_TIMESTAMP/metrics_unified.csv
    let mut path = PathBuf::from(base_dir);
    path.push(format!("metrics_{}", timestamp));
    path.push("metrics_unified.csv");
    
    path
}

// ============ Metrics V2: Unified Metrics Structure ============

/// Unified metrics structure for Metrics V2 (long table format)
/// 
/// This structure follows METRICS_SPEC_V2.md:
/// - Single unified CSV table for both local and distributed modes
/// - Long table format: one row per record (e2e or layer)
/// - Network metrics only count B/C phases (not A = StageProveTaskPayload)
/// - All legacy fields (roundtrip_ms, network_transmission_ms, etc.) are excluded
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnifiedMetrics {
    // ============ Column Order: Metadata First ============
    // IMPORTANT: Field order determines CSV column order via #[derive(Serialize)]
    
    /// Run tag from suite config
    pub run_tag: String,
    
    /// Suite name from suite config
    pub suite_name: String,
    
    /// Experiment name from suite config
    pub experiment_name: String,
    
    /// Experiment kind: "performance" | "equivalence" | "malicious"
    pub kind: String,
    
    /// Proving mode: "local" or "distributed"
    pub mode: String,
    
    /// Model name/identifier: "CNN", "MLP", etc.
    pub model_name: String,
    
    /// Model type: "MLP" | "CNN"
    pub model_type: String,
    
    /// Scale label: "4x", "16x", "base", etc.
    pub scale_label: String,
    
    /// Model path (optional, for reference)
    pub model_path: String,
    
    /// Number of workers used (only meaningful in distributed mode, 0 for local)
    pub num_workers: usize,
    
    /// Seed used for this run
    pub seed: u64,
    
    /// Repeat index (0-based, for repeat > 1)
    pub repeat_idx: usize,
    
    // ============ Run Identifiers ============
    
    /// Unique identifier for this proving run
    pub run_id: String,
    
    /// Trial identifier within the same run (for repeated experiments)
    pub trial_id: usize,
    
    // ============ Granularity & Layer Info ============
    
    /// Granularity: "e2e" or "layer"
    /// - "e2e": End-to-end metrics (layer_idx = -1, layer_type = "E2E")
    /// - "layer": Per-layer metrics (layer_idx = actual index, layer_type = actual type)
    pub granularity: String,
    
    /// Layer index (0-based, or -1 for e2e)
    pub layer_idx: i32,
    
    /// Layer type: actual layer type or "E2E" for e2e
    pub layer_type: String,
    
    // ============ Equivalence/Malicious Fields ============
    
    /// Equivalence check result (0 = fail, 1 = pass, -1 = not applicable)
    /// Only meaningful for kind="equivalence", e2e rows only
    pub equivalence_pass: i32,
    
    /// Malicious experiment flag (0 = not malicious, 1 = malicious experiment)
    /// Only meaningful for kind="malicious", e2e rows only
    pub malicious_expected: i32,
    
    /// Malicious detection result (0 = not detected, 1 = detected, -1 = not applicable)
    /// Only meaningful for kind="malicious", e2e rows only
    pub malicious_detected: i32,
    
    /// Worker ID where malicious behavior was detected (-1 if not detected or unknown)
    /// Only meaningful for kind="malicious", e2e rows only
    pub malicious_detected_worker_id: i64,
    
    /// Node ID where malicious behavior was detected (-1 if not detected or unknown)
    /// Only meaningful for kind="malicious", e2e rows only
    pub malicious_detected_node_id: i64,
    
    /// Error kind for malicious detection ("verify_failed", "worker_error", "proof_invalid", "timeout", etc.)
    /// Only meaningful for kind="malicious", e2e rows only
    pub malicious_error_kind: String,
    
    /// Error message for malicious detection (truncated to 200 chars)
    /// Only meaningful for kind="malicious", e2e rows only
    pub malicious_error_msg: String,
    
    /// Expected malicious behavior name (e.g., "CorruptContext", "CorruptClaim", "FakeProof", "RandomClaim")
    /// Only meaningful for kind="malicious", filled from TaskResult.malicious_behavior
    /// Empty string if no malicious behavior was applied or not applicable
    pub malicious_expected_behavior: String,
    
    /// Seed used for malicious behavior randomization
    /// Only meaningful for kind="malicious", filled from TaskResult.malicious_seed
    /// 0 if no malicious behavior was applied or not applicable
    pub malicious_seed: u64,
    
    // ============ Compute Metrics ============
    
    /// Master compute time (milliseconds) - e2e
    /// - e2e: Total master compute time (ZK init + per-layer finalize + proof finalize)
    /// - local mode: Only master_* fields are filled, worker_* = 0
    pub e2e_master_compute_ms: f64,
    
    /// Worker compute time (milliseconds) - e2e
    /// - e2e: Sum of all layer worker compute times
    /// - local mode: 0.0
    pub e2e_worker_compute_ms: f64,
    
    // ============ Memory Metrics ============
    
    /// Peak memory usage (bytes) - e2e
    /// - e2e: Maximum across all layers (master and worker)
    /// - local mode: Only master memory, worker = 0
    pub e2e_peak_mem_bytes: usize,
    
    // ============ Network Metrics (B/C only, not A) ============
    
    /// Network bytes for B phase (ExecuteProveTask)
    /// - Only counts B phase messages, not A (StageProveTaskPayload)
    /// - local mode: 0
    pub network_bytes_B: usize,
    
    /// Network bytes for C phase (ProveTaskResult)
    /// - Only counts C phase messages
    /// - local mode: 0
    pub network_bytes_C: usize,
    
    /// Network serialization time for B phase (milliseconds)
    /// - Master side serialization time for ExecuteProveTask
    /// - local mode: 0.0
    pub network_ser_ms_B: f64,
    
    /// Network serialization time for C phase (milliseconds)
    /// - Worker side serialization time for ProveTaskResult
    /// - local mode: 0.0
    pub network_ser_ms_C: f64,
    
    /// Master compute time (milliseconds) - per-layer
    /// - layer: Per-layer master finalize time
    /// - local mode: Only master_* fields are filled, worker_* = 0
    pub layer_master_compute_ms: f64,
    
    /// Worker compute time (milliseconds) - per-layer
    /// - layer: Per-layer worker compute time
    /// - local mode: 0.0
    pub layer_worker_compute_ms: f64,
    
    /// Peak memory usage (bytes) - per-layer
    /// - layer: Per-layer peak memory (master and worker max)
    /// - local mode: Only master memory, worker = 0
    pub layer_peak_mem_bytes: usize,
    
    // ============ Proof & Verify Metrics ============
    
    /// Proof size (bytes)
    /// - e2e: Total proof size
    /// - layer: Per-layer proof contribution size
    pub proof_size_bytes: usize,
    
    /// Verify time (milliseconds)
    /// - e2e: Total verification time
    /// - layer: N/A (verification is e2e only)
    pub verify_time_ms: f64,
}

impl UnifiedMetrics {
    /// Create a new UnifiedMetrics instance
    pub fn new(
        run_id: String,
        trial_id: usize,
        mode: String,
        granularity: String,
        layer_idx: i32,
        layer_type: String,
        model_name: String,
    ) -> Self {
        Self {
            run_id,
            trial_id,
            mode,
            granularity,
            layer_idx,
            layer_type,
            model_name,
            num_workers: 0,
            e2e_master_compute_ms: 0.0,
            layer_master_compute_ms: 0.0,
            e2e_worker_compute_ms: 0.0,
            layer_worker_compute_ms: 0.0,
            e2e_peak_mem_bytes: 0,
            layer_peak_mem_bytes: 0,
            network_bytes_B: 0,
            network_bytes_C: 0,
            network_ser_ms_B: 0.0,
            network_ser_ms_C: 0.0,
            proof_size_bytes: 0,
            verify_time_ms: 0.0,
            // Metadata fields (defaults, should be set via set_metadata)
            suite_name: String::new(),
            experiment_name: String::new(),
            kind: String::new(),
            model_type: String::new(),
            scale_label: String::new(),
            run_tag: String::new(),
            seed: 0,
            repeat_idx: 0,
            model_path: String::new(),
            equivalence_pass: -1,
            malicious_expected: 0,
            malicious_detected: -1,
            malicious_detected_worker_id: -1,
            malicious_detected_node_id: -1,
            malicious_error_kind: String::new(),
            malicious_error_msg: String::new(),
            malicious_expected_behavior: String::new(),
            malicious_seed: 0,
        }
    }
    
    /// Set metadata fields (Stage 1)
    pub fn set_metadata(
        &mut self,
        suite_name: String,
        experiment_name: String,
        kind: String,
        model_type: String,
        scale_label: String,
        run_tag: String,
        seed: u64,
        repeat_idx: usize,
    ) {
        self.suite_name = suite_name;
        self.experiment_name = experiment_name;
        self.kind = kind;
        self.model_type = model_type;
        self.scale_label = scale_label;
        self.run_tag = run_tag;
        self.seed = seed;
        self.repeat_idx = repeat_idx;
    }
    
    /// Get CSV header row for unified metrics
    pub fn csv_header() -> &'static str {
        "run_tag,suite_name,experiment_name,kind,mode,model_name,model_type,scale_label,model_path,\
num_workers,seed,repeat_idx,run_id,trial_id,granularity,layer_idx,layer_type,\
equivalence_pass,malicious_expected,malicious_detected,malicious_detected_worker_id,malicious_detected_node_id,malicious_error_kind,malicious_error_msg,\
malicious_expected_behavior,malicious_seed,\
e2e_master_compute_ms,e2e_worker_compute_ms,e2e_peak_mem_bytes,\
network_bytes_B,network_bytes_C,network_ser_ms_B,network_ser_ms_C,\
layer_master_compute_ms,layer_worker_compute_ms,layer_peak_mem_bytes,\
proof_size_bytes,verify_time_ms"
    }
    
    /// Convert to CSV row
    pub fn to_csv_row(&self) -> String {
        // Escape CSV fields (replace commas and newlines)
        let escape_csv = |s: &str| -> String {
            if s.contains(',') || s.contains('\n') || s.contains('"') {
                format!("\"{}\"", s.replace("\"", "\"\""))
            } else {
                s.to_string()
            }
        };
        
        format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{},{:.3}",
            escape_csv(&self.run_tag),
            escape_csv(&self.suite_name),
            escape_csv(&self.experiment_name),
            escape_csv(&self.kind),
            self.mode,
            escape_csv(&self.model_name),
            escape_csv(&self.model_type),
            escape_csv(&self.scale_label),
            escape_csv(&self.model_path),
            self.num_workers,
            self.seed,
            self.repeat_idx,
            self.run_id,
            self.trial_id,
            self.granularity,
            self.layer_idx,
            escape_csv(&self.layer_type),
            self.equivalence_pass,
            self.malicious_expected,
            self.malicious_detected,
            self.malicious_detected_worker_id,
            self.malicious_detected_node_id,
            escape_csv(&self.malicious_error_kind),
            escape_csv(&self.malicious_error_msg),
            escape_csv(&self.malicious_expected_behavior),
            self.malicious_seed,
            self.e2e_master_compute_ms,
            self.e2e_worker_compute_ms,
            self.e2e_peak_mem_bytes,
            self.network_bytes_B,
            self.network_bytes_C,
            self.network_ser_ms_B,
            self.network_ser_ms_C,
            self.layer_master_compute_ms,
            self.layer_worker_compute_ms,
            self.layer_peak_mem_bytes,
            self.proof_size_bytes,
            self.verify_time_ms,
        )
    }
}

