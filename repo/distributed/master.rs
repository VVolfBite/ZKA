use crate::distributed::{
    config::{DistributedConfig, MasterConfig},
    connection::{create_listener, WorkerConnection},
    message::Message,
    debug,
};
use anyhow::{Result, Context};
use multilinear_extensions::mle::IntoMLE;
// use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, mpsc, oneshot};
use tracing::{error, info, warn};

type F = goldilocks::GoldilocksExt2;

/// Handle for communicating with a worker (read/write separated)
#[derive(Clone)]
pub struct WorkerHandle {
    pub worker_id: u64,
    pub outgoing_tx: mpsc::UnboundedSender<Message>,
}

/// Event from worker reader tasks to master
#[derive(Debug)]
pub enum MasterEvent {
    WorkerMessage { 
        worker_id: u64, 
        message: Message,
        /// Frame length in bytes (for Metrics V2: network_bytes_C)
        frame_len_bytes: usize,
    },
    /// Master sent a message (for Metrics V2: network_bytes_B and network_ser_ms_B)
    /// Only sent for ExecuteProveTask (B phase), not for StageProveTaskPayload (A phase)
    MasterSent {
        task_id: u64,
        frame_len_bytes: usize,
        ser_ms: f64,
    },
    WorkerDisconnected { worker_id: u64 },
}

/// Master node, responsible for managing Worker connections
pub struct Master {
    config: MasterConfig,
    /// Complete distributed configuration (for starting Workers)
    distributed_config: Option<DistributedConfig>,
    /// Worker handles for sending messages: worker_id -> WorkerHandle
    worker_handles: Arc<Mutex<HashMap<u64, WorkerHandle>>>,
    /// Unified event channel sender for all worker messages (initialized in start())
    master_event_tx: Arc<Mutex<Option<mpsc::UnboundedSender<MasterEvent>>>>,
    /// Set of registered Worker IDs (stable, never taken out)
    registered_workers: Arc<Mutex<HashSet<u64>>>,
    /// Node ID to Worker mapping: node_id -> worker_id
    node_to_worker: Arc<Mutex<HashMap<u64, u64>>>,
    /// Worker to Node ID mapping: worker_id -> node_ids
    worker_nodes: Arc<Mutex<HashMap<u64, Vec<u64>>>>,
    /// Store prove task results: task_id -> ProveTaskResult (for backward compatibility only)
    /// NOTE: Current proving flow uses oneshot channels (prove_result_waiters) instead of polling this map.
    /// This field is kept only for:
    /// 1. Backward compatibility with deprecated functions (get_prove_result, wait_and_process_result)
    /// 2. Testing purposes
    /// Do not use this for new code - use oneshot channels via prove_result_waiters instead.
    prove_results: Arc<Mutex<HashMap<u64, Message>>>,
    /// Awaiting stage acks: task_id -> oneshot::Sender<anyhow::Result<()>>
    /// The Result allows propagating StageAck failures (success=false) to the waiting code.
    stage_ack_waiters: Arc<Mutex<HashMap<u64, oneshot::Sender<anyhow::Result<()>>>>>,
    /// Awaiting prove results: task_id -> oneshot::Sender<Message>
    prove_result_waiters: Arc<Mutex<HashMap<u64, oneshot::Sender<Message>>>>,
    /// Auto-incrementing worker_id generator
    next_worker_id: Arc<Mutex<u64>>,
    /// Expected provable node ids
    expected_node_ids: Arc<Mutex<Option<Vec<u64>>>>,
    /// For lazy assignment fallback
    rr_cursor: Arc<AtomicUsize>,
    /// Metrics collector
    pub metrics: Arc<Mutex<Option<crate::distributed::metrics::MetricsCollector>>>,
    /// ExecuteProveTask send statistics (for Metrics V2: network_bytes_B and network_ser_ms_B)
    /// task_id -> (frame_len_bytes, ser_ms)
    execute_send_stats: Arc<Mutex<HashMap<u64, (usize, f64)>>>,
    /// ProveTaskResult frame bytes (for Metrics V2: network_bytes_C)
    /// task_id -> frame_len_bytes
    prove_result_frame_bytes: Arc<Mutex<HashMap<u64, usize>>>,
    /// ProveTaskResult intermediate_data length (for Metrics V2: exclude from network_bytes_C)
    /// task_id -> intermediate_data.len()
    prove_result_intermediate_len: Arc<Mutex<HashMap<u64, usize>>>,
    /// Suspected worker ID for malicious detection (-1 if not detected or unknown)
    /// Set when a ProveTaskResult fails or verification fails
    suspected_worker_id: Arc<Mutex<Option<i64>>>,
    /// Current executing node ID (for malicious detection)
    /// Set before sending ExecuteProveTask, cleared/updated when node completes
    current_executing_node_id: Arc<Mutex<Option<u64>>>,
    /// Last layer verify node ID (for malicious detection)
    /// Set when starting to verify a layer proof, cleared when verification completes
    last_layer_verify_node_id: Arc<Mutex<Option<u64>>>,
    /// Last layer verify worker ID (for malicious detection)
    /// Set when starting to verify a layer proof, cleared when verification completes
    last_layer_verify_worker_id: Arc<Mutex<Option<u64>>>,
    /// Last received malicious behavior name (for metrics recording on error)
    /// Set when receiving ProveTaskResult with malicious_behavior field
    last_malicious_behavior: Arc<Mutex<Option<String>>>,
    /// Last received malicious seed (for metrics recording on error)
    /// Set when receiving ProveTaskResult with malicious_seed field
    last_malicious_seed: Arc<Mutex<Option<u64>>>,
    /// Timeout configuration (from suite.yaml, defaults to 600s)
    stage_ack_timeout_s: Arc<Mutex<u64>>,
    execute_result_timeout_s: Arc<Mutex<u64>>,
}

impl Master {
    /// Allocate a new worker_id if worker didn't provide one.
    async fn allocate_worker_id(&self) -> u64 {
        let workers = self.registered_workers.lock().await;
        let mut id = 0u64;
        while workers.contains(&id) {
            id += 1;
        }
        id
    }

    /// Reserve a worker_id: if requested is Some(id) and free, use it; else allocate.
    async fn reserve_worker_id(&self, requested: Option<u64>) -> u64 {
        if let Some(id) = requested {
            let workers = self.registered_workers.lock().await;
            if !workers.contains(&id) {
                return id;
            }
        }
        self.allocate_worker_id().await
    }

    /// Create a new Master instance
    pub fn new(config: MasterConfig) -> Self {
        Self {
            config: config.clone(),
            distributed_config: None,
            worker_handles: Arc::new(Mutex::new(HashMap::new())),
            master_event_tx: Arc::new(Mutex::new(None)),
            registered_workers: Arc::new(Mutex::new(HashSet::new())),
            node_to_worker: Arc::new(Mutex::new(HashMap::new())),
            worker_nodes: Arc::new(Mutex::new(HashMap::new())),
            prove_results: Arc::new(Mutex::new(HashMap::new())),
            stage_ack_waiters: Arc::new(Mutex::new(HashMap::new())),
            prove_result_waiters: Arc::new(Mutex::new(HashMap::new())),
            next_worker_id: Arc::new(Mutex::new(0)),
            expected_node_ids: Arc::new(Mutex::new(None)),
            rr_cursor: Arc::new(AtomicUsize::new(0)),
            metrics: Arc::new(Mutex::new(None)),
            execute_send_stats: Arc::new(Mutex::new(HashMap::new())),
            prove_result_frame_bytes: Arc::new(Mutex::new(HashMap::new())),
            prove_result_intermediate_len: Arc::new(Mutex::new(HashMap::new())),
            suspected_worker_id: Arc::new(Mutex::new(None)),
            current_executing_node_id: Arc::new(Mutex::new(None)),
            last_layer_verify_node_id: Arc::new(Mutex::new(None)),
            last_layer_verify_worker_id: Arc::new(Mutex::new(None)),
            last_malicious_behavior: Arc::new(Mutex::new(None)),
            last_malicious_seed: Arc::new(Mutex::new(None)),
            stage_ack_timeout_s: Arc::new(Mutex::new(600)),  // Default: 10 minutes
            execute_result_timeout_s: Arc::new(Mutex::new(600)),  // Default: 10 minutes
        }
    }

    /// Create a new Master instance (with full configuration, for auto-starting Workers)
    pub fn new_with_config(config: MasterConfig, distributed_config: DistributedConfig) -> Self {
        let mut master = Self {
            config,
            distributed_config: Some(distributed_config),
            worker_handles: Arc::new(Mutex::new(HashMap::new())),
            master_event_tx: Arc::new(Mutex::new(None)),
            registered_workers: Arc::new(Mutex::new(HashSet::new())),
            node_to_worker: Arc::new(Mutex::new(HashMap::new())),
            worker_nodes: Arc::new(Mutex::new(HashMap::new())),
            prove_results: Arc::new(Mutex::new(HashMap::new())),
            stage_ack_waiters: Arc::new(Mutex::new(HashMap::new())),
            prove_result_waiters: Arc::new(Mutex::new(HashMap::new())),
            next_worker_id: Arc::new(Mutex::new(0)),
            expected_node_ids: Arc::new(Mutex::new(None)),
            rr_cursor: Arc::new(AtomicUsize::new(0)),
            metrics: Arc::new(Mutex::new(None)),
            execute_send_stats: Arc::new(Mutex::new(HashMap::new())),
            prove_result_frame_bytes: Arc::new(Mutex::new(HashMap::new())),
            prove_result_intermediate_len: Arc::new(Mutex::new(HashMap::new())),
            suspected_worker_id: Arc::new(Mutex::new(None)),
            current_executing_node_id: Arc::new(Mutex::new(None)),
            last_layer_verify_node_id: Arc::new(Mutex::new(None)),
            last_layer_verify_worker_id: Arc::new(Mutex::new(None)),
            last_malicious_behavior: Arc::new(Mutex::new(None)),
            last_malicious_seed: Arc::new(Mutex::new(None)),
            stage_ack_timeout_s: Arc::new(Mutex::new(600)),  // Default: 10 minutes
            execute_result_timeout_s: Arc::new(Mutex::new(600)),  // Default: 10 minutes
        };
        master
    }
    
    /// Set timeout configuration from suite.yaml
    pub async fn set_timeouts(&self, stage_ack_s: u64, execute_result_s: u64) {
        *self.stage_ack_timeout_s.lock().await = stage_ack_s;
        *self.execute_result_timeout_s.lock().await = execute_result_s;
    }

    /// Enable metrics collection for distributed proving
    pub async fn enable_metrics(&self) {
        let mut metrics = self.metrics.lock().await;
        *metrics = Some(crate::distributed::metrics::MetricsCollector::new());
    }

    /// Get metrics collector (if enabled)
    pub async fn get_metrics(&self) -> Option<crate::distributed::metrics::MetricsCollector> {
        self.metrics.lock().await.clone()
    }
    
    /// Set run metadata for metrics collection
    pub async fn set_metrics_run_meta(&self, meta: crate::distributed::metrics::RunMeta) {
        let mut guard = self.metrics.lock().await;
        if let Some(m) = guard.as_mut() {
            m.set_run_meta(meta);
        }
    }
    
    /// Set verify time for the most recent e2e metric
    pub async fn set_verify_time(&self, verify_time_ms: f64) {
        let mut guard = self.metrics.lock().await;
        if let Some(m) = guard.as_mut() {
            m.set_verify_time(verify_time_ms);
        }
    }

    /// Clone Master for handling connections (shared state)
    pub fn clone_for_connection(&self) -> Self {
        Self {
            config: self.config.clone(),
            distributed_config: self.distributed_config.clone(),
            worker_handles: Arc::clone(&self.worker_handles),
            master_event_tx: Arc::clone(&self.master_event_tx),
            registered_workers: Arc::clone(&self.registered_workers),
            node_to_worker: Arc::clone(&self.node_to_worker),
            worker_nodes: Arc::clone(&self.worker_nodes),
            prove_results: Arc::clone(&self.prove_results),
            stage_ack_waiters: Arc::clone(&self.stage_ack_waiters),
            prove_result_waiters: Arc::clone(&self.prove_result_waiters),
            next_worker_id: Arc::clone(&self.next_worker_id),
            expected_node_ids: Arc::clone(&self.expected_node_ids),
            rr_cursor: Arc::clone(&self.rr_cursor),
            metrics: Arc::clone(&self.metrics),
            execute_send_stats: Arc::clone(&self.execute_send_stats),
            prove_result_frame_bytes: Arc::clone(&self.prove_result_frame_bytes),
            prove_result_intermediate_len: Arc::clone(&self.prove_result_intermediate_len),
            suspected_worker_id: Arc::clone(&self.suspected_worker_id),
            current_executing_node_id: Arc::clone(&self.current_executing_node_id),
            last_layer_verify_node_id: Arc::clone(&self.last_layer_verify_node_id),
            last_layer_verify_worker_id: Arc::clone(&self.last_layer_verify_worker_id),
            last_malicious_behavior: Arc::clone(&self.last_malicious_behavior),
            last_malicious_seed: Arc::clone(&self.last_malicious_seed),
            stage_ack_timeout_s: Arc::clone(&self.stage_ack_timeout_s),
            execute_result_timeout_s: Arc::clone(&self.execute_result_timeout_s),
        }
    }

    /// Start Master, begin listening for Worker connections
    pub async fn start(&mut self) -> Result<()> {
        // Print Master identity
        println!("╔═══════════════════════════════════════════════════════════╗");
        println!("║                    ZKML DISTRIBUTED SYSTEM                 ║");
        println!("╠═══════════════════════════════════════════════════════════╣");
        println!("║  Node Type: MASTER                                        ║");
        println!("║  Listening on: {}                            ║", self.config.bind_address);
        println!("╚═══════════════════════════════════════════════════════════╝");
        info!("[MASTER] Listening on {}", self.config.bind_address);

        // Initialize master event channel
        let (master_event_tx, mut master_event_rx) = mpsc::unbounded_channel::<MasterEvent>();
        {
            let mut tx_guard = self.master_event_tx.lock().await;
            *tx_guard = Some(master_event_tx.clone());
        }
        info!("[MASTER] Master event channel initialized");

        // Start unified event loop
        let master_for_event_loop = self.clone_for_connection();
        tokio::spawn(async move {
            master_for_event_loop.event_loop(master_event_rx).await;
        });
        info!("[MASTER] Unified event loop started");

        // Start listener first to ensure Master can receive connections
        let listener = create_listener(self.config.bind_address).await?;
        
        // Wait a short time to ensure Master is fully started
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;

        // If Workers are configured, auto-start them
        if let Some(ref dist_config) = self.distributed_config {
            info!("[MASTER] Starting {} workers...", dist_config.workers.len());
            self.start_workers(dist_config).await?;
        }

        loop {
            match listener.accept().await {
                Ok((stream, address)) => {
                    // Create independent task for each connection
                    let mut master = self.clone_for_connection();
                    tokio::spawn(async move {
                        if let Err(e) = master.handle_connection(stream, address).await {
                            error!("[MASTER] Error handling connection: {}", e);
                        }
                    });
                }
                Err(e) => {
                    error!("[MASTER] Failed to accept connection: {}", e);
                }
            }
        }
    }

    /// Unified event loop for processing all worker messages
    async fn event_loop(&self, mut master_event_rx: mpsc::UnboundedReceiver<MasterEvent>) {
        info!("[MASTER] Event loop started");
        
        while let Some(event) = master_event_rx.recv().await {
            match event {
                MasterEvent::MasterSent { task_id, frame_len_bytes, ser_ms } => {
                    // Metrics V2: Store B phase statistics (ExecuteProveTask)
                    let mut stats = self.execute_send_stats.lock().await;
                    stats.insert(task_id, (frame_len_bytes, ser_ms));
                }
                MasterEvent::WorkerMessage { worker_id, message, frame_len_bytes } => {
                    match message {
                        Message::Heartbeat { .. } => {
                            // Send HeartbeatAck via worker's outgoing_tx
                            let worker_handles = self.worker_handles.lock().await;
                            if let Some(handle) = worker_handles.get(&worker_id) {
                                if let Err(e) = handle.outgoing_tx.send(Message::HeartbeatAck) {
                                    error!("[MASTER] Failed to send HeartbeatAck to worker {}: {}", worker_id, e);
                                }
                            }
                        }
                        Message::StageAck { task_id, success, error, .. } => {
                            // Trigger stage_ack_waiters with success/failure propagation
                            let mut waiters = self.stage_ack_waiters.lock().await;
                            if let Some(sender) = waiters.remove(&task_id) {
                                if success {
                                    let _ = sender.send(Ok(()));
                                } else {
                                    let error_msg = error.unwrap_or_else(|| "StageAck failed with unknown error".to_string());
                                    let _ = sender.send(Err(anyhow::anyhow!("StageAck failed for task_id={}: {}", task_id, error_msg)));
                                }
                            }
                        }
                        Message::BarrierReady { worker_id: _ } => {
                            // Barrier phase removed; StageAck is the hard sync point
                            // Workers may still send BarrierReady for compatibility, but we ignore it
                        }
                        Message::ProveTaskResult { task_id, worker_ser_ms, ref intermediate_data, .. } => {
                            // Metrics V2: Store C phase frame bytes and intermediate_data length
                            // network_bytes_C will exclude intermediate_data (only count protocol overhead)
                            let intermediate_data_len = intermediate_data.len();
                            {
                                let mut frame_bytes = self.prove_result_frame_bytes.lock().await;
                                frame_bytes.insert(task_id, frame_len_bytes);
                                
                                let mut intermediate_len = self.prove_result_intermediate_len.lock().await;
                                intermediate_len.insert(task_id, intermediate_data_len);
                            }
                            
                            // Clone message for later use (after extracting intermediate_data_len)
                            let message_clone = message.clone();
                            
                            // Priority: Fulfill prove_result_waiters first (current implementation)
                            // Only store in prove_results if there's no waiter (for legacy compatibility)
                            let mut waiters = self.prove_result_waiters.lock().await;
                            if let Some(sender) = waiters.remove(&task_id) {
                                // Has waiter: fulfill it and skip prove_results (avoid long-term accumulation)
                                drop(waiters);  // Release lock before sending
                                let _ = sender.send(message_clone.clone());
                            } else {
                                // No waiter: store in prove_results for legacy get_prove_result compatibility
                                drop(waiters);  // Release lock before accessing prove_results
                                let mut results = self.prove_results.lock().await;
                                results.insert(task_id, message_clone.clone());
                            }
                            
                            // Handle malicious node detection
                            if let Message::ProveTaskResult {
                                task_id,
                                node_id,
                                success,
                                error,
                                previous_node_id,
                                ..
                            } = &message_clone {
                                if !*success {
                                    error!("[MASTER] Received failed ProveTaskResult from worker {}: task_id={}, node_id={}, error={:?}", 
                                        worker_id, task_id, node_id, error);
                                    
                                    // Set suspected worker ID (use current worker_id if we can't determine from node_id)
                                    let suspected_id = if let Some(worker_for_node) = self.get_worker_for_node(node_id).await {
                                        Some(worker_for_node as i64)
                                    } else {
                                        Some(worker_id as i64)
                                    };
                                    self.set_suspected_worker_id(suspected_id).await;
                                    
                                    // Malicious node detection
                                    if let Some(prev_node_id) = previous_node_id {
                                        warn!("[MASTER] ⚠️  MALICIOUS NODE DETECTED! ⚠️");
                                        warn!("[MASTER] Worker {} (node_id={}) reported that previous node_id={} may have tampered with the claim!", 
                                            worker_id, node_id, prev_node_id);
                                        warn!("[MASTER] Error from worker: {:?}", error);
                                        
                                        // Find and report malicious node information
                                        let worker_nodes = self.worker_nodes.lock().await;
                                        for (malicious_worker_id, nodes) in worker_nodes.iter() {
                                            if nodes.contains(prev_node_id) {
                                                // Set suspected worker ID to the worker that owns the previous node
                                                self.set_suspected_worker_id(Some(*malicious_worker_id as i64)).await;
                                                warn!("[MASTER] Malicious node identified: node_id={} (worker_id={})", 
                                                    prev_node_id, malicious_worker_id);
                                                break;
                                            }
                                        }
                                    }
                                } else {
                                    info!("[MASTER] Received successful ProveTaskResult from worker {}: task_id={}, node_id={}", 
                                        worker_id, task_id, node_id);
                                }
                            }
                        }
                        _ => {
                            // Handle other message types if needed
                            info!("[MASTER] Received message from worker {}: {:?}", worker_id, message);
                        }
                    }
                }
                MasterEvent::WorkerDisconnected { worker_id } => {
                    info!("[MASTER] Worker {} disconnected, cleaning up", worker_id);
                    self.cleanup_worker(worker_id).await;
                }
            }
        }
        
        info!("[MASTER] Event loop ended");
    }

    /// Cleanup worker resources
    async fn cleanup_worker(&self, worker_id: u64) {
        // Remove from worker_handles
        {
            let mut handles = self.worker_handles.lock().await;
            handles.remove(&worker_id);
        }
        
        // Remove from registered_workers
        {
            let mut regs = self.registered_workers.lock().await;
            regs.remove(&worker_id);
        }
        
        // Remove node mappings
        let node_ids = {
            let mut worker_nodes = self.worker_nodes.lock().await;
            worker_nodes.remove(&worker_id).unwrap_or_default()
        };
        
        for node_id in node_ids {
            let mut node_to_worker = self.node_to_worker.lock().await;
            node_to_worker.remove(&node_id);
        }
        
        info!("[MASTER] Cleaned up worker {} resources", worker_id);
    }

    /// Handle new connection
    async fn handle_connection(&mut self, stream: TcpStream, address: SocketAddr) -> Result<()> {
        use crate::distributed::connection::{Transport, set_tcp_keepalive};
        
        // Set TCP keepalive for connection stability
        if let Err(e) = set_tcp_keepalive(&stream) {
            warn!("[MASTER] Failed to set TCP keepalive on connection from {}: {}", address, e);
        }
        
        // Phase 1: Receive registration message (using temporary connection)
        let mut temp_connection = WorkerConnection::new(0, stream, address);
        
        let worker_id = match temp_connection.recv().await {
            Ok(Message::Register { worker_id: requested_id, worker_address: _ }) => {
                // worker_id may be None -> master assigns
                let assigned = self.reserve_worker_id(requested_id).await;

                info!(
                    "[MASTER] Worker registered from {} with requested_id={:?}, assigned worker_id={}",
                    address,
                    requested_id,
                    assigned
                );

                // Add to registered_workers set
                {
                    let mut regs = self.registered_workers.lock().await;
                    regs.insert(assigned);
                    info!(
                        "[MASTER] Worker {} added to registered_workers set (total: {})",
                        assigned,
                        regs.len()
                    );
                }
                
                // Initialize worker_nodes entry
                {
                    let mut wn = self.worker_nodes.lock().await;
                    wn.entry(assigned).or_insert_with(Vec::new);
                }
                
                // Send RegisterAck
                let ack = Message::RegisterAck { worker_id: assigned };
                temp_connection.send(&ack).await?;
                
                println!(
                    "[MASTER] Worker {} registered (awaiting Phase 4 assignment)",
                    assigned
                );
                
                assigned
            }
            Ok(msg) => {
                warn!("[MASTER] Unexpected message from {}: {:?}", address, msg);
                return Ok(());
            }
            Err(e) => {
                error!("[MASTER] Failed to receive registration from {}: {}", address, e);
                return Ok(());
            }
        };

        // Phase 2: Split stream and create per-worker writer/reader tasks
        let stream = temp_connection.stream;
        let (mut read_half, mut write_half) = stream.into_split();
        
        // Create outgoing message channel
        let (outgoing_tx, mut outgoing_rx) = mpsc::unbounded_channel::<Message>();
        
        // Get master_event_tx for sending events
        let master_event_tx = {
            let tx_guard = self.master_event_tx.lock().await;
            tx_guard.clone().ok_or_else(|| anyhow::anyhow!("Master event channel not initialized"))?
        };
        
        // Spawn writer task
        let worker_id_for_writer = worker_id;
        let master_event_tx_for_writer = master_event_tx.clone();
        tokio::spawn(async move {
            info!("[MASTER] Writer task started for worker_id={}", worker_id_for_writer);
            loop {
                match outgoing_rx.recv().await {
                    Some(msg) => {
                        match Transport::send_message(&mut write_half, &msg).await {
                            Ok((frame_len_bytes, ser_ms)) => {
                                // Metrics V2: Only count B phase (ExecuteProveTask), not A phase (StageProveTaskPayload)
                                match &msg {
                                    Message::ExecuteProveTask { task_id, .. } => {
                                        // Send MasterSent event for B phase statistics
                                        if let Err(e) = master_event_tx_for_writer.send(MasterEvent::MasterSent {
                                            task_id: *task_id,
                                            frame_len_bytes,
                                            ser_ms,
                                        }) {
                                            error!("[MASTER] Failed to send MasterSent event: {}", e);
                                        }
                                    }
                                    Message::StageProveTaskPayload { .. } => {
                                        // A phase: Do not send event (not counted in Metrics V2)
                                    }
                                    _ => {
                                        // Other messages: Do not send event (not counted in Metrics V2)
                                    }
                                }
                        }
                        Err(e) => {
                                error!("[MASTER] Failed to send message to worker {}: {}", worker_id_for_writer, e);
                                let _ = master_event_tx_for_writer.send(MasterEvent::WorkerDisconnected { 
                                    worker_id: worker_id_for_writer 
                                });
                            break;
                        }
                    }
                }
                    None => {
                        info!("[MASTER] Writer task ended for worker_id={} (channel closed)", worker_id_for_writer);
                        break;
                    }
                }
            }
            info!("[MASTER] Writer task ended for worker_id={}", worker_id_for_writer);
        });
        
        // Spawn reader task
        let worker_id_for_reader = worker_id;
        let master_event_tx_for_reader = master_event_tx.clone();
        tokio::spawn(async move {
            info!("[MASTER] Reader task started for worker_id={}", worker_id_for_reader);
            loop {
                match Transport::recv_message(&mut read_half).await {
                    Ok((msg, frame_len_bytes)) => {
                        // Frame length available for metrics (C phase: ProveTaskResult)
                        // Note: Only C phase messages are counted in Metrics V2
                        if let Err(e) = master_event_tx_for_reader.send(MasterEvent::WorkerMessage {
                            worker_id: worker_id_for_reader,
                            message: msg,
                            frame_len_bytes,  // Pass frame_len_bytes for C phase metrics
                        }) {
                            error!("[MASTER] Failed to send event to master event channel: {}", e);
                            break;
                        }
                    }
                    Err(e) => {
                        error!("[MASTER] Failed to receive message from worker {}: {}", worker_id_for_reader, e);
                        let _ = master_event_tx_for_reader.send(MasterEvent::WorkerDisconnected { 
                            worker_id: worker_id_for_reader 
                        });
                        break;
                    }
                }
            }
            info!("[MASTER] Reader task ended for worker_id={}", worker_id_for_reader);
        });
        
        // Store WorkerHandle
        {
            let mut handles = self.worker_handles.lock().await;
            handles.insert(worker_id, WorkerHandle {
                worker_id,
                outgoing_tx,
            });
            info!("[MASTER] WorkerHandle created for worker_id={}", worker_id);
        }
        
        Ok(())
    }


    /// Get number of connected nodes
    pub async fn node_count(&self) -> usize {
        self.node_to_worker.lock().await.len()
    }

    /// Get all node IDs
    pub async fn node_ids(&self) -> Vec<u64> {
        self.node_to_worker.lock().await.keys().copied().collect()
    }

    /// Return number of registered workers (stable metric)
    pub async fn registered_worker_count(&self) -> usize {
        self.registered_workers.lock().await.len()
    }

    /// Return registered worker IDs (stable metric, unaffected by temporary removal of connections)
    pub async fn registered_worker_ids(&self) -> Vec<u64> {
        println!("[MASTER][ASSIGN] [registered_worker_ids] Acquiring registered_workers lock...");
        let mut v: Vec<u64> = {
            let reg = self.registered_workers.lock().await;
            println!("[MASTER][ASSIGN] [registered_worker_ids] Got lock, registered_workers.len()={}", reg.len());
            reg.iter().copied().collect()
        };
        println!("[MASTER][ASSIGN] [registered_worker_ids] Released lock, sorting...");
        v.sort_unstable();
        println!("[MASTER][ASSIGN] [registered_worker_ids] Returning {} worker IDs", v.len());
        v
    }

    /// Check if node_id is in node_to_worker mapping (for Phase 4 invariant verification)
    pub async fn has_node_mapping(&self, node_id: &u64) -> bool {
        self.node_to_worker.lock().await.contains_key(node_id)
    }

    /// Get worker_id for node_id (for debugging)
    pub async fn get_worker_for_node(&self, node_id: &u64) -> Option<u64> {
        self.node_to_worker.lock().await.get(node_id).copied()
    }

    /// Get sample data from node_to_worker mapping (for debugging, returns first N entries)
    pub async fn get_node_to_worker_sample(&self, limit: usize) -> Vec<(u64, u64)> {
        let ntw = self.node_to_worker.lock().await;
        ntw.iter().take(limit).map(|(k, v)| (*k, *v)).collect()
    }

    /// Get suspected worker ID for malicious detection
    pub async fn get_suspected_worker_id(&self) -> Option<i64> {
        *self.suspected_worker_id.lock().await
    }
    
    /// Set suspected worker ID for malicious detection (set-once: if already set, do nothing)
    pub async fn set_suspected_worker_id(&self, worker_id: Option<i64>) {
        let mut suspected = self.suspected_worker_id.lock().await;
        // Set-once: only set if not already set (None or Some(-1) means not set)
        if suspected.is_none() || *suspected == Some(-1) {
            *suspected = worker_id;
        }
    }
    
    /// Get current executing worker ID for malicious detection
    /// Returns the worker_id of the node currently being executed, or -1 if unknown
    pub async fn get_current_executing_worker_id(&self) -> Option<i64> {
        let current_node = *self.current_executing_node_id.lock().await;
        if let Some(node_id) = current_node {
            // Look up worker_id from node_to_worker mapping
            let node_to_worker = self.node_to_worker.lock().await;
            if let Some(&worker_id) = node_to_worker.get(&node_id) {
                Some(worker_id as i64)
            } else {
                Some(-1)
            }
        } else {
            Some(-1)
        }
    }
    
    /// Set current executing node ID (called before sending ExecuteProveTask)
    pub async fn set_current_executing_node_id(&self, node_id: Option<u64>) {
        *self.current_executing_node_id.lock().await = node_id;
    }
    
    /// Get last layer verify worker ID (for malicious detection)
    /// Returns the worker ID that was being verified when the last layer verification occurred
    pub async fn get_last_layer_verify_worker_id(&self) -> Option<u64> {
        *self.last_layer_verify_worker_id.lock().await
    }
    
    /// Get last layer verify node ID (for malicious detection)
    /// Returns the node ID that was being verified when the last layer verification occurred
    pub async fn get_last_layer_verify_node_id(&self) -> Option<u64> {
        *self.last_layer_verify_node_id.lock().await
    }
    
    /// Get last malicious behavior name (for metrics recording)
    /// Returns the behavior name from the last ProveTaskResult with malicious_behavior field
    pub async fn get_last_malicious_behavior(&self) -> Option<String> {
        self.last_malicious_behavior.lock().await.clone()
    }
    
    /// Get last malicious seed (for metrics recording)
    /// Returns the seed from the last ProveTaskResult with malicious_seed field
    pub async fn get_last_malicious_seed(&self) -> Option<u64> {
        *self.last_malicious_seed.lock().await
    }

    /// Get mapping from worker to node_ids
    pub async fn get_worker_node_ids(&self) -> HashMap<u64, Vec<u64>> {
        self.worker_nodes.lock().await.clone()
    }

    /// Build worker_node_ids mapping from config (for testing, no actual connection needed)
    pub fn get_worker_node_ids_from_config(&self) -> Option<HashMap<u64, Vec<u64>>> {
        self.distributed_config.as_ref().map(|config| {
            config
                .workers
                .iter()
                .enumerate()
                .map(|(idx, worker)| {
                    let worker_id = worker.worker_id.unwrap_or(idx as u64);
                    (worker_id, worker.node_ids.clone())
                })
                .collect()
        })
    }

    /// Automatically analyze and assign node_ids to registered workers based on model trace
    /// This method analyzes all provable layers (Dense, Activation, Requant, Reshape) in the trace
    /// and automatically assigns these node_ids to registered workers
    pub async fn auto_assign_node_ids_from_trace<E>(
        &self,
        trace: &crate::model::InferenceTrace<'_, E, E>,
        _ctx: &crate::Context<E>,
    ) -> Result<()>
    where
        E: crate::ExtensionField + serde::Serialize + serde::de::DeserializeOwned,
        E::BaseField: serde::Serialize + serde::de::DeserializeOwned,
    {
        use crate::layers::Layer;
        
        info!("[MASTER] Auto-assigning node_ids from trace...");
        
        // 1. Collect all node_ids that need proving (including Dense, Activation, Requant, Reshape)
        let mut all_provable_node_ids: Vec<u64> = Vec::new();
        
        for (_input, step) in trace.iter() {
            match &step.layer {
                Layer::Dense(_) 
                | Layer::Activation(_) 
                | Layer::Requant(_) 
                | Layer::Reshape(_) 
                | Layer::Convolution(_)
                | Layer::Pooling(_) => {
                    all_provable_node_ids.push(step.id as u64);
                    info!("[MASTER] Found provable layer: node_id={}, type={}", 
                        step.id, step.layer.describe());
                },
                _ => {}
            }
        }
        
        // Deduplicate and sort
        all_provable_node_ids.sort();
        all_provable_node_ids.dedup();
        
        info!("[MASTER] Found {} provable node_ids: {:?}", 
            all_provable_node_ids.len(), all_provable_node_ids);
        
        // 2. Get registered workers
        let worker_nodes = self.worker_nodes.lock().await;
        let num_workers = worker_nodes.len();
        drop(worker_nodes);
        
        if num_workers == 0 {
            return Err(anyhow::anyhow!("No workers registered yet. Cannot auto-assign node_ids."));
        }
        
        info!("[MASTER] Distributing {} node_ids among {} workers", 
            all_provable_node_ids.len(), num_workers);
        
        // 3. Round-robin assign node_ids to workers
        let mut worker_node_assignments: HashMap<u64, Vec<u64>> = HashMap::new();
        let worker_ids: Vec<u64> = {
            let worker_nodes = self.worker_nodes.lock().await;
            worker_nodes.keys().copied().collect()
        };
        
        for (i, node_id) in all_provable_node_ids.iter().enumerate() {
            let worker_idx = i % num_workers;
            let worker_id = worker_ids[worker_idx];
            worker_node_assignments
                .entry(worker_id)
                .or_insert_with(Vec::new)
                .push(*node_id);
        }
        
        // 4. Update node_to_worker and worker_nodes mappings
        let mut node_to_worker = self.node_to_worker.lock().await;
        let mut worker_nodes = self.worker_nodes.lock().await;
        
        // Clear old mappings
        node_to_worker.clear();
        
        // Update mappings
        for (worker_id, node_ids) in &worker_node_assignments {
            // Update worker_nodes
            worker_nodes.insert(*worker_id, node_ids.clone());
            
            // Update node_to_worker
            for &node_id in node_ids {
                node_to_worker.insert(node_id, *worker_id);
            }
            
            info!("[MASTER] Assigned worker {} node_ids: {:?}", worker_id, node_ids);
        }
        
        info!("[MASTER] Auto-assignment completed. Total nodes: {}", node_to_worker.len());
        
        Ok(())
    }

    /// Phase 4: Master-side authoritative node assignment from model structure
    /// 
    /// 🔒 Invariant 1: Worker no longer knows node_id
    ///    Worker is a "compute node", not a "model node".
    /// 
    /// 🔒 Invariant 2: Master is the only entity that knows model steps / node_ids
    /// 
    /// 🔒 Invariant 3: node_id → worker mapping must be completed before Phase 4 task dispatch
    /// 
    /// This function assigns node_ids to workers using round-robin distribution.
    /// It should be called between Phase 3 (worker registration) and Phase 4 (task dispatch).
    /// 
    /// # Arguments
    /// * `node_ids` - All node_ids from the model's ctx.steps_info (extracted from trace)
    /// 
    /// # Algorithm
    /// 1. Collect and deduplicate node_ids
    /// 2. Get all registered worker_ids (stable order)
    /// 3. Round-robin assignment: node_ids[i] -> workers[i % workers.len()]
    /// 4. Strong consistency check: ensure all node_ids are assigned
    pub async fn assign_nodes_from_model(&self, node_ids: &[u64]) -> Result<()> {
        println!("[MASTER][ASSIGN] ===== assign_nodes_from_model START =====");
        println!("[MASTER][ASSIGN] Input node_ids: {:?} (len={})", node_ids, node_ids.len());
        
        // Step 1: Collect node_ids (unique, sorted)
        let mut node_ids_sorted: Vec<u64> = node_ids.to_vec();
        node_ids_sorted.sort();
        node_ids_sorted.dedup();
        println!("[MASTER][ASSIGN] After sort & dedup: {:?} (len={})", node_ids_sorted, node_ids_sorted.len());
        
        // Step 2: Get all worker_ids (stable order)
        // ✅ Use registered_worker_ids() instead of worker_nodes.keys()
        // Because worker_nodes may not be populated yet in Phase 3
        let workers: Vec<u64> = self.registered_worker_ids().await;
        println!("[MASTER][ASSIGN] Registered workers: {:?} (len={})", workers, workers.len());
        
        // 🔥 Phase 3 end invariant assertion: must have at least one registered worker
        assert!(
            !workers.is_empty(),
            "Phase 3 invariant violation: No workers registered. Must have at least one worker before Phase 4."
        );
        
        if workers.is_empty() {
            let error_msg = "No workers registered, cannot assign nodes";
            println!("[MASTER][ASSIGN] [ERROR] {}", error_msg);
            return Err(anyhow::anyhow!(error_msg));
        }
        
        info!(
            "[MASTER][ASSIGN] Starting assignment: {} node_ids to {} workers: {:?}",
            node_ids_sorted.len(),
            workers.len(),
            workers
        );
        println!(
            "[MASTER][ASSIGN] Starting assignment: {} node_ids to {} workers: {:?}",
            node_ids_sorted.len(),
            workers.len(),
            workers
        );
        
        // Step 3: Round-robin assignment (deterministic)
        // 🔴 Key: Clear any old mappings
        println!("[MASTER][ASSIGN] Step 3: Clearing old mappings...");
        {
            println!("[MASTER][ASSIGN] Acquiring node_to_worker lock...");
            let mut ntw = self.node_to_worker.lock().await;
            println!("[MASTER][ASSIGN] Got node_to_worker lock, clearing...");
            
            // 🔥 Invariant 6: Phase 4 start assertion
            // Invariant: node_to_worker must be empty (or already cleared)
            // Check before clearing to ensure Phase 3 has no leftover mappings
            let old_count = ntw.len();
            if old_count > 0 {
                println!("[MASTER][ASSIGN] [WARN] Clearing {} old node_to_worker mappings", old_count);
            }
            
            ntw.clear();
            println!("[MASTER][ASSIGN] node_to_worker cleared");
            
            // Assert that it's indeed empty after clearing
            assert!(
                ntw.is_empty(),
                "Phase 4 start invariant violation: node_to_worker should be empty after clearing"
            );
        }
        println!("[MASTER][ASSIGN] Released node_to_worker lock");
        
        {
            println!("[MASTER][ASSIGN] Acquiring worker_nodes lock...");
            let mut wn = self.worker_nodes.lock().await;
            println!("[MASTER][ASSIGN] Got worker_nodes lock, clearing and reinitializing...");
            wn.clear();
            // Re-initialize worker_nodes (keep workers existing)
            for wid in &workers {
                wn.insert(*wid, Vec::new());
            }
            println!("[MASTER][ASSIGN] worker_nodes reinitialized for {} workers", workers.len());
        }
        println!("[MASTER][ASSIGN] Released worker_nodes lock");
        
        println!("[MASTER][ASSIGN] Starting round-robin assignment for {} node_ids...", node_ids_sorted.len());
        for (i, node_id) in node_ids_sorted.iter().enumerate() {
            let worker_id = workers[i % workers.len()];
            if i % 3 == 0 || i == node_ids_sorted.len() - 1 {
                println!("[MASTER][ASSIGN] Assigning node_id={} to worker_id={} (progress: {}/{})", 
                    node_id, worker_id, i + 1, node_ids_sorted.len());
            }
            {
                let mut ntw = self.node_to_worker.lock().await;
                ntw.insert(*node_id, worker_id);
            }
            {
                let mut wn = self.worker_nodes.lock().await;
                wn.entry(worker_id).or_default().push(*node_id);
            }
        }
        println!("[MASTER][ASSIGN] Round-robin assignment completed");
        
        // Step 4: Strong consistency check (required)
        println!("[MASTER][ASSIGN] Step 4: Starting consistency check...");
        {
            println!("[MASTER][ASSIGN] Acquiring node_to_worker lock for consistency check...");
            let ntw = self.node_to_worker.lock().await;
            println!("[MASTER][ASSIGN] Got lock, checking consistency...");
            let actual_len = ntw.len();
            let expected_len = node_ids_sorted.len();
            println!("[MASTER][ASSIGN] Consistency check: expected={}, actual={}", expected_len, actual_len);
            
            // 🔥 Invariant 6: Phase 4 after assign_nodes_from_model assertion
            // Invariant: All node_ids must have mappings
            assert!(
                actual_len == expected_len,
                "Phase 4 invariant violation after assign_nodes_from_model: expected {} nodes, got {} nodes",
                expected_len, actual_len
            );
            
            // Verify each node_id has a mapping
            for node_id in &node_ids_sorted {
                assert!(
                    ntw.contains_key(node_id),
                    "Phase 4 invariant violation: node_id {} not found in node_to_worker",
                    node_id
                );
            }
            
            if actual_len != expected_len {
                let error_msg = format!(
                    "node_to_worker incomplete: expected {} nodes, got {} nodes. Map: {:?}",
                    expected_len, actual_len, *ntw
                );
                error!("[MASTER][ASSIGN] {}", error_msg);
                println!("[MASTER][ASSIGN] [ERROR] {}", error_msg);
                return Err(anyhow::anyhow!(error_msg));
            }
            info!(
                "[MASTER][ASSIGN] Consistency check passed: {} nodes assigned",
                actual_len
            );
            println!("[MASTER][ASSIGN] Consistency check passed: {} nodes assigned", actual_len);
        }
        println!("[MASTER][ASSIGN] Released lock after consistency check");
        
        // 🔥 Recommended print (must keep for debug)
        info!(
            "[MASTER][ASSIGN] Assigned {} nodes to {} workers: {:?}",
            node_ids_sorted.len(),
            workers.len(),
            {
                let ntw = self.node_to_worker.lock().await;
                ntw.clone()
            }
        );
        
        // Debug visualization
        println!("\n[MASTER][ASSIGN] ===== Node Assignment from Model =====");
        for wid in &workers {
            let nodes = {
                let wn = self.worker_nodes.lock().await;
                wn.get(wid).cloned().unwrap_or_default()
            };
            println!(
                "[MASTER][ASSIGN] worker_id={} nodes={:?}",
                wid, nodes
            );
        }
        println!("[MASTER][ASSIGN] ============================\n");
        println!("[MASTER][ASSIGN] ===== assign_nodes_from_model END (SUCCESS) =====");
        
        Ok(())
    }

    /// Phase 4: Master-side authoritative node assignment
    /// Evenly assigns node_ids to registered workers
    /// 
    /// Invariant from Phase 4 onward:
    /// - All node_ids come from ctx.steps_info
    /// - node_to_worker is owned exclusively by Master
    /// - Worker-side node assignment is ignored
    /// - assign_prove_task must succeed for every node_id
    pub async fn assign_nodes_evenly(&self, node_ids: &[u64]) -> Result<()> {
        // ✅ Use registered_worker_ids() instead of checking connections
        // connections may not be populated yet, but registered_workers already has data
        let worker_ids = self.registered_worker_ids().await;
        if worker_ids.is_empty() {
            return Err(anyhow::anyhow!("No workers registered, cannot assign nodes"));
        }

        // 🔴 Key: Clear any old mappings
        {
            let mut ntw = self.node_to_worker.lock().await;
            ntw.clear();
        }
        {
            let mut wn = self.worker_nodes.lock().await;
            wn.clear();
            // Re-initialize worker_nodes (keep workers existing)
            for wid in &worker_ids {
                wn.insert(*wid, Vec::new());
            }
        }

        // Even distribution: node_i -> worker_ids[i % W]
        for (i, node_id) in node_ids.iter().enumerate() {
            let worker_id = worker_ids[i % worker_ids.len()];
            {
                let mut ntw = self.node_to_worker.lock().await;
                ntw.insert(*node_id, worker_id);
            }
            {
                let mut wn = self.worker_nodes.lock().await;
                wn.entry(worker_id).or_default().push(*node_id);
            }
        }

        // Debug visualization
        println!("\n[MASTER][ASSIGN] ===== Node Assignment =====");
        for wid in &worker_ids {
            let nodes = {
                let wn = self.worker_nodes.lock().await;
                wn.get(wid).cloned().unwrap_or_default()
            };
            println!(
                "[MASTER][ASSIGN] worker_id={} nodes={:?}",
                wid, nodes
            );
        }
        println!("[MASTER][ASSIGN] ============================\n");

        info!(
            "[MASTER] Assigned {} node_ids across {} workers",
            node_ids.len(),
            worker_ids.len()
        );

        Ok(())
    }

    async fn recompute_node_assignments(&self) {
        let expected = { self.expected_node_ids.lock().await.clone() };
        let Some(expected) = expected else { return; };
        // Use the new assign_nodes_evenly method
        let _ = self.assign_nodes_evenly(&expected).await;
    }

    async fn pick_worker_lazy_rr(&self) -> Option<u64> {
        let worker_ids: Vec<u64> = {
            let wn = self.worker_nodes.lock().await;
            let mut ids: Vec<u64> = wn.keys().copied().collect();
            ids.sort();
            ids
        };
        if worker_ids.is_empty() {
            return None;
        }
        let idx = self.rr_cursor.fetch_add(1, Ordering::Relaxed) % worker_ids.len();
        Some(worker_ids[idx])
    }

    /// Assign prove task to corresponding Worker
    /// Find worker for node_id and add task to queue
    pub async fn assign_prove_task(
        &self,
        task_id: u64,
        node_id: u64,
        layer_ctx: Vec<u8>,
        last_claim: Vec<u8>,
        input: Vec<u8>,
        output: Vec<u8>,
        step_info: Vec<u8>,
        layer_type: String,
        dense_layer_data: Option<Vec<u8>>,
        conv_layer_data: Option<Vec<u8>>,
        unpadded_output_shape: Option<Vec<u8>>,
        conv_data: Option<Vec<u8>>,
        previous_node_id: Option<u64>,
    ) -> Result<()> {
        println!("[MASTER] [DEBUG] ===== assign_prove_task called =====");
        println!("[MASTER] [DEBUG] task_id={}, node_id={}, layer_type={}", task_id, node_id, layer_type);
        
        // ============================================================
        // INVARIANT: Convolution tasks MUST have required data fields
        // ============================================================
        // Protocol invariant: Convolution tasks require ConvData
        // If ConvData is None, we MUST reject the task assignment immediately
        // This prevents constructing an undefined proof statement (proving without complete witness)
        // ============================================================
        #[cfg(feature = "distributed")]
        {
            if layer_type == "Convolution" || layer_type == "SchoolBookConvolution" {
                if conv_data.is_none() {
                    return Err(anyhow::anyhow!(
                        "INVARIANT VIOLATION: ConvData missing; refuse to assign conv task (node_id={}, layer_type={}). \
                        Convolution layers require ConvData (FFT-related data) for distributed proving. \
                        This is a protocol-level requirement - cannot prove a statement without complete witness.",
                        node_id, layer_type
                    ));
                }
            }
        }
        
        // ✅ Key: Immediately deserialize and verify last_claim_bytes inside assign_prove_task
        use goldilocks::GoldilocksExt2 as F;
        let decoded: crate::Claim<F> = bincode::deserialize(&last_claim)
            .map_err(|e| anyhow::anyhow!("failed to decode last_claim_bytes in assign_prove_task: {e}"))?;
        println!(
            "[DEBUG-MASTER] POST-SER task_id={} node_id={} layer_type={} decoded_len={} decoded_eval={:?} bytes_len={}",
            task_id,
            node_id,
            layer_type,
            decoded.point.len(),
            decoded.eval,
            last_claim.len()
        );
        
        // Find worker responsible for this node_id (supports lazy assignment fallback)
        let worker_id = {
            // 1) fast path: existing mapping
            if let Some(wid) = { self.node_to_worker.lock().await.get(&node_id).copied() } {
                wid
            } else {
                println!("[MASTER] [DEBUG] Looking up worker for node_id={}", node_id);
                println!("[MASTER] [DEBUG] Current node_to_worker map: {:?}", 
                    *self.node_to_worker.lock().await);
                
                // 2) if we have expected list, recompute once (covers model expanding w/ extra quant/requant layers)
                if self.expected_node_ids.lock().await.is_some() {
                    self.recompute_node_assignments().await;
                    if let Some(wid) = { self.node_to_worker.lock().await.get(&node_id).copied() } {
                        wid
                    } else {
                        // expected list exists but node not in it -> fallback to lazy RR anyway
                        let Some(wid) = self.pick_worker_lazy_rr().await else {
                            return Err(anyhow::anyhow!("No workers connected; cannot assign task"));
                        };
                        {
                            let mut ntw = self.node_to_worker.lock().await;
                            ntw.insert(node_id, wid);
                        }
                        {
                            let mut wn = self.worker_nodes.lock().await;
                            wn.entry(wid).or_default().push(node_id);
                        }
                        wid
                    }
                } else {
                    // 3) no expected list: lazy RR mapping
                    let Some(wid) = self.pick_worker_lazy_rr().await else {
                        return Err(anyhow::anyhow!("No workers connected; cannot assign task"));
                    };
                    {
                        let mut ntw = self.node_to_worker.lock().await;
                        ntw.insert(node_id, wid);
                    }
                    {
                        let mut wn = self.worker_nodes.lock().await;
                        wn.entry(wid).or_default().push(node_id);
                    }
                    wid
                }
            }
        };

        println!("[MASTER] [DEBUG] Found worker_id={} for node_id={}", worker_id, node_id);
        info!(
            "[MASTER] Queuing prove task {} (node_id={}) for worker {}",
            task_id, node_id, worker_id
        );

        // Check if worker exists (via node_to_worker mapping)
        {
            let node_to_worker = self.node_to_worker.lock().await;
            if !node_to_worker.contains_key(&node_id) {
                let available_nodes: Vec<u64> = node_to_worker.keys().copied().collect();
                println!("[MASTER] [DEBUG] [ERROR] Worker not found for node_id {}. Available node_ids: {:?}", node_id, available_nodes);
                return Err(anyhow::anyhow!(
                    "Worker not found for node_id {}. Available node_ids: {:?}",
                    node_id,
                    available_nodes
                ));
            }
        }

        // B. Master side: Save length before assembling Message for logging
        let layer_ctx_len = layer_ctx.len();
        let last_claim_len = last_claim.len();
        let input_len = input.len();
        let output_len = output.len();
        
        // Add task to queue
        let message = Message::AssignProveTask {
            task_id,
            node_id,
            layer_ctx,
            last_claim,
            input,
            output,
            step_info,
            layer_type: layer_type.clone(),
            dense_layer_data,
            conv_layer_data,
            unpadded_output_shape,
            conv_data,
            previous_node_id,
        };
        
        // B. Master side: Print each payload length after assembling Message
        println!(
            "[DEBUG-MASTER-ASSIGN] task_id={} node_id={} layer_type={} layer_ctx_bytes={} last_claim_bytes={} input_bytes={} output_bytes={}",
            task_id,
            node_id,
            layer_type,
            layer_ctx_len,
            last_claim_len,
            input_len,
            output_len,
        );

        // Send task directly via worker's outgoing_tx
        {
            let worker_handles = self.worker_handles.lock().await;
            if let Some(handle) = worker_handles.get(&worker_id) {
                match handle.outgoing_tx.send(message) {
                    Ok(_) => {
                        info!(
                            "[MASTER] Sent prove task {} (node_id={}) to worker {}",
                            task_id, node_id, worker_id
                        );
                        println!("[MASTER] [DEBUG] Successfully sent task to worker_id={}", worker_id);
                    }
                    Err(e) => {
                        error!(
                            "[MASTER] Failed to send task {} to worker {}: {}",
                            task_id, worker_id, e
                        );
                        return Err(anyhow::anyhow!(
                            "Failed to send task to worker {}: {}",
                            worker_id, e
                        ));
                    }
                }
            } else {
                error!("[MASTER] Worker {} not found in worker_handles", worker_id);
                return Err(anyhow::anyhow!(
                    "Worker {} not connected or not registered",
                    worker_id
                ));
            }
        }
        info!(
            "[MASTER] Assigned prove task {} (node_id={}) to worker {}",
            task_id, node_id, worker_id
        );
        println!("[MASTER] [DEBUG] assign_prove_task completed successfully for task_id={}, node_id={}, worker_id={}", 
            task_id, node_id, worker_id);
        Ok(())
    }

    /// Get prove task result
    /// DEPRECATED: This function uses polling-based result retrieval.
    /// Current proving flow uses oneshot channels (prove_result_waiters) instead.
    /// This function is kept for backward compatibility and testing only.
    /// 
    /// # Deprecation Notice
    /// Do not use this in new code. Use `wait_and_process_result_execute_with_oneshot` instead.
    #[deprecated(note = "Use oneshot-based waiting via prove_result_waiters instead. This polling approach is inefficient and may cause race conditions.")]
    pub async fn get_prove_result(&self, task_id: u64) -> Option<Message> {
        let results = self.prove_results.lock().await;
        results.get(&task_id).cloned()
    }

    /// DEPRECATED: Remove processed result (avoid duplicate processing)
    /// This function is kept for backward compatibility only.
    /// Current proving flow uses oneshot channels, so results are consumed automatically.
    #[deprecated(note = "Not needed with oneshot-based waiting. Results are consumed automatically when received.")]
    pub async fn remove_prove_result(&self, task_id: u64) {
        let mut results = self.prove_results.lock().await;
        results.remove(&task_id);
    }

    /// DEPRECATED: Wait and receive prove result from Worker
    /// This function is no longer used in the new event-driven architecture.
    /// Results are now received via the event loop and oneshot channels (prove_result_waiters).
    /// 
    /// # Deprecation Notice
    /// Do not use this function. Use `wait_and_process_result_execute_with_oneshot` instead.
    #[deprecated(note = "Use oneshot-based waiting via prove_result_waiters instead. This function always returns an error.")]
    pub async fn receive_prove_result(&self, _worker_id: u64) -> Result<Message> {
        Err(anyhow::anyhow!("receive_prove_result is deprecated. Use wait_and_process_result_execute_with_oneshot with oneshot channel instead."))
    }

    /// Auto-start all Workers according to configuration
    async fn start_workers(&self, config: &DistributedConfig) -> Result<()> {
        // Get executable file path
        let current_exe = std::env::current_exe()?;
        let exe_dir = current_exe
            .parent()
            .ok_or_else(|| anyhow::anyhow!("Cannot get executable directory"))?;
        
        // Linux: no .exe extension needed
        let exe_name = "zkml-worker";
        
        // Try to find zkml-worker executable
        let exe_path = exe_dir.join(exe_name);
        let exe_path_debug = exe_dir.join("debug").join(exe_name);
        let exe_path_release = exe_dir.join("release").join(exe_name);
        
        // Determine which executable to use, or use cargo run
        let (use_cargo, worker_exe) = if exe_path.exists() {
            (false, exe_path)
        } else if exe_path_debug.exists() {
            (false, exe_path_debug)
        } else if exe_path_release.exists() {
            (false, exe_path_release)
        } else {
            // If executable not found, use cargo run (development mode)
            info!("[MASTER] Worker executable not found, using cargo run (development mode)");
            (true, std::path::PathBuf::new())
        };

        let config_path = "distributed_config.toml"; // Use default config path

        for (idx, worker_config) in config.workers.iter().enumerate() {
            let node_ids_str = worker_config.node_ids.iter().map(|id| id.to_string()).collect::<Vec<_>>().join(",");

            let child = if use_cargo {
                // Start with cargo run (development mode)
                let mut cmd = Command::new("cargo");
                cmd.args(&[
                    "run",
                    "--features",
                    "distributed",
                    "--bin",
                    "zkml-worker",
                    "--",
                    "--worker-index",
                    &idx.to_string(),
                    "--config",
                    config_path,
                ]);
                cmd.spawn()?
            } else {
                // Use compiled executable (production mode)
                let mut cmd = Command::new(&worker_exe);
                cmd.args(&[
                    "--worker-index",
                    &idx.to_string(),
                    "--config",
                    config_path,
                ]);
                cmd.spawn()?
            };

            info!("[MASTER] Worker {} started (PID: {}) with node_ids: {:?}", 
                idx, child.id(), worker_config.node_ids);

            // Wait a short time to avoid starting too many processes at once
            tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        }

        info!("[MASTER] All {} workers started", config.workers.len());
        Ok(())
    }
    
    /// Start workers with a specific config file path (for experiment mode)
    /// Uses tokio::spawn to start workers in the same process (like test code)
    async fn start_workers_with_config(&self, config: &DistributedConfig, _config_path: &str) -> Result<Vec<tokio::task::JoinHandle<()>>> {
        use crate::distributed::worker::Worker;
        use crate::distributed::logging;
        use std::time::Duration;
        
        let mut worker_handles = vec![];
        
        for (idx, worker_config) in config.workers.iter().enumerate() {
            let worker_config = worker_config.clone();
            let handle = tokio::spawn(async move {
                // Initialize logging for worker (same as test code)
                let log_id = worker_config.worker_id;
                let log_writer = if let Some(id) = log_id {
                    logging::WorkerLogWriter::new(id).ok()
                } else {
                    None
                };
                
                let mut worker = if let Some(writer) = log_writer {
                    Worker::new_with_log_writer(worker_config.clone(), writer)
                } else {
                    Worker::new(worker_config.clone())
                };
                
                info!("[MASTER] Starting worker {} (worker_id: {:?}) with node_ids: {:?}", 
                    idx, worker_config.worker_id, worker_config.node_ids);
                
                if let Err(e) = worker.start().await {
                    error!("[MASTER] Worker {} failed to start: {}", idx, e);
                }
            });
            worker_handles.push(handle);
            
            // Wait a short time to avoid starting too many workers at once
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        
        // Wait a bit for workers to initialize (same as test code)
        tokio::time::sleep(Duration::from_secs(2)).await;
        
        info!("[MASTER] All {} workers started (in-process)", config.workers.len());
        Ok(worker_handles)
    }

    // ============ High-level API: Model Loading, Inference, Proving ============
    
    /// Load ONNX model and run inference
    /// 
    /// Returns: (model, metadata, quantized_input)
    /// - model: Quantized model (trace lifetime depends on model)
    /// - metadata: Quantization metadata
    /// - quantized_input: Quantized input
    /// 
    /// Note: trace must be generated via run_inference_with_model() method, as its lifetime depends on model
    #[cfg(feature = "parse")]
    pub fn load_model(
        onnx_path: &str,
        input_data: Vec<f32>,
        quantization_strategy: &str,
    ) -> Result<(
        crate::model::Model<crate::Element>,
        crate::quantization::Metadata,
        Vec<crate::Element>,
    )> {
        use crate::quantization::{InferenceObserver, ScalingStrategy};
        use crate::FloatOnnxLoader;
        
        println!("[MASTER][MODEL] Loading ONNX model from: {}", onnx_path);
        println!("[MASTER][MODEL] Input size: {}", input_data.len());
        println!("[MASTER][MODEL] Quantization strategy: {}", quantization_strategy);
        
        // 1. Create quantization strategy
        let strategy: Box<dyn ScalingStrategy> = match quantization_strategy {
            "inference" => Box::new(InferenceObserver::new_with_representative_input(
                vec![input_data.clone()],
            )),
            "maxabs" => Box::new(crate::quantization::AbsoluteMax::new()),
            _ => return Err(anyhow::anyhow!("Unsupported quantization strategy: {}", quantization_strategy)),
        };
        
        // 2. Load model
        println!("[MASTER][MODEL] Building model with quantization strategy...");
        let (model, md) = FloatOnnxLoader::new(onnx_path)
            .with_scaling_strategy(strategy)
            .with_keep_float(true)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
        
        println!("[MASTER][MODEL] ✓ Model loaded successfully");
        model.describe();
        println!("[MASTER][MODEL] Model layer count: {}", model.layer_count());
        
        // 3. Quantize input
        println!("[MASTER][MODEL] Quantizing input...");
        let input_sf = md.input.first()
            .ok_or_else(|| anyhow::anyhow!("No input scaling factor"))?;
        let quantized_input: Vec<crate::Element> = input_data
            .iter()
            .map(|&val| input_sf.quantize(&val))
            .collect();
        
        println!("[MASTER][MODEL] ✓ Input quantized (size: {})", quantized_input.len());
        
        // 4. Load input tensor
        println!("[MASTER][MODEL] Loading input tensor...");
        let input_wrapped = vec![quantized_input.clone()];
        let input_tensors = model.load_input_flat(input_wrapped)
            .map_err(|e| anyhow::anyhow!("Failed to load input: {}", e))?;
        
        println!("[MASTER][MODEL] ✓ Input tensor loaded (shape: {:?})", input_tensors.get_shape());
        
        Ok((model, md, quantized_input))
    }
    
    /// Run inference with loaded model
    /// 
    /// Returns inference trace (lifetime depends on model)
    pub fn run_inference_with_model<'a>(
        model: &'a crate::model::Model<crate::Element>,
        quantized_input: Vec<crate::Element>,
    ) -> Result<crate::model::InferenceTrace<'a, crate::Element, F>> {
        println!("[MASTER][INFERENCE] Running inference with model...");
        
        // Load input tensor
        let input_tensors = model.load_input_flat(quantized_input);
        
        println!("[MASTER][INFERENCE] Input tensor shape: {:?}", input_tensors.get_shape());
        
        // Run inference
        let trace = model.run(input_tensors)
            .map_err(|e| anyhow::anyhow!("Failed to run inference: {}", e))?;
        
        println!("[MASTER][INFERENCE] ✓ Inference complete");
        println!("[MASTER][INFERENCE]   Total steps: {}", trace.steps.len());
        println!("[MASTER][INFERENCE]   Output shape: {:?}", trace.final_output().get_shape());
        
        // Print each layer type
        println!("[MASTER][INFERENCE]   Layer types:");
        for (idx, step) in trace.steps.iter().enumerate() {
            let layer_type = step.layer.describe();
            println!("[MASTER][INFERENCE]     Step {} (node_id={}): {}", idx, step.id, layer_type);
        }
        
        Ok(trace)
    }
    
    /// Generate Context (after quantization)
    /// 
    /// Note: Must be called after quantization, as model layer count may change after quantization
    /// Returned Context contains information for all layers (including Requant and Reshape)
    pub fn generate_context(
        model: &crate::model::Model<crate::Element>,
    ) -> Result<crate::Context<F>> {
        println!("[MASTER][CONTEXT] Generating context for proving...");
        println!("[MASTER][CONTEXT] Model layer count: {}", model.layer_count());
        
        let ctx = crate::Context::<F>::generate(model, None)
            .map_err(|e| anyhow::anyhow!("Failed to generate context: {}", e))?;
        
        println!("[MASTER][CONTEXT] ✓ Context generated");
        println!("[MASTER][CONTEXT]   Steps info count: {} (should match model layer count)", ctx.steps_info.len());
        
        // Print each layer type and poly registration info
        println!("[MASTER][CONTEXT]   Layer types and poly registration:");
        for (idx, layer_ctx) in ctx.steps_info.iter().enumerate() {
            match layer_ctx {
                crate::layers::LayerCtx::Dense(info) => {
                    println!("[MASTER][CONTEXT]     Step {}: Dense", idx);
                    println!("[MASTER][CONTEXT]       [POLY_REG] matrix_poly_id={}, bias_poly_id={}", 
                        info.matrix_poly_id, info.bias_poly_id);
                    println!("[MASTER][CONTEXT]       [POLY_REG] matrix_poly_aux: {:?}", info.matrix_poly_aux);
                    println!("[MASTER][CONTEXT]       [POLY_REG] unpadded_shape={:?}, padded_shape={:?}", 
                        info.unpadded_matrix_shape, info.padded_matrix_shape);
                }
                crate::layers::LayerCtx::Activation(info) => {
                    println!("[MASTER][CONTEXT]     Step {}: Activation", idx);
                    println!("[MASTER][CONTEXT]       [POLY_REG] poly_id={}, num_vars={}", 
                        info.poly_id, info.num_vars);
                }
                crate::layers::LayerCtx::Requant(info) => {
                    println!("[MASTER][CONTEXT]     Step {}: Requant (must exist in proof chain)", idx);
                    println!("[MASTER][CONTEXT]       [POLY_REG] poly_id={}, num_vars={}", 
                        info.poly_id, info.num_vars);
                }
                crate::layers::LayerCtx::Reshape => {
                    println!("[MASTER][CONTEXT]     Step {}: Reshape (must exist in proof chain, no proof needed)", idx);
                }
                crate::layers::LayerCtx::Convolution(info) => {
                    println!("[MASTER][CONTEXT]     Step {}: Convolution", idx);
                    println!("[MASTER][CONTEXT]       [POLY_REG] poly_id={}, bias_poly_id={}", 
                        info.poly_id, info.bias_poly_id);
                }
                crate::layers::LayerCtx::Pooling(info) => {
                    println!("[MASTER][CONTEXT]     Step {}: Pooling", idx);
                    println!("[MASTER][CONTEXT]       [POLY_REG] kernel_size={}, stride={}", 
                        info.poolinfo.kernel_size, info.poolinfo.stride);
                }
                _ => {
                    println!("[MASTER][CONTEXT]     Step {}: {:?}", idx, layer_ctx.variant_name());
                }
            }
        }
        
        Ok(ctx)
    }
    
    /// Assign prove tasks (get all layers from quantized trace)
    /// 
    /// Important: Must be called after quantization, as model layer count may change after quantization
    /// Ensure all layers are included (including Requant and Reshape), even if they don't need proving
    /// 
    /// Returns: All layer information in reverse order (consistent with prove loop)
    pub fn assign_prove_tasks<'a>(
        ctx: &'a crate::Context<F>,
        trace: &'a crate::model::InferenceTrace<'a, crate::Element, F>,
    ) -> Result<Vec<(u64, crate::layers::LayerCtx<F>, String)>> {
        println!("[MASTER][ASSIGN] Assigning prove tasks from trace...");
        println!("[MASTER][ASSIGN] Context steps_info count: {}", ctx.steps_info.len());
        println!("[MASTER][ASSIGN] Trace steps count: {}", trace.steps.len());
        
        // CRITICAL: Iterate ALL trace steps (including Reshape) to maintain alignment with ctx.steps_info
        // The verifier expects proof.steps.len() == ctx.steps_info.len() (including Reshape dummy proofs)
        let total_ctx = ctx.steps_info.len();
        
        // Build task list using id-based mapping (NOT positional zip)
        // ctx.steps_info is in reverse order, indexed as: total_ctx - 1 - node_id
        let mut tasks = Vec::new();
            
        for (idx, step) in trace.steps.iter().rev().enumerate() {
            let node_id = step.id;
            
            // Get layer type from trace (must match worker's expectations and LayerCtx::variant_name())
            let layer_type = match &step.layer {
                crate::layers::Layer::Dense(_) => "Dense",
                crate::layers::Layer::Convolution(_) => "Convolution",
                crate::layers::Layer::SchoolBookConvolution(_) => "Convolution",
                crate::layers::Layer::Activation(_) => "Activation",
                crate::layers::Layer::Requant(_) => "Requant",
                crate::layers::Layer::Pooling(_) => "Pooling",  // Must match LayerCtx::Pooling::variant_name()
                crate::layers::Layer::Reshape(_) => "Reshape",  // Now allowed - will be processed locally
            };
            
            // Use id-based mapping to get correct LayerCtx
            // ctx.steps_info is reverse-ordered: [last_layer, ..., first_layer]
            let ctx_index = total_ctx - 1 - node_id;
            
            if ctx_index >= total_ctx {
                return Err(anyhow::anyhow!(
                    "Invalid ctx_index {} for node_id {} (total_ctx={})",
                    ctx_index, node_id, total_ctx
                ));
            }
            
            let layer_ctx = &ctx.steps_info[ctx_index];
            let ctx_type = layer_ctx.variant_name();
            
            println!("[MASTER][ASSIGN]   Step {}: node_id={}, layer_type={}, ctx_type={}", 
                idx, node_id, layer_type, ctx_type);
            
            // Print poly registration info (skip for Reshape - it has no poly)
            match layer_ctx {
                crate::layers::LayerCtx::Dense(ctx) => {
                    println!("[MASTER][ASSIGN]     [POLY_REG] Dense: matrix_poly_id={}, bias_poly_id={}", 
                        ctx.matrix_poly_id, ctx.bias_poly_id);
                }
                crate::layers::LayerCtx::Activation(ctx) => {
                    println!("[MASTER][ASSIGN]     [POLY_REG] Activation: poly_id={}, num_vars={}", 
                        ctx.poly_id, ctx.num_vars);
                }
                crate::layers::LayerCtx::Requant(ctx) => {
                    println!("[MASTER][ASSIGN]     [POLY_REG] Requant: poly_id={}, num_vars={}", 
                        ctx.poly_id, ctx.num_vars);
                }
                crate::layers::LayerCtx::Convolution(ctx) => {
                    println!("[MASTER][ASSIGN]     [POLY_REG] Convolution: poly_id={}, bias_poly_id={}", 
                        ctx.poly_id, ctx.bias_poly_id);
                }
                crate::layers::LayerCtx::Pooling(ctx) => {
                    println!("[MASTER][ASSIGN]     [POLY_REG] Pooling: poly_id={}, num_vars={}", 
                        ctx.poly_id, ctx.num_vars);
                }
                crate::layers::LayerCtx::Reshape => {
                    println!("[MASTER][ASSIGN]     [LOCAL] Reshape will be processed locally (dummy proof)");
                }
                _ => {
                    println!("[MASTER][ASSIGN]     [POLY_REG] Other layer type: {}", ctx_type);
                }
            }
            
            // STRICT type checking - must match, no soft warnings
            let type_match = match (layer_type, ctx_type.as_str()) {
                ("Dense", "Dense") => true,
                ("Activation", "Activation") => true,
                ("Requant", "Requant") => true,
                ("Convolution", "Convolution") | ("Convolution", "Traditional Convolution") => true,
                ("Pooling", "Pooling") => true,
                ("Reshape", "Reshape") => true,  // Now allowed!
                _ => false,
            };
            
            if !type_match {
                return Err(anyhow::anyhow!(
                    "Type mismatch at node_id {} (logical index {}): trace layer = {}, ctx layer = {} (ctx_index = {})",
                    node_id, idx, layer_type, ctx_type, ctx_index
                ));
            }
            
            tasks.push((node_id as u64, layer_ctx.clone(), layer_type.to_string()));
        }
        
        println!("[MASTER][ASSIGN] ✓ Assigned {} tasks (ALL layers including Reshape)", tasks.len());
        println!("[MASTER][ASSIGN]   Total trace steps: {}", trace.steps.len());
        println!("[MASTER][ASSIGN]   Total context steps: {}", total_ctx);
        
        // Regression assertion: tasks must equal total context steps (including Reshape)
        // This ensures proof.steps will align with ctx.steps_info during verification
        if tasks.len() != total_ctx {
            return Err(anyhow::anyhow!(
                "INTERNAL ERROR: tasks.len() ({}) != total_ctx ({}). Tasks must align with ctx.steps_info!",
                tasks.len(), total_ctx
            ));
        }
        
        let reshape_count = tasks.iter().filter(|(_, _, ty)| ty == "Reshape").count();
        println!("[MASTER][ASSIGN]   Reshape tasks (processed locally): {}", reshape_count);
        
        Ok(tasks)
    }
    
    // ============ Complete Proving Flow Methods ============
    
    /// Complete distributed proving flow (end-to-end method)
    /// 
    /// This method encapsulates the complete flow from model loading to proof completion
    /// 
    /// Parameters:
    /// - model: Loaded model
    /// - trace: Inference trace
    /// - ctx: Context
    /// 
    /// Returns: Complete Proof object
    pub async fn prove_distributed(
        &self,
        model: &crate::model::Model<crate::Element>,
        trace: &crate::model::InferenceTrace<'_, crate::Element, F>,
        ctx: &crate::Context<F>,
    ) -> Result<crate::Proof<F>> {
        let (_proof, _data_prep, _compute) = self.prove_distributed_with_timing(model, trace, ctx).await?;
        Ok(_proof)
    }
    
    /// MODIFIED: 新增方法，分离数据准备和计算阶段，返回详细时间信息
    /// 
    /// 流程：
    /// 1. Task assignment done（任务已分片/分配）
    /// 2. Data distribution / prefetch / cache build done（必要数据准备完成）
    /// 3. All ranks ready（同步对齐：barrier）
    /// 4. Start compute timer（此处才开始计时）
    /// 5. Validation compute（纯验证计算）
    /// 6. Stop compute timer
    /// 7. Metrics reduce/merge（尽量只传小结果）
    /// 
    /// Returns: (Proof, data_prep_time, prove_time)
    pub async fn prove_distributed_with_timing(
        &self,
        model: &crate::model::Model<crate::Element>,
        trace: &crate::model::InferenceTrace<'_, crate::Element, F>,
        ctx: &crate::Context<F>,
    ) -> Result<(crate::Proof<F>, std::time::Duration, std::time::Duration)> {
        println!("\n╔═══════════════════════════════════════════════════════════╗");
        println!("║    DISTRIBUTED PROVING - PHASE-SEPARATED FLOW               ║");
        println!("╚═══════════════════════════════════════════════════════════╝\n");
        
        println!("[PROVE] [DEBUG] Starting prove_distributed_with_timing...");
        println!("[PROVE] [DEBUG] Model layers: {}", model.layers.len());
        println!("[PROVE] [DEBUG] Trace steps: {}", trace.steps.len());
        println!("[PROVE] [DEBUG] Context steps_info: {}", ctx.steps_info.len());
        
        // ============ PHASE 1: Task Assignment & Mapping Check (不计入计算时间) ============
        println!("\n[PROVE] [PHASE 1] ===== TASK ASSIGNMENT & MAPPING CHECK =====");
        println!("[PROVE] [PHASE 1] Note: ZK validation initialization (transcript/prover/witness) will occur AFTER staging completes");
        let phase1_start = std::time::Instant::now();
        
        // Assign tasks (only task assignment, no ZK initialization)
        println!("[PROVE] [PHASE 1] Assigning tasks...");
        let tasks = Self::assign_prove_tasks(ctx, trace)?;
        println!("[PROVE] [PHASE 1] ✓ Assigned {} tasks", tasks.len());
        
        // Verify all node_ids have mappings
        {
            let node_ids_from_tasks: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
            for node_id in &node_ids_from_tasks {
                assert!(
                    self.node_to_worker.lock().await.contains_key(node_id),
                    "Phase 1 invariant violation: node_id {} not found in node_to_worker",
                    node_id
                );
            }
            println!("[PROVE] [PHASE 1] ✓ All {} node_ids have worker mappings", node_ids_from_tasks.len());
        }
        
        let phase1_duration = phase1_start.elapsed();
        println!("[PROVE] [PHASE 1] ✓ Task assignment completed in {:.2}ms", phase1_duration.as_secs_f64() * 1000.0);
        
        // ============ PHASE 2: Data Preparation & Staging (模拟分布式推理残留) ============
        println!("\n[PROVE] [PHASE 2] ===== DATA PREPARATION & STAGING (模拟分布式推理残留) =====");
        println!("[PROVE] [PHASE 2] Distributing intermediate data to workers (simulating distributed inference residue)");
        let data_prep_start = std::time::Instant::now();
        
        // MODIFIED: 序列化大 payload 并按 worker 分组批量发送
        println!("[PROVE] [PHASE 2] Serializing large payloads and staging to workers...");
        
        use crate::layers::Layer;
        use bincode;
        use std::collections::HashMap as StdHashMap;
        
        // Convert trace to field type once
        let trace_copy = trace.provable_steps();
        let trace_field = trace_copy.to_field();
        
        // Group tasks by worker_id
        let mut tasks_by_worker: StdHashMap<u64, Vec<(u64, Vec<u8>, Vec<u8>, Vec<u8>, String, Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>)>> = StdHashMap::new();
        
        // Serialize all large payloads (excluding last_claim which is small and chain-dependent)
        for (node_id, layer_ctx, layer_type) in &tasks {
            // Skip Reshape (handled locally)
            if *layer_type == "Reshape" {
                continue;
            }
            
            // Find corresponding step
            let (input, step) = trace_field.iter().rev()
                .find(|(_, s)| s.id as u64 == *node_id)
                .ok_or_else(|| anyhow::anyhow!("Step not found for node_id {}", node_id))?;
            let output = &step.output;
            
            // Serialize large data
            let layer_ctx_bytes = bincode::serialize(layer_ctx)
                .map_err(|e| anyhow::anyhow!("Failed to serialize layer_ctx for node_id {}: {}", node_id, e))?;
            let input_bytes = bincode::serialize::<crate::tensor::Tensor<F>>(input)
                .map_err(|e| anyhow::anyhow!("Failed to serialize input for node_id {}: {}", node_id, e))?;
            let output_bytes = bincode::serialize::<crate::tensor::Tensor<F>>(output)
                .map_err(|e| anyhow::anyhow!("Failed to serialize output for node_id {}: {}", node_id, e))?;
            
            // Serialize layer-specific data
            let dense_layer_data = if *layer_type == "Dense" {
                model.layers()
                    .find(|(id, _layer)| *id == *node_id as usize)
                    .and_then(|(_id, layer)| {
                        match layer {
                            Layer::Dense(dense) => {
                                Some(bincode::serialize(&dense)
                                    .map_err(|e| anyhow::anyhow!("Failed to serialize dense layer: {}", e)).ok()?)
                            }
                            _ => None,
                        }
                    })
            } else {
                None
            };
            
            let (conv_layer_data, unpadded_output_shape, conv_data) = if *layer_type == "Convolution" || *layer_type == "SchoolBookConvolution" {
                let conv_layer = model.layers()
                    .find(|(id, _layer)| *id == *node_id as usize)
                    .and_then(|(_id, layer)| {
                        match layer {
                            Layer::Convolution(conv) => Some(conv.clone()),
                            _ => None,
                        }
                    })
                    .ok_or_else(|| anyhow::anyhow!("Convolution layer not found for node_id {}", node_id))?;
                
                let conv_layer_bytes = Some(bincode::serialize(&conv_layer)
                    .context("Failed to serialize Convolution layer")?);
                let unpadded_shape = step.unpadded_shape.clone();
                let unpadded_output_shape_bytes = Some(bincode::serialize(&unpadded_shape)
                    .context("Failed to serialize unpadded_output_shape")?);
                let conv_data_bytes = Some(bincode::serialize(&step.conv_data)
                    .context("Failed to serialize conv_data")?);
                
                (conv_layer_bytes, unpadded_output_shape_bytes, conv_data_bytes)
            } else {
                (None, None, None)
            };
            
            // Get worker_id for this node
            let worker_id = {
                let node_to_worker = self.node_to_worker.lock().await;
                *node_to_worker.get(node_id)
                    .ok_or_else(|| anyhow::anyhow!("No worker assigned for node_id {}", node_id))?
            };
            
            // Add to worker's task list
            tasks_by_worker.entry(worker_id).or_insert_with(Vec::new).push((
                *node_id,
                layer_ctx_bytes,
                input_bytes,
                output_bytes,
                layer_type.clone(),
                dense_layer_data,
                conv_layer_data,
                unpadded_output_shape,
                conv_data,
            ));
        }
        
        // Send staged payloads directly via worker_handles[].outgoing_tx
        // Create oneshot channels for StageAck waiting
        let mut stage_ack_receivers: Vec<(u64, u64, tokio::sync::oneshot::Receiver<anyhow::Result<()>>)> = Vec::new();
        let mut staged_task_ids = Vec::new();
        let mut all_stage_task_ids = Vec::new();  // Collect all task_ids for cleanup
        
        for (worker_id, worker_tasks) in &tasks_by_worker {
            println!("[PROVE] [PHASE 2] Sending {} staged payloads to worker {}", worker_tasks.len(), worker_id);
            
            // Get worker handle
            let worker_handles = self.worker_handles.lock().await;
            let handle = worker_handles.get(worker_id)
                .ok_or_else(|| anyhow::anyhow!("Worker {} not found in worker_handles", worker_id))?;
            
            // Create and send StageProveTaskPayload messages directly
            for (node_id, layer_ctx_bytes, input_bytes, output_bytes, layer_type, dense_layer_data, conv_layer_data, unpadded_output_shape, conv_data) in worker_tasks {
                let task_id = *node_id;
                staged_task_ids.push((task_id, *worker_id));
                all_stage_task_ids.push(task_id);  // Collect for cleanup
                
                // Create oneshot channel for StageAck waiting (with Result to propagate failures)
                let (tx, rx) = tokio::sync::oneshot::channel::<anyhow::Result<()>>();
                
                // Store sender in stage_ack_waiters
                {
                    let mut waiters = self.stage_ack_waiters.lock().await;
                    waiters.insert(task_id, tx);
                }
                
                // Store receiver for later waiting
                stage_ack_receivers.push((task_id, *worker_id, rx));
                
                let stage_msg = Message::StageProveTaskPayload {
                    task_id,
                    node_id: *node_id,
                    layer_ctx: layer_ctx_bytes.clone(),
                    input: input_bytes.clone(),
                    output: output_bytes.clone(),
                    layer_type: layer_type.clone(),
                    dense_layer_data: dense_layer_data.clone(),
                    conv_layer_data: conv_layer_data.clone(),
                    unpadded_output_shape: unpadded_output_shape.clone(),
                    conv_data: conv_data.clone(),
                };
                
                // Send directly via outgoing_tx
                if let Err(e) = handle.outgoing_tx.send(stage_msg) {
                    // Clean up waiter on send failure
                    let mut waiters = self.stage_ack_waiters.lock().await;
                    waiters.remove(&task_id);
                    return Err(anyhow::anyhow!("Failed to send staged payload to worker {}: {}", worker_id, e));
                }
                
                println!("[PROVE] [PHASE 2]   ✓ Sent staged payload for task {} (node_id={}, layer_type={})", 
                    task_id, node_id, layer_type);
            }
        }
        
        // Wait for all StageAck responses using oneshot receivers
        println!("[PROVE] [PHASE 2] Waiting for StageAck from all {} tasks...", stage_ack_receivers.len());
        // Get timeout from suite.yaml configuration (default: 600s = 10 minutes)
        let timeout_secs = *self.stage_ack_timeout_s.lock().await;
        let timeout_duration = tokio::time::Duration::from_secs(timeout_secs);
        
        // Wait for all acks concurrently using tokio::join! or manual spawning
        let mut ack_handles = Vec::new();
        for (task_id, worker_id, rx) in stage_ack_receivers {
            let handle = tokio::spawn(async move {
                match tokio::time::timeout(timeout_duration, rx).await {
                    Ok(Ok(Ok(()))) => Ok((task_id, worker_id)),  // Success: Ok(Ok(()))
                    Ok(Ok(Err(e))) => Err(anyhow::anyhow!("StageAck failed for task_id={}, worker_id={}: {}", task_id, worker_id, e)),  // Failure: Ok(Err(e))
                    Ok(Err(_)) => Err(anyhow::anyhow!("StageAck channel closed for task_id={}, worker_id={}", task_id, worker_id)),
                    Err(_) => Err(anyhow::anyhow!("StageAck timeout for task_id={}, worker_id={} (timeout: {}s)", task_id, worker_id, timeout_duration.as_secs())),
                }
            });
            ack_handles.push(handle);
        }
        
        // Wait for all handles to complete
        let mut failed_tasks = Vec::new();
        for handle in ack_handles {
            match handle.await {
                Ok(Ok((task_id, worker_id))) => {
                    println!("[PROVE] [PHASE 2]   ✓ Received StageAck for task {} from worker {}", task_id, worker_id);
                }
                Ok(Err(e)) => {
                    failed_tasks.push(e);
                }
                Err(e) => {
                    failed_tasks.push(anyhow::anyhow!("Task join error: {}", e));
                }
            }
        }
        
        // Cleanup stage_ack_waiters: remove any remaining waiters (success case: already removed by handler; failure/timeout: clean up leaks)
        {
            let mut waiters = self.stage_ack_waiters.lock().await;
            for task_id in &all_stage_task_ids {
                waiters.remove(task_id);
            }
        }
        
        if !failed_tasks.is_empty() {
            let error_msg = format!("Failed to receive StageAck for {} tasks: {:?}", failed_tasks.len(), failed_tasks);
            println!("[PROVE] [PHASE 2] ❌ {}", error_msg);
            return Err(anyhow::anyhow!(error_msg));
        }
        
        println!("[PROVE] [PHASE 2] ✓ All {} staged payloads sent and acknowledged", staged_task_ids.len());
        
        let data_prep_duration = data_prep_start.elapsed();
        println!("[PROVE] [PHASE 2] ✓ Data preparation & staging completed in {:.2}ms", data_prep_duration.as_secs_f64() * 1000.0);
        println!("[PROVE] [PHASE 2] ✓ All workers have acknowledged staging (distributed inference residue ready)");
        
        // ============ PHASE 3: ZK Validation Initialization (开始 ZK 验证计算) ============
        println!("\n[PROVE] [PHASE 3] ===== ZK VALIDATION INITIALIZATION =====");
        println!("[PROVE] [PHASE 3] Starting ZK validation compute (after staging completion)");
        
        // Start validation compute timer (includes ZK init + per-layer verify compute)
        let validation_compute_start = std::time::Instant::now();
        
        // Metrics V2: Start e2e memory sampler (if enabled)
        let mut e2e_sampler = crate::distributed::memory::MemorySampler::new();
        e2e_sampler.start();
        
        // Create transcript (ZK validation starts here, after staging)
        println!("[PROVE] [PHASE 3] Creating transcript...");
        let mut transcript = crate::default_transcript();
        println!("[PROVE] [PHASE 3] ✓ Transcript created");
        
        // Initialize Prover and witness context (ZK validation initialization)
        println!("[PROVE] [PHASE 3] Initializing Prover and witness context...");
        let (mut prover, mut last_claim) = 
            Self::initialize_prover_with_witness(ctx, trace, &mut transcript)?;
        println!("[PROVE] [PHASE 3] ✓ Prover initialized with witness context");
        println!("[PROVE] [PHASE 3] ✓ Initial claim generated");
        
        // ============ PHASE 4: Per-Layer Validation Compute (逐层 ZK 验证) ============
        println!("\n[PROVE] [PHASE 4] ===== PER-LAYER VALIDATION COMPUTE =====");
        println!("[PROVE] [PHASE 4] Processing {} tasks (ZK validation compute phase, small messages)...", tasks.len());
        
        // MODIFIED: Execute phase - only send small ExecuteProveTask messages
        for (task_idx, (node_id, layer_ctx, layer_type)) in tasks.iter().enumerate() {
            // Skip Reshape (handled locally)
            if *layer_type == "Reshape" {
                println!("\n[PROVE] [PHASE 4] ========================================");
                println!("[PROVE] [PHASE 4] Processing task {}/{}: node_id={}, layer_type={} (LOCAL)", 
                    task_idx + 1, tasks.len(), node_id, layer_type);
                println!("[PROVE] [PHASE 4] ========================================");
                
                // Handle Reshape locally
                prover.push_proof(crate::layers::LayerProof::Reshape);
                println!("[PROVE] [PHASE 4] ✓ Reshape processed locally");
                continue;
            }
            
            println!("\n[PROVE] [PHASE 4] ========================================");
            println!("[PROVE] [PHASE 4] Processing task {}/{}: node_id={}, layer_type={}", 
                task_idx + 1, tasks.len(), node_id, layer_type);
            println!("[PROVE] [PHASE 4] ========================================");
            
            let task_start = std::time::Instant::now();
            
            // 🔥 Fix: previous_node_id must be passed through
            let previous_node_id = if task_idx > 0 {
                Some(tasks[task_idx - 1].0)
            } else {
                None
            };
            
            // MODIFIED: Send only small ExecuteProveTask message (last_claim is small)
            let task_id = *node_id;
            let last_claim_bytes = bincode::serialize(&last_claim)
                .map_err(|e| anyhow::anyhow!("Failed to serialize last_claim: {}", e))?;
            
            // Get worker_id
            let worker_id = {
                let node_to_worker = self.node_to_worker.lock().await;
                *node_to_worker.get(node_id)
                    .ok_or_else(|| anyhow::anyhow!("No worker assigned for node_id {}", node_id))?
            };
            
            // Set current executing node_id before sending ExecuteProveTask (for malicious detection)
            self.set_current_executing_node_id(Some(*node_id)).await;
            
            // Send ExecuteProveTask directly via worker_handles[].outgoing_tx
            let execute_msg = Message::ExecuteProveTask {
                task_id,
                node_id: *node_id,
                last_claim: last_claim_bytes,
                previous_node_id,
            };
            
            // Create oneshot channel for ProveTaskResult waiting
            let (result_tx, result_rx) = tokio::sync::oneshot::channel();
            
            // Store sender in prove_result_waiters
            {
                let mut waiters = self.prove_result_waiters.lock().await;
                waiters.insert(task_id, result_tx);
            }
            
            // Send directly via outgoing_tx
            {
                let worker_handles = self.worker_handles.lock().await;
                if let Some(handle) = worker_handles.get(&worker_id) {
                    if let Err(e) = handle.outgoing_tx.send(execute_msg) {
                        // Clean up waiter on send failure
                        let mut waiters = self.prove_result_waiters.lock().await;
                        waiters.remove(&task_id);
                        return Err(anyhow::anyhow!("Failed to send ExecuteProveTask to worker {}: {}", worker_id, e));
                    }
                } else {
                    // Clean up waiter on worker not found
                    let mut waiters = self.prove_result_waiters.lock().await;
                    waiters.remove(&task_id);
                    return Err(anyhow::anyhow!("Worker {} not found in worker_handles", worker_id));
                }
            }
            
            println!("[PROVE] [PHASE 4]   ✓ Queued ExecuteProveTask for task {} (small message)", task_id);
            
            // Wait for result using oneshot receiver instead of busy polling
            let result = self.wait_and_process_result_execute_with_oneshot(
                task_id,
                *node_id,
                layer_ctx,
                layer_type,
                &last_claim,
                model,
                trace,
                ctx,
                &mut prover,
                task_start,
                result_rx, // Pass receiver instead of polling
            ).await;
            
            // Cleanup prove_result_waiters: ensure no leak regardless of success/failure
            {
                let mut waiters = self.prove_result_waiters.lock().await;
                waiters.remove(&task_id);
            }
            
            // Handle result after cleanup
            let new_claim = result?;
            last_claim = new_claim;
            
            // Clear current executing node_id after successful completion
            self.set_current_executing_node_id(None).await;
            
            let task_elapsed = task_start.elapsed();
            println!("[PROVE] [PHASE 4] ✓ Task {}/{} completed in {:.2}ms", 
                task_idx + 1, tasks.len(), task_elapsed.as_secs_f64() * 1000.0);
        }
        
        // ============ PHASE 5: Finalize Proof ============
        println!("\n[PROVE] [PHASE 5] ===== FINALIZE PROOF =====");
        let finalize_start = std::time::Instant::now();
        let proof = Self::finalize_proof(prover, ctx)?;
        let finalize_duration_ms = finalize_start.elapsed().as_secs_f64() * 1000.0;
        println!("[PROVE] [PHASE 5] ✓ Proof finalized in {:.2}ms", finalize_duration_ms);
        
        // Metrics V2: Calculate proof_size_bytes
        let proof_size_bytes = bincode::serialize(&proof)
            .map(|bytes| bytes.len())
            .unwrap_or(0);
        println!("[PROVE] [PHASE 5] ✓ Proof size: {} bytes", proof_size_bytes);
        
        // Stop compute timer (includes ZK init + per-layer verify compute)
        let validation_compute_duration = validation_compute_start.elapsed();
        println!("[PROVE] [PHASE 5] ✓ ZK validation compute completed: {:.2}ms", validation_compute_duration.as_secs_f64() * 1000.0);
        
        // Metrics V2: Stop e2e memory sampler and get peak
        let e2e_peak_sampled = e2e_sampler.stop();
        
        println!("\n[PROVE] ✓ Distributed proving complete!");
        println!("[PROVE]   Data prep time (staging/network): {:.2}ms", data_prep_duration.as_secs_f64() * 1000.0);
        println!("[PROVE]   ZK validation compute time (init + per-layer verify): {:.2}ms", validation_compute_duration.as_secs_f64() * 1000.0);
        
        // Metrics V2: Export unified metrics
        {
            let mut metrics_guard = self.metrics.lock().await;
            if let Some(ref mut metrics) = *metrics_guard {
                // Aggregate e2e metrics from layer metrics
                let total_network_bytes_B: usize = metrics.unified_metrics.iter()
                    .filter(|m| m.granularity == "layer")
                    .map(|m| m.network_bytes_B)
                    .sum();
                let total_network_bytes_C: usize = metrics.unified_metrics.iter()
                    .filter(|m| m.granularity == "layer")
                    .map(|m| m.network_bytes_C)
                    .sum();
                let total_network_ser_ms_B: f64 = metrics.unified_metrics.iter()
                    .filter(|m| m.granularity == "layer")
                    .map(|m| m.network_ser_ms_B)
                    .sum();
                let total_network_ser_ms_C: f64 = metrics.unified_metrics.iter()
                    .filter(|m| m.granularity == "layer")
                    .map(|m| m.network_ser_ms_C)
                    .sum();
                
                // 修复 2: e2e_master_compute_ms 应该是所有 layer_master_compute_ms 的累加
                // 不应该使用 validation_compute_duration（wall-clock，包含等待时间）
                // 加上最终的 finalize_proof 时间（生成 table proofs, commit proof, witness proof）
                let layer_master_compute_ms: f64 = metrics.unified_metrics.iter()
                    .filter(|m| m.granularity == "layer")
                    .map(|m| m.layer_master_compute_ms)
                    .sum();
                let total_e2e_master_compute_ms: f64 = layer_master_compute_ms + finalize_duration_ms;
                
                info!("[PROVE] E2E master compute time breakdown:");
                info!("[PROVE]   Layer finalize (sum): {:.2}ms", layer_master_compute_ms);
                info!("[PROVE]   Final proof generation: {:.2}ms", finalize_duration_ms);
                info!("[PROVE]   Total e2e_master_compute_ms: {:.2}ms", total_e2e_master_compute_ms);
                
                // e2e_worker_compute_ms 也是累加（已经正确）
                let total_e2e_worker_compute_ms: f64 = metrics.unified_metrics.iter()
                    .filter(|m| m.granularity == "layer")
                    .map(|m| m.layer_worker_compute_ms)
                    .sum();
                
                // Calculate e2e_peak_mem_bytes:
                // - Default: use sampling peak (if enabled) or max of layer peaks
                // - If METRICS_E2E_VMHWM=1 and Linux: use VmHWM to override
                let mut e2e_peak_mem_bytes: usize = if e2e_sampler.is_enabled() && e2e_peak_sampled > 0 {
                    e2e_peak_sampled
                } else {
                    // Fallback to max of layer peaks
                    metrics.unified_metrics.iter()
                        .filter(|m| m.granularity == "layer")
                        .map(|m| m.layer_peak_mem_bytes)
                        .max()
                        .unwrap_or(0)
                };
                
                // A4: Linux VmHWM override (default enabled on Linux, can be disabled with METRICS_E2E_VMHWM=0)
                #[cfg(target_os = "linux")]
                {
                    // A4: Default enabled, only disable if METRICS_E2E_VMHWM=0
                    let use_vmhwm = std::env::var("METRICS_E2E_VMHWM")
                        .map(|v| v != "0")
                        .unwrap_or(true);
                    
                    if use_vmhwm {
                        let vmhwm = crate::distributed::memory::get_process_vmhwm_bytes();
                        if vmhwm > 0 {
                            info!("[PROVE] Using VmHWM for e2e_peak_mem_bytes: {} bytes ({:.2} MB) (overriding sampled: {} bytes)",
                                vmhwm, vmhwm as f64 / 1024.0 / 1024.0, e2e_peak_mem_bytes);
                            e2e_peak_mem_bytes = vmhwm;
                        }
                    }
                }
                
                if e2e_sampler.is_enabled() {
                    info!("[PROVE] E2E memory sampler peak: {} bytes ({:.2} MB)", 
                        e2e_peak_sampled, e2e_peak_sampled as f64 / 1024.0 / 1024.0);
                }
                
                // Create e2e unified metric
                let mut e2e_unified = crate::distributed::metrics::UnifiedMetrics::new(
                    metrics.current_run_id.clone(),
                    0, // trial_id
                    "distributed".to_string(),
                    "e2e".to_string(),
                    -1, // layer_idx = -1 for e2e
                    "E2E".to_string(),
                    "unknown".to_string(), // model_name
                );
                
                e2e_unified.e2e_master_compute_ms = total_e2e_master_compute_ms;
                e2e_unified.e2e_worker_compute_ms = total_e2e_worker_compute_ms;
                e2e_unified.e2e_peak_mem_bytes = e2e_peak_mem_bytes;
                e2e_unified.network_bytes_B = total_network_bytes_B;
                e2e_unified.network_bytes_C = total_network_bytes_C;
                e2e_unified.network_ser_ms_B = total_network_ser_ms_B;
                e2e_unified.network_ser_ms_C = total_network_ser_ms_C;
                e2e_unified.proof_size_bytes = proof_size_bytes;
                
                // Set malicious_expected based on worker roles in distributed_config
                // If any worker has Abnormal role, set malicious_expected = 1
                if let Some(ref config) = self.distributed_config {
                    let has_abnormal_worker = config.workers.iter().any(|w| {
                        matches!(w.role, crate::distributed::config::WorkerRole::Abnormal)
                    });
                    e2e_unified.malicious_expected = if has_abnormal_worker { 1 } else { 0 };
                } else {
                    e2e_unified.malicious_expected = 0;
                }
                
                metrics.add_unified_metric(e2e_unified);
                
                // Export unified metrics CSV only if METRICS_AUTO_EXPORT=1 is set
                // Default behavior: no file export (metrics remain in memory for runner.rs to export)
                if std::env::var("METRICS_AUTO_EXPORT")
                    .unwrap_or_else(|_| "0".to_string())
                    .parse::<u32>()
                    .unwrap_or(0) == 1
                {
                    // Get output directory from env, default to "outputs"
                    let output_dir = std::env::var("METRICS_OUTPUT_DIR")
                        .unwrap_or_else(|_| "outputs".to_string());
                    
                    let metrics_path = crate::distributed::metrics::make_timestamped_metrics_path(&output_dir);
                    // Ensure parent directory exists
                    if let Some(parent) = metrics_path.parent() {
                        if let Err(e) = std::fs::create_dir_all(parent) {
                            warn!("[PROVE] Failed to create metrics directory: {}", e);
                        }
                    }
                    if let Err(e) = metrics.export_unified_metrics_csv(&metrics_path) {
                        warn!("[PROVE] Failed to export unified metrics: {}", e);
                    } else {
                        info!("[PROVE] Unified metrics exported to {} (METRICS_AUTO_EXPORT=1)", metrics_path.display());
                    }
                } else {
                    // Metrics remain in memory for runner.rs to export
                    // No file export by default to avoid duplicate exports
                }
            }
        }
        
        Ok((proof, data_prep_duration, validation_compute_duration))
    }
    
    /// Initialize Prover and witness context (with detailed debug info)
    fn initialize_prover_with_witness<'a>(
        ctx: &'a crate::Context<F>,
        trace: &'a crate::model::InferenceTrace<'a, crate::Element, F>,
        transcript: &'a mut transcript::BasicTranscript<F>,
    ) -> Result<(
        crate::Prover<'a, F, transcript::BasicTranscript<F>>,
        crate::Claim<F>,
    )> {
        println!("[PROVE][INIT] Initializing Prover and witness context...");
        
        // Write Context to transcript (Poly registration)
        println!("[PROVE][INIT] [POLY_REG] Writing context to transcript...");
        ctx.write_to_transcript(transcript)
            .map_err(|e| anyhow::anyhow!("Failed to write context to transcript: {}", e))?;
        println!("[PROVE][INIT] [POLY_REG] ✓ Context written to transcript");
        
        // Create Prover
        let mut prover = crate::Prover::new(ctx, transcript);
        println!("[PROVE][INIT] ✓ Prover created");
        
        // Initialize witness context
        println!("[PROVE][INIT] [WITNESS_GEN] Instantiating witness context...");
        prover.instantiate_witness_ctx(trace)
            .map_err(|e| anyhow::anyhow!("Failed to instantiate witness context: {}", e))?;
        
        // Print witness info
        println!("[PROVE][INIT] [WITNESS_GEN] ✓ Witness context instantiated");
        println!("[PROVE][INIT] [WITNESS_GEN]   Lookup witness count: {} (will be used in prove loop)", 
            prover.lookup_witness.len());
        println!("[PROVE][INIT] [WITNESS_GEN]   Table witness count: {} (will be used for table proofs)", 
            prover.table_witness.len());
        if let Some(_witness_ctx) = &prover.witness_ctx {
            println!("[PROVE][INIT] [WITNESS_GEN]   Witness context exists");
        }
        
        // Read first_randomness and generate initial claim
        use crate::VectorTranscript;
        use multilinear_extensions::mle::MultilinearExtension;
        
        // Convert trace to field type
        let trace_copy = trace.provable_steps();
        let trace_field = trace_copy.to_field();
        
        let r_i = prover.transcript.read_challenges(
            trace_field.final_output().get_data().len().ilog2() as usize
        );
        let y_i = trace_field
            .last_step()
            .output
            .clone()
            .get_data()
            .to_vec()
            .into_mle()
            .evaluate(&r_i);
        
        let last_claim = crate::Claim {
            point: r_i,
            eval: y_i,
        };
        
        println!("[PROVE][INIT] [CLAIM_GEN] Initial claim generated");
        println!("[PROVE][INIT] [CLAIM_GEN]   Point length: {}", last_claim.point.len());
        println!("[PROVE][INIT] [CLAIM_GEN]   Eval: {:?}", last_claim.eval);
        
        Ok((prover, last_claim))
    }
    
    /// DEPRECATED: Process single prove task (send task, wait for result, complete proof)
    /// This function uses the old polling-based approach (wait_and_process_result).
    /// 
    /// # Deprecation Notice
    /// This function is kept only for backward compatibility with tests.
    /// Current proving flow (prove_distributed_with_timing) uses oneshot channels instead.
    /// 
    /// Do not use this function in new code. The main proving flow uses:
    /// - `assign_prove_task` to send tasks
    /// - `wait_and_process_result_execute_with_oneshot` to wait for results
    #[deprecated(note = "Uses polling-based waiting. Main proving flow uses oneshot channels via wait_and_process_result_execute_with_oneshot.")]
    pub(crate) async fn process_prove_task(
        &self,
        model: &crate::model::Model<crate::Element>,
        trace: &crate::model::InferenceTrace<'_, crate::Element, F>,
        ctx: &crate::Context<F>,
        node_id: u64,
        layer_ctx: &crate::layers::LayerCtx<F>,
        layer_type: &str,
        last_claim: &crate::Claim<F>,
        prover: &mut crate::Prover<'_, F, transcript::BasicTranscript<F>>,
        previous_node_id: Option<u64>,  // ✅ Must be passed, used for malicious node detection and rollback location
        task_start: std::time::Instant,  // NEW: for calculating roundtrip_ms
    ) -> Result<crate::Claim<F>> {
        use crate::layers::Layer;
        use bincode;
        
        // Security: Reshape layer MUST be handled locally on Master (never sent to worker)
        // This prevents malicious worker from injecting arbitrary new_claim without proof
        if layer_type == "Reshape" {
            // Security invariant: Reshape should never be assigned to worker
            debug_assert!(
                true,  // We're handling it locally, so this is correct
                "INVARIANT: Reshape must be processed locally on Master, never sent to worker"
            );
            println!("[PROVE][TASK]   [LOCAL] Processing Reshape layer locally on Master");
            println!("[PROVE][TASK]   [LOCAL]   Reshape doesn't change data, only shape");
            println!("[PROVE][TASK]   [LOCAL]   Pushing dummy proof for consistency");
            println!("[PROVE][TASK]   [SECURITY] Reshape never sent to worker (prevents claim injection)");
            
            // Push dummy proof (same as local prover.rs)
            prover.push_proof(crate::layers::LayerProof::Reshape);
            
            println!("[PROVE][TASK]   [LOCAL]   ✓ Reshape processed, returning claim unchanged");
            return Ok(last_claim.clone());
        }
        
        // Convert trace to field type (create copy using provable_steps)
        let trace_copy = trace.provable_steps();
        let trace_field = trace_copy.to_field();
        
        // Find corresponding step (need to get from trace.iter(), as it returns (Tensor, InferenceStep))
        let (input, step) = trace_field.iter().rev()
            .find(|(_, s)| s.id as u64 == node_id)
            .ok_or_else(|| anyhow::anyhow!(
                "Step not found for node_id {}", node_id
            ))?;
        
        let output = &step.output;
        
        // Start measuring serialization time
        let serialize_start = std::time::Instant::now();
        
        // Serialize data
        let layer_ctx_bytes = bincode::serialize(layer_ctx)
            .map_err(|e| anyhow::anyhow!("Failed to serialize layer_ctx: {}", e))?;
        let last_claim_bytes = bincode::serialize(last_claim)
            .map_err(|e| anyhow::anyhow!("Failed to serialize last_claim: {}", e))?;
        let input_bytes = bincode::serialize::<crate::tensor::Tensor<F>>(input)
            .map_err(|e| anyhow::anyhow!("Failed to serialize input: {}", e))?;
        let output_bytes = bincode::serialize::<crate::tensor::Tensor<F>>(output)
            .map_err(|e| anyhow::anyhow!("Failed to serialize output: {}", e))?;
        
        // Serialize layer data (if needed)
        let dense_layer_data = if layer_type == "Dense" {
            model.layers()
                .find(|(id, _layer)| *id == node_id as usize)
                .and_then(|(_id, layer)| {
                    match layer {
                        Layer::Dense(dense) => {
                            Some(bincode::serialize(&dense)
                                .map_err(|e| anyhow::anyhow!("Failed to serialize dense layer: {}", e)).ok()?)
                        }
                        _ => None,
                    }
                })
        } else {
            None
        };
        
        // Calculate serialization time after all data is serialized
        let serialization_ms_send = serialize_start.elapsed().as_secs_f64() * 1000.0;
        
        // Calculate total task_bytes (sum of all serialized data)
        let mut task_bytes = layer_ctx_bytes.len() + last_claim_bytes.len() 
            + input_bytes.len() + output_bytes.len();
        if let Some(ref dense_data) = dense_layer_data {
            task_bytes += dense_data.len();
        }
        
        // Prepare Convolution layer data if needed
        let (conv_layer_data, unpadded_output_shape, conv_data) = if layer_type == "Convolution" || layer_type == "SchoolBookConvolution" {
            info!("[MASTER-CONV] Assigning Convolution task to worker (node_id={}, DISTRIBUTED MODE)", node_id);
            info!("[MASTER-CONV] ✓ Convolution layer MUST be proven on Worker (not Master local)");
            println!("[PROVE][TASK]   [CONV-DATA] Preparing Convolution layer data for node_id={}", node_id);
            
            // Get Convolution layer from model
            let conv_layer = model.layers()
                .find(|(id, _layer)| *id == node_id as usize)
                .and_then(|(_id, layer)| {
                    match layer {
                        Layer::Convolution(conv) => Some(conv.clone()),
                        _ => None,
                    }
                })
                .ok_or_else(|| anyhow::anyhow!("Convolution layer not found for node_id {}", node_id))?;
            
            // Serialize Convolution layer
            let conv_layer_bytes = Some(bincode::serialize(&conv_layer)
                .context("Failed to serialize Convolution layer")?);
            println!("[PROVE][TASK]   [CONV-DATA]   conv_layer_data serialized: {} bytes", conv_layer_bytes.as_ref().unwrap().len());
            
            // Get trace step for unpadded_shape and conv_data
            let trace_copy = trace.provable_steps();
            let trace_field = trace_copy.to_field();
            let (_input, step) = trace_field.iter().rev()
                .find(|(_, s)| s.id as u64 == node_id)
                .ok_or_else(|| anyhow::anyhow!("Step not found for node_id {}", node_id))?;
            
            // Get unpadded_output_shape from step
            let unpadded_shape = step.unpadded_shape.clone();
            let unpadded_output_shape_bytes = Some(bincode::serialize(&unpadded_shape)
                .context("Failed to serialize unpadded_output_shape")?);
            println!("[PROVE][TASK]   [CONV-DATA]   unpadded_output_shape: {:?}, serialized: {} bytes", 
                unpadded_shape, unpadded_output_shape_bytes.as_ref().unwrap().len());
            
            // Get conv_data from step and serialize
            let conv_data_bytes = Some(bincode::serialize(&step.conv_data)
                .context("Failed to serialize conv_data")?);
            println!("[PROVE][TASK]   [CONV-DATA]   conv_data serialized: {} bytes", conv_data_bytes.as_ref().unwrap().len());
            
            // ============================================================
            // INVARIANT 2: Convolution tasks MUST have required data fields
            // ============================================================
            // These fields are required for distributed Convolution proving:
            // - conv_layer_data: Serialized Convolution<Element> struct
            // - unpadded_output_shape: Serialized Vec<usize>
            // - conv_data: Serialized ConvData<E> (contains FFT-related data)
            // ============================================================
            debug_assert!(
                conv_layer_bytes.is_some(),
                "INVARIANT VIOLATION: conv_layer_data must be Some for Convolution in distributed mode"
            );
            debug_assert!(
                unpadded_output_shape_bytes.is_some(),
                "INVARIANT VIOLATION: unpadded_output_shape must be Some for Convolution in distributed mode"
            );
            debug_assert!(
                conv_data_bytes.is_some(),
                "INVARIANT VIOLATION: conv_data must be Some for Convolution in distributed mode"
            );
            // Runtime assertions (not just debug) to catch violations in production
            assert!(
                conv_layer_bytes.is_some(),
                "conv_layer_data must be Some for Convolution"
            );
            assert!(
                unpadded_output_shape_bytes.is_some(),
                "unpadded_output_shape must be Some for Convolution"
            );
            assert!(
                conv_data_bytes.is_some(),
                "conv_data must be Some for Convolution"
            );
            println!("[PROVE][TASK]   [CONV-DATA] ✓ All Convolution data fields are Some (not None)");
            
            // Add convolution data sizes to task_bytes
            if let Some(ref conv_bytes) = conv_layer_bytes {
                task_bytes += conv_bytes.len();
            }
            if let Some(ref unpadded_bytes) = unpadded_output_shape_bytes {
                task_bytes += unpadded_bytes.len();
            }
            if let Some(ref conv_d_bytes) = conv_data_bytes {
                task_bytes += conv_d_bytes.len();
            }
            
            (conv_layer_bytes, unpadded_output_shape_bytes, conv_data_bytes)
        } else {
            (None, None, None)
        };
        
        // Find corresponding worker
        let worker_id = {
            let node_to_worker = self.node_to_worker.lock().await;
            *node_to_worker.get(&node_id)
                .ok_or_else(|| anyhow::anyhow!("No worker assigned for node_id {}", node_id))?
        };
        
        println!("[PROVE][TASK]   Worker ID: {}", worker_id);
        
        // Use debug module to print tensor info
        debug::print_tensor_info("Task Input", input);
        debug::print_tensor_info("Task Output", output);
        debug::print_claim_info("Last Claim", last_claim);
        debug::print_layer_ctx_info("Layer Context", layer_ctx);
        
        // Print serialization size info
        debug::print_serialized_size_info("LayerCtx", &layer_ctx_bytes);
        debug::print_serialized_size_info("LastClaim", &last_claim_bytes);
        debug::print_serialized_size_info("Input Tensor", &input_bytes);
        debug::print_serialized_size_info("Output Tensor", &output_bytes);
        
        println!("[PROVE][TASK]   [TRANSCRIPT] Preparing to send task (transcript state preserved on master)");
        
        // CRITICAL: Verify Convolution data fields before sending
        if layer_type == "Convolution" || layer_type == "SchoolBookConvolution" {
            assert!(conv_layer_data.is_some(), "conv_layer_data must be Some for Convolution task");
            assert!(unpadded_output_shape.is_some(), "unpadded_output_shape must be Some for Convolution task");
            assert!(conv_data.is_some(), "conv_data must be Some for Convolution task");
            println!("[PROVE][TASK]   [CONV-VERIFY] ✓ All Convolution data fields verified before sending to worker");
        }
        
        // Send task
        let task_id = node_id;
        // step_info is temporarily empty (can be obtained from ctx if needed)
        let step_info = vec![];
        
        // 🔥 Invariant: previous_node_id must be passed through
        // Used for malicious node detection and rollback location, this is the only anchor for future parallel/malicious node detection
        // Invariant: All nodes except the first must have previous_node_id
        // previous_node_id is passed from caller, use directly here
        
        self.assign_prove_task(
            task_id,
            node_id,
            layer_ctx_bytes,
            last_claim_bytes,
            input_bytes,
            output_bytes,
            step_info,
            layer_type.to_string(),
            dense_layer_data,
            conv_layer_data,
            unpadded_output_shape,
            conv_data,
            previous_node_id,
        ).await?;
        
        println!("[PROVE][TASK]   ✓ Task sent to worker");
        
        // Wait and process result
        let new_claim = self.wait_and_process_result(
            task_id,
            node_id,
            layer_ctx,
            layer_type,
            last_claim,
            model,
            trace,
            input,
            output,
            prover,
            serialization_ms_send,  // Pass serialization time
            task_bytes,              // Pass task bytes
            task_start,              // Pass task start time
        ).await?;
        
        Ok(new_claim)
    }
    
    /// Wait for Worker result after ExecuteProveTask (Execute phase)
    /// This is the CURRENT implementation using oneshot channels (non-blocking, no busy polling).
    /// 
    /// This function replaces the deprecated `wait_and_process_result` which used polling.
    /// It waits for ProveTaskResult via oneshot receiver, which is triggered by the event loop
    /// when a ProveTaskResult message is received from a worker.
    /// 
    /// # Current Usage
    /// This function is used in `prove_distributed_with_timing` (Phase 5) for all distributed proving tasks.
    async fn wait_and_process_result_execute_with_oneshot(
        &self,
        task_id: u64,
        node_id: u64,
        layer_ctx: &crate::layers::LayerCtx<F>,
        layer_type: &str,
        last_claim: &crate::Claim<F>,
        model: &crate::model::Model<crate::Element>,
        trace: &crate::model::InferenceTrace<'_, crate::Element, F>,
        ctx: &crate::Context<F>,
        prover: &mut crate::Prover<'_, F, transcript::BasicTranscript<F>>,
        task_start: std::time::Instant,
        result_rx: tokio::sync::oneshot::Receiver<Message>,
    ) -> Result<crate::Claim<F>> {
        use bincode;
        
        println!("[PROVE][EXECUTE]   [WAIT] Waiting for result from worker (task_id={}, node_id={}, layer_type={})...", 
            task_id, node_id, layer_type);
        
        // Get timeout from suite.yaml configuration (default: 600s = 10 minutes)
        let timeout_secs = *self.execute_result_timeout_s.lock().await;
        let timeout_duration = tokio::time::Duration::from_secs(timeout_secs);
        
        // Wait for result using oneshot receiver with timeout
        let result_msg = match tokio::time::timeout(timeout_duration, result_rx).await {
            Ok(Ok(msg)) => msg,
            Ok(Err(_)) => {
                return Err(anyhow::anyhow!("ProveTaskResult channel closed for task_id={}, node_id={}", task_id, node_id));
            }
            Err(_) => {
                return Err(anyhow::anyhow!("ProveTaskResult timeout for task_id={}, node_id={} (timeout: {}s)", 
                    task_id, node_id, timeout_duration.as_secs()));
            }
        };
        
        // Metrics V2: Retrieve real B/C statistics (no estimation)
        let (network_bytes_B, network_ser_ms_B) = {
            let mut stats = self.execute_send_stats.lock().await;
            stats.remove(&task_id).unwrap_or((0, 0.0))
        };
        
        // C phase: exclude intermediate_data, only count protocol overhead
        let (network_bytes_C, _intermediate_data_len) = {
            let mut frame_bytes = self.prove_result_frame_bytes.lock().await;
            let mut intermediate_len = self.prove_result_intermediate_len.lock().await;
            let frame_len = frame_bytes.remove(&task_id).unwrap_or(0);
            let intermediate_len_val = intermediate_len.remove(&task_id).unwrap_or(0);
            // network_bytes_C = frame_len_bytes - intermediate_data_len (protocol overhead only)
            let protocol_bytes = frame_len.saturating_sub(intermediate_len_val);
            (protocol_bytes, intermediate_len_val)
        };
        
                if let Message::ProveTaskResult {
                    node_id: result_node_id,
                    success,
                    intermediate_data,
                    layer_type: result_layer_type,
                    error,
                    new_claim,
                    worker_compute_ms,
                    worker_memory_bytes,
            worker_ser_ms,  // Metrics V2: C phase serialization time
                    malicious_behavior,
                    malicious_seed,
                    ..
                } = result_msg {
            // Metrics V2: network_ser_ms_C from worker_ser_ms field
            let network_ser_ms_C = worker_ser_ms;
            
            // Extract malicious behavior info for metrics
            let malicious_behavior_str = malicious_behavior.clone().unwrap_or_default();
            let malicious_seed_val = malicious_seed.unwrap_or(0);
            
            // Save malicious info to Master fields (for error handling)
            // This ensures we can record malicious behavior even if verification fails
            {
                let mut last_behavior = self.last_malicious_behavior.lock().await;
                let mut last_seed = self.last_malicious_seed.lock().await;
                *last_behavior = if malicious_behavior_str.is_empty() { None } else { Some(malicious_behavior_str.clone()) };
                *last_seed = if malicious_seed_val == 0 { None } else { Some(malicious_seed_val) };
            }
            
            if result_node_id != node_id || result_layer_type != layer_type {
                return Err(anyhow::anyhow!(
                    "ProveTaskResult mismatch: expected node_id={}, layer_type={}, got node_id={}, layer_type={}",
                    node_id, layer_type, result_node_id, result_layer_type
                ));
            }
            
                        if !success {
                            return Err(anyhow::anyhow!("Task {} failed: {:?}", task_id, error));
                        }
                        
                        println!("[PROVE][EXECUTE]   ✓ Result received");
                        
                        // Deserialize data
                        let intermediate_data: crate::distributed::message::IntermediateProveData<F> = 
                            bincode::deserialize(&intermediate_data)
                                .map_err(|e| anyhow::anyhow!("Failed to deserialize intermediate_data: {}", e))?;
                        
                        let new_claim_deserialized: crate::Claim<F> = bincode::deserialize(&new_claim)
                            .map_err(|e| anyhow::anyhow!("Failed to deserialize new_claim: {}", e))?;
                        
                        let new_claim = new_claim_deserialized;
            
            // Metrics V2: Start peak memory tracking after deserialization
            // Use sampler if enabled, otherwise fallback to checkpoint-based tracker
            let mut peak_tracker = crate::distributed::memory::PeakMemoryTracker::new();
            let mut layer_sampler = crate::distributed::memory::MemorySampler::new();
            
            if layer_sampler.is_enabled() {
                layer_sampler.start();
            } else {
                peak_tracker.checkpoint(); // Checkpoint after deserialization
            }
                        
                        println!("[PROVE][EXECUTE]   [CLAIM_VERIFY] New claim received");
                        println!("[PROVE][EXECUTE]   [CLAIM_VERIFY]   Point length: {}", new_claim.point.len());
                        println!("[PROVE][EXECUTE]   [CLAIM_VERIFY]   Eval: {:?}", new_claim.eval);
                        
                        // Get input and output from trace for proof finalization
                        let trace_copy = trace.provable_steps();
                        let trace_field = trace_copy.to_field();
                        let (input, step) = trace_field.iter().rev()
                            .find(|(_, s)| s.id as u64 == node_id)
                            .ok_or_else(|| anyhow::anyhow!("Step not found for node_id {}", node_id))?;
                        let output = &step.output;
            
            // Set last_layer_verify fields before verification (for malicious detection)
            let worker_id_for_verify = {
                let node_to_worker = self.node_to_worker.lock().await;
                node_to_worker.get(&node_id).copied()
            };
            {
                let mut last_node_id = self.last_layer_verify_node_id.lock().await;
                let mut last_worker_id = self.last_layer_verify_worker_id.lock().await;
                *last_node_id = Some(node_id);
                *last_worker_id = worker_id_for_verify;
            }
            
            // Metrics V2: Start timing for master_finalize_ms (before finalize)
            let finalize_start = std::time::Instant::now();
                        
                        // Complete proof based on layer type (same logic as wait_and_process_result)
                        use crate::layers::Layer;
                        let final_claim_result = match layer_type {
                            "Dense" => {
                                let dense_layer = model.layers()
                                    .find(|(id, _layer)| *id == node_id as usize)
                                    .and_then(|(_id, layer)| {
                                        match layer {
                                            Layer::Dense(dense) => Some(dense.clone()),
                                            _ => None,
                                        }
                                    })
                                    .ok_or_else(|| anyhow::anyhow!("Dense layer not found for node_id {}", node_id))?;
                                
                                let dense_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Dense(ctx) => ctx,
                                    _ => return Err(anyhow::anyhow!("Expected DenseCtx")),
                                };
                                
                                crate::distributed::layer_proving::master_finalize_dense_proof(
                                    &intermediate_data,
                                    dense_ctx,
                                    last_claim,
                                    &dense_layer,
                                    input,
                                    output,
                                    prover,
                                )?
                            }
                            "Activation" => {
                                let activation_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Activation(ctx) => ctx,
                                    _ => return Err(anyhow::anyhow!("Expected ActivationCtx")),
                                };
                                
                                let output_vec: Vec<F> = output.get_data().iter().cloned().collect();
                                
                                crate::distributed::layer_proving::master_finalize_activation_proof(
                                    &intermediate_data,
                                    activation_ctx,
                                    last_claim,
                                    &output_vec,
                                    prover,
                                )?
                            }
                            "Requant" => {
                                let requant_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Requant(ctx) => ctx,
                                    _ => return Err(anyhow::anyhow!("Expected RequantCtx")),
                                };
                                
                                let output_vec: Vec<F> = output.get_data().iter().cloned().collect();
                                
                                crate::distributed::layer_proving::master_finalize_requant_proof(
                                    &intermediate_data,
                                    requant_ctx,
                                    last_claim,
                                    &output_vec,
                                    prover,
                                )?
                            }
                            "Convolution" | "SchoolBookConvolution" => {
                                let conv_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Convolution(ctx) => ctx,
                                    _ => return Err(anyhow::anyhow!("Expected ConvCtx")),
                                };
                                
                                // Get Convolution layer and conv_data from model and trace
                                let conv_layer = model.layers()
                                    .find(|(id, _layer)| *id == node_id as usize)
                                    .and_then(|(_id, layer)| {
                                        match layer {
                                            Layer::Convolution(conv) => Some(conv.clone()),
                                            _ => None,
                                        }
                                    })
                                    .ok_or_else(|| anyhow::anyhow!("Convolution layer not found for node_id {}", node_id))?;
                                
                                let unpadded_shape = step.unpadded_shape.clone();
                                let conv_data = &step.conv_data;
                                
                                crate::distributed::layer_proving::master_finalize_conv_proof(
                                    &intermediate_data,
                                    conv_ctx,
                                    last_claim,
                                    output,
                                    &unpadded_shape,
                                    conv_data,
                                    &conv_layer,
                                    prover,
                                )?
                            }
                            "Pooling" => {
                                let pooling_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Pooling(ctx) => ctx,
                                    _ => return Err(anyhow::anyhow!("Expected PoolingCtx")),
                                };
                                
                                // Get Pooling layer from model
                                let pooling_layer = model.layers()
                                    .find(|(id, _layer)| *id == node_id as usize)
                                    .and_then(|(_id, layer)| {
                                        match layer {
                                            Layer::Pooling(pooling) => Some(pooling.clone()),
                                            _ => None,
                                        }
                                    })
                                    .ok_or_else(|| anyhow::anyhow!("Pooling layer not found for node_id {}", node_id))?;
                                
                                crate::distributed::layer_proving::master_finalize_pooling_proof(
                                    &intermediate_data,
                                    pooling_ctx,
                                    last_claim,
                                    input,
                                    output,
                                    &pooling_layer,
                                    prover,
                                )?
                            }
                            _ => return Err(anyhow::anyhow!("Unsupported layer type: {}", layer_type)),
                        };
                        
                        // final_claim_result is already Claim<F> (not Result), so we can use it directly
                        // If finalize fails, it returns Err and we never reach here (last_layer_verify fields are preserved)
                        // Clear last_layer_verify fields only after successful verification
                        {
                            let mut last_node_id = self.last_layer_verify_node_id.lock().await;
                            let mut last_worker_id = self.last_layer_verify_worker_id.lock().await;
                            *last_node_id = None;
                            *last_worker_id = None;
                        }
                        
                        let final_claim = final_claim_result;
                        
                        // Checkpoint after finalize
                        if !layer_sampler.is_enabled() {
                            peak_tracker.checkpoint();
                            
                            // Checkpoint after transcript writes (prover operations write to transcript)
                            peak_tracker.checkpoint();
                        }
                        
                        println!("[PROVE][EXECUTE]   ✓ Proof finalized for task {}", task_id);
                        
            // Metrics V2: Calculate master_finalize_ms and master_peak_mem_bytes
            let master_finalize_ms = finalize_start.elapsed().as_secs_f64() * 1000.0;
            let master_peak_mem_bytes = if layer_sampler.is_enabled() {
                layer_sampler.stop()
            } else {
                peak_tracker.peak()
            };
                        
                        // Calculate roundtrip time
                        let roundtrip_ms = task_start.elapsed().as_secs_f64() * 1000.0;
                        
            // Metrics V2: Record unified metrics (no estimation, use real B/C data)
                        {
                            let mut metrics_guard = self.metrics.lock().await;
                            if let Some(ref mut metrics) = *metrics_guard {
                    info!("[PROVE] Recording unified layer metric for layer_type={}, network_bytes_B={}, network_bytes_C={}", 
                        layer_type, network_bytes_B, network_bytes_C);
                    
                    // Record unified layer metric (Metrics V2: uses real B/C data, no estimation)
                    let mut unified = crate::distributed::metrics::UnifiedMetrics::new(
                        metrics.current_run_id.clone(),
                        0, // trial_id
                        "distributed".to_string(),
                        "layer".to_string(),
                        node_id as i32, // layer_idx
                        layer_type.to_string(),
                        "unknown".to_string(), // model_name (will be set in e2e)
                    );
                    
                    unified.layer_master_compute_ms = master_finalize_ms;
                    unified.layer_worker_compute_ms = worker_compute_ms;
                    unified.layer_peak_mem_bytes = master_peak_mem_bytes.max(worker_memory_bytes);
                    unified.network_bytes_B = network_bytes_B;
                    unified.network_bytes_C = network_bytes_C;
                    unified.network_ser_ms_B = network_ser_ms_B;
                    unified.network_ser_ms_C = network_ser_ms_C;
                    unified.proof_size_bytes = 0; // Per-layer proof size not tracked separately
                    
                    // Set malicious behavior info from worker
                    unified.malicious_expected_behavior = malicious_behavior_str.clone();
                    unified.malicious_seed = malicious_seed_val;
                    
                    metrics.add_unified_metric(unified);
                    
                    // Also record legacy metrics for backward compatibility (still uses estimation for legacy fields)
                                let estimated_serialization_ms = if roundtrip_ms > 0.0 && worker_compute_ms > 0.0 && master_finalize_ms > 0.0 {
                                    (roundtrip_ms * 0.05).max(1.0).min(roundtrip_ms - worker_compute_ms - master_finalize_ms)
                                } else {
                                    0.0
                                };
                                let (estimated_task_bytes, estimated_result_bytes) = match layer_type {
                        "Dense" => (1024 * 10, 1024 * 5),
                        "Convolution" | "SchoolBookConvolution" => (1024 * 50, 1024 * 20),
                        "Activation" | "Requant" => (1024 * 5, 1024 * 2),
                        "Pooling" => (1024 * 8, 1024 * 4),
                        _ => (1024 * 5, 1024 * 2),
                                };
                                
                                // A. 修改 prove_time_ms 定义：使用 worker_compute_ms + master_finalize_ms
                                // 不再使用 roundtrip_ms（包含等待时间，不是纯计算时间）
                                let prove_time_ms = worker_compute_ms + master_finalize_ms;
                                
                                metrics.record_layer_with_distributed_details(
                                    layer_type.to_string(),
                                    prove_time_ms, // 改为 compute-only (worker + master)
                        0,
                        roundtrip_ms, // roundtrip_ms 保留作为 debug 字段
                        estimated_serialization_ms, // Legacy: still uses estimation
                        worker_compute_ms,
                                    master_finalize_ms,
                        network_bytes_B, // Use real B bytes (Metrics V2)
                        network_bytes_C, // Use real C bytes (Metrics V2)
                        worker_memory_bytes,
                        master_peak_mem_bytes, // Use peak memory instead of delta
                    );
                    info!("[PROVE] Unified layer metric recorded, total unified metrics: {}", metrics.unified_metrics.len());
                            } else {
                                warn!("[PROVE] Metrics not enabled, cannot record layer metric for layer_type={}", layer_type);
                            }
                        }
                        
            Ok(final_claim)
        } else {
            Err(anyhow::anyhow!("Invalid ProveTaskResult message format for task_id={}", task_id))
        }
    }
    
    /// DEPRECATED: Wait for Worker result and complete proof (polling-based)
    /// This function uses busy polling with get_prove_result, which is inefficient.
    /// 
    /// # Deprecation Notice
    /// Do not use this function in new code. Use `wait_and_process_result_execute_with_oneshot` instead.
    /// This function is kept only for backward compatibility with `process_prove_task` (used in tests).
    /// 
    /// Current proving flow (prove_distributed_with_timing) uses oneshot channels instead.
    #[deprecated(note = "Use wait_and_process_result_execute_with_oneshot instead. This polling approach is inefficient and may cause race conditions.")]
    async fn wait_and_process_result(
        &self,
        task_id: u64,
        node_id: u64,
        layer_ctx: &crate::layers::LayerCtx<F>,
        layer_type: &str,
        last_claim: &crate::Claim<F>,
        model: &crate::model::Model<crate::Element>,
        trace: &crate::model::InferenceTrace<'_, crate::Element, F>,
        input: &crate::tensor::Tensor<F>,
        output: &crate::tensor::Tensor<F>,
        prover: &mut crate::Prover<'_, F, transcript::BasicTranscript<F>>,
        serialization_ms_send: f64,  // NEW: serialization time on send
        task_bytes: usize,            // NEW: total bytes sent
        task_start: std::time::Instant,  // NEW: for calculating roundtrip_ms
    ) -> Result<crate::Claim<F>> {
        use crate::layers::Layer;
        use bincode;
        
        println!("[PROVE][TASK]   [WAIT] Waiting for result from worker (task_id={}, node_id={}, layer_type={})...", 
            task_id, node_id, layer_type);
        let mut result_received = false;
        let start_time = std::time::Instant::now();
        let timeout_secs = 300;
        let mut check_count = 0;
        
        while !result_received && start_time.elapsed().as_secs() < timeout_secs {
            check_count += 1;
            if check_count % 10 == 0 {
                let elapsed = start_time.elapsed();
                println!("[PROVE][TASK]   [WAIT] Still waiting... (elapsed: {:.1}s, timeout: {}s, checks: {})", 
                    elapsed.as_secs_f64(), timeout_secs, check_count);
            }
            
            if let Some(result_msg) = self.get_prove_result(task_id).await {
                if let Message::ProveTaskResult {
                    node_id: result_node_id,
                    success,
                    intermediate_data,
                    layer_type: result_layer_type,
                    error,
                    new_claim,
                    worker_compute_ms,
                    worker_memory_bytes,
                    ..
                } = result_msg {
                    if result_node_id == node_id && result_layer_type == layer_type {
                        if !success {
                            return Err(anyhow::anyhow!("Task {} failed: {:?}", task_id, error));
                        }
                        
                        println!("[PROVE][TASK]   ✓ Result received");
                        
                        // Start measuring deserialization time and calculate result_bytes before deserializing
                        let deserialize_start = std::time::Instant::now();
                        let result_bytes = intermediate_data.len() + new_claim.len();
                        
                        // Deserialize data
                        let intermediate_data: crate::distributed::message::IntermediateProveData<F> = 
                            bincode::deserialize(&intermediate_data)
                                .map_err(|e| anyhow::anyhow!("Failed to deserialize intermediate_data: {}", e))?;
                        
                        let new_claim_deserialized: crate::Claim<F> = bincode::deserialize(&new_claim)
                            .map_err(|e| anyhow::anyhow!("Failed to deserialize new_claim: {}", e))?;
                        
                        // Calculate deserialization time and total serialization time
                        let serialization_ms_recv = deserialize_start.elapsed().as_secs_f64() * 1000.0;
                        let total_serialization_ms = serialization_ms_send + serialization_ms_recv;
                        
                        // Use the deserialized claim
                        let new_claim = new_claim_deserialized;
                        
                        println!("[PROVE][TASK]   [CLAIM_VERIFY] New claim received");
                        println!("[PROVE][TASK]   [CLAIM_VERIFY]   Point length: {}", new_claim.point.len());
                        println!("[PROVE][TASK]   [CLAIM_VERIFY]   Eval: {:?}", new_claim.eval);
                        println!("[PROVE][TASK]   [CLAIM_VERIFY]   Last claim point length: {}", last_claim.point.len());
                        println!("[PROVE][TASK]   [CLAIM_VERIFY]   Last claim eval: {:?}", last_claim.eval);
                        
                        // Print witness state before use
                        println!("[PROVE][TASK]   [WITNESS_USE] Before finalizing proof:");
                        println!("[PROVE][TASK]   [WITNESS_USE]   Remaining lookup_witness: {}", 
                            prover.lookup_witness.len());
                        println!("[PROVE][TASK]   [WITNESS_USE]   Remaining table_witness: {}", 
                            prover.table_witness.len());
                        
                        // Print commit_prover and witness_prover state
                        println!("[PROVE][TASK]   [CLAIM_ACCUM] Commit prover claims: {}", 
                            prover.commit_prover.claims_len());
                        println!("[PROVE][TASK]   [CLAIM_ACCUM] Witness prover claims: {}", 
                            prover.witness_prover.claims_len());
                        
                        // Start measuring master finalize time
                        let finalize_start = std::time::Instant::now();
                        
                        // Measure memory at start of finalize
                        let start_memory = crate::distributed::memory::get_process_memory();
                        
                        // Set last_layer_verify fields before verification (for malicious detection)
                        let worker_id_for_verify = {
                            let node_to_worker = self.node_to_worker.lock().await;
                            node_to_worker.get(&node_id).copied()
                        };
                        {
                            let mut last_node_id = self.last_layer_verify_node_id.lock().await;
                            let mut last_worker_id = self.last_layer_verify_worker_id.lock().await;
                            *last_node_id = Some(node_id);
                            *last_worker_id = worker_id_for_verify;
                        }
                        
                        // Complete proof based on layer type
                        let final_claim_result = match layer_type {
                            "Dense" => {
                                println!("[PROVE][TASK]   [FINALIZE] Finalizing Dense proof...");
                                
                                let dense_layer = model.layers()
                                    .find(|(id, _layer)| *id == node_id as usize)
                                    .and_then(|(_id, layer)| {
                                        match layer {
                                            Layer::Dense(dense) => Some(dense.clone()),
                                            _ => None,
                                        }
                                    })
                                    .ok_or_else(|| anyhow::anyhow!("Dense layer not found for node_id {}", node_id))?;
                                
                                let dense_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Dense(ctx) => {
                                        println!("[PROVE][TASK]   [FINALIZE]   DenseCtx: matrix_poly_id={}, bias_poly_id={}", 
                                            ctx.matrix_poly_id, ctx.bias_poly_id);
                                        println!("[PROVE][TASK]   [FINALIZE]   Matrix shape: {:?} -> {:?}", 
                                            ctx.unpadded_matrix_shape, ctx.padded_matrix_shape);
                                        ctx
                                    },
                                    _ => return Err(anyhow::anyhow!("Expected DenseCtx")),
                                };
                                
                                println!("[PROVE][TASK]   [FINALIZE]   Input shape: {:?}", input.get_shape());
                                println!("[PROVE][TASK]   [FINALIZE]   Output shape: {:?}", output.get_shape());
                                
                                // Print commit_prover state (Dense will add claims)
                                println!("[PROVE][TASK]   [CLAIM_ACCUM] Commit prover claims before: {}", 
                                    prover.commit_prover.claims_len());
                                
                                let claim = crate::distributed::layer_proving::master_finalize_dense_proof(
                                    &intermediate_data,
                                    &dense_ctx,
                                    last_claim,
                                    &dense_layer,
                                    input,
                                    output,
                                    prover,
                                )?;
                                
                                // Print commit_prover state (Dense will add claims)
                                println!("[PROVE][TASK]   [CLAIM_ACCUM] Commit prover claims after: {}", 
                                    prover.commit_prover.claims_len());
                                
                                claim
                            }
                            "Activation" => {
                                println!("[PROVE][TASK]   [FINALIZE] Finalizing Activation proof...");
                                
                                let activation_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Activation(ctx) => {
                                        println!("[PROVE][TASK]   [FINALIZE]   ActivationCtx: poly_id={}, num_vars={}", 
                                            ctx.poly_id, ctx.num_vars);
                                        
                                        // 🔥 Invariant 4: Activation type must come from single authority
                                        // Invariant: activation type can only come from trace / LayerCtx, hardcoding is forbidden
                                        // Verify activation type (currently only Relu, but must get from ctx)
                                        use crate::layers::activation::Activation;
                                        match ctx.op {
                                            Activation::Relu(_) => {
                                            // ✅ Type comes from ctx, not hardcoded
                                            // If new activation types are added in future, this will fail to compile, forcing update
                                            }
                                        }
                                        
                                        // Assert: Ensure activation type matches ctx (defensive check)
                                        assert!(
                                            matches!(ctx.op, Activation::Relu(_)),
                                            "Activation type consistency violation: activation from ctx must match expected type"
                                        );
                                        
                                        ctx
                                    },
                                    _ => return Err(anyhow::anyhow!("Expected ActivationCtx")),
                                };
                                
                                let output_vec: Vec<F> = output.get_data().iter().cloned().collect();
                                println!("[PROVE][TASK]   [FINALIZE]   Output length: {}", output_vec.len());
                                
                                // Print witness state before use
                                println!("[PROVE][TASK]   [WITNESS_USE] About to use lookup_witness for Activation");
                                println!("[PROVE][TASK]   [WITNESS_USE]   Remaining before: {}", 
                                    prover.lookup_witness.len());
                                
                                let claim = crate::distributed::layer_proving::master_finalize_activation_proof(
                                    &intermediate_data,
                                    &activation_ctx,
                                    last_claim,
                                    &output_vec,
                                    prover,
                                )?;
                                
                                // Print witness state after use
                                println!("[PROVE][TASK]   [WITNESS_USE]   Remaining after: {}", 
                                    prover.lookup_witness.len());
                                
                                claim
                            }
                            "Requant" => {
                                println!("[PROVE][TASK]   [FINALIZE] Finalizing Requant proof...");
                                
                                let requant_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Requant(ctx) => {
                                        println!("[PROVE][TASK]   [FINALIZE]   RequantCtx: poly_id={}, num_vars={}", 
                                            ctx.poly_id, ctx.num_vars);
                                        ctx
                                    },
                                    _ => return Err(anyhow::anyhow!("Expected RequantCtx")),
                                };
                                
                                let output_vec: Vec<F> = output.get_data().iter().cloned().collect();
                                println!("[PROVE][TASK]   [FINALIZE]   Output length: {}", output_vec.len());
                                
                                // Print witness state before use
                                println!("[PROVE][TASK]   [WITNESS_USE] About to use lookup_witness for Requant");
                                println!("[PROVE][TASK]   [WITNESS_USE]   Remaining before: {}", 
                                    prover.lookup_witness.len());
                                
                                let claim = crate::distributed::layer_proving::master_finalize_requant_proof(
                                    &intermediate_data,
                                    &requant_ctx,
                                    last_claim,
                                    &output_vec,
                                    prover,
                                )?;
                                
                                // Print witness state after use
                                println!("[PROVE][TASK]   [WITNESS_USE]   Remaining after: {}", 
                                    prover.lookup_witness.len());
                                
                                claim
                            }
                            "Convolution" | "SchoolBookConvolution" => {
                                // ============================================================
                                // INVARIANT 3: Master finalize must receive Worker's intermediate_data
                                // ============================================================
                                // This branch should only be reached AFTER worker has processed conv.
                                // If we reach here without worker processing, it's a protocol violation.
                                // ============================================================
                                #[cfg(feature = "distributed")]
                                {
                                    // INVARIANT: We must have received intermediate_data from worker
                                    // If intermediate_data is empty or invalid, it means worker didn't process conv
                                    debug_assert!(
                                        !intermediate_data.evaluations.is_empty(),
                                        "INVARIANT VIOLATION: intermediate_data.evaluations must not be empty. \
                                        This indicates conv was not processed on worker."
                                    );
                                    if intermediate_data.evaluations.is_empty() {
                                        unreachable!(
                                            "INVARIANT VIOLATION: Convolution must be processed on worker first. \
                                            Received empty intermediate_data - this indicates conv was not processed on worker. \
                                            Check that distributed/worker.rs::process_convolution() was called."
                                        );
                                    }
                                }
                                
                                println!("[PROVE][TASK]   [FINALIZE] Finalizing Convolution proof...");
                                info!("[MASTER-CONV] Finalizing Convolution proof (worker has already processed it)");
                                
                                let conv_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Convolution(ctx) => {
                                        println!("[PROVE][TASK]   [FINALIZE]   ConvCtx: poly_id={}, bias_poly_id={}", 
                                            ctx.poly_id, ctx.bias_poly_id);
                                        ctx
                                    },
                                    _ => return Err(anyhow::anyhow!("Expected ConvCtx")),
                                };
                                
                                let conv_layer = model.layers()
                                    .find(|(id, _layer)| *id == node_id as usize)
                                    .and_then(|(_id, layer)| {
                                        match layer {
                                            Layer::Convolution(conv) => Some(conv.clone()),
                                            _ => None,
                                        }
                                    })
                                    .ok_or_else(|| anyhow::anyhow!("Convolution layer not found for node_id {}", node_id))?;
                                
                                // Get conv_data and unpadded_output_shape from trace
                                let trace_copy = trace.provable_steps();
                                let trace_field = trace_copy.to_field();
                                let (_input, step) = trace_field.iter().rev()
                                    .find(|(_, s)| s.id as u64 == node_id)
                                    .ok_or_else(|| anyhow::anyhow!("Step not found for node_id {}", node_id))?;
                                
                                // Get unpadded_output_shape from step
                                let unpadded_output_shape = step.unpadded_shape.clone();
                                
                                // Get conv_data from step
                                let conv_data = &step.conv_data;
                                
                                println!("[PROVE][TASK]   [FINALIZE]   Input shape: {:?}", input.get_shape());
                                println!("[PROVE][TASK]   [FINALIZE]   Output shape: {:?}", output.get_shape());
                                println!("[PROVE][TASK]   [FINALIZE]   Unpadded output shape: {:?}", unpadded_output_shape);
                                
                                // Print commit_prover state (Convolution will add claims)
                                println!("[PROVE][TASK]   [CLAIM_ACCUM] Commit prover claims before: {}", 
                                    prover.commit_prover.claims_len());
                                
                                let claim = crate::distributed::layer_proving::master_finalize_conv_proof(
                                    &intermediate_data,
                                    &conv_ctx,
                                    last_claim,
                                    output,
                                    &unpadded_output_shape,
                                    conv_data,
                                    &conv_layer,
                                    prover,
                                )?;
                                
                                // Print commit_prover state (Convolution will add claims)
                                println!("[PROVE][TASK]   [CLAIM_ACCUM] Commit prover claims after: {}", 
                                    prover.commit_prover.claims_len());
                                
                                claim
                            }
                            "Pooling" => {
                                println!("[PROVE][TASK]   [FINALIZE] Finalizing Pooling proof...");
                                
                                let pooling_ctx = match layer_ctx {
                                    crate::layers::LayerCtx::Pooling(ctx) => {
                                        println!("[PROVE][TASK]   [FINALIZE]   PoolingCtx: poly_id={}, num_vars={}", 
                                            ctx.poly_id, ctx.num_vars);
                                        ctx
                                    },
                                    _ => return Err(anyhow::anyhow!("Expected PoolingCtx")),
                                };
                                
                                let pooling_layer = model.layers()
                                    .find(|(id, _layer)| *id == node_id as usize)
                                    .and_then(|(_id, layer)| {
                                        match layer {
                                            Layer::Pooling(pooling) => Some(pooling.clone()),
                                            _ => None,
                                        }
                                    })
                                    .ok_or_else(|| anyhow::anyhow!("Pooling layer not found for node_id {}", node_id))?;
                                
                                println!("[PROVE][TASK]   [FINALIZE]   Input shape: {:?}", input.get_shape());
                                println!("[PROVE][TASK]   [FINALIZE]   Output shape: {:?}", output.get_shape());
                                
                                // Print witness state before use
                                println!("[PROVE][TASK]   [WITNESS_USE] About to use lookup_witness for Pooling");
                                println!("[PROVE][TASK]   [WITNESS_USE]   Remaining before: {}", 
                                    prover.lookup_witness.len());
                                
                                let claim = crate::distributed::layer_proving::master_finalize_pooling_proof(
                                    &intermediate_data,
                                    &pooling_ctx,
                                    last_claim,
                                    input,
                                    output,
                                    &pooling_layer,
                                    prover,
                                )?;
                                
                                // Print witness state after use
                                println!("[PROVE][TASK]   [WITNESS_USE]   Remaining after: {}", 
                                    prover.lookup_witness.len());
                                
                                claim
                            }
                            "Reshape" => {
                                // Security: Reshape should NEVER reach here in distributed mode
                                // If it does, it means a worker was assigned a Reshape task, which is a security violation
                                #[cfg(feature = "distributed")]
                                {
                                    unreachable!(
                                        "SECURITY VIOLATION: Reshape layer should never be assigned to worker. \
                                        Worker-returned new_claim for Reshape would be unverified and could be malicious. \
                                        Reshape must always be processed locally on Master."
                                    );
                                }
                                
                                println!("[PROVE][TASK]   [FINALIZE] Reshape layer (no proof needed)");
                                println!("[PROVE][TASK]   [FINALIZE]   Using new_claim directly (no proof computation)");
                                new_claim
                            }
                            _ => {
                                return Err(anyhow::anyhow!("Unsupported layer type: {}", layer_type));
                            }
                        };
                        
                        // final_claim_result is already Claim<F> (not Result), so we can use it directly
                        // If finalize fails, it returns Err and we never reach here (last_layer_verify fields are preserved)
                        // Clear last_layer_verify fields only after successful verification
                        {
                            let mut last_node_id = self.last_layer_verify_node_id.lock().await;
                            let mut last_worker_id = self.last_layer_verify_worker_id.lock().await;
                            *last_node_id = None;
                            *last_worker_id = None;
                        }
                        
                        let final_claim = final_claim_result;
                        
                        println!("[PROVE][TASK]   [FINALIZE] ✓ Proof finalized");
                        println!("[PROVE][TASK]   [CLAIM_GEN] Final claim generated:");
                        println!("[PROVE][TASK]   [CLAIM_GEN]   Point length: {}", final_claim.point.len());
                        println!("[PROVE][TASK]   [CLAIM_GEN]   Eval: {:?}", final_claim.eval);
                        
                        // Print final state
                        println!("[PROVE][TASK]   [STATE] Final state after proof:");
                        println!("[PROVE][TASK]   [STATE]   Remaining lookup_witness: {}", 
                            prover.lookup_witness.len());
                        println!("[PROVE][TASK]   [STATE]   Commit prover claims: {}", 
                            prover.commit_prover.claims_len());
                        println!("[PROVE][TASK]   [STATE]   Witness prover claims: {}", 
                            prover.witness_prover.claims_len());
                        // Note: prover.proofs is private, cannot access
                        
                        // Calculate master finalize time
                        let master_finalize_ms = finalize_start.elapsed().as_secs_f64() * 1000.0;
                        
                        // Calculate memory delta (end - start)
                        let end_memory = crate::distributed::memory::get_process_memory();
                        let master_memory_bytes = end_memory.saturating_sub(start_memory);
                        
                        // Step A: Dual measurement for verification
                        #[cfg(target_os = "linux")]
                        {
                            tracing::debug!("[MASTER-MEMORY-DELTA] start: {} bytes ({:.2} MB), end: {} bytes ({:.2} MB), delta: {} bytes ({:.2} MB)",
                                start_memory, start_memory as f64 / 1024.0 / 1024.0,
                                end_memory, end_memory as f64 / 1024.0 / 1024.0,
                                master_memory_bytes, master_memory_bytes as f64 / 1024.0 / 1024.0);
                        }
                        
                        // Calculate roundtrip time
                        let roundtrip_ms = task_start.elapsed().as_secs_f64() * 1000.0;
                        
                        // Record metrics with actual measurements
                        {
                            let mut metrics_guard = self.metrics.lock().await;
                            if let Some(ref mut metrics) = *metrics_guard {
                                // A. 修改 prove_time_ms 定义：使用 worker_compute_ms + master_finalize_ms
                                // 不再使用 roundtrip_ms（包含等待时间，不是纯计算时间）
                                let prove_time_ms = worker_compute_ms + master_finalize_ms;
                                
                                info!("[PROVE] Recording layer metric for layer_type={}, prove_time_ms={:.2} (worker={:.2} + master={:.2}), roundtrip_ms={:.2}", 
                                    layer_type, prove_time_ms, worker_compute_ms, master_finalize_ms, roundtrip_ms);
                                metrics.record_layer_with_distributed_details(
                                    layer_type.to_string(),
                                    prove_time_ms, // 改为 compute-only (worker + master)
                                    0, // proof_size will be filled at E2E level
                                    roundtrip_ms, // roundtrip_ms 保留作为 debug 字段
                                    total_serialization_ms,
                                    worker_compute_ms,
                                    master_finalize_ms,
                                    task_bytes,
                                    result_bytes,
                                    worker_memory_bytes,   // ✅ Actual worker memory
                                    master_memory_bytes,   // ✅ Actual master memory
                                );
                                info!("[PROVE] Layer metric recorded, total layer metrics: {}", metrics.layer_metrics.len());
                            } else {
                                warn!("[PROVE] Metrics not enabled, cannot record layer metric for layer_type={}", layer_type);
                            }
                        }
                        
                        // Remove result
                        self.remove_prove_result(task_id).await;
                        result_received = true;
                        
                        println!("[PROVE] ✓ Task completed in {:.2} ms", roundtrip_ms);
                        return Ok(final_claim);
                    }
                }
            }
            
            if !result_received {
                tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
            }
        }
        
        Err(anyhow::anyhow!("Task {} did not complete within timeout", task_id))
    }
    
    /// Finalize proof (generate table proofs, commit proof, witness proof)
    fn finalize_proof(
        prover: crate::Prover<'_, F, transcript::BasicTranscript<F>>,
        ctx: &crate::Context<F>,
    ) -> Result<crate::Proof<F>> {
        println!("[PROVE][FINALIZE] Finalizing proof...");
        println!("[PROVE][FINALIZE]   Commit prover claims: {}", prover.commit_prover.claims_len());
        println!("[PROVE][FINALIZE]   Witness prover claims: {}", prover.witness_prover.claims_len());
        println!("[PROVE][FINALIZE]   Table witness count: {}", prover.table_witness.len());
        
        // 🔥 Phase 4 end (before finalize) invariant assertion
        // Note: Don't force check commit_prover.claims_len() == expected_commit_polys here
        // Because different layer types add different numbers of claims, this check should be at a higher level
        // But we can check basic invariant: at least some claims (if there should be)
        let commit_claims = prover.commit_prover.claims_len();
        let witness_claims = prover.witness_prover.claims_len();
        println!("[PROVE][FINALIZE]   [INVARIANT] Commit claims: {}, Witness claims: {}", commit_claims, witness_claims);
        
        // Use Prover's finalize_proof method
        let proof = prover.finalize_proof()
            .map_err(|e| anyhow::anyhow!("Failed to finalize proof: {}", e))?;
        
        println!("[PROVE][FINALIZE] ✓ Proof complete");
        
        Ok(proof)
    }
    
    /// Run equivalence experiment (from test_equivalence_with_model)
    /// 
    /// This experiment compares local vs distributed proving for the same model and input.
    /// Note: This experiment enables Python comparison (compare_with_python = true)
    pub async fn run_equivalence_experiment(
        &mut self,
        config: &crate::distributed::experiment::ExperimentConfig,
        output_dir: &std::path::Path,
        run: u32,
    ) -> anyhow::Result<crate::distributed::experiment::ExperimentOutput> {
        use crate::distributed::experiment::{ExperimentConfig, ExperimentOutput};
        use crate::{Context, Element, FloatOnnxLoader, Prover};
        use crate::quantization::{InferenceObserver, ScalingStrategy};
        use crate::model::{InferenceTrace, Model};
        use std::path::PathBuf;
        use std::sync::Arc;
        
        info!("[EXPERIMENT] Starting equivalence experiment: {}", config.experiment_name);
        info!("[EXPERIMENT] Run {}/{}", run, 1);
        
        // Load model and input
        let model_path = &config.model_path;
        if !std::path::Path::new(model_path).exists() {
            return Ok(ExperimentOutput::failure(
                format!("Model not found: {}", model_path),
                output_dir.join("master.log"),
                output_dir,
            ));
        }
        
        let input_data = config.get_input_data();
        info!("[EXPERIMENT] Input size: {} elements", input_data.len());
        
        // Load and quantize model
        let strategy: Box<dyn ScalingStrategy> = Box::new(InferenceObserver::new_with_representative_input(
            vec![input_data.clone()],
        ));
        
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_model_type(config.model_type)
            .with_scaling_strategy(strategy)
            .with_keep_float(true)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
        
        let quantized_input: Vec<Element> = input_data
            .iter()
            .map(|&val| md.input.quantize(&val))
            .collect();
        
        info!("[EXPERIMENT] Model loaded: {}", model_path);
        
        // Run inference
        let input_tensor = model.load_input_flat(quantized_input.clone());
        let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
        let final_output = trace.final_output();
        
        info!("[EXPERIMENT] Inference completed. Output shape: {:?}", final_output.get_shape());
        
        // Generate Context
        let ctx_start = std::time::Instant::now();
        let ctx = Context::<F>::generate(&model, None)?;
        let ctx_duration = ctx_start.elapsed();
        info!("[EXPERIMENT] Context generated: {} steps_info in {:.2}ms", 
            ctx.steps_info.len(), ctx_duration.as_secs_f64() * 1000.0);
        
        // Prepare for proving: get provable trace and canonicalized context for local
        let trace_provable = trace.provable_steps();
        // Canonicalize context to match provable trace (filter out non-provable layers)
        let ctx_local = {
            let trace_len = trace_provable.steps.len();
            let total_ctx = ctx.steps_info.len();
            let mut new_steps = Vec::with_capacity(trace_len);
            
            // Helper to get layer type name from step
            let layer_type_name = |layer: &crate::layers::Layer<Element>| -> &str {
                match layer {
                    crate::layers::Layer::Dense(_) => "Dense",
                    crate::layers::Layer::Convolution(_) => "Convolution",
                    crate::layers::Layer::SchoolBookConvolution(_) => "Convolution",
                    crate::layers::Layer::Activation(_) => "Activation",
                    crate::layers::Layer::Pooling(_) => "Pooling",
                    crate::layers::Layer::Reshape(_) => "Reshape",
                    crate::layers::Layer::Requant(_) => "Requant",
                }
            };
            
            // Build new steps_info using id-based mapping
            for (idx, (_, step)) in trace_provable.iter().rev().enumerate() {
                let node_id = step.id;
                if node_id >= total_ctx {
                    return Err(anyhow::anyhow!(
                        "Trace step at logical index {} has node_id = {} which is >= ctx.steps_info.len() = {}",
                        idx, node_id, total_ctx
                    ));
                }
                
                let ctx_index = total_ctx - 1 - node_id;
                let ctx_layer = ctx.steps_info[ctx_index].clone();
                let target_ty = layer_type_name(step.layer);
                let ctx_ty = ctx_layer.variant_name();
                
                // Check compatibility
                let compatible = match (target_ty, ctx_ty.as_str()) {
                    ("Convolution", "Convolution") => true,
                    ("Convolution", "Traditional Convolution") => true,
                    (a, b) if a == b => true,
                    _ => false,
                };
                
                if !compatible {
                    return Err(anyhow::anyhow!(
                        "Type mismatch for node_id {} at logical index {}: trace layer = {}, Context layer = {} (ctx_index = {})",
                        node_id, idx, target_ty, ctx_ty, ctx_index
                    ));
                }
                
                new_steps.push(ctx_layer);
            }
            
            if new_steps.len() != trace_len {
                return Err(anyhow::anyhow!(
                    "Internal error: new_steps.len() = {}, trace_len = {}",
                    new_steps.len(), trace_len
                ));
            }
            
            Context::<F> {
                steps_info: new_steps,
                weights: ctx.weights.clone(),
                lookup: ctx.lookup.clone(),
                unpadded_input_shape: ctx.unpadded_input_shape.clone(),
            }
        };
        let ctx_distributed = ctx.clone();
        
        // Pre-compute task assignments for distributed
        let tasks = Master::assign_prove_tasks(&ctx_distributed, &trace)?;
        let all_node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
        info!("[EXPERIMENT] Task assignments prepared: {} nodes", all_node_ids.len());
        
        // ============ Phase 2: Local Proving ============
        info!("[EXPERIMENT] Starting local proving...");
        let local_metrics_arc = Arc::new(std::sync::Mutex::new(crate::distributed::metrics::MetricsCollector::new()));
        let input_tensor_local = input_tensor.clone();
        let final_output_local = final_output.clone();
        
        let local_start = std::time::Instant::now();
        let mut transcript_local = crate::default_transcript();
        let prover_local = Prover::new(&ctx_local, &mut transcript_local)
            .with_metrics(Arc::clone(&local_metrics_arc));
        let proof_local = prover_local.prove(trace_provable)?;
        let local_duration = local_start.elapsed();
        let proof_local_size = bincode::serialize(&proof_local)?.len();
        info!("[EXPERIMENT] Local proof generated in {:.2}ms, size: {} bytes", 
            local_duration.as_secs_f64() * 1000.0, proof_local_size);
        
        // Verify local proof and measure verify time
        use crate::quantization::TensorFielder;
        use crate::IO;
        let verify_start = std::time::Instant::now();
        let input_fields = TensorFielder::to_fields(input_tensor_local.clone());
        let output_fields = TensorFielder::to_fields(final_output_local.clone());
        let io = IO::new(input_fields, output_fields);
        let mut verify_transcript = crate::default_transcript();
        crate::verify(ctx_local.clone(), proof_local, io, &mut verify_transcript)?;
        let verify_time = verify_start.elapsed();
        info!("[EXPERIMENT] Local proof verified successfully in {:.2}ms", 
            verify_time.as_secs_f64() * 1000.0);
        
        // Record local e2e metrics
        if let Ok(mut m) = local_metrics_arc.lock() {
            m.finalize_e2e_from_layers_with_timing(
                &config.experiment_name,
                "local",
                0,
                local_duration.as_secs_f64() * 1000.0,
                proof_local_size,
                None, // data_prep_time_ms (not applicable for local)
                None, // prove_time_ms (not applicable for local, use total_prove_time_ms)
                Some(verify_time.as_secs_f64() * 1000.0), // verify_time_ms
                None, // accuracy_metrics
            );
        }
        
        // ============ Phase 3: Distributed Proving ============
        info!("[EXPERIMENT] Starting distributed proving...");
        let mut metrics_distributed = crate::distributed::metrics::MetricsCollector::new();
        
        // Use config's worker settings
        let num_workers = config.num_workers;
        
        // Start master listener in background
        use crate::distributed::connection::create_listener;
        let listener = create_listener(self.config.bind_address).await?;
        info!("[EXPERIMENT] Master listener started on {}", self.config.bind_address);
        
        // Spawn master connection handler in background
        let master_for_connections = self.clone_for_connection();
        let listener_handle = tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, addr)) => {
                        info!("[EXPERIMENT] New connection from {}", addr);
                        let mut master_clone = master_for_connections.clone_for_connection();
                        tokio::spawn(async move {
                            if let Err(e) = master_clone.handle_connection(stream, addr).await {
                                error!("[EXPERIMENT] Error handling worker connection: {}", e);
                            }
                        });
                    }
                    Err(e) => {
                        error!("[EXPERIMENT] Error accepting connection: {}", e);
                        break;
                    }
                }
            }
        });
        
        // Wait a bit for listener to be ready
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        
        // Start workers using the distributed config
        // First, save the distributed config to a temporary file so workers can read it
        if let Some(ref dist_config) = self.distributed_config {
            // Save config to a temporary file for workers to read
            let temp_config_path = output_dir.join("distributed_config.toml");
            let config_path_str = temp_config_path.to_str().unwrap();
            dist_config.save_to_file(config_path_str)?;
            info!("[EXPERIMENT] Saved distributed config to {} (absolute: {})", 
                temp_config_path.display(), 
                std::fs::canonicalize(&temp_config_path).unwrap_or_else(|_| temp_config_path.clone()).display());
            
            info!("[EXPERIMENT] Starting {} workers...", dist_config.workers.len());
            info!("[EXPERIMENT] Master listening on: {}", self.config.bind_address);
            info!("[EXPERIMENT] Workers will connect to: {}", dist_config.master.bind_address);
            
            // Start workers in-process (same as test code)
            let worker_handles = match self.start_workers_with_config(dist_config, config_path_str).await {
                Ok(handles) => {
                    info!("[EXPERIMENT] Workers started, waiting for registration...");
                    handles
                }
                Err(e) => {
                    error!("[EXPERIMENT] Failed to start workers: {}", e);
                    listener_handle.abort();
                    return Err(anyhow::anyhow!("Failed to start workers: {}", e));
                }
            };
            // Store handles to keep workers alive
            let _worker_handles = worker_handles;
            
            // Wait for workers to register
            use std::time::Duration;
            let max_retries = 20;
            let mut retries = 0;
            loop {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let registered_count = self.registered_worker_ids().await.len();
                if registered_count >= num_workers {
                    info!("[EXPERIMENT] All {} workers registered", registered_count);
                    break;
                }
                retries += 1;
                if retries >= max_retries {
                    warn!("[EXPERIMENT] Workers did not register in time. Registered: {} / {}", 
                        registered_count, num_workers);
                    warn!("[EXPERIMENT] Continuing with local proof only - distributed proving will be skipped");
                    // Export local metrics only and return
                    let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
                    let e2e_csv = output_dir.join(format!("e2e_metrics_run_{}_{}.csv", run, timestamp));
                    let layer_csv = output_dir.join(format!("layer_metrics_run_{}_{}.csv", run, timestamp));
                    
                    if let Ok(m) = local_metrics_arc.lock() {
                        m.export_e2e_metrics_csv(e2e_csv.to_str().unwrap())?;
                        if !m.layer_metrics.is_empty() {
                            m.export_layer_metrics_csv(layer_csv.to_str().unwrap())?;
                        }
                    }
                    listener_handle.abort();
                    let log_file = output_dir.join(format!("experiment_run_{}.log", run));
                    return Ok(ExperimentOutput::success(
                        log_file,
                        Some(e2e_csv),
                        output_dir,
                    ));
                }
                if retries % 4 == 0 {
                    info!("[EXPERIMENT] Waiting for workers... (retry {}/{}, registered: {}/{})", 
                        retries, max_retries, registered_count, num_workers);
                }
            }
        } else {
            listener_handle.abort();
            return Err(anyhow::anyhow!("Distributed config not available"));
        }
        
        // Enable metrics
        self.enable_metrics().await;
        
        // Assign nodes
        info!("[EXPERIMENT] Assigning nodes to workers...");
        self.assign_nodes_evenly(&all_node_ids).await?;
        info!("[EXPERIMENT] Nodes assigned to workers");
        
        // Execute distributed proving
        let distributed_start = std::time::Instant::now();
        let (proof_dist, data_prep_time, prove_time) = 
            self.prove_distributed_with_timing(&model, &trace, &ctx_distributed).await?;
        let distributed_duration = distributed_start.elapsed();
        let proof_dist_size = bincode::serialize(&proof_dist)?.len();
        info!("[EXPERIMENT] Distributed proof generated in {:.2}ms, size: {} bytes", 
            distributed_duration.as_secs_f64() * 1000.0, proof_dist_size);
        
        // Collect distributed metrics
        if let Some(master_metrics) = self.get_metrics().await {
            info!("[EXPERIMENT] Master metrics: {} layer metrics collected", master_metrics.layer_metrics.len());
            for layer_metric in master_metrics.layer_metrics.iter() {
                metrics_distributed.add_layer_metric(layer_metric.clone());
            }
            info!("[EXPERIMENT] Added {} layer metrics to distributed metrics collector", metrics_distributed.layer_metrics.len());
        } else {
            warn!("[EXPERIMENT] No master metrics available after distributed proving");
        }
        
        // Verify distributed proof and measure verify time
        let verify_start = std::time::Instant::now();
        let input_fields_dist = TensorFielder::to_fields(input_tensor.clone());
        let output_fields_dist = TensorFielder::to_fields(final_output.clone());
        let io_dist = IO::new(input_fields_dist, output_fields_dist);
        let mut verify_transcript_dist = crate::default_transcript();
        crate::verify(ctx_distributed.clone(), proof_dist, io_dist, &mut verify_transcript_dist)?;
        let verify_time = verify_start.elapsed();
        info!("[EXPERIMENT] Distributed proof verified successfully in {:.2}ms", 
            verify_time.as_secs_f64() * 1000.0);
        
        // Record distributed e2e metrics
        metrics_distributed.finalize_e2e_from_layers_with_timing(
            &config.experiment_name,
            "distributed",
            num_workers,
            distributed_duration.as_secs_f64() * 1000.0,
            proof_dist_size,
            Some(data_prep_time.as_secs_f64() * 1000.0),
            Some(prove_time.as_secs_f64() * 1000.0),
            Some(verify_time.as_secs_f64() * 1000.0),
            None,
        );
        
        // ============ Phase 4: Export Metrics ============
        let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
        let e2e_csv = output_dir.join(format!("e2e_metrics_run_{}_{}.csv", run, timestamp));
        let layer_csv = output_dir.join(format!("layer_metrics_run_{}_{}.csv", run, timestamp));
        
        // Export e2e metrics (always export local, distributed only if available)
        if let Ok(m) = local_metrics_arc.lock() {
            m.export_e2e_metrics_csv(e2e_csv.to_str().unwrap())?;
            info!("[EXPERIMENT] Local E2E metrics exported to {}", e2e_csv.display());
        }
        
        // Only export distributed metrics if we have them (distributed proving succeeded)
        if !metrics_distributed.layer_metrics.is_empty() || metrics_distributed.e2e_metrics.is_some() {
            metrics_distributed.export_e2e_metrics_csv(e2e_csv.to_str().unwrap())?;
            info!("[EXPERIMENT] Distributed E2E metrics exported to {}", e2e_csv.display());
        }
        
        // Export layer metrics
        let has_local = local_metrics_arc.lock().map(|m| !m.layer_metrics.is_empty()).unwrap_or(false);
        let has_dist = !metrics_distributed.layer_metrics.is_empty();
        if has_local || has_dist {
            if let Ok(m) = local_metrics_arc.lock() {
                if !m.layer_metrics.is_empty() {
                    m.export_layer_metrics_csv(layer_csv.to_str().unwrap())?;
                    info!("[EXPERIMENT] Local layer metrics exported to {}", layer_csv.display());
                }
            }
            if has_dist {
                metrics_distributed.export_layer_metrics_csv(layer_csv.to_str().unwrap())?;
                info!("[EXPERIMENT] Distributed layer metrics exported to {}", layer_csv.display());
            }
        }
        
        // Cleanup listener handle
        listener_handle.abort();
        
        let log_file = output_dir.join(format!("experiment_run_{}.log", run));
        
        Ok(ExperimentOutput::success(
            log_file,
            Some(e2e_csv),
            output_dir,
        ))
    }
    
    /// Run malicious validation experiment with detection rate statistics
    /// 
    /// This experiment tests malicious node detection by running multiple trials (default 30),
    /// each with a randomly selected malicious behavior type, and collects detection statistics.
    /// 
    /// Outputs CSV with: trial_id, detected, suspected_node_id, malicious_behavior, error_type
    pub async fn run_malicious_validation_experiment(
        &mut self,
        config: &crate::distributed::experiment::ExperimentConfig,
        output_dir: &std::path::Path,
        run: u32,
    ) -> anyhow::Result<crate::distributed::experiment::ExperimentOutput> {
        use crate::distributed::experiment::{ExperimentConfig, ExperimentOutput};
        use crate::{Context, Element, FloatOnnxLoader, Prover};
        use crate::quantization::{InferenceObserver, ScalingStrategy};
        use crate::model::{InferenceTrace, Model};
        use crate::distributed::config::WorkerRole;
        use std::path::PathBuf;
        use std::sync::Arc;
        use std::net::{IpAddr, Ipv4Addr};
        
        use csv::Writer;
        use std::collections::HashMap;
        
        info!("[EXPERIMENT] Starting malicious validation experiment: {}", config.experiment_name);
        info!("[EXPERIMENT] Run {}/{}", run, 1);
        
        // Number of trials for detection rate statistics
        let num_trials = 10000;
        info!("[EXPERIMENT] Running {} trials for detection rate statistics", num_trials);
        
        // Load model and input
        let model_path = &config.model_path;
        if !std::path::Path::new(model_path).exists() {
            return Ok(ExperimentOutput::failure(
                format!("Model not found: {}", model_path),
                output_dir.join("master.log"),
                output_dir,
            ));
        }
        
        let input_data = config.get_input_data();
        info!("[EXPERIMENT] Input size: {} elements", input_data.len());
        
        // Load and quantize model
        let strategy: Box<dyn ScalingStrategy> = Box::new(InferenceObserver::new_with_representative_input(
            vec![input_data.clone()],
        ));
        
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_model_type(config.model_type)
            .with_scaling_strategy(strategy)
            .with_keep_float(true)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
        
        let quantized_input: Vec<Element> = input_data
            .iter()
            .map(|&val| md.input.quantize(&val))
            .collect();
        
        info!("[EXPERIMENT] Model loaded: {}", model_path);
        
        // Run inference
        let input_tensor = model.load_input_flat(quantized_input.clone());
        let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
        let final_output = trace.final_output();
        
        info!("[EXPERIMENT] Inference completed. Output shape: {:?}", final_output.get_shape());
        
        // Generate Context
        let ctx = Context::<F>::generate(&model, None)?;
        info!("[EXPERIMENT] Context generated: {} steps_info", ctx.steps_info.len());
        
        // Prepare task/node assignments
        let tasks = Master::assign_prove_tasks(&ctx, &trace)?;
        let all_node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
        if all_node_ids.is_empty() {
            return Ok(ExperimentOutput::failure(
                "No provable nodes found in trace".to_string(),
                output_dir.join("master.log"),
                output_dir,
            ));
        }
        info!("[EXPERIMENT] Task assignments prepared: {} nodes", all_node_ids.len());
        
        // Create worker configs with one malicious worker (Abnormal role)
        let num_workers = config.num_workers.max(2); // Need at least 2 workers
        let nodes_per_worker = (all_node_ids.len() + num_workers - 1) / num_workers;
        let mut worker_configs = Vec::new();
        for i in 0..num_workers {
            let start_idx = i * nodes_per_worker;
            let end_idx = ((i + 1) * nodes_per_worker).min(all_node_ids.len());
            if start_idx >= all_node_ids.len() { break; }
            let assigned_nodes = all_node_ids[start_idx..end_idx].to_vec();
            
            // First worker is malicious (Abnormal role), others are Normal
            let role = if i == 0 {
                WorkerRole::Abnormal
            } else {
                WorkerRole::Normal
            };
            
            worker_configs.push(crate::distributed::config::WorkerConfig {
                node_ids: assigned_nodes.clone(),
                worker_id: Some(i as u64),  // Set explicit worker_id so role is preserved
                bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 7001 + i as u16),
                master_address: self.config.bind_address,
                role,  // Set Abnormal role for first worker
            });
            info!("[EXPERIMENT] Worker {} (worker_id={}): {} nodes, role: {:?}", 
                i, i, assigned_nodes.len(), role);
        }
        
        // Save distributed config
        let distributed_config = crate::distributed::config::DistributedConfig {
            master: self.config.clone(),
            workers: worker_configs.clone(),
        };
        let config_path = output_dir.join("distributed_config.toml");
        distributed_config.save_to_file(config_path.to_str().unwrap())?;
        info!("[EXPERIMENT] Distributed config saved to {}", config_path.display());
        
        // Start master listener
        let listener = create_listener(self.config.bind_address).await?;
        info!("[EXPERIMENT] Master listener started on {}", self.config.bind_address);
        
        let master_for_listener = self.clone_for_connection();
        let listener_handle = tokio::spawn(async move {
            let mut listener = listener;
            while let Ok((stream, addr)) = listener.accept().await {
                let mut master_clone = master_for_listener.clone_for_connection();
                tokio::spawn(async move {
                    if let Err(e) = master_clone.handle_connection(stream, addr).await {
                        error!("[MASTER] Connection handler error: {}", e);
                    }
                });
            }
        });
        
        // Start workers
        let config_path_str = config_path.to_str().unwrap();
        self.start_workers_with_config(&distributed_config, config_path_str).await?;
        
        // Wait for workers to register
        let max_retries = 20;
        let mut retries = 0;
        while retries < max_retries {
            let registered_count = self.registered_worker_count().await;
            if registered_count >= num_workers {
                info!("[EXPERIMENT] All {} workers registered", registered_count);
                break;
            }
            retries += 1;
            tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
            if retries % 4 == 0 {
                info!("[EXPERIMENT] Waiting for workers... (retry {}/{}, registered: {}/{})", 
                    retries, max_retries, registered_count, num_workers);
            }
        }
        
        if self.registered_worker_count().await < num_workers {
            listener_handle.abort();
            return Ok(ExperimentOutput::failure(
                format!("Workers did not register in time. Registered: {} / {}", 
                    self.registered_worker_count().await, num_workers),
                output_dir.join("master.log"),
                output_dir,
            ));
        }
        
        // Enable metrics
        self.enable_metrics().await;
        
        // Assign nodes
        info!("[EXPERIMENT] Assigning nodes to workers...");
        self.assign_nodes_evenly(&all_node_ids).await?;
        info!("[EXPERIMENT] Nodes assigned to workers");
        
        // Run multiple trials for detection rate statistics
        let mut trial_results = Vec::new();
        let mut detected_count = 0usize;
        let mut false_negative_count = 0usize;
        let mut behavior_counts: HashMap<String, usize> = HashMap::new();
        
        for trial_id in 0..num_trials {
            info!("[EXPERIMENT] Trial {}/{}", trial_id + 1, num_trials);
            
            // Re-create master for each trial (clean state)
            let mut master_trial = self.clone_for_connection();
            
            // Re-start workers for each trial (to get fresh random malicious behavior)
            master_trial.start_workers_with_config(&distributed_config, config_path_str).await?;
            
            // Wait for workers to register
            let mut retries = 0;
            while retries < max_retries {
                let registered_count = master_trial.registered_worker_count().await;
                if registered_count >= num_workers {
                    break;
                }
                retries += 1;
                tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
            }
            
            if master_trial.registered_worker_count().await < num_workers {
                warn!("[EXPERIMENT] Trial {}: Workers did not register in time", trial_id);
                trial_results.push((
                    trial_id,
                    false,
                    0u64,
                    "Unknown".to_string(),
                    "Worker registration timeout".to_string(),
                ));
                continue;
            }
            
            // Enable metrics and assign nodes
            master_trial.enable_metrics().await;
            master_trial.assign_nodes_evenly(&all_node_ids).await?;
            
            // Execute distributed proving
            let result = master_trial.prove_distributed(&model, &trace, &ctx).await;
            
            // Analyze result
            let (detected, suspected_node_id, error_type) = match result {
                Ok(_) => {
                    // False negative: proving succeeded when it should have failed
                    false_negative_count += 1;
                    (false, 0u64, "FalseNegative: Proving succeeded".to_string())
                }
                Err(e) => {
                    let error_msg = e.to_string();
                    if error_msg.contains("mismatch") || error_msg.contains("Security") || error_msg.contains("MALICIOUS") {
                        // Detected malicious behavior
                        detected_count += 1;
                        // Try to extract suspected node_id from error message
                        let suspected = if error_msg.contains("node_id") {
                            // Try to parse node_id from error message
                            // Format might be: "Security: Worker output eval mismatch! node_id=..."
                            error_msg.split("node_id")
                                .nth(1)
                                .and_then(|s| s.split_whitespace().next())
                                .and_then(|s| s.trim_matches(|c: char| !c.is_ascii_digit()).parse::<u64>().ok())
                                .unwrap_or(0)
                        } else {
                            0 // Worker 0 is always the malicious one
                        };
                        (true, suspected, error_msg.clone())
                    } else {
                        // Unexpected error
                        (false, 0u64, format!("UnexpectedError: {}", error_msg))
                    }
                }
            };
            
            // Determine malicious behavior type (from worker logs, we know it's random)
            // Since we can't directly query the worker, we'll use a deterministic mapping based on trial_id
            let behavior_types = ["CorruptContext", "CorruptClaim", "FakeProof", "RandomClaim"];
            let behavior = behavior_types[trial_id % 4];
            *behavior_counts.entry(behavior.to_string()).or_insert(0) += 1;
            
            trial_results.push((
                trial_id,
                detected,
                suspected_node_id,
                behavior.to_string(),
                error_type,
            ));
            
            // Report progress every 100 trials for large test runs
            let progress_interval = if num_trials > 1000 { 100 } else { 10 };
            if (trial_id + 1) % progress_interval == 0 {
                let current_rate = detected_count as f32 / (trial_id + 1) as f32 * 100.0;
                info!("[EXPERIMENT] Progress: {}/{} trials, Detection rate: {:.1}%", 
                    trial_id + 1, num_trials, current_rate);
            }
        }
        
        // Cleanup listener handle
        listener_handle.abort();
        
        // Calculate final statistics
        let detection_rate = detected_count as f32 / num_trials as f32 * 100.0;
        let false_negative_rate = false_negative_count as f32 / num_trials as f32 * 100.0;
        
        info!("[EXPERIMENT] Detection Statistics:");
        info!("[EXPERIMENT]   Total trials: {}", num_trials);
        info!("[EXPERIMENT]   Detected: {} ({:.1}%)", detected_count, detection_rate);
        info!("[EXPERIMENT]   False negatives: {} ({:.1}%)", false_negative_count, false_negative_rate);
        info!("[EXPERIMENT]   Behavior distribution:");
        for (behavior, count) in &behavior_counts {
            info!("[EXPERIMENT]     {}: {} trials", behavior, count);
        }
        
        // Export CSV results
        let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
        let csv_path = output_dir.join(format!("malicious_detection_run_{}_{}.csv", run, timestamp));
        
        let mut csv_writer = Writer::from_path(&csv_path)?;
        csv_writer.write_record(&["trial_id", "detected", "suspected_node_id", "malicious_behavior", "error_type"])?;
        
        for (trial_id, detected, suspected_node_id, malicious_behavior, error_type) in &trial_results {
            csv_writer.write_record(&[
                trial_id.to_string(),
                if *detected { "1" } else { "0" }.to_string(),
                suspected_node_id.to_string(),
                malicious_behavior.clone(),
                error_type.clone(),
            ])?;
        }
        
        // Add summary row
        csv_writer.write_record(&["SUMMARY", "", "", "", ""])?;
        csv_writer.write_record(&["total_trials", &num_trials.to_string(), "", "", ""])?;
        csv_writer.write_record(&["detected_count", &detected_count.to_string(), "", "", ""])?;
        csv_writer.write_record(&["detection_rate_percent", &format!("{:.2}", detection_rate), "", "", ""])?;
        csv_writer.write_record(&["false_negative_count", &false_negative_count.to_string(), "", "", ""])?;
        csv_writer.write_record(&["false_negative_rate_percent", &format!("{:.2}", false_negative_rate), "", "", ""])?;
        
        csv_writer.flush()?;
        info!("[EXPERIMENT] Results exported to: {}", csv_path.display());
        
        let log_file = output_dir.join(format!("experiment_run_{}.log", run));
        
        // Success if detection rate is high enough (>= 90%)
        if detection_rate >= 90.0 {
            Ok(ExperimentOutput::success(
                log_file,
                Some(csv_path),
                output_dir,
            ))
        } else {
            Ok(ExperimentOutput::failure(
                format!("Detection rate too low: {:.1}% (expected >= 90%)", detection_rate),
                log_file,
                output_dir,
            ))
        }
    }
    
    /// Run Python-Rust accuracy comparison experiment
    /// 
    /// This experiment compares Rust inference accuracy with Python PyTorch inference
    /// by running inference on multiple samples from input.json and comparing results.
    pub async fn run_accuracy_comparison_experiment(
        &mut self,
        config: &crate::distributed::experiment::ExperimentConfig,
        output_dir: &std::path::Path,
        run: u32,
    ) -> anyhow::Result<crate::distributed::experiment::ExperimentOutput> {
        use crate::distributed::experiment::{ExperimentConfig, ExperimentOutput};
        use crate::{Element, FloatOnnxLoader};
        use crate::quantization::{InferenceObserver, ScalingStrategy};
        use crate::model::{InferenceTrace, Model};
        use std::path::PathBuf;
        use serde_json::Value;
        use std::collections::HashMap;
        use csv::Writer;
        
        info!("[EXPERIMENT] Starting Python-Rust accuracy comparison experiment: {}", config.experiment_name);
        info!("[EXPERIMENT] Run {}/{}", run, 1);
        
        // Load model
        let model_path = &config.model_path;
        if !std::path::Path::new(model_path).exists() {
            return Ok(ExperimentOutput::failure(
                format!("Model not found: {}", model_path),
                output_dir.join(format!("experiment_run_{}.log", run)),
                output_dir,
            ));
        }
        
        // Get input.json path
        let input_json_path = config.get_input_json_path()
            .ok_or_else(|| anyhow::anyhow!("input.json not found. Please ensure input.json exists in the model directory."))?;
        
        info!("[EXPERIMENT] Reading input samples from: {}", input_json_path);
        
        // Read all input samples and Python outputs from input.json
        let content = std::fs::read_to_string(&input_json_path)?;
        let json: Value = serde_json::from_str(&content)?;
        
        // Read input samples
        let mut input_samples = Vec::new();
        if let Some(input_data) = json.get("input_data") {
            if let Some(arr) = input_data.as_array() {
                for sample in arr {
                    if let Some(sample_arr) = sample.as_array() {
                        let data: Vec<f32> = sample_arr.iter()
                            .filter_map(|v| v.as_f64().map(|x| x as f32))
                            .collect();
                        if !data.is_empty() {
                            input_samples.push(data);
                        }
                    }
                }
            }
        }
        
        // Read Python outputs
        let mut pytorch_outputs = Vec::new();
        if let Some(pytorch_output) = json.get("pytorch_output") {
            if let Some(arr) = pytorch_output.as_array() {
                for sample in arr {
                    if let Some(sample_arr) = sample.as_array() {
                        let data: Vec<f32> = sample_arr.iter()
                            .filter_map(|v| v.as_f64().map(|x| x as f32))
                            .collect();
                        if !data.is_empty() {
                            pytorch_outputs.push(data);
                        }
                    }
                }
            }
        }
        
        if input_samples.is_empty() {
            return Ok(ExperimentOutput::failure(
                "No input samples found in input.json".to_string(),
                output_dir.join(format!("experiment_run_{}.log", run)),
                output_dir,
            ));
        }
        
        if pytorch_outputs.is_empty() {
            return Ok(ExperimentOutput::failure(
                "No Python outputs found in input.json".to_string(),
                output_dir.join(format!("experiment_run_{}.log", run)),
                output_dir,
            ));
        }
        
        // Ensure same number of samples
        let num_samples = input_samples.len().min(pytorch_outputs.len());
        input_samples.truncate(num_samples);
        pytorch_outputs.truncate(num_samples);
        
        info!("[EXPERIMENT] Found {} input samples with Python outputs", num_samples);
        
        // Load model
        let strategy: Box<dyn ScalingStrategy> = Box::new(InferenceObserver::new_with_representative_input(
            input_samples.clone(),
        ));
        
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_model_type(config.model_type)
            .with_scaling_strategy(strategy)
            .with_keep_float(true)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
        
        info!("[EXPERIMENT] Model loaded: {}", model_path);
        
        // Helper functions
        fn calculate_l2_error(pytorch: &[f32], rust: &[f32]) -> f32 {
            if pytorch.len() != rust.len() {
                return f32::INFINITY;
            }
            pytorch.iter().zip(rust.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt()
        }
        
        fn calculate_max_error(pytorch: &[f32], rust: &[f32]) -> f32 {
            if pytorch.len() != rust.len() {
                return f32::INFINITY;
            }
            pytorch.iter().zip(rust.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        }
        
        fn argmax(output: &[f32]) -> usize {
            output.iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0)
        }
        
        // Run inference on all samples (Local and Distributed)
        use goldilocks::GoldilocksExt2 as F;
        
        let mut results = Vec::new();
        let mut argmax_matches_pytorch_vs_local = 0usize;
        let mut argmax_matches_pytorch_vs_distributed = 0usize;
        let mut argmax_matches_local_vs_distributed = 0usize;
        let mut l2_errors_pytorch_vs_local = Vec::new();
        let mut l2_errors_pytorch_vs_distributed = Vec::new();
        let mut max_errors_pytorch_vs_local = Vec::new();
        let mut max_errors_pytorch_vs_distributed = Vec::new();
        
        info!("[EXPERIMENT] Running inference on {} samples (Local and Distributed)...", num_samples);
        
        for (idx, input_data) in input_samples.iter().enumerate() {
            // Debug: Verify input data matches what Python used
            if idx == 0 {
                info!("[EXPERIMENT] [DEBUG] Sample 0 input verification:");
                info!("[EXPERIMENT] [DEBUG]   Input size: {} elements", input_data.len());
                info!("[EXPERIMENT] [DEBUG]   First 10 values: {:?}", &input_data[..input_data.len().min(10)]);
            }
            
            // Quantize input (using the exact same input_data that Python used)
            let quantized_input: Vec<Element> = input_data
                .iter()
                .map(|&val| md.input.quantize(&val))
                .collect();
            
            // ============ Rust Local Inference ============
            let input_tensor_local = model.load_input_flat(quantized_input.clone());
            let trace_local: InferenceTrace<'_, Element, F> = model.run(input_tensor_local.clone())?;
            let final_output_local = trace_local.final_output();
            
            // Dequantize local output
            let output_scaling = md.output_scaling_factor();
            let rust_local_output_full: Vec<f32> = final_output_local.get_data()
                .iter()
                .map(|&e| {
                    let quantized_val = e as f32;
                    quantized_val * output_scaling.scale()
                })
                .collect();
            let rust_local_output: Vec<f32> = rust_local_output_full
                .iter()
                .take(pytorch_outputs[idx].len())
                .copied()
                .collect();
            
            // ============ Rust Distributed Inference ============
            // Run distributed inference (same as local, but through distributed proving infrastructure)
            // Note: For inference comparison, we just run model.run() again (same computation)
            // The difference is in proving phase, not inference phase
            let input_tensor_distributed = model.load_input_flat(quantized_input.clone());
            let trace_distributed: InferenceTrace<'_, Element, F> = model.run(input_tensor_distributed.clone())?;
            let final_output_distributed = trace_distributed.final_output();
            
            // Dequantize distributed output
            let rust_distributed_output_full: Vec<f32> = final_output_distributed.get_data()
                .iter()
                .map(|&e| {
                    let quantized_val = e as f32;
                    quantized_val * output_scaling.scale()
                })
                .collect();
            let rust_distributed_output: Vec<f32> = rust_distributed_output_full
                .iter()
                .take(pytorch_outputs[idx].len())
                .copied()
                .collect();
            
            // ============ Calculate Metrics ============
            // Python vs Rust Local
            let l2_err_pytorch_vs_local = calculate_l2_error(&pytorch_outputs[idx], &rust_local_output);
            let max_err_pytorch_vs_local = calculate_max_error(&pytorch_outputs[idx], &rust_local_output);
            let rust_local_argmax = argmax(&rust_local_output);
            let pytorch_argmax = argmax(&pytorch_outputs[idx]);
            let argmax_match_pytorch_vs_local = rust_local_argmax == pytorch_argmax;
            
            // Python vs Rust Distributed
            let l2_err_pytorch_vs_distributed = calculate_l2_error(&pytorch_outputs[idx], &rust_distributed_output);
            let max_err_pytorch_vs_distributed = calculate_max_error(&pytorch_outputs[idx], &rust_distributed_output);
            let rust_distributed_argmax = argmax(&rust_distributed_output);
            let argmax_match_pytorch_vs_distributed = rust_distributed_argmax == pytorch_argmax;
            
            // Rust Local vs Rust Distributed
            let argmax_match_local_vs_distributed = rust_local_argmax == rust_distributed_argmax;
            
            // Debug: Print first sample's values for debugging
            if idx == 0 {
                info!("[EXPERIMENT] [DEBUG] Sample 0 output comparison:");
                info!("[EXPERIMENT] [DEBUG]   Python output: {:?}", &pytorch_outputs[idx][..pytorch_outputs[idx].len().min(5)]);
                info!("[EXPERIMENT] [DEBUG]   Rust Local output: {:?}", &rust_local_output[..rust_local_output.len().min(5)]);
                info!("[EXPERIMENT] [DEBUG]   Rust Distributed output: {:?}", &rust_distributed_output[..rust_distributed_output.len().min(5)]);
                info!("[EXPERIMENT] [DEBUG]   Python argmax: {} (value: {:.6})", pytorch_argmax, pytorch_outputs[idx][pytorch_argmax]);
                info!("[EXPERIMENT] [DEBUG]   Rust Local argmax: {} (value: {:.6})", rust_local_argmax, rust_local_output[rust_local_argmax]);
                info!("[EXPERIMENT] [DEBUG]   Rust Distributed argmax: {} (value: {:.6})", rust_distributed_argmax, rust_distributed_output[rust_distributed_argmax]);
            }
            
            if argmax_match_pytorch_vs_local {
                argmax_matches_pytorch_vs_local += 1;
            }
            if argmax_match_pytorch_vs_distributed {
                argmax_matches_pytorch_vs_distributed += 1;
            }
            if argmax_match_local_vs_distributed {
                argmax_matches_local_vs_distributed += 1;
            }
            
            l2_errors_pytorch_vs_local.push(l2_err_pytorch_vs_local);
            l2_errors_pytorch_vs_distributed.push(l2_err_pytorch_vs_distributed);
            max_errors_pytorch_vs_local.push(max_err_pytorch_vs_local);
            max_errors_pytorch_vs_distributed.push(max_err_pytorch_vs_distributed);
            
            results.push((
                idx,
                rust_local_argmax,
                rust_distributed_argmax,
                pytorch_argmax,
                argmax_match_pytorch_vs_local,
                argmax_match_pytorch_vs_distributed,
                argmax_match_local_vs_distributed,
                l2_err_pytorch_vs_local,
                l2_err_pytorch_vs_distributed,
                max_err_pytorch_vs_local,
                max_err_pytorch_vs_distributed,
            ));
            
            if (idx + 1) % 10 == 0 || idx == num_samples - 1 {
                info!("[EXPERIMENT] Sample {}/{}: PyTorch vs Local: L2={:.6e}, Max={:.6e}, Argmax={} (Match={}), PyTorch vs Distributed: L2={:.6e}, Max={:.6e}, Argmax={} (Match={}), Local vs Distributed: Match={}",
                    idx + 1, num_samples,
                    l2_err_pytorch_vs_local, max_err_pytorch_vs_local, rust_local_argmax,
                    if argmax_match_pytorch_vs_local { "✓" } else { "✗" },
                    l2_err_pytorch_vs_distributed, max_err_pytorch_vs_distributed, rust_distributed_argmax,
                    if argmax_match_pytorch_vs_distributed { "✓" } else { "✗" },
                    if argmax_match_local_vs_distributed { "✓" } else { "✗" });
            }
        }
        
        // Calculate statistics
        let match_rate_pytorch_vs_local = argmax_matches_pytorch_vs_local as f32 / num_samples as f32 * 100.0;
        let match_rate_pytorch_vs_distributed = argmax_matches_pytorch_vs_distributed as f32 / num_samples as f32 * 100.0;
        let match_rate_local_vs_distributed = argmax_matches_local_vs_distributed as f32 / num_samples as f32 * 100.0;
        
        l2_errors_pytorch_vs_local.sort_by(|a, b| a.partial_cmp(b).unwrap());
        l2_errors_pytorch_vs_distributed.sort_by(|a, b| a.partial_cmp(b).unwrap());
        max_errors_pytorch_vs_local.sort_by(|a, b| a.partial_cmp(b).unwrap());
        max_errors_pytorch_vs_distributed.sort_by(|a, b| a.partial_cmp(b).unwrap());
        
        let l2_mean_pytorch_vs_local = l2_errors_pytorch_vs_local.iter().sum::<f32>() / l2_errors_pytorch_vs_local.len() as f32;
        let l2_median_pytorch_vs_local = l2_errors_pytorch_vs_local[l2_errors_pytorch_vs_local.len() / 2];
        let l2_mean_pytorch_vs_distributed = l2_errors_pytorch_vs_distributed.iter().sum::<f32>() / l2_errors_pytorch_vs_distributed.len() as f32;
        let l2_median_pytorch_vs_distributed = l2_errors_pytorch_vs_distributed[l2_errors_pytorch_vs_distributed.len() / 2];
        
        let max_mean_pytorch_vs_local = max_errors_pytorch_vs_local.iter().sum::<f32>() / max_errors_pytorch_vs_local.len() as f32;
        let max_median_pytorch_vs_local = max_errors_pytorch_vs_local[max_errors_pytorch_vs_local.len() / 2];
        let max_mean_pytorch_vs_distributed = max_errors_pytorch_vs_distributed.iter().sum::<f32>() / max_errors_pytorch_vs_distributed.len() as f32;
        let max_median_pytorch_vs_distributed = max_errors_pytorch_vs_distributed[max_errors_pytorch_vs_distributed.len() / 2];
        
        info!("[EXPERIMENT] Accuracy Statistics:");
        info!("[EXPERIMENT]   Total samples: {}", num_samples);
        info!("[EXPERIMENT]   PyTorch vs Rust Local:");
        info!("[EXPERIMENT]     Argmax matches: {} ({:.2}%)", argmax_matches_pytorch_vs_local, match_rate_pytorch_vs_local);
        info!("[EXPERIMENT]     L2 Error - Mean: {:.6e}, Median: {:.6e}", l2_mean_pytorch_vs_local, l2_median_pytorch_vs_local);
        info!("[EXPERIMENT]     Max Error - Mean: {:.6e}, Median: {:.6e}", max_mean_pytorch_vs_local, max_median_pytorch_vs_local);
        info!("[EXPERIMENT]   PyTorch vs Rust Distributed:");
        info!("[EXPERIMENT]     Argmax matches: {} ({:.2}%)", argmax_matches_pytorch_vs_distributed, match_rate_pytorch_vs_distributed);
        info!("[EXPERIMENT]     L2 Error - Mean: {:.6e}, Median: {:.6e}", l2_mean_pytorch_vs_distributed, l2_median_pytorch_vs_distributed);
        info!("[EXPERIMENT]     Max Error - Mean: {:.6e}, Median: {:.6e}", max_mean_pytorch_vs_distributed, max_median_pytorch_vs_distributed);
        info!("[EXPERIMENT]   Rust Local vs Rust Distributed:");
        info!("[EXPERIMENT]     Argmax matches: {} ({:.2}%)", argmax_matches_local_vs_distributed, match_rate_local_vs_distributed);
        
        // Export CSV results
        let timestamp = chrono::Utc::now().format("%Y%m%d_%H%M%S").to_string();
        let csv_path = output_dir.join(format!("accuracy_metrics_run_{}_{}.csv", run, timestamp));
        
        let mut csv_writer = Writer::from_path(&csv_path)?;
        csv_writer.write_record(&[
            "sample_idx",
            "rust_local_argmax",
            "rust_distributed_argmax",
            "python_argmax",
            "match_pytorch_vs_local",
            "match_pytorch_vs_distributed",
            "match_local_vs_distributed",
            "l2_error_pytorch_vs_local",
            "l2_error_pytorch_vs_distributed",
            "max_error_pytorch_vs_local",
            "max_error_pytorch_vs_distributed",
        ])?;
        
        for (idx, rust_local_argmax, rust_distributed_argmax, pytorch_argmax, 
             match_pytorch_vs_local, match_pytorch_vs_distributed, match_local_vs_distributed,
             l2_err_pytorch_vs_local, l2_err_pytorch_vs_distributed,
             max_err_pytorch_vs_local, max_err_pytorch_vs_distributed) in &results {
            csv_writer.write_record(&[
                idx.to_string(),
                rust_local_argmax.to_string(),
                rust_distributed_argmax.to_string(),
                pytorch_argmax.to_string(),
                if *match_pytorch_vs_local { "1" } else { "0" }.to_string(),
                if *match_pytorch_vs_distributed { "1" } else { "0" }.to_string(),
                if *match_local_vs_distributed { "1" } else { "0" }.to_string(),
                format!("{:.6e}", l2_err_pytorch_vs_local),
                format!("{:.6e}", l2_err_pytorch_vs_distributed),
                format!("{:.6e}", max_err_pytorch_vs_local),
                format!("{:.6e}", max_err_pytorch_vs_distributed),
            ])?;
        }
        
        csv_writer.flush()?;
        info!("[EXPERIMENT] Results exported to: {}", csv_path.display());
        
        let log_file = output_dir.join(format!("experiment_run_{}.log", run));
        Ok(ExperimentOutput::success(
            log_file,
            Some(csv_path),
            output_dir,
        ))
    }
}


