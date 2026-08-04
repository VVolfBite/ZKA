use anyhow::{Context as AnyhowContext, Result};
use std::net::SocketAddr;
use tokio::{
    net::TcpStream,
    time::{Duration, interval},
};
use tracing::{debug, info, warn};

use crate::distributed::{
    config::{WorkerConfig, WorkerRole},
    connection::Transport,
    logging::WorkerLogWriter,
    message::{IntermediateProveData, Message},
};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::{Mutex, mpsc};
// TODO: Re-enable when metrics are fully implemented
// use crate::distributed::metrics;

/// 恶意行为类型
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaliciousBehavior {
    /// 1. 修改ctx - 恶意推理
    CorruptContext,
    /// 2. 修改claim评估值 - 简化推理
    CorruptClaim,
    /// 3. 使用随机ctx做证明 - 伪造证明
    FakeProof,
    /// 4. 产生随机claim - 不遵从协议
    RandomClaim,
}

/// MODIFIED: Cached payload for staged tasks
/// IMPORTANT: No Clone trait - payloads are consumed via remove(), not cloned
#[derive(Debug)]
struct StagedPayload {
    task_id: u64,
    node_id: u64,
    layer_ctx: Vec<u8>,
    input: Vec<u8>,
    output: Vec<u8>,
    layer_type: String,
    dense_layer_data: Option<Vec<u8>>,
    conv_layer_data: Option<Vec<u8>>,
    unpadded_output_shape: Option<Vec<u8>>,
    conv_data: Option<Vec<u8>>,
}

/// Worker node: receives tasks, executes proof computations, returns intermediate results to Master
pub struct Worker {
    config: WorkerConfig,
    worker_id: Option<u64>,
    log_writer: Option<WorkerLogWriter>,
    /// Cache for staged task payloads (key = node_id)
    staged_tasks: Arc<Mutex<HashMap<u64, StagedPayload>>>,
}

impl Worker {
    pub fn new(config: WorkerConfig) -> Self {
        Self {
            config,
            worker_id: None,
            log_writer: None,
            staged_tasks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn new_with_log_writer(config: WorkerConfig, log_writer: WorkerLogWriter) -> Self {
        Self {
            config,
            worker_id: None,
            log_writer: Some(log_writer),
            staged_tasks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn write_log(&self, message: &str) {
        if let Some(ref writer) = self.log_writer {
            let _ = writer.write(message);
        }
    }

    pub async fn start(&mut self) -> Result<()> {
        println!(
            "[WORKER] Starting worker, connecting to master at {}, role: {:?}",
            self.config.master_address, self.config.role
        );
        self.write_log(&format!(
            "[WORKER] Starting worker, connecting to master at {}, role: {:?}",
            self.config.master_address, self.config.role
        ));

        // Connect to Master and register
        let stream = TcpStream::connect(self.config.master_address)
            .await
            .context("Failed to connect to master")?;

        // Set TCP keepalive for connection stability
        use crate::distributed::connection::set_tcp_keepalive;
        if let Err(e) = set_tcp_keepalive(&stream) {
            warn!("[WORKER] Failed to set TCP keepalive: {}", e);
        }

        // Split stream into read/write halves using Transport
        let (mut read_half, mut write_half) = stream.into_split();

        // Send registration message
        let register_msg = Message::Register {
            worker_id: self.config.worker_id,
            worker_address: self.config.bind_address.to_string(),
        };
        let (_frame_len_bytes, _ser_ms) =
            Transport::send_message(&mut write_half, &register_msg).await?;

        // Wait for registration acknowledgment
        let (msg, _frame_len_bytes) = Transport::recv_message(&mut read_half).await?;
        let worker_id = if let Message::RegisterAck { worker_id } = msg {
            self.worker_id = Some(worker_id);
            println!(
                "[WORKER] Registered with master, assigned worker_id={}",
                worker_id
            );
            self.write_log(&format!(
                "[WORKER] Registered with master, assigned worker_id={}",
                worker_id
            ));
            worker_id
        } else {
            return Err(anyhow::anyhow!("Unexpected response to registration"));
        };

        // Create mpsc channel for outgoing messages (bounded with 1024 capacity)
        let (outgoing_tx, mut outgoing_rx) = mpsc::channel::<Message>(1024);

        // Spawn writer task
        let writer_tx_clone = outgoing_tx.clone();
        tokio::spawn(async move {
            println!("[WORKER] Writer task started");
            while let Some(msg) = outgoing_rx.recv().await {
                match Transport::send_message(&mut write_half, &msg).await {
                    Ok((_frame_len_bytes, _ser_ms)) => {
                        // Frame length and serialization time available (for metrics if needed)
                        // Note: Only B/C phase messages are counted in Metrics V2
                    }
                    Err(e) => {
                        eprintln!("[WORKER] Writer task error: {}", e);
                        break;
                    }
                }
            }
            println!("[WORKER] Writer task ended");
        });

        // Start heartbeat task
        let heartbeat_tx = outgoing_tx.clone();
        let heartbeat_worker_id = worker_id;
        tokio::spawn(async move {
            let mut heartbeat_interval = interval(Duration::from_secs(5));
            let mut warned_full = false; // Track if we've warned about channel full
            loop {
                heartbeat_interval.tick().await;
                let heartbeat = Message::Heartbeat {
                    worker_id: heartbeat_worker_id,
                };
                match heartbeat_tx.try_send(heartbeat) {
                    Ok(_) => {
                        warned_full = false; // Reset warning flag on successful send
                    }
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        if !warned_full {
                            eprintln!(
                                "[WORKER] Heartbeat task: outgoing channel full, skipping heartbeat"
                            );
                            warned_full = true; // Only warn once per full state
                        }
                        // Skip this heartbeat, don't block
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => {
                        eprintln!("[WORKER] Heartbeat task: outgoing channel closed");
                        break;
                    }
                }
            }
        });

        // Main reader loop
        let staged_tasks_clone = self.staged_tasks.clone();
        let role = self.config.role.clone();
        loop {
            match Transport::recv_message(&mut read_half).await {
                Ok((msg, _frame_len_bytes)) => {
                    // Frame length available (for metrics if needed)
                    // Note: Only B/C phase messages are counted in Metrics V2
                    match self
                        .handle_message_with_spawn(
                            msg,
                            worker_id,
                            &outgoing_tx,
                            staged_tasks_clone.clone(),
                            role.clone(),
                        )
                        .await
                    {
                        Ok(should_exit) => {
                            if should_exit {
                                break;
                            }
                        }
                        Err(e) => {
                            eprintln!("[WORKER] Error handling message: {}", e);
                            self.write_log(&format!("[WORKER] Error handling message: {}", e));
                            break;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[WORKER] Reader error: {}", e);
                    self.write_log(&format!("[WORKER] Reader error: {}", e));
                    break;
                }
            }
        }

        Ok(())
    }

    /// Handle a single message, spawning compute tasks asynchronously
    async fn handle_message_with_spawn(
        &self,
        msg: Message,
        worker_id: u64,
        outgoing_tx: &mpsc::Sender<Message>,
        staged_tasks: Arc<Mutex<HashMap<u64, StagedPayload>>>,
        role: WorkerRole,
    ) -> Result<bool> {
        match msg {
            Message::HeartbeatAck => {
                // Heartbeat acknowledged
                Ok(false)
            }
            Message::StageProveTaskPayload {
                task_id,
                node_id,
                layer_ctx,
                input,
                output,
                layer_type,
                dense_layer_data,
                conv_layer_data,
                unpadded_output_shape,
                conv_data,
            } => {
                println!(
                    "[WORKER] Received StageProveTaskPayload for task_id={}, node_id={}",
                    task_id, node_id
                );

                // Calculate staged bytes before moving data
                let staged_bytes = layer_ctx.len()
                    + input.len()
                    + output.len()
                    + dense_layer_data.as_ref().map(|d| d.len()).unwrap_or(0)
                    + conv_layer_data.as_ref().map(|d| d.len()).unwrap_or(0)
                    + unpadded_output_shape.as_ref().map(|d| d.len()).unwrap_or(0)
                    + conv_data.as_ref().map(|d| d.len()).unwrap_or(0);

                // Store payload
                let payload = StagedPayload {
                    task_id,
                    node_id,
                    layer_ctx,
                    input,
                    output,
                    layer_type,
                    dense_layer_data,
                    conv_layer_data,
                    unpadded_output_shape,
                    conv_data,
                };
                staged_tasks.lock().await.insert(node_id, payload);

                // Send ack
                let ack = Message::StageAck {
                    task_id,
                    node_id,
                    success: true,
                    error: None,
                    staged_bytes,
                };
                // Critical message: use send().await to ensure delivery
                if let Err(e) = outgoing_tx.send(ack).await {
                    eprintln!(
                        "[WORKER] Failed to send StageAck for task {}: {}",
                        task_id, e
                    );
                }

                Ok(false)
            }
            Message::ExecuteProveTask {
                task_id,
                node_id,
                last_claim,
                previous_node_id,
            } => {
                println!(
                    "[WORKER] Received ExecuteProveTask for task_id={}, node_id={}",
                    task_id, node_id
                );

                // 🔥 FIX 1: Retrieve staged payload via remove (consume, not clone) to prevent memory explosion
                let payload_opt = staged_tasks.lock().await.remove(&node_id);

                if let Some(payload) = payload_opt {
                    println!(
                        "[WORKER] Retrieved staged payload via remove for node_id={}",
                        node_id
                    );

                    // Spawn compute task (DON'T BLOCK reader loop)
                    let tx_clone = outgoing_tx.clone();
                    let role_clone = role.clone();

                    tokio::spawn(async move {
                        use std::time::Instant;
                        println!(
                            "[WORKER] [COMPUTE] Starting computation for task_id={}, node_id={}, layer_type={}",
                            task_id, node_id, payload.layer_type
                        );

                        // Start timing and peak memory tracking
                        let compute_start = Instant::now();
                        let mut peak_tracker = crate::distributed::memory::PeakMemoryTracker::new();
                        let mut layer_sampler = crate::distributed::memory::MemorySampler::new();

                        if layer_sampler.is_enabled() {
                            layer_sampler.start();
                        } else {
                            // Checkpoint after deserialization (payload already deserialized in staging, but last_claim needs deserialization)
                            // Note: last_claim is already deserialized in compute_prove_task, so we checkpoint here
                            peak_tracker.checkpoint();
                        }

                        // Perform computation
                        let result = Self::compute_prove_task(
                            task_id,
                            node_id,
                            &last_claim,
                            &payload,
                            role_clone,
                        )
                        .await;

                        // Checkpoint after proving computation (if not using sampler)
                        // NOTE: Do NOT stop sampler here - we need to track memory through serialization
                        if !layer_sampler.is_enabled() {
                            peak_tracker.checkpoint();
                        }

                        // End timing
                        let worker_compute_ms = compute_start.elapsed().as_secs_f64() * 1000.0;
                        // NOTE: worker_memory_bytes will be updated after all serialization completes
                        // Do NOT stop sampler here - keep it running to capture serialization peak

                        println!(
                            "[WORKER] [COMPUTE] Completed task_id={} in {:.2}ms",
                            task_id, worker_compute_ms
                        );

                        // Send result
                        // Metrics V2: Measure serialization time for worker_ser_ms (C phase only)
                        let ser_start = std::time::Instant::now();
                        let response = match result {
                            Ok((intermediate_data, new_claim, malicious_info)) => {
                                // Extract malicious behavior info if present
                                let (malicious_behavior, malicious_seed) =
                                    if let Some((behavior, seed)) = malicious_info {
                                        (Some(format!("{:?}", behavior)), Some(seed))
                                    } else {
                                        (None, None)
                                    };

                                // 🔥 FIX 3: Serialize all data, fail explicitly on any error (no unwrap_or_default)
                                // Metrics V2: Measure serialization time for each field
                                let new_claim_ser_start = std::time::Instant::now();
                                let new_claim_bytes = match bincode::serialize(&new_claim) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        // Update peak memory before sending error (serialization attempt may have allocated memory)
                                        let error_worker_memory_bytes =
                                            if layer_sampler.is_enabled() {
                                                layer_sampler.stop()
                                            } else {
                                                peak_tracker.checkpoint();
                                                peak_tracker.peak()
                                            };
                                        eprintln!(
                                            "[WORKER] [COMPUTE] [SERIALIZATION-ERROR] Failed to serialize new_claim for task {}: {}",
                                            task_id, e
                                        );
                                        // Critical message: use send().await to ensure delivery
                                        if let Err(send_err) = tx_clone.send(Message::ProveTaskResult {
                                            task_id,
                                            node_id,
                                            new_claim: vec![],
                                            intermediate_data: vec![],
                                            commit_claims: vec![],
                                            witness_claims: vec![],
                                            layer_type: payload.layer_type.clone(),
                                            success: false,
                                            error: Some(format!("Serialization error (new_claim): {}", e)),
                                            previous_node_id,
                                            worker_compute_ms,
                                            worker_memory_bytes: error_worker_memory_bytes,
                                            worker_ser_ms: 0.0,  // Error case: no serialization time
                                            malicious_behavior: None,
                                            malicious_seed: None,
                                        }).await {
                                            eprintln!("[WORKER] [COMPUTE] Failed to send ProveTaskResult error for task {}: {}", task_id, send_err);
                                        }
                                        return;
                                    }
                                };
                                let new_claim_ser_ms =
                                    new_claim_ser_start.elapsed().as_secs_f64() * 1000.0;
                                // Checkpoint after new_claim serialization (if not using sampler)
                                // NOTE: Keep sampler running to capture all serialization peaks
                                if !layer_sampler.is_enabled() {
                                    peak_tracker.checkpoint();
                                }

                                let intermediate_data_ser_start = std::time::Instant::now();
                                let intermediate_data_bytes = match bincode::serialize(
                                    &intermediate_data,
                                ) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        // Update peak memory before sending error (serialization attempt may have allocated memory)
                                        let error_worker_memory_bytes =
                                            if layer_sampler.is_enabled() {
                                                layer_sampler.stop()
                                            } else {
                                                peak_tracker.checkpoint();
                                                peak_tracker.peak()
                                            };
                                        eprintln!(
                                            "[WORKER] [COMPUTE] [SERIALIZATION-ERROR] Failed to serialize intermediate_data for task {}: {}",
                                            task_id, e
                                        );
                                        // Critical message: use send().await to ensure delivery
                                        if let Err(send_err) = tx_clone.send(Message::ProveTaskResult {
                                            task_id,
                                            node_id,
                                            new_claim: vec![],
                                            intermediate_data: vec![],
                                            commit_claims: vec![],
                                            witness_claims: vec![],
                                            layer_type: payload.layer_type.clone(),
                                            success: false,
                                            error: Some(format!("Serialization error (intermediate_data): {}", e)),
                                            previous_node_id,
                                            worker_compute_ms,
                                            worker_memory_bytes: error_worker_memory_bytes,
                                            worker_ser_ms: new_claim_ser_ms,  // Partial: only new_claim serialized (protocol field)
                                            malicious_behavior: None,
                                            malicious_seed: None,
                                        }).await {
                                            eprintln!("[WORKER] [COMPUTE] Failed to send ProveTaskResult error for task {}: {}", task_id, send_err);
                                        }
                                        return;
                                    }
                                };
                                let intermediate_data_ser_ms =
                                    intermediate_data_ser_start.elapsed().as_secs_f64() * 1000.0;

                                let commit_claims_ser_start = std::time::Instant::now();
                                let commit_claims_bytes = match bincode::serialize(
                                    &intermediate_data.commit_claims,
                                ) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        // Update peak memory before sending error (serialization attempt may have allocated memory)
                                        let error_worker_memory_bytes =
                                            if layer_sampler.is_enabled() {
                                                layer_sampler.stop()
                                            } else {
                                                peak_tracker.checkpoint();
                                                peak_tracker.peak()
                                            };
                                        eprintln!(
                                            "[WORKER] [COMPUTE] [SERIALIZATION-ERROR] Failed to serialize commit_claims for task {}: {}",
                                            task_id, e
                                        );
                                        // Critical message: use send().await to ensure delivery
                                        if let Err(send_err) = tx_clone.send(Message::ProveTaskResult {
                                            task_id,
                                            node_id,
                                            new_claim: vec![],
                                            intermediate_data: vec![],
                                            commit_claims: vec![],
                                            witness_claims: vec![],
                                            layer_type: payload.layer_type.clone(),
                                            success: false,
                                            error: Some(format!("Serialization error (commit_claims): {}", e)),
                                            previous_node_id,
                                            worker_compute_ms,
                                            worker_memory_bytes: error_worker_memory_bytes,
                                            worker_ser_ms: new_claim_ser_ms,  // Partial: only new_claim serialized (intermediate_data excluded from metrics)
                                            malicious_behavior: None,
                                            malicious_seed: None,
                                        }).await {
                                            eprintln!("[WORKER] [COMPUTE] Failed to send ProveTaskResult error for task {}: {}", task_id, send_err);
                                        }
                                        return;
                                    }
                                };
                                let commit_claims_ser_ms =
                                    commit_claims_ser_start.elapsed().as_secs_f64() * 1000.0;
                                // Checkpoint after commit_claims serialization (if not using sampler)
                                // NOTE: Keep sampler running to capture all serialization peaks
                                if !layer_sampler.is_enabled() {
                                    peak_tracker.checkpoint();
                                }

                                let witness_claims_ser_start = std::time::Instant::now();
                                let witness_claims_bytes = match bincode::serialize(
                                    &intermediate_data.witness_claims,
                                ) {
                                    Ok(b) => b,
                                    Err(e) => {
                                        // Update peak memory before sending error (serialization attempt may have allocated memory)
                                        let error_worker_memory_bytes =
                                            if layer_sampler.is_enabled() {
                                                layer_sampler.stop()
                                            } else {
                                                peak_tracker.checkpoint();
                                                peak_tracker.peak()
                                            };
                                        eprintln!(
                                            "[WORKER] [COMPUTE] [SERIALIZATION-ERROR] Failed to serialize witness_claims for task {}: {}",
                                            task_id, e
                                        );
                                        // Critical message: use send().await to ensure delivery
                                        if let Err(send_err) = tx_clone.send(Message::ProveTaskResult {
                                            task_id,
                                            node_id,
                                            new_claim: vec![],
                                            intermediate_data: vec![],
                                            commit_claims: vec![],
                                            witness_claims: vec![],
                                            layer_type: payload.layer_type.clone(),
                                            success: false,
                                            error: Some(format!("Serialization error (witness_claims): {}", e)),
                                            previous_node_id,
                                            worker_compute_ms,
                                            worker_memory_bytes: error_worker_memory_bytes,
                                            worker_ser_ms: new_claim_ser_ms + commit_claims_ser_ms,  // Partial: new_claim + commit_claims (intermediate_data excluded from metrics)
                                            malicious_behavior: None,
                                            malicious_seed: None,
                                        }).await {
                                            eprintln!("[WORKER] [COMPUTE] Failed to send ProveTaskResult error for task {}: {}", task_id, send_err);
                                        }
                                        return;
                                    }
                                };
                                let witness_claims_ser_ms =
                                    witness_claims_ser_start.elapsed().as_secs_f64() * 1000.0;

                                // Metrics V2: Total serialization time for C phase (protocol fields only, excludes intermediate_data)
                                // Only count: new_claim, commit_claims, witness_claims (protocol overhead)
                                // Do NOT count: intermediate_data (excluded from network_ser_ms_C)
                                let worker_ser_ms =
                                    new_claim_ser_ms + commit_claims_ser_ms + witness_claims_ser_ms;

                                // Checkpoint after ALL serialization completes (if not using sampler)
                                // This ensures peak memory includes serialization phase
                                let worker_memory_bytes = if !layer_sampler.is_enabled() {
                                    peak_tracker.checkpoint();
                                    // Update worker_memory_bytes to peak after all serialization
                                    peak_tracker.peak()
                                } else {
                                    // Stop sampler and get peak after all serialization completes
                                    layer_sampler.stop()
                                };

                                Message::ProveTaskResult {
                                    task_id,
                                    node_id,
                                    new_claim: new_claim_bytes,
                                    intermediate_data: intermediate_data_bytes,
                                    commit_claims: commit_claims_bytes,
                                    witness_claims: witness_claims_bytes,
                                    layer_type: payload.layer_type.clone(),
                                    success: true,
                                    error: None,
                                    previous_node_id,
                                    worker_compute_ms,
                                    worker_memory_bytes,
                                    worker_ser_ms, /* Metrics V2: Total serialization time for C phase */
                                    malicious_behavior,
                                    malicious_seed,
                                }
                            }
                            Err(e) => {
                                // Update peak memory before sending error (compute may have allocated memory)
                                let error_worker_memory_bytes = if layer_sampler.is_enabled() {
                                    layer_sampler.stop()
                                } else {
                                    peak_tracker.checkpoint();
                                    peak_tracker.peak()
                                };
                                eprintln!("[WORKER] [COMPUTE] Task {} failed: {}", task_id, e);
                                Message::ProveTaskResult {
                                    task_id,
                                    node_id,
                                    new_claim: vec![],
                                    intermediate_data: vec![],
                                    commit_claims: vec![],
                                    witness_claims: vec![],
                                    layer_type: payload.layer_type.clone(),
                                    success: false,
                                    error: Some(format!("{}", e)),
                                    previous_node_id,
                                    worker_compute_ms: 0.0,
                                    worker_memory_bytes: error_worker_memory_bytes,
                                    worker_ser_ms: 0.0, // Error case: no serialization
                                    malicious_behavior: None,
                                    malicious_seed: None,
                                }
                            }
                        };

                        // Critical message: use send().await to ensure delivery
                        match tx_clone.send(response).await {
                            Ok(_) => {
                                println!("[WORKER] [COMPUTE] Result sent for task_id={}", task_id);
                            }
                            Err(e) => {
                                eprintln!(
                                    "[WORKER] [COMPUTE] Failed to send result for task {}: {}",
                                    task_id, e
                                );
                            }
                        }
                    });

                    Ok(false)
                } else {
                    eprintln!(
                        "[WORKER] No staged payload for node_id={} (already executed or never staged)",
                        node_id
                    );
                    // Send error immediately
                    let error_result = Message::ProveTaskResult {
                        task_id,
                        node_id,
                        new_claim: vec![],
                        intermediate_data: vec![],
                        commit_claims: vec![],
                        witness_claims: vec![],
                        layer_type: "Unknown".to_string(),
                        success: false,
                        error: Some(format!("No staged payload for node_id={}", node_id)),
                        previous_node_id,
                        worker_compute_ms: 0.0,
                        worker_memory_bytes: 0,
                        worker_ser_ms: 0.0, // Error case: no serialization
                        malicious_behavior: None,
                        malicious_seed: None,
                    };
                    // Critical message: use send().await to ensure delivery
                    if let Err(e) = outgoing_tx.send(error_result).await {
                        eprintln!(
                            "[WORKER] Failed to send ProveTaskResult error for task {}: {}",
                            task_id, e
                        );
                    }
                    Ok(false)
                }
            }
            Message::AssignProveTask { .. } => {
                // Legacy message type, not used in new architecture
                Err(anyhow::anyhow!(
                    "AssignProveTask not supported, use StageProveTaskPayload + ExecuteProveTask"
                ))
            }
            _ => {
                println!("[WORKER] Received unexpected message: {:?}", msg);
                Ok(false)
            }
        }
    }

    /// Compute prove task (static method for spawned tasks)
    async fn compute_prove_task(
        _task_id: u64,
        node_id: u64,
        last_claim_bytes: &[u8],
        payload: &StagedPayload,
        role: WorkerRole,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
        Option<(MaliciousBehavior, u64)>,
    )> {
        use goldilocks::GoldilocksExt2 as F;

        // Deserialize last_claim
        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;

        // Perform layer-specific computation
        let mut result = match payload.layer_type.as_str() {
            "Dense" => {
                Self::compute_dense_static(
                    node_id,
                    &payload.layer_ctx,
                    &last_claim,
                    &payload.input,
                    &payload.output,
                    payload.dense_layer_data.as_deref(),
                )
                .await
            }
            "Activation" => {
                Self::compute_activation_static(
                    node_id,
                    &payload.layer_ctx,
                    &last_claim,
                    &payload.input,
                    &payload.output,
                )
                .await
            }
            "Requant" => {
                Self::compute_requant_static(
                    node_id,
                    &payload.layer_ctx,
                    &last_claim,
                    &payload.input,
                    &payload.output,
                )
                .await
            }
            "Reshape" => Self::compute_reshape_static(node_id, &last_claim).await,
            "Convolution" | "SchoolBookConvolution" => {
                Self::compute_convolution_static(
                    node_id,
                    &payload.layer_ctx,
                    &last_claim,
                    &payload.output,
                    payload.conv_layer_data.as_deref(),
                    payload.unpadded_output_shape.as_deref(),
                    payload.conv_data.as_deref(),
                )
                .await
            }
            "Pooling" | "MaxPool" | "Maxpool" | "Maxpool2D" => {
                Self::compute_pooling_static(
                    node_id,
                    &payload.layer_ctx,
                    &last_claim,
                    &payload.input,
                    &payload.output,
                    &payload.layer_type,
                )
                .await
            }
            _ => Err(anyhow::anyhow!(
                "Unsupported layer type: {}",
                payload.layer_type
            )),
        }?;

        // Apply malicious behavior if Abnormal role and capture behavior info
        let malicious_info = if matches!(role, WorkerRole::Abnormal) {
            Self::apply_malicious_behavior_static(role, &mut result.0, &mut result.1)
        } else {
            None
        };

        Ok((result.0, result.1, malicious_info))
    }

    // Static computation methods (don't need &self)

    async fn compute_dense_static(
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim: &crate::Claim<goldilocks::GoldilocksExt2>,
        input_bytes: &[u8],
        output_bytes: &[u8],
        dense_layer_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as dense_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] [COMPUTE] Processing Dense layer for node_id={}",
            node_id
        );

        // Deserialize
        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        // Extract DenseCtx
        let dense_ctx = match &layer_ctx {
            LayerCtx::Dense(ctx) => ctx,
            _ => {
                return Err(anyhow::anyhow!(
                    "Expected Dense LayerCtx, got {:?}",
                    layer_ctx.variant_name()
                ));
            }
        };

        // Deserialize Dense layer
        let dense = if let Some(data) = dense_layer_data {
            bincode::deserialize::<crate::layers::dense::Dense<crate::Element>>(data)?
        } else {
            return Err(anyhow::anyhow!("Dense layer data is required"));
        };

        // Call proving function
        let intermediate_data = dense_proving::worker_prove_dense(
            &dense,
            last_claim.clone(),
            &input,
            &output,
            dense_ctx,
        )?;

        let next_claim = intermediate_data.next_claim.clone();
        Ok((intermediate_data, next_claim))
    }

    async fn compute_activation_static(
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim: &crate::Claim<goldilocks::GoldilocksExt2>,
        input_bytes: &[u8],
        output_bytes: &[u8],
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as activation_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] [COMPUTE] Processing Activation layer for node_id={}",
            node_id
        );

        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        let activation_ctx = match &layer_ctx {
            LayerCtx::Activation(ctx) => ctx,
            _ => return Err(anyhow::anyhow!("Expected Activation LayerCtx")),
        };

        // Get activation type from ctx (not hardcoded)
        let activation = activation_ctx.op;
        let intermediate_data = activation_proving::worker_prove_activation(
            &activation,
            last_claim.clone(),
            output.get_data(),
            activation_ctx,
        )?;

        let next_claim = intermediate_data.next_claim.clone();
        Ok((intermediate_data, next_claim))
    }

    async fn compute_requant_static(
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim: &crate::Claim<goldilocks::GoldilocksExt2>,
        input_bytes: &[u8],
        output_bytes: &[u8],
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as requant_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] [COMPUTE] Processing Requant layer for node_id={}",
            node_id
        );

        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        let requant_ctx = match &layer_ctx {
            LayerCtx::Requant(ctx) => ctx,
            _ => return Err(anyhow::anyhow!("Expected Requant LayerCtx")),
        };

        // Get requant from ctx
        let requant = &requant_ctx.requant;
        let intermediate_data = requant_proving::worker_prove_requant(
            requant,
            last_claim.clone(),
            output.get_data(),
            requant_ctx,
        )?;

        let next_claim = intermediate_data.next_claim.clone();
        Ok((intermediate_data, next_claim))
    }

    async fn compute_reshape_static(
        node_id: u64,
        last_claim: &crate::Claim<goldilocks::GoldilocksExt2>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        println!(
            "[WORKER] [COMPUTE] Processing Reshape layer for node_id={}",
            node_id
        );

        // Reshape doesn't need computation, just pass through
        let intermediate_data = IntermediateProveData {
            evaluations: vec![],
            transcript_messages: vec![],
            commit_claims: vec![],
            witness_claims: vec![],
            next_claim: last_claim.clone(),
            extra_data: None,
        };

        Ok((intermediate_data, last_claim.clone()))
    }

    async fn compute_convolution_static(
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim: &crate::Claim<goldilocks::GoldilocksExt2>,
        output_bytes: &[u8],
        conv_layer_data: Option<&[u8]>,
        unpadded_output_shape: Option<&[u8]>,
        conv_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as conv_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] [COMPUTE] Processing Convolution layer for node_id={}",
            node_id
        );

        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        let conv_ctx = match &layer_ctx {
            LayerCtx::Convolution(ctx) => ctx,
            _ => return Err(anyhow::anyhow!("Expected Convolution LayerCtx")),
        };

        let conv = if let Some(data) = conv_layer_data {
            bincode::deserialize::<crate::layers::convolution::Convolution<crate::Element>>(data)?
        } else {
            return Err(anyhow::anyhow!("Convolution layer data is required"));
        };

        let unpadded_shape: Vec<usize> = if let Some(data) = unpadded_output_shape {
            bincode::deserialize(data)?
        } else {
            return Err(anyhow::anyhow!("Unpadded output shape is required"));
        };

        let conv_data_obj: crate::tensor::ConvData<F> = if let Some(data) = conv_data {
            bincode::deserialize(data)?
        } else {
            return Err(anyhow::anyhow!("ConvData is required"));
        };

        let intermediate_data = conv_proving::worker_prove_conv(
            &conv,
            last_claim.clone(),
            &output,
            &unpadded_shape,
            &conv_data_obj,
            conv_ctx,
        )?;

        let next_claim = intermediate_data.next_claim.clone();
        Ok((intermediate_data, next_claim))
    }

    async fn compute_pooling_static(
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim: &crate::Claim<goldilocks::GoldilocksExt2>,
        input_bytes: &[u8],
        output_bytes: &[u8],
        layer_type: &str,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as pooling_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] [COMPUTE] Processing Pooling layer for node_id={}",
            node_id
        );

        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        let pooling_ctx = match &layer_ctx {
            LayerCtx::Pooling(ctx) => ctx,
            _ => return Err(anyhow::anyhow!("Expected Pooling LayerCtx")),
        };

        // 🔥 SECURITY: Only allow explicitly supported pooling types
        // Default strategy: use MaxPool2D (as per framework design)
        use crate::layers::pooling::Pooling;
        let pooling = if layer_type == "Pooling"
            || layer_type.contains("MaxPool")
            || layer_type.contains("Maxpool")
            || layer_type.contains("Maxpool2D")
        {
            println!(
                "[WORKER] [COMPUTE] [POOLING-TYPE] MaxPool2D selected (default strategy) for layer_type={}",
                layer_type
            );
            Pooling::Maxpool2D(pooling_ctx.poolinfo)
        } else {
            // Reject unknown pooling types - no silent fallback to prevent incorrect proofs
            eprintln!(
                "[WORKER] [COMPUTE] [POOLING-TYPE] ERROR: Unsupported pooling type: {}",
                layer_type
            );
            return Err(anyhow::anyhow!("Unsupported pooling type: {}", layer_type));
        };

        let intermediate_data = pooling_proving::worker_prove_pooling(
            &pooling,
            last_claim.clone(),
            &input,
            &output,
            pooling_ctx,
        )?;

        let next_claim = intermediate_data.next_claim.clone();
        Ok((intermediate_data, next_claim))
    }

    fn apply_malicious_behavior_static(
        role: WorkerRole,
        intermediate_data: &mut IntermediateProveData<goldilocks::GoldilocksExt2>,
        _new_claim: &mut crate::Claim<goldilocks::GoldilocksExt2>,
    ) -> Option<(MaliciousBehavior, u64)> {
        use ark_std::rand::{Rng, SeedableRng};
        use ff::Field;
        use goldilocks::GoldilocksExt2 as F;

        if !matches!(role, WorkerRole::Abnormal) {
            return None;
        }

        println!("[WORKER] [COMPUTE] 🔴 Abnormal role detected! Applying malicious behavior");

        use std::time::{SystemTime, UNIX_EPOCH};
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);

        let behavior = match rng.gen_range(0..4) {
            0 => MaliciousBehavior::CorruptContext,
            1 => MaliciousBehavior::CorruptClaim,
            2 => MaliciousBehavior::FakeProof,
            _ => MaliciousBehavior::RandomClaim,
        };

        println!(
            "[WORKER] [COMPUTE] 🔴 Executing malicious behavior: {:?}",
            behavior
        );

        // Only modify evaluations, not claim (following original implementation)
        match behavior {
            MaliciousBehavior::CorruptContext
            | MaliciousBehavior::CorruptClaim
            | MaliciousBehavior::FakeProof
            | MaliciousBehavior::RandomClaim => {
                if !intermediate_data.evaluations.is_empty() {
                    for eval in intermediate_data.evaluations.iter_mut() {
                        *eval = F::random(&mut rng);
                    }
                    println!(
                        "[WORKER] [COMPUTE] 🔴 Corrupted {} evaluations",
                        intermediate_data.evaluations.len()
                    );
                }
            }
        }

        Some((behavior, seed))
    }

    pub async fn process_task(
        &self,
        _task_id: u64,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
        layer_type: &str,
        dense_layer_data: Option<&[u8]>,
        conv_layer_data: Option<&[u8]>,
        unpadded_output_shape: Option<&[u8]>,
        conv_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        let mut result = self
            .process_task_internal(
                _task_id,
                node_id,
                layer_ctx_bytes,
                last_claim_bytes,
                input_bytes,
                output_bytes,
                layer_type,
                dense_layer_data,
                conv_layer_data,
                unpadded_output_shape,
                conv_data,
            )
            .await;

        // 如果Worker是Abnormal角色，应用恶意行为
        if let Ok((ref mut intermediate_data, ref mut new_claim)) = result {
            self.apply_malicious_behavior(intermediate_data, new_claim);
        }

        result
    }

    /// 处理任务并返回行为类型（用于测试）
    #[cfg(test)]
    pub async fn process_task_with_behavior(
        &self,
        _task_id: u64,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
        layer_type: &str,
        dense_layer_data: Option<&[u8]>,
        conv_layer_data: Option<&[u8]>,
        unpadded_output_shape: Option<&[u8]>,
        conv_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
        Option<MaliciousBehavior>,
    )> {
        use goldilocks::GoldilocksExt2 as F;

        let mut result = self
            .process_task_internal(
                _task_id,
                node_id,
                layer_ctx_bytes,
                last_claim_bytes,
                input_bytes,
                output_bytes,
                layer_type,
                dense_layer_data,
                conv_layer_data,
                unpadded_output_shape,
                conv_data,
            )
            .await;

        // 如果Worker是Abnormal角色，应用恶意行为
        let behavior_type = if let Ok((ref mut intermediate_data, ref mut new_claim)) = result {
            self.apply_malicious_behavior(intermediate_data, new_claim)
        } else {
            None
        };

        // 返回结果和行为类型（用于测试）
        match result {
            Ok((data, claim)) => Ok((data, claim, behavior_type)),
            Err(e) => Err(e),
        }
    }

    async fn process_task_internal(
        &self,
        _task_id: u64,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
        layer_type: &str,
        dense_layer_data: Option<&[u8]>,
        conv_layer_data: Option<&[u8]>,
        unpadded_output_shape: Option<&[u8]>,
        conv_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        let mut result = match layer_type {
            "Dense" => {
                self.process_dense(
                    node_id,
                    layer_ctx_bytes,
                    last_claim_bytes,
                    input_bytes,
                    output_bytes,
                    dense_layer_data,
                )
                .await
            }
            "Activation" => {
                self.process_activation(
                    node_id,
                    layer_ctx_bytes,
                    last_claim_bytes,
                    input_bytes,
                    output_bytes,
                )
                .await
            }
            "Requant" => {
                self.process_requant(
                    node_id,
                    layer_ctx_bytes,
                    last_claim_bytes,
                    input_bytes,
                    output_bytes,
                )
                .await
            }
            "Reshape" => self.process_reshape(node_id, last_claim_bytes).await,
            "Convolution" | "SchoolBookConvolution" => {
                self.process_convolution(
                    node_id,
                    layer_ctx_bytes,
                    last_claim_bytes,
                    output_bytes,
                    conv_layer_data,
                    unpadded_output_shape,
                    conv_data,
                )
                .await
            }
            "Pooling" => {
                self.process_pooling(
                    node_id,
                    layer_ctx_bytes,
                    last_claim_bytes,
                    input_bytes,
                    output_bytes,
                )
                .await
            }
            _ => Err(anyhow::anyhow!("Unsupported layer type: {}", layer_type)),
        };

        // 如果Worker是Abnormal角色，应用恶意行为
        let behavior_type = if let Ok((ref mut intermediate_data, ref mut new_claim)) = result {
            self.apply_malicious_behavior(intermediate_data, new_claim)
        } else {
            None
        };

        // 将行为类型存储到worker中（用于测试统计）
        // 注意：这里我们使用一个简单的机制来传递行为类型
        // 在实际使用中，可以通过其他方式传递（如日志、返回值等）
        if let Some(behavior) = behavior_type {
            // 行为类型已经在apply_malicious_behavior中打印了
            // 测试可以通过解析日志来统计
            // 为了测试，我们可以将行为类型存储在一个线程局部变量中
            // 但为了简单，我们通过日志输出，测试可以通过解析日志来统计
        }

        result
    }

    async fn process_dense(
        &self,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
        dense_layer_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as dense_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!("[WORKER] Processing Dense layer for node_id={}", node_id);

        // Deserialize
        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;
        let input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        // Extract DenseCtx from LayerCtx
        let dense_ctx = match &layer_ctx {
            LayerCtx::Dense(ctx) => ctx,
            _ => {
                return Err(anyhow::anyhow!(
                    "Expected Dense LayerCtx, got {:?}",
                    layer_ctx.variant_name()
                ));
            }
        };

        // Deserialize Dense layer object
        let dense = if let Some(data) = dense_layer_data {
            bincode::deserialize::<crate::layers::dense::Dense<crate::Element>>(data)?
        } else {
            return Err(anyhow::anyhow!("Dense layer data is required"));
        };

        // Call dense_proving worker function (parameter order: dense, last_claim, input, output, dense_ctx)
        let intermediate_data =
            dense_proving::worker_prove_dense(&dense, last_claim, &input, &output, dense_ctx)?;

        let next_claim = intermediate_data.next_claim.clone();

        Ok((intermediate_data, next_claim))
    }

    async fn process_activation(
        &self,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as activation_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] Processing Activation layer for node_id={}",
            node_id
        );

        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;
        let _input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        // Extract ActivationCtx from LayerCtx
        let activation_ctx = match &layer_ctx {
            LayerCtx::Activation(ctx) => ctx,
            _ => {
                return Err(anyhow::anyhow!(
                    "Expected Activation LayerCtx, got {:?}",
                    layer_ctx.variant_name()
                ));
            }
        };

        // 🔥 Invariant: activation type must come from LayerCtx, hardcoding is forbidden
        // This is the only guarantee to avoid silently proving errors when extending in the future
        use crate::layers::activation::Activation;
        let activation = activation_ctx.op; // ✅ Only authoritative source: LayerCtx

        // 🔥 Assert: Ensure activation type consistency
        // Invariant: activation type can only come from LayerCtx, hardcoding is not allowed
        // If future verification of consistency with step.layer is needed, should add here
        // Currently Activation only has Relu type, but must get from ctx, cannot hardcode
        match activation {
            Activation::Relu(_) => {
                // ✅ Type comes from ctx, not hardcoded
                // If new activation types are added in future, this will fail to compile, forcing update
            }
        }

        // Assert: Ensure activation type matches ctx (defensive check)
        assert!(
            matches!(activation, Activation::Relu(_)),
            "Activation type consistency violation: activation from ctx must match expected type"
        );

        // Convert output Tensor to slice
        let output_slice: &[F] = output.get_data();

        // Call activation_proving worker function (parameter order: activation, last_claim, output, activation_ctx)
        let intermediate_data = activation_proving::worker_prove_activation(
            &activation,
            last_claim,
            output_slice,
            activation_ctx,
        )?;

        let next_claim = intermediate_data.next_claim.clone();

        Ok((intermediate_data, next_claim))
    }

    async fn process_requant(
        &self,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use crate::{distributed::layer_proving as requant_proving, layers::LayerCtx};
        use goldilocks::GoldilocksExt2 as F;

        println!("[WORKER] Processing Requant layer for node_id={}", node_id);

        let layer_ctx: LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;
        let _input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        // Extract RequantCtx from LayerCtx
        let requant_ctx = match &layer_ctx {
            LayerCtx::Requant(ctx) => ctx,
            _ => {
                return Err(anyhow::anyhow!(
                    "Expected Requant LayerCtx, got {:?}",
                    layer_ctx.variant_name()
                ));
            }
        };

        // Requant object (needed by function signature but not actually used, get from ctx)
        let requant = &requant_ctx.requant;

        // Convert output Tensor to slice
        let output_slice: &[F] = output.get_data();

        // Call requant_proving worker function (parameter order: requant, last_claim, output, requant_ctx)
        let intermediate_data =
            requant_proving::worker_prove_requant(requant, last_claim, output_slice, requant_ctx)?;

        let next_claim = intermediate_data.next_claim.clone();

        Ok((intermediate_data, next_claim))
    }

    async fn process_reshape(
        &self,
        node_id: u64,
        last_claim_bytes: &[u8],
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use goldilocks::GoldilocksExt2 as F;

        println!(
            "[WORKER] Processing Reshape layer (no proof needed) for node_id={}",
            node_id
        );

        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;

        // Reshape layer doesn't change claim, return directly
        let intermediate_data = IntermediateProveData {
            evaluations: vec![],
            transcript_messages: vec![],
            commit_claims: vec![],
            witness_claims: vec![],
            next_claim: last_claim.clone(),
            extra_data: None,
        };

        Ok((intermediate_data, last_claim))
    }

    async fn process_convolution(
        &self,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        output_bytes: &[u8],
        conv_layer_data: Option<&[u8]>,
        unpadded_output_shape: Option<&[u8]>,
        conv_data: Option<&[u8]>,
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use anyhow::Context;
        use goldilocks::GoldilocksExt2 as F;

        // CRITICAL: Log that we are processing on Worker (not Master local)
        // This ensures we can verify in tests that conv goes through worker path
        // This log MUST appear in test output to prove conv went through worker
        info!(
            "[WORKER-CONV] ===== Processing Convolution layer for node_id={} (DISTRIBUTED MODE) =====",
            node_id
        );
        info!(
            "[WORKER-CONV] ✓ Convolution layer node_id={} is being processed on Worker (not Master local)",
            node_id
        );
        info!(
            "[WORKER-CONV] CRITICAL: If this log does NOT appear, conv may have fallen back to Master local (BUG!)"
        );
        println!(
            "[WORKER-CONV] ===== Processing Convolution layer for node_id={} (DISTRIBUTED MODE) =====",
            node_id
        );
        println!("[WORKER-CONV] Received data fields:");
        println!(
            "[WORKER-CONV]   conv_layer_data: {}",
            if conv_layer_data.is_some() {
                "Some"
            } else {
                "None"
            }
        );
        println!(
            "[WORKER-CONV]   unpadded_output_shape: {}",
            if unpadded_output_shape.is_some() {
                "Some"
            } else {
                "None"
            }
        );
        println!(
            "[WORKER-CONV]   conv_data: {}",
            if conv_data.is_some() { "Some" } else { "None" }
        );

        // CRITICAL: This is SINGLE-ROUND distributed proving
        // Worker only does basic validation and output evaluation
        // All sumcheck rounds are executed by Master in master_finalize_conv_proof
        debug!(
            "[WORKER-CONV] SINGLE-ROUND mode: Worker performs validation only, Master handles all sumcheck rounds"
        );

        // Deserialize input data
        let conv_ctx: crate::layers::LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let conv_ctx = match conv_ctx {
            crate::layers::LayerCtx::Convolution(ctx) => ctx,
            _ => return Err(anyhow::anyhow!("Expected Convolution context")),
        };
        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        // Deserialize conv layer object (similar to Dense)
        println!("[WORKER-CONV] Attempting to deserialize conv_layer_data...");
        if let Some(data) = conv_layer_data {
            println!(
                "[WORKER-CONV]   conv_layer_data length: {} bytes",
                data.len()
            );
        } else {
            return Err(anyhow::anyhow!("Convolution layer data is required"));
        }

        let conv = if let Some(data) = conv_layer_data {
            match bincode::deserialize::<crate::layers::convolution::Convolution<crate::Element>>(
                data,
            ) {
                Ok(c) => {
                    println!("[WORKER-CONV]   Successfully deserialized Convolution");
                    c
                }
                Err(e) => {
                    eprintln!("[WORKER-CONV]   Failed to deserialize Convolution: {}", e);
                    return Err(anyhow::anyhow!("{}", e));
                }
            }
        } else {
            return Err(anyhow::anyhow!("Convolution layer data is required"));
        };

        // Security: In distributed mode, conv_data and unpadded_output_shape MUST be provided
        // Rejecting None to avoid silent downgrade or malicious master sending incomplete data
        let unpadded_output_shape_vec: Vec<usize> = if let Some(shape_data) = unpadded_output_shape
        {
            bincode::deserialize(shape_data)
                .context("Failed to deserialize unpadded_output_shape")?
        } else {
            return Err(anyhow::anyhow!(
                "[WORKER-CONV] Security: unpadded_output_shape must be provided in distributed mode. \
                Rejecting None to avoid silent downgrade or protocol inconsistency."
            ));
        };

        // Security: conv_data MUST be provided in distributed mode
        let conv_data_obj: crate::tensor::ConvData<F> = if let Some(data) = conv_data {
            bincode::deserialize(data).context("Failed to deserialize conv_data")?
        } else {
            return Err(anyhow::anyhow!(
                "[WORKER-CONV] Security: conv_data must be provided in distributed mode. \
                Rejecting None to avoid silent downgrade or protocol inconsistency."
            ));
        };

        println!("[WORKER-CONV] Convolution layer info:");
        println!("[WORKER-CONV]   Output shape: {:?}", output.get_shape());
        println!(
            "[WORKER-CONV]   Unpadded output shape: {:?}",
            unpadded_output_shape_vec
        );
        println!(
            "[WORKER-CONV]   Last claim point length: {}",
            last_claim.point.len()
        );

        // Call worker prove function with proper parameters
        let intermediate_data = crate::distributed::layer_proving::worker_prove_conv(
            &conv,
            last_claim.clone(),
            &output,
            &unpadded_output_shape_vec,
            &conv_data_obj,
            &conv_ctx,
        )?;

        let new_claim = intermediate_data.next_claim.clone();

        println!("[WORKER-CONV] Convolution layer proving computation completed");
        Ok((intermediate_data, new_claim))
    }

    async fn process_pooling(
        &self,
        node_id: u64,
        layer_ctx_bytes: &[u8],
        last_claim_bytes: &[u8],
        input_bytes: &[u8],
        output_bytes: &[u8],
    ) -> Result<(
        IntermediateProveData<goldilocks::GoldilocksExt2>,
        crate::Claim<goldilocks::GoldilocksExt2>,
    )> {
        use goldilocks::GoldilocksExt2 as F;

        println!("[WORKER] Processing Pooling layer for node_id={}", node_id);

        // Deserialize input data
        let layer_ctx: crate::layers::LayerCtx<F> = bincode::deserialize(layer_ctx_bytes)?;
        let last_claim: crate::Claim<F> = bincode::deserialize(last_claim_bytes)?;
        let input: crate::tensor::Tensor<F> = bincode::deserialize(input_bytes)?;
        let output: crate::tensor::Tensor<F> = bincode::deserialize(output_bytes)?;

        // Extract PoolingCtx from LayerCtx
        let pooling_ctx = match &layer_ctx {
            crate::layers::LayerCtx::Pooling(ctx) => ctx,
            _ => {
                return Err(anyhow::anyhow!(
                    "Expected Pooling LayerCtx, got {:?}",
                    layer_ctx.variant_name()
                ));
            }
        };

        println!("[WORKER-POOLING] Pooling layer info:");
        println!("[WORKER-POOLING]   Input shape: {:?}", input.get_shape());
        println!("[WORKER-POOLING]   Output shape: {:?}", output.get_shape());
        println!(
            "[WORKER-POOLING]   Last claim point length: {}",
            last_claim.point.len()
        );

        // Get pooling instance from pooling_ctx (similar to activation)
        // PoolingCtx contains poolinfo field which is of type Maxpool2D
        use crate::layers::pooling::Pooling;
        let pooling = Pooling::Maxpool2D(pooling_ctx.poolinfo);

        let intermediate_data = crate::distributed::layer_proving::worker_prove_pooling(
            &pooling,
            last_claim.clone(),
            &input,
            &output,
            &pooling_ctx,
        )?;

        let new_claim = intermediate_data.next_claim.clone();

        println!("[WORKER-POOLING] Pooling layer proving computation completed");
        Ok((intermediate_data, new_claim))
    }

    /// 执行恶意行为（如果Worker是Abnormal角色）
    /// 随机选择一种恶意行为并应用到证明数据上
    /// 返回选择的行为类型（用于统计）
    fn apply_malicious_behavior(
        &self,
        intermediate_data: &mut IntermediateProveData<goldilocks::GoldilocksExt2>,
        new_claim: &mut crate::Claim<goldilocks::GoldilocksExt2>,
    ) -> Option<MaliciousBehavior> {
        use crate::distributed::config::WorkerRole;
        use ark_std::rand::{Rng, SeedableRng};
        use ff::Field;
        use goldilocks::GoldilocksExt2 as F;

        // 只有Abnormal角色才执行恶意行为
        if !matches!(self.config.role, WorkerRole::Abnormal) {
            println!(
                "[WORKER] Role is {:?}, skipping malicious behavior",
                self.config.role
            );
            return None;
        }

        println!("[WORKER] 🔴 Abnormal role detected! Will apply malicious behavior");

        // 随机选择一种恶意行为
        // 注意：使用SystemTime作为种子以获得真正的随机性
        use std::time::{SystemTime, UNIX_EPOCH};
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(seed);

        let behavior = match rng.gen_range(0..4) {
            0 => MaliciousBehavior::CorruptContext,
            1 => MaliciousBehavior::CorruptClaim,
            2 => MaliciousBehavior::FakeProof,
            _ => MaliciousBehavior::RandomClaim,
        };

        println!(
            "\n[MALICIOUS-WORKER] 🔴 Executing malicious behavior: {:?}",
            behavior
        );

        match behavior {
            MaliciousBehavior::CorruptContext => {
                // 1. 修改evaluations中的claimed_sum_no_bias - 这会触发Master的验证失败
                if !intermediate_data.evaluations.is_empty() {
                    // 修改第一个evaluation (claimed_sum_no_bias)
                    let old_value = intermediate_data.evaluations[0];
                    intermediate_data.evaluations[0] = F::random(&mut rng);
                    println!(
                        "[MALICIOUS] Corrupted evaluations[0] (claimed_sum_no_bias): {:?} -> {:?}",
                        old_value, intermediate_data.evaluations[0]
                    );
                }
            }

            MaliciousBehavior::CorruptClaim => {
                // 2. 修改evaluations中的claimed_sum_no_bias - 这会导致sumcheck验证失败
                if !intermediate_data.evaluations.is_empty() {
                    let old_value = intermediate_data.evaluations[0];
                    intermediate_data.evaluations[0] = F::random(&mut rng);
                    println!(
                        "[MALICIOUS] Corrupted evaluations[0] (claimed_sum_no_bias): {:?} -> {:?}",
                        old_value, intermediate_data.evaluations[0]
                    );
                }
            }

            MaliciousBehavior::FakeProof => {
                // 3. 修改evaluations - 伪造计算结果
                if !intermediate_data.evaluations.is_empty() {
                    for eval in intermediate_data.evaluations.iter_mut() {
                        *eval = F::random(&mut rng);
                    }
                    println!(
                        "[MALICIOUS] Replaced all {} evaluations with random values",
                        intermediate_data.evaluations.len()
                    );
                }
            }

            MaliciousBehavior::RandomClaim => {
                // 4. 修改claimed_sum_no_bias - 这会导致sumcheck验证失败
                if !intermediate_data.evaluations.is_empty() {
                    let old_value = intermediate_data.evaluations[0];
                    intermediate_data.evaluations[0] = F::random(&mut rng);
                    println!(
                        "[MALICIOUS] Corrupted evaluations[0] (claimed_sum_no_bias): {:?} -> {:?}",
                        old_value, intermediate_data.evaluations[0]
                    );
                }
            }
        }

        println!("[MALICIOUS-WORKER] 🔴 Malicious behavior applied successfully\n");

        Some(behavior)
    }
}
