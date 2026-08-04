use serde::{Deserialize, Serialize};
use crate::Element;
use ff_ext::ExtensionField;
use serde::de::DeserializeOwned;

// ============ Data Structure Definitions ============

/// Intermediate computation results returned by Worker
/// This data will be used by Master to generate final proof using transcript
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(serialize = "E: Serialize, E::BaseField: Serialize", deserialize = "E: DeserializeOwned, E::BaseField: DeserializeOwned"))]
pub struct IntermediateProveData<E: ExtensionField>
where
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    /// Polynomial evaluation results (for sumcheck)
    /// For Dense layer: stores [claimed_sum_no_bias]
    pub evaluations: Vec<E>,
    /// Messages that need to be written to transcript
    pub transcript_messages: Vec<TranscriptMessage<E>>,
    /// Claims that need to be added to commit_prover
    pub commit_claims: Vec<(u64, crate::Claim<E>)>, // (PolyID, Claim)
    /// Claims that need to be added to witness_prover
    pub witness_claims: Vec<(u64, crate::Claim<E>)>, // (PolyID, Claim)
    /// Claim needed for next step
    pub next_claim: crate::Claim<E>,
    /// Extra data (for storing serialized LayerProof, etc.)
    /// For Dense layer: stores serialized DenseProof
    pub extra_data: Option<Vec<u8>>,
}

/// Transcript message types
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(serialize = "E: Serialize, E::BaseField: Serialize", deserialize = "E: DeserializeOwned, E::BaseField: DeserializeOwned"))]
pub enum TranscriptMessage<E: ExtensionField>
where
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    /// Append field element (base field)
    AppendFieldElement(E::BaseField),
    /// Append extension field element
    AppendExtensionFieldElement(E),
    /// Append bytes
    AppendMessage(Vec<u8>),
}

// ============ Message Definitions ============

/// Message types between Master and Worker
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Message {
    /// Worker announces itself; it does NOT claim ownership of any node_ids.
    /// worker_id is optional: if None, master assigns one.
    Register {
        worker_id: Option<u64>,
        worker_address: String,
    },
    /// Worker registration acknowledgment
    RegisterAck {
        worker_id: u64,
    },
    /// Heartbeat message (for keeping long connection)
    Heartbeat {
        worker_id: u64,
    },
    /// Heartbeat response
    HeartbeatAck,
    /// Test serialization message: send serialized data
    TestSerialize {
        /// Serialized data (can be Context or other serializable data)
        serialized_data: Vec<u8>,
        /// Data type identifier
        data_type: String,
    },
    /// Assign prove task to Worker
    AssignProveTask {
        /// Task ID (for tracking)
        task_id: u64,
        /// Node ID (corresponds to step in trace)
        node_id: u64,
        /// Serialized LayerCtx
        layer_ctx: Vec<u8>,
        /// Serialized last_claim (output claim from previous step)
        last_claim: Vec<u8>,
        /// Serialized input tensor
        input: Vec<u8>,
        /// Serialized step output tensor
        output: Vec<u8>,
        /// Serialized step info (if needed)
        step_info: Vec<u8>,
        /// Layer type description (for logging)
        layer_type: String,
        /// Optional Dense layer data (only used when layer_type == "Dense")
        /// Serialized Dense<Element> (matrix, bias, unpadded_matrix_shape)
        dense_layer_data: Option<Vec<u8>>,
        /// Optional Convolution layer data (only used when layer_type == "Convolution")
        /// Serialized Convolution<Element> (filter, bias, unpadded_shape)
        conv_layer_data: Option<Vec<u8>>,
        /// Optional unpadded output shape (only used when layer_type == "Convolution")
        /// Serialized Vec<usize>
        /// 
        /// CRITICAL: This MUST come from conv_layer.unpadded_shape (from model layer metadata),
        /// NOT from output.get_shape() which may be padded to power-of-two.
        /// The unpadded shape represents the actual output dimensions before padding,
        /// which is required for correct proof computation.
        unpadded_output_shape: Option<Vec<u8>>,
        /// Optional ConvData (only used when layer_type == "Convolution")
        /// Serialized ConvData<E> (contains FFT-related data)
        conv_data: Option<Vec<u8>>,
        /// Previous step's node ID (for malicious node detection)
        previous_node_id: Option<u64>,
    },
    /// Worker completes prove task
    /// Note: Worker returns intermediate computation results, does not include transcript-related proof parts
    /// Master needs to use transcript to complete final proof generation
    ProveTaskResult {
        /// Task ID
        task_id: u64,
        /// Node ID
        node_id: u64,
        /// Serialized new claim (input for next step)
        new_claim: Vec<u8>,
        /// Serialized intermediate computation results (message::IntermediateProveData)
        /// Contains: evaluations, transcript_messages, claims, etc.
        intermediate_data: Vec<u8>,
        /// Claims that need to be added to commit_prover (serialized Vec<(u64, Claim<E>)>)
        commit_claims: Vec<u8>,
        /// Claims that need to be added to witness_prover (serialized Vec<(u64, Claim<E>)>)
        witness_claims: Vec<u8>,
        /// Layer type (for Master to know how to handle intermediate data)
        layer_type: String,
        /// Whether successful
        success: bool,
        /// Error message (if failed)
        error: Option<String>,
        /// If verification fails, report previous layer's node ID (for malicious node detection)
        previous_node_id: Option<u64>,
        /// Worker pure computation time in milliseconds (for metrics)
        worker_compute_ms: f64,
        /// Worker peak memory usage in bytes during computation
        worker_memory_bytes: usize,
        /// Worker serialization time in milliseconds (for Metrics V2: network_ser_ms_C)
        /// 
        /// This field tracks the time spent serializing ProveTaskResult data:
        /// - serialize(new_claim)
        /// - serialize(intermediate_data)
        /// - serialize(commit_claims)
        /// - serialize(witness_claims)
        /// 
        /// This is used by master to accumulate network_ser_ms_C (only C phase, not A).
        worker_ser_ms: f64,
        /// Malicious behavior type (if applied), e.g., "CorruptContext", "CorruptClaim", etc.
        /// None if no malicious behavior was applied
        malicious_behavior: Option<String>,
        /// Seed used for malicious behavior randomization
        /// None if no malicious behavior was applied
        malicious_seed: Option<u64>,
    },
    /// Worker requests Master to execute transcript operation
    /// Used for scenarios requiring multiple rounds of communication, e.g., Activation layer needs multiple transcript operations
    RequestTranscriptOperation {
        /// Task ID
        task_id: u64,
        /// Node ID
        node_id: u64,
        /// Operation type: e.g., "next_lookup_witness", "logup_batch_prove", "same_poly_prove", etc.
        operation_type: String,
        /// Serialized data required for operation
        operation_data: Vec<u8>,
        /// Operation description (for logging)
        description: String,
    },
    /// Master returns transcript operation result
    TranscriptOperationResult {
        /// Task ID
        task_id: u64,
        /// Node ID
        node_id: u64,
        /// Operation type
        operation_type: String,
        /// Serialized operation result
        result_data: Vec<u8>,
        /// Whether successful
        success: bool,
        /// Error message (if failed)
        error: Option<String>,
    },
    /// MODIFIED: Stage phase - Send large payload to worker for caching
    /// This message contains all large data that doesn't depend on last_claim
    /// Worker should cache this data and respond with StageAck
    StageProveTaskPayload {
        /// Task ID
        task_id: u64,
        /// Node ID
        node_id: u64,
        /// Serialized LayerCtx (large)
        layer_ctx: Vec<u8>,
        /// Serialized input tensor (large)
        input: Vec<u8>,
        /// Serialized output tensor (large)
        output: Vec<u8>,
        /// Layer type description
        layer_type: String,
        /// Optional Dense layer data (large)
        dense_layer_data: Option<Vec<u8>>,
        /// Optional Convolution layer data (large)
        conv_layer_data: Option<Vec<u8>>,
        /// Optional unpadded output shape
        unpadded_output_shape: Option<Vec<u8>>,
        /// Optional ConvData (large)
        conv_data: Option<Vec<u8>>,
    },
    /// MODIFIED: Worker acknowledges staging is complete
    StageAck {
        /// Task ID
        task_id: u64,
        /// Node ID
        node_id: u64,
        /// Whether staging was successful
        success: bool,
        /// Error message (if failed)
        error: Option<String>,
        /// Size of staged payload in bytes (for metrics)
        staged_bytes: usize,
    },
    /// MODIFIED: Worker signals ready for compute phase (barrier)
    BarrierReady {
        /// Worker ID
        worker_id: u64,
    },
    /// MODIFIED: Execute phase - Send small message with last_claim only
    /// Worker should retrieve cached payload and execute computation
    ExecuteProveTask {
        /// Task ID
        task_id: u64,
        /// Node ID
        node_id: u64,
        /// Serialized last_claim (small, chain-dependent)
        last_claim: Vec<u8>,
        /// Previous step's node ID (for security)
        previous_node_id: Option<u64>,
    },
}

impl Message {
    /// Serialize message to bytes
    pub fn to_bytes(&self) -> anyhow::Result<Vec<u8>> {
        bincode::serialize(self)
            .map_err(|e| anyhow::anyhow!("Serialization failed: {}", e))
    }

    /// Deserialize message from bytes
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        bincode::deserialize(bytes)
            .map_err(|e| anyhow::anyhow!("Deserialization failed: {}", e))
    }
}

