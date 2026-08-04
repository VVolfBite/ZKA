use serde::{Deserialize, Serialize};
use std::net::SocketAddr;

/// Distributed system configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedConfig {
    /// Master configuration
    pub master: MasterConfig,
    /// Worker configuration list
    pub workers: Vec<WorkerConfig>,
}

/// Master configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasterConfig {
    /// Master bind address
    pub bind_address: SocketAddr,
}

/// Worker role
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerRole {
    /// Normal operation mode
    Normal,
    /// Abnormal mode: will fabricate proofs (for testing malicious node detection)
    Abnormal,
}

impl Default for WorkerRole {
    fn default() -> Self {
        WorkerRole::Normal
    }
}

/// Worker configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerConfig {
    /// Node ID list that Worker is responsible for (only for legacy compatibility and logging, actual assignment done by Master in Phase 4)
    /// 
    /// 🔥 Invariant 1 (highest priority): This field must absolutely not be used to derive worker_id
    /// - worker_id can only come from WorkerConfig.worker_id field
    /// - Any node-related fields cannot be used to derive worker_id
    /// - This is a type-level semantic isolation requirement
    #[serde(rename = "id")]
    pub node_ids: Vec<u64>,
    /// Worker ID (optional, for fixing worker_id during testing; default None lets Master assign)
    /// 
    /// 🔥 Invariant 1 (highest priority): This is the only source of worker_id
    /// - Worker registration only allows using this field
    /// - Default worker_id = None, assigned by master
    /// - Deriving worker_id from node_ids is forbidden
    #[serde(default)]
    pub worker_id: Option<u64>,
    /// Worker bind address
    pub bind_address: SocketAddr,
    /// Master address (for Worker to connect to Master)
    pub master_address: SocketAddr,
    /// Worker role (default Normal)
    #[serde(default)]
    pub role: WorkerRole,
}

impl Default for DistributedConfig {
    fn default() -> Self {
        Self {
            master: MasterConfig {
                bind_address: "127.0.0.1:6000".parse().unwrap(),
            },
            workers: vec![
                WorkerConfig {
                    node_ids: vec![1],
                    worker_id: None, // Master will assign
                    bind_address: "127.0.0.1:7001".parse().unwrap(),
                    master_address: "127.0.0.1:6000".parse().unwrap(),
                    role: WorkerRole::Normal,
                },
                WorkerConfig {
                    node_ids: vec![2],
                    worker_id: None, // Master will assign
                    bind_address: "127.0.0.1:7002".parse().unwrap(),
                    master_address: "127.0.0.1:6000".parse().unwrap(),
                    role: WorkerRole::Normal,
                },
                WorkerConfig {
                    node_ids: vec![3],
                    worker_id: None, // Master will assign
                    bind_address: "127.0.0.1:7003".parse().unwrap(),
                    master_address: "127.0.0.1:6000".parse().unwrap(),
                    role: WorkerRole::Normal,
                },
            ],
        }
    }
}

impl DistributedConfig {
    /// Load configuration from TOML file
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: DistributedConfig = toml::from_str(&content)?;
        Ok(config)
    }

    /// Save configuration to TOML file
    pub fn save_to_file(&self, path: &str) -> anyhow::Result<()> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }
}

