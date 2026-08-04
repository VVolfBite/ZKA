//! Suite configuration for experiment runner
//! 
//! Supports loading experiment suite configuration from YAML files.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Suite configuration (top-level)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteConfig {
    pub version: u32,
    pub suite: SuiteMeta,
    #[serde(default)]
    pub cluster: Option<ClusterSpec>,
    #[serde(default)]
    pub timeouts: Option<TimeoutConfig>,
    pub experiments: Vec<ExperimentItem>,
}

/// Timeout configuration (optional, defaults to 600s for all)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeoutConfig {
    /// Worker registration timeout in seconds (default: 600)
    #[serde(default = "default_timeout")]
    pub worker_register_s: u64,
    /// Stage acknowledgment timeout in seconds (default: 600)
    #[serde(default = "default_timeout")]
    pub stage_ack_s: u64,
    /// Execute result timeout in seconds (default: 600)
    #[serde(default = "default_timeout")]
    pub execute_result_s: u64,
}

fn default_timeout() -> u64 {
    600  // 10 minutes
}

/// Suite metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteMeta {
    pub name: String,
    pub output_dir: String,
    pub run_tag: String,
    pub repeat: usize,
    pub seed: u64,
}

/// Experiment item in suite
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentItem {
    pub name: String,
    pub kind: String,  // "performance" | "equivalence" | "malicious"
    pub mode: String,  // "local" | "distributed" | "both"
    pub model: ModelSpec,
    #[serde(default)]
    pub distributed: Option<DistSpec>,
    #[serde(default)]
    pub matrix: Option<MatrixSpec>,
    /// Per-experiment repeat count (overrides suite.repeat if specified)
    #[serde(default)]
    pub repeat: Option<usize>,
}

/// Model specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    #[serde(rename = "type")]
    pub model_type: String,  // "MLP" | "CNN"
    pub path: String,
    pub scale_label: String,  // "4x", "16x", "base", etc.
}

/// Distributed configuration specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistSpec {
    pub num_workers: usize,
    #[serde(default)]
    pub workers: Option<Vec<WorkerSpec>>,
}

/// Worker specification (for malicious experiments)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerSpec {
    pub worker_id: usize,
    pub role: String,  // "Normal" | "Abnormal"
}

/// Matrix specification for expanding experiments
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatrixSpec {
    #[serde(default)]
    pub models: Option<Vec<ModelSpec>>,
    #[serde(default)]
    pub workers: Option<Vec<usize>>,
}

/// Cluster specification for real distributed deployment
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterSpec {
    /// Master bind address
    pub master_bind: String,
    /// Worker endpoints
    pub workers: Vec<WorkerEndpointSpec>,
}

/// Worker endpoint specification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerEndpointSpec {
    /// Worker ID
    pub worker_id: u64,
    /// Worker role: "Normal" or "Abnormal"
    pub role: String,
    /// Worker bind address
    pub bind: String,
    /// Master address (for worker to connect)
    pub master: String,
    /// Worker name (optional, for identification)
    #[serde(default)]
    pub name: Option<String>,
    /// Worker tags (optional, e.g., ["gpu0", "zone1"])
    #[serde(default)]
    pub tags: Option<Vec<String>>,
    /// Worker hostname/IP (optional, for auto-detection)
    #[serde(default)]
    pub host: Option<String>,
    /// Log directory (optional, for worker logs)
    #[serde(default)]
    pub log_dir: Option<String>,
}

impl SuiteConfig {
    /// Load suite configuration from YAML file
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let content = std::fs::read_to_string(path)
            .map_err(|e| anyhow::anyhow!("Failed to read suite config file {}: {}", path.display(), e))?;
        
        let mut config: Self = serde_yaml::from_str(&content)
            .map_err(|e| anyhow::anyhow!("Failed to parse YAML suite config: {}", e))?;
        
        // Resolve relative model paths based on suite file directory
        let suite_dir = path.parent().unwrap_or_else(|| Path::new("."));
        config.resolve_model_paths(suite_dir)?;
        
        Ok(config)
    }
    
    /// Resolve relative model paths to absolute paths based on suite directory
    fn resolve_model_paths(&mut self, suite_dir: &Path) -> Result<()> {
        for exp in &mut self.experiments {
            // Resolve base model path
            Self::resolve_single_model_path(&mut exp.model, suite_dir)?;
            
            // Resolve matrix model paths if present
            if let Some(ref mut matrix) = exp.matrix {
                if let Some(ref mut models) = matrix.models {
                    for model in models {
                        Self::resolve_single_model_path(model, suite_dir)?;
                    }
                }
            }
        }
        Ok(())
    }
    
    /// Resolve a single model path (if relative, make it relative to suite_dir)
    fn resolve_single_model_path(model: &mut ModelSpec, suite_dir: &Path) -> Result<()> {
        let path = Path::new(&model.path);
        
        // If path is relative, resolve it relative to suite directory
        if path.is_relative() {
            let resolved = suite_dir.join(path);
            model.path = resolved.to_string_lossy().to_string();
        }
        
        Ok(())
    }
    
    /// Validate configuration
    pub fn validate(&self) -> Result<()> {
        // Validate version
        if self.version != 1 {
            return Err(anyhow::anyhow!("Unsupported suite config version: {} (expected 1)", self.version));
        }
        
        // Validate suite metadata
        if self.suite.name.is_empty() {
            return Err(anyhow::anyhow!("Suite name cannot be empty"));
        }
        if self.suite.output_dir.is_empty() {
            return Err(anyhow::anyhow!("Suite output_dir cannot be empty"));
        }
        if self.suite.repeat == 0 {
            return Err(anyhow::anyhow!("Suite repeat must be >= 1"));
        }
        
        // Validate cluster config (if present)
        if let Some(ref cluster) = self.cluster {
            // Validate master_bind
            cluster.master_bind.parse::<std::net::SocketAddr>()
                .map_err(|e| anyhow::anyhow!("Invalid cluster.master_bind '{}': {}", cluster.master_bind, e))?;
            
            // Validate workers
            if cluster.workers.is_empty() {
                return Err(anyhow::anyhow!("cluster.workers cannot be empty"));
            }
            
            // Check worker_id uniqueness
            let mut worker_ids = std::collections::HashSet::new();
            for worker in &cluster.workers {
                if !worker_ids.insert(worker.worker_id) {
                    return Err(anyhow::anyhow!("Duplicate worker_id {} in cluster.workers", worker.worker_id));
                }
            }
            
            // Check bind address uniqueness
            let mut bind_addrs = std::collections::HashSet::new();
            for worker in &cluster.workers {
                let bind_addr = worker.bind.parse::<std::net::SocketAddr>()
                    .map_err(|e| anyhow::anyhow!("Invalid worker bind address '{}': {}", worker.bind, e))?;
                if !bind_addrs.insert(bind_addr) {
                    return Err(anyhow::anyhow!("Duplicate bind address '{}' in cluster.workers", worker.bind));
                }
            }
            
            // Check master address consistency (warn if inconsistent)
            let master_bind = cluster.master_bind.parse::<std::net::SocketAddr>()
                .map_err(|e| anyhow::anyhow!("Invalid cluster.master_bind '{}': {}", cluster.master_bind, e))?;
            
            for worker in &cluster.workers {
                let worker_master = worker.master.parse::<std::net::SocketAddr>()
                    .map_err(|e| anyhow::anyhow!("Invalid worker.master '{}': {}", worker.master, e))?;
                
                // Check if port matches (IP can be different if master_bind is 0.0.0.0)
                if worker_master.port() != master_bind.port() {
                    return Err(anyhow::anyhow!(
                        "Worker {} master port {} does not match cluster.master_bind port {}",
                        worker.worker_id, worker_master.port(), master_bind.port()
                    ));
                }
                
                // Warn if IP doesn't match (but allow 0.0.0.0)
                if master_bind.ip() != std::net::IpAddr::from([0, 0, 0, 0]) 
                    && worker_master.ip() != master_bind.ip() {
                    tracing::warn!(
                        "Worker {} master IP {} does not match cluster.master_bind IP {}",
                        worker.worker_id, worker_master.ip(), master_bind.ip()
                    );
                }
            }
        }
        
        // Validate experiments
        if self.experiments.is_empty() {
            return Err(anyhow::anyhow!("Suite must contain at least one experiment"));
        }
        
        for (idx, exp) in self.experiments.iter().enumerate() {
            if exp.name.is_empty() {
                return Err(anyhow::anyhow!("Experiment[{}].name cannot be empty", idx));
            }
            
            // Validate kind
            if !["performance", "equivalence", "malicious"].contains(&exp.kind.as_str()) {
                return Err(anyhow::anyhow!("Experiment[{}].kind must be 'performance', 'equivalence', or 'malicious'", idx));
            }
            
            // Validate mode
            if !["local", "distributed", "both"].contains(&exp.mode.as_str()) {
                return Err(anyhow::anyhow!("Experiment[{}].mode must be 'local', 'distributed', or 'both'", idx));
            }
            
            // Validate model spec (check base model or matrix models)
            let models_to_check = if let Some(ref matrix) = exp.matrix {
                if let Some(ref matrix_models) = matrix.models {
                    matrix_models.iter().collect::<Vec<_>>()
                } else {
                    vec![&exp.model]
                }
            } else {
                vec![&exp.model]
            };
            
            for (model_idx, model) in models_to_check.iter().enumerate() {
                if model.model_type != "MLP" && model.model_type != "CNN" {
                    return Err(anyhow::anyhow!("Experiment[{}].model[{}].type must be 'MLP' or 'CNN'", idx, model_idx));
                }
                if model.path.is_empty() {
                    return Err(anyhow::anyhow!("Experiment[{}].model[{}].path cannot be empty", idx, model_idx));
                }
                // Check if model file exists (paths are already resolved in from_file)
                if !std::path::Path::new(&model.path).exists() {
                    return Err(anyhow::anyhow!("Experiment[{}].model[{}].path does not exist: {}", idx, model_idx, model.path));
                }
            }
            
            // Validate distributed spec
            if (exp.mode == "distributed" || exp.mode == "both") && exp.distributed.is_none() {
                return Err(anyhow::anyhow!("Experiment[{}] requires distributed config for mode '{}'", idx, exp.mode));
            }
            if let Some(ref dist) = exp.distributed {
                if dist.num_workers == 0 {
                    return Err(anyhow::anyhow!("Experiment[{}].distributed.num_workers must be >= 1", idx));
                }
                
                // Validate malicious workers
                if exp.kind == "malicious" {
                    // Malicious experiments require at least 2 workers
                    if dist.num_workers < 2 {
                        return Err(anyhow::anyhow!("Experiment[{}] (malicious) requires num_workers >= 2, got {}", idx, dist.num_workers));
                    }
                    
                    // For malicious experiments, validate cluster config if present
                    if let Some(ref cluster) = self.cluster {
                        let abnormal_count = cluster.workers.iter()
                            .filter(|w| w.role == "Abnormal")
                            .count();
                        if abnormal_count != 1 {
                            return Err(anyhow::anyhow!(
                                "Experiment[{}] (malicious) with cluster config must have exactly 1 Abnormal worker, got {}",
                                idx, abnormal_count
                            ));
                        }
                        if cluster.workers.len() < 2 {
                            return Err(anyhow::anyhow!(
                                "Experiment[{}] (malicious) with cluster config must have at least 2 workers, got {}",
                                idx, cluster.workers.len()
                            ));
                        }
                    } else {
                        // For runner mode (spawn workers), validate distributed.workers
                        if let Some(ref workers) = dist.workers {
                            if workers.len() != dist.num_workers {
                                return Err(anyhow::anyhow!("Experiment[{}].distributed.workers.len ({}) must equal num_workers ({})", idx, workers.len(), dist.num_workers));
                            }
                            let abnormal_count = workers.iter().filter(|w| w.role == "Abnormal").count();
                            if abnormal_count == 0 {
                                return Err(anyhow::anyhow!("Experiment[{}] (malicious) must have at least one Abnormal worker", idx));
                            }
                            for worker in workers {
                                if worker.role != "Normal" && worker.role != "Abnormal" {
                                    return Err(anyhow::anyhow!("Experiment[{}].distributed.workers[{}].role must be 'Normal' or 'Abnormal'", idx, worker.worker_id));
                                }
                            }
                        } else {
                            return Err(anyhow::anyhow!("Experiment[{}] (malicious) requires distributed.workers to be explicitly specified with at least one Abnormal role", idx));
                        }
                    }
                }
            }
        }
        
        Ok(())
    }
    
    /// Get worker registration timeout in seconds (default: 600)
    pub fn worker_register_timeout_s(&self) -> u64 {
        self.timeouts.as_ref()
            .map(|t| t.worker_register_s)
            .unwrap_or(600)
    }
    
    /// Get stage acknowledgment timeout in seconds (default: 600)
    pub fn stage_ack_timeout_s(&self) -> u64 {
        self.timeouts.as_ref()
            .map(|t| t.stage_ack_s)
            .unwrap_or(600)
    }
    
    /// Get execute result timeout in seconds (default: 600)
    pub fn execute_result_timeout_s(&self) -> u64 {
        self.timeouts.as_ref()
            .map(|t| t.execute_result_s)
            .unwrap_or(600)
    }
    
    /// Expand experiments with matrix (if any)
    /// Returns a list of resolved runs
    pub fn expand_experiments(&self) -> Result<Vec<ResolvedRun>> {
        let mut resolved_runs = Vec::new();
        
        for exp in &self.experiments {
            // Determine models to use
            let models = if let Some(ref matrix) = exp.matrix {
                if let Some(ref matrix_models) = matrix.models {
                    matrix_models.clone()
                } else {
                    vec![exp.model.clone()]
                }
            } else {
                vec![exp.model.clone()]
            };
            
            // Determine workers to use
            let workers_list = if let Some(ref matrix) = exp.matrix {
                if let Some(ref matrix_workers) = matrix.workers {
                    matrix_workers.clone()
                } else if let Some(ref dist) = exp.distributed {
                    vec![dist.num_workers]
                } else {
                    vec![0]  // local mode
                }
            } else if let Some(ref dist) = exp.distributed {
                vec![dist.num_workers]
            } else {
                vec![0]  // local mode
            };
            
            // Expand: models × workers × repeats
            for (model_idx, model) in models.iter().enumerate() {
                for &num_workers in &workers_list {
                    // Use per-experiment repeat if specified, otherwise use suite repeat
                    let repeat_count = exp.repeat.unwrap_or(self.suite.repeat);
                    for repeat_idx in 0..repeat_count {
                        // Get malicious roles if applicable
                        let malicious_roles = if exp.kind == "malicious" {
                            if let Some(ref dist) = exp.distributed {
                                if let Some(ref workers) = dist.workers {
                                    workers.iter()
                                        .map(|w| {
                                            if w.role == "Abnormal" {
                                                crate::distributed::config::WorkerRole::Abnormal
                                            } else {
                                                crate::distributed::config::WorkerRole::Normal
                                            }
                                        })
                                        .collect()
                                } else {
                                    vec![]
                                }
                            } else {
                                vec![]
                            }
                        } else {
                            vec![]
                        };
                        
                        resolved_runs.push(ResolvedRun {
                            suite_name: self.suite.name.clone(),
                            run_tag: self.suite.run_tag.clone(),
                            seed: self.suite.seed,
                            repeat_idx,
                            experiment_name: exp.name.clone(),
                            kind: exp.kind.clone(),
                            mode: exp.mode.clone(),
                            model_type: model.model_type.clone(),
                            scale_label: model.scale_label.clone(),
                            model_path: model.path.clone(),
                            num_workers,
                            malicious_roles,
                        });
                    }
                }
            }
        }
        
        Ok(resolved_runs)
    }
}

/// Resolved run (after matrix expansion)
#[derive(Debug, Clone)]
pub struct ResolvedRun {
    pub suite_name: String,
    pub run_tag: String,
    pub seed: u64,
    pub repeat_idx: usize,
    pub experiment_name: String,
    pub kind: String,
    pub mode: String,
    pub model_type: String,
    pub scale_label: String,
    pub model_path: String,
    pub num_workers: usize,
    pub malicious_roles: Vec<crate::distributed::config::WorkerRole>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    
    #[test]
    fn test_relative_path_resolution() {
        // Create a temporary directory structure
        let temp_dir = std::env::temp_dir().join(format!("zkml_test_{}", std::process::id()));
        fs::create_dir_all(&temp_dir).unwrap();
        
        // Create suite directory and model directory
        let suite_dir = temp_dir.join("suite");
        let model_dir = suite_dir.join("assets").join("models");
        fs::create_dir_all(&model_dir).unwrap();
        
        // Create a dummy model file
        let model_file = model_dir.join("test_model.onnx");
        let mut file = fs::File::create(&model_file).unwrap();
        file.write_all(b"dummy model").unwrap();
        
        // Create suite YAML with relative path
        let suite_yaml = r#"
version: 1

suite:
  name: "test_suite"
  output_dir: "outputs"
  run_tag: "test"
  repeat: 1
  seed: 42

experiments:
  - name: "test_exp"
    kind: "performance"
    mode: "distributed"
    model:
      type: "MLP"
      path: "assets/models/test_model.onnx"
      scale_label: "S"
    distributed:
      num_workers: 3
"#;
        
        let suite_file = suite_dir.join("test_suite.yaml");
        let mut file = fs::File::create(&suite_file).unwrap();
        file.write_all(suite_yaml.as_bytes()).unwrap();
        
        // Change current directory to somewhere else
        let original_dir = std::env::current_dir().unwrap();
        std::env::set_current_dir(&temp_dir).unwrap();
        
        // Load and validate suite (should work despite being in different directory)
        let config = SuiteConfig::from_file(&suite_file).unwrap();
        let result = config.validate();
        
        // Restore original directory
        std::env::set_current_dir(&original_dir).unwrap();
        
        // Cleanup
        fs::remove_dir_all(&temp_dir).unwrap();
        
        // Assert validation passed
        assert!(result.is_ok(), "Validation should pass with relative path resolved: {:?}", result);
        
        // Assert path was resolved correctly
        assert!(config.experiments[0].model.path.contains("test_model.onnx"));
        assert!(Path::new(&config.experiments[0].model.path).is_absolute() || 
                Path::new(&config.experiments[0].model.path).exists(),
                "Model path should be resolved: {}", config.experiments[0].model.path);
    }
}
