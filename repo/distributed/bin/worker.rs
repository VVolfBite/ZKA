//! ZKML Worker - Real distributed deployment entry point
//! 
//! This binary starts a worker node that connects to a master.
//! It does NOT spawn workers - it IS the worker.
//! 
//! Configuration: Uses suite.yaml (cluster.workers) as the only config source.

use clap::Parser;
use zkml::distributed::{Worker, logging};
use zkml::distributed::config::{WorkerConfig, WorkerRole};
use zkml::distributed::experiment::{SuiteConfig, detect_worker_config};
use std::path::PathBuf;
use tracing::info;
use anyhow::Context;

#[derive(Parser, Debug)]
#[command(name = "zkml-worker")]
#[command(about = "ZKML Distributed Proving - Worker Node (Real Deployment)")]
struct Args {
    /// Suite configuration file path (YAML)
    #[arg(short, long)]
    suite: String,
    
    /// Hostname or IP address (optional, for auto-detection override)
    #[arg(long)]
    hostname: Option<String>,
    
    /// IP address (optional, for auto-detection override)
    #[arg(long)]
    ip: Option<String>,
    
    /// Log level: "trace" | "debug" | "info" | "warn" | "error" (default: "info")
    #[arg(long, default_value = "info")]
    log_level: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Initialize logging
    let _ = logging::init_logging("worker", None);

    // Load suite configuration
    let suite_path = PathBuf::from(&args.suite);
    if !suite_path.exists() {
        return Err(anyhow::anyhow!(
            "Suite config file not found: {}\n\nExample suite.yaml:\n  version: 1\n  suite:\n    name: \"test\"\n    output_dir: \"outputs\"\n    run_tag: \"test\"\n    repeat: 1\n    seed: 42\n  cluster:\n    master_bind: \"0.0.0.0:6000\"\n    workers:\n      - worker_id: 1\n        role: \"Normal\"\n        bind: \"0.0.0.0:6001\"\n        master: \"MASTER_IP:6000\"\n  experiments: []",
            suite_path.display()
        ));
    }

    let suite = SuiteConfig::from_file(&suite_path)?;
    
    // Auto-detect worker configuration
    // If hostname or ip is provided, set environment variable temporarily
    if let Some(ref hostname) = args.hostname {
        std::env::set_var("ZKML_WORKER_HOSTNAME", hostname);
    }
    if let Some(ref ip) = args.ip {
        std::env::set_var("ZKML_WORKER_IP", ip);
    }
    
    let worker_endpoint = detect_worker_config(&suite)
        .context("Failed to auto-detect worker configuration. Try setting ZKML_WORKER_ID or ZKML_BIND_ADDR environment variable.")?;
    
    // Parse addresses
    let bind_address = worker_endpoint.bind.parse()
        .map_err(|e| anyhow::anyhow!("Invalid bind address '{}': {}", worker_endpoint.bind, e))?;
    let master_address = worker_endpoint.master.parse()
        .map_err(|e| anyhow::anyhow!("Invalid master address '{}': {}", worker_endpoint.master, e))?;

    // Parse role
    let role = match worker_endpoint.role.as_str() {
        "Normal" => WorkerRole::Normal,
        "Abnormal" => WorkerRole::Abnormal,
        _ => return Err(anyhow::anyhow!("Invalid role '{}', must be 'Normal' or 'Abnormal'", worker_endpoint.role)),
    };
    
    // Create WorkerConfig
    let worker_config = WorkerConfig {
        node_ids: vec![], // Will be assigned by master
        worker_id: Some(worker_endpoint.worker_id),
        bind_address,
        master_address,
        role,
    };
    
    info!("[WORKER] Starting worker (worker_id={}, role={:?}, bind_address={}, master_address={})",
        worker_endpoint.worker_id,
        role,
        bind_address,
        master_address
    );

    // Create and start Worker
    let mut worker = Worker::new(worker_config);
    worker.start().await?;

    Ok(())
}
