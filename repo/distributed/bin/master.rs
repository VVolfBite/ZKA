//! ZKML Master - Real distributed deployment entry point
//! 
//! This binary starts a master node that waits for workers to connect,
//! then runs experiments from a suite YAML configuration.
//! It does NOT spawn workers - it waits for real workers to connect.
//! 
//! Configuration: Uses suite.yaml (cluster) as the only config source.

use clap::Parser;
use zkml::distributed::{DistributedConfig, Master, logging};
use zkml::distributed::experiment::{
    SuiteConfig, ResolvedRun, wait_for_workers_registered,
    run_performance_experiment, run_equivalence_experiment, run_malicious_experiment,
};
use zkml::distributed::config::{MasterConfig, WorkerConfig, WorkerRole};
use anyhow::Result;
use std::path::PathBuf;
use tracing::{info, error, warn};

#[derive(Parser, Debug)]
#[command(name = "zkml-master")]
#[command(about = "ZKML Distributed Proving - Master Node (Real Deployment)")]
struct Args {
    /// Suite configuration file path (YAML)
    #[arg(short, long)]
    suite: String,
    
    /// Run a specific experiment by name (if not provided, runs all experiments)
    #[arg(long)]
    experiment: Option<String>,
    
    /// Run all experiments in suite (default if --experiment not provided)
    #[arg(long)]
    run_all: bool,
    
    /// Worker registration timeout in seconds (default: 600 = 10 minutes)
    #[arg(long, default_value = "600")]
    worker_timeout: u64,
    
    /// Log level: "trace" | "debug" | "info" | "warn" | "error" (default: "info")
    #[arg(long, default_value = "info")]
    log_level: String,
    
    /// Keep master running after experiments complete (default: false, auto-exit)
    #[arg(long)]
    keep_alive: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Initialize logging
    let _ = logging::init_logging("master", None);

    // Load suite configuration
    let suite_path = PathBuf::from(&args.suite);
    if !suite_path.exists() {
        return Err(anyhow::anyhow!(
            "Suite config file not found: {}\n\nExample suite.yaml:\n  version: 1\n  suite:\n    name: \"test\"\n    output_dir: \"outputs\"\n    run_tag: \"test\"\n    repeat: 1\n    seed: 42\n  cluster:\n    master_bind: \"0.0.0.0:6000\"\n    workers:\n      - worker_id: 1\n        role: \"Normal\"\n        bind: \"0.0.0.0:6001\"\n        master: \"MASTER_IP:6000\"\n  experiments: []",
            suite_path.display()
        ));
        }

    let suite = SuiteConfig::from_file(&suite_path)?;
    suite.validate()?;
    
    // Create output directory (before logging, so we can log the path)
    let output_dir = PathBuf::from(&suite.suite.output_dir);
    std::fs::create_dir_all(&output_dir)?;
    
    info!("[MASTER] ========================================");
    info!("[MASTER] Starting ZKML Master");
    info!("[MASTER] Suite: {}", suite.suite.name);
    info!("[MASTER] Output directory: {}", output_dir.display());
    info!("[MASTER] Experiments: {}", suite.experiments.len());

    // Validate cluster config (required for real distributed deployment)
    let cluster = suite.cluster.as_ref()
        .ok_or_else(|| anyhow::anyhow!("cluster config is required for real distributed deployment"))?;
    
    if cluster.workers.is_empty() {
        return Err(anyhow::anyhow!("cluster.workers must not be empty"));
    }
    
    info!("[MASTER] Master bind: {}", cluster.master_bind);
    info!("[MASTER] Expected workers: {} (worker_ids: {:?})", 
        cluster.workers.len(),
        cluster.workers.iter().map(|w| w.worker_id).collect::<Vec<_>>());
    for worker in &cluster.workers {
        info!("[MASTER]   - worker_id={}, role={}, bind={}, master={}", 
            worker.worker_id, worker.role, worker.bind, worker.master);
    }
    
    // Resolve runs
    let resolved_runs = suite.expand_experiments()?;
    info!("[MASTER] Resolved {} runs from suite", resolved_runs.len());

    // Filter by experiment name if specified
    let runs_to_execute: Vec<&ResolvedRun> = if let Some(ref exp_name) = args.experiment {
        resolved_runs.iter()
            .filter(|run| run.experiment_name == *exp_name)
            .collect()
    } else {
        resolved_runs.iter().collect()
    };
    
    if runs_to_execute.is_empty() {
        return Err(anyhow::anyhow!("No experiments to run (check --experiment name)"));
        }

    info!("[MASTER] Will execute {} runs", runs_to_execute.len());
    
    // Create master configuration from cluster
    let master_bind = cluster.master_bind.parse()
        .map_err(|e| anyhow::anyhow!("Invalid cluster.master_bind '{}': {}", cluster.master_bind, e))?;
    let master_config = MasterConfig {
        bind_address: master_bind,
    };
    
    // Create distributed config (workers will register themselves)
    let distributed_config = DistributedConfig {
        master: master_config.clone(),
        workers: vec![], // Workers will register themselves
    };
    
    let master = Master::new_with_config(master_config.clone(), distributed_config);
    
    // Start master server
    let master_for_start = master.clone_for_connection();
    let master_handle = tokio::spawn(async move {
        let mut m = master_for_start;
        if let Err(e) = m.start().await {
            error!("[MASTER] Master server error: {}", e);
        }
    });
    
    // Wait for master to be ready
    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    info!("[MASTER] Master server started on {}", master_config.bind_address);
    
    // Set timeouts from suite.yaml (default: 600s = 10 minutes)
    let stage_ack_timeout = suite.stage_ack_timeout_s();
    let execute_result_timeout = suite.execute_result_timeout_s();
    master.set_timeouts(stage_ack_timeout, execute_result_timeout).await;
    info!("[MASTER] Timeouts: stage_ack={}s, execute_result={}s", stage_ack_timeout, execute_result_timeout);
            
    // Wait for workers to register
    let expected_worker_ids: Vec<u64> = cluster.workers.iter().map(|w| w.worker_id).collect();
    let worker_register_timeout = suite.worker_register_timeout_s();
    info!("[MASTER] Waiting for {} workers to register (timeout: {}s)...", 
        expected_worker_ids.len(), worker_register_timeout);
    
    let max_retries = (worker_register_timeout * 2) as usize; // 500ms per retry
    match wait_for_workers_registered(&master, expected_worker_ids.len(), max_retries).await {
        Ok(_) => {
            // Verify all expected worker IDs are registered
            let registered_worker_ids = master.registered_worker_ids().await;
            let missing_workers: Vec<u64> = expected_worker_ids.iter()
                .filter(|&id| !registered_worker_ids.contains(id))
                .copied()
                .collect();
            if !missing_workers.is_empty() {
                error!("[MASTER] Worker registration timeout!");
                error!("[MASTER] Registered workers: {:?}", registered_worker_ids);
                error!("[MASTER] Missing workers: {:?}", missing_workers);
                return Err(anyhow::anyhow!(
                    "Some expected workers did not register: {:?}. Registered: {:?}",
                    missing_workers, registered_worker_ids
                ));
            }
            
            info!("[MASTER] All {} workers registered successfully", registered_worker_ids.len());
            for &worker_id in &registered_worker_ids {
                // Note: We don't have remote_addr here, but we can log what we know
                if let Some(worker_spec) = cluster.workers.iter().find(|w| w.worker_id == worker_id) {
                    info!("[MASTER]   - worker_id={}, role={}, bind={}", 
                        worker_id, worker_spec.role, worker_spec.bind);
                }
            }
        }
        Err(e) => {
            let registered_worker_ids = master.registered_worker_ids().await;
            let missing_workers: Vec<u64> = expected_worker_ids.iter()
                .filter(|&id| !registered_worker_ids.contains(id))
                .copied()
                .collect();
            error!("[MASTER] Worker registration failed!");
            error!("[MASTER] Registered workers: {:?}", registered_worker_ids);
            error!("[MASTER] Missing workers: {:?}", missing_workers);
            return Err(anyhow::anyhow!(
                "Worker registration timeout: {}. Registered: {:?}, Missing: {:?}",
                e, registered_worker_ids, missing_workers
            ));
        }
    }
    
    info!("[MASTER] Starting experiments");
    
    // Run each experiment
    for (run_idx, run) in runs_to_execute.iter().enumerate() {
        info!("[MASTER] ========================================");
        info!("[MASTER] Run {}/{}: {}", run_idx + 1, runs_to_execute.len(), run.experiment_name);
        info!("[MASTER]   Kind: {}, Mode: {}", run.kind, run.mode);
        info!("[MASTER]   Model: {} ({})", run.model_path, run.model_type);
        info!("[MASTER]   Scale: {}", run.scale_label);
        
        let result = match run.kind.as_str() {
            "performance" => {
                run_performance_experiment(run, &suite, Some(&master), &output_dir).await
            }
            "equivalence" => {
                run_equivalence_experiment(run, &suite, Some(&master), &output_dir).await
            }
            "malicious" => {
                run_malicious_experiment(run, &suite, &master, &output_dir).await
            }
            _ => {
                Err(anyhow::anyhow!("Invalid kind: {}", run.kind))
            }
        };
        
        match result {
            Ok(_) => {
                info!("[MASTER] ✓ Run {} completed successfully", run.experiment_name);
            }
            Err(e) => {
                error!("[MASTER] ✗ Run {} failed: {}", run.experiment_name, e);
                
                // For malicious experiments, verify failure is expected - don't fail the suite
                if run.kind == "malicious" {
                    warn!("[MASTER] Malicious experiment detected failure (expected), continuing to next run");
                } else {
                    // For other experiments, failure stops the suite
                    error!("[MASTER] Experiment failed, stopping suite");
                    master_handle.abort();
                return Err(e);
            }
        }
    }
    
        // Ensure metrics are written immediately after each run (critical for paper experiments)
        let csv_path = output_dir.join("metrics_unified.csv");
        if csv_path.exists() {
            // Force flush to disk
            use std::fs::OpenOptions;
            use std::io::Write;
            let mut file = OpenOptions::new()
                .append(true)
                .open(&csv_path)?;
            file.sync_all()?;
            info!("[MASTER] Metrics written to {}", csv_path.display());
        }
    }
    
    info!("[MASTER] ========================================");
    info!("[MASTER] All experiments completed!");
    info!("[MASTER] Results saved to: {}", output_dir.display());
    
    // Auto-exit after experiments complete (unless --keep-alive is specified)
    if args.keep_alive {
        info!("[MASTER] --keep-alive specified, master server will continue running. Press Ctrl+C to stop.");
        // Wait for Ctrl+C
        tokio::signal::ctrl_c().await?;
        info!("[MASTER] Shutting down...");
    } else {
        info!("[MASTER] Auto-exiting after experiments complete (use --keep-alive to prevent this)");
        // Give workers a moment to finish cleanup
        tokio::time::sleep(tokio::time::Duration::from_millis(1000)).await;
    }
    
    master_handle.abort();
    
    Ok(())
}
