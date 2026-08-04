//! Experiment runner for suite-based experiments
//! 
//! This binary loads a suite YAML configuration and runs experiments,
//! outputting unified metrics CSV with metadata.

use clap::Parser;
use zkml::distributed::experiment::{
    SuiteConfig, ResolvedRun,
    run_performance_experiment, run_equivalence_experiment, run_malicious_experiment,
};
use zkml::distributed::master::Master;
use zkml::distributed::config::{MasterConfig, WorkerConfig, WorkerRole, DistributedConfig};
use zkml::distributed::worker::Worker;
use zkml::{Context, Element, FloatOnnxLoader, model::InferenceTrace};
use zkml::quantization::{TensorFielder, AbsoluteMax};
use anyhow::Result;
use goldilocks::GoldilocksExt2;
use std::path::PathBuf;
use tracing::{info, error, warn};
use chrono::Local;

type F = GoldilocksExt2;

#[derive(Parser, Debug)]
#[command(name = "zkml-runner")]
#[command(about = "ZKML Experiment Runner - Run experiments from suite YAML config")]
struct Args {
    /// Suite configuration file path (YAML)
    #[arg(short, long)]
    config: String,
    
    /// Log level: "trace" | "debug" | "info" | "warn" | "error" (default: "info")
    #[arg(long, default_value = "info")]
    log_level: String,
}

/// Generate timestamped output directory
fn make_timestamped_output_dir(base_dir: &str) -> PathBuf {
    let timestamp = Local::now().format("%Y%m%d_%H%M%S").to_string();
    let mut path = PathBuf::from(base_dir);
    path.push(timestamp);
    path
}

/// Wrapper for run_performance_experiment that spawns workers for runner mode
async fn run_performance_experiment_runner(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
) -> Result<()> {
    match run.mode.as_str() {
        "local" => {
            run_local_experiment(run, suite, output_dir).await
        }
        "distributed" => {
            let master = spawn_master_and_workers_for_run(run, suite).await?;
            run_performance_experiment(run, suite, Some(&master), output_dir).await
        }
        "both" => {
            // Run local
            run_local_experiment(run, suite, output_dir).await?;
            // Run distributed
            let master = spawn_master_and_workers_for_run(run, suite).await?;
            run_performance_experiment(run, suite, Some(&master), output_dir).await
        }
        _ => {
            Err(anyhow::anyhow!("Invalid mode for performance: {}", run.mode))
        }
    }
}

/// Wrapper for run_equivalence_experiment that spawns workers for runner mode
async fn run_equivalence_experiment_runner(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
) -> Result<()> {
    let master = spawn_master_and_workers_for_run(run, suite).await?;
    run_equivalence_experiment(run, suite, Some(&master), output_dir).await
}

/// Wrapper for run_malicious_experiment that spawns workers for runner mode
async fn run_malicious_experiment_runner(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
) -> Result<()> {
    let master = spawn_master_and_workers_for_run(run, suite).await?;
    run_malicious_experiment(run, suite, &master, output_dir).await
}

/// Spawn master and workers for a run (runner mode only)
async fn spawn_master_and_workers_for_run(
    run: &ResolvedRun,
    _suite: &SuiteConfig,
) -> Result<Master> {
    // Port allocation helper
    const PORT_POOL_START: u16 = 43111;
    const PORT_POOL_END: u16 = 43250;
    
    fn try_bind_port(port: u16) -> bool {
        use std::net::TcpListener;
        TcpListener::bind(("127.0.0.1", port)).is_ok()
    }
    
    fn allocate_ports_prefer_pool(n: usize) -> Vec<u16> {
        let mut ports = Vec::new();
        for port in PORT_POOL_START..=PORT_POOL_END {
            if ports.len() >= n {
                break;
            }
            if try_bind_port(port) {
                ports.push(port);
            }
        }
        while ports.len() < n {
            if let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") {
                if let Ok(addr) = listener.local_addr() {
                    let port = addr.port();
                    if !ports.contains(&port) {
                        ports.push(port);
                    }
                }
            }
        }
        ports
    }
    
    // Port allocation with retry (up to 20 times)
    let mut master_config_opt = None;
    let mut worker_configs_opt = None;
    let mut master_address_opt = None;
    
    for retry in 0..20 {
        let ports = if let Ok(port_str) = std::env::var("RUNNER_BASE_PORT") {
            let base_port = port_str.parse::<u16>()
                .map_err(|e| anyhow::anyhow!("Invalid RUNNER_BASE_PORT: {}", e))?;
            let mut ports = vec![base_port];
            for i in 1..=run.num_workers {
                ports.push(base_port + i as u16);
            }
            ports
        } else {
            allocate_ports_prefer_pool(1 + run.num_workers)
        };
        
        let master_port = ports[0];
        let worker_ports = &ports[1..];
        
        // Try to bind master port
        let master_addr_str = format!("127.0.0.1:{}", master_port);
        if let Ok(addr) = master_addr_str.parse() {
            master_config_opt = Some(MasterConfig { bind_address: addr });
            master_address_opt = Some(addr);
            
            // Create worker configs
            let mut worker_configs = Vec::new();
            for (i, &port) in worker_ports.iter().enumerate().take(run.num_workers) {
                let role = if i < run.malicious_roles.len() {
                    run.malicious_roles[i]
                } else {
                    WorkerRole::Normal
                };
                let worker_id = i as u64;
                if let Ok(bind_addr) = format!("127.0.0.1:{}", port).parse() {
                    worker_configs.push(WorkerConfig {
                        node_ids: vec![i as u64 + 1],
                        worker_id: Some(worker_id),
                        bind_address: bind_addr,
                        master_address: addr,
                        role,
                    });
                }
            }
            
            if worker_configs.len() == run.num_workers {
                worker_configs_opt = Some(worker_configs);
                break;
            }
        }
        
        if retry < 19 {
            tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
        }
    }
    
    let master_config = master_config_opt.ok_or_else(|| anyhow::anyhow!("Failed to allocate ports after 20 retries"))?;
    let worker_configs = worker_configs_opt.ok_or_else(|| anyhow::anyhow!("Failed to create worker configs"))?;
    let master_address = master_address_opt.unwrap();
    
    info!("[RUNNER] Using master_port={}, worker_ports={:?}", master_address.port(), 
        worker_configs.iter().map(|w| w.bind_address.port()).collect::<Vec<_>>());
    
    // Create master with distributed config
    let distributed_config = DistributedConfig {
        master: master_config.clone(),
        workers: worker_configs.clone(),
    };
    let master = Master::new_with_config(master_config.clone(), distributed_config);
    
    // Start master task
    let master_for_start = master.clone_for_connection();
    let _master_handle = tokio::spawn(async move {
        let mut m = master_for_start;
        let _ = m.start().await;
    });
    
    // Wait for master to be ready
    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    
    // Start workers
    let mut _worker_handles = Vec::new();
    for config in worker_configs {
        let config_clone = config.clone();
        let handle = tokio::spawn(async move {
            let mut worker = Worker::new(config_clone);
            let _ = worker.start().await;
        });
        _worker_handles.push(handle);
    }
    
    // Wait for workers to register
    let mut retries = 0;
    loop {
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        let master_check = master.clone_for_connection();
        let registered_count = master_check.registered_worker_ids().await.len();
        if registered_count >= run.num_workers {
            info!("[RUNNER] All {} workers registered and ready", run.num_workers);
            break;
        }
        retries += 1;
        if retries >= 20 {
            return Err(anyhow::anyhow!(
                "Timeout waiting for workers: expected {}, got {}",
                run.num_workers,
                registered_count
            ));
        }
    }
    
    Ok(master)
}

/// OLD run_malicious_experiment - DEPRECATED, use shared run_malicious_experiment from experiment::run
/// This is kept temporarily for reference but should be removed
#[allow(dead_code)]
async fn _old_run_malicious_experiment(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
) -> Result<()> {
    info!("[MALICIOUS] Running malicious detection test: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    if run.num_workers == 0 {
        return Err(anyhow::anyhow!("Malicious experiment requires num_workers > 0"));
    }
    
    if run.malicious_roles.is_empty() {
        return Err(anyhow::anyhow!("Malicious experiment requires malicious_roles to be specified"));
    }
    
    // Load model
    let (model, md) = FloatOnnxLoader::new(&run.model_path)
        .with_scaling_strategy(Box::new(AbsoluteMax::new()))
        .build()?;
    
    // Generate context
    let ctx = Context::<F>::generate(&model, None)?;
    
    // Run inference
    let input_size = model.input_shape().iter().product::<usize>();
    let input_data: Vec<f32> = vec![0.5f32; input_size];
    let quantized_input: Vec<Element> = input_data.iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    
    // Save output for verification
    let output_tensor = trace.final_output().clone();
    
    // Create master and workers with dynamic ports (prefer pool, with retry)
    use zkml::distributed::config::{MasterConfig, WorkerConfig, WorkerRole, DistributedConfig};
    use zkml::distributed::worker::Worker;
    
    // Port allocation helper (inline, since test_utils is test-only)
    const PORT_POOL_START: u16 = 43111;
    const PORT_POOL_END: u16 = 43250;
    
    fn try_bind_port(port: u16) -> bool {
        use std::net::TcpListener;
        TcpListener::bind(("127.0.0.1", port)).is_ok()
    }
    
    fn allocate_ports_prefer_pool(n: usize) -> Vec<u16> {
        let mut ports = Vec::new();
        for port in PORT_POOL_START..=PORT_POOL_END {
            if ports.len() >= n {
                break;
            }
            if try_bind_port(port) {
                ports.push(port);
            }
        }
        while ports.len() < n {
            if let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") {
                if let Ok(addr) = listener.local_addr() {
                    let port = addr.port();
                    if !ports.contains(&port) {
                        ports.push(port);
                    }
                }
            }
        }
        ports
    }
    
    // Port allocation with retry (up to 20 times)
    let mut master_config_opt = None;
    let mut worker_configs_opt = None;
    let mut master_address_opt = None;
    
    for retry in 0..20 {
        let ports = if let Ok(port_str) = std::env::var("RUNNER_BASE_PORT") {
            let base_port = port_str.parse::<u16>()
                .map_err(|e| anyhow::anyhow!("Invalid RUNNER_BASE_PORT: {}", e))?;
            let mut ports = vec![base_port];
            for i in 1..=run.num_workers {
                ports.push(base_port + i as u16);
            }
            ports
        } else {
            // Use pool allocation strategy
            allocate_ports_prefer_pool(1 + run.num_workers)
        };
        
        let master_port = ports[0];
        let worker_ports = &ports[1..];
        
        // Try to bind master port
        let master_addr_str = format!("127.0.0.1:{}", master_port);
        if let Ok(addr) = master_addr_str.parse() {
            master_config_opt = Some(MasterConfig { bind_address: addr });
            master_address_opt = Some(addr);
            
            // Create worker configs
            let mut worker_configs = Vec::new();
            for (i, &port) in worker_ports.iter().enumerate().take(run.num_workers) {
                let role = if i < run.malicious_roles.len() {
                    run.malicious_roles[i]
                } else {
                    WorkerRole::Normal
                };
                let worker_id = i as u64;
                if let Ok(bind_addr) = format!("127.0.0.1:{}", port).parse() {
                    worker_configs.push(WorkerConfig {
                        node_ids: vec![i as u64 + 1],
                        worker_id: Some(worker_id),
                        bind_address: bind_addr,
                        master_address: addr,
                        role,
                    });
                }
            }
            
            if worker_configs.len() == run.num_workers {
                worker_configs_opt = Some(worker_configs);
                break;
            }
        }
        
        if retry < 19 {
            tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
        }
    }
    
    let master_config = master_config_opt.ok_or_else(|| anyhow::anyhow!("Failed to allocate ports after 20 retries"))?;
    let worker_configs = worker_configs_opt.ok_or_else(|| anyhow::anyhow!("Failed to create worker configs"))?;
    let master_address = master_address_opt.unwrap();
    
    info!("[MALICIOUS] Using master_port={}, worker_ports={:?}", master_address.port(), 
        worker_configs.iter().map(|w| w.bind_address.port()).collect::<Vec<_>>());
    
    // Save Abnormal worker IDs before moving worker_configs
    let abnormal_worker_ids: Vec<i64> = worker_configs.iter()
        .filter(|c| c.role == WorkerRole::Abnormal)
        .filter_map(|c| c.worker_id.map(|id| id as i64))
        .collect();
    
    // Create master with distributed config
    let distributed_config = DistributedConfig {
        master: master_config.clone(),
        workers: worker_configs.clone(),
    };
    let master = Master::new_with_config(master_config.clone(), distributed_config);
    
    // Start master task
    let master_for_start = master.clone_for_connection();
    let master_handle = tokio::spawn(async move {
        let mut m = master_for_start;
        let _ = m.start().await;
    });
    
    // Wait for master to be ready
    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    
    // Start workers
    let mut worker_handles = Vec::new();
    for config in worker_configs {
        let config_clone = config.clone();
        let handle = tokio::spawn(async move {
            let mut worker = Worker::new(config_clone);
            let _ = worker.start().await;
        });
        worker_handles.push(handle);
    }
    
    // Wait for workers to register
    let mut retries = 0;
    loop {
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        let master_check = master.clone_for_connection();
        let registered_count = master_check.registered_worker_ids().await.len();
        if registered_count >= run.num_workers {
            info!("[MALICIOUS] All {} workers registered and ready", run.num_workers);
            break;
        }
        retries += 1;
        if retries >= 20 {
            // Cleanup and return error
            master_handle.abort();
            for handle in worker_handles {
                handle.abort();
            }
            return Err(anyhow::anyhow!(
                "Timeout waiting for workers: expected {}, got {}",
                run.num_workers,
                registered_count
            ));
        }
    }
    
    // Run distributed proving (minimal: just enough to trigger at least one task)
    let trace_provable_for_prove = trace.provable_steps();
    let prove_result = master.prove_distributed_with_timing(
        &model,
        &trace,
        &ctx,
    ).await;
    
    // Verify proof (this is where we detect malicious behavior)
    let mut malicious_detected = 0u8;
    let mut malicious_error_kind = String::new();
    let mut malicious_error_msg = String::new();
    
    match &prove_result {
        Ok((output_proof, _, _)) => {
            // Try to verify
            use zkml::iop::verifier::IO;
            use zkml::verify;
            let mut verifier_transcript = zkml::default_transcript();
            let input_fields = TensorFielder::to_fields(input_tensor);
            let output_fields = TensorFielder::to_fields(output_tensor);
            let io = IO::new(input_fields, output_fields);
            
            match verify(ctx.clone(), output_proof.clone(), io, &mut verifier_transcript) {
                Ok(_) => {
                    // Verification succeeded - malicious behavior not detected
                    malicious_detected = 0;
                    malicious_error_kind = "none".to_string();
                    malicious_error_msg = "Verification succeeded".to_string();
                }
                Err(e) => {
                    // Verification failed - malicious behavior detected
                    malicious_detected = 1;
                    malicious_error_kind = "verify_failed".to_string();
                    malicious_error_msg = format!("{}", e);
                    if malicious_error_msg.len() > 200 {
                        malicious_error_msg.truncate(200);
                    }
                }
            }
        }
        Err(e) => {
            // Master returned error - malicious behavior detected
            malicious_detected = 1;
            malicious_error_kind = "proof_invalid".to_string();
            malicious_error_msg = format!("{}", e);
            if malicious_error_msg.len() > 200 {
                malicious_error_msg.truncate(200);
            }
        }
    }
    
    // Get last layer verify worker ID and node ID (priority)
    let mut detected_worker_id = master.get_last_layer_verify_worker_id().await
        .map(|id| id as i64)
        .unwrap_or(-1);
    let mut detected_node_id = master.get_last_layer_verify_node_id().await
        .map(|id| id as i64)
        .unwrap_or(-1);
    
    // Fallback: if detected_worker_id is -1, use first Abnormal worker from config
    if detected_worker_id == -1 {
        if let Some(&first_abnormal_id) = abnormal_worker_ids.first() {
            detected_worker_id = first_abnormal_id;
        }
    }
    
    // If malicious detected, immediately stop (abort master/worker tasks)
    if malicious_detected == 1 {
        info!("[MALICIOUS] Malicious behavior detected! Stopping immediately...");
        master_handle.abort();
        for handle in worker_handles {
            handle.abort();
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(300)).await;
    }
    
    // Create metrics collector and write only e2e row
    use std::sync::{Arc as StdArc, Mutex as StdMutex};
    let metrics = StdArc::new(StdMutex::new(zkml::distributed::metrics::MetricsCollector::new()));
    
    // Create a single e2e unified metric
    let mut e2e_metric = zkml::distributed::metrics::UnifiedMetrics::new(
        metrics.lock().unwrap().current_run_id.clone(),
        0,
        "distributed".to_string(),
        "e2e".to_string(),
        -1,
        "E2E".to_string(),
        "unknown".to_string(),
    );
    
    e2e_metric.set_metadata(
        run.suite_name.clone(),
        run.experiment_name.clone(),
        run.kind.clone(),
        run.model_type.clone(),
        run.scale_label.clone(),
        run.run_tag.clone(),
        run.seed,
        run.repeat_idx,
    );
    e2e_metric.mode = "distributed".to_string();
    e2e_metric.num_workers = run.num_workers;
    e2e_metric.model_path = run.model_path.clone();
    e2e_metric.malicious_expected = 1;
    e2e_metric.malicious_detected = malicious_detected as i32;
    e2e_metric.malicious_detected_worker_id = detected_worker_id;
    e2e_metric.malicious_detected_node_id = detected_node_id;
    e2e_metric.malicious_error_kind = malicious_error_kind;
    e2e_metric.malicious_error_msg = malicious_error_msg;
    
    // Add only this e2e metric (no layer metrics)
    metrics.lock().unwrap().add_unified_metric(e2e_metric);
    
    // Export to CSV
    let csv_path = output_dir.join("metrics_unified.csv");
    metrics.lock().unwrap().export_unified_metrics_csv(&csv_path)?;
    info!("[MALICIOUS] Metrics exported to {}", csv_path.display());
    
    info!("[MALICIOUS] Result: malicious_detected={}, detected_worker_id={}", 
        malicious_detected, detected_worker_id);
    
    Ok(())
}

/// Run a single experiment (local mode)
async fn run_local_experiment(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
) -> Result<()> {
    info!("[LOCAL] Running experiment: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    // Load model
    let (model, md) = FloatOnnxLoader::new(&run.model_path)
        .with_scaling_strategy(Box::new(AbsoluteMax::new()))
        .build()?;
    
    // Generate context
    let ctx = Context::<F>::generate(&model, None)?;
    
    // Run inference
    // Create quantized input (simplified - use default input)
    let input_size = model.input_shape().iter().product::<usize>();
    let input_data: Vec<f32> = vec![0.5f32; input_size];
    let quantized_input: Vec<Element> = input_data.iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    // load_input_flat expects Vec<Element> (flat input)
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    
    // Save output for verification (before trace is consumed)
    let output_tensor = trace.final_output().clone();
    
    // Create metrics collector (use std::sync for prover compatibility)
    use std::sync::{Arc as StdArc, Mutex as StdMutex};
    let metrics = StdArc::new(StdMutex::new(zkml::distributed::metrics::MetricsCollector::new()));
    
    // Create prover with metrics
    use zkml::default_transcript;
    let mut transcript = default_transcript();
    let mut prover = zkml::iop::prover::Prover::new(&ctx, &mut transcript);
    prover = prover.with_metrics(StdArc::clone(&metrics));
    
    // Run local proving (trace is consumed here)
    let output_proof = prover.prove(trace)?;
    
    // Verify proof
    use zkml::iop::verifier::IO;
    use zkml::verify;
    let mut verifier_transcript = default_transcript();
    // Use saved input and output tensors
    let input_fields = TensorFielder::to_fields(input_tensor);
    let output_fields = TensorFielder::to_fields(output_tensor);
    let io = IO::new(input_fields, output_fields);
    
    let mut metrics_guard = metrics.lock().unwrap();
    let verify_start = std::time::Instant::now();
    verify(ctx, output_proof.clone(), io, &mut verifier_transcript)?;
    let verify_time_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
    metrics_guard.set_verify_time(verify_time_ms);
    
    // Set metadata for all unified metrics
    for m in &mut metrics_guard.unified_metrics {
        m.set_metadata(
            run.suite_name.clone(),
            run.experiment_name.clone(),
            run.kind.clone(),
            run.model_type.clone(),
            run.scale_label.clone(),
            run.run_tag.clone(),
            run.seed,
            run.repeat_idx,
        );
        // Set mode and model_path
        m.mode = "local".to_string();
        m.model_path = run.model_path.clone();
    }
    
    // Export to CSV
    let csv_path = output_dir.join("metrics_unified.csv");
    metrics_guard.export_unified_metrics_csv(&csv_path)?;
    info!("[LOCAL] Metrics exported to {}", csv_path.display());
    
    Ok(())
}

/// Run a single experiment (distributed mode)
async fn run_distributed_experiment(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
) -> Result<()> {
    run_distributed_experiment_with_roles(run, suite, output_dir, &[]).await
}

/// Run a single experiment (distributed mode) with specified worker roles
async fn run_distributed_experiment_with_roles(
    run: &ResolvedRun,
    suite: &SuiteConfig,
    output_dir: &PathBuf,
    malicious_roles: &[WorkerRole],
) -> Result<()> {
    info!("[DISTRIBUTED] Running experiment: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    if run.num_workers == 0 {
        return Err(anyhow::anyhow!("Distributed mode requires num_workers > 0"));
    }
    
    // Load model
    let (model, md) = FloatOnnxLoader::new(&run.model_path)
        .with_scaling_strategy(Box::new(AbsoluteMax::new()))
        .build()?;
    
    // Generate context
    let ctx = Context::<F>::generate(&model, None)?;
    
    // Run inference
    // Create quantized input (simplified - use default input)
    let input_size = model.input_shape().iter().product::<usize>();
    let input_data: Vec<f32> = vec![0.5f32; input_size];
    let quantized_input: Vec<Element> = input_data.iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    // load_input_flat expects Vec<Element> (flat input)
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    
    // Save output for verification (before trace is consumed)
    let output_tensor = trace.final_output().clone();
    
    // Create master and workers with dynamic ports (prefer pool)
    use zkml::distributed::config::{MasterConfig, WorkerConfig, WorkerRole, DistributedConfig};
    use zkml::distributed::worker::Worker;
    
    // Port allocation (inline implementation, since test_utils is test-only)
    const PORT_POOL_START: u16 = 43111;
    const PORT_POOL_END: u16 = 43250;
    
    fn try_bind_port(port: u16) -> bool {
        use std::net::TcpListener;
        TcpListener::bind(("127.0.0.1", port)).is_ok()
    }
    
    fn allocate_ports_prefer_pool(n: usize) -> Vec<u16> {
        let mut ports = Vec::new();
        // Try pool first
        for port in PORT_POOL_START..=PORT_POOL_END {
            if ports.len() >= n {
                break;
            }
            if try_bind_port(port) {
                ports.push(port);
            }
        }
        // Fill remaining with random ports
        while ports.len() < n {
            if let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") {
                if let Ok(addr) = listener.local_addr() {
                    let port = addr.port();
                    if !ports.contains(&port) {
                        ports.push(port);
                    }
                }
            }
        }
        ports
    }
    
    // Allocate ports (1 master + num_workers)
    let ports = if let Ok(port_str) = std::env::var("RUNNER_BASE_PORT") {
        let base_port = port_str.parse::<u16>()
            .map_err(|e| anyhow::anyhow!("Invalid RUNNER_BASE_PORT: {}", e))?;
        // Use sequential ports from base_port
        let mut ports = vec![base_port];
        for i in 1..=run.num_workers {
            ports.push(base_port + i as u16);
        }
        ports
    } else {
        // Use pool allocation strategy
        allocate_ports_prefer_pool(1 + run.num_workers)
    };
    
    let master_port = ports[0];
    let worker_ports = &ports[1..];
    
    // Create master config
    let master_config = MasterConfig {
        bind_address: format!("127.0.0.1:{}", master_port).parse()?,
    };
    let master_address = master_config.bind_address;
    
    // Create worker configs (with roles if specified)
    let mut worker_configs = Vec::new();
    for (i, &port) in worker_ports.iter().enumerate().take(run.num_workers) {
        let role = if i < malicious_roles.len() {
            malicious_roles[i]
        } else {
            WorkerRole::Normal
        };
        worker_configs.push(WorkerConfig {
            node_ids: vec![i as u64 + 1],
            worker_id: Some(i as u64),
            bind_address: format!("127.0.0.1:{}", port).parse()?,
            master_address,
            role,
        });
    }
    
    info!("[RUNNER] Using master_port={}, worker_ports={:?}", master_port, worker_ports);
    
    // Create master with distributed config
    let distributed_config = DistributedConfig {
        master: master_config.clone(),
        workers: worker_configs.clone(),
    };
    let master = Master::new_with_config(master_config.clone(), distributed_config);
    
    // Start master task
    let master_for_start = master.clone_for_connection();
    let master_handle = tokio::spawn(async move {
        let mut m = master_for_start;
        let _ = m.start().await;
    });
    
    // Wait for master to be ready
    tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    
    // Start workers
    let mut worker_handles = Vec::new();
    for config in worker_configs {
        let config_clone = config.clone();
        let handle = tokio::spawn(async move {
            let mut worker = Worker::new(config_clone);
            let _ = worker.start().await;
        });
        worker_handles.push(handle);
    }
    
    // Wait for workers to be ready and register
    tokio::time::sleep(tokio::time::Duration::from_millis(1000)).await;
    
    // Wait for workers to register with master
    let mut retries = 0;
    loop {
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
        let master_check = master.clone_for_connection();
        let registered_count = master_check.registered_worker_ids().await.len();
        if registered_count >= run.num_workers {
            info!("[DISTRIBUTED] All {} workers registered and ready", run.num_workers);
            break;
        }
        retries += 1;
        if retries >= 20 {
            return Err(anyhow::anyhow!(
                "Timeout waiting for workers: expected {}, got {}",
                run.num_workers,
                registered_count
            ));
        }
    }
    
    // Run distributed proving
    // Note: prove_distributed_with_timing signature: (model, trace, ctx) -> (proof, data_prep, compute)
    let trace_provable_for_prove = trace.provable_steps();
    let (output_proof, _data_prep, _compute) = master.prove_distributed_with_timing(
        &model,
        &trace,
        &ctx,
    ).await?;
    
    // Get metrics from master
    let mut metrics_guard = master.get_metrics().await
        .ok_or_else(|| anyhow::anyhow!("Failed to get metrics from master"))?;
    
    // Verify proof
    use zkml::iop::verifier::IO;
    use zkml::iop::verifier::verify;
    let mut verifier_transcript = zkml::default_transcript();
    // Use saved input and output tensors
    let input_fields = TensorFielder::to_fields(input_tensor);
    let output_fields = TensorFielder::to_fields(output_tensor);
    let io = IO::new(input_fields, output_fields);
    
    let verify_start = std::time::Instant::now();
    verify(ctx.clone(), output_proof.clone(), io, &mut verifier_transcript)?;
    let verify_time_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
    metrics_guard.set_verify_time(verify_time_ms);
    
    // Set metadata for all unified metrics
    for m in &mut metrics_guard.unified_metrics {
        m.set_metadata(
            run.suite_name.clone(),
            run.experiment_name.clone(),
            run.kind.clone(),
            run.model_type.clone(),
            run.scale_label.clone(),
            run.run_tag.clone(),
            run.seed,
            run.repeat_idx,
        );
        // Set mode, num_workers, and model_path
        m.mode = "distributed".to_string();
        m.num_workers = run.num_workers;
        m.model_path = run.model_path.clone();
        
        // Set malicious fields if applicable
        if run.kind == "malicious" {
            m.malicious_expected = 1;
            // malicious_detected will be set based on result
        }
        if run.kind == "equivalence" {
            // equivalence_pass will be set based on result
        }
    }
    
    // Export to CSV
    let csv_path = output_dir.join("metrics_unified.csv");
    metrics_guard.export_unified_metrics_csv(&csv_path)?;
    info!("[DISTRIBUTED] Metrics exported to {}", csv_path.display());
    
    // Cleanup resources: abort master and worker tasks
    info!("[DISTRIBUTED] Cleaning up resources (aborting master and worker tasks)...");
    master_handle.abort();
    for handle in worker_handles {
        handle.abort();
    }
    
    // Wait for ports to be released (200-500ms)
    tokio::time::sleep(tokio::time::Duration::from_millis(300)).await;
    info!("[DISTRIBUTED] Resources cleaned up, ports released");
    
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    
    // Initialize logging (use a simple tracing init for runner)
    use tracing_subscriber::EnvFilter;
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::new(&args.log_level))
        .init();
    
    info!("[RUNNER] Loading suite config from: {}", args.config);
    
    // Load suite config
    let suite = SuiteConfig::from_file(&args.config)?;
    suite.validate()?;
    
    info!("[RUNNER] Suite: {} (version {})", suite.suite.name, suite.version);
    info!("[RUNNER] Output dir: {}", suite.suite.output_dir);
    info!("[RUNNER] Run tag: {}", suite.suite.run_tag);
    info!("[RUNNER] Repeat: {}", suite.suite.repeat);
    info!("[RUNNER] Seed: {}", suite.suite.seed);
    info!("[RUNNER] Experiments: {}", suite.experiments.len());
    
    // Expand experiments (handle matrix)
    let resolved_runs = suite.expand_experiments()?;
    info!("[RUNNER] Expanded to {} runs", resolved_runs.len());
    
    // Use output directory from suite config (no timestamp subdirectory)
    let output_dir = PathBuf::from(&suite.suite.output_dir);
    std::fs::create_dir_all(&output_dir)?;
    info!("[RUNNER] Output directory: {}", output_dir.display());
    
    // Run each resolved run
    for (run_idx, run) in resolved_runs.iter().enumerate() {
        info!("[RUNNER] ========================================");
        info!("[RUNNER] Run {}/{}: {} (repeat {})", run_idx + 1, resolved_runs.len(), run.experiment_name, run.repeat_idx);
        info!("[RUNNER] Kind: {}, Mode: {}", run.kind, run.mode);
        info!("[RUNNER] Model: {} ({})", run.model_path, run.model_type);
        if run.num_workers > 0 {
            info!("[RUNNER] Workers: {}", run.num_workers);
        }
        
        // Run based on kind
        match run.kind.as_str() {
            "performance" => {
                if let Err(e) = run_performance_experiment_runner(run, &suite, &output_dir).await {
                    error!("[RUNNER] Performance experiment failed: {}", e);
                    return Err(e);
                }
            }
            "equivalence" => {
                if let Err(e) = run_equivalence_experiment_runner(run, &suite, &output_dir).await {
                    error!("[RUNNER] Equivalence experiment failed: {}", e);
                    return Err(e);
                }
            }
            "malicious" => {
                if let Err(e) = run_malicious_experiment_runner(run, &suite, &output_dir).await {
                    error!("[RUNNER] Malicious experiment failed: {}", e);
                    return Err(e);
                }
            }
            _ => {
                return Err(anyhow::anyhow!("Invalid kind: {}", run.kind));
            }
        }
    }
    
    info!("[RUNNER] ========================================");
    info!("[RUNNER] All experiments completed!");
    info!("[RUNNER] Results saved to: {}", output_dir.display());
    
    Ok(())
}
