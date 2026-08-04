//! Shared experiment run logic for both zkml-runner and zkml-master
//! 
//! This module provides reusable functions for running experiments,
//! ensuring consistent behavior and metrics collection across different entry points.
//! 
//! ## Guaranteed E2E Metrics
//! 
//! All experiment functions (`run_local_experiment`, `run_distributed_experiment`, 
//! `run_equivalence_experiment`) guarantee that at least one e2e row will be written 
//! to `metrics_unified.csv`, even if the experiment fails midway.
//! 
//! - **Success**: Full metrics (e2e + layers)
//! - **Failure**: Single e2e row with error info in `malicious_error_kind/msg` fields

use crate::distributed::experiment::{SuiteConfig, ResolvedRun, external_input_len, validate_input_length};
use crate::distributed::master::Master;
use crate::{Context, Element, FloatOnnxLoader, model::InferenceTrace};
use crate::quantization::{TensorFielder, AbsoluteMax};
use anyhow::Result;
use goldilocks::GoldilocksExt2;
use std::path::{Path, PathBuf};
use tracing::{info, error, warn};
use std::sync::{Arc as StdArc, Mutex as StdMutex};

type F = GoldilocksExt2;

/// Extract model name from model path
/// 
/// Examples:
/// - "path/to/mnist_mlp_S.onnx" -> "mnist_mlp_S.onnx"
/// - "D:\\ZKDI\\assets\\models\\mnist_mlp_S.onnx" -> "mnist_mlp_S.onnx"
fn extract_model_name(model_path: &str) -> String {
    Path::new(model_path)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("unknown")
        .to_string()
}

/// Run a performance experiment (local/distributed/both)
pub async fn run_performance_experiment(
    run: &ResolvedRun,
    _suite: &SuiteConfig,
    master: Option<&Master>,
    output_dir: &PathBuf,
) -> Result<()> {
    match run.mode.as_str() {
        "local" => {
            run_local_experiment(run, output_dir).await
        }
        "distributed" => {
            let master = master.ok_or_else(|| anyhow::anyhow!("Master required for distributed mode"))?;
            run_distributed_experiment(run, master, output_dir).await
        }
        "both" => {
            // Run local
            run_local_experiment(run, output_dir).await?;
            // Run distributed
            let master = master.ok_or_else(|| anyhow::anyhow!("Master required for distributed mode"))?;
            run_distributed_experiment(run, master, output_dir).await
        }
        _ => {
            Err(anyhow::anyhow!("Invalid mode for performance: {}", run.mode))
        }
    }
}

/// Run an equivalence experiment (always both local and distributed)
/// 
/// **Guaranteed e2e rows**: Even if local or distributed fails, this function will write
/// at least one e2e row for each mode to metrics_unified.csv with error information.
/// The equivalence_pass field is updated for all existing rows.
pub async fn run_equivalence_experiment(
    run: &ResolvedRun,
    _suite: &SuiteConfig,
    master: Option<&Master>,
    output_dir: &PathBuf,
) -> Result<()> {
    info!("[EQUIVALENCE] Running equivalence check: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    let master = master.ok_or_else(|| anyhow::anyhow!("Master required for equivalence mode"))?;
    
    // Run local proving+verification (will write e2e row even on failure)
    let local_result = run_local_experiment(run, output_dir).await;
    let local_verify_ok = local_result.is_ok();
    if let Err(e) = &local_result {
        error!("[EQUIVALENCE] Local proving/verification failed: {}", e);
        // Note: run_local_experiment already wrote failure e2e row
    }
    
    // Run distributed proving+verification (will write e2e row even on failure)
    let dist_result = run_distributed_experiment(run, master, output_dir).await;
    let dist_verify_ok = dist_result.is_ok();
    if let Err(e) = &dist_result {
        error!("[EQUIVALENCE] Distributed proving/verification failed: {}", e);
        // Note: run_distributed_experiment already wrote failure e2e row
    }
    
    // Check equivalence: both must succeed
    let equivalence_pass = if local_verify_ok && dist_verify_ok { 1 } else { 0 };
    
    // Update metrics with equivalence result (only for existing rows)
    let csv_path = output_dir.join("metrics_unified.csv");
    if csv_path.exists() {
        use std::fs;
        let content = fs::read_to_string(&csv_path)?;
        let mut lines: Vec<String> = content.lines().map(|s| s.to_string()).collect();
        
        if lines.len() > 1 {
            let header = &lines[0];
            let header_parts: Vec<&str> = header.split(',').collect();
            let eq_pass_idx = header_parts.iter().position(|&s| s == "equivalence_pass");
            
            if let Some(idx) = eq_pass_idx {
                let eq_pass_str = equivalence_pass.to_string();
                for line in lines.iter_mut().skip(1) {
                    let parts: Vec<&str> = line.split(',').collect();
                    if parts.len() > idx {
                        let mut new_parts = parts.clone();
                        new_parts[idx] = &eq_pass_str;
                        *line = new_parts.join(",");
                    }
                }
            }
            
            fs::write(&csv_path, lines.join("\n"))?;
            // Force flush to disk
            use std::fs::OpenOptions;
            let file = OpenOptions::new()
                .write(true)
                .open(&csv_path)?;
            file.sync_all()?;
        }
    }
    
    info!("[EQUIVALENCE] Result: local_verify_ok={}, dist_verify_ok={}, equivalence_pass={}", 
        local_verify_ok, dist_verify_ok, equivalence_pass);
    
    // Return Ok even if individual experiments failed (we already logged errors)
    // The equivalence_pass field in CSV indicates the actual result
    Ok(())
}

/// Run a malicious experiment (distributed only, e2e-only)
/// 
/// This is e2e-only: we only care about detection, not performance metrics.
/// Once layer verification fails, we immediately stop.
pub async fn run_malicious_experiment(
    run: &ResolvedRun,
    _suite: &SuiteConfig,
    master: &Master,
    output_dir: &PathBuf,
) -> Result<()> {
    info!("[MALICIOUS] Running malicious detection test: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    if run.num_workers == 0 {
        return Err(anyhow::anyhow!("Malicious experiment requires num_workers > 0"));
    }
    
    // Load model (MUST keep float model to get unpadded input shape)
    let (model, md) = FloatOnnxLoader::new(&run.model_path)
        .with_scaling_strategy(Box::new(AbsoluteMax::new()))
        .with_keep_float(true)  // CRITICAL: needed for external_input_len
        .build()?;
    
    // Generate context
    let ctx = Context::<F>::generate(&model, None)?;
    
    // Run inference - use EXTERNAL (unpadded) input length
    let external_len = external_input_len(&md)?;
    let padded_len = model.input_shape().iter().product::<usize>();
    info!("[MALICIOUS] Input dimensions: unpadded_len={}, padded_len={} (model.input_shape={:?})", 
        external_len, padded_len, model.input_shape());
    
    let input_data: Vec<f32> = vec![0.5f32; external_len];
    let quantized_input: Vec<Element> = input_data.iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    
    // Validate input length before passing to load_input_flat
    validate_input_length(&quantized_input, &md)?;
    
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    
    // Save output for verification
    let trace_full = trace;
let output_tensor = trace_full.final_output().clone();
    
    // Assign nodes evenly (required)
    let tasks = Master::assign_prove_tasks(&ctx, &trace_full)?;
    let node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
    {
        let master_for_assign = master.clone_for_connection();
        master_for_assign.assign_nodes_evenly(&node_ids).await?;
    }
    info!("[MALICIOUS] Assigned {} nodes to workers", node_ids.len());
    
    // Run distributed proving (this is where layer verification happens)
    let prove_result = master.prove_distributed_with_timing(
        &model,
        &trace_full,
        &ctx,
    ).await;
    
    // Check if proving failed (layer verification failure)
    let mut malicious_detected = 0u8;
    let mut malicious_error_kind = String::new();
    let mut malicious_error_msg = String::new();
    let mut detected_worker_id = -1i64;
    let mut detected_node_id = -1i64;
    
    let mut verify_time_ms = 0.0;
    
    match &prove_result {
        Ok((output_proof, _, _)) => {
            // Try to verify final proof
            use crate::iop::verifier::IO;
            use crate::verify;
            let mut verifier_transcript = crate::default_transcript();
            let input_fields = TensorFielder::to_fields(input_tensor);
            let output_fields = TensorFielder::to_fields(output_tensor);
            let io = IO::new(input_fields, output_fields);
            
            let verify_start = std::time::Instant::now();
            let verify_result = verify(ctx.clone(), output_proof.clone(), io, &mut verifier_transcript);
            verify_time_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
            
            match verify_result {
                Ok(_) => {
                    // Verification succeeded - malicious behavior not detected
                    malicious_detected = 0;
                    malicious_error_kind = "none".to_string();
                    malicious_error_msg = "Verification succeeded".to_string();
                    info!("[MALICIOUS] ✓ Proof verified (verify_time: {:.3}ms)", verify_time_ms);
                }
                Err(e) => {
                    // Final verification failed - check if layer verification also failed
                    malicious_detected = 1;
                    malicious_error_kind = "verify_failed".to_string();
                    malicious_error_msg = format!("{}", e);
                    if malicious_error_msg.len() > 200 {
                        malicious_error_msg.truncate(200);
                    }
                    info!("[MALICIOUS] ✗ Verification failed (verify_time: {:.3}ms)", verify_time_ms);
                    // Get last layer verify worker ID and node ID (priority: use last_layer_verify)
                    detected_worker_id = master.get_last_layer_verify_worker_id().await
                        .map(|id| id as i64)
                        .unwrap_or(-1);
                    detected_node_id = master.get_last_layer_verify_node_id().await
                        .map(|id| id as i64)
                        .unwrap_or(-1);
                    
                    // If all information is missing, log the reason
                    if detected_worker_id == -1 && detected_node_id == -1 {
                        warn!("[MALICIOUS] All detection information missing: last_layer_verify_worker_id=None, last_layer_verify_node_id=None. Leaving as -1 (unknown).");
                    }
                }
            }
        }
        Err(e) => {
            // Proving failed - layer verification must have failed
            malicious_detected = 1;
            malicious_error_kind = "proof_invalid".to_string();
            malicious_error_msg = format!("{}", e);
            if malicious_error_msg.len() > 200 {
                malicious_error_msg.truncate(200);
            }
            // Get last layer verify worker ID and node ID (priority: use last_layer_verify)
            detected_worker_id = master.get_last_layer_verify_worker_id().await
                .map(|id| id as i64)
                .unwrap_or(-1);
            detected_node_id = master.get_last_layer_verify_node_id().await
                .map(|id| id as i64)
                .unwrap_or(-1);
            
            // If all information is missing, log the reason
            if detected_worker_id == -1 && detected_node_id == -1 {
                warn!("[MALICIOUS] All detection information missing: last_layer_verify_worker_id=None, last_layer_verify_node_id=None. Leaving as -1 (unknown).");
            }
        }
    }
    
    // If malicious detected, immediately stop
    if malicious_detected == 1 {
        info!("[MALICIOUS] Malicious behavior detected! Stopping immediately...");
    }
    
    // Extract model name from path
    let model_name = extract_model_name(&run.model_path);
    
    // Create metrics collector and write only e2e row
    let metrics = StdArc::new(StdMutex::new(crate::distributed::metrics::MetricsCollector::new()));
    
    // Create a single e2e unified metric
    let mut e2e_metric = crate::distributed::metrics::UnifiedMetrics::new(
        metrics.lock().unwrap().current_run_id.clone(),
        0,
        "distributed".to_string(),
        "e2e".to_string(),
        -1,
        "E2E".to_string(),
        model_name,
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
    e2e_metric.verify_time_ms = verify_time_ms;
    
    // Get malicious behavior info from master (set by worker in ProveTaskResult)
    e2e_metric.malicious_expected_behavior = master.get_last_malicious_behavior().await.unwrap_or_default();
    e2e_metric.malicious_seed = master.get_last_malicious_seed().await.unwrap_or(0);
    
    // Add only this e2e metric (no layer metrics)
    metrics.lock().unwrap().add_unified_metric(e2e_metric);
    
    // Export to CSV and force flush to disk
    let csv_path = output_dir.join("metrics_unified.csv");
    metrics.lock().unwrap().export_unified_metrics_csv(&csv_path)?;
    // Force flush to ensure data is written to disk immediately
    use std::fs::OpenOptions;
    let file = OpenOptions::new()
        .append(true)
        .open(&csv_path)?;
    file.sync_all()?;
    info!("[MALICIOUS] Metrics exported and flushed to {}", csv_path.display());
    
    info!("[MALICIOUS] Result: malicious_detected={}, detected_worker_id={}", 
        malicious_detected, detected_worker_id);
    
    Ok(())
}

/// Run a local experiment
/// 
/// **Guaranteed e2e row**: Even if the experiment fails, this function will write
/// at least one e2e row to metrics_unified.csv with error information.
async fn run_local_experiment(
    run: &ResolvedRun,
    output_dir: &PathBuf,
) -> Result<()> {
    info!("[LOCAL] Running experiment: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    // Extract model name from path
    let model_name = extract_model_name(&run.model_path);
    
    // Create metrics collector (always, even if experiment fails)
    let metrics = StdArc::new(StdMutex::new(crate::distributed::metrics::MetricsCollector::new()));
    
    // Set run metadata
    {
        let mut metrics_guard = metrics.lock().unwrap();
        let run_meta = crate::distributed::metrics::RunMeta {
            suite_name: run.suite_name.clone(),
            experiment_name: run.experiment_name.clone(),
            model_name: model_name.clone(),
            model_type: run.model_type.clone(),
            model_path: run.model_path.clone(),
            kind: run.kind.clone(),
            mode: "local".to_string(),
            scale: run.scale_label.clone(),
            run_tag: run.run_tag.clone(),
            seed: run.seed,
            repeat_idx: run.repeat_idx,
        };
        metrics_guard.set_run_meta(run_meta);
    }
    
    // Wrap main logic in a closure to capture errors
    let experiment_result = async {
        // Load model (MUST keep float model to get unpadded input shape)
        let (model, md) = FloatOnnxLoader::new(&run.model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)  // CRITICAL: needed for external_input_len
            .build()?;
        
        // Generate context
        let ctx = Context::<F>::generate(&model, None)?;
        
        // Run inference - use EXTERNAL (unpadded) input length
        let external_len = external_input_len(&md)?;
        let padded_len = model.input_shape().iter().product::<usize>();
        info!("[LOCAL] Input dimensions: unpadded_len={}, padded_len={} (model.input_shape={:?})", 
            external_len, padded_len, model.input_shape());
        
        let input_data: Vec<f32> = vec![0.5f32; external_len];
        let quantized_input: Vec<Element> = input_data.iter()
            .map(|&val| md.input.quantize(&val))
            .collect();
        
        // Validate input length before passing to load_input_flat
        validate_input_length(&quantized_input, &md)?;
        
        let input_tensor = model.load_input_flat(quantized_input.clone());
        let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
        
        // Save output for verification (before trace is consumed)
        let output_tensor = trace.final_output().clone();
        
        // Create prover with metrics
        use crate::default_transcript;
        let mut transcript = default_transcript();
        let mut prover = crate::iop::prover::Prover::new(&ctx, &mut transcript);
        prover = prover.with_metrics(StdArc::clone(&metrics));
        
        // Run local proving (prove consumes trace)
        let proof = prover.prove(trace)?;
        
        // Verify proof
        use crate::iop::verifier::IO;
        use crate::verify;
        let input_fields = TensorFielder::to_fields(input_tensor);
        let output_fields = TensorFielder::to_fields(output_tensor);
        let io = IO::new(input_fields, output_fields);
        let mut verify_transcript = crate::default_transcript();
        
        let verify_start = std::time::Instant::now();
        verify(ctx, proof, io, &mut verify_transcript)?;
        let verify_time_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        
        info!("[LOCAL] ✓ Local proof verified (verify_time: {:.3}ms)", verify_time_ms);
        
        // Record verify time in metrics
        {
            let mut metrics_guard = metrics.lock().unwrap();
            metrics_guard.set_verify_time(verify_time_ms);
        }
        
        Ok::<(), anyhow::Error>(())
    }.await;
    
    // Always write metrics (success or failure)
    let csv_path = output_dir.join("metrics_unified.csv");
    let mut metrics_guard = metrics.lock().unwrap();
    
    match &experiment_result {
        Ok(_) => {
            // Success path: Prover already wrote e2e + layer metrics
            // We only need to update metadata for all existing metrics
            
            for unified_metric in &mut metrics_guard.unified_metrics {
                unified_metric.set_metadata(
                    run.suite_name.clone(),
                    run.experiment_name.clone(),
                    run.kind.clone(),
                    run.model_type.clone(),
                    run.scale_label.clone(),
                    run.run_tag.clone(),
                    run.seed,
                    run.repeat_idx,
                );
                unified_metric.model_path = run.model_path.clone();
                unified_metric.model_name = model_name.clone();
                unified_metric.num_workers = 0;
            }
        }
        Err(e) => {
            // Failure path: write only e2e row with error info
            error!("[LOCAL] Experiment failed: {}", e);
            
            let mut e2e_metric = crate::distributed::metrics::UnifiedMetrics::new(
                metrics_guard.current_run_id.clone(),
                0,
                "local".to_string(),
                "e2e".to_string(),
                -1,
                "E2E".to_string(),
                model_name.clone(),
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
            e2e_metric.model_path = run.model_path.clone();
            e2e_metric.num_workers = 0;
            
            // Use malicious_error_kind/msg to store failure info (reuse existing fields)
            e2e_metric.malicious_error_kind = "experiment_failed".to_string();
            let error_msg = format!("{}", e);
            e2e_metric.malicious_error_msg = if error_msg.len() > 200 {
                error_msg[..200].to_string()
            } else {
                error_msg
            };
            
            // Add only e2e metric (no layer metrics on failure)
            metrics_guard.add_unified_metric(e2e_metric);
            
            info!("[LOCAL] Wrote failure e2e row to CSV");
        }
    }
    
    // Export metrics
    metrics_guard.export_unified_metrics_csv(&csv_path)?;
    drop(metrics_guard);
    
    // Force flush to disk
    use std::fs::OpenOptions;
    let file = OpenOptions::new()
        .append(true)
        .open(&csv_path)?;
    file.sync_all()?;
    
    // Return the original result (propagate error if failed)
    experiment_result
}

/// Run a distributed experiment
/// 
/// **Guaranteed e2e row**: Even if the experiment fails, this function will write
/// at least one e2e row to metrics_unified.csv with error information.
async fn run_distributed_experiment(
    run: &ResolvedRun,
    master: &Master,
    output_dir: &PathBuf,
) -> Result<()> {
    info!("[DISTRIBUTED] Running experiment: {} (repeat {})", run.experiment_name, run.repeat_idx);
    
    let run_start = std::time::Instant::now();
    let model_name = extract_model_name(&run.model_path);
    
    // Set run metadata in master's metrics collector
    let run_meta = crate::distributed::metrics::RunMeta {
        suite_name: run.suite_name.clone(),
        experiment_name: run.experiment_name.clone(),
        model_name: model_name.clone(),
        model_type: run.model_type.clone(),
        model_path: run.model_path.clone(),
        kind: run.kind.clone(),
        mode: "distributed".to_string(),
        scale: run.scale_label.clone(),
        run_tag: run.run_tag.clone(),
        seed: run.seed,
        repeat_idx: run.repeat_idx,
    };
    master.set_metrics_run_meta(run_meta.clone()).await;
    
    // Enable metrics collection before proving
    master.enable_metrics().await;
    
    // Execute the experiment and capture result
    let experiment_result = async {
        // Load model
        let (model, md) = FloatOnnxLoader::new(&run.model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)
            .build()?;
        
        let ctx = Context::<F>::generate(&model, None)?;
        
        // Run inference
        let external_len = external_input_len(&md)?;
        info!("[DISTRIBUTED] Input dimensions: unpadded_len={}", external_len);
        
        let input_data: Vec<f32> = vec![0.5f32; external_len];
        let quantized_input: Vec<Element> = input_data.iter()
            .map(|&val| md.input.quantize(&val))
            .collect();
        
        validate_input_length(&quantized_input, &md)?;
        
        let input_tensor = model.load_input_flat(quantized_input.clone());
        let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
        let output_tensor = trace.final_output().clone();
        
        // Assign nodes
        let tasks = Master::assign_prove_tasks(&ctx, &trace)?;
        let node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
        {
            let master_for_assign = master.clone_for_connection();
            master_for_assign.assign_nodes_evenly(&node_ids).await?;
        }
        info!("[DISTRIBUTED] Assigned {} nodes to workers", node_ids.len());
        
        // Run distributed proving
        let (output_proof, _data_prep_time, _prove_time) = master.prove_distributed_with_timing(
            &model,
            &trace,
            &ctx,
        ).await?;
        
        // Verify proof
        use crate::iop::verifier::IO;
        use crate::verify;
        let mut verifier_transcript = crate::default_transcript();
        let input_fields = TensorFielder::to_fields(input_tensor);
        let output_fields = TensorFielder::to_fields(output_tensor);
        let io = IO::new(input_fields, output_fields);
        
        let verify_start = std::time::Instant::now();
        verify(ctx, output_proof, io, &mut verifier_transcript)?;
        let verify_time_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        
        info!("[DISTRIBUTED] ✓ Distributed proof verified (verify_time: {:.3}ms)", verify_time_ms);
        
        // Record verify time in master's metrics
        master.set_verify_time(verify_time_ms).await;
        
        Ok::<(), anyhow::Error>(())
    }.await;
    
    let e2e_time_ms = run_start.elapsed().as_secs_f64() * 1000.0;
    
    // Always write metrics (success or failure)
    let csv_path = output_dir.join("metrics_unified.csv");
    let mut master_metrics = master.get_metrics().await
        .unwrap_or_else(|| crate::distributed::metrics::MetricsCollector::new());
    
    // Handle success vs failure
    match &experiment_result {
        Ok(_) => {
            // Success path: ensure e2e row exists with full metrics
            if master_metrics.unified_metrics.is_empty() || 
               master_metrics.unified_metrics.iter().all(|m| m.granularity != "e2e") {
                let mut e2e_metric = crate::distributed::metrics::UnifiedMetrics::new(
                    master_metrics.current_run_id.clone(),
                    0,
                    "distributed".to_string(),
                    "e2e".to_string(),
                    -1,
                    "E2E".to_string(),
                    model_name.clone(),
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
                e2e_metric.model_path = run.model_path.clone();
                e2e_metric.num_workers = run.num_workers;
                e2e_metric.e2e_master_compute_ms = e2e_time_ms;
                
                master_metrics.add_unified_metric(e2e_metric);
            }
            
            // Update all metrics with metadata
            for unified_metric in &mut master_metrics.unified_metrics {
                unified_metric.set_metadata(
                    run.suite_name.clone(),
                    run.experiment_name.clone(),
                    run.kind.clone(),
                    run.model_type.clone(),
                    run.scale_label.clone(),
                    run.run_tag.clone(),
                    run.seed,
                    run.repeat_idx,
                );
                unified_metric.model_path = run.model_path.clone();
                unified_metric.model_name = model_name.clone();
                unified_metric.num_workers = run.num_workers;
            }
        }
        Err(e) => {
            // Failure path: write only e2e row with error info
            error!("[DISTRIBUTED] Experiment failed: {}", e);
            
            // Clear any partial metrics and create a single e2e failure row
            master_metrics.unified_metrics.clear();
            
            let mut e2e_metric = crate::distributed::metrics::UnifiedMetrics::new(
                master_metrics.current_run_id.clone(),
                0,
                "distributed".to_string(),
                "e2e".to_string(),
                -1,
                "E2E".to_string(),
                model_name.clone(),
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
            e2e_metric.model_path = run.model_path.clone();
            e2e_metric.num_workers = run.num_workers;
            e2e_metric.e2e_master_compute_ms = e2e_time_ms;
            
            // Use malicious_error_kind/msg to store failure info (reuse existing fields)
            e2e_metric.malicious_error_kind = "experiment_failed".to_string();
            let error_msg = format!("{}", e);
            e2e_metric.malicious_error_msg = if error_msg.len() > 200 {
                error_msg[..200].to_string()
            } else {
                error_msg
            };
            
            master_metrics.add_unified_metric(e2e_metric);
            
            info!("[DISTRIBUTED] Wrote failure e2e row to CSV");
        }
    }
    
    // Export metrics
    master_metrics.export_unified_metrics_csv(&csv_path)?;
    
    // Force flush to disk
    use std::fs::OpenOptions;
    let file = OpenOptions::new()
        .append(true)
        .open(&csv_path)?;
    file.sync_all()?;
    
    // Return the experiment result (propagate error if failed)
    experiment_result
}
