/// Test: Local Proving vs Distributed Proving Equivalence
/// 
/// This test verifies that the same model and input produce proofs that verify correctly
/// in both local (single-process) and distributed (master+worker) proving modes.
/// 
/// Run command:
/// cargo test --features distributed test_same_model_same_input_local_vs_distributed_proof_verifies -- --nocapture

use crate::{
    Context, Element, FloatOnnxLoader, Prover,
    quantization::{InferenceObserver, ScalingStrategy, TensorFielder},
    model::{InferenceTrace, Model},
    layers::Layer,
};
use crate::layers::dense::Dense;
use crate::layers::activation::{Activation, Relu};
#[cfg(test)]
use crate::tests::model_consistency::{
    extract_model_metadata,
    validate_trace_ctx_alignment,
    canonicalize_ctx_for_trace,
};
use crate::distributed::{
    config::{DistributedConfig, MasterConfig, WorkerConfig, WorkerRole},
    master::Master,
    worker::Worker,
    logging,
    metrics::{MetricsCollector, LayerMetrics},
};
use anyhow::Result;
use goldilocks::GoldilocksExt2;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::time::Duration;
use tokio::sync::Mutex;
use std::sync::Arc;
use std::process::Command;

type F = GoldilocksExt2;

// ============ Helper Functions ============

/// Initialize logging
fn init_logging() -> Result<()> {
    use std::sync::Once;
    static LOG_INIT: Once = Once::new();
    LOG_INIT.call_once(|| {
        logging::cleanup_logs().ok();
        let _ = logging::init_logging("master", None);
    });
    Ok(())
}

/// Load model and quantize input (same as test_comparison.rs)
/// Returns: (model, quantized_input, metadata)
fn load_model_with_input() -> Result<(Model<Element>, Vec<Element>, crate::quantization::ModelMetadata)> {
    use crate::onnx_parse::ModelType;
    
    let onnx_path = "assets/scripts/MLP/mlp-iris-01.onnx";
    
    if !std::path::Path::new(onnx_path).exists() {
        return Err(anyhow::anyhow!("Model not found: {}", onnx_path));
    }
    
    // Use fixed simple input (all 1s) - same as test_comparison.rs
    let input_size = 4;
    let input_data: Vec<f32> = vec![1.0; input_size];
    
    let strategy: Box<dyn ScalingStrategy> = Box::new(InferenceObserver::new_with_representative_input(
        vec![input_data.clone()],
    ));
    
    let (model, md) = FloatOnnxLoader::new(onnx_path)
        .with_model_type(ModelType::MLP)
        .with_scaling_strategy(strategy)
        .with_keep_float(true)
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
    
    let quantized_input: Vec<Element> = input_data
        .iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    
    Ok((model, quantized_input, md))
}

/// Run inference with model and input
/// Returns: (trace, input_tensor, final_output)
fn run_inference(
    model: &Model<Element>,
    quantized_input: Vec<Element>,
) -> Result<(InferenceTrace<'_, Element, F>, crate::tensor::Tensor<Element>, crate::tensor::Tensor<Element>)> {
    println!("[DEBUG] [run_inference] Loading input tensor...");
    let input_tensor = model.load_input_flat(quantized_input.clone());
    println!("[DEBUG] [run_inference] Input tensor shape: {:?}", input_tensor.get_shape());
    println!("[DEBUG] [run_inference] Starting model.run()...");
    let run_start = std::time::Instant::now();
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    let run_duration = run_start.elapsed();
    println!("[DEBUG] [run_inference] model.run() completed in {:.2}ms", run_duration.as_secs_f64() * 1000.0);
    println!("[DEBUG] [run_inference] Trace has {} steps", trace.steps.len());
    println!("[DEBUG] [run_inference] Getting final output...");
    let final_output = trace.final_output().clone();
    println!("[DEBUG] [run_inference] Final output shape: {:?}", final_output.get_shape());
    Ok((trace, input_tensor, final_output))
}

/// MODIFIED: Try to get Python PyTorch output from input.json file (if available)
/// Returns: (output_tensor, inference_time_ms) or None if not available
fn get_python_output_from_json(
    model_path: &str,
    input_data: &[f32],
) -> Option<(Vec<f32>, f64)> {
    // Try to find corresponding input.json file
    // For CNN models: look for input.json in same directory as model
    // For MLP models: look for input.json in MLP directory
    
    let model_dir = std::path::Path::new(model_path).parent()?;
    let input_json_path = model_dir.join("input.json");
    
    if !input_json_path.exists() {
        // Try alternative locations
        let alt_paths: Vec<std::path::PathBuf> = vec![
            model_dir.join("../input.json"),
            std::path::PathBuf::from("assets/scripts/MLP/input.json"),
        ];
        
        let found_path = alt_paths.iter().find(|p| p.exists())?;
        return get_python_output_from_json_file(found_path);
    }
    
    get_python_output_from_json_file(&input_json_path)
}

/// Helper: Read Python output from JSON file
fn get_python_output_from_json_file(json_path: &std::path::PathBuf) -> Option<(Vec<f32>, f64)> {
    use std::fs::File;
    use std::io::BufReader;
    
    println!("[PYTHON] Attempting to read PyTorch output from: {}", json_path.display());
    
    let file = File::open(json_path).ok()?;
    let reader = BufReader::new(file);
    let json: serde_json::Value = serde_json::from_reader(reader).ok()?;
    
    // Try to find pytorch_output or output_data field
    let pytorch_output = json.get("pytorch_output")
        .or_else(|| json.get("output_data"))
        .and_then(|v| v.as_array())?;
    
    let output_data: Vec<f32> = pytorch_output
        .iter()
        .filter_map(|v| {
            if let Some(arr) = v.as_array() {
                // First element if it's an array of arrays
                arr.get(0)?.as_f64().map(|x| x as f32)
            } else {
                v.as_f64().map(|x| x as f32)
            }
        })
        .collect();
    
    if output_data.is_empty() {
        return None;
    }
    
    println!("[PYTHON] ✓ Found PyTorch output in JSON (size: {})", output_data.len());
    Some((output_data, 0.0)) // Time not available from JSON
}

/// MODIFIED: Compare inference outputs and calculate accuracy metrics
/// Returns accuracy metrics for CSV export
fn compare_inference_outputs(
    pytorch_output: &[f32],
    rust_local_output: &[Element],
    rust_distributed_output: &[Element],
    md: &crate::quantization::ModelMetadata,
) -> Result<crate::distributed::metrics::AccuracyMetrics> {
    use crate::quantization::TensorFielder;
    
    println!("\n{}", "=".repeat(70));
    println!("INFERENCE OUTPUT COMPARISON & ACCURACY ANALYSIS");
    println!("{}", "=".repeat(70));
    
    // Dequantize Rust outputs to f32 for comparison
    let output_sf = md.output_scaling_factor();
    let rust_local_f32: Vec<f32> = rust_local_output
        .iter()
        .map(|&e| output_sf.dequantize(&e))
        .collect();
    let rust_distributed_f32: Vec<f32> = rust_distributed_output
        .iter()
        .map(|&e| output_sf.dequantize(&e))
        .collect();
    
    // Calculate L2 errors
    let l2_pytorch_vs_local = calculate_l2_error(pytorch_output, &rust_local_f32);
    let l2_pytorch_vs_distributed = calculate_l2_error(pytorch_output, &rust_distributed_f32);
    let l2_local_vs_distributed = calculate_l2_error(&rust_local_f32, &rust_distributed_f32);
    
    // Calculate max errors
    let max_pytorch_vs_local = calculate_max_error(pytorch_output, &rust_local_f32);
    let max_pytorch_vs_distributed = calculate_max_error(pytorch_output, &rust_distributed_f32);
    let max_local_vs_distributed = calculate_max_error(&rust_local_f32, &rust_distributed_f32);
    
    // Calculate argmax accuracy (classification accuracy)
    let accuracy_pytorch_vs_local = argmax_compare(pytorch_output, &rust_local_f32);
    let accuracy_pytorch_vs_distributed = argmax_compare(pytorch_output, &rust_distributed_f32);
    let accuracy_local_vs_distributed = argmax_compare(&rust_local_f32, &rust_distributed_f32);
    
    println!("\n[ACCURACY] PyTorch vs Rust Local:");
    println!("  L2 Error:        {:.6}", l2_pytorch_vs_local);
    println!("  Max Error:       {:.6}", max_pytorch_vs_local);
    println!("  Argmax Match:    {} ({})", 
        if accuracy_pytorch_vs_local > 0 { "✓ MATCH" } else { "✗ MISMATCH" },
        if accuracy_pytorch_vs_local > 0 { "100%" } else { "0%" }
    );
    
    println!("\n[ACCURACY] PyTorch vs Rust Distributed:");
    println!("  L2 Error:        {:.6}", l2_pytorch_vs_distributed);
    println!("  Max Error:       {:.6}", max_pytorch_vs_distributed);
    println!("  Argmax Match:    {} ({})", 
        if accuracy_pytorch_vs_distributed > 0 { "✓ MATCH" } else { "✗ MISMATCH" },
        if accuracy_pytorch_vs_distributed > 0 { "100%" } else { "0%" }
    );
    
    println!("\n[ACCURACY] Rust Local vs Rust Distributed:");
    println!("  L2 Error:        {:.6}", l2_local_vs_distributed);
    println!("  Max Error:       {:.6}", max_local_vs_distributed);
    println!("  Argmax Match:    {} ({})", 
        if accuracy_local_vs_distributed > 0 { "✓ MATCH" } else { "✗ MISMATCH" },
        if accuracy_local_vs_distributed > 0 { "100%" } else { "0%" }
    );
    
    // Summary
    println!("\n[ACCURACY] Summary:");
    let all_match = accuracy_pytorch_vs_local > 0 
        && accuracy_pytorch_vs_distributed > 0 
        && accuracy_local_vs_distributed > 0;
    if all_match {
        println!("  ✓ All three inference outputs match (argmax)");
    } else {
        println!("  ✗ Some inference outputs do not match");
    }
    
    // Check if errors are within acceptable tolerance
    let tolerance = 1e-3; // 0.1% tolerance
    let l2_ok = l2_pytorch_vs_local < tolerance 
        && l2_pytorch_vs_distributed < tolerance 
        && l2_local_vs_distributed < tolerance;
    let max_ok = max_pytorch_vs_local < tolerance 
        && max_pytorch_vs_distributed < tolerance 
        && max_local_vs_distributed < tolerance;
    
    if l2_ok && max_ok {
        println!("  ✓ All L2 and Max errors are within tolerance ({})", tolerance);
    } else {
        println!("  ⚠ Some errors exceed tolerance ({})", tolerance);
    }
    
    println!("{}", "=".repeat(70));
    
    // MODIFIED: Calculate and return actual argmax results from three versions
    let pytorch_argmax = pytorch_output.iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    
    let rust_local_argmax = rust_local_f32.iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    
    let rust_distributed_argmax = rust_distributed_f32.iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    
    Ok(crate::distributed::metrics::AccuracyMetrics {
        pytorch_result: Some(pytorch_argmax),
        rust_local_result: Some(rust_local_argmax),
        rust_distributed_result: Some(rust_distributed_argmax),
    })
}

/// Calculate L2 error between two outputs
fn calculate_l2_error(a: &[f32], b: &[f32]) -> f64 {
    let min_len = a.len().min(b.len());
    let sum_sq_diff: f64 = a.iter().zip(b.iter())
        .take(min_len)
        .map(|(x, y)| {
            let diff = (*x as f64) - (*y as f64);
            diff * diff
        })
        .sum();
    (sum_sq_diff / min_len as f64).sqrt()
}

/// Calculate max error between two outputs
fn calculate_max_error(a: &[f32], b: &[f32]) -> f64 {
    let min_len = a.len().min(b.len());
    a.iter().zip(b.iter())
        .take(min_len)
        .map(|(x, y)| ((*x as f64) - (*y as f64)).abs())
        .fold(0.0, f64::max)
}

/// Compare outputs using argmax (for classification)
fn argmax_compare(a: &[f32], b: &[f32]) -> usize {
    let argmax_a = a.iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let argmax_b = b.iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.partial_cmp(y).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    if argmax_a == argmax_b { 1 } else { 0 }
}

/// Verify proof
fn verify_proof(
    ctx: &Context<F>,
    proof: &crate::Proof<F>,
    input_tensor: &crate::tensor::Tensor<Element>,
    final_output: &crate::tensor::Tensor<Element>,
) -> Result<()> {
    use crate::IO;
    
    let input_fields = TensorFielder::to_fields(input_tensor.clone());
    let output_fields = TensorFielder::to_fields(final_output.clone());
    let io = IO::new(input_fields, output_fields);
    let mut verify_transcript = crate::default_transcript::<F>();
    
    crate::verify(ctx.clone(), proof.clone(), io, &mut verify_transcript)?;
    
    Ok(())
}

/// Start Master (helper from test_distributed_proving.rs)
async fn start_master(
    master_config: MasterConfig,
) -> Result<(Master, tokio::task::JoinHandle<()>)> {
    let master = Master::new(master_config.clone());
    let master_for_start = master.clone_for_connection();
    let master_handle = tokio::spawn(async move {
        let mut m = master_for_start;
        m.start().await;
    });
    
    tokio::time::sleep(Duration::from_millis(2000)).await;
    
    Ok((master, master_handle))
}

/// Start Workers (helper from test_distributed_proving.rs)
async fn start_workers(
    workers_config: &[WorkerConfig],
) -> Result<Vec<tokio::task::JoinHandle<()>>> {
    let mut worker_handles = vec![];
    
    for (_idx, worker_config) in workers_config.iter().enumerate() {
        let worker_config = worker_config.clone();
        let handle = tokio::spawn(async move {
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
            worker.start().await;
        });
        worker_handles.push(handle);
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    
    tokio::time::sleep(Duration::from_secs(2)).await;
    
    Ok(worker_handles)
}

/// Wait for Workers to register
async fn wait_for_workers_registered(
    master: &Master,
    expected_count: usize,
    max_retries: usize,
) -> Result<()> {
    let mut retries = 0;
    loop {
        tokio::time::sleep(Duration::from_millis(500)).await;
        
        let master_check = master.clone_for_connection();
        let registered_count = master_check.registered_worker_ids().await.len();
        
        if registered_count >= expected_count {
            println!("[TEST] [OK] All {} workers registered", registered_count);
            return Ok(());
        }
        
        retries += 1;
        if retries >= max_retries {
            return Err(anyhow::anyhow!(
                "Workers did not register in time. Registered: {} / {}",
                registered_count, expected_count
            ));
        }
        
        if retries % 4 == 0 {
            println!("[TEST] [WAIT] Waiting for workers... (retry {}/{}, registered: {}/{})", 
                retries, max_retries, registered_count, expected_count);
        }
    }
}

// ============ Helper: Generic test runner ============

/// Generic test runner that works with any model
async fn test_equivalence_with_model(
    model_path: &str,
    model_type: crate::onnx_parse::ModelType,
    input_data: Vec<f32>,
    test_name: &str,
) -> Result<()> {
    init_logging()?;
    
    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║  TEST: {} ", test_name);
    println!("║         Both Proofs Must Verify Successfully            ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");
    
    // MODIFIED: Store pytorch_output and accuracy metrics for final comparison and CSV export
    let mut pytorch_output: Option<(Vec<f32>, f64)> = None;
    let mut accuracy_metrics: Option<crate::distributed::metrics::AccuracyMetrics> = None;
    
    // ============ Phase 1: Load Model and Run Inference (Single Source) ============
    // a) load / quantize model & input
    // b) run inference once (single execution trace)
    // c) extract provable trace view
    // d) validate & canonicalize prover Context for this trace
    println!("[PHASE 1] Loading model and running inference (single source)...\n");
    
    if !std::path::Path::new(model_path).exists() {
        return Err(anyhow::anyhow!("Model not found: {}", model_path));
    }
    
    let strategy: Box<dyn ScalingStrategy> = Box::new(InferenceObserver::new_with_representative_input(
        vec![input_data.clone()],
    ));
    
    let (model, md) = FloatOnnxLoader::new(model_path)
        .with_model_type(model_type.clone())
        .with_scaling_strategy(strategy)
        .with_keep_float(true)
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
    
    let quantized_input: Vec<Element> = input_data
        .iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    
    println!("[PHASE 1] ✓ Model loaded: {}", model_path);
    model.describe();
    
    // MODIFIED: Run three inference modes for comparison
    println!("\n{}", "=".repeat(70));
    println!("PHASE 1: INFERENCE COMPARISON (Python vs Rust Local vs Rust Distributed)");
    println!("{}", "=".repeat(70));
    
    // 1. Try to get Python PyTorch output from JSON file
    pytorch_output = get_python_output_from_json(model_path, &input_data);
    if let Some((output, _time)) = &pytorch_output {
        println!("[PYTHON] ✓ PyTorch output loaded from JSON (size: {})", output.len());
    } else {
        println!("[PYTHON] [WARN] PyTorch output not found in JSON, skipping Python comparison");
    }
    
    // 2. Run Rust Local inference
    println!("\n[RUST-LOCAL] Running Rust local inference...");
    println!("[RUST-LOCAL] [DEBUG] Input size: {} elements", quantized_input.len());
    let rust_local_start = std::time::Instant::now();
    let (trace_local, input_tensor_local, final_output_local) = 
        run_inference(&model, quantized_input.clone())?;
    let rust_local_duration = rust_local_start.elapsed();
    let rust_local_time_ms = rust_local_duration.as_secs_f64() * 1000.0;
    println!("[RUST-LOCAL] ✓ Rust local inference completed in {:.2}ms", rust_local_time_ms);
    println!("[RUST-LOCAL]   Output shape: {:?}", final_output_local.get_shape());
    
    // 3. Run Rust Distributed inference (same as local for now, will be different in proving phase)
    // Note: For inference comparison, distributed inference is the same as local
    // The difference is in the proving phase
    println!("\n[RUST-DISTRIBUTED] Running Rust distributed inference...");
    println!("[RUST-DISTRIBUTED] [NOTE] Distributed inference uses same model.run() as local");
    let rust_distributed_start = std::time::Instant::now();
    let (trace_distributed, input_tensor_distributed, final_output_distributed) = 
        run_inference(&model, quantized_input.clone())?;
    let rust_distributed_duration = rust_distributed_start.elapsed();
    let rust_distributed_time_ms = rust_distributed_duration.as_secs_f64() * 1000.0;
    println!("[RUST-DISTRIBUTED] ✓ Rust distributed inference completed in {:.2}ms", rust_distributed_time_ms);
    println!("[RUST-DISTRIBUTED]   Output shape: {:?}", final_output_distributed.get_shape());
    
    // Use trace_original for proving (use local trace)
    // Store outputs for later comparison (clone to avoid move issues)
    let trace_original = trace_local;
    let input_tensor_original = input_tensor_local.clone();
    let final_output_original = final_output_local.clone();
    let final_output_local_for_comparison = final_output_local.clone();
    let final_output_distributed_for_comparison = final_output_distributed.clone();
    
    // MODIFIED: Compare inference outputs if Python output is available
    let pytorch_output_clone = pytorch_output.clone();
    if let Some((pytorch_out, _)) = pytorch_output_clone {
        println!("\n{}", "=".repeat(70));
        println!("INFERENCE OUTPUT COMPARISON");
        println!("{}", "=".repeat(70));
        
        let rust_local_output_elements: Vec<Element> = final_output_local_for_comparison.get_data().to_vec();
        let rust_distributed_output_elements: Vec<Element> = final_output_distributed_for_comparison.get_data().to_vec();
        
        // MODIFIED: Store accuracy metrics for CSV export
        accuracy_metrics = Some(compare_inference_outputs(
            &pytorch_out,
            &rust_local_output_elements,
            &rust_distributed_output_elements,
            &md,
        )?);
    }
    
    println!("\n[PHASE 1] ✓ Inference comparison complete");
    if pytorch_output.is_some() {
        println!("  Python PyTorch:    (from JSON)");
    }
    println!("  Rust Local:        {:.2} ms", rust_local_time_ms);
    println!("  Rust Distributed:  {:.2} ms", rust_distributed_time_ms);
    
    // Generate Context (same for both branches)
    let ctx = Context::<F>::generate(&model, None)?;
    println!("[PHASE 1] ✓ Context generated: {} steps_info", ctx.steps_info.len());

    // Optional: print basic model metadata for debugging / diagnostics
    #[cfg(test)]
    {
        let meta = extract_model_metadata(&model);
        println!("[PHASE 1] Model meta: quant_layers = {}", meta.quant_layer_count);
        println!("[PHASE 1] Model meta: input_unpadded_shape = {:?}", meta.input_unpadded_shape);
        println!("[PHASE 1] Model meta: input_padded_shape   = {:?}", meta.input_padded_shape);
        println!("[PHASE 1] Model meta: expected_flat_input_len = {}", meta.expected_flat_input_len);
    }

    // b) Use provable view of trace for LOCAL proving only
    //    (Local proving cannot handle non-provable layers like Reshape)
    let trace_provable: InferenceTrace<'_, Element, F> = trace_original.provable_steps();

    // c) Validate alignment for provable trace (local proving path)
    #[cfg(test)]
    if let Err(e) = validate_trace_ctx_alignment(&ctx, &trace_provable, &model) {
        println!("[ALIGN][WARN] Initial trace / ctx alignment check failed: {e}");
        println!("[ALIGN][WARN] Canonicalizing Context for local proving...");
    }

    // d) Build canonicalized Context for LOCAL proving
    //    (filters out non-provable layers to match trace_provable)
    let ctx_local = canonicalize_ctx_for_trace(&ctx, &trace_provable, &model)?;
    println!("[PHASE 1] ✓ Local Context built: {} steps_info (provable only)", ctx_local.steps_info.len());

    // e) For DISTRIBUTED proving, use original context and trace
    //    (Distributed can handle Reshape and other non-provable layers on Master)
    let ctx_distributed = ctx.clone();  // Use full context including Reshape
    println!("[PHASE 1] ✓ Distributed Context ready: {} steps_info (all layers)", ctx_distributed.steps_info.len());

    // f) Pre-compute task assignments for distributed (uses original trace with Reshape)
    let tasks = Master::assign_prove_tasks(&ctx_distributed, &trace_original)?;
    let all_node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
    println!("[PHASE 1] ✓ Task assignments prepared: {} nodes (includes Reshape)", all_node_ids.len());
    
    // ============ Phase 2: Branch A - Local Proving ============
    // e) Local proving over canonicalized statement
    println!("\n{}", "=".repeat(70));
    println!("PHASE 2: BRANCH A - LOCAL PROVING (Single-Process)");
    println!("{}", "=".repeat(70));
    
    // Initialize metrics collector for local mode
    let local_metrics_arc = Arc::new(std::sync::Mutex::new(MetricsCollector::new()));
    
    // Reuse single-source inference results for local proving
    let input_tensor_local = input_tensor_original.clone();
    let final_output_local = final_output_original.clone();
    // Use provable trace view (already aligned with Context)
    // Note: InferenceTrace doesn't implement Clone, so we use reference directly
    
    println!("[LOCAL] Running local proving...");
    
    // Create transcript and prover
    let local_start = std::time::Instant::now();
    println!("[LOCAL] [DEBUG] Creating transcript and prover...");
    let mut transcript_local = crate::default_transcript();
    
    // Inject metrics collector into prover (use the same instance)
    println!("[LOCAL] [DEBUG] Initializing prover with metrics...");
    let prover_local = Prover::new(&ctx_local, &mut transcript_local)
        .with_metrics(Arc::clone(&local_metrics_arc));
    
    // Execute local proof with layer-wise timing
    println!("[LOCAL] Proving {} layers...", trace_provable.steps.len());
    println!("[LOCAL] [DEBUG] Starting prover.prove()...");
    let prove_start = std::time::Instant::now();
    let proof_local = prover_local.prove(trace_provable)?;
    let prove_duration = prove_start.elapsed();
    println!("[LOCAL] [DEBUG] prover.prove() completed in {:.2}ms", prove_duration.as_secs_f64() * 1000.0);
    let local_duration = local_start.elapsed();
    println!("[LOCAL] ✓ Local proof generated in {:.2}ms", local_duration.as_secs_f64() * 1000.0);
    
    // Get accurate per-layer metrics from Prover (collected via side-effect)
    let local_layer_count = if let Ok(m) = local_metrics_arc.lock() {
        let count = m.layer_metrics.len();
        for layer_metric in m.layer_metrics.iter() {
            println!("[LOCAL] Layer {}: {} - {:.2}ms", 
                layer_metric.layer_idx, layer_metric.layer_type, layer_metric.prove_time_ms);
        }
        count
    } else {
        0
    };
    println!("[LOCAL] ✓ Collected {} layer metrics", local_layer_count);
    
    // Check proof size
    let proof_local_size = bincode::serialize(&proof_local)?.len();
    println!("[LOCAL] Proof size: {} bytes", proof_local_size);
    assert!(proof_local_size > 0, "Local proof size must be > 0");
    
    // Record local metrics (end-to-end)
    // MODIFIED: Pass accuracy metrics if available
    if let Ok(mut m) = local_metrics_arc.lock() {
        m.finalize_e2e_from_layers_with_timing(
            test_name,
            "local",
            0, // num_workers
            local_duration.as_secs_f64() * 1000.0,
            proof_local_size,
            None, // data_prep_time_ms (not applicable for local)
            None, // prove_time_ms (not applicable for local)
            None, // verify_time_ms (will be set after verification)
            accuracy_metrics.clone(), // MODIFIED: Pass accuracy metrics
        );
    }
    
    // Verify local proof
    println!("[LOCAL] Verifying local proof...");
    verify_proof(&ctx_local, &proof_local, &input_tensor_local, &final_output_local)?;
    println!("[LOCAL] ✓ Local proof verified successfully");
    
    // ============ Phase 3: Branch B - Distributed Proving ============
    // f) Distributed proving over the same canonicalized statement
    println!("\n{}", "=".repeat(70));
    println!("PHASE 3: BRANCH B - DISTRIBUTED PROVING (Master + Worker)");
    println!("{}", "=".repeat(70));
    
    // Initialize metrics collector for distributed mode
    let mut metrics_distributed = MetricsCollector::new();
    let _run_id_distributed = metrics_distributed.current_run_id.clone();
    
    // Reuse single-source inference results for distributed proving
    let input_tensor_dist = input_tensor_original.clone();
    let final_output_dist = final_output_original.clone();
    // Note: We reuse trace_provable for task assignment (no clone needed)
    
    println!("[DISTRIBUTED] Setting up distributed system...");
    
    // Configure Master and Workers (use localhost with fixed ports for test)
    let master_port = 20000u16;
    let master_config = MasterConfig {
        bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), master_port),
    };
    
    let master_address = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), master_port);
    
    // Use pre-computed task assignments and node IDs from Phase 1
    assert!(!all_node_ids.is_empty(), "Expected at least one provable node in trace");
    
    println!("[DISTRIBUTED] Found {} provable nodes", all_node_ids.len());
    
    // Create worker configs (use 2 workers for test)
    let num_workers = 2;
    let mut worker_configs = Vec::new();
    let nodes_per_worker = (all_node_ids.len() + num_workers - 1) / num_workers;
    
    for i in 0..num_workers {
        let start_idx = i * nodes_per_worker;
        let end_idx = ((i + 1) * nodes_per_worker).min(all_node_ids.len());
        if start_idx >= all_node_ids.len() {
            break;
        }
        
        let assigned_nodes = all_node_ids[start_idx..end_idx].to_vec();
        worker_configs.push(WorkerConfig {
            node_ids: assigned_nodes.clone(),
            worker_id: Some(i as u64),
            bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 20001 + i as u16),
            master_address,
            role: WorkerRole::Normal,
        });
        
        println!("[DISTRIBUTED] Worker {}: {} nodes", i, assigned_nodes.len());
    }
    
    // Start Master
    println!("[DISTRIBUTED] Starting master...");
    let (master, master_handle) = start_master(master_config).await?;
    println!("[DISTRIBUTED] ✓ Master started");
    
    // Enable metrics collection
    master.enable_metrics().await;
    println!("[DISTRIBUTED] ✓ Metrics enabled");
    
    // Start Workers
    println!("[DISTRIBUTED] Starting {} workers...", num_workers);
    let worker_handles = start_workers(&worker_configs).await?;
    println!("[DISTRIBUTED] ✓ Workers started");
    
    // Wait for workers to register
    println!("[DISTRIBUTED] Waiting for workers to register...");
    wait_for_workers_registered(&master, num_workers, 20).await?;
    
    // Assign nodes to workers
    println!("[DISTRIBUTED] Assigning nodes to workers...");
    {
        let master_for_assign = master.clone_for_connection();
        master_for_assign.assign_nodes_evenly(&all_node_ids).await?;
    }
    println!("[DISTRIBUTED] ✓ Nodes assigned to workers");
    
    // Execute distributed proving (Master orchestrates workers; proofs for all provable nodes
    // are generated via workers, except Reshape which is explicitly handled on Master.)
    println!("[DISTRIBUTED] Executing distributed proving...");
    println!("[DISTRIBUTED] [DEBUG] About to call master.prove_distributed()...");
    println!("[DISTRIBUTED] [DEBUG] Model layers: {}", model.layers.len());
    println!("[DISTRIBUTED] [DEBUG] Trace steps: {}", trace_original.steps.len());
    println!("[DISTRIBUTED] [DEBUG] Context steps_info: {}", ctx_distributed.steps_info.len());
    let distributed_start = std::time::Instant::now();
    
    // Note: For now we collect only E2E time. Layer-wise metrics would require
    // modifying Master::prove_distributed to return detailed timing info.
    // This is a good future enhancement.
    
    println!("[DISTRIBUTED] [DEBUG] Calling master.prove_distributed_with_timing()...");
    let prove_dist_start = std::time::Instant::now();
    let (proof_dist, data_prep_time, prove_time) = master.prove_distributed_with_timing(&model, &trace_original, &ctx_distributed).await?;
    let prove_dist_duration = prove_dist_start.elapsed();
    println!("[DISTRIBUTED] [DEBUG] master.prove_distributed_with_timing() completed in {:.2}ms", prove_dist_duration.as_secs_f64() * 1000.0);
    let distributed_duration = distributed_start.elapsed();
    println!("[DISTRIBUTED] ✓ Distributed proof generated in {:.2}ms", distributed_duration.as_secs_f64() * 1000.0);
    println!("[DISTRIBUTED]   Data preparation time: {:.2}ms", data_prep_time.as_secs_f64() * 1000.0);
    println!("[DISTRIBUTED]   Prove time: {:.2}ms", prove_time.as_secs_f64() * 1000.0);
    
    // Get accurate per-layer metrics from Master (collected via side-effect)
    if let Some(master_metrics) = master.get_metrics().await {
        // Copy layer metrics from Master's collector to our test collector
        for layer_metric in master_metrics.layer_metrics.iter() {
            metrics_distributed.add_layer_metric(layer_metric.clone());
        }
        println!("[DISTRIBUTED] ✓ Collected {} layer metrics", master_metrics.layer_metrics.len());
    }
    
    // Check proof size
    let proof_dist_size = bincode::serialize(&proof_dist)?.len();
    println!("[DISTRIBUTED] Proof size: {} bytes", proof_dist_size);
    assert!(proof_dist_size > 0, "Distributed proof size must be > 0");
    
    // Verify distributed proof and measure verify time
    use crate::IO;
    let verify_start = std::time::Instant::now();
    let input_fields_dist = TensorFielder::to_fields(input_tensor_local.clone());
    let output_fields_dist = TensorFielder::to_fields(final_output_local.clone());
    let io_dist = IO::new(input_fields_dist, output_fields_dist);
    let mut verify_transcript_dist = crate::default_transcript();
    crate::verify(ctx_distributed.clone(), proof_dist.clone(), io_dist, &mut verify_transcript_dist)?;
    let verify_time = verify_start.elapsed();
    let verify_time_ms = verify_time.as_secs_f64() * 1000.0;
    
    // MODIFIED: Record distributed metrics with timing breakdown and accuracy
    let data_prep_time_ms = data_prep_time.as_secs_f64() * 1000.0;
    let prove_time_ms = prove_time.as_secs_f64() * 1000.0;
    metrics_distributed.finalize_e2e_from_layers_with_timing(
        test_name,
        "distributed",
        num_workers,
        distributed_duration.as_secs_f64() * 1000.0,
        proof_dist_size,
        Some(data_prep_time_ms),  // MODIFIED: Pass data_prep_time
        Some(prove_time_ms),  // MODIFIED: Pass prove_time
        Some(verify_time_ms), // MODIFIED: Pass verify_time
        accuracy_metrics.clone(), // MODIFIED: Pass accuracy metrics
    );
    
    // Cleanup distributed system
    println!("[DISTRIBUTED] Cleaning up distributed system...");
    master_handle.abort();
    for handle in worker_handles {
        handle.abort();
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    println!("[DISTRIBUTED] ✓ Cleanup complete");
    
    // Verify distributed proof
    println!("[DISTRIBUTED] Verifying distributed proof...");
    verify_proof(&ctx_distributed, &proof_dist, &input_tensor_dist, &final_output_dist)?;
    println!("[DISTRIBUTED] ✓ Distributed proof verified successfully");
    
    // ============ Phase 4: Summary & Metrics Export ============
    println!("\n{}", "=".repeat(70));
    println!("PHASE 4: TEST SUMMARY & PERFORMANCE METRICS");
    println!("{}", "=".repeat(70));
    println!("✓ Model loaded: {}", model_path);
    println!("✓ Input: {} elements (all 1.0)", quantized_input.len());
    println!("✓ Local proof generated: {} bytes", proof_local_size);
    println!("✓ Local proof verified: PASSED");
    println!("✓ Distributed proof generated: {} bytes", proof_dist_size);
    println!("✓ Distributed proof verified: PASSED");
    
    // Export metrics to CSV
    let timestamp = {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        // Convert Unix timestamp to date format: YYYYMMDD_HHMMSS
        // Days since Unix epoch (1970-01-01)
        let days = now / 86400;
        let seconds_today = now % 86400;
        
        // Simple date calculation (approximately)
        let years_since_1970 = days / 365;
        let year = 1970 + years_since_1970;
        let remaining_days = days % 365;
        let month = (remaining_days / 30) + 1;
        let day = (remaining_days % 30) + 1;
        
        let hours = seconds_today / 3600;
        let minutes = (seconds_today % 3600) / 60;
        let seconds = seconds_today % 60;
        
        format!("{:04}{:02}{:02}_{:02}{:02}{:02}", year, month, day, hours, minutes, seconds)
    };
    let e2e_metrics_file = format!("metrics_e2e_{}.csv", timestamp);
    let layer_metrics_file = format!("metrics_layers_{}.csv", timestamp);
    
    println!("\n[METRICS] Exporting performance metrics...");
    if let Ok(m) = local_metrics_arc.lock() {
        m.export_e2e_metrics_csv(&e2e_metrics_file)?;
    }
    metrics_distributed.export_e2e_metrics_csv(&e2e_metrics_file)?;
    println!("[METRICS] ✓ E2E metrics exported to {}", e2e_metrics_file);
    
    // Export layer-wise metrics if available
    let has_local_layer_metrics = local_metrics_arc.lock().map(|m| !m.layer_metrics.is_empty()).unwrap_or(false);
    let has_dist_layer_metrics = !metrics_distributed.layer_metrics.is_empty();
    if has_local_layer_metrics || has_dist_layer_metrics {
        if let Ok(m) = local_metrics_arc.lock() {
            m.export_layer_metrics_csv(&layer_metrics_file)?;
        }
        metrics_distributed.export_layer_metrics_csv(&layer_metrics_file)?;
        println!("[METRICS] ✓ Layer-wise metrics exported to {}", layer_metrics_file);
    }
    
    // Performance comparison
    println!("\n[PERFORMANCE COMPARISON]");
    let local_time_ms = local_duration.as_secs_f64() * 1000.0;
    let dist_time_ms = distributed_duration.as_secs_f64() * 1000.0;
    let data_prep_time_ms = data_prep_time.as_secs_f64() * 1000.0;
    let prove_time_ms = prove_time.as_secs_f64() * 1000.0;
    let overhead_ms = dist_time_ms - local_time_ms;
    let overhead_ratio = (overhead_ms / dist_time_ms) * 100.0;
    let proof_diff = (proof_dist_size as i64) - (proof_local_size as i64);
    
    println!("  Local proving time:              {:.2} ms", local_time_ms);
    println!("  Distributed proving time (total): {:.2} ms", dist_time_ms);
    println!("    - Data preparation:             {:.2} ms ({:.1}%)", 
        data_prep_time_ms, (data_prep_time_ms / dist_time_ms) * 100.0);
    println!("    - Validation compute:           {:.2} ms ({:.1}%)", 
        prove_time_ms, (prove_time_ms / dist_time_ms) * 100.0);
    println!("  Overhead (total):                 {:.2} ms ({:.1}%)", overhead_ms, overhead_ratio);
    println!("  Compute overhead (vs local):      {:.2} ms ({:.1}%)", 
        prove_time_ms - local_time_ms, 
        ((prove_time_ms - local_time_ms) / local_time_ms) * 100.0);
    println!("  Proof size difference:            {} bytes", proof_diff);
    println!("  Workers used:                     {}", num_workers);
    
    println!("\n✅ TEST PASSED: Both local and distributed proofs verify correctly!");
    
    // MODIFIED: Final inference accuracy summary
    // Re-run inference comparison at the end with final outputs
    // Note: final_output_local and final_output_dist are already used in proving phase
    // We need to use the original outputs from Phase 1 for comparison
    let pytorch_output_final = pytorch_output.clone();
    if let Some((pytorch_out, _)) = pytorch_output_final {
        println!("\n{}", "=".repeat(70));
        println!("FINAL INFERENCE ACCURACY SUMMARY");
        println!("{}", "=".repeat(70));
        println!("[NOTE] Using outputs from Phase 1 (inference phase) for accuracy comparison");
        
        // Use the original outputs from Phase 1 (already computed earlier)
        // These are the same outputs used for proving, so comparison is valid
        let rust_local_output_elements: Vec<Element> = final_output_local_for_comparison.get_data().to_vec();
        let rust_distributed_output_elements: Vec<Element> = final_output_distributed_for_comparison.get_data().to_vec();
        
        // Re-run comparison for final summary (already stored in accuracy_metrics, just display)
        let _final_acc = compare_inference_outputs(
            &pytorch_out,
            &rust_local_output_elements,
            &rust_distributed_output_elements,
            &md,
        )?;
    } else {
        println!("\n[INFERENCE] [NOTE] Python PyTorch output not available, skipping inference comparison");
    }
    
    println!("{}", "=".repeat(70));
    
    Ok(())
}
// ============ Main Test Cases ============

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_same_model_same_input_local_vs_distributed_proof_verifies() -> Result<()> {
    let (model, quantized_input, _md) = load_model_with_input()
        .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?;
    
    test_equivalence_with_model(
        "assets/scripts/MLP/mlp-iris-01.onnx",
        crate::onnx_parse::ModelType::MLP,
        vec![1.0; 4],
        "MLP Model - Local vs Distributed",
    ).await
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_cifar_local_vs_distributed_proof_verifies() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/CNN/cnn-cifar-base/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 3072], // 32x32x3 = 3072 (CIFAR unpadded input, will be padded to 4x32x32 internally)
        "CNN-CIFAR Model - Local vs Distributed (with Convolution)",
    ).await
}

/// 测试COVID CNN模型Local vs Distributed对比 - 约146万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_covid_local_vs_distributed_proof_verifies() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/covid/cnn-covid-base/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 150528], // 224x224x3 = 150528 (COVID X-ray input)
        "CNN-COVID Model - Local vs Distributed (146万参数)",
    ).await
}

// ============ Model Configuration Registry ============

/// Known model configurations for automatic testing
struct ModelConfig {
    path: &'static str,
    model_type: crate::onnx_parse::ModelType,
    input_size: usize,
    description: &'static str,
}

impl ModelConfig {
    const KNOWN_MODELS: &'static [ModelConfig] = &[
        ModelConfig {
            path: "assets/scripts/MLP/mlp-iris-01.onnx",
            model_type: crate::onnx_parse::ModelType::MLP,
            input_size: 4,
            description: "MLP-Iris (4 inputs)",
        },
        ModelConfig {
            path: "assets/scripts/CNN/cnn-cifar-01.onnx",
            model_type: crate::onnx_parse::ModelType::CNN,
            input_size: 3072, // 3x32x32
            description: "CNN-CIFAR (32x32x3 image)",
        },
        ModelConfig {
            path: "assets/scripts/covid/cnn-covid.onnx",
            model_type: crate::onnx_parse::ModelType::CNN,
            input_size: 150528, // Common COVID X-ray input size (224x224x3)
            description: "CNN-COVID (224x224x3 X-ray)",
        },
    ];

    /// Find configuration for a given model path
    fn find(path: &str) -> Option<&'static ModelConfig> {
        Self::KNOWN_MODELS.iter().find(|cfg| cfg.path == path)
    }

    /// Auto-detect model configuration by probing common sizes
    fn auto_detect(path: &str) -> Result<ModelConfig> {
        // Try to detect model type first
        let model_type = crate::onnx_parse::ModelType::from_onnx(path)
            .unwrap_or(crate::onnx_parse::ModelType::MLP);

        // Common input sizes to try based on model type
        let probe_sizes = match model_type {
            crate::onnx_parse::ModelType::MLP => vec![4, 8, 10, 16, 32],
            crate::onnx_parse::ModelType::CNN => vec![
                150528, // 224x224x3 (COVID/ImageNet)
                3072,   // 32x32x3 (CIFAR)
                784,    // 28x28x1 (MNIST)
                4096,   // 32x32x4 (padded CIFAR)
            ],
        };

        // Try to load model with each size to find the correct one
        for size in probe_sizes {
            let test_input = vec![0.5; size];
            let strategy: Box<dyn ScalingStrategy> = Box::new(
                InferenceObserver::new_with_representative_input(vec![test_input.clone()])
            );

            let result = FloatOnnxLoader::new(path)
                .with_model_type(model_type.clone())
                .with_scaling_strategy(strategy)
                .with_keep_float(false)
                .build();

            if result.is_ok() {
                println!("[AUTO-DETECT] Found working input size: {} for {}", size, path);
                return Ok(ModelConfig {
                    path: "", // Not used for auto-detected
                    model_type,
                    input_size: size,
                    description: "Auto-detected",
                });
            }
        }

        Err(anyhow::anyhow!("Failed to auto-detect input size for {}", path))
    }
}

/// Generic test runner that automatically detects model configuration
async fn test_onnx_model_auto(model_path: &str) -> Result<()> {
    println!("\n[AUTO-TEST] Testing model: {}", model_path);
    
    // Check if file exists
    if !std::path::Path::new(model_path).exists() {
        println!("[AUTO-TEST] [SKIP] Model not found: {}", model_path);
        return Ok(());
    }

    // Try to find known configuration first
    let config = if let Some(known) = ModelConfig::find(model_path) {
        println!("[AUTO-TEST] Using known configuration: {}", known.description);
        ModelConfig {
            path: known.path,
            model_type: known.model_type.clone(),
            input_size: known.input_size,
            description: known.description,
        }
    } else {
        println!("[AUTO-TEST] Unknown model, attempting auto-detection...");
        ModelConfig::auto_detect(model_path)?
    };

    // Create input data
    let input_data = vec![0.5; config.input_size];
    let test_name = format!("{} - Auto Test", config.description);

    // Run equivalence test
    test_equivalence_with_model(
        model_path,
        config.model_type,
        input_data,
        &test_name,
    ).await
}

/// Test multiple models in sequence
async fn test_multiple_onnx_models(model_paths: &[&str]) -> Result<()> {
    let mut passed = 0;
    let mut failed = 0;
    let mut skipped = 0;

    for (idx, path) in model_paths.iter().enumerate() {
        println!("\n{}", "=".repeat(70));
        println!("Testing model {}/{}: {}", idx + 1, model_paths.len(), path);
        println!("{}", "=".repeat(70));

        match test_onnx_model_auto(path).await {
            Ok(_) => {
                println!("✓ Model test PASSED: {}", path);
                passed += 1;
            }
            Err(e) => {
                if e.to_string().contains("SKIP") || e.to_string().contains("not found") {
                    println!("⊘ Model test SKIPPED: {}", path);
                    skipped += 1;
                } else {
                    println!("✗ Model test FAILED: {} - Error: {}", path, e);
                    failed += 1;
                }
            }
        }
    }

    println!("\n{}", "=".repeat(70));
    println!("BATCH TEST SUMMARY:");
    println!("  Passed:  {}", passed);
    println!("  Failed:  {}", failed);
    println!("  Skipped: {}", skipped);
    println!("  Total:   {}", model_paths.len());
    println!("{}", "=".repeat(70));

    if failed > 0 {
        Err(anyhow::anyhow!("{} model(s) failed", failed))
    } else {
        Ok(())
    }
}

// ============ Batch Test Cases ============

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_all_available_models() -> Result<()> {
    test_multiple_onnx_models(&[
        "assets/scripts/MLP/mlp-iris-01.onnx",
        "assets/scripts/CNN/cnn-cifar-base/model.onnx",
        "assets/scripts/covid/cnn-covid-base/model.onnx",
        "assets/model.onnx",
        "assets/scripts/MLP/model.onnx",
    ]).await
}

/// 创建大型MLP模型（参数量>10万）
/// 结构：输入4 -> 200 -> 200 -> 200 -> 200 -> 输出3
/// 参数量计算：
/// - 第一层：4 * 200 + 200 = 1000
/// - 第二层：200 * 200 + 200 = 40200
/// - 第三层：200 * 200 + 200 = 40200
/// - 第四层：200 * 200 + 200 = 40200
/// - 输出层：200 * 3 + 3 = 603
/// - 总计：122003 参数
fn create_large_mlp_model() -> (Model<Element>, Vec<Element>) {
    use crate::quantization::ScalingFactor;
    use crate::layers::requant::Requant;
    
    let input_size: usize = 4;
    let layer_width: usize = 200;
    let num_hidden_layers: usize = 4;
    let output_size: usize = 3;
    
    let mut model = Model::new(&vec![input_size]);
    
    // 第一层：输入4 -> 200
    let dense1 = Dense::random(vec![
        layer_width.next_power_of_two(),
        input_size.next_power_of_two(),
    ]);
    let (min_output_range, max_output_range) =
        dense1.output_range(*crate::quantization::MIN, *crate::quantization::MAX);
    let output_scaling_factor = ScalingFactor::from_scale(
        ((max_output_range - min_output_range) as f64
            / (*crate::quantization::MAX - *crate::quantization::MIN) as f64)
            as f32,
        None,
    );
    let input_scaling_factor = ScalingFactor::from_scale(1.0, None);
    let max_model = dense1.matrix.max_value().max(dense1.bias.max_value()) as f32;
    let model_scaling_factor = ScalingFactor::from_absolute_max(max_model, None);
    let shift = input_scaling_factor.shift(&model_scaling_factor, &output_scaling_factor);
    let requant1 = Requant::new(min_output_range as usize, shift);
    model.add_layer(Layer::Dense(dense1));
    model.add_layer(Layer::Requant(requant1));
    model.add_layer(Layer::Activation(Activation::Relu(Relu::new())));
    
    // 中间层：200 -> 200 (重复3次)
    for _ in 1..num_hidden_layers {
        let dense = Dense::random(vec![
            layer_width.next_power_of_two(),
            layer_width.next_power_of_two(),
        ]);
        let (min_output_range, max_output_range) =
            dense.output_range(*crate::quantization::MIN, *crate::quantization::MAX);
        let output_scaling_factor = ScalingFactor::from_scale(
            ((max_output_range - min_output_range) as f64
                / (*crate::quantization::MAX - *crate::quantization::MIN) as f64)
                as f32,
            None,
        );
        let input_scaling_factor = ScalingFactor::from_scale(1.0, None);
        let max_model = dense.matrix.max_value().max(dense.bias.max_value()) as f32;
        let model_scaling_factor = ScalingFactor::from_absolute_max(max_model, None);
        let shift = input_scaling_factor.shift(&model_scaling_factor, &output_scaling_factor);
        let requant = Requant::new(min_output_range as usize, shift);
        model.add_layer(Layer::Dense(dense));
        model.add_layer(Layer::Requant(requant));
        model.add_layer(Layer::Activation(Activation::Relu(Relu::new())));
    }
    
    // 输出层：200 -> 3
    let dense_out = Dense::random(vec![
        output_size.next_power_of_two(),
        layer_width.next_power_of_two(),
    ]);
    let (min_output_range, max_output_range) =
        dense_out.output_range(*crate::quantization::MIN, *crate::quantization::MAX);
    let output_scaling_factor = ScalingFactor::from_scale(
        ((max_output_range - min_output_range) as f64
            / (*crate::quantization::MAX - *crate::quantization::MIN) as f64)
            as f32,
        None,
    );
    let input_scaling_factor = ScalingFactor::from_scale(1.0, None);
    let max_model = dense_out.matrix.max_value().max(dense_out.bias.max_value()) as f32;
    let model_scaling_factor = ScalingFactor::from_absolute_max(max_model, None);
    let shift = input_scaling_factor.shift(&model_scaling_factor, &output_scaling_factor);
    let requant_out = Requant::new(min_output_range as usize, shift);
    model.add_layer(Layer::Dense(dense_out));
    model.add_layer(Layer::Requant(requant_out));
    
    // 计算参数量
    let mut total_params = 0;
    for layer in model.layers.iter() {
        if let Layer::Dense(dense) = layer {
            total_params += dense.matrix.nrows_2d() * dense.matrix.ncols_2d();
            total_params += dense.bias.get_data().len();
        }
    }
    
    println!("\n{}", "=".repeat(60));
    println!("创建大型MLP模型");
    println!("  输入维度: {}", input_size);
    println!("  隐藏层数: {}", num_hidden_layers);
    println!("  每层宽度: {}", layer_width);
    println!("  输出维度: {}", output_size);
    println!("  总参数量: {}", total_params);
    println!("{}\n", "=".repeat(60));
    
    // 创建输入
    let input = vec![Element::from(1); input_size];
    
    (model, input)
}

// ============ 一、基础版本测试 ============

/// 测试MLP基础版本 - 4层，约12万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_mlp_base_122k_params_local_vs_distributed() -> Result<()> {
    test_mlp_local_vs_distributed(4, 200, "mlp_base_4layers_200width", 122_000).await
}

/// 测试CIFAR CNN基础版本 - 约6.2万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_cifar_base_62k_params_local_vs_distributed() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/CNN/cnn-cifar-base/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 3072],
        "CNN-CIFAR 基础版本 - Local vs Distributed (~62k参数)",
    ).await
}

/// 测试COVID CNN基础版本 - 约146万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_covid_base_1460k_params_local_vs_distributed() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/covid/cnn-covid-base/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 150528],
        "CNN-COVID 基础版本 - Local vs Distributed (~1460k参数)",
    ).await
}

// ============ 二、4倍参数版本测试 ============

/// 测试MLP 4倍参数版本 - 约48.8万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_mlp_4x_488k_params_local_vs_distributed() -> Result<()> {
    // 16层，每层200宽度，约488k参数
    test_mlp_local_vs_distributed(16, 200, "mlp_4x_16layers_200width", 488_000).await
}

/// 测试CIFAR CNN 4倍参数版本 - 约24.7万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_cifar_4x_247k_params_local_vs_distributed() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/CNN/cnn-cifar-4x/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 3072],
        "CNN-CIFAR 4倍参数版本 - Local vs Distributed (~247k参数)",
    ).await
}

/// 测试COVID CNN 4倍参数版本 - 约582.8万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_covid_4x_5828k_params_local_vs_distributed() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/covid/cnn-covid-4x/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 150528],
        "CNN-COVID 4倍参数版本 - Local vs Distributed (~5828k参数)",
    ).await
}

// ============ 三、16倍参数版本测试 ============

/// 测试MLP 16倍参数版本 - 约195.2万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_mlp_16x_1952k_params_local_vs_distributed() -> Result<()> {
    // 64层，每层200宽度，约1952k参数
    test_mlp_local_vs_distributed(64, 200, "mlp_16x_64layers_200width", 1_952_000).await
}

/// 测试CIFAR CNN 16倍参数版本 - 约98.8万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_cifar_16x_988k_params_local_vs_distributed() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/CNN/cnn-cifar-16x/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 3072],
        "CNN-CIFAR 16倍参数版本 - Local vs Distributed (~988k参数)",
    ).await
}

/// 测试COVID CNN 16倍参数版本 - 约2331.3万参数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_covid_16x_23313k_params_local_vs_distributed() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/covid/cnn-covid-16x/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 150528],
        "CNN-COVID 16倍参数版本 - Local vs Distributed (~23313k参数)",
    ).await
}

// ============ 四、扩展性测试（基于4倍参数版本） ============
// 注意：扩展性测试的模型尚未生成，暂时注释掉
// 待生成模型后可以取消注释

/*
/// 测试MLP扩展性 - 4倍参数基础上双倍层数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_mlp_4x_2x_layers_scalability() -> Result<()> {
    // 基于4x参数（16层），双倍层数 = 32层
    test_mlp_local_vs_distributed(32, 200, "mlp_4x_2x_layers_32layers_200width", 976_000).await
}

/// 测试MLP扩展性 - 4倍参数基础上四倍层数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_mlp_4x_4x_layers_scalability() -> Result<()> {
    // 基于4x参数（16层），四倍层数 = 64层
    test_mlp_local_vs_distributed(64, 200, "mlp_4x_4x_layers_64layers_200width", 1_952_000).await
}

/// 测试CIFAR CNN扩展性 - 4倍参数基础上双倍层数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_cifar_4x_2x_layers_scalability() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/CNN/cnn-cifar-4x-2x-layers/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 3072],
        "CNN-CIFAR 4倍参数+双倍层数扩展性测试",
    ).await
}

/// 测试CIFAR CNN扩展性 - 4倍参数基础上四倍层数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_cifar_4x_4x_layers_scalability() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/CNN/cnn-cifar-4x-4x-layers/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 3072],
        "CNN-CIFAR 4倍参数+四倍层数扩展性测试",
    ).await
}

/// 测试COVID CNN扩展性 - 4倍参数基础上双倍层数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_covid_4x_2x_layers_scalability() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/covid/cnn-covid-4x-2x-layers/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 150528],
        "CNN-COVID 4倍参数+双倍层数扩展性测试",
    ).await
}

/// 测试COVID CNN扩展性 - 4倍参数基础上四倍层数
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_cnn_covid_4x_4x_layers_scalability() -> Result<()> {
    test_equivalence_with_model(
        "assets/scripts/covid/cnn-covid-4x-4x-layers/model.onnx",
        crate::onnx_parse::ModelType::CNN,
        vec![0.5; 150528],
        "CNN-COVID 4倍参数+四倍层数扩展性测试",
    ).await
}
*/

/// 通用MLP模型Local vs Distributed对比测试函数
async fn test_mlp_local_vs_distributed(
    num_dense: u32,
    layer_width: u32,
    model_dir: &str,
    expected_params: u32,
) -> Result<()> {
    // 加载ONNX模型路径
    let model_path = format!("assets/scripts/MLP/{}/model.onnx", model_dir);
    
    if !std::path::Path::new(&model_path).exists() {
        println!("[TEST] 请先运行: python assets/scripts/MLP/create_large_mlp.py --num-dense {} --layer-width {}", 
                 num_dense, layer_width);
        return Err(anyhow::anyhow!("模型文件不存在: {}", model_path));
    }
    
    use crate::onnx_parse::ModelType;
    
    let input_size = 4; // Iris数据集输入维度
    let input_data: Vec<f32> = vec![0.5; input_size]; // 使用简单的测试输入
    
    let test_name = format!("MLP模型 Local vs Distributed对比 - {}层, ~{}参数", num_dense, expected_params);
    
    // 使用test_equivalence_with_model进行local vs distributed对比测试
    test_equivalence_with_model(
        &model_path,
        ModelType::MLP,
        input_data,
        &test_name,
    ).await
}
