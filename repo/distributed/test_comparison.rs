/// Comparison test: Local proving vs Distributed proving
/// 
/// This file is used to compare local and distributed proving results to ensure distributed implementation is correct
/// 
/// Run command:
/// cargo test --features distributed test_simple_dense_comparison -- --nocapture

use crate::{
    Context, Element, FloatOnnxLoader, Prover,
    quantization::{InferenceObserver, ScalingStrategy, TensorFielder},
    model::{InferenceTrace, Model},
};
use crate::distributed::{
    config::{DistributedConfig, MasterConfig, WorkerConfig, WorkerRole},
    master::Master,
    worker::Worker,
    logging,
};
use anyhow::Result;
use goldilocks::GoldilocksExt2;
use std::time::Duration;
use std::sync::Arc;
use tokio::sync::Mutex;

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

/// Load simplest MLP model
fn load_simple_model() -> Result<(Model<Element>, Vec<Element>)> {
    use crate::onnx_parse::ModelType;
    
    let onnx_path = "assets/scripts/MLP/mlp-iris-01.onnx";
    
    if !std::path::Path::new(onnx_path).exists() {
        return Err(anyhow::anyhow!("Model not found: {}", onnx_path));
    }
    
    // Use fixed simple input (all 1s)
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
    
    Ok((model, quantized_input))
}

/// Local proving (standard implementation)
fn local_prove(
    model: &Model<Element>,
    quantized_input: Vec<Element>,
) -> Result<(crate::Proof<F>, Vec<u8>)> {
    println!("\n[LOCAL] Starting local proving...");
    
    // Run inference
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    println!("[LOCAL] Inference complete: {} steps", trace.steps.len());
    
    // Generate Context
    let ctx = Context::<F>::generate(&model, None)?;
    println!("[LOCAL] Context generated: {} steps_info", ctx.steps_info.len());
    
    // Create transcript and prover
    let mut transcript = crate::default_transcript();
    let prover = Prover::new(&ctx, &mut transcript);
    
    // Execute proof (prove handles all initialization internally)
    let proof = prover.prove(trace)?;
    println!("[LOCAL] ✓ Proof generated");
    
    // Serialize proof for comparison
    let proof_bytes = bincode::serialize(&proof)?;
    println!("[LOCAL] Proof size: {} bytes", proof_bytes.len());
    
    Ok((proof, proof_bytes))
}

/// Distributed proving
async fn distributed_prove(
    model: &Model<Element>,
    quantized_input: Vec<Element>,
    num_workers: usize,
) -> Result<(crate::Proof<F>, Vec<u8>)> {
    println!("\n[DISTRIBUTED] Starting distributed proving with {} workers...", num_workers);
    
    // Run inference
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    println!("[DISTRIBUTED] Inference complete: {} steps", trace.steps.len());
    
    // Generate Context
    let ctx = Context::<F>::generate(&model, None)?;
    println!("[DISTRIBUTED] Context generated: {} steps_info", ctx.steps_info.len());
    
    // Configure Master and Workers
    use std::net::{IpAddr, Ipv4Addr, SocketAddr};
    
    let master_config = MasterConfig {
        bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 8080),
    };
    
    let master_address = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 8080);
    
    let mut worker_configs = Vec::new();
    for i in 0..num_workers {
        worker_configs.push(WorkerConfig {
            node_ids: vec![i as u64],
            worker_id: Some(i as u64),
            bind_address: SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), 8081 + i as u16),
            master_address,
            role: WorkerRole::Normal,
        });
    }
    
    // Start Workers
    let worker_handles = Arc::new(Mutex::new(Vec::new()));
    let worker_handles_clone = worker_handles.clone();
    
    for (idx, worker_config) in worker_configs.iter().enumerate() {
        let config = worker_config.clone();
        let log_writer = crate::distributed::logging::WorkerLogWriter::new(idx as u64)?;
        
        let handle = tokio::spawn(async move {
            let mut worker = Worker::new_with_log_writer(config, log_writer);
            if let Err(e) = worker.start().await {
                eprintln!("[WORKER-{}] Error: {}", idx, e);
            }
        });
        
        worker_handles_clone.lock().await.push(handle);
    }
    
    // Start Master
    let master = Arc::new(Mutex::new(Master::new(master_config.clone())));
    let master_clone = master.clone();
    
    let master_handle = {
        let master_for_start = {
            let master_guard = master_clone.lock().await;
            master_guard.clone_for_connection()
        };
        tokio::spawn(async move {
            let mut m = master_for_start;
            if let Err(e) = m.start().await {
                eprintln!("[MASTER] Error: {}", e);
            }
        })
    };
    
    println!("[DISTRIBUTED] Master and Workers started");
    
    // Wait for Workers to register
    tokio::time::sleep(Duration::from_millis(2000)).await;
    
    let registered = {
        let m = master.lock().await;
        m.registered_worker_count().await
    };
    
    if registered < num_workers {
        return Err(anyhow::anyhow!("Only {} of {} workers registered", registered, num_workers));
    }
    
    println!("[DISTRIBUTED] ✓ All {} workers registered", num_workers);
    
    // Assign nodes
    let tasks = Master::assign_prove_tasks(&ctx, &trace)?;
    let node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
    
    {
        let master_guard = master.lock().await;
        master_guard.assign_nodes_from_model(&node_ids).await?;
    }
    
    println!("[DISTRIBUTED] ✓ Nodes assigned to {} workers", num_workers);
    
    // Execute distributed proving
    let proof = {
        let master_guard = master.lock().await;
        master_guard.prove_distributed(model, &trace, &ctx).await?
    };
    
    println!("[DISTRIBUTED] ✓ Proof generated");
    
    // Cleanup
    master_handle.abort();
    for handle in worker_handles.lock().await.iter() {
        handle.abort();
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    
    // Serialize proof for comparison
    let proof_bytes = bincode::serialize(&proof)?;
    println!("[DISTRIBUTED] Proof size: {} bytes", proof_bytes.len());
    
    Ok((proof, proof_bytes))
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

/// Compare two proofs
fn compare_proofs(local_bytes: &[u8], distributed_bytes: &[u8]) -> Result<()> {
    println!("\n[COMPARISON] Comparing proofs...");
    println!("[COMPARISON] Local proof size: {} bytes", local_bytes.len());
    println!("[COMPARISON] Distributed proof size: {} bytes", distributed_bytes.len());
    
    if local_bytes.len() != distributed_bytes.len() {
        println!("[COMPARISON] ⚠️  WARNING: Proof sizes differ!");
        println!("[COMPARISON] This may be expected if implementation details differ");
    }
    
    // Compare byte content
    let mut diff_count = 0;
    let max_diff_to_show = 10;
    
    for (i, (local_byte, dist_byte)) in local_bytes.iter().zip(distributed_bytes.iter()).enumerate() {
        if local_byte != dist_byte {
            diff_count += 1;
            if diff_count <= max_diff_to_show {
                println!("[COMPARISON] Byte {}: local={:#04x}, distributed={:#04x}", 
                    i, local_byte, dist_byte);
            }
        }
    }
    
    if diff_count > 0 {
        println!("[COMPARISON] ⚠️  Found {} differing bytes (showed first {})", 
            diff_count, max_diff_to_show.min(diff_count));
    } else {
        println!("[COMPARISON] ✓ Proofs are byte-identical!");
    }
    
    Ok(())
}

// ============ Test: Simplest Dense Layer Comparison ============

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_simple_dense_comparison() -> Result<()> {
    init_logging()?;
    
    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║   COMPARISON TEST: Local vs Distributed (Dense only)     ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");
    
    // Load model
    println!("[SETUP] Loading model...");
    let (model, quantized_input) = match load_simple_model() {
        Ok(result) => result,
        Err(e) => {
            println!("[TEST] [SKIP] {}", e);
            return Ok(());
        }
    };
    
    println!("[SETUP] ✓ Model loaded");
    model.describe();
    
    // Get input and output for verification
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace_for_output: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    let final_output = trace_for_output.final_output().clone();
    
    // Generate Context (for verification)
    let ctx = Context::<F>::generate(&model, None)?;
    
    // ============ Local Proving ============
    println!("\n{}", "=".repeat(60));
    println!("PHASE 1: LOCAL PROVING");
    println!("{}", "=".repeat(60));
    
    let (local_proof, local_bytes) = local_prove(&model, quantized_input.clone())?;
    
    // Verify local proof
    println!("\n[LOCAL] Verifying local proof...");
    verify_proof(&ctx, &local_proof, &input_tensor, &final_output)?;
    println!("[LOCAL] ✓ Local proof verified successfully");
    
    // ============ Distributed Proving ============
    println!("\n{}", "=".repeat(60));
    println!("PHASE 2: DISTRIBUTED PROVING");
    println!("{}", "=".repeat(60));
    
    let num_workers = 2;
    let (distributed_proof, distributed_bytes) = distributed_prove(&model, quantized_input.clone(), num_workers).await?;
    
    // Verify distributed proof
    println!("\n[DISTRIBUTED] Verifying distributed proof...");
    verify_proof(&ctx, &distributed_proof, &input_tensor, &final_output)?;
    println!("[DISTRIBUTED] ✓ Distributed proof verified successfully");
    
    // ============ Compare Results ============
    println!("\n{}", "=".repeat(60));
    println!("PHASE 3: COMPARISON");
    println!("{}", "=".repeat(60));
    
    compare_proofs(&local_bytes, &distributed_bytes)?;
    
    println!("\n{}", "=".repeat(60));
    println!("TEST SUMMARY");
    println!("{}", "=".repeat(60));
    println!("✓ Local proof: VALID");
    println!("✓ Distributed proof: VALID");
    println!("✓ Both proofs verify correctly");
    
    Ok(())
}

// ============ Test: Only Test Local Proving (for quick verification) ============

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_local_proving_only() -> Result<()> {
    init_logging()?;
    
    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║        TEST: Local Proving Only (Baseline)               ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");
    
    // Load model
    let (model, quantized_input) = match load_simple_model() {
        Ok(result) => result,
        Err(e) => {
            println!("[TEST] [SKIP] {}", e);
            return Ok(());
        }
    };
    
    println!("[SETUP] ✓ Model loaded");
    
    // Execute local proving
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    let final_output = trace.final_output().clone();
    
    let ctx = Context::<F>::generate(&model, None)?;
    
    let (proof, _) = local_prove(&model, quantized_input)?;
    
    // Verify
    println!("\n[TEST] Verifying proof...");
    verify_proof(&ctx, &proof, &input_tensor, &final_output)?;
    println!("[TEST] ✓ Proof verified successfully");
    
    Ok(())
}

// ============ Test: Only Test Distributed Proving (for quick verification) ============

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_distributed_proving_only() -> Result<()> {
    init_logging()?;
    
    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║     TEST: Distributed Proving Only (Target)              ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");
    
    // Load model
    let (model, quantized_input) = match load_simple_model() {
        Ok(result) => result,
        Err(e) => {
            println!("[TEST] [SKIP] {}", e);
            return Ok(());
        }
    };
    
    println!("[SETUP] ✓ Model loaded");
    
    // Execute distributed proving
    let input_tensor = model.load_input_flat(quantized_input.clone());
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())?;
    let final_output = trace.final_output().clone();
    
    let ctx = Context::<F>::generate(&model, None)?;
    
    let num_workers = 2;
    let (proof, _) = distributed_prove(&model, quantized_input, num_workers).await?;
    
    // Verify
    println!("\n[TEST] Verifying proof...");
    verify_proof(&ctx, &proof, &input_tensor, &final_output)?;
    println!("[TEST] ✓ Proof verified successfully");
    
    Ok(())
}
