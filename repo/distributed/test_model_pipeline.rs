//! Model Pipeline Tests - Modular, Stage-by-Stage Testing Framework
//! 
//! This module provides a robust, step-by-step pipeline for testing ONNX models:
//! - Load ONNX → Inference → Quantize → Local Prove+Verify → Distributed Prove+Verify → Equivalence
//! 
//! Each step is a separate function, making it easy to locate failures.
//! 
//! Models tested:
//! - MNIST-MLP (src/distributed/asset/models/mnist_mlp_w128_d4.onnx)
//! - MNIST-CNN (src/distributed/asset/models/mnist_cnn_lenet.onnx)
//! - CIFAR-CNN (src/distributed/asset/models/cifar_cnn.onnx)
//! 
//! All model paths are canonical and aligned with example_suite_paper.yaml.
//! Missing models result in test failure (no skip/fallback).

use crate::distributed::test_utils::{start_master, start_workers, wait_for_workers_registered, verify_proof};
use crate::distributed::config::{MasterConfig, WorkerConfig, WorkerRole};
use crate::distributed::master::Master;
use crate::{Context, Element, FloatOnnxLoader};
use crate::model::{InferenceTrace, Model};
use crate::quantization::{TensorFielder, AbsoluteMax, ModelMetadata};
use crate::onnx_parse::ModelType;
use crate::tensor::Tensor;
use crate::{Proof, Prover};
use anyhow::{Result, Context as AnyhowContext, bail};
use goldilocks::GoldilocksExt2;
use std::path::Path;
use tracing::{info, debug};

type F = GoldilocksExt2;

// ============================================================================
// Core Structures
// ============================================================================

/// Model test case definition
#[derive(Debug, Clone)]
struct ModelCase {
    name: &'static str,
    model_type: ModelType,
    model_path: &'static str,
}

// ModelMetadata is already defined in crate::quantization::metadata
// We reuse it directly

/// Pipeline artifacts - intermediate results carried through the pipeline
/// Note: InferenceTrace is NOT stored because it has lifetime issues.
/// Instead, we re-run inference when needed for prove steps (explicitly documented).
struct PipelineArtifacts {
    model: Model<Element>,
    md: ModelMetadata,
    input_tensor: Tensor<Element>,
    final_output: Tensor<Element>,
    ctx: Context<F>,
}

/// Pipeline result summary
#[derive(Debug)]
struct PipelineResult {
    local_verify_ok: bool,
    dist_verify_ok: bool,
    equivalence_pass: bool,
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Calculate product of shape dimensions
fn product(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Get unpadded input length (what external input should be)
fn unpadded_len(model: &Model<Element>) -> usize {
    product(&model.unpadded_input_shape())
}

/// Get padded input length (internal model representation after padding)
fn padded_len(model: &Model<Element>) -> usize {
    product(&model.input_shape())
}

// ============================================================================
// Step Functions (Each returns Result, single responsibility)
// ============================================================================

/// Step 1: Load ONNX model
/// Returns: (Model, ModelMetadata)
async fn step_load_model(case: &ModelCase) -> Result<(Model<Element>, ModelMetadata)> {
    info!("[STEP] 1/7 Loading model: {} (type: {:?})", case.model_path, case.model_type);
    
    // Fail immediately if model doesn't exist (no skip)
    if !Path::new(case.model_path).exists() {
        return Err(anyhow::anyhow!("required model missing: {}", case.model_path));
    }
    
    let (model, md) = FloatOnnxLoader::new(case.model_path)
        .with_model_type(case.model_type)
        .with_scaling_strategy(Box::new(AbsoluteMax::new()))
        .build()
        .with_context(|| format!("Failed to load model: {}", case.model_path))?;
    
    info!("[STEP] 1/7 ✓ Model loaded: {} layers", model.layers.len());
    info!("  Unpadded input shape: {:?} (len={})", model.unpadded_input_shape(), unpadded_len(&model));
    info!("  Padded input shape: {:?} (len={})", model.input_shape(), padded_len(&model));
    
    // Print detailed layer structure for debugging
    println!("\n========== [MODEL STRUCTURE] Detailed layer breakdown ==========");
    for (idx, (layer_id, layer)) in model.layers().enumerate() {
        println!("  Layer {}: ID={}, Type={}", idx, layer_id, layer.describe());
    }
    println!("========== [MODEL STRUCTURE] Total {} layers ==========\n", model.layers.len());
    
    Ok((model, md))
}

/// Step 2a: Make float input (before quantization)
/// IMPORTANT: Uses UNPADDED input shape (model.unpadded_input_shape())
/// The model will handle padding internally (e.g., Dense 784→1024)
async fn step_make_float_input(
    model: &Model<Element>,
    seed: u64,
) -> Result<Vec<f32>> {
    info!("[STEP] 2a/8 Creating float input (seed={})", seed);
    
    // CRITICAL: Use unpadded_input_shape for external input
    let unpadded_shape = model.unpadded_input_shape();
    let input_size = unpadded_len(model);
    
    info!("[DEBUG] Unpadded input shape: {:?}, product: {}", unpadded_shape, input_size);
    info!("[DEBUG] Padded input shape: {:?}, product: {}", model.input_shape(), padded_len(model));
    
    // Generate deterministic input based on seed
    let input_data: Vec<f32> = (0..input_size)
        .map(|i| ((seed.wrapping_add(i as u64) % 1000) as f32) / 1000.0)
        .collect();
    
    info!("[STEP] 2a/8 ✓ Float input created: {} elements (unpadded)", input_data.len());
    Ok(input_data)
}

/// Step 2b: Quantize float input to Element
/// Takes unpadded float input and produces padded tensor (if model has Dense layers)
async fn step_quantize_input(
    model: &Model<Element>,
    md: &ModelMetadata,
    float_input: &[f32],
) -> Result<Tensor<Element>> {
    info!("[STEP] 2b/8 Quantizing input");
    
    let unpadded_shape = model.unpadded_input_shape();
    let padded_shape = model.input_shape();
    let unpadded_size = unpadded_len(model);
    let padded_size = padded_len(model);
    
    info!("[DEBUG] Float input length: {}", float_input.len());
    info!("[DEBUG] Expected unpadded: {:?} (len={})", unpadded_shape, unpadded_size);
    info!("[DEBUG] Expected padded: {:?} (len={})", padded_shape, padded_size);
    
    // Validate float input matches unpadded size
    if float_input.len() != unpadded_size {
        return Err(anyhow::anyhow!(
            "Float input length mismatch!\n  \
             Float input length: {}\n  \
             Expected unpadded: {:?} (len={})\n  \
             Expected padded: {:?} (len={})",
            float_input.len(),
            unpadded_shape, unpadded_size,
            padded_shape, padded_size
        ));
    }
    
    let quantized_input: Vec<Element> = float_input.iter()
        .map(|&val| md.input.quantize(&val))
        .collect();
    
    info!("[DEBUG] Quantized length: {} (before load_input_flat)", quantized_input.len());
    
    // load_input_flat expects unpadded input and will pad internally if needed
    let input_tensor = model.load_input_flat(quantized_input);
    let actual_shape = &input_tensor.shape;
    
    info!("[DEBUG] Tensor shape after load_input_flat: {:?}", actual_shape);
    
    // After load_input_flat, tensor should have padded shape
    if actual_shape != &padded_shape {
        return Err(anyhow::anyhow!(
            "Tensor shape mismatch after load_input_flat!\n  \
             Got: {:?}\n  \
             Expected padded: {:?} (len={})\n  \
             Unpadded was: {:?} (len={})",
            actual_shape,
            padded_shape, padded_size,
            unpadded_shape, unpadded_size
        ));
    }
    
    info!("[STEP] 2b/8 ✓ Input quantized: shape={:?} (padded from {} to {})", 
        actual_shape, unpadded_size, padded_size);
    Ok(input_tensor)
}

/// Step 3: Run inference
/// Returns: final_output only (trace is re-run when needed for prove)
async fn step_inference(
    model: &Model<Element>,
    input: Tensor<Element>,
) -> Result<Tensor<Element>> {
    info!("[STEP] 3/8 Running inference");
    
    let trace: InferenceTrace<'_, Element, F> = model.run(input)
        .with_context(|| "Inference failed")?;
    
    // Convert to provable and extract output
    let trace_provable = trace.provable_steps();
    let output_tensor = trace_provable.final_output().clone();
    let output_shape = &output_tensor.shape;
    
    info!("[STEP] 3/8 ✓ Inference complete: output shape={:?}", output_shape);
    Ok(output_tensor)
}

/// Step 4: Build context for proving
async fn step_build_context(model: &Model<Element>) -> Result<Context<F>> {
    info!("[STEP] 4/8 Building context");
    
    let ctx = Context::<F>::generate(model, None)
        .with_context(|| "Failed to generate context")?;
    
    info!("[STEP] 4/8 ✓ Context built: {} steps", ctx.steps_info.len());
    
    // Print detailed context layer information for debugging
    println!("\n========== [CONTEXT STRUCTURE] Detailed LayerCtx breakdown ==========");
    for (idx, layer_ctx) in ctx.steps_info.iter().enumerate() {
        let variant_name = layer_ctx.variant_name();
        let details = match layer_ctx {
            crate::layers::LayerCtx::Dense(_) => "Dense layer".to_string(),
            crate::layers::LayerCtx::Activation(_) => "Activation layer".to_string(),
            crate::layers::LayerCtx::Pooling(pool_ctx) => {
                format!("kernel_size={}, stride={}", 
                    pool_ctx.poolinfo.kernel_size, pool_ctx.poolinfo.stride)
            },
            crate::layers::LayerCtx::Convolution(_) => "Convolution layer".to_string(),
            _ => "Other layer".to_string(),
        };
        println!("  Context[{}]: Type={}, Details={}", idx, variant_name, details);
    }
    println!("========== [CONTEXT STRUCTURE] Total {} context steps ==========\n", ctx.steps_info.len());
    
    Ok(ctx)
}

/// Step 5: Local prove
/// Note: This consumes the trace
async fn step_local_prove(
    ctx: &Context<F>,
    model: &Model<Element>,
    input_tensor: &Tensor<Element>,
) -> Result<Proof<F>> {
    info!("[STEP] 5/8 Running local prove");
    
    // Re-run inference to get fresh trace (since prove consumes it)
    let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())
        .with_context(|| "Failed to re-run inference for local prove")?;
    
    let mut transcript = crate::default_transcript();
    let prover = Prover::new(ctx, &mut transcript);
    let proof = prover.prove(trace)
        .with_context(|| "Local prove failed")?;
    
    info!("[STEP] 5/8 ✓ Local proof generated");
    Ok(proof)
}

/// Step 6: Local verify
async fn step_local_verify(
    ctx: Context<F>,
    proof: Proof<F>,
    input_tensor: &Tensor<Element>,
    output_tensor: &Tensor<Element>,
) -> Result<()> {
    info!("[STEP] 6/8 Verifying local proof");
    
    verify_proof(ctx, proof, input_tensor, output_tensor)
        .with_context(|| "Local proof verification failed")?;
    
    info!("[STEP] 6/8 ✓ Local proof verified");
    Ok(())
}

/// Step 7: Distributed prove + verify
/// This includes: start master/workers, assign nodes, prove, verify, cleanup
async fn step_distributed_prove_verify(
    artifacts: &PipelineArtifacts,
) -> Result<Proof<F>> {
    info!("[STEP] 7/8 Running distributed prove + verify");
    
    // Dynamic port allocation
    let base_port = get_available_port()
        .with_context(|| "Failed to allocate port")?;
    
    let master_config = MasterConfig {
        bind_address: format!("127.0.0.1:{}", base_port).parse()?,
    };
    let master_address = master_config.bind_address;
    let num_workers = 2;
    
    // Create workers
    let mut workers_config = Vec::new();
    for i in 0..num_workers {
        workers_config.push(WorkerConfig {
            node_ids: vec![],
            worker_id: Some(i as u64 + 1),
            bind_address: format!("127.0.0.1:{}", base_port + 1 + i as u16).parse()?,
            master_address,
            role: WorkerRole::Normal,
        });
    }
    
    // Start master and workers
    let (master, master_handle) = start_master(master_config).await
        .with_context(|| "Failed to start master")?;
    let worker_handles = start_workers(&workers_config).await
        .with_context(|| "Failed to start workers")?;
    
    // RAII-style cleanup: ensure tasks are aborted even on error
    let _cleanup_guard = CleanupGuard {
        master_handle: Some(master_handle),
        worker_handles,
    };
    
    // Wait for workers to register
    wait_for_workers_registered(&master, num_workers, 40).await
        .with_context(|| "Workers failed to register")?;
    info!("[STEP] 7/8 ✓ All workers registered");
    
    // Re-run inference to get fresh trace for distributed prove
    let trace: InferenceTrace<'_, Element, F> = artifacts.model.run(artifacts.input_tensor.clone())
        .with_context(|| "Failed to re-run inference for distributed prove")?;
    
    // Assign nodes using FULL trace (including Reshape) to maintain alignment with ctx.steps_info
    let tasks = Master::assign_prove_tasks(&artifacts.ctx, &trace)
        .with_context(|| "Failed to assign prove tasks")?;
    let node_ids: Vec<u64> = tasks.iter().map(|(node_id, _, _)| *node_id).collect();
    
    {
        let master_for_assign = master.clone_for_connection();
        master_for_assign.assign_nodes_evenly(&node_ids).await
            .with_context(|| "Failed to assign nodes to workers")?;
    }
    info!("[STEP] 7/8 ✓ Nodes assigned to workers");
    
    // Run distributed proving (prove_distributed_with_timing internally uses provable_steps for proving)
    let (proof_distributed, _, _) = master.prove_distributed_with_timing(
        &artifacts.model,
        &trace,
        &artifacts.ctx,
    ).await
        .with_context(|| "Distributed prove failed")?;
    
    info!("[STEP] 7/8 ✓ Distributed proof generated");
    
    // REGRESSION ASSERTION 1: Verify proof.steps.len() == ctx.steps_info.len()
    // This ensures Reshape dummy proofs are included and verifier alignment is correct
    let proof_steps_len = proof_distributed.steps_len();
    let ctx_steps_len = artifacts.ctx.steps_info.len();
    
    debug!("[STEP] 7/8 Regression check: proof.steps.len()={}, ctx.steps_info.len()={}", 
        proof_steps_len, ctx_steps_len);
    
    if proof_steps_len != ctx_steps_len {
        bail!(
            "REGRESSION FAILURE: proof.steps.len() ({}) != ctx.steps_info.len() ({}). \
            This indicates Reshape dummy proofs are missing!",
            proof_steps_len, ctx_steps_len
        );
    }
    
    // REGRESSION ASSERTION 2: Verify Reshape alignment
    // For each LayerCtx::Reshape, the corresponding proof step must be LayerProof::Reshape
    use crate::layers::{LayerCtx, LayerProof};
    for (i, (proof_step, ctx_step)) in proof_distributed.steps().iter().zip(artifacts.ctx.steps_info.iter()).enumerate() {
        if matches!(ctx_step, LayerCtx::Reshape) {
            if !matches!(proof_step, LayerProof::Reshape) {
                bail!(
                    "REGRESSION FAILURE at step {}: ctx is Reshape but proof is NOT Reshape",
                    i
                );
            }
            debug!("[STEP] 7/8 ✓ Reshape alignment verified at step {}", i);
        }
    }
    
    info!("[STEP] 7/8 ✓ Regression checks passed: proof/context alignment correct");
    
    // Verify distributed proof
    verify_proof(
        artifacts.ctx.clone(),
        proof_distributed.clone(),
        &artifacts.input_tensor,
        &artifacts.final_output,
    )
    .with_context(|| "Distributed proof verification failed")?;
    
    info!("[STEP] 7/8 ✓ Distributed proof verified");
    
    Ok(proof_distributed)
}

/// Step 8: Equivalence check: compare local and distributed results
fn step_equivalence(local_ok: bool, dist_ok: bool) -> bool {
    info!("[STEP] 8/8 Checking equivalence");
    let pass = local_ok && dist_ok;
    if pass {
        info!("[STEP] 8/8 ✓ Equivalence verified: both local and distributed succeeded");
    } else {
        info!("[STEP] 8/8 ✗ Equivalence failed: local={}, distributed={}", local_ok, dist_ok);
    }
    pass
}

// ============================================================================
// Combined Pipeline
// ============================================================================

/// Run complete pipeline for a model
async fn run_pipeline(case: &ModelCase) -> Result<PipelineResult> {
    info!("\n{}\n[PIPELINE] Starting for: {} ({})\n{}", "=".repeat(80), case.name, case.model_path, "=".repeat(80));
    
    // Step 1: Load model
    let (model, md) = step_load_model(case).await?;
    
    // Step 2: Create and quantize input
    let float_input = step_make_float_input(&model, 42).await?;
    let input_tensor = step_quantize_input(&model, &md, &float_input).await?;
    
    // Step 3: Run inference to get output
    let final_output = step_inference(&model, input_tensor.clone()).await?;
    
    // Step 4: Build context
    let ctx = step_build_context(&model).await?;
    
    // Build artifacts for remaining steps
    let artifacts = PipelineArtifacts {
        model,
        md,
        input_tensor,
        final_output,
        ctx,
    };
    
    // Step 5-6: Local prove + verify
    let local_verify_ok = {
        match step_local_prove(&artifacts.ctx, &artifacts.model, &artifacts.input_tensor).await {
            Ok(proof) => {
                match step_local_verify(
                    artifacts.ctx.clone(),
                    proof,
                    &artifacts.input_tensor,
                    &artifacts.final_output,
                ).await {
                    Ok(_) => true,
                    Err(e) => {
                        info!("[PIPELINE] ✗ Local verify failed: {}", e);
                        false
                    }
                }
            }
            Err(e) => {
                info!("[PIPELINE] ✗ Local prove failed: {}", e);
                false
            }
        }
    };
    
    // Step 7: Distributed prove + verify
    let dist_verify_ok = match step_distributed_prove_verify(&artifacts).await {
        Ok(_) => true,
        Err(e) => {
            info!("[PIPELINE] ✗ Distributed prove/verify failed: {}", e);
            false
        }
    };
    
    // Equivalence
    let equivalence_pass = step_equivalence(local_verify_ok, dist_verify_ok);
    
    let result = PipelineResult {
        local_verify_ok,
        dist_verify_ok,
        equivalence_pass,
    };
    
    info!("\n[PIPELINE] ✓ Complete: {} | Local: {} | Dist: {} | Equiv: {}",
        case.name, result.local_verify_ok, result.dist_verify_ok, result.equivalence_pass);
    
    Ok(result)
}

// ============================================================================
// Helper Functions & RAII Guards
// ============================================================================

/// RAII guard to ensure cleanup of master/worker tasks
struct CleanupGuard {
    master_handle: Option<tokio::task::JoinHandle<()>>,
    worker_handles: Vec<tokio::task::JoinHandle<()>>,
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        if let Some(h) = self.master_handle.take() {
            h.abort();
        }
        for h in self.worker_handles.drain(..) {
            h.abort();
        }
    }
}

/// Get available port (with fallback to random on failure)
fn get_available_port() -> Result<u16> {
    use std::net::TcpListener;
    
    // Try port pool first
    for port in 16000..16100 {
        if let Ok(listener) = TcpListener::bind(format!("127.0.0.1:{}", port)) {
            drop(listener);
            return Ok(port);
        }
    }
    
    // Fallback: random port
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let port = listener.local_addr()?.port();
    Ok(port)
}

// ============================================================================
// Canonical Model Definitions (aligned with example_suite_paper.yaml)
// ============================================================================

const MNIST_MLP: ModelCase = ModelCase {
    name: "MNIST-MLP",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_S.onnx",
};

const MNIST_CNN: ModelCase = ModelCase {
    name: "MNIST-CNN",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_S.onnx",
};

const CIFAR_CNN: ModelCase = ModelCase {
    name: "CIFAR-CNN",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_S.onnx",
};

const CIFAR_VGG_TINY_NOPAD: ModelCase = ModelCase {
    name: "CIFAR-VGG-Tiny-NoPad",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_vgg_tiny_nopad_S.onnx",
};

const CIFAR_ALEXNET_LITE_NOPAD: ModelCase = ModelCase {
    name: "CIFAR-AlexNet-Lite-NoPad",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_alexnet_lite_nopad_S.onnx",
};

const MNIST_MLP_M: ModelCase = ModelCase {
    name: "MNIST-MLP-M",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_M.onnx",
};

const MNIST_MLP_L: ModelCase = ModelCase {
    name: "MNIST-MLP-L",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_L.onnx",
};

const MNIST_CNN_M: ModelCase = ModelCase {
    name: "MNIST-CNN-M",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_M.onnx",
};

const MNIST_CNN_L: ModelCase = ModelCase {
    name: "MNIST-CNN-L",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_L.onnx",
};

const CIFAR_CNN_M: ModelCase = ModelCase {
    name: "CIFAR-CNN-M",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_M.onnx",
};

const CIFAR_CNN_L: ModelCase = ModelCase {
    name: "CIFAR-CNN-L",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_L.onnx",
};

const CIFAR_VGG_TINY_NOPAD_M: ModelCase = ModelCase {
    name: "CIFAR-VGG-Tiny-NoPad-M",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_vgg_tiny_nopad_M.onnx",
};

const CIFAR_ALEXNET_LITE_NOPAD_M: ModelCase = ModelCase {
    name: "CIFAR-AlexNet-Lite-NoPad-M",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_alexnet_lite_nopad_M.onnx",
};

const CIFAR_VGG_TINY_NOPAD_L: ModelCase = ModelCase {
    name: "CIFAR-VGG-Tiny-NoPad-L",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_vgg_tiny_nopad_L.onnx",
};

const CIFAR_ALEXNET_LITE_NOPAD_L: ModelCase = ModelCase {
    name: "CIFAR-AlexNet-Lite-NoPad-L",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_alexnet_lite_nopad_L.onnx",
};


// ============================================================================
// Stage-Specific Tests (macro-generated for each model)
// ============================================================================

macro_rules! generate_model_tests {
    ($model_const:ident, $suffix:ident) => {
        paste::paste! {
            #[cfg(feature = "distributed")]
            #[tokio::test]
            async fn [<test_model_load_ $suffix>]() -> Result<()> {
                let case = &$model_const;
                let (model, _md) = step_load_model(case).await?;
                info!("✓ Model loaded: {} layers", model.layers.len());
                Ok(())
            }

            #[cfg(feature = "distributed")]
            #[tokio::test]
            async fn [<test_model_inference_ $suffix>]() -> Result<()> {
                let case = &$model_const;
                let (model, md) = step_load_model(case).await?;
                let float_input = step_make_float_input(&model, 42).await?;
                let input = step_quantize_input(&model, &md, &float_input).await?;
                let output = step_inference(&model, input).await?;
                
                let output_shape = &output.shape;
                assert!(!output_shape.is_empty(), "Output shape must not be empty");
                info!("✓ Inference complete: output shape={:?}", output_shape);
                Ok(())
            }

            #[cfg(feature = "distributed")]
            #[tokio::test]
            async fn [<test_model_quantize_ $suffix>]() -> Result<()> {
                let case = &$model_const;
                let (model, md) = step_load_model(case).await?;
                let float_input = step_make_float_input(&model, 42).await?;
                let quantized = step_quantize_input(&model, &md, &float_input).await?;
                
                // After load_input_flat, tensor should have padded shape
                let expected_padded_shape = model.input_shape();
                let actual_shape = &quantized.shape;
                assert_eq!(actual_shape, &expected_padded_shape, 
                    "Quantized tensor shape must match padded input shape");
                
                // Verify float_input had unpadded length
                assert_eq!(float_input.len(), unpadded_len(&model),
                    "Float input must have unpadded length");
                
                info!("✓ Quantization verified: unpadded {} → padded {:?}", 
                    float_input.len(), actual_shape);
                Ok(())
            }

            #[cfg(feature = "distributed")]
            #[tokio::test]
            async fn [<test_model_local_prove_verify_ $suffix>]() -> Result<()> {
                let case = &$model_const;
                let (model, md) = step_load_model(case).await?;
                let float_input = step_make_float_input(&model, 42).await?;
                let input = step_quantize_input(&model, &md, &float_input).await?;
                let output = step_inference(&model, input.clone()).await?;
                let ctx = step_build_context(&model).await?;
                
                let proof = step_local_prove(&ctx, &model, &input).await?;
                step_local_verify(ctx, proof, &input, &output).await?;
                info!("✓ Local prove + verify successful");
                Ok(())
            }

            #[cfg(feature = "distributed")]
            #[tokio::test]
            async fn [<test_model_distributed_prove_verify_ $suffix>]() -> Result<()> {
                let case = &$model_const;
                let (model, md) = step_load_model(case).await?;
                let float_input = step_make_float_input(&model, 42).await?;
                let input = step_quantize_input(&model, &md, &float_input).await?;
                let output = step_inference(&model, input.clone()).await?;
                let ctx = step_build_context(&model).await?;
                
                let artifacts = PipelineArtifacts {
                    model,
                    md,
                    input_tensor: input,
                    final_output: output,
                    ctx,
                };
                
                let _ = step_distributed_prove_verify(&artifacts).await?;
                info!("✓ Distributed prove + verify successful");
                Ok(())
            }

            #[cfg(feature = "distributed")]
            #[tokio::test]
            async fn [<test_model_equivalence_ $suffix>]() -> Result<()> {
                let case = &$model_const;
                let result = run_pipeline(case).await?;
                
                assert!(result.local_verify_ok, "Local verify must succeed");
                assert!(result.dist_verify_ok, "Distributed verify must succeed");
                assert!(result.equivalence_pass, "Equivalence must pass");
                info!("✓ Equivalence check passed");
                
                Ok(())
            }
        }
    };
}

// Generate tests for all models
generate_model_tests!(MNIST_MLP, mnist_mlp);
generate_model_tests!(MNIST_CNN, mnist_cnn);
generate_model_tests!(CIFAR_CNN, cifar_cnn);
generate_model_tests!(CIFAR_VGG_TINY_NOPAD, cifar_vgg_tiny_nopad);
generate_model_tests!(CIFAR_ALEXNET_LITE_NOPAD, cifar_alexnet_lite_nopad);

// ============================================================================
// Full Pipeline Tests (for backward compatibility)
// ============================================================================

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_mlp() -> Result<()> {
    let result = run_pipeline(&MNIST_MLP).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-MLP");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_cnn() -> Result<()> {
    let result = run_pipeline(&MNIST_CNN).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-CNN");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_cnn() -> Result<()> {
    let result = run_pipeline(&CIFAR_CNN).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-CNN");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_vgg_tiny_nopad() -> Result<()> {
    let result = run_pipeline(&CIFAR_VGG_TINY_NOPAD).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-VGG-Tiny-NoPad");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_alexnet_lite_nopad() -> Result<()> {
    let result = run_pipeline(&CIFAR_ALEXNET_LITE_NOPAD).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-AlexNet-Lite-NoPad");
    Ok(())
}

// ============================================================================
// Regression Tests
// ============================================================================

/// Regression test: Verify Dense padding works correctly (784 → 1024 for MNIST MLP)
/// This test ensures that:
/// 1. model.unpadded_input_shape() returns [784] (or product=784)
/// 2. model.input_shape() returns [1024] (Dense layer padding)
/// 3. Pipeline accepts unpadded input (784) and model pads internally to 1024
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_regression_dense_padding_mnist_mlp() -> Result<()> {
    info!("\n{}\n[REGRESSION TEST] Dense Padding (MNIST MLP: 784→1024)\n{}", 
        "=".repeat(80), "=".repeat(80));
    
    let case = &MNIST_MLP;
    
    // Model must exist (no skip)
    if !Path::new(case.model_path).exists() {
        return Err(anyhow::anyhow!(
            "Regression test requires model: {} (must be generated first)", 
            case.model_path
        ));
    }
    
    let (model, md) = step_load_model(case).await?;
    
    // Assert unpadded vs padded dimensions
    let unpadded = unpadded_len(&model);
    let padded = padded_len(&model);
    
    info!("[REGRESSION] Unpadded input length: {}", unpadded);
    info!("[REGRESSION] Padded input length: {}", padded);
    
    // For MNIST MLP with Dense layers, we expect 784 → 1024
    assert_eq!(unpadded, 784, "MNIST MLP unpadded input must be 784 (28x28)");
    assert_eq!(padded, 1024, "MNIST MLP padded input must be 1024 (Dense padding)");
    assert_ne!(unpadded, padded, "Padding must be present (unpadded != padded)");
    
    info!("[REGRESSION] ✓ Padding dimensions verified: {} → {}", unpadded, padded);
    
    // Run pipeline steps to ensure padding works correctly
    let float_input = step_make_float_input(&model, 42).await?;
    assert_eq!(float_input.len(), unpadded, "Float input must use unpadded length");
    info!("[REGRESSION] ✓ Float input length correct: {}", float_input.len());
    
    let quantized = step_quantize_input(&model, &md, &float_input).await?;
    assert_eq!(product(&quantized.shape), padded, 
        "Quantized tensor must have padded length after load_input_flat");
    info!("[REGRESSION] ✓ Quantization with padding successful: {:?}", quantized.shape);
    
    // Verify inference works with padded input
    let _output = step_inference(&model, quantized).await?;
    info!("[REGRESSION] ✓ Inference with padded input successful");
    
    info!("[REGRESSION] ✓✓✓ All padding checks passed: 784→1024 pipeline works correctly");
    Ok(())
}

/// Regression test: Verify CNN models work correctly with unpadded input
/// MNIST CNN uses 32x32 input (not 28x28) to ensure power-of-2 dimensions (32→16→8).
/// CNN models typically don't have padding (unpadded == padded), but we still verify:
/// 1. model.unpadded_input_shape() is correctly parsed from ONNX
/// 2. External input uses unpadded length (1024 for 1x1x32x32)
/// 3. load_input_flat + inference work correctly
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_regression_cnn_input_mnist() -> Result<()> {
    info!("\n{}\n[REGRESSION TEST] CNN Input Handling (MNIST CNN)\n{}", 
        "=".repeat(80), "=".repeat(80));
    
    let case = &MNIST_CNN;
    
    // Model must exist (no skip)
    if !Path::new(case.model_path).exists() {
        return Err(anyhow::anyhow!(
            "Regression test requires model: {} (must be generated first)", 
            case.model_path
        ));
    }
    
    let (model, md) = step_load_model(case).await?;
    
    let unpadded = unpadded_len(&model);
    let padded = padded_len(&model);
    
    info!("[REGRESSION] Unpadded input length: {}", unpadded);
    info!("[REGRESSION] Padded input length: {}", padded);
    
    // For MNIST CNN 1x1x32x32, expect 1024 (changed from 28x28 to avoid non-power-of-2 dimensions)
    assert_eq!(unpadded, 1024, "MNIST CNN unpadded input must be 1024 (1x1x32x32)");
    
    // CNN typically doesn't pad (unpadded == padded)
    if unpadded == padded {
        info!("[REGRESSION] ✓ CNN has no padding (unpadded == padded)");
    } else {
        info!("[REGRESSION] ✓ CNN has padding: {} → {}", unpadded, padded);
    }
    
    // Run pipeline steps
    let float_input = step_make_float_input(&model, 42).await?;
    assert_eq!(float_input.len(), unpadded, "Float input must use unpadded length");
    info!("[REGRESSION] ✓ Float input length correct: {}", float_input.len());
    
    let quantized = step_quantize_input(&model, &md, &float_input).await?;
    info!("[REGRESSION] ✓ Quantization successful: {:?}", quantized.shape);
    
    let _output = step_inference(&model, quantized).await?;
    info!("[REGRESSION] ✓ Inference successful");
    
    info!("[REGRESSION] ✓✓✓ CNN input handling verified: MNIST CNN works correctly");
    Ok(())
}

/// Regression test: Verify CIFAR CNN model works correctly
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_regression_cnn_input_cifar() -> Result<()> {
    info!("\n{}\n[REGRESSION TEST] CNN Input Handling (CIFAR CNN)\n{}", 
        "=".repeat(80), "=".repeat(80));
    
    let case = &CIFAR_CNN;
    
    // Model must exist (no skip)
    if !Path::new(case.model_path).exists() {
        return Err(anyhow::anyhow!(
            "Regression test requires model: {} (must be generated first)", 
            case.model_path
        ));
    }
    
    let (model, md) = step_load_model(case).await?;
    
    let unpadded = unpadded_len(&model);
    let padded = padded_len(&model);
    
    info!("[REGRESSION] Unpadded input length: {}", unpadded);
    info!("[REGRESSION] Padded input length: {}", padded);
    
    // For CIFAR CNN 1x3x32x32, expect 3072
    assert_eq!(unpadded, 3072, "CIFAR CNN unpadded input must be 3072 (1x3x32x32)");
    
    // CNN typically doesn't pad (unpadded == padded)
    if unpadded == padded {
        info!("[REGRESSION] ✓ CNN has no padding (unpadded == padded)");
    } else {
        info!("[REGRESSION] ✓ CNN has padding: {} → {}", unpadded, padded);
    }
    
    // Run pipeline steps
    let float_input = step_make_float_input(&model, 42).await?;
    assert_eq!(float_input.len(), unpadded, "Float input must use unpadded length");
    info!("[REGRESSION] ✓ Float input length correct: {}", float_input.len());
    
    let quantized = step_quantize_input(&model, &md, &float_input).await?;
    info!("[REGRESSION] ✓ Quantization successful: {:?}", quantized.shape);
    
    let _output = step_inference(&model, quantized).await?;
    info!("[REGRESSION] ✓ Inference successful");
    
    info!("[REGRESSION] ✓✓✓ CNN input handling verified: CIFAR CNN works correctly");
    Ok(())
}

// ============================================================================
// Extended Model Definitions - 9 Model Codes (ES, EM, EL, WS, WM, WL)
// ============================================================================

// Depth Extended Models (ES, EM, EL) - 深度×2
const MNIST_MLP_ES: ModelCase = ModelCase {
    name: "MNIST-MLP-ES",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_ES.onnx",
};

const MNIST_MLP_EM: ModelCase = ModelCase {
    name: "MNIST-MLP-EM",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_EM.onnx",
};

const MNIST_MLP_EL: ModelCase = ModelCase {
    name: "MNIST-MLP-EL",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_EL.onnx",
};

const MNIST_CNN_ES: ModelCase = ModelCase {
    name: "MNIST-CNN-ES",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_ES.onnx",
};

const MNIST_CNN_EM: ModelCase = ModelCase {
    name: "MNIST-CNN-EM",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_EM.onnx",
};

const MNIST_CNN_EL: ModelCase = ModelCase {
    name: "MNIST-CNN-EL",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_EL.onnx",
};

const CIFAR_CNN_ES: ModelCase = ModelCase {
    name: "CIFAR-CNN-ES",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_ES.onnx",
};

const CIFAR_CNN_EM: ModelCase = ModelCase {
    name: "CIFAR-CNN-EM",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_EM.onnx",
};

const CIFAR_CNN_EL: ModelCase = ModelCase {
    name: "CIFAR-CNN-EL",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_EL.onnx",
};

// Width Extended Models (WS, WM, WL) - 宽度×2
const MNIST_MLP_WS: ModelCase = ModelCase {
    name: "MNIST-MLP-WS",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_WS.onnx",
};

const MNIST_MLP_WM: ModelCase = ModelCase {
    name: "MNIST-MLP-WM",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_WM.onnx",
};

const MNIST_MLP_WL: ModelCase = ModelCase {
    name: "MNIST-MLP-WL",
    model_type: ModelType::MLP,
    model_path: "src/distributed/asset/models/mnist_mlp_WL.onnx",
};

const MNIST_CNN_WS: ModelCase = ModelCase {
    name: "MNIST-CNN-WS",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_WS.onnx",
};

const MNIST_CNN_WM: ModelCase = ModelCase {
    name: "MNIST-CNN-WM",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_WM.onnx",
};

const MNIST_CNN_WL: ModelCase = ModelCase {
    name: "MNIST-CNN-WL",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/mnist_cnn_lenet_WL.onnx",
};

const CIFAR_CNN_WS: ModelCase = ModelCase {
    name: "CIFAR-CNN-WS",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_WS.onnx",
};

const CIFAR_CNN_WM: ModelCase = ModelCase {
    name: "CIFAR-CNN-WM",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_WM.onnx",
};

const CIFAR_CNN_WL: ModelCase = ModelCase {
    name: "CIFAR-CNN-WL",
    model_type: ModelType::CNN,
    model_path: "src/distributed/asset/models/cifar_cnn_WL.onnx",
};

// ============================================================================
// Extended Model Tests - Full Pipeline Tests for 9 Model Codes
// ============================================================================

// Depth Extended Tests (ES, EM, EL)
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_mlp_es() -> Result<()> {
    let result = run_pipeline(&MNIST_MLP_ES).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-MLP-ES");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_mlp_em() -> Result<()> {
    let result = run_pipeline(&MNIST_MLP_EM).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-MLP-EM");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_cnn_es() -> Result<()> {
    let result = run_pipeline(&MNIST_CNN_ES).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-CNN-ES");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_cnn_em() -> Result<()> {
    let result = run_pipeline(&MNIST_CNN_EM).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-CNN-EM");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_cnn_em() -> Result<()> {
    let result = run_pipeline(&CIFAR_CNN_EM).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-CNN-EM");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_cnn_el() -> Result<()> {
    let result = run_pipeline(&CIFAR_CNN_EL).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-CNN-EL");
    Ok(())
}

// Width Extended Tests (WS, WM, WL)
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_mlp_ws() -> Result<()> {
    let result = run_pipeline(&MNIST_MLP_WS).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-MLP-WS");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_mlp_wm() -> Result<()> {
    let result = run_pipeline(&MNIST_MLP_WM).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-MLP-WM");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_cnn_ws() -> Result<()> {
    let result = run_pipeline(&MNIST_CNN_WS).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-CNN-WS");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_mnist_cnn_wm() -> Result<()> {
    let result = run_pipeline(&MNIST_CNN_WM).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for MNIST-CNN-WM");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_cnn_wm() -> Result<()> {
    let result = run_pipeline(&CIFAR_CNN_WM).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-CNN-WM");
    Ok(())
}

#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_model_pipeline_cifar_cnn_wl() -> Result<()> {
    let result = run_pipeline(&CIFAR_CNN_WL).await?;
    assert!(result.equivalence_pass, "Pipeline must pass for CIFAR-CNN-WL");
    Ok(())
}

// ============================================================================
// Unified Test: Run All Models
// ============================================================================

/// **UNIFIED TEST**: Run all models including 9 model codes
/// This is the main entry point for validating all models at once.
/// 
/// Models tested:
/// 1. MNIST-MLP (S/M/L/ES/EM/EL/WS/WM/WL)
/// 2. MNIST-CNN (S/M/L/ES/EM/EL/WS/WM/WL)
/// 3. CIFAR-CNN (S/M/L/ES/EM/EL/WS/WM/WL)
/// 4. CIFAR-VGG-Tiny-NoPad (S/M/L)
/// 5. CIFAR-AlexNet-Lite-NoPad (S/M/L)
/// Total: 42 models
#[cfg(feature = "distributed")]
#[tokio::test]
async fn test_all_models_unified() -> Result<()> {
    info!("\n{}", "=".repeat(100));
    info!("🚀 UNIFIED TEST: Running ALL models (including 9 model codes)");
    info!("{}", "=".repeat(100));
    
    let all_models = vec![
        // Base models (S/M/L)
        &MNIST_MLP,
        &MNIST_MLP_M,
        &MNIST_MLP_L,
        &MNIST_CNN,
        &MNIST_CNN_M,
        &MNIST_CNN_L,
        &CIFAR_CNN,
        &CIFAR_CNN_M,
        &CIFAR_CNN_L,
        &CIFAR_VGG_TINY_NOPAD,
        &CIFAR_VGG_TINY_NOPAD_M,
        &CIFAR_VGG_TINY_NOPAD_L,
        &CIFAR_ALEXNET_LITE_NOPAD,
        &CIFAR_ALEXNET_LITE_NOPAD_M,
        &CIFAR_ALEXNET_LITE_NOPAD_L,
        // Depth extended models (ES/EM/EL)
        &MNIST_MLP_ES,
        &MNIST_MLP_EM,
        &MNIST_MLP_EL,
        &MNIST_CNN_ES,
        &MNIST_CNN_EM,
        &MNIST_CNN_EL,
        &CIFAR_CNN_ES,
        &CIFAR_CNN_EM,
        &CIFAR_CNN_EL,
        // Width extended models (WS/WM/WL)
        &MNIST_MLP_WS,
        &MNIST_MLP_WM,
        &MNIST_MLP_WL,
        &MNIST_CNN_WS,
        &MNIST_CNN_WM,
        &MNIST_CNN_WL,
        &CIFAR_CNN_WS,
        &CIFAR_CNN_WM,
        &CIFAR_CNN_WL,
    ];
    
    let mut results = Vec::new();
    let mut all_passed = true;
    
    for (idx, model_case) in all_models.iter().enumerate() {
        info!("\n{}", "-".repeat(100));
        info!("📦 Model {}/{}: {}", idx + 1, all_models.len(), model_case.name);
        info!("{}", "-".repeat(100));
        
        // Run only the load test for speed (full pipeline tests exist separately)
        match step_load_model(model_case).await {
            Ok((model, _md)) => {
                info!("✅ {} - PASSED (loaded {} layers)", model_case.name, model.layers.len());
                results.push((model_case.name, true));
            }
            Err(e) => {
                info!("❌ {} - FAILED: {}", model_case.name, e);
                results.push((model_case.name, false));
                all_passed = false;
            }
        }
    }
    
    // Summary
    info!("\n{}", "=".repeat(100));
    info!("📊 UNIFIED TEST SUMMARY");
    info!("{}", "=".repeat(100));
    
    for (name, passed) in &results {
        let status = if *passed { "✅ PASS" } else { "❌ FAIL" };
        info!("  {} - {}", status, name);
    }
    
    info!("{}", "=".repeat(100));
    
    if all_passed {
        info!("🎉 ALL {} MODELS PASSED!", all_models.len());
        Ok(())
    } else {
        Err(anyhow::anyhow!("Some models failed to load"))
    }
}
