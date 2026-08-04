use crate::distributed::task::{TaskAssignment, TaskSummary, NodeId};
use crate::iop::Context;
use crate::model::InferenceTrace;
use crate::Element;
use anyhow::Result;
use goldilocks::GoldilocksExt2;
use std::collections::HashMap;
use tracing::info;

type F = GoldilocksExt2;

/// Input parameters for bench logic
pub struct BenchParams {
    pub onnx_path: String,
    pub io_path: String,
    pub num_samples: usize,
    pub quantization: String,
}

/// Split prove loop into multiple tasks according to configuration
/// This method simulates the loop in prover.prove(), but doesn't actually execute proof, instead builds tasks
/// 
/// # Deprecated
/// This function has been replaced by `Master::assign_prove_tasks`.
/// Kept only for backward compatibility and visualization purposes.
/// New code should use `Master::assign_prove_tasks` method.
#[deprecated(note = "Use Master::assign_prove_tasks instead")]
pub fn build_prove_tasks<'a>(
    ctx: &'a Context<F>,
    trace: &InferenceTrace<'a, Element, F>,  // Fix: correct order is Element, F
    worker_node_ids: &HashMap<u64, Vec<u64>>, // worker_id -> node_ids
) -> Result<Vec<TaskAssignment>> {
    info!("[MASTER] Building prove tasks from trace...");
    
    // Simplify: directly build tasks, don't compute last_claim (this will be computed during actual prove)
    let mut tasks_by_worker: HashMap<u64, Vec<TaskSummary>> = HashMap::new();
    
    // Iterate over all nodes (in reverse order, consistent with prover.prove())
    // steps_info is already in reverse order (see context.rs comments)
    for (idx, layer_ctx) in ctx.steps_info.iter().enumerate() {
        // Get corresponding step from trace (reverse order)
        let step_idx = ctx.steps_info.len() - 1 - idx;
        let step = trace.steps.get(step_idx)
            .ok_or(anyhow::anyhow!("Step in trace not found for index {}", step_idx))?;
        
        let node_id = step.id;
        
        // Create task summary
        let task_summary = TaskSummary {
            node_id,
            operation: step.layer.describe(), // Use layer description
            num_claims: 0, // Placeholder, actually needs to be computed from claims_by_layer
            layer_type: layer_ctx.variant_name().to_string(),
        };
        
        // Find worker responsible for this node_id
        for (worker_id, assigned_node_ids) in worker_node_ids {
            if assigned_node_ids.contains(&(node_id as u64)) {
                tasks_by_worker
                    .entry(*worker_id)
                    .or_insert_with(Vec::new)
                    .push(task_summary);
                break;
            }
        }
    }
    
    // Build TaskAssignment list
    let mut assignments = Vec::new();
    for (worker_id, node_ids) in worker_node_ids {
        let tasks = tasks_by_worker.remove(worker_id).unwrap_or_default();
        assignments.push(TaskAssignment {
            worker_id: *worker_id,
            assigned_node_ids: node_ids.iter().map(|&id| id as usize).collect(),
            tasks,
        });
    }
    
    info!("[MASTER] Built {} task assignments", assignments.len());
    Ok(assignments)
}

/// Print all tasks (for debugging)
pub fn print_tasks(assignments: &[TaskAssignment]) {
    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║              DISTRIBUTED PROVE TASKS                        ║");
    println!("╠═══════════════════════════════════════════════════════════╣");
    
    for assignment in assignments {
        println!("║ {}", assignment);
        println!("╠═══════════════════════════════════════════════════════════╣");
    }
    
    let total_tasks: usize = assignments.iter().map(|a| a.tasks.len()).sum();
    println!("║ Total tasks: {}                                            ║", total_tasks);
    println!("╚═══════════════════════════════════════════════════════════╝\n");
}

/// Run bench logic and build tasks (doesn't actually execute proof)
/// This method simulates the complete flow in bench.rs, but only builds tasks without executing in prove phase
/// Note: This function needs to be able to load ONNX models, but parse feature may not exist
/// If compiled without parse feature, this function will return error at runtime
/// 
/// # Deprecated
/// This function's functionality has been replaced by the following Master methods:
/// - `Master::load_model` - Load model
/// - `Master::run_inference_with_model` - Run inference
/// - `Master::generate_context` - Generate Context
/// - `Master::assign_prove_tasks` - Assign tasks
/// 
/// Kept only for backward compatibility. New code should use Master's high-level API.
#[deprecated(note = "Use Master::load_model, Master::run_inference_with_model, Master::generate_context, and Master::assign_prove_tasks instead")]
#[cfg_attr(not(feature = "parse"), allow(unused))]
pub async fn run_bench_and_build_tasks(
    params: BenchParams,
    worker_node_ids: &HashMap<u64, Vec<u64>>,
) -> Result<Vec<TaskAssignment>> {
    use crate::quantization::{InferenceObserver, ScalingStrategy};
    use crate::FloatOnnxLoader;
    use std::fs::File;
    use std::io::BufReader;
    use serde::{Deserialize, Serialize};
    
    info!("[MASTER] Starting bench logic to build tasks...");
    info!("[MASTER] ONNX: {}, IO: {}, Samples: {}", 
        params.onnx_path, params.io_path, params.num_samples);
    
    // 1. Read input/output data (simplified version, only read first sample)
    #[derive(Clone, Serialize, Deserialize)]
    struct InputJSON {
        input_data: Vec<Vec<f32>>,
        output_data: Vec<Vec<f32>>,
        pytorch_output: Vec<Vec<f32>>,
    }
    
    info!("[MASTER] Reading input/output from {}", params.io_path);
    let file = File::open(&params.io_path)
        .map_err(|e| anyhow::anyhow!("Failed to open IO file {}: {}", params.io_path, e))?;
    let reader = BufReader::new(file);
    let mut input_json: InputJSON = serde_json::from_reader(reader)
        .map_err(|e| anyhow::anyhow!("Failed to parse IO JSON: {}", e))?;
    
    // Only take first sample
    if !input_json.input_data.is_empty() {
        input_json.input_data.truncate(1);
        input_json.output_data.truncate(1);
        input_json.pytorch_output.truncate(1);
    }
    
    info!("[MASTER] Loaded {} input sample(s)", input_json.input_data.len());
    
    // 2. Load model
    info!("[MASTER] Loading ONNX model from {}", params.onnx_path);
    let strategy: Box<dyn ScalingStrategy> = match params.quantization.as_str() {
        "inference" => Box::new(InferenceObserver::new_with_representative_input(
            input_json.input_data.clone(),
        )),
        "maxabs" => Box::new(crate::quantization::AbsoluteMax::new()),
        _ => return Err(anyhow::anyhow!("Unsupported quantization strategy: {}", params.quantization)),
    };
    
    // build() method requires parse feature (same as bench.rs)
    // Since distributed feature may not include parse, we need conditional compilation
    #[cfg(not(feature = "parse"))]
    {
        return Err(anyhow::anyhow!("Feature 'parse' is required to load ONNX models. Please compile with --features 'distributed,parse'"));
    }
    
    #[cfg(feature = "parse")]
    let (model, md) = {
        FloatOnnxLoader::new(&params.onnx_path)
            .with_scaling_strategy(strategy)
            .with_keep_float(true)
            .build()
            .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))?
    };
    
    #[cfg(feature = "parse")]
    {
        info!("[MASTER] Model loaded successfully");
        model.describe();
        
        // 3. Quantize input
        info!("[MASTER] Quantizing inputs...");
        let input_sf = md.input.first().ok_or_else(|| anyhow::anyhow!("No input scaling factor"))?;
        let inputs: Vec<Vec<Element>> = input_json
            .input_data
            .into_iter()
            .map(|input| input.into_iter().map(|e| input_sf.quantize(&e)).collect())
            .collect();
        
        info!("[MASTER] Quantized {} input(s)", inputs.len());
        
        // 4. Generate Context
        info!("[MASTER] Generating context for proving...");
        let ctx = Context::<F>::generate(&model, None)
            .map_err(|e| anyhow::anyhow!("Failed to generate context: {}", e))?;
        info!("[MASTER] Context generated");
        
        // 5. Run inference (only process first input)
        if inputs.is_empty() {
            return Err(anyhow::anyhow!("No inputs to process"));
        }
        
        let input = &inputs[0];
        info!("[MASTER] Running inference for first input...");
        // load_input_flat requires Vec<Vec<Element>>, so need to wrap
        let input_wrapped = vec![input.clone()];
        let input_tensors = model.load_input_flat(input_wrapped)
            .map_err(|e| anyhow::anyhow!("Failed to load input: {}", e))?;
        let trace = model.run(&input_tensors)
            .map_err(|e| anyhow::anyhow!("Failed to run inference: {}", e))?;
        info!("[MASTER] Inference completed");
        
        // 6. Build tasks
        info!("[MASTER] Building prove tasks from trace...");
        let assignments = build_prove_tasks(&ctx, &trace, worker_node_ids)?;
        
        // 7. Print tasks
        print_tasks(&assignments);
        
        Ok(assignments)
    }
}

