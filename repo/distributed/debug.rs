/// Debug utility module
/// 
/// Used to print key information during distributed proving process, focusing on:
/// - Tensor dimensions, length, consistency
/// - Claims count, point length, consistency
/// - LayerCtx type and parameter dimensions
/// - StepData inputs/outputs dimensions
/// - Transcript state and order
/// 
/// Note: Does not print payload data, only focuses on metadata information

use crate::{
    tensor::Tensor,
    Claim,
    Element,
};
use crate::layers::LayerCtx;
use ff_ext::ExtensionField;
use transcript::Transcript;

/// Print Tensor dimension information
pub fn print_tensor_info<E: ExtensionField>(
    name: &str,
    tensor: &Tensor<E>,
) {
    let shape = tensor.get_shape();
    let data_len = tensor.get_data().len();
    let expected_len: usize = shape.iter().product();
    let is_consistent = data_len == expected_len;
    
    println!("[DEBUG] Tensor: {}", name);
    println!("[DEBUG]   Shape: {:?}", shape);
    println!("[DEBUG]   Data length: {}", data_len);
    println!("[DEBUG]   Expected length (product of shape): {}", expected_len);
    println!("[DEBUG]   Consistency: {}", if is_consistent { "✓" } else { "✗ MISMATCH" });
    if !is_consistent {
        println!("[DEBUG]   ⚠️  WARNING: Shape and data length mismatch!");
    }
    println!();
}

/// Print Tensor dimension information (Element type)
pub fn print_tensor_element_info(
    name: &str,
    tensor: &Tensor<Element>,
) {
    let shape = tensor.get_shape();
    let data_len = tensor.get_data().len();
    let expected_len: usize = shape.iter().product();
    let is_consistent = data_len == expected_len;
    
    println!("[DEBUG] Tensor (Element): {}", name);
    println!("[DEBUG]   Shape: {:?}", shape);
    println!("[DEBUG]   Data length: {}", data_len);
    println!("[DEBUG]   Expected length (product of shape): {}", expected_len);
    println!("[DEBUG]   Consistency: {}", if is_consistent { "✓" } else { "✗ MISMATCH" });
    if !is_consistent {
        println!("[DEBUG]   ⚠️  WARNING: Shape and data length mismatch!");
    }
    println!();
}

/// Print multiple Tensors' dimension information and check consistency
pub fn print_tensors_info<E: ExtensionField>(
    tensors: &[(&str, &Tensor<E>)],
) {
    println!("[DEBUG] ===== Tensor Batch Info =====");
    for (name, tensor) in tensors {
        print_tensor_info(name, tensor);
    }
    
    // Check dimension consistency
    if tensors.len() > 1 {
        let first_shape = tensors[0].1.get_shape();
        let all_same_shape = tensors.iter().all(|(_, t)| t.get_shape() == first_shape);
        println!("[DEBUG] All tensors have same shape: {}", if all_same_shape { "✓" } else { "✗" });
        if !all_same_shape {
            println!("[DEBUG] Shape variations:");
            for (name, tensor) in tensors {
                println!("[DEBUG]   {}: {:?}", name, tensor.get_shape());
            }
        }
    }
    println!("[DEBUG] =============================\n");
}

/// Print Claim information
pub fn print_claim_info<E: ExtensionField>(
    name: &str,
    claim: &Claim<E>,
) {
    // In distributed module can directly access point field
    let point_len = claim.point.len();
    
    println!("[DEBUG] Claim: {}", name);
    println!("[DEBUG]   Point length: {}", point_len);
    println!("[DEBUG]   Has eval: {}", true);
    println!();
}

/// Print multiple Claims' information and check consistency
pub fn print_claims_info<E: ExtensionField>(
    name: &str,
    claims: &[Claim<E>],
) {
    println!("[DEBUG] Claims: {} (count: {})", name, claims.len());
    
    if claims.is_empty() {
        println!("[DEBUG]   ⚠️  Empty claims list!");
        println!();
        return;
    }
    
    // Check point length consistency
    let first_point_len = claims[0].point.len();
    let all_same_point_len = claims.iter().all(|c| c.point.len() == first_point_len);
    
    println!("[DEBUG]   First claim point length: {}", first_point_len);
    println!("[DEBUG]   All claims have same point length: {}", 
        if all_same_point_len { "✓" } else { "✗ MISMATCH" });
    
    if !all_same_point_len {
        println!("[DEBUG]   ⚠️  WARNING: Point length mismatch!");
        let mut point_len_counts = std::collections::HashMap::new();
        for claim in claims {
            *point_len_counts.entry(claim.point.len()).or_insert(0) += 1;
        }
        println!("[DEBUG]   Point length distribution:");
        for (len, count) in point_len_counts {
            println!("[DEBUG]     Length {}: {} claims", len, count);
        }
    }
    println!();
}

/// Print LayerCtx type and key parameter information
pub fn print_layer_ctx_info<E: ExtensionField + serde::de::DeserializeOwned>(
    name: &str,
    ctx: &LayerCtx<E>,
) where
    E::BaseField: serde::de::DeserializeOwned,
{
    println!("[DEBUG] LayerCtx: {}", name);
    println!("[DEBUG]   Type: {}", ctx.variant_name());
    
    match ctx {
        LayerCtx::Dense(dense_ctx) => {
            println!("[DEBUG]   DenseCtx:");
            println!("[DEBUG]     matrix_poly_id: {}", dense_ctx.matrix_poly_id);
            println!("[DEBUG]     bias_poly_id: {}", dense_ctx.bias_poly_id);
            println!("[DEBUG]     matrix_poly_aux.max_degree: {}", dense_ctx.matrix_poly_aux.max_degree);
            println!("[DEBUG]     matrix_poly_aux.max_num_variables: {}", dense_ctx.matrix_poly_aux.max_num_variables);
        },
        LayerCtx::Convolution(conv_ctx) => {
            println!("[DEBUG]   ConvCtx:");
            println!("[DEBUG]     poly_id: {}", conv_ctx.poly_id);
            // Note: ConvCtx structure may have different fields
        },
        LayerCtx::Activation(activation_ctx) => {
            println!("[DEBUG]   ActivationCtx:");
            println!("[DEBUG]     poly_id: {}", activation_ctx.poly_id);
            println!("[DEBUG]     num_vars: {}", activation_ctx.num_vars);
        },
        LayerCtx::Pooling(pooling_ctx) => {
            println!("[DEBUG]   PoolingCtx:");
            println!("[DEBUG]     poly_id: {}", pooling_ctx.poly_id);
            println!("[DEBUG]     num_vars: {}", pooling_ctx.num_vars);
        },
        LayerCtx::Requant(requant_ctx) => {
            println!("[DEBUG]   RequantCtx:");
            println!("[DEBUG]     poly_id: {}", requant_ctx.poly_id);
        },
        LayerCtx::Reshape => {
            println!("[DEBUG]   ReshapeCtx (no additional info)");
        },
        LayerCtx::SchoolBookConvolution(_) => {
            println!("[DEBUG]   SchoolBookConvCtx");
        },
        LayerCtx::Table(_) => {
            println!("[DEBUG]   TableCtx");
        },
    }
    println!();
}

// Note: StepData type doesn't exist in the current codebase
// This function is commented out as it references non-existent types
/*
/// Print StepData information
pub fn print_step_data_info<D, E: ExtensionField>(
    name: &str,
    step_data: &StepData<D, E>,
) where
    D: Clone,
{
    // Implementation removed - StepData type doesn't exist
}
*/

/// Print Transcript state information
pub fn print_transcript_info<T: Transcript<E>, E: ExtensionField>(
    name: &str,
    transcript: &T,
) {
    println!("[DEBUG] Transcript: {}", name);
    // Note: Transcript trait may not have direct method to get state
    // Here we can only print basic information
    println!("[DEBUG]   Type: {}", std::any::type_name::<T>());
    println!("[DEBUG]   Note: Transcript state cannot be directly inspected");
    println!("[DEBUG]   Important: Ensure transcript operations are in correct order!");
    println!();
}

/// Print serialized data size information
pub fn print_serialized_size_info(
    name: &str,
    data: &[u8],
) {
    println!("[DEBUG] Serialized data: {}", name);
    println!("[DEBUG]   Size: {} bytes ({:.2} KB)", 
        data.len(), 
        data.len() as f64 / 1024.0);
    println!();
}

/// Print task assignment information
pub fn print_task_info(
    task_id: u64,
    node_id: u64,
    layer_type: &str,
    layer_ctx_size: usize,
    last_claim_size: usize,
    input_size: usize,
    output_size: usize,
    step_info_size: usize,
) {
    println!("[DEBUG] ===== Task Info =====");
    println!("[DEBUG] Task ID: {}", task_id);
    println!("[DEBUG] Node ID: {}", node_id);
    println!("[DEBUG] Layer Type: {}", layer_type);
    println!("[DEBUG] Serialized sizes:");
    println!("[DEBUG]   LayerCtx: {} bytes ({:.2} KB)", layer_ctx_size, layer_ctx_size as f64 / 1024.0);
    println!("[DEBUG]   LastClaim: {} bytes ({:.2} KB)", last_claim_size, last_claim_size as f64 / 1024.0);
    println!("[DEBUG]   Input: {} bytes ({:.2} KB)", input_size, input_size as f64 / 1024.0);
    println!("[DEBUG]   Output: {} bytes ({:.2} KB)", output_size, output_size as f64 / 1024.0);
    println!("[DEBUG]   StepInfo: {} bytes ({:.2} KB)", step_info_size, step_info_size as f64 / 1024.0);
    let total_size = layer_ctx_size + last_claim_size + input_size + output_size + step_info_size;
    println!("[DEBUG]   Total: {} bytes ({:.2} KB)", total_size, total_size as f64 / 1024.0);
    println!("[DEBUG] =====================\n");
}

/// Print node dependency relationship information
pub fn print_node_dependency_info(
    node_id: u64,
    depends_on: &[u64],
    claims_count: usize,
) {
    println!("[DEBUG] Node Dependency: node_id={}", node_id);
    println!("[DEBUG]   Depends on: {:?}", depends_on);
    println!("[DEBUG]   Claims count: {}", claims_count);
    println!();
}

/// Print consistency check results
pub fn print_consistency_check(
    name: &str,
    checks: &[(&str, bool)],
) {
    println!("[DEBUG] Consistency Check: {}", name);
    let all_passed = checks.iter().all(|(_, passed)| *passed);
    for (check_name, passed) in checks {
        println!("[DEBUG]   {}: {}", check_name, if *passed { "✓" } else { "✗ FAILED" });
    }
    println!("[DEBUG]   Overall: {}", if all_passed { "✓ PASSED" } else { "✗ FAILED" });
    println!();
}

