//! Input generation utilities for experiments
//! 
//! This module provides helper functions to generate inputs with correct dimensions,
//! ensuring external inputs are always unpadded (matching ONNX graph input shape).

use crate::quantization::ModelMetadata;
use crate::model::Model;
use crate::Element;
use anyhow::{Result, bail};

/// Compute the product of a shape (total number of elements)
pub fn shape_product(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Get the external input length (unpadded) from ModelMetadata
/// 
/// This returns the length that external callers should use when generating input vectors.
/// For MNIST-MLP, this should be 784 (28*28), NOT 1024 (padded).
/// 
/// # Arguments
/// * `md` - ModelMetadata containing the float model with original ONNX input shape
/// 
/// # Returns
/// The unpadded input length (e.g., 784 for MNIST)
/// 
/// # Errors
/// Returns error if metadata doesn't contain float model or input shape is invalid
pub fn external_input_len(md: &ModelMetadata) -> Result<usize> {
    // Get unpadded input shape from float model (if available)
    if let Some(ref float_model) = md.float_model {
        let unpadded_shape = float_model.unpadded_input_shape();
        if unpadded_shape.is_empty() {
            bail!("ModelMetadata.float_model has empty unpadded_input_shape");
        }
        return Ok(shape_product(&unpadded_shape));
    }
    
    // Fallback: if no float model, we can't determine external input length reliably
    bail!("ModelMetadata.float_model is None - cannot determine external input length. \
           Please use FloatOnnxLoader::with_keep_float(true) when loading the model.");
}

/// Get the padded input length from a quantized Model
/// 
/// This is the internal length after padding (e.g., 1024 for MNIST after Dense padding).
/// **DO NOT use this for generating external inputs** - use `external_input_len` instead.
/// 
/// This function is provided for debugging and validation purposes only.
pub fn padded_input_len(model: &Model<Element>) -> usize {
    shape_product(&model.input_shape())
}

/// Validate that an input vector has the correct external (unpadded) length
/// 
/// # Arguments
/// * `input` - The input vector to validate
/// * `md` - ModelMetadata to check against
/// 
/// # Returns
/// Ok(()) if length matches, Err with detailed message otherwise
pub fn validate_input_length(input: &[Element], md: &ModelMetadata) -> Result<()> {
    let expected_len = external_input_len(md)?;
    let actual_len = input.len();
    
    if actual_len != expected_len {
        bail!(
            "Input length mismatch: expected {} (unpadded external input), got {}. \
             Note: Do NOT use model.input_shape() which may be padded (e.g., 1024). \
             Use external_input_len(md) instead (e.g., 784 for MNIST).",
            expected_len,
            actual_len
        );
    }
    
    Ok(())
}

/// Generate a dummy float input vector with correct external (unpadded) length
/// 
/// This is a convenience function for experiments that need to generate test inputs.
/// 
/// # Arguments
/// * `md` - ModelMetadata to determine input length
/// * `fill_value` - Value to fill the vector with (default: 0.5)
/// 
/// # Returns
/// A Vec<f32> with length matching the external (unpadded) input shape
pub fn generate_dummy_input_f32(md: &ModelMetadata, fill_value: f32) -> Result<Vec<f32>> {
    let len = external_input_len(md)?;
    Ok(vec![fill_value; len])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FloatOnnxLoader, quantization::AbsoluteMax};
    
    #[test]
    fn test_shape_product() {
        assert_eq!(shape_product(&[28, 28]), 784);
        assert_eq!(shape_product(&[32, 32]), 1024);
        assert_eq!(shape_product(&[1, 28, 28]), 784);
        assert_eq!(shape_product(&[]), 1);
    }
    
    #[test]
    fn test_external_input_len_mnist() {
        // This test requires a real MNIST model file
        let model_path = "src/distributed/asset/models/mnist_mlp_S.onnx";
        if !std::path::Path::new(model_path).exists() {
            eprintln!("Skipping test: {} not found", model_path);
            return;
        }
        
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)  // CRITICAL: must keep float model
            .build()
            .expect("Failed to load MNIST model");
        
        // External input length should be 784 (28*28, unpadded)
        let external_len = external_input_len(&md).expect("Failed to get external_input_len");
        assert_eq!(external_len, 784, "MNIST external input should be 784 (28*28)");
        
        // Padded input length might be 1024 (next power of 2)
        let padded_len = padded_input_len(&model);
        println!("External (unpadded) length: {}", external_len);
        println!("Padded length: {}", padded_len);
        
        // Verify that padded >= external
        assert!(padded_len >= external_len, "Padded length should be >= external length");
    }
    
    #[test]
    fn test_validate_input_length() {
        let model_path = "src/distributed/asset/models/mnist_mlp_S.onnx";
        if !std::path::Path::new(model_path).exists() {
            eprintln!("Skipping test: {} not found", model_path);
            return;
        }
        
        let (_model, md) = FloatOnnxLoader::new(model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)
            .build()
            .expect("Failed to load MNIST model");
        
        // Correct length (784) should pass
        let correct_input = vec![0i128; 784];
        assert!(validate_input_length(&correct_input, &md).is_ok());
        
        // Wrong length (1024) should fail
        let wrong_input = vec![0i128; 1024];
        assert!(validate_input_length(&wrong_input, &md).is_err());
    }
    
    #[test]
    fn test_generate_dummy_input() {
        let model_path = "src/distributed/asset/models/mnist_mlp_S.onnx";
        if !std::path::Path::new(model_path).exists() {
            eprintln!("Skipping test: {} not found", model_path);
            return;
        }
        
        let (_model, md) = FloatOnnxLoader::new(model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)
            .build()
            .expect("Failed to load MNIST model");
        
        let input = generate_dummy_input_f32(&md, 0.5).expect("Failed to generate input");
        assert_eq!(input.len(), 784);
        assert!(input.iter().all(|&x| x == 0.5));
    }
}
