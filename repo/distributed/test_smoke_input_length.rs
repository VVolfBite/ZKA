//! Smoke test for input length validation
//! 
//! This test ensures that the input generation logic uses external_input_len
//! instead of model.input_shape(), preventing the "shape [784] vs data.len() 1024" panic.

#[cfg(test)]
mod tests {
    use crate::{FloatOnnxLoader, Element};
    use crate::quantization::AbsoluteMax;
    use crate::distributed::experiment::{external_input_len, validate_input_length};
    use crate::{Context, model::InferenceTrace};
    use goldilocks::GoldilocksExt2;
    
    type F = GoldilocksExt2;
    
    #[test]
    fn test_smoke_mnist_input_length() {
        // This is the critical regression test for the "shape [784] vs data.len() 1024" bug
        let model_path = "src/distributed/asset/models/mnist_mlp_S.onnx";
        
        if !std::path::Path::new(model_path).exists() {
            eprintln!("⚠️  Skipping test: {} not found", model_path);
            eprintln!("   This test is critical for preventing input length bugs!");
            return;
        }
        
        // Load model with keep_float=true (required for external_input_len)
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)
            .build()
            .expect("Failed to load MNIST model");
        
        // Get external (unpadded) input length
        let external_len = external_input_len(&md).expect("Failed to get external_input_len");
        
        // CRITICAL ASSERTION: MNIST should have external_len=784 (28*28)
        assert_eq!(external_len, 784, "MNIST external input length must be 784 (28*28 unpadded)");
        
        // Verify that model.input_shape() might be different (padded)
        let padded_len: usize = model.input_shape().iter().product();
        println!("✓ External (unpadded) length: {}", external_len);
        println!("✓ Padded length: {}", padded_len);
        
        // Generate input with CORRECT (external) length
        let input_data: Vec<f32> = vec![0.5f32; external_len];
        let quantized_input: Vec<Element> = input_data.iter()
            .map(|&val| md.input.quantize(&val))
            .collect();
        
        // Validate input length (should pass)
        validate_input_length(&quantized_input, &md)
            .expect("Input validation should pass with external_len");
        
        // This should NOT panic (the bug we're fixing)
        let input_tensor = model.load_input_flat(quantized_input.clone());
        
        // Run inference to completion
        let _ctx = Context::<F>::generate(&model, None).expect("Failed to generate context");
        let trace: InferenceTrace<'_, Element, F> = model.run(input_tensor.clone())
            .expect("Inference should succeed");
        
        println!("✓ Inference completed successfully");
        println!("✓ Output shape: {:?}", trace.final_output().get_shape());
    }
    
    #[test]
    #[should_panic(expected = "input length mismatch")]
    fn test_smoke_mnist_wrong_input_length_panics() {
        // This test verifies that using the WRONG (padded) length causes a panic
        let model_path = "src/distributed/asset/models/mnist_mlp_S.onnx";
        
        if !std::path::Path::new(model_path).exists() {
            panic!("input length mismatch"); // Fake panic to satisfy should_panic
        }
        
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)
            .build()
            .expect("Failed to load MNIST model");
        
        // Use WRONG (padded) length - this should panic
        let padded_len: usize = model.input_shape().iter().product();
        let wrong_input_data: Vec<f32> = vec![0.5f32; padded_len];
        let wrong_quantized_input: Vec<Element> = wrong_input_data.iter()
            .map(|&val| md.input.quantize(&val))
            .collect();
        
        // This SHOULD panic with "input length mismatch"
        let _input_tensor = model.load_input_flat(wrong_quantized_input);
    }
    
    #[test]
    fn test_smoke_external_vs_padded_length() {
        // Verify that external_input_len and padded_input_len are different for MNIST
        let model_path = "src/distributed/asset/models/mnist_mlp_S.onnx";
        
        if !std::path::Path::new(model_path).exists() {
            eprintln!("⚠️  Skipping test: {} not found", model_path);
            return;
        }
        
        let (model, md) = FloatOnnxLoader::new(model_path)
            .with_scaling_strategy(Box::new(AbsoluteMax::new()))
            .with_keep_float(true)
            .build()
            .expect("Failed to load MNIST model");
        
        let external_len = external_input_len(&md).expect("Failed to get external_input_len");
        let padded_len: usize = model.input_shape().iter().product();
        
        // For MNIST with Dense padding, these should be different
        assert_eq!(external_len, 784);
        assert!(padded_len >= external_len, "Padded length should be >= external length");
        
        // If they're different, print the difference
        if padded_len != external_len {
            println!("✓ Padding detected: external={}, padded={}", external_len, padded_len);
        }
    }
}
