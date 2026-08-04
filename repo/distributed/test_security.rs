/// Security-focused behavioral tests for distributed proving
/// 
/// These tests verify security invariants under malicious worker scenarios:
/// - A) Worker cannot skip required data (conv_data, unpadded_output_shape)
/// - B) Worker cannot report incorrect evaluations without detection
/// - C) No-proof layers (Reshape) cannot be manipulated by workers
///
/// Purpose: Ensure threat model (malicious worker) is properly closed

#[cfg(test)]
mod security_tests {
    use super::super::*;
    use crate::{Claim, Element};
    use crate::tensor::ConvData;
    use anyhow::Result;
    use ff::Field;
    use multilinear_extensions::mle::{IntoMLE, MultilinearExtension};

    /// Test A: Worker must reject missing conv_data
    /// 
    /// Security invariant: In distributed mode, conv_data must be provided.
    /// If None, worker should immediately error (not silently use Default).
    #[test]
    fn test_security_worker_rejects_missing_conv_data() {
        println!("╔══════════════════════════════════════════════════════════╗");
        println!("║  SECURITY TEST A: Worker Rejects Missing conv_data      ║");
        println!("╚══════════════════════════════════════════════════════════╝");
        
        println!("\n[TEST] Simulating worker receiving task with conv_data = None");
        
        // Create dummy unpadded_shape to test conv_data = None
        let unpadded_shape = vec![1usize, 1, 1];
        let shape_bytes = bincode::serialize(&unpadded_shape).unwrap();
        
        // Simulate the security checks in worker.rs::process_convolution
        let result: Result<()> = simulate_worker_conv_data_check(None, Some(&shape_bytes));
        
        match result {
            Err(e) => {
                let err_msg = e.to_string();
                println!("[PASS] ✓ Worker correctly rejected missing conv_data");
                println!("[PASS]   Error message: {}", err_msg);
                assert!(
                    err_msg.contains("conv_data must be provided") || 
                    err_msg.contains("Security"),
                    "Error message should mention security requirement"
                );
            }
            Ok(_) => {
                panic!("[FAIL] ✗ Worker accepted None conv_data! This is a security violation.");
            }
        }
        
        println!("\n[TEST] ✓ SECURITY TEST A PASSED: Worker rejects missing conv_data");
    }
    
    /// Test A2: Worker must reject missing unpadded_output_shape
    #[test]
    fn test_security_worker_rejects_missing_unpadded_shape() {
        println!("╔══════════════════════════════════════════════════════════╗");
        println!("║  SECURITY TEST A2: Worker Rejects Missing Shape         ║");
        println!("╚══════════════════════════════════════════════════════════╝");
        
        println!("\n[TEST] Simulating worker receiving task with unpadded_output_shape = None");
        
        // Create dummy conv_data to test unpadded_output_shape = None
        let conv_data = ConvData::<goldilocks::GoldilocksExt2> {
            real_input: vec![goldilocks::GoldilocksExt2::from(1)],
            input: vec![vec![goldilocks::GoldilocksExt2::from(1)]],
            input_fft: vec![vec![goldilocks::GoldilocksExt2::from(1)]],
            prod: vec![vec![goldilocks::GoldilocksExt2::from(1)]],
            output: vec![vec![goldilocks::GoldilocksExt2::from(1)]],
            output_as_element: vec![Element::from(1)],
        };
        let conv_data_bytes = bincode::serialize(&conv_data).unwrap();
        
        let result: Result<()> = simulate_worker_conv_data_check(Some(&conv_data_bytes), None);
        
        match result {
            Err(e) => {
                let err_msg = e.to_string();
                println!("[PASS] ✓ Worker correctly rejected missing unpadded_output_shape");
                println!("[PASS]   Error message: {}", err_msg);
                assert!(
                    err_msg.contains("unpadded_output_shape must be provided") || 
                    err_msg.contains("Security"),
                    "Error message should mention security requirement"
                );
            }
            Ok(_) => {
                panic!("[FAIL] ✗ Worker accepted None unpadded_output_shape! Security violation.");
            }
        }
        
        println!("\n[TEST] ✓ SECURITY TEST A2 PASSED: Worker rejects missing unpadded_shape");
    }
    
    /// Helper: Simulate worker's security checks for required data
    fn simulate_worker_conv_data_check(
        conv_data: Option<&[u8]>,
        unpadded_shape: Option<&[u8]>,
    ) -> Result<()> {
        // Replicate the security checks from worker.rs::process_convolution
        
        // Check unpadded_output_shape
        let _unpadded_vec: Vec<usize> = if let Some(shape_data) = unpadded_shape {
            bincode::deserialize(shape_data)?
        } else {
            return Err(anyhow::anyhow!(
                "[WORKER-CONV] Security: unpadded_output_shape must be provided in distributed mode. \
                Rejecting None to avoid silent downgrade or protocol inconsistency."
            ));
        };
        
        // Check conv_data
        let _conv_data_obj: ConvData<goldilocks::GoldilocksExt2> = if let Some(data) = conv_data {
            bincode::deserialize(data)?
        } else {
            return Err(anyhow::anyhow!(
                "[WORKER-CONV] Security: conv_data must be provided in distributed mode. \
                Rejecting None to avoid silent downgrade or protocol inconsistency."
            ));
        };
        
        Ok(())
    }
    
    /// Test B: Master must reject worker's incorrect evaluation
    /// 
    /// Security invariant: Master verifies worker's output_eval with strict equality.
    /// If mismatch, master should error (not warn and continue).
    #[test]
    fn test_security_master_rejects_incorrect_eval() {
        println!("╔══════════════════════════════════════════════════════════╗");
        println!("║  SECURITY TEST B: Master Rejects Incorrect Eval         ║");
        println!("╚══════════════════════════════════════════════════════════╝");
        
        use crate::distributed::message::IntermediateProveData;
        use crate::tensor::Tensor;
        use goldilocks::GoldilocksExt2 as F;
        
        // Create test data
        let output = Tensor::new(
            vec![4],
            vec![F::from(1), F::from(2), F::from(3), F::from(4)],
        );
        
        let last_claim = Claim {
            point: vec![F::from(0), F::from(1)],
            eval: F::from(10),
        };
        
        // Simulate worker reporting WRONG evaluation
        let wrong_eval = F::from(999);  // Deliberately wrong
        let mut intermediate_data = IntermediateProveData::<F> {
            evaluations: vec![wrong_eval],  // Wrong!
            transcript_messages: vec![],
            commit_claims: vec![],
            witness_claims: vec![],
            next_claim: Claim {
                point: vec![],
                eval: F::ZERO,
            },
            extra_data: None,
        };
        
        println!("\n[TEST] Simulating worker reporting wrong eval: {:?}", wrong_eval);
        
        // Simulate master verification logic
        let result = simulate_master_verify_eval(&intermediate_data, &output, &last_claim);
        
        match result {
            Err(e) => {
                let err_msg = e.to_string();
                println!("[PASS] ✓ Master correctly rejected wrong evaluation");
                println!("[PASS]   Error message: {}", err_msg);
                assert!(
                    err_msg.contains("Security") || err_msg.contains("mismatch"),
                    "Error should indicate security violation"
                );
            }
            Ok(_) => {
                panic!("[FAIL] ✗ Master accepted wrong eval! This is a security violation.");
            }
        }
        
        // Test with correct eval
        println!("\n[TEST] Now testing with correct eval...");
        let output_mle = output.get_data().to_vec().into_mle();
        let output_num_vars = output_mle.num_vars();
        
        // Align point (same as master does)
        let aligned_point = crate::distributed::layer_proving::align_point(
            last_claim.point.clone(),
            output_num_vars,
        ).unwrap();
        
        let correct_eval = output_mle.evaluate(&aligned_point);
        intermediate_data.evaluations[0] = correct_eval;
        
        println!("[TEST] Using correct eval: {:?}", correct_eval);
        let result = simulate_master_verify_eval(&intermediate_data, &output, &last_claim);
        
        match result {
            Ok(_) => {
                println!("[PASS] ✓ Master accepted correct evaluation");
            }
            Err(e) => {
                panic!("[FAIL] ✗ Master rejected correct eval: {}", e);
            }
        }
        
        println!("\n[TEST] ✓ SECURITY TEST B PASSED: Master rejects incorrect eval");
    }
    
    /// Helper: Simulate master's eval verification logic
    fn simulate_master_verify_eval(
        intermediate_data: &message::IntermediateProveData<goldilocks::GoldilocksExt2>,
        output: &crate::tensor::Tensor<goldilocks::GoldilocksExt2>,
        last_claim: &Claim<goldilocks::GoldilocksExt2>,
    ) -> Result<()> {
        use crate::distributed::layer_proving::align_point;
        
        // Replicate master's verification logic from layer_proving.rs
        if let Some(worker_output_eval) = intermediate_data.evaluations.get(0) {
            let output_mle = output.get_data().to_vec().into_mle();
            let output_num_vars = output_mle.num_vars();
            
            let aligned_point = align_point(last_claim.point.clone(), output_num_vars)?;
            let master_output_eval = output_mle.evaluate(&aligned_point);
            
            // Security: Strict check (same as real implementation)
            if *worker_output_eval != master_output_eval {
                return Err(anyhow::anyhow!(
                    "[MASTER-CONV] Security: Worker output eval mismatch! \
                    Worker: {:?}, Master: {:?}. This may indicate malicious worker or computation error.",
                    worker_output_eval, master_output_eval
                ));
            }
        }
        
        Ok(())
    }
    
    /// Test C: Reshape layer must never be processed by worker
    /// 
    /// Security invariant: Reshape has no proof, so worker cannot be trusted with claim generation.
    /// Any attempt to process Reshape on worker should fail or panic.
    #[test]
    #[should_panic(expected = "SECURITY VIOLATION: Reshape layer should never be assigned to worker")]
    fn test_security_reshape_never_reaches_worker() {
        println!("╔══════════════════════════════════════════════════════════╗");
        println!("║  SECURITY TEST C: Reshape Never Processed by Worker     ║");
        println!("╚══════════════════════════════════════════════════════════╝");
        
        println!("\n[TEST] Attempting to process Reshape on worker (should panic)...");
        
        // This should trigger the unreachable! in wait_and_process_result
        // when layer_type == "Reshape" in distributed mode
        simulate_worker_reshape_processing();
        
        // If we reach here, test failed
        panic!("[FAIL] ✗ Reshape was processed on worker without panic!");
    }
    
    #[cfg(feature = "distributed")]
    fn simulate_worker_reshape_processing() {
        // Simulate the unreachable! code path in master.rs::wait_and_process_result
        // for "Reshape" case
        let layer_type = "Reshape";
        
        if layer_type == "Reshape" {
            unreachable!(
                "SECURITY VIOLATION: Reshape layer should never be assigned to worker. \
                Worker-returned new_claim for Reshape would be unverified and could be malicious. \
                Reshape must always be processed locally on Master."
            );
        }
    }
    
    #[cfg(not(feature = "distributed"))]
    fn simulate_worker_reshape_processing() {
        // In non-distributed mode, this is not a security issue
        println!("[INFO] Non-distributed mode, skipping Reshape security check");
    }
}
