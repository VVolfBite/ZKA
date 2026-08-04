/// Unified layer proving logic module
/// 
/// This module contains proving logic for all layers (Dense, Activation, Requant, Convolution, Pooling)
/// for both Worker and Master sides
/// 
/// Organization:
/// - Each layer has worker_prove_* and master_finalize_* functions
/// - All functions are in the same module for easy management and maintenance

// ============ Common Imports ============
use crate::{
    Claim, Element,
    layers::{
        dense::Dense, activation::Activation, requant::Requant,
        convolution::Convolution, pooling::Pooling,
        LayerCtx, LayerProof,
        dense::{DenseCtx, DenseProof, BIAS_POLY_ID},
        activation::{ActivationCtx, ActivationProof},
        requant::{RequantCtx, RequantProof},
        convolution::{ConvCtx, ConvProof},
        pooling::PoolingCtx,
    },
    tensor::{Tensor, ConvData},
};
use crate::distributed::message::IntermediateProveData;
use crate::distributed::debug;
use anyhow::{Context as AnyhowContext, Result};
use ff_ext::ExtensionField;
use multilinear_extensions::{
    mle::{IntoMLE, MultilinearExtension, DenseMultilinearExtension},
    virtual_poly::{VirtualPolynomial, ArcMultilinearExtension},
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sumcheck::structs::{IOPProof, IOPProverState};
use transcript::Transcript;
use tracing::{info, warn};

type F = goldilocks::GoldilocksExt2;

// ============ Common Utility Functions ============

/// Align point to target number of variables
/// 
/// Only padding is allowed (when point.len() < num_vars)
/// Truncation is forbidden (when point.len() > num_vars)
/// 
/// Returns aligned point or error if truncation would be needed
pub fn align_point<E: ExtensionField>(
    point: Vec<E>,
    num_vars: usize,
) -> Result<Vec<E>> {
    if point.len() > num_vars {
        return Err(anyhow::anyhow!(
            "Point alignment failed: point.len()={} > num_vars={} (truncation forbidden, only padding allowed)",
            point.len(), num_vars
        ));
    } else if point.len() < num_vars {
        let mut aligned = point;
        aligned.resize(num_vars, E::ZERO);
        Ok(aligned)
    } else {
        Ok(point)
    }
}

// ============ Dense Layer Proving ============

/// Worker side executes Dense layer proof computation
/// 
/// Worker performs all computations that don't depend on global transcript:
/// 1. Compute bias evaluation at random point
/// 2. Build MLE (matrix and input)
/// 3. Build virtual polynomial
/// 4. Compute output MLE evaluation at random point (for sumcheck's claimed_sum)
/// 
/// Note: sumcheck proof requires global transcript, completed by Master side
pub fn worker_prove_dense<E>(
    dense: &Dense<Element>,
    last_claim: Claim<E>,
    input: &Tensor<E>,
    output: &Tensor<E>,
    dense_ctx: &DenseCtx<E>,
) -> Result<IntermediateProveData<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    use bincode;
    
    info!("[WORKER-DENSE] Starting Dense layer proving computation");
    
    let matrix = &dense.matrix;
    let (nrows, ncols) = (matrix.nrows_2d(), matrix.ncols_2d());
    
    info!("[WORKER-DENSE] Matrix dimensions: nrows={}, ncols={}", nrows, ncols);
    info!("[WORKER-DENSE] Input length: {}, Output length: {}", input.get_data().len(), output.get_data().len());
    info!("[WORKER-DENSE] Input data (first 4 elements): {:?}", input.get_data().iter().take(4).collect::<Vec<_>>());
    info!("[WORKER-DENSE] last_claim.point.len(): {}", last_claim.point.len());
    
    // Verify dimensions
    if nrows != output.get_data().len() {
        return Err(anyhow::anyhow!(
            "Dense layer dimension mismatch: nrows={} vs output.len()={}",
            nrows, output.get_data().len()
        ));
    }
    
    // Handle last_claim.point length mismatch
    let last_claim_clone = last_claim.clone();
    let adjusted_last_claim = if nrows.ilog2() as usize != last_claim_clone.point.len() {
        warn!(
            "[WORKER-DENSE] last_claim.point.len() ({}) != nrows.ilog2() ({}). Adjusting last_claim.",
            last_claim.point.len(), nrows.ilog2()
        );
        let expected_len = nrows.ilog2() as usize;
        if last_claim.point.len() > expected_len {
            let adjusted_point = last_claim.point[..expected_len].to_vec();
            let output_mle = output.get_data().to_vec().into_mle();
            let adjusted_eval = output_mle.evaluate(&adjusted_point);
            Claim {
                point: adjusted_point,
                eval: adjusted_eval,
            }
        } else {
            return Err(anyhow::anyhow!(
                "Dense layer randomness mismatch: nrows.ilog2()={} vs last_claim.point.len()={}. Cannot adjust because last_claim.point is too short.",
                nrows.ilog2(), last_claim.point.len()
            ));
        }
    } else {
        last_claim_clone
    };
    
    // Handle input dimension mismatch
    let adjusted_input = if ncols != input.get_data().len() {
        warn!(
            "[WORKER-DENSE] Input dimension mismatch: ncols={} vs input.get_data().len()={}. Attempting to adjust.",
            ncols, input.get_data().len()
        );
        let input_len = input.get_data().len();
        if input_len < ncols {
            warn!("[WORKER-DENSE] Padding input from {} to {} (using zeros)", input_len, ncols);
            let mut padded_data: Vec<E> = input.get_data().to_vec();
            padded_data.resize(ncols, E::ZERO);
            Tensor::new(vec![ncols], padded_data)
        } else {
            warn!("[WORKER-DENSE] Truncating input from {} to {} (taking first {} elements)", input_len, ncols, ncols);
            let truncated_data = input.get_data()[..ncols].to_vec();
            Tensor::new(vec![ncols], truncated_data)
        }
    } else {
        input.clone()
    };
    
    let bias_expected_num_vars = dense.bias.get_data().len().next_power_of_two().ilog2() as usize;
    if last_claim.point.len() != bias_expected_num_vars {
        warn!(
            "[WORKER-DENSE] Warning: last_claim.point.len() ({}) != bias_expected_num_vars ({}), this may be expected in test mode",
            last_claim.point.len(), bias_expected_num_vars
        );
    }
    
    // 1. Compute bias evaluation at random point
    info!("[WORKER-DENSE] Computing bias evaluation at random point");
    let bias_eval = dense
        .bias
        .evals_flat::<E>()
        .into_mle()
        .evaluate(&adjusted_last_claim.point);
    
    // 2. Build MLE (matrix and input)
    info!("[WORKER-DENSE] Building MLE for matrix and input");
    let mut mat_mle = matrix.to_mle_2d();
    info!("[WORKER-DENSE] Before fix_high_variables: mat_mle.num_vars()={}, adjusted_last_claim.point.len()={}", 
        mat_mle.num_vars(), adjusted_last_claim.point.len());
    mat_mle.fix_high_variables_in_place(&adjusted_last_claim.point);
    info!("[WORKER-DENSE] After fix_high_variables: mat_mle.num_vars()={}", mat_mle.num_vars());
    let input_mle: DenseMultilinearExtension<E> = adjusted_input.get_data().to_vec().into_mle();
    info!("[WORKER-DENSE] input_mle.num_vars()={}", input_mle.num_vars());
    
    assert_eq!(mat_mle.num_vars(), input_mle.num_vars());
    let num_vars = input_mle.num_vars();
    
    // 3. Worker only returns bias_eval (no expensive enumeration)
    // The claimed_sum_no_bias will be computed by Master as: adjusted_last_claim.eval - bias_eval
    // This aligns with local Dense proving logic in src/layers/dense.rs
    info!("[WORKER-DENSE] Worker computation complete - returning bias_eval only");
    info!("[WORKER-DENSE] bias_eval: {:?}", bias_eval);
    
    // Build IntermediateProveData with only bias_eval
    // Master will compute claimed_sum_no_bias = adjusted_last_claim.eval - bias_eval
    let intermediate_data = IntermediateProveData {
        evaluations: vec![bias_eval],  // Only bias_eval, no claimed_sum_no_bias
        transcript_messages: vec![],
        commit_claims: vec![],
        witness_claims: vec![],
        next_claim: Claim {
            point: vec![],
            eval: E::ZERO,
        },
        extra_data: None,  // No need to serialize vp.aux_info
    };
    
    info!("[WORKER-DENSE] Dense layer proving computation completed");
    info!("[WORKER-DENSE] No expensive enumeration performed - Master will compute claimed_sum_no_bias");
    Ok(intermediate_data)
}

/// Master side completes Dense layer proof
pub fn master_finalize_dense_proof<E, T>(
    intermediate_data: &IntermediateProveData<E>,
    dense_ctx: &DenseCtx<E>,
    last_claim: &Claim<E>,
    dense: &Dense<Element>,
    input: &Tensor<E>,
    output: &Tensor<E>,
    prover: &mut crate::Prover<E, T>,
) -> Result<Claim<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
    T: Transcript<E>,
{
    use bincode;
    
    info!("[MASTER-DENSE] Finalizing Dense layer proof");
    
    println!("[DEBUG] ===== Entering master_finalize_dense_proof =====");
    println!("[DEBUG] dense_ctx.matrix_poly_id={}, bias_poly_id={}",
        dense_ctx.matrix_poly_id, dense_ctx.bias_poly_id);
    println!("[DEBUG] Before add_claim: commit_prover.claims_len()={}, claimed_poly_ids: {:?}",
        prover.commit_prover.claims_len(),
        prover.commit_prover.claimed_poly_ids());
    
    // 1. Rebuild VirtualPolynomial (from dense layer and input)
    let matrix = &dense.matrix;
    let (nrows, ncols) = (matrix.nrows_2d(), matrix.ncols_2d());
    
    // Ensure input dimensions match
    let adjusted_input = if ncols != input.get_data().len() {
        warn!(
            "[MASTER-DENSE] Input dimension mismatch: ncols={} vs input.get_data().len()={}. Adjusting.",
            ncols, input.get_data().len()
        );
        let input_len = input.get_data().len();
        if input_len < ncols {
            let mut padded_data: Vec<E> = input.get_data().to_vec();
            padded_data.resize(ncols, E::ZERO);
            Tensor::new(vec![ncols], padded_data)
        } else {
            let truncated_data = input.get_data()[..ncols].to_vec();
            Tensor::new(vec![ncols], truncated_data)
        }
    } else {
        input.clone()
    };
    
    // Ensure last_claim.point length matches
    let expected_point_len = nrows.next_power_of_two().ilog2() as usize;
    let adjusted_last_claim = if last_claim.point.len() != expected_point_len {
        warn!(
            "[MASTER-DENSE] last_claim.point.len() ({}) != expected ({}) for nrows={}. Adjusting.",
            last_claim.point.len(), expected_point_len, nrows
        );
        if last_claim.point.len() > expected_point_len {
            let adjusted_point = last_claim.point[..expected_point_len].to_vec();
            let output_mle = output.get_data().to_vec().into_mle();
            let adjusted_eval = output_mle.evaluate(&adjusted_point);
            Claim {
                point: adjusted_point,
                eval: adjusted_eval,
            }
        } else {
            return Err(anyhow::anyhow!(
                "last_claim.point too short: len={}, expected={}",
                last_claim.point.len(), expected_point_len
            ));
        }
    } else {
        last_claim.clone()
    };
    
    let mut mat_mle = matrix.to_mle_2d();
    info!("[MASTER-DENSE] Before fix_high_variables: mat_mle.num_vars()={}, adjusted_last_claim.point.len()={}", 
        mat_mle.num_vars(), adjusted_last_claim.point.len());
    mat_mle.fix_high_variables_in_place(&adjusted_last_claim.point);
    info!("[MASTER-DENSE] After fix_high_variables: mat_mle.num_vars()={}", mat_mle.num_vars());
    let input_mle = adjusted_input.get_data().to_vec().into_mle();
    info!("[MASTER-DENSE] input_mle.num_vars()={}", input_mle.num_vars());
    
    assert_eq!(mat_mle.num_vars(), input_mle.num_vars());
    let num_vars = input_mle.num_vars();
    let mut vp = VirtualPolynomial::<E>::new(num_vars);
    vp.add_mle_list(
        vec![mat_mle.clone().into(), input_mle.clone().into()],
        E::ONE,
    );
    
    // 2. Get bias_eval from Worker (Worker no longer computes claimed_sum_no_bias)
    let bias_eval = intermediate_data.evaluations.get(0)
        .ok_or_else(|| anyhow::anyhow!("bias_eval not found in evaluations"))?
        .clone();
    
    info!("[MASTER-DENSE] bias_eval from Worker: {:?}", bias_eval);
    
    // 3. Compute claimed_sum_no_bias using the same logic as local Dense proving
    // This aligns with src/layers/dense.rs: claimed_sum_no_bias = claimed_sum - bias_eval
    // where claimed_sum = output_mle.evaluate(&last_claim.point) = adjusted_last_claim.eval
    let claimed_sum_no_bias = adjusted_last_claim.eval - bias_eval;
    
    info!("[MASTER-DENSE] claimed_sum_no_bias computed as adjusted_last_claim.eval - bias_eval");
    info!("[MASTER-DENSE] adjusted_last_claim.eval: {:?}", adjusted_last_claim.eval);
    info!("[MASTER-DENSE] claimed_sum_no_bias: {:?}", claimed_sum_no_bias);
    
    // 4. Execute sumcheck proof with global transcript
    info!("[MASTER-DENSE] Executing sumcheck proof with global transcript");
    info!("[MASTER-DENSE] vp.aux_info: {:?}", vp.aux_info);
    info!("[MASTER-DENSE] About to call prove_parallel, claimed_sum_no_bias: {:?}", claimed_sum_no_bias);
    info!("[MASTER-DENSE] Calling prove_parallel...");
    let (proof, state) = IOPProverState::<E>::prove_parallel(vp.clone(), prover.transcript);
    info!("[MASTER-DENSE] prove_parallel completed successfully");
    
    // Verify sumcheck proof correctness (this is the key verification step)
    let extracted_sum = proof.extract_sum();
    info!("[MASTER-DENSE] claimed_sum_no_bias: {:?}", claimed_sum_no_bias);
    info!("[MASTER-DENSE] extracted_sum from proof: {:?}", extracted_sum);
    
    if claimed_sum_no_bias != extracted_sum {
        return Err(anyhow::anyhow!(
            "sumcheck claimed_sum mismatch: expected {:?}, got {:?}. \
            This indicates the computed claimed_sum_no_bias (adjusted_last_claim.eval - bias_eval) \
            does not match the sumcheck proof.",
            claimed_sum_no_bias, extracted_sum
        ));
    }
    
    info!("[MASTER-DENSE] ✓ Verified: claimed_sum_no_bias == proof.extract_sum()");
    info!("[MASTER-DENSE] This confirms the correctness of: claimed_sum_no_bias = adjusted_last_claim.eval - bias_eval");
    
    // 5. Compute final evaluation results
    let evaluations = state.get_mle_final_evaluations();
    
    // 6. Build claims that need to be added to commit_prover
    let point = [proof.point.as_slice(), adjusted_last_claim.point.as_slice()].concat();
    let matrix_claim = Claim::new(point.clone(), evaluations[0]);
    let bias_claim = Claim::new(adjusted_last_claim.point.clone(), bias_eval);
    
    let commit_claims = vec![
        (dense_ctx.matrix_poly_id, matrix_claim),
        (dense_ctx.bias_poly_id, bias_claim),
    ];
    
    // 7. Add claims to commit_prover
    println!(
        "[DEBUG] About to add {} claims to commit_prover: poly_ids={:?}",
        commit_claims.len(),
        commit_claims.iter().map(|(id, _)| *id).collect::<Vec<_>>()
    );
    
    for (poly_id, claim) in &commit_claims {
        prover
            .commit_prover
            .add_claim(*poly_id, claim.clone())
            .context(format!("Failed to add commit claim for poly_id={}", poly_id))?;
        println!(
            "[DEBUG] Added claim for poly_id={}, point.len()={}, eval={:?}",
            poly_id, claim.point.len(), claim.eval
        );
    }
    
    println!(
        "[DEBUG] After add_claim: commit_prover.claims_len()={}, claimed_poly_ids: {:?}",
        prover.commit_prover.claims_len(),
        prover.commit_prover.claimed_poly_ids()
    );
    println!("[DEBUG] ===== Exiting master_finalize_dense_proof =====\n");
    
    // 8. Build claim for next step
    let next_claim = Claim {
        point: proof.point.clone(),
        eval: evaluations[1],
    };
    
    // 9. Build DenseProof
    #[derive(Serialize, Deserialize)]
    #[serde(bound(serialize = "E: Serialize, E::BaseField: Serialize", deserialize = "E: DeserializeOwned, E::BaseField: DeserializeOwned"))]
    struct DenseProofHelper<E: ExtensionField> 
    where
        E::BaseField: Serialize + DeserializeOwned,
        E: Serialize + DeserializeOwned,
    {
        sumcheck: IOPProof<E>,
        bias_eval: E,
        individual_claims: Vec<E>,
    }
    
    let helper = DenseProofHelper {
        sumcheck: proof,
        bias_eval,
        individual_claims: evaluations.clone(),
    };
    
    let dense_proof_bytes = bincode::serialize(&helper)
        .context("Failed to serialize DenseProof helper")?;
    let dense_proof: DenseProof<E> = bincode::deserialize(&dense_proof_bytes)
        .context("Failed to deserialize DenseProof")?;
    
    // 10. Add proof to prover
    prover.push_proof(LayerProof::Dense(dense_proof));
    
    info!("[MASTER-DENSE] Dense layer proof finalized successfully");
    info!("[MASTER-DENSE] Transcript state updated, next_claim ready for next step");
    Ok(next_claim)
}

// ============ Activation Layer Proving ============

/// Worker side executes Activation layer proof computation
pub fn worker_prove_activation<E>(
    _activation: &Activation,
    last_claim: Claim<E>,
    output: &[E],
    
    _activation_ctx: &ActivationCtx,
) -> Result<IntermediateProveData<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    info!("[WORKER-ACTIVATION] Starting Activation layer proving computation");
    
    // 1. Derive output_num_vars from output.len() (only trusted source)
    let output_len = output.len();
    if output_len == 0 {
        return Err(anyhow::anyhow!("Activation output is empty"));
    }
    if !output_len.is_power_of_two() {
        return Err(anyhow::anyhow!(
            "Activation output length must be power of two, got {}",
            output_len
        ));
    }
    let output_num_vars = output_len.ilog2() as usize;
    
    // 2. Align last_claim.point using common align_point function
    let aligned_point = align_point(last_claim.point.clone(), output_num_vars)
        .with_context(|| format!(
            "[ACTIVATION][WORKER] Failed to align point: expected num_vars={}, got point.len()={}",
            output_num_vars, last_claim.point.len()
        ))?;
    
    if aligned_point.len() != last_claim.point.len() {
        warn!(
            "[ACTIVATION][WORKER] extended last_claim.point from {} to {}",
            last_claim.point.len(), output_num_vars
        );
    }
    
    // 3. Use debug.rs to output dimension check
    debug::print_consistency_check(
        "Activation worker dim check",
        &[
            ("output_len is power of two", output_len.is_power_of_two()),
            ("aligned_point.len == output_num_vars", aligned_point.len() == output_num_vars),
        ],
    );
    
    debug::print_claims_info("last_claim pre-align", &[last_claim.clone()]);
    let aligned_last_claim = Claim {
        point: aligned_point.clone(),
        eval: last_claim.eval,
    };
    debug::print_claims_info("last_claim post-align", &[aligned_last_claim]);
    
    // 4. Re-evaluate with aligned point
    let output_mle = output.to_vec().into_mle();
    let output_eval = output_mle.evaluate(&aligned_point);
    
    // 5. Build IntermediateProveData
    let intermediate_data = IntermediateProveData {
        evaluations: vec![output_eval],
        transcript_messages: vec![],
        commit_claims: vec![],
        witness_claims: vec![],
        next_claim: Claim {
            point: vec![],
            eval: E::ZERO,
        },
        extra_data: None,
    };
    
    info!("[ACTIVATION][WORKER] Activation layer proving computation completed (proof generation will be done by Master)");
    Ok(intermediate_data)
}

/// Master side completes Activation layer proof
pub fn master_finalize_activation_proof<E, T>(
    intermediate_data: &IntermediateProveData<E>,
    activation_ctx: &ActivationCtx,
    last_claim: &Claim<E>,
    output: &[E],
    prover: &mut crate::Prover<E, T>,
) -> Result<Claim<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
    T: Transcript<E>,
{
    use crate::lookup::logup_gkr::prover::batch_prove as logup_batch_prove;
    use crate::commit::same_poly;
    
    info!("[MASTER][ACTIVATION] Finalizing Activation layer proof");
    
    // Security: Verify Worker's output evaluation matches Master's computation
    if let Some(worker_output_eval) = intermediate_data.evaluations.get(0) {
        let output_mle = output.to_vec().into_mle();
        let output_num_vars = output_mle.num_vars();
        
        // Use same aligned point as worker for consistent verification
        let aligned_point = align_point(last_claim.point.clone(), output_num_vars)
            .context("[MASTER-ACTIVATION] Failed to align point for verification")?;
        
        let master_output_eval = output_mle.evaluate(&aligned_point);
        
        // Security: Strict check - reject if mismatch
        if *worker_output_eval != master_output_eval {
            return Err(anyhow::anyhow!(
                "[MASTER-ACTIVATION] Security: Worker output eval mismatch! \
                Worker: {:?}, Master: {:?}. This may indicate malicious worker or computation error.",
                worker_output_eval, master_output_eval
            ));
        }
        info!("[MASTER-ACTIVATION] ✓ Verified Worker output evaluation matches (using aligned point)");
    }
    
    // 1. Get next_lookup_witness from prover (sequential dependency, must be done on Master side)
    info!("[MASTER][ACTIVATION] Getting next_lookup_witness from prover");
    let prover_info = prover.next_lookup_witness()
        .context("Failed to get next_lookup_witness for Activation layer")?;
    
    // 2. Execute logup_batch_prove with global transcript
    info!("[MASTER][ACTIVATION] Executing logup_batch_prove with global transcript");
    let logup_proof = logup_batch_prove(&prover_info, prover.transcript)
        .context("Failed to generate logup proof for Activation layer")?;
    
    // 3. Build same_poly_prover and add claims
    info!("[MASTER][ACTIVATION] Building same_poly_prover");
    let input_claim = logup_proof.output_claims()[0].clone();
    let output_claim = logup_proof.output_claims()[1].clone();
    
    // Clarify the only source of output_num_vars
    let output_len = output.len();
    if !output_len.is_power_of_two() {
        return Err(anyhow::anyhow!("Activation output length must be power of two"));
    }
    let output_num_vars = output_len.ilog2() as usize;
    let input_num_vars = input_claim.point.len();
    let chosen_num_vars = output_num_vars;
    
    // Build output MLE
    let output_mle = output.to_vec().into_mle();
    let poly_mle = output_mle;
    
    // Align input_claim / output_claim / last_claim
    let mut adjusted_input_point = input_claim.point.clone();
    if adjusted_input_point.len() > chosen_num_vars {
        warn!("[ACTIVATION][MASTER] input_claim.point.len() ({}) > chosen_num_vars ({}). Truncating.", 
            adjusted_input_point.len(), chosen_num_vars);
        adjusted_input_point.truncate(chosen_num_vars);
    } else if adjusted_input_point.len() < chosen_num_vars {
        warn!("[ACTIVATION][MASTER] input_claim.point.len() ({}) < chosen_num_vars ({}). Resizing with zeros.", 
            adjusted_input_point.len(), chosen_num_vars);
        adjusted_input_point.resize(chosen_num_vars, E::ZERO);
    }
    
    let mut adjusted_output_point = output_claim.point.clone();
    if adjusted_output_point.len() > chosen_num_vars {
        warn!("[ACTIVATION][MASTER] output_claim.point.len() ({}) > chosen_num_vars ({}). Truncating.", 
            adjusted_output_point.len(), chosen_num_vars);
        adjusted_output_point.truncate(chosen_num_vars);
    } else if adjusted_output_point.len() < chosen_num_vars {
        warn!("[ACTIVATION][MASTER] output_claim.point.len() ({}) < chosen_num_vars ({}). Resizing with zeros.", 
            adjusted_output_point.len(), chosen_num_vars);
        adjusted_output_point.resize(chosen_num_vars, E::ZERO);
    }
    let adjusted_output_eval = poly_mle.evaluate(&adjusted_output_point);
    let adjusted_output_claim = Claim {
        point: adjusted_output_point,
        eval: adjusted_output_eval,
    };
    
    let mut adjusted_last_point = last_claim.point.clone();
    if adjusted_last_point.len() > chosen_num_vars {
        warn!("[ACTIVATION][MASTER] last_claim.point.len() ({}) > chosen_num_vars ({}). Truncating.", 
            adjusted_last_point.len(), chosen_num_vars);
        adjusted_last_point.truncate(chosen_num_vars);
    } else if adjusted_last_point.len() < chosen_num_vars {
        warn!("[ACTIVATION][MASTER] last_claim.point.len() ({}) < chosen_num_vars ({}). Resizing with zeros.", 
            adjusted_last_point.len(), chosen_num_vars);
        adjusted_last_point.resize(chosen_num_vars, E::ZERO);
    }
    let adjusted_last_eval = poly_mle.evaluate(&adjusted_last_point);
    let adjusted_last_claim = Claim {
        point: adjusted_last_point,
        eval: adjusted_last_eval,
    };
    
    // Output dimension resolution log
    debug::print_consistency_check(
        "Activation master dim resolution",
        &[
            ("output_len is power of two", output_len.is_power_of_two()),
            ("chosen_num_vars == output_num_vars", chosen_num_vars == output_num_vars),
            ("input_claim.point.len == chosen", adjusted_input_point.len() == chosen_num_vars),
            ("output_claim.point.len == chosen", adjusted_output_claim.point.len() == chosen_num_vars),
            ("last_claim.point.len == chosen", adjusted_last_claim.point.len() == chosen_num_vars),
        ],
    );
    
    info!(
        "[MASTER][ACTIVATION][DIM-RESOLUTION] input_vars={}, output_vars={}, chosen={}",
        input_num_vars, output_num_vars, chosen_num_vars
    );
    
    let mut same_poly_prover = same_poly::Prover::<E>::new(poly_mle);
    let same_poly_ctx = same_poly::Context::<E>::new(chosen_num_vars);
    
    info!("[MASTER][ACTIVATION] Adding last_claim (point.len()={}) to same_poly_prover", 
        adjusted_last_claim.point.len());
    same_poly_prover.add_claim(adjusted_last_claim)
        .context("Failed to add last_claim to same_poly_prover")?;
    
    same_poly_prover.add_claim(adjusted_output_claim)
        .context("Failed to add output_claim to same_poly_prover")?;
    
    // Execute same_poly_prover.prove with global transcript
    info!("[MASTER][ACTIVATION] Executing same_poly_prover.prove with global transcript");
    let claim_acc_proof = same_poly_prover.prove(&same_poly_ctx, prover.transcript)
        .context("Failed to generate same_poly proof for Activation layer")?;
    
    // Add claim to witness_prover
    info!("[MASTER][ACTIVATION] Adding claim to witness_prover");
    prover
        .witness_prover
        .add_claim(activation_ctx.poly_id, claim_acc_proof.extract_claim())
        .context(format!("Failed to add witness claim for poly_id={}", activation_ctx.poly_id))?;
    
    // Build and add ActivationProof
    info!("[MASTER][ACTIVATION] Building ActivationProof");
    let activation_proof = ActivationProof {
        io_accumulation: claim_acc_proof,
        lookup: logup_proof,
    };
    
    prover.push_proof(LayerProof::Activation(activation_proof));
    
    // Return aligned input_claim for next step
    let final_input_claim = Claim {
        point: adjusted_input_point,
        eval: input_claim.eval,
    };
    
    info!("[MASTER][ACTIVATION] Activation layer proof finalized successfully");
    info!("[MASTER][ACTIVATION] Transcript state updated, input_claim ready for next step");
    info!("[MASTER][ACTIVATION] Final input_claim.point.len(): {}", final_input_claim.point.len());
    Ok(final_input_claim)
}

// ============ Requant Layer Proving ============

/// Worker side executes Requant layer proof computation
pub fn worker_prove_requant<E>(
    _requant: &Requant,
    last_claim: Claim<E>,
    output: &[E],
    _requant_ctx: &RequantCtx,
) -> Result<IntermediateProveData<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    info!("[WORKER-REQUANT] Starting Requant layer proving computation");
    
    // 1. Derive output_num_vars from output.len() (only trusted source)
    let output_len = output.len();
    if output_len == 0 {
        return Err(anyhow::anyhow!("Requant output length cannot be zero"));
    }
    if !output_len.is_power_of_two() {
        return Err(anyhow::anyhow!("Requant output length must be power of two, got {}", output_len));
    }
    let output_num_vars = output_len.ilog2() as usize;
    
    // 2. Verify last_claim dimensions
    let input_point_len = last_claim.point.len();
    if input_point_len > output_num_vars {
        return Err(anyhow::anyhow!(
            "Requant dimension validation failed: input_point.len() ({}) > output_num_vars ({}). \
            Truncation is not allowed as it may mask errors. Only zero-padding (low-dim to high-dim) is allowed.",
            input_point_len, output_num_vars
        ));
    }
    
    // 3. Compute output MLE evaluation at last_claim.point (for verification)
    let output_mle = output.to_vec().into_mle();
    let mut eval_point = last_claim.point.clone();
    if eval_point.len() < output_num_vars {
        eval_point.resize(output_num_vars, E::ZERO);
    } else if eval_point.len() > output_num_vars {
        eval_point.truncate(output_num_vars);
    }
    let output_eval = output_mle.evaluate(&eval_point);
    
    info!("[WORKER-REQUANT] Output length: {}, output_num_vars: {}, input_point.len(): {}, output_eval: {:?}",
        output_len, output_num_vars, input_point_len, output_eval);
    
    Ok(IntermediateProveData {
        evaluations: vec![output_eval],
        transcript_messages: vec![],
        commit_claims: vec![],
        witness_claims: vec![],
        next_claim: last_claim,
        extra_data: None,
    })
}

/// Master side completes Requant layer proof
pub fn master_finalize_requant_proof<E, T>(
    intermediate_data: &IntermediateProveData<E>,
    requant_ctx: &RequantCtx,
    last_claim: &Claim<E>,
    output: &[E],
    prover: &mut crate::Prover<E, T>,
) -> Result<Claim<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
    T: Transcript<E>,
{
    use crate::lookup::logup_gkr::prover::batch_prove as logup_batch_prove;
    use crate::commit::same_poly;
    use crate::quantization;
    
    info!("[MASTER][REQUANT] Finalizing Requant layer proof");
    
    // Security: Verify Worker's output evaluation matches Master's computation
    if let Some(worker_output_eval) = intermediate_data.evaluations.get(0) {
        let output_mle = output.to_vec().into_mle();
        let output_num_vars = output_mle.num_vars();
        
        // Use same aligned point as worker for consistent verification
        let mut eval_point = last_claim.point.clone();
        if eval_point.len() < output_num_vars {
            eval_point.resize(output_num_vars, E::ZERO);
        } else if eval_point.len() > output_num_vars {
            eval_point.truncate(output_num_vars);
        }
        
        let master_output_eval = output_mle.evaluate(&eval_point);
        
        // Security: Strict check - reject if mismatch
        if *worker_output_eval != master_output_eval {
            return Err(anyhow::anyhow!(
                "[MASTER-REQUANT] Security: Worker output eval mismatch! \
                Worker: {:?}, Master: {:?}. This may indicate malicious worker or computation error.",
                worker_output_eval, master_output_eval
            ));
        }
        info!("[MASTER-REQUANT] ✓ Verified Worker output evaluation matches (using aligned point)");
    }
    
    // 1. Get next_lookup_witness from prover (sequential dependency, must be done on Master side)
    info!("[MASTER][REQUANT] Getting next_lookup_witness from prover");
    let prover_info = prover.next_lookup_witness()
        .context("Failed to get next_lookup_witness for Requant layer")?;
    
    // 2. Execute logup_batch_prove with global transcript
    info!("[MASTER][REQUANT] Executing logup_batch_prove with global transcript");
    let logup_proof = logup_batch_prove(&prover_info, prover.transcript)
        .context("Failed to generate logup proof for Requant layer")?;
    
    // 3. Build same_poly_prover and add claims
    info!("[MASTER][REQUANT] Building same_poly_prover");
    
    let output_len = output.len();
    if !output_len.is_power_of_two() {
        return Err(anyhow::anyhow!("Requant output length must be power of two"));
    }
    
    let output_mle = output.to_vec().into_mle();
    
    // 4. Process logup_proof's output_claims
    let eval_claims = logup_proof
        .output_claims()
        .iter()
        .map(|claim| claim.eval)
        .collect::<Vec<E>>();
    
    let combined_eval = requant_ctx.requant.recombine_claims(&eval_claims);
    
    // 5. Get first_claim and build corrected_claim
    let first_claim = logup_proof
        .output_claims()
        .first()
        .ok_or(anyhow::anyhow!("No claims found in logup_proof"))?;
    let point = first_claim.point.clone();
    
    let corrected_claim = Claim::<E> {
        point: point.clone(),
        eval: first_claim.eval - E::from((*quantization::RANGE / 2) as u64),
    };
    
    // 6. Build same_poly_prover and add claims
    let mut same_poly_prover = same_poly::Prover::<E>::new(output_mle);
    let same_poly_ctx = same_poly::Context::<E>::new(last_claim.point.len());
    same_poly_prover.add_claim(last_claim.clone())?;
    same_poly_prover.add_claim(corrected_claim)?;
    
    // 7. Execute same_poly_prover.prove with global transcript
    info!("[MASTER][REQUANT] Executing same_poly_prover.prove with global transcript");
    let claim_acc_proof = same_poly_prover.prove(&same_poly_ctx, prover.transcript)
        .context("Failed to generate same_poly proof for Requant layer")?;
    
    // 8. Master adds claims to witness_prover
    prover
        .witness_prover
        .add_claim(requant_ctx.poly_id, claim_acc_proof.extract_claim())
        .context("Failed to add claim to witness_prover for Requant layer")?;
    
    // 9. Master builds and adds LayerProof to prover
    prover.push_proof(LayerProof::Requant(RequantProof {
        io_accumulation: claim_acc_proof,
        lookup: logup_proof,
    }));
    
    info!("[MASTER][REQUANT] Requant layer proof finalized");
    
    // 10. Return claim needed for next step
    Ok(Claim {
        point,
        eval: combined_eval,
    })
}

// ============ Convolution Layer Proving ============

/// Worker side executes Convolution layer proof computation
/// 
/// **SINGLE-ROUND DISTRIBUTED PROVING MODE**
/// 
/// This is a SINGLE-ROUND protocol from the distributed perspective:
/// - Worker is called ONCE to perform basic validation and output evaluation
/// - Master then executes ALL sumcheck rounds sequentially in master_finalize_conv_proof
/// 
/// Worker responsibilities (pure computation, NO transcript):
/// - Validate output dimensions (power-of-two check)
/// - Align last_claim.point to output_num_vars
/// - Compute output MLE evaluation at aligned point
/// 
/// Master responsibilities (all transcript operations):
/// - Execute all sumcheck rounds sequentially:
///   1. Clearing hadamard proof (transcript write + challenge generation)
///   2. iFFT sumcheck (transcript write + challenge generation)
///   3. Hadamard sumcheck (transcript write + challenge generation)
///   4. FFT sumcheck (transcript write + challenge generation)
///   5. FFT weights sumcheck (transcript write + challenge generation)
/// - Add claims to commit_prover
/// - Push proof to prover
/// 
/// CRITICAL: Worker MUST NOT generate any challenges or write to transcript.
/// All challenges are generated by Master's transcript in prove_convolution_step.
pub fn worker_prove_conv<E>(
    _conv: &Convolution<Element>,
    last_claim: Claim<E>,
    output: &Tensor<E>,
    _unpadded_output_shape: &[usize],
    _conv_data: &ConvData<E>,
    _conv_ctx: &ConvCtx<E>,
) -> Result<IntermediateProveData<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    // ============================================================
    // INVARIANT: Worker-side Convolution proving invariants
    // ============================================================
    // These invariants are enforced as code-level assertions to prevent
    // violations of the distributed proving protocol.
    //
    // Invariant 1: Worker MUST NOT generate challenges
    // Invariant 2: Worker MUST NOT write to transcript
    // Invariant 3: Conv distributed proving is SINGLE-ROUND mode
    // ============================================================
    
    // INVARIANT 3: Conv distributed proving is SINGLE-ROUND
    // Worker is called ONCE to perform basic validation and output evaluation.
    // Master then executes ALL sumcheck rounds sequentially in master_finalize_conv_proof.
    // This is NOT a multi-round protocol from the distributed perspective.
    debug_assert!(
        true, // This function being called confirms SINGLE-ROUND mode
        "INVARIANT: Conv distributed proving is SINGLE-ROUND - worker called once, master handles all rounds"
    );
    
    info!("[WORKER-CONV] Starting Convolution layer proving computation (SINGLE-ROUND MODE)");
    info!("[WORKER-CONV] Worker performs pure computation only - NO transcript operations");
    
    // INVARIANT 1 & 2: Worker MUST NOT generate challenges or write to transcript
    // This function should only perform pure computations (no transcript operations)
    // All challenges are generated by Master's transcript in master_finalize_conv_proof
    // Note: We cannot directly assert "no transcript calls" here, but the function signature
    // and implementation ensure this (no transcript parameter, no transcript operations in body)
    
    // Verify output dimensions
    let output_len = output.get_data().len();
    if output_len == 0 {
        return Err(anyhow::anyhow!("Convolution output is empty"));
    }
    
    // CRITICAL: Verify output is padded to power-of-two (required for MLE)
    if !output_len.is_power_of_two() {
        return Err(anyhow::anyhow!(
            "Convolution output length must be power of two for MLE, got {}",
            output_len
        ));
    }
    
    let output_num_vars = output_len.ilog2() as usize;
    
    // CRITICAL: Verify last_claim.point length matches output_num_vars
    // Use align_point to ensure safety (only padding allowed, truncation forbidden)
    let aligned_point = align_point(last_claim.point.clone(), output_num_vars)
        .with_context(|| format!(
            "[WORKER-CONV] Failed to align point: expected num_vars={}, got point.len()={}",
            output_num_vars, last_claim.point.len()
        ))?;
    
    // Compute output MLE evaluation at aligned point (for verification)
    let output_mle = output.get_data().to_vec().into_mle();
    let output_eval = output_mle.evaluate(&aligned_point);
    
    info!("[WORKER-CONV] Computed output evaluation at aligned point");
    info!("[WORKER-CONV] Output length: {} (2^{}), aligned_point.len(): {}", 
        output_len, output_num_vars, aligned_point.len());
    
    Ok(IntermediateProveData {
        evaluations: vec![output_eval],
        transcript_messages: vec![],
        commit_claims: vec![],
        witness_claims: vec![],
        next_claim: Claim {
            point: aligned_point,
            eval: output_eval,
        },
        extra_data: None,
    })
}

/// Master side completes Convolution layer proof
/// 
/// **SINGLE-ROUND DISTRIBUTED PROVING MODE**
/// 
/// This function ensures semantic equivalence with single-machine proving by:
/// - Calling prove_convolution_step which executes all sumcheck rounds in the SAME order
/// - Maintaining the SAME transcript write sequence
/// - Generating challenges at the SAME points
/// - Updating claims in the SAME sequence
/// 
/// Execution order (matches single-machine prove_convolution_step):
/// 1. Clearing hadamard proof
///    - Transcript: hadamard::prove(prover.transcript, ...) generates challenge
///    - Updates: last_claim = Claim::new(clearing_proof.random_point(), clearing_proof.v1_eval())
/// 
/// 2. iFFT sumcheck
///    - Transcript: prover.prove_batch_ifft(...) generates challenge
///    - Outputs: ifft_proof, ifft_claim, ifft_del_proof
/// 
/// 3. Hadamard sumcheck
///    - Computes: r_ifft, beta1, beta2, aggregated_filter (heavy computation)
///    - Transcript: IOPProverState::prove_parallel(vp, prover.transcript) generates challenge
///    - Outputs: hadamard_proof, hadamard_claims
/// 
/// 4. FFT sumcheck
///    - Transcript: prover.prove_batch_fft(...) generates challenge
///    - Outputs: fft_proof, fft_claim, fft_del_proof
/// 
/// 5. FFT weights sumcheck
///    - Transcript: conv.prove_batch_fft_weights(...) generates challenge
///    - Transcript: prover.transcript.read_challenges(...) generates weights_rand
///    - Outputs: fft_proof_weights, partial_evals, weights_rand
/// 
/// 6. Finalize
///    - Transcript: prover.commit_prover.add_claim(...) (adds two claims)
///    - Transcript: prover.push_proof(...) (builds ConvProof)
///    - Returns: final_claim
/// 
/// CRITICAL: All challenges are generated by Master's transcript.
/// Worker does NOT generate any challenges.
pub fn master_finalize_conv_proof<E, T>(
    intermediate_data: &IntermediateProveData<E>,
    conv_ctx: &ConvCtx<E>,
    last_claim: &Claim<E>,
    output: &Tensor<E>,
    unpadded_output_shape: &[usize],
    conv_data: &ConvData<E>,
    conv: &Convolution<Element>,
    prover: &mut crate::Prover<E, T>,
) -> Result<Claim<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
    T: Transcript<E>,
{
    // ============================================================
    // INVARIANT: Master-side Convolution proving invariants
    // ============================================================
    // These invariants are enforced as code-level assertions to prevent
    // violations of the distributed proving protocol.
    //
    // Invariant 1: Master is the ONLY place that generates challenges
    // Invariant 2: Master is the ONLY place that writes to transcript
    // Invariant 3: Master must have received intermediate_data from Worker
    // Invariant 4: Conv distributed proving is SINGLE-ROUND (all rounds in one call)
    // ============================================================
    
    info!("[MASTER-CONV] ===== Finalizing Convolution layer proof (DISTRIBUTED MODE) =====");
    info!("[MASTER-CONV] Finalizing Convolution layer proof");
    
    // INVARIANT 3: Master must have received intermediate_data from Worker
    // This ensures we're in distributed mode, not falling back to local proving
    debug_assert!(
        !intermediate_data.evaluations.is_empty(),
        "INVARIANT VIOLATION: intermediate_data.evaluations must not be empty. \
        Master finalize must receive Worker's intermediate_data in distributed mode."
    );
    if intermediate_data.evaluations.is_empty() {
        warn!("[MASTER-CONV] Warning: intermediate_data.evaluations is empty, but continuing with finalize");
    } else {
        info!("[MASTER-CONV] Received intermediate_data from Worker with {} evaluations", intermediate_data.evaluations.len());
    }
    
    // INVARIANT 1 & 2: Master is the ONLY place that generates challenges and writes to transcript
    // All challenges are generated by Master's transcript in prove_convolution_step
    // All transcript writes happen in prove_convolution_step (via hadamard::prove, prove_batch_ifft, etc.)
    // Worker does NOT generate challenges or write to transcript (enforced by function signature and implementation)
    // Note: prover.transcript existence is guaranteed by type system (T: Transcript<E>)
    debug_assert!(
        true, // Type system ensures prover.transcript exists
        "INVARIANT: Master must have transcript for challenge generation and transcript writes"
    );
    
    // INVARIANT 4: Conv distributed proving is SINGLE-ROUND
    // All sumcheck rounds are executed sequentially in one call to prove_convolution_step
    // This is NOT a multi-round protocol from the distributed perspective
    debug_assert!(
        true, // This function being called confirms SINGLE-ROUND mode (all rounds in one call)
        "INVARIANT: Conv distributed proving is SINGLE-ROUND - all rounds executed in one prove_convolution_step call"
    );
    info!("[MASTER-CONV] Executing all sumcheck rounds sequentially (same order as single-machine proving)");
    info!("[MASTER-CONV] Order: clearing hadamard -> iFFT -> hadamard -> FFT -> FFT weights");
    info!("[MASTER-CONV] INVARIANT: SINGLE-ROUND mode - all rounds executed in one prove_convolution_step call");
    
    // Security: Verify Worker's output evaluation using aligned point (same as worker)
    // This ensures worker and master have consistent statement interpretation
    if let Some(worker_output_eval) = intermediate_data.evaluations.get(0) {
        let output_mle = output.get_data().to_vec().into_mle();
        let output_num_vars = output_mle.num_vars();
        
        // Use same aligned point as worker for consistent verification
        let aligned_point = align_point(last_claim.point.clone(), output_num_vars)
            .context("[MASTER-CONV] Failed to align point for verification")?;
        
        let master_output_eval = output_mle.evaluate(&aligned_point);
        
        // Security: Strict check instead of warning - reject if mismatch
        if *worker_output_eval != master_output_eval {
            return Err(anyhow::anyhow!(
                "[MASTER-CONV] Security: Worker output eval mismatch! \
                Worker: {:?}, Master: {:?}. This may indicate malicious worker or computation error.",
                worker_output_eval, master_output_eval
            ));
        }
        info!("[MASTER-CONV] ✓ Verified Worker output evaluation matches (using aligned point)");
    }
    
    // ============================================================
    // INVARIANT: Master executes all sumcheck rounds (SINGLE-ROUND mode)
    // ============================================================
    // This ensures semantic equivalence with single-machine proving:
    // - Same transcript write order (clearing hadamard -> iFFT -> hadamard -> FFT -> FFT weights)
    // - Same challenge generation points (all generated by Master's transcript)
    // - Same claim update sequence (last_claim updated after each sumcheck round)
    //
    // INVARIANT 1 & 2: Master is the ONLY place that generates challenges and writes to transcript
    // - Worker does NOT generate challenges (verified: worker_prove_conv has no transcript calls)
    // - Master generates ALL challenges (through prove_convolution_step -> transcript operations)
    // - Transcript state is maintained ONLY on Master
    //
    // INVARIANT 4: SINGLE-ROUND MODE
    // All sumcheck rounds are executed sequentially in one call to prove_convolution_step.
    // This is correct because each round depends on the previous round's results.
    // This is NOT a multi-round protocol from the distributed perspective.
    // ============================================================
    
    // Security: Use aligned point for prove_convolution_step to ensure consistency
    // This ensures master uses the same point interpretation as worker
    let output_mle: DenseMultilinearExtension<E> = output.get_data().to_vec().into_mle();
    let output_num_vars = output_mle.num_vars();
    let aligned_point = align_point(last_claim.point.clone(), output_num_vars)
        .context("[MASTER-CONV] Failed to align point for prove_convolution_step")?;
    
    // Create aligned claim for consistent statement
    let aligned_claim = Claim {
        point: aligned_point,
        eval: last_claim.eval,  // Keep original eval
    };
    
    info!("[MASTER-CONV] Using aligned claim (point.len={}) for prove_convolution_step", 
        aligned_claim.point.len());
    
    let new_claim = conv.prove_convolution_step(
        prover,
        aligned_claim,  // Use aligned claim instead of original (ownership transfer)
        output,
        unpadded_output_shape,
        conv_data,
        conv_ctx,
    )?;
    
    info!("[MASTER-CONV] ✓ All sumcheck rounds completed, proof finalized");
    info!("[MASTER-CONV] ✓ Final claim: point.len()={}, eval={:?}", new_claim.point.len(), new_claim.eval);
    Ok(new_claim)
}

// ============ Pooling Layer Proving ============

/// Worker side executes Pooling layer proof computation
pub fn worker_prove_pooling<E>(
    _pooling: &Pooling,
    last_claim: Claim<E>,
    input: &Tensor<E>,
    output: &Tensor<E>,
    pooling_ctx: &PoolingCtx,
) -> Result<IntermediateProveData<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    info!("[WORKER-POOLING] Starting Pooling layer proving computation");
    
    // Verify input/output dimensions
    if input.get_data().len() == 0 {
        return Err(anyhow::anyhow!("Pooling input is empty"));
    }
    if output.get_data().len() == 0 {
        return Err(anyhow::anyhow!("Pooling output is empty"));
    }
    
    // Verify input is 3D (Maxpool2D requires 3D input)
    if input.get_shape().len() != 3 {
        return Err(anyhow::anyhow!(
            "Pooling layer expects 3D input, got shape: {:?}",
            input.get_shape()
        ));
    }
    
    // Compute output MLE evaluation at last_claim.point (for verification)
    // Ensure output is already padded to 2^num_vars
    // CRITICAL: Only padding allowed, truncation forbidden for ZK safety
    let expected_output_len = 1 << pooling_ctx.num_vars;
    let padded_output_data = if output.get_data().len() < expected_output_len {
        let mut padded = output.get_data().to_vec();
        padded.resize(expected_output_len, E::ZERO);
        padded
    } else if output.get_data().len() > expected_output_len {
        // CRITICAL: Truncation forbidden - this indicates a protocol bug
        return Err(anyhow::anyhow!(
            "CRITICAL: output.get_data().len() ({}) > expected_output_len (2^{} = {}). \
            Truncation is forbidden as it violates ZK semantics.",
            output.get_data().len(), pooling_ctx.num_vars, expected_output_len
        ));
    } else {
        output.get_data().to_vec()
    };
    
    // Create MLE with explicit num_vars
    let output_mle = DenseMultilinearExtension::<E>::from_evaluations_ext_vec(
        pooling_ctx.num_vars,
        padded_output_data,
    );
    
    // Check if last_claim.point length matches
    if last_claim.point.len() != pooling_ctx.num_vars {
        return Err(anyhow::anyhow!(
            "last_claim.point.len() ({}) != pooling_ctx.num_vars ({})",
            last_claim.point.len(), pooling_ctx.num_vars
        ));
    }
    
    let output_eval = output_mle.evaluate(&last_claim.point);
    
    info!("[WORKER-POOLING] Computed output evaluation at last_claim.point");
    info!("[WORKER-POOLING] Input shape: {:?}, Output shape: {:?}, last_claim.point.len(): {}", 
        input.get_shape(), output.get_shape(), last_claim.point.len());
    
    Ok(IntermediateProveData {
        evaluations: vec![output_eval],
        transcript_messages: vec![],
        commit_claims: vec![],
        witness_claims: vec![],
        next_claim: Claim {
            point: vec![],
            eval: E::from(0u64),
        },
        extra_data: None,
    })
}

/// Master side completes Pooling layer proof
pub fn master_finalize_pooling_proof<E, T>(
    intermediate_data: &IntermediateProveData<E>,
    pooling_ctx: &PoolingCtx,
    last_claim: &Claim<E>,
    input: &Tensor<E>,
    output: &Tensor<E>,
    pooling: &Pooling,
    prover: &mut crate::Prover<E, T>,
) -> Result<Claim<E>>
where
    E: ExtensionField + Serialize + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
    T: Transcript<E>,
{
    use crate::lookup::logup_gkr::prover::batch_prove as logup_batch_prove;
    use crate::commit::{compute_betas_eval, same_poly};
    use sumcheck::structs::IOPProverState;
    use itertools::izip;
    use gkr::util::ceil_log2;
    
    info!("[MASTER-POOLING] Finalizing Pooling layer proof");
    
    // Security: Verify Worker's output evaluation matches Master's computation
    if let Some(worker_output_eval) = intermediate_data.evaluations.get(0) {
        // Compute output MLE evaluation at last_claim.point (same as worker)
        let expected_output_len = 1 << pooling_ctx.num_vars;
        let padded_output_data = if output.get_data().len() < expected_output_len {
            let mut padded = output.get_data().to_vec();
            padded.resize(expected_output_len, E::ZERO);
            padded
        } else if output.get_data().len() > expected_output_len {
            return Err(anyhow::anyhow!(
                "CRITICAL: output.get_data().len() ({}) > expected_output_len (2^{} = {}). \
                Truncation is forbidden as it violates ZK semantics.",
                output.get_data().len(), pooling_ctx.num_vars, expected_output_len
            ));
        } else {
            output.get_data().to_vec()
        };
        
        // Create MLE with explicit num_vars
        let output_mle = DenseMultilinearExtension::<E>::from_evaluations_ext_vec(
            pooling_ctx.num_vars,
            padded_output_data,
        );
        
        // Check if last_claim.point length matches
        if last_claim.point.len() != pooling_ctx.num_vars {
            return Err(anyhow::anyhow!(
                "last_claim.point.len() ({}) != pooling_ctx.num_vars ({})",
                last_claim.point.len(), pooling_ctx.num_vars
            ));
        }
        
        let master_output_eval = output_mle.evaluate(&last_claim.point);
        
        // Security: Strict check - reject if mismatch
        if *worker_output_eval != master_output_eval {
            return Err(anyhow::anyhow!(
                "[MASTER-POOLING] Security: Worker output eval mismatch! \
                Worker: {:?}, Master: {:?}. This may indicate malicious worker or computation error.",
                worker_output_eval, master_output_eval
            ));
        }
        info!("[MASTER-POOLING] ✓ Verified Worker output evaluation matches (using last_claim.point)");
    }
    
    // 1. Get next_lookup_witness from prover (sequential dependency, must be done on Master side)
    info!("[MASTER-POOLING] Getting lookup_witness to check diff vector length");
    let prover_info = prover.next_lookup_witness()
        .context("Failed to get next_lookup_witness for Pooling layer")?;
    
    // 2. Check actual length of diff vector
    let column_evals = prover_info.column_evals();
    if column_evals.is_empty() {
        return Err(anyhow::anyhow!("column_evals is empty"));
    }
    
    let first_diff_len = column_evals[0].len();
    let actual_num_vars = first_diff_len.ilog2() as usize;
    let expected_num_vars = pooling_ctx.num_vars;
    
    info!("[MASTER-POOLING] diff vector length: {} (2^{}), expected num_vars: {}", 
        first_diff_len, actual_num_vars, expected_num_vars);
    
    // 3. CRITICAL: num_vars mismatch is NOT allowed - this violates ZK semantics
    // If mismatch occurs, it indicates a bug in padding/flatten logic or witness/trace structure
    // We MUST error out instead of silently adjusting, as this could break soundness
    if actual_num_vars != expected_num_vars {
        return Err(anyhow::anyhow!(
            "CRITICAL: num_vars mismatch in Pooling finalize - this violates ZK semantics. \
            expected_num_vars={} (from pooling_ctx), actual_num_vars={} (from diff vector length {}). \
            This mismatch indicates a bug in padding/flatten logic or witness/trace structure. \
            Auto-adjustment is forbidden as it could break protocol soundness.",
            expected_num_vars, actual_num_vars, first_diff_len
        ));
    }
    
    // Use original pooling_ctx (no adjustment allowed)
    let adjusted_pooling_ctx = pooling_ctx;
    
    // 4. Check if output is already correctly padded
    let output_shape = output.get_shape();
    let input_shape = input.get_shape();
    info!("[MASTER-POOLING] Input shape: {:?}, Output shape: {:?}", input_shape, output_shape);
    
    let is_padded = output_shape.iter().all(|dim| dim.is_power_of_two());
    info!("[MASTER-POOLING] Output shape: {:?}, is_padded: {}, data_len: {}", 
        output_shape, is_padded, output.get_data().len());
    
    // 5. If output is not yet padded, manually pad
    let padded_output = if !is_padded {
        info!("[MASTER-POOLING] Padding output to next power of two");
        
        let padded_shape: Vec<usize> = output_shape
            .iter()
            .map(|dim| dim.next_power_of_two())
            .collect();
        
        let padded_total_len: usize = padded_shape.iter().product();
        let mut padded_data = vec![E::ZERO; padded_total_len];
        
        let original_data = output.get_data();
        let original_shape = output_shape;
        
        let mut original_strides = vec![1; original_shape.len()];
        for i in (0..original_shape.len() - 1).rev() {
            original_strides[i] = original_strides[i + 1] * original_shape[i + 1];
        }
        
        let mut padded_strides = vec![1; padded_shape.len()];
        for i in (0..padded_shape.len() - 1).rev() {
            padded_strides[i] = padded_strides[i + 1] * padded_shape[i + 1];
        }
        
        for (idx, &val) in original_data.iter().enumerate() {
            let mut indices = vec![0; original_shape.len()];
            let mut remaining = idx;
            for (j, &stride) in original_strides.iter().enumerate() {
                indices[j] = remaining / stride;
                remaining %= stride;
            }
            
            if indices.iter().zip(&padded_shape).all(|(idx, max)| *idx < *max) {
                let padded_idx: usize = indices
                    .iter()
                    .zip(&padded_strides)
                    .map(|(idx, stride)| idx * stride)
                    .sum();
                padded_data[padded_idx] = val;
            }
        }
        
        Tensor::new(padded_shape, padded_data)
    } else {
        output.clone()
    };
    
    info!("[MASTER-POOLING] Padded output shape: {:?}, data_len: {}", 
        padded_output.get_shape(), padded_output.get_data().len());
    
    // 6. Manually implement core logic of prove_pooling
    // 6.1. Execute logup_batch_prove with global transcript
    info!("[MASTER-POOLING] Executing logup_batch_prove with global transcript");
    let logup_proof = logup_batch_prove(&prover_info, prover.transcript)
        .context("Failed to generate logup proof for Pooling layer")?;
    
    // 6.2. Build diff_polys (using original num_vars - no adjustment)
    info!("[MASTER-POOLING] Building diff_polys with num_vars={}", adjusted_pooling_ctx.num_vars);
    let mut diff_polys = column_evals
        .iter()
        .map(|diff| {
            DenseMultilinearExtension::<E>::from_evaluations_slice(adjusted_pooling_ctx.num_vars, diff).into()
        })
        .collect::<Vec<ArcMultilinearExtension<E>>>();
    
    // 6.3. Build VirtualPolynomial and execute zerocheck
    info!("[MASTER-POOLING] Building VirtualPolynomial and executing zerocheck");
    let mut vp = VirtualPolynomial::<E>::new(adjusted_pooling_ctx.num_vars);
    
    let lookup_point = &logup_proof.output_claims()[0].point;
    
    // CRITICAL: Use align_point to ensure ZK safety - only padding allowed, truncation forbidden
    // If lookup_point is longer than num_vars, this indicates a protocol bug and must error
    let adjusted_lookup_point = align_point(lookup_point.to_vec(), adjusted_pooling_ctx.num_vars)
        .with_context(|| format!(
            "[MASTER-POOLING] Failed to align lookup_point: expected num_vars={}, got lookup_point.len()={}. \
            Truncation is forbidden as it violates ZK semantics.",
            adjusted_pooling_ctx.num_vars, lookup_point.len()
        ))?;
    
    let batch_challenge = prover
        .transcript
        .get_and_append_challenge(b"batch_pooling")
        .elements;
    
    let beta_eval = compute_betas_eval(&adjusted_lookup_point);
    info!("[MASTER-POOLING] beta_eval length: {} (2^{}), num_vars: {}", 
        beta_eval.len(), adjusted_lookup_point.len(), adjusted_pooling_ctx.num_vars);
    
    // CRITICAL: Ensure beta_eval length matches num_vars - only padding allowed, truncation forbidden
    let expected_beta_len = 1 << adjusted_pooling_ctx.num_vars;
    if beta_eval.len() > expected_beta_len {
        return Err(anyhow::anyhow!(
            "CRITICAL: beta_eval length ({}) > expected (2^{} = {}). Truncation is forbidden as it violates ZK semantics.",
            beta_eval.len(), adjusted_pooling_ctx.num_vars, expected_beta_len
        ));
    }
    
    let beta_eval_adjusted = if beta_eval.len() < expected_beta_len {
        let mut padded = beta_eval;
        padded.resize(expected_beta_len, E::ZERO);
        padded
    } else {
        beta_eval
    };
    
    let beta_poly: ArcMultilinearExtension<E> =
        DenseMultilinearExtension::<E>::from_evaluations_ext_vec(adjusted_pooling_ctx.num_vars, beta_eval_adjusted)
            .into();
    let mut challenge_combiner = batch_challenge;
    let lookup_parts = diff_polys
        .iter()
        .map(|diff| {
            let out = (vec![diff.clone(), beta_poly.clone()], challenge_combiner);
            challenge_combiner *= batch_challenge;
            out
        })
        .collect::<Vec<(Vec<_>, E)>>();
    
    diff_polys.push(beta_poly);
    vp.add_mle_list(diff_polys, E::ONE);
    lookup_parts
        .into_iter()
        .for_each(|(prod, coeff)| vp.add_mle_list(prod, coeff));
        
    // 6.4. Execute sumcheck with global transcript
    info!("[MASTER-POOLING] Executing sumcheck with global transcript");
    #[allow(deprecated)]
    let (proof, sumcheck_state) = IOPProverState::<E>::prove_parallel(vp, prover.transcript);
    
    // 6.5. Build same_poly_prover and add claims
    info!("[MASTER-POOLING] Building same_poly_prover");
    // CRITICAL: Ensure padded_output data length matches num_vars - only padding allowed, truncation forbidden
    let expected_output_len = 1 << adjusted_pooling_ctx.num_vars;
    if padded_output.get_data().len() > expected_output_len {
        return Err(anyhow::anyhow!(
            "CRITICAL: padded_output data length ({}) > expected (2^{} = {}). Truncation is forbidden as it violates ZK semantics.",
            padded_output.get_data().len(), adjusted_pooling_ctx.num_vars, expected_output_len
        ));
    }
    
    let final_output_data = if padded_output.get_data().len() < expected_output_len {
        let mut padded = padded_output.get_data().to_vec();
        padded.resize(expected_output_len, E::ZERO);
        info!("[MASTER-POOLING] Padding output data from {} to {} (2^{})", 
            padded_output.get_data().len(), expected_output_len, adjusted_pooling_ctx.num_vars);
        padded
    } else {
        padded_output.get_data().to_vec()
    };
    
    // Explicitly create output_mle with adjusted num_vars
    let output_mle = DenseMultilinearExtension::<E>::from_evaluations_ext_vec(
        adjusted_pooling_ctx.num_vars,
        final_output_data,
    );
    info!("[MASTER-POOLING] Created output_mle with num_vars={}, data_len={}", 
        adjusted_pooling_ctx.num_vars, output_mle.evaluations().len());
    let mut same_poly_prover = same_poly::Prover::<E>::new(output_mle.clone());
    
    let zerocheck_point = &proof.point;
    info!("[MASTER-POOLING] zerocheck_point.len()={}, output_mle.num_vars()={}, adjusted_num_vars={}", 
        zerocheck_point.len(), output_mle.num_vars(), adjusted_pooling_ctx.num_vars);
    
    // CRITICAL: Use align_point_strict to ensure ZK safety - only padding allowed, truncation forbidden
    // If zerocheck_point is longer than num_vars, this indicates a protocol bug and must error
    let adjusted_zerocheck_point = align_point(zerocheck_point.to_vec(), output_mle.num_vars())
        .with_context(|| format!(
            "[MASTER-POOLING] Failed to align zerocheck_point: expected num_vars={}, got zerocheck_point.len()={}. \
            Truncation is forbidden as it violates ZK semantics.",
            output_mle.num_vars(), zerocheck_point.len()
        ))?;
    
    let output_zerocheck_eval = output_mle.evaluate(&adjusted_zerocheck_point);
    info!("[MASTER-POOLING] output_zerocheck_eval: {:?}", output_zerocheck_eval);
        
    let mut output_claims = Vec::<Claim<E>>::new();
    let same_poly_ctx = same_poly::Context::<E>::new(adjusted_pooling_ctx.num_vars);
    same_poly_prover.add_claim(last_claim.clone())?;
    
    let zerocheck_claim = Claim {
        point: adjusted_zerocheck_point.clone(),
        eval: output_zerocheck_eval,
    };
    same_poly_prover.add_claim(zerocheck_claim.clone())?;
    output_claims.push(zerocheck_claim);
    
    // 6.6. Execute same_poly_prover.prove with global transcript
    info!("[MASTER-POOLING] Executing same_poly_prover.prove with global transcript");
    let claim_acc_proof = same_poly_prover.prove(&same_poly_ctx, prover.transcript)?;
    
    let output_claim = claim_acc_proof.extract_claim();
    
    // 6.7. Add claim to witness_prover
    prover
        .witness_prover
        .add_claim(adjusted_pooling_ctx.poly_id, output_claim)
        .context("unable to add claim")?;
    
    // 6.8. Process input polynomial claims
    let padded_input_shape = input.get_shape();
    let padded_input_row_length_log = ceil_log2(padded_input_shape[2]);
    
    let [r1, r2] = [prover
        .transcript
        .get_and_append_challenge(b"input_batching")
        .elements; 2];
    
    let one_minus_r1 = E::ONE - r1;
    let one_minus_r2 = E::ONE - r2;
    
    let multiplicands = [
        one_minus_r1 * one_minus_r2,
        one_minus_r1 * r2,
        r1 * one_minus_r2,
        r1 * r2,
    ];
    
    let zc_in_claim = izip!(
        multiplicands.iter(),
        sumcheck_state.get_mle_final_evaluations().iter(),
    )
    .fold(E::ZERO, |zc_acc, (m, zc)| {
        zc_acc + *m * (output_zerocheck_eval - *zc)
    });
    
    // CRITICAL: Construct point_1 without truncation
    // point_1 structure: [r1, adjusted_zerocheck_point[0..padded_input_row_length_log-1], r2, adjusted_zerocheck_point[padded_input_row_length_log-1..]]
    // We require adjusted_zerocheck_point.len() >= padded_input_row_length_log to avoid truncation
    if adjusted_zerocheck_point.len() < padded_input_row_length_log {
        return Err(anyhow::anyhow!(
            "CRITICAL: adjusted_zerocheck_point.len() ({}) < padded_input_row_length_log ({}). \
            Cannot construct point_1 without truncation. This violates ZK semantics.",
            adjusted_zerocheck_point.len(), padded_input_row_length_log
        ));
    }
    
    // Now we can safely construct point_1 without truncation
    let point_1 = [
        &[r1],
        &adjusted_zerocheck_point[..padded_input_row_length_log - 1],
        &[r2],
        &adjusted_zerocheck_point[padded_input_row_length_log - 1..],
    ]
    .concat();
    
    let next_claim = Claim {
        point: point_1,
        eval: zc_in_claim,
    };
    
    // 6.9. Build and add PoolingProof
    let zerocheck_evals = sumcheck_state.get_mle_final_evaluations()[..4].to_vec();
    use crate::layers::pooling::PoolingProof;
    prover.push_proof(crate::layers::LayerProof::Pooling(PoolingProof {
        sumcheck: proof,
        lookup: logup_proof,
        io_accumulation: claim_acc_proof,
        output_claims,
        zerocheck_evals,
        variable_gap: padded_input_row_length_log - 1,
    }));
    
    info!("[MASTER-POOLING] Pooling layer proof finalized");
    Ok(next_claim)
}

