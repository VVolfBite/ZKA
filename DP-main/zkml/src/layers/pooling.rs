use std::collections::HashMap;

use crate::{
    Claim, Element, Prover,
    commit::{compute_betas_eval, identity_eval, precommit::PolyID, same_poly},
    iop::{context::ShapeStep, verifier::Verifier},
    layers::{ContextAux, LayerProof},
    lookup::{
        context::{LookupWitnessGen, TableType},
        logup_gkr::{
            prover::batch_prove as logup_batch_prove, structs::LogUpProof,
            verifier::verify_logup_proof,
        },
    },
    padding::{PaddingMode, ShapeInfo, pooling},
    quantization::{Fieldizer, IntoElement},
    tensor::{Number, Tensor},
};
use anyhow::{Context, anyhow, ensure};
use ff_ext::ExtensionField;
use gkr::util::ceil_log2;
use itertools::{Itertools, izip};
use multilinear_extensions::{
    mle::{ArcDenseMultilinearExtension, DenseMultilinearExtension, IntoMLE, MultilinearExtension},
    virtual_poly::{ArcMultilinearExtension, VPAuxInfo, VirtualPolynomial},
};
use serde::de::DeserializeOwned;
use sumcheck::structs::{IOPProof, IOPVerifierState};
use tract_onnx::prelude::tract_linalg::frame::reduce::max;
use transcript::Transcript;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sumcheck::structs::IOPProverState;

use super::{
    LayerCtx,
    provable::{
        Evaluate, LayerOut, NodeId, Op, OpInfo, PadOp, ProvableOp, ProvableOpError, ProveInfo,
        StepData, VerifiableCtx,
    },
};

pub const MAXPOOL2D_KERNEL_SIZE: usize = 2;

#[derive(Clone, Debug, Serialize, Deserialize, Copy)]
pub enum Pooling {
    Maxpool2D(Maxpool2D),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoolingCtx {
    pub poolinfo: Maxpool2D,
    pub poly_id: PolyID,
    pub num_vars: usize,
}

/// Contains proof material related to one step of the inference
#[derive(Clone, Serialize, Deserialize)]
pub struct PoolingProof<E: ExtensionField>
where
    E::BaseField: Serialize + DeserializeOwned,
{
    /// the actual sumcheck proof proving that the product of correct terms is always zero
    pub(crate) sumcheck: IOPProof<E>,
    /// The lookup proof showing that the diff is always in the correct range
    pub(crate) lookup: LogUpProof<E>,
    /// proof for the accumulation of the claim from the zerocheck + claim from lookup for the same poly for both input and output
    pub(crate) io_accumulation: same_poly::Proof<E>,
    /// The claims that are accumulated for the output of this step
    pub(crate) output_claims: Vec<Claim<E>>,
    /// The output evaluations of the diff polys produced by the zerocheck
    pub(crate) zerocheck_evals: Vec<E>,
    /// This tells the verifier how far apart the variables get fixed on the input MLE
    pub(crate) variable_gap: usize,
}

impl OpInfo for Pooling {
    fn output_shapes(
        &self,
        input_shapes: &[Vec<usize>],
        _padding_mode: PaddingMode,
    ) -> Vec<Vec<usize>> {
        match self {
            Pooling::Maxpool2D(maxpool2_d) => input_shapes
                .into_iter()
                .map(|shape| maxpool2_d.output_shape(shape))
                .collect(),
        }
    }

    fn num_outputs(&self, num_inputs: usize) -> usize {
        num_inputs
    }

    fn describe(&self) -> String {
        match self {
            Pooling::Maxpool2D(maxpool2d) => format!(
                "MaxPool2D{{ kernel size: {}, stride: {} }}",
                maxpool2d.kernel_size, maxpool2d.stride
            ),
        }
    }

    fn is_provable(&self) -> bool {
        true
    }
}

impl<N: Number> Evaluate<N> for Pooling {
    fn evaluate<E: ExtensionField>(
        &self,
        inputs: &[&Tensor<N>],
        _unpadded_input_shapes: Vec<Vec<usize>>,
    ) -> Result<LayerOut<N, E>, super::provable::ProvableOpError> {
        if inputs.len() != 1 {
            return Err(super::provable::ProvableOpError::ParameterError(
                "Pooling layer expects one input".to_string(),
            ));
        }
        let input = inputs[0];
        let output = match self {
            Pooling::Maxpool2D(maxpool2d) => maxpool2d.op(input),
        };
        Ok(LayerOut::from_vec(vec![output]))
    }
}

impl<E> ProveInfo<E> for Pooling
where
    E: ExtensionField + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    fn step_info(&self, id: PolyID, mut aux: ContextAux) -> Result<(LayerCtx<E>, ContextAux), ProvableOpError> {
        let info = match self {
            Pooling::Maxpool2D(info) => {
                aux.tables.insert(TableType::Range);
                let num_vars = aux.last_output_shape.iter_mut().fold(Ok(None), |expected_num_vars, shape| {
                    // Pooling only affects the last two dimensions
                    let total_number_dims = shape.len();

                    shape.iter_mut()
                        .skip(total_number_dims - 2)
                        .for_each(|dim| *dim = (*dim - info.kernel_size) / info.stride + 1);
                    
                    let num_vars = shape.iter()
                        .map(|dim| ceil_log2(*dim))
                        .sum::<usize>();
                    if let Some(vars) = expected_num_vars? {
                        ensure!(vars == num_vars, 
                        "All input shapes for convolution must have the same number of variables");
                    }
                    Ok(Some(num_vars))                    
                })?.expect("No input shape found for convolution layer?");
                
                LayerCtx::Pooling(PoolingCtx {
                    poolinfo: *info,
                    poly_id: id,
                    num_vars,
                })
            }
        };
        Ok((info, aux))
    }
}

impl PadOp for Pooling {
    fn pad_node(self, si: &mut ShapeInfo) -> Result<Self, ProvableOpError>
    where
        Self: Sized,
    {
        pooling(self, si).map_err(|e| ProvableOpError::GenericError(e))
    }
}

impl<E> ProvableOp<E> for Pooling
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    type Ctx = PoolingCtx;

    fn prove<T: Transcript<E>>(
        &self,
        id: NodeId,
        ctx: &Self::Ctx,
        last_claims: Vec<Claim<E>>,
        step_data: &super::provable::StepData<E, E>,
        prover: &mut Prover<E, T>,
    ) -> Result<Vec<Claim<E>>, super::provable::ProvableOpError> {
        Ok(vec![self.prove_pooling(
            prover,
            last_claims[0].clone(),
            &step_data.inputs[0],
            &step_data.outputs.outputs()[0],
            ctx,
            id,
        )?])
    }

    fn gen_lookup_witness(
        &self,
        id: NodeId,
        gen: &mut LookupWitnessGen<E>,
        step_data: &StepData<Element, E>,
    ) -> Result<(), ProvableOpError> {
        if step_data.inputs.len() != 1 {
            return Err(ProvableOpError::ParameterError(
                "Requant layer expects exactly one input tensor".to_string(),
            ));
        }

        if step_data.outputs.outputs().len() != 1 {
            return Err(ProvableOpError::ParameterError(
                "Requant layer expects exactly one output tensor".to_string(),
            ));
        }

        gen.tables.insert(TableType::Range);
        let table_lookup_map = gen
            .lookups
            .entry(TableType::Range)
            .or_insert_with(|| HashMap::default());

        let (merged_lookups, column_evals) = self.lookup_witness::<E>(&step_data.inputs[0]);

        merged_lookups
            .into_iter()
            .for_each(|val| *table_lookup_map.entry(val).or_insert(0u64) += 1);

        gen.polys_with_id.push((
            id as PolyID,
            step_data.outputs.outputs()[0]
                .get_data()
                .iter()
                .map(Fieldizer::<E>::to_field)
                .collect(),
        ));
        gen.lookups_no_challenges
            .push((column_evals, 1, TableType::Range));

        Ok(())
    }
}

impl<E, N> Op<E, N> for Pooling
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
    N: Number,
{
}

impl<E> VerifiableCtx<E> for PoolingCtx
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    type Proof = PoolingProof<E>;

    fn verify<T: Transcript<E>>(
        &self,
        proof: &Self::Proof,
        last_claims: &[Claim<E>],
        verifier: &mut Verifier<E, T>,
        _shape_step: &ShapeStep,
    ) -> Result<Vec<Claim<E>>, ProvableOpError> {
        let (constant_challenge, column_separation_challenge) = verifier
            .challenge_storage
            .as_ref()
            .unwrap()
            .get_challenges_by_name(&TableType::Range.name())
            .ok_or(anyhow!(
                "Couldn't get challenges for LookupType: {}",
                TableType::Range.name()
            ))?;
        Ok(vec![self.verify_pooling(
            verifier,
            last_claims[0].clone(),
            proof,
            constant_challenge,
            column_separation_challenge,
        )?])
    }

    fn output_shapes(
        &self,
        input_shapes: &[Vec<usize>],
        padding_mode: PaddingMode,
    ) -> Vec<Vec<usize>> {
        input_shapes
            .into_iter()
            .map(|shape| self.poolinfo.output_shape(&shape))
            .collect()
    }
}

impl Pooling {
    pub fn op<T: Number>(&self, input: &Tensor<T>) -> Tensor<T> {
        match self {
            Pooling::Maxpool2D(maxpool2d) => maxpool2d.op(input),
        }
    }

    pub fn lookup_witness<E: ExtensionField>(
        &self,
        input: &Tensor<Element>,
    ) -> (Vec<Element>, Vec<Vec<E::BaseField>>) {
        match self {
            Pooling::Maxpool2D(maxpool2d) => {
                let field_vecs = maxpool2d.compute_polys::<E>(input);

                let merged_lookups = field_vecs
                    .iter()
                    .flat_map(|vector| {
                        vector
                            .iter()
                            .map(|&a| E::from(a).into_element())
                            .collect::<Vec<Element>>()
                    })
                    .collect::<Vec<Element>>();

                (merged_lookups, field_vecs)
            }
        }
    }
    #[timed::timed_instrument(level = "debug")]
    pub fn prove_pooling<E: ExtensionField, T: Transcript<E>>(
        &self,
        prover: &mut Prover<E, T>,
        // last random claim made
        last_claim: Claim<E>,
        // input to the dense layer
        input: &Tensor<E>,
        // output of dense layer evaluation
        output: &Tensor<E>,
        info: &PoolingCtx,
        id: NodeId,
    ) -> anyhow::Result<Claim<E>>
    where
        E::BaseField: Serialize + DeserializeOwned,
        E: Serialize + DeserializeOwned,
    {
        assert_eq!(input.get_shape().len(), 3, "Maxpool needs 3D inputs.");
        // Create the range check proof for the diff
        let prover_info = prover.next_lookup_witness()?;

        let logup_proof = logup_batch_prove(&prover_info, prover.transcript)?;

        // These are the polys that get passed to the zero check make sure their product is zero at every evaluation point
        let mut diff_polys = prover_info
            .column_evals()
            .iter()
            .map(|diff| {
                DenseMultilinearExtension::<E>::from_evaluations_slice(info.num_vars, diff).into()
            })
            .collect::<Vec<ArcMultilinearExtension<E>>>();

        // Run the Zerocheck that checks enforces that output does contain the maximum value for the kernel
        let mut vp = VirtualPolynomial::<E>::new(info.num_vars);

        // We reuse the logup point here for the zerocheck challenge
        let lookup_point = &logup_proof.output_claims()[0].point;

        // Comput the identity poly
        let batch_challenge = prover
            .transcript
            .get_and_append_challenge(b"batch_pooling")
            .elements;

        let beta_eval = compute_betas_eval(&lookup_point);
        let beta_poly: ArcDenseMultilinearExtension<E> =
            DenseMultilinearExtension::<E>::from_evaluations_ext_vec(info.num_vars, beta_eval)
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

        #[allow(deprecated)]
        let (proof, sumcheck_state) = IOPProverState::<E>::prove_parallel(vp, prover.transcript);

        // We need to prove that the output of this step is the input to following activation function
        let output_mle = output.get_data().to_vec().into_mle();
        let mut same_poly_prover = same_poly::Prover::<E>::new(output_mle.clone());

        let zerocheck_point = &proof.point;
        let output_zerocheck_eval = output_mle.evaluate(zerocheck_point);

        // Accumulate claims about the output polynomial in each of the protocols we ran together with the final claim from the previous proof.
        let mut output_claims = Vec::<Claim<E>>::new();
        let same_poly_ctx = same_poly::Context::<E>::new(last_claim.point.len());
        same_poly_prover.add_claim(last_claim.clone())?;

        let zerocheck_claim = Claim {
            point: zerocheck_point.clone(),
            eval: output_zerocheck_eval,
        };
        same_poly_prover.add_claim(zerocheck_claim.clone())?;
        output_claims.push(zerocheck_claim);

        // This is the proof for the output poly
        let claim_acc_proof = same_poly_prover.prove(&same_poly_ctx, prover.transcript)?;

        let output_claim = claim_acc_proof.extract_claim();

        prover
            .witness_prover
            .add_claim(info.poly_id, output_claim)
            .context("unable to add claim")?;
        // Now we must do the samething accumulating evals for the input poly as we fix variables on the input poly.
        // The point length is 2 longer because for now we only support MaxPool2D.

        let padded_input_shape = input.get_shape();
        let padded_input_row_length_log = ceil_log2(padded_input_shape[2]);
        // We can batch all of the claims for the input poly with 00, 10, 01, 11 fixed into one with random challenges
        let [r1, r2] = [prover
            .transcript
            .get_and_append_challenge(b"input_batching")
            .elements; 2];

        let one_minus_r1 = E::ONE - r1;
        let one_minus_r2 = E::ONE - r2;
        // To the input claims we add evaluations at both the zerocheck point and lookup point
        // in the order 00, 01, 10, 11. These will be used in conjunction with r1 and r2 by the verifier to link the claims output by the sumcheck and lookup GKR
        // proofs with the claims fed to the same poly verifier.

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

        let point_1 = [
            &[r1],
            &zerocheck_point[..padded_input_row_length_log - 1],
            &[r2],
            &zerocheck_point[padded_input_row_length_log - 1..],
        ]
        .concat();

        let next_claim = Claim {
            point: point_1,
            eval: zc_in_claim,
        };

        // We don't need the last eval of the the sumcheck state as it is the beta poly

        let zerocheck_evals = sumcheck_state.get_mle_final_evaluations()[..4].to_vec();
        // Push the step proof to the list
        prover.push_proof(
            id,
            LayerProof::Pooling(PoolingProof {
                sumcheck: proof,
                lookup: logup_proof,
                io_accumulation: claim_acc_proof,
                output_claims,
                zerocheck_evals,
                variable_gap: padded_input_row_length_log - 1,
            }),
        );
        Ok(next_claim)
    }
}

impl PoolingCtx {
    pub fn output_shape(&self, input_shape: &[usize]) -> Vec<usize> {
        maxpool2d_shape(input_shape)
    }
    pub(crate) fn verify_pooling<E: ExtensionField, T: Transcript<E>>(
        &self,
        verifier: &mut Verifier<E, T>,
        last_claim: Claim<E>,
        proof: &PoolingProof<E>,
        constant_challenge: E,
        column_separation_challenge: E,
    ) -> anyhow::Result<Claim<E>>
    where
        E::BaseField: Serialize + DeserializeOwned,
        E: Serialize + DeserializeOwned,
    {
        // 1. Verify the lookup proof
        let verifier_claims = verify_logup_proof(
            &proof.lookup,
            4,
            constant_challenge,
            column_separation_challenge,
            verifier.transcript,
        )?;

        // 2. Verify the sumcheck proof
        let poly_aux = VPAuxInfo::<E>::from_mle_list_dimensions(&[vec![self.num_vars; 5]]);
        let batching_challenge = verifier
            .transcript
            .get_and_append_challenge(b"batch_pooling")
            .elements;
        let initial_value = verifier_claims
            .claims()
            .iter()
            .fold((E::ZERO, batching_challenge), |(acc, comb), claim| {
                (acc + claim.eval * comb, comb * batching_challenge)
            })
            .0;
        let subclaim = IOPVerifierState::<E>::verify(
            initial_value,
            &proof.sumcheck,
            &poly_aux,
            verifier.transcript,
        );

        // Run the same poly verifier for the output claims
        let sp_ctx = same_poly::Context::<E>::new(self.num_vars);
        let mut sp_verifier = same_poly::Verifier::<E>::new(&sp_ctx);

        sp_verifier.add_claim(last_claim)?;

        let output_claims = &proof.output_claims;
        output_claims
            .iter()
            .try_for_each(|claim| sp_verifier.add_claim(claim.clone()))?;

        let output_proof = &proof.io_accumulation;

        let commit_claim = sp_verifier.verify(output_proof, verifier.transcript)?;

        // Add the result of the same poly verifier to the commitment verifier.
        verifier
            .witness_verifier
            .add_claim(self.poly_id, commit_claim)?;

        // Challenegs used to batch input poly claims together and link them with zerocheck and lookup verification output
        let [r1, r2] = [verifier
            .transcript
            .get_and_append_challenge(b"input_batching")
            .elements; 2];
        let one_minus_r1 = E::ONE - r1;
        let one_minus_r2 = E::ONE - r2;

        let eval_multiplicands = [
            one_minus_r1 * one_minus_r2,
            one_minus_r1 * r2,
            r1 * one_minus_r2,
            r1 * r2,
        ];
        let zc_point = subclaim
            .point
            .iter()
            .map(|chal| chal.elements)
            .collect::<Vec<E>>();
        let zerocheck_point = [
            &[r1],
            &zc_point[..proof.variable_gap],
            &[r2],
            &zc_point[proof.variable_gap..],
        ]
        .concat();

        let zerocheck_input_eval = izip!(proof.zerocheck_evals.iter(), eval_multiplicands.iter())
            .fold(E::ZERO, |zerocheck_acc, (&ze, &me)| {
                zerocheck_acc + (output_claims[0].eval - ze) * me
            });

        let out_claim = Claim {
            point: zerocheck_point,
            eval: zerocheck_input_eval,
        };

        // Now we check consistency between the lookup/sumcheck proof claims and the claims passed to the same poly verifiers.
        let beta_eval = identity_eval(&output_claims[0].point, &verifier_claims.claims()[0].point);

        let computed_zerocheck_claim = proof
            .zerocheck_evals
            .iter()
            .chain(std::iter::once(&beta_eval))
            .product::<E>()
            + proof
                .zerocheck_evals
                .iter()
                .fold((E::ZERO, batching_challenge), |(acc, comb), v| {
                    (acc + *v * beta_eval * comb, comb * batching_challenge)
                })
                .0;

        ensure!(
            computed_zerocheck_claim == subclaim.expected_evaluation,
            "Computed zerocheck claim did not line up with output of sumcheck verification"
        );

        Ok(out_claim)
    }
}

/// Information about a maxpool2d step
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, Copy, PartialOrd, Ord, Hash)]
pub struct Maxpool2D {
    pub kernel_size: usize,
    pub stride: usize,
}

impl Default for Maxpool2D {
    fn default() -> Self {
        Maxpool2D {
            kernel_size: MAXPOOL2D_KERNEL_SIZE,
            stride: MAXPOOL2D_KERNEL_SIZE,
        }
    }
}

impl Maxpool2D {
    pub fn op<T: Number>(&self, input: &Tensor<T>) -> Tensor<T> {
        assert!(
            self.kernel_size == MAXPOOL2D_KERNEL_SIZE,
            "Maxpool2D works only for kernel size {}",
            MAXPOOL2D_KERNEL_SIZE
        );
        assert!(
            self.stride == MAXPOOL2D_KERNEL_SIZE,
            "Maxpool2D works only for stride size {}",
            MAXPOOL2D_KERNEL_SIZE
        );
        input.maxpool2d(self.kernel_size, self.stride)
    }

    pub fn output_shape(&self, input_shape: &[usize]) -> Vec<usize> {
        maxpool2d_shape(input_shape)
    }

    /// Computes MLE evaluations related to proving Maxpool function.
    /// The outputs of this function are the four polynomials corresponding to the input to the Maxpool, each with two variables fixed
    /// so that PROD (Output - poly_i) == 0 at every evaluation point.
    pub fn compute_polys<E: ExtensionField>(
        &self,
        input: &Tensor<Element>,
    ) -> Vec<Vec<E::BaseField>> {
        let padded_input = input.pad_next_power_of_two();

        let padded_output = self.op(&input).pad_next_power_of_two();
        let padded_input_shape = padded_input.get_shape();

        let new_fixed = (0..padded_input_shape[2] << 1)
            .into_par_iter()
            .map(|i| {
                padded_input
                    .get_data()
                    .iter()
                    .skip(i)
                    .step_by(padded_input_shape[2] << 1)
                    .copied()
                    .collect::<Vec<Element>>()
            })
            .collect::<Vec<Vec<Element>>>();

        let new_even = new_fixed
            .iter()
            .step_by(2)
            .cloned()
            .collect::<Vec<Vec<Element>>>();

        let new_odd = new_fixed
            .iter()
            .skip(1)
            .step_by(2)
            .cloned()
            .collect::<Vec<Vec<Element>>>();

        let (even_diff, odd_diff): (Vec<Vec<E::BaseField>>, Vec<Vec<E::BaseField>>) = new_even
            .par_chunks(padded_input_shape[2] >> 1)
            .zip(new_odd.par_chunks(padded_input_shape[2] >> 1))
            .map(|(even_chunk, odd_chunk)| {
                let mut even_merged = even_chunk.to_vec();
                let mut odd_merged = odd_chunk.to_vec();
                for i in (0..ceil_log2(padded_input_shape[2]) - 1).rev() {
                    let mid_point = 1 << i;
                    let (even_low, even_high) = even_merged.split_at(mid_point);
                    let (odd_low, odd_high) = odd_merged.split_at(mid_point);
                    even_merged = even_low
                        .iter()
                        .zip(even_high.iter())
                        .map(|(l, h)| {
                            l.iter()
                                .interleave(h.iter())
                                .copied()
                                .collect::<Vec<Element>>()
                        })
                        .collect::<Vec<Vec<Element>>>();
                    odd_merged = odd_low
                        .iter()
                        .zip(odd_high.iter())
                        .map(|(l, h)| {
                            l.iter()
                                .interleave(h.iter())
                                .copied()
                                .collect::<Vec<Element>>()
                        })
                        .collect::<Vec<Vec<Element>>>();
                }

                izip!(
                    even_merged[0].iter(),
                    odd_merged[0].iter(),
                    padded_output.get_data()
                )
                .map(|(e, o, data)| {
                    let e_field: E = (data - e).to_field();
                    let o_field: E = (data - o).to_field();
                    (e_field.as_bases()[0], o_field.as_bases()[0])
                })
                .unzip::<_, _, Vec<E::BaseField>, Vec<E::BaseField>>()
            })
            .unzip();

        [even_diff, odd_diff].concat()
    }
}

/// Assumes kernel=2, stride=2, padding=0, and dilation=1
/// https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
pub fn maxpool2d_shape(input_shape: &[usize]) -> Vec<usize> {
    let stride = 2usize;
    let padding = 0usize;
    let kernel = 2usize;
    let dilation = 1usize;

    let d1 = input_shape[0];
    let d2 = (input_shape[1] + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;

    vec![d1, d2, d2]
}
#[cfg(test)]
mod tests {
    use crate::{commit::compute_betas_eval, default_transcript};

    use super::*;
    use crate::quantization::Fieldizer;
    use ark_std::rand::{Rng, thread_rng};
    use ff::Field;
    use gkr::util::ceil_log2;
    use goldilocks::{Goldilocks, GoldilocksExt2};
    use itertools::Itertools;
    use multilinear_extensions::{
        mle::{DenseMultilinearExtension, MultilinearExtension},
        virtual_poly::{ArcMultilinearExtension, VirtualPolynomial},
    };
    use sumcheck::structs::{IOPProverState, IOPVerifierState};

    type F = GoldilocksExt2;

    #[test]
    fn test_max_pool_zerocheck() {
        let mut rng = thread_rng();
        for _ in 0..50 {
            let random_shape = (0..4)
                .map(|i| {
                    if i < 2 {
                        rng.gen_range(2usize..6)
                    } else {
                        2 * rng.gen_range(2usize..5)
                    }
                })
                .collect::<Vec<usize>>();
            let input_data_size = random_shape.iter().product::<usize>();
            let data = (0..input_data_size)
                .map(|_| rng.gen_range(-128i128..128))
                .collect::<Vec<Element>>();
            let input = Tensor::<Element>::new(random_shape.clone(), data);

            let info = Maxpool2D {
                kernel_size: MAXPOOL2D_KERNEL_SIZE,
                stride: MAXPOOL2D_KERNEL_SIZE,
            };

            let output = info.op(&input);

            let padded_input = input.pad_next_power_of_two();

            let padded_output = output.pad_next_power_of_two();

            let padded_input_shape = padded_input.get_shape();

            let num_vars = padded_input.get_data().len().ilog2() as usize;
            let output_num_vars = padded_output.get_data().len().ilog2() as usize;

            let mle = DenseMultilinearExtension::<F>::from_evaluations_vec(
                num_vars,
                padded_input
                    .get_data()
                    .iter()
                    .map(|val_i128| {
                        let field: F = val_i128.to_field();
                        field.as_bases()[0]
                    })
                    .collect::<Vec<Goldilocks>>(),
            );

            // This should give all possible combinations of fixing the lowest three bits in ascending order

            let fixed_mles = (0..padded_input_shape[3] << 1)
                .map(|i| {
                    let point = (0..ceil_log2(padded_input_shape[3]) + 1)
                        .map(|n| F::from((i as u64 >> n) & 1))
                        .collect::<Vec<F>>();

                    mle.fix_variables(&point)
                })
                .collect::<Vec<DenseMultilinearExtension<F>>>();
            // f(0,x,0,..) = x * f(0,1,0,...) + (1 - x) * f(0,0,0,...)
            let even_mles = fixed_mles
                .iter()
                .cloned()
                .step_by(2)
                .collect::<Vec<DenseMultilinearExtension<F>>>();
            let odd_mles = fixed_mles
                .iter()
                .cloned()
                .skip(1)
                .step_by(2)
                .collect::<Vec<DenseMultilinearExtension<F>>>();

            let even_merged = even_mles
                .chunks(padded_input_shape[3] >> 1)
                .map(|mle_chunk| {
                    let mut mles_vec = mle_chunk
                        .iter()
                        .map(|m| m.get_ext_field_vec().to_vec())
                        .collect::<Vec<Vec<F>>>();
                    while mles_vec.len() > 1 {
                        let half = mles_vec.len() / 2;

                        mles_vec = mles_vec[..half]
                            .iter()
                            .zip(mles_vec[half..].iter())
                            .map(|(l, h)| {
                                l.iter().interleave(h.iter()).copied().collect::<Vec<F>>()
                            })
                            .collect::<Vec<Vec<F>>>();
                    }

                    DenseMultilinearExtension::<F>::from_evaluations_ext_slice(
                        output_num_vars,
                        &mles_vec[0],
                    )
                })
                .collect::<Vec<DenseMultilinearExtension<F>>>();

            let odd_merged = odd_mles
                .chunks(padded_input_shape[3] >> 1)
                .map(|mle_chunk| {
                    let mut mles_vec = mle_chunk
                        .iter()
                        .map(|m| m.get_ext_field_vec().to_vec())
                        .collect::<Vec<Vec<F>>>();
                    while mles_vec.len() > 1 {
                        let half = mles_vec.len() / 2;

                        mles_vec = mles_vec[..half]
                            .iter()
                            .zip(mles_vec[half..].iter())
                            .map(|(l, h)| {
                                l.iter().interleave(h.iter()).copied().collect::<Vec<F>>()
                            })
                            .collect::<Vec<Vec<F>>>();
                    }

                    DenseMultilinearExtension::<F>::from_evaluations_ext_slice(
                        output_num_vars,
                        &mles_vec[0],
                    )
                })
                .collect::<Vec<DenseMultilinearExtension<F>>>();

            let merged_input_mles = [even_merged, odd_merged].concat();

            let output_mle = DenseMultilinearExtension::<F>::from_evaluations_ext_vec(
                output_num_vars,
                padded_output
                    .get_data()
                    .iter()
                    .map(|val_i128| {
                        let field: F = val_i128.to_field();
                        field
                    })
                    .collect::<Vec<F>>(),
            );

            let mut vp = VirtualPolynomial::<F>::new(output_num_vars);

            let diff_mles = merged_input_mles
                .iter()
                .map(|in_mle| {
                    DenseMultilinearExtension::<F>::from_evaluations_ext_vec(
                        output_num_vars,
                        in_mle
                            .get_ext_field_vec()
                            .iter()
                            .zip(output_mle.get_ext_field_vec().iter())
                            .map(|(input, output)| *output - *input)
                            .collect::<Vec<F>>(),
                    )
                    .into()
                })
                .collect::<Vec<ArcMultilinearExtension<F>>>();

            (0..1 << output_num_vars).for_each(|j| {
                let values = diff_mles
                    .iter()
                    .map(|mle| mle.get_ext_field_vec()[j])
                    .collect::<Vec<F>>();
                assert_eq!(values.iter().product::<F>(), F::ZERO)
            });

            vp.add_mle_list(diff_mles, F::ONE);

            let random_point = (0..output_num_vars)
                .map(|_| <F as Field>::random(&mut rng))
                .collect::<Vec<F>>();

            let beta_evals = compute_betas_eval(&random_point);

            let beta_mle: ArcMultilinearExtension<F> =
                DenseMultilinearExtension::<F>::from_evaluations_ext_vec(
                    output_num_vars,
                    beta_evals,
                )
                .into();
            vp.mul_by_mle(beta_mle.clone(), Goldilocks::ONE);

            let aux_info = vp.aux_info.clone();

            let mut prover_transcript = default_transcript::<F>();

            #[allow(deprecated)]
            let (proof, state) = IOPProverState::<F>::prove_parallel(vp, &mut prover_transcript);

            let mut verifier_transcript = default_transcript::<F>();

            let subclaim =
                IOPVerifierState::<F>::verify(F::ZERO, &proof, &aux_info, &mut verifier_transcript);

            let point = subclaim
                .point
                .iter()
                .map(|chal| chal.elements)
                .collect::<Vec<F>>();

            let fixed_points = [[F::ZERO, F::ZERO], [F::ZERO, F::ONE], [F::ONE, F::ZERO], [
                F::ONE,
                F::ONE,
            ]]
            .map(|pair| {
                [
                    &[pair[0]],
                    &point[..ceil_log2(padded_input_shape[3]) - 1],
                    &[pair[1]],
                    &point[ceil_log2(padded_input_shape[3]) - 1..],
                ]
                .concat()
            });

            let output_eval = output_mle.evaluate(&point);
            let input_evals = fixed_points
                .iter()
                .map(|p| mle.evaluate(p))
                .collect::<Vec<F>>();

            let eq_eval = beta_mle.evaluate(&point);

            let calc_eval = input_evals
                .iter()
                .map(|ie| output_eval - *ie)
                .product::<F>()
                * eq_eval;

            assert_eq!(calc_eval, subclaim.expected_evaluation);

            // in order output - 00, output - 10, output - 01, output - 11, eq I believe
            let final_mle_evals = state.get_mle_final_evaluations();

            // let (r1, r2) = (<F as Field>::random(&mut rng), <F as Field>::random(&mut rng));
            let [r1, r2] = [<F as Field>::random(&mut rng); 2];
            let one_minus_r1 = F::ONE - r1;
            let one_minus_r2 = F::ONE - r2;

            let maybe_eval = (output_eval - final_mle_evals[0]) * one_minus_r1 * one_minus_r2
                + (output_eval - final_mle_evals[2]) * one_minus_r1 * r2
                + (output_eval - final_mle_evals[1]) * r1 * one_minus_r2
                + (output_eval - final_mle_evals[3]) * r1 * r2;

            let mle_eval = mle.evaluate(
                &[
                    &[r1],
                    &point[..ceil_log2(padded_input_shape[3]) - 1],
                    &[r2],
                    &point[ceil_log2(padded_input_shape[3]) - 1..],
                ]
                .concat(),
            );

            assert_eq!(mle_eval, maybe_eval);
        }
    }

    #[test]
    fn maxpool2d_stepdata_roundtrip_preserves_proof() {
        use crate::{
            Context,
            iop::verifier::verify,
            layers::provable::{InferenceStep, InferenceTrace, ProvableModel},
            padding::pad_model,
            quantization::{InferenceObserver, strategy::ScalingStrategy},
            tensor::Tensor,
            Prover,
        };
        use rmp_serde::{from_slice, to_vec};
        use std::collections::HashMap;
        use transcript::BasicTranscript;

        type E = GoldilocksExt2;

        fn build_conv_relu_maxpool_model(input_shape: Vec<usize>) -> ProvableModel<f32> {
            use crate::layers::{Layer, convolution::Convolution, activation::{Activation, Relu}};
            use crate::padding::PaddingMode;
            use crate::tensor::Tensor;
            
            let mut model = ProvableModel::<f32>::new_from_input_shapes(
                vec![input_shape],
                PaddingMode::NoPadding,
            );
            
            // Conv2D: 3×16×16 → 2×14×14 (unpadded)
            let conv = Convolution::new(
                Tensor::new(
                    vec![2, 3, 3, 3],  // 2 output channels, 3 input channels, 3×3 kernel
                    vec![
                        1.0, 2.0, 3.0,  4.0, 5.0, 6.0,  7.0, 8.0, 9.0,
                        10.0, 11.0, 12.0,  13.0, 14.0, 15.0,  16.0, 17.0, 18.0,
                        19.0, 20.0, 21.0,  22.0, 23.0, 24.0,  25.0, 26.0, 27.0,
                        27.0, 26.0, 25.0,  24.0, 23.0, 22.0,  21.0, 20.0, 19.0,
                        18.0, 17.0, 16.0,  15.0, 14.0, 13.0,  12.0, 11.0, 10.0,
                        9.0, 8.0, 7.0,  6.0, 5.0, 4.0,  3.0, 2.0, 1.0,
                    ],
                ),
                Tensor::new(vec![2], vec![10.0, -5.0]),
            );
            let conv_id = model.add_consecutive_layer(Layer::Convolution(conv), None).unwrap();
            
            // ReLU activation
            let relu = Activation::Relu(Relu::new());
            let relu_id = model.add_consecutive_layer(Layer::Activation(relu), Some(conv_id)).unwrap();
            
            // MaxPool2D: 2×14×14 → 2×7×7
            let pool = Pooling::Maxpool2D(Maxpool2D::default());
            let _pool_id = model.add_consecutive_layer(Layer::Pooling(pool), Some(relu_id)).unwrap();
            
            model.route_output(None).unwrap();
            model
        }

        // 1) Build Conv→ReLU→MaxPool model with 3-channel input
        let input_shape = vec![3, 16, 16];  // 3 channels, 16×16 spatial dimensions
        let float_model = build_conv_relu_maxpool_model(input_shape.clone());
        let (quantized_model, md) = InferenceObserver::new().quantize(float_model).unwrap();
        let model = pad_model(quantized_model).unwrap();

        // Prepare input
        let float_input = Tensor::<f32>::random(&input_shape);
        let input = float_input.quantize(&md.input[0]).pad_next_power_of_two();

        // 2) Run inference and centralized proving (ground truth)
        let trace = model.run::<E>(&[input.clone()]).unwrap();
        
        // 3) Roundtrip each StepData and rebuild trace with roundtripped data
        // This is the CORE test: does serialized/deserialized StepData produce valid proofs?
        let mut roundtripped_steps = HashMap::new();
        for (node_id, step) in trace.steps.iter() {
            let bytes = to_vec(&step.step_data).expect("serialize step_data");
            println!("Node {}: Serialized {} bytes", node_id, bytes.len());
            let roundtrip_step_data: crate::layers::provable::StepData<Element, E> =
                from_slice(&bytes).expect("deserialize step_data");
            println!("Node {}: StepData roundtrip successful", node_id);
            
            // Reconstruct InferenceStep with roundtripped StepData
            let roundtripped_step = InferenceStep {
                op: step.op,
                step_data: roundtrip_step_data,
            };
            roundtripped_steps.insert(*node_id, roundtripped_step);
        }

        // Build trace with roundtripped StepData (reusing input/output from original)
        let trace_roundtrip = InferenceTrace {
            steps: roundtripped_steps,
            input: trace.input.clone(),
            output: trace.output.clone(),
        };
        
        let io = trace.to_verifier_io();
        let mut tr1: BasicTranscript<E> = BasicTranscript::new(b"maxpool");
        let ctx = Context::<E>::generate(&model, None).expect("ctx");
        
        // 4) Prove original trace
        let mut prover1: Prover<'_, E, BasicTranscript<E>> = Prover::new(&ctx, &mut tr1);
        let proof1 = prover1.prove(trace).expect("prove original trace");

        // 5) Prove roundtripped trace
        let mut tr2: BasicTranscript<E> = BasicTranscript::new(b"maxpool");
        let mut prover2: Prover<'_, E, BasicTranscript<E>> = Prover::new(&ctx, &mut tr2);
        let proof2 = prover2.prove(trace_roundtrip).expect("prove roundtripped trace");

        // 6) Verify that roundtripped proof is valid (core test of Phase 0)
        let mut vt: BasicTranscript<E> = BasicTranscript::new(b"maxpool");
        verify::<_, _>(ctx, proof2, io, &mut vt)
            .expect("Roundtripped StepData produced invalid proof - serialization is broken!");
    }

    #[test]
    fn pool_middle_layer_prove_verify_independent_power_of_two_windows() {
        // 独立证明和验证 MaxPool2D 中间层：Conv → MaxPool2D → Dense，仅对池化层做 prove/verify
        // Size constraint: Pooling window count must be 2^k for ZK proof structure alignment
        use crate::{
            Claim, Context,
            iop::{context::ShapeStep, prover::Prover, verifier::Verifier},
            layers::{
                convolution::Convolution,
                dense::Dense,
                pooling::{Maxpool2D, Pooling},
                Layer, LayerCtx, LayerProof,
                provable::{ProvableModel, ToIterator},
            },
            lookup::context::generate_lookup_witnesses,
            padding::{pad_model, PaddingMode},
            quantization::{InferenceObserver, strategy::ScalingStrategy},
            tensor::Tensor,
            VectorTranscript,
        };
        use goldilocks::GoldilocksExt2;
        use multilinear_extensions::mle::IntoMLE;
        use transcript::BasicTranscript;

        type E = GoldilocksExt2;

        fn build_conv_pool_dense_model(
            conv_out_channels: usize,
            input_dim: usize,
            dense_out: usize,
        ) -> ProvableModel<f32> {
            let mut model = ProvableModel::<f32>::new_from_input_shapes(
                vec![vec![1, input_dim, input_dim]],
                PaddingMode::NoPadding,
            );

            let filter = Tensor::<f32>::random(&vec![conv_out_channels, 1, 3, 3]);
            let bias = Tensor::<f32>::random(&vec![conv_out_channels]);
            let conv = Convolution::new(filter, bias);

            let conv_output_hw = input_dim - 2; // kernel 3, no padding
            // Use 2×2 MaxPool (kernel=2, stride=2) - standard pooling
            let pool = Pooling::Maxpool2D(Maxpool2D::default());
            let pool_output_hw = (conv_output_hw - 2) / 2 + 1; // 2×2 pooling with stride 2
            let dense_input_dim = conv_out_channels * pool_output_hw * pool_output_hw;
            let dense = Dense::random(vec![dense_out, dense_input_dim]);

            let node0 = model.add_consecutive_layer(Layer::Convolution(conv), None).unwrap();
            let node1 = model.add_consecutive_layer(Layer::Pooling(pool), Some(node0)).unwrap();
            let _node2 = model.add_consecutive_layer(Layer::Dense(dense), Some(node1)).unwrap();

            model.route_output(None).unwrap();
            model
        }

        // 1) Build model: Conv → MaxPool2D → Dense
        // Size tuned for ZK: 2^k pooling windows
        // Input: [1, 10, 10]
        //   → Conv (kernel 3, no padding): [2, 8, 8]
        //   → Pool (2×2, stride 2): [2, 4, 4] 
        //   → Window count = 2*4*4 = 32 = 2^5 ✓
        //   → num_vars = ceil_log2(2) + ceil_log2(4) + ceil_log2(4) = 1+2+2 = 5 ✓
        //   → Dense input: 2*4*4 = 32 = 2^5 ✓
        let float_model = build_conv_pool_dense_model(2, 10, 4);
        let (quantized_model, md) = InferenceObserver::new().quantize(float_model).unwrap();
        let model = pad_model(quantized_model).unwrap();

        // 2) Prepare input
        let input_shape = model.input_shapes()[0].clone();
        let float_input = Tensor::<f32>::random(&input_shape);
        let input = float_input.quantize(&md.input[0]).pad_next_power_of_two();

        // 3) Run inference
        let trace = model.run::<E>(&[input.clone()]).unwrap();

        // 4) Generate context (包含 lookup witness 等)
        let ctx = Context::<E>::generate(&model, None).expect("generate ctx");

        // 5) PROVER SIDE
        let mut tr_prover: BasicTranscript<E> = BasicTranscript::new(b"pool_middle");
        ctx.write_to_transcript(&mut tr_prover).expect("write context");
        let (witness_ctx, _challenge_storage, lookup_witness, table_witness) =
            generate_lookup_witnesses::<E, _>(&trace, &ctx.steps_info, &mut tr_prover)
                .expect("generate lookup witnesses");

        // Convert trace to field representation for proving
        let trace_field = trace.to_field();

        // 6) Get Pooling layer (node_id = 1)
        let node_id: u64 = 1;
        let pool_step = trace_field.get_step(&node_id).expect("get step for node 1");
        let pool_layer = match &pool_step.op {
            Layer::Pooling(p) => p.clone(),
            _ => panic!("Expected Pooling layer at node_id=1"),
        };
        let step_data = &pool_step.step_data;

        // 7) Extract LayerCtx
        let layer_ctx = {
            let mut found = None;
            for (id, node_ctx) in ctx.steps_info.to_backward_iterator() {
                if id == node_id {
                    if let LayerCtx::Pooling(info) = &node_ctx.ctx {
                        found = Some(info.clone());
                    }
                    break;
                }
            }
            found.expect("Pooling layer context not found")
        };

        // 8) Generate output claim for pooling output
        // NOTE: pad to power-of-two for MLE construction (required by ZK circuit)
        let pool_output_tensor = step_data.outputs.outputs()[0].clone().pad_next_power_of_two();
        let r_i = tr_prover
            .read_challenges(pool_output_tensor.get_data().len().ilog2() as usize);
        let y_i = pool_output_tensor.get_data().to_vec().into_mle().evaluate(&r_i);
        let output_claim = Claim::new(r_i.clone(), y_i);

        // CRITICAL: Pooling prove requires ALL tensors (inputs/outputs) to be padded to 2^k
        // Construct padded step_data view for independent middle-layer proving
        let padded_pool_input = step_data.inputs[0].clone().pad_next_power_of_two();
        let step_data_padded = StepData {
            inputs: vec![padded_pool_input.clone()],
            outputs: crate::layers::provable::LayerOut {
                outputs: vec![pool_output_tensor.clone()],
                proving_data: step_data.outputs.proving_data.clone(),
            },
            unpadded_output_shapes: step_data.unpadded_output_shapes.clone(),
        };

        // 9) PROVER: Prove Pooling layer
        let mut prover = Prover::new(&ctx, &mut tr_prover);
        prover.lookup_witness = lookup_witness;
        prover.table_witness = table_witness;
        prover.witness_ctx = witness_ctx;
        pool_layer
            .prove(
                node_id,
                &layer_ctx,
                vec![output_claim.clone()],
                &step_data_padded,
                &mut prover,
            )
            .expect("prove pooling layer");

        let layer_proof = prover.proofs.get(&node_id).expect("get proof").clone();
        println!("✅ Pooling layer proved independently");

        // ===== VERIFIER SIDE =====
        let mut tr_verifier: BasicTranscript<E> = BasicTranscript::new(b"pool_middle");
        ctx.write_to_transcript(&mut tr_verifier)
            .expect("write context to verifier");

        // NOTE: Must use same padded tensor as prover for claim consistency
        let pool_output_tensor_verify = step_data.outputs.outputs()[0].clone().pad_next_power_of_two();
        let r_i_verify = tr_verifier
            .read_challenges(pool_output_tensor_verify.get_data().len().ilog2() as usize);
        let y_i_verify = pool_output_tensor_verify
            .get_data()
            .to_vec()
            .into_mle()
            .evaluate(&r_i_verify);
        let output_claim_verify = Claim::new(r_i_verify, y_i_verify);

        let mut verifier = Verifier::new(&mut tr_verifier);

        // ShapeStep: 使用 trace 中的真实池化输入/输出形状
        let pooling_input_tensor = step_data.inputs[0].clone();
        let unpadded_output_shape = step_data.unpadded_output_shapes[0].clone();
        let shape_step = ShapeStep::new(
            vec![pooling_input_tensor.get_shape()],
            vec![pooling_input_tensor.get_shape()],
            vec![unpadded_output_shape],
            vec![pool_output_tensor_verify.get_shape()],
        );

        // 10) VERIFIER: Verify Pooling layer proof
        let verified_claims = layer_ctx
            .verify(
                match &layer_proof {
                    LayerProof::Pooling(proof) => proof,
                    _ => panic!("Expected Pooling proof"),
                },
                &[output_claim_verify],
                &mut verifier,
                &shape_step,
            )
            .expect("verify pooling layer");

        println!("✅ Pooling layer verify_step succeeded");
        println!("   Verified output claims: {}", verified_claims.len());
        println!("   ✨ Middle Pooling layer (node_id=1) proved and verified independently!");
    }
}
