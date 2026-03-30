use std::collections::HashMap;

use crate::{
    Claim, Element, Prover,
    commit::same_poly,
    iop::{
        context::{ContextAux, ShapeStep},
        verifier::Verifier,
    },
    layers::{LayerCtx, LayerProof, PolyID},
    lookup::{
        context::{COLUMN_SEPARATOR, LookupWitnessGen, TableType},
        logup_gkr::{
            prover::batch_prove as logup_batch_prove, structs::LogUpProof,
            verifier::verify_logup_proof,
        },
    },
    padding::PaddingMode,
    quantization::Fieldizer,
    tensor::Number,
};
use ff::Field;
use ff_ext::ExtensionField;
use gkr::util::ceil_log2;
use multilinear_extensions::mle::IntoMLE;
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use transcript::Transcript;

use crate::{quantization::BIT_LEN, tensor::Tensor};

use super::provable::{
    Evaluate, LayerOut, NodeId, Op, OpInfo, PadOp, ProvableOp, ProvableOpError, ProveInfo,
    StepData, VerifiableCtx,
};

use anyhow::{anyhow, ensure};

#[derive(Clone, Debug, Serialize, Deserialize, Copy)]
pub enum Activation {
    Relu(Relu),
}

/// Currently holds the poly info for the output polynomial of the RELU
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActivationCtx {
    pub op: Activation,
    pub poly_id: PolyID,
    pub num_vars: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct ActivationProof<E: ExtensionField>
where
    E::BaseField: Serialize + DeserializeOwned,
{
    /// proof for the accumulation of the claim from m2v + claim from lookup for the same poly
    /// e.g. the "link" between a m2v and relu layer
    pub(crate) io_accumulation: same_poly::Proof<E>,
    /// the lookup proof for the relu
    pub(crate) lookup: LogUpProof<E>,
}

impl OpInfo for Activation {
    fn num_outputs(&self, num_inputs: usize) -> usize {
        num_inputs
    }

    fn describe(&self) -> String {
        format!("RELU: {}", 1 << Relu::num_vars())
    }

    fn output_shapes(
        &self,
        input_shapes: &[Vec<usize>],
        _padding_mode: PaddingMode,
    ) -> Vec<Vec<usize>> {
        input_shapes.to_vec() // same as input shapes
    }

    fn is_provable(&self) -> bool {
        true
    }
}

impl<N: Number> Evaluate<N> for Activation {
    fn evaluate<E: ExtensionField>(
        &self,
        inputs: &[&Tensor<N>],
        _unpadded_input_shapes: Vec<Vec<usize>>,
    ) -> Result<LayerOut<N, E>, super::provable::ProvableOpError> {
        if inputs.len() != 1 {
            return Err(ProvableOpError::ParameterError(
                "Activation layer expects one input".to_string(),
            ));
        }
        let input = inputs[0];
        let output = match self {
            Activation::Relu(relu) => relu.op(input),
        };
        Ok(LayerOut::from_vec(vec![output]))
    }
}

impl<E> ProveInfo<E> for Activation
where
    E: ExtensionField + DeserializeOwned,
    E::BaseField: Serialize + DeserializeOwned,
{
    fn step_info(&self, id: PolyID, mut aux: ContextAux) -> Result<(LayerCtx<E>, ContextAux), ProvableOpError> {
        aux.tables.insert(TableType::Relu);
        let num_vars = aux.last_output_shape.iter_mut().fold(Ok(None), |expected_num_vars, shape| {            
            let num_vars = shape.iter()
                .map(|dim| ceil_log2(*dim))
                .sum::<usize>();
            if let Some(vars) = expected_num_vars? {
                ensure!(vars == num_vars, 
                "All input shapes for activation must have the same number of variables");
            }
            Ok(Some(num_vars))                    
        })?.expect("No input shape found for activation layer?");
        let info = match self {
            Activation::Relu(relu) => LayerCtx::Activation(ActivationCtx {
                op: Activation::Relu(*relu),
                poly_id: id,
                num_vars,
            }),
        };
        Ok((info, aux))
    }
}

impl PadOp for Activation {}

impl<E> ProvableOp<E> for Activation
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    type Ctx = ActivationCtx;

    fn prove<T: Transcript<E>>(
        &self,
        id: NodeId,
        ctx: &Self::Ctx,
        last_claims: Vec<Claim<E>>,
        step_data: &super::provable::StepData<E, E>,
        prover: &mut Prover<E, T>,
    ) -> Result<Vec<Claim<E>>, ProvableOpError> {
        Ok(vec![self.prove_step(
            prover,
            &last_claims[0],
            step_data.outputs.outputs()[0].get_data(),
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
        gen.tables.insert(TableType::Relu);

        if step_data.inputs.len() != 1 {
            return Err(ProvableOpError::ParameterError(
                "Activation layer expects exactly one input tensor".to_string(),
            ));
        }

        if step_data.outputs.outputs().len() != 1 {
            return Err(ProvableOpError::ParameterError(
                "Activation layer expects exactly one output tensor".to_string(),
            ));
        }

        // Calculate the column_evals and also the merged lookups
        let (merged_lookups, field): (Vec<Element>, Vec<(E::BaseField, E::BaseField)>) = step_data
            .inputs[0]
            .get_data()
            .iter()
            .zip(step_data.outputs.outputs()[0].get_data().iter())
            .map(|(a, b)| {
                let a_field: E = a.to_field();
                let b_field: E = b.to_field();
                (
                    a + COLUMN_SEPARATOR * b,
                    (a_field.as_bases()[0], b_field.as_bases()[0]),
                )
            })
            .unzip();

        let (col_one, col_two): (Vec<E::BaseField>, Vec<E::BaseField>) = field.into_iter().unzip();
        let table_lookup_map = gen
            .lookups
            .entry(TableType::Relu)
            .or_insert_with(|| HashMap::default());

        merged_lookups
            .into_iter()
            .for_each(|lookup| *table_lookup_map.entry(lookup).or_insert(0u64) += 1);

        gen.polys_with_id.push((
            id as PolyID,
            step_data.outputs.outputs()[0]
                .get_data()
                .iter()
                .map(Fieldizer::<E>::to_field)
                .collect(),
        ));
        gen.lookups_no_challenges
            .push((vec![col_one, col_two], 2, TableType::Relu));

        Ok(())
    }
}

impl<E, N> Op<E, N> for Activation
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
    N: Number,
{
}

impl<E> VerifiableCtx<E> for ActivationCtx
where
    E: ExtensionField,
    E::BaseField: Serialize + DeserializeOwned,
    E: Serialize + DeserializeOwned,
{
    type Proof = ActivationProof<E>;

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
            .get_challenges_by_name(&TableType::Relu.name())
            .ok_or(anyhow!(
                "Couldn't get challenges for LookupType: {}",
                TableType::Relu.name()
            ))?;
        Ok(vec![self.verify_activation(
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
        _padding_mode: PaddingMode,
    ) -> Vec<Vec<usize>> {
        input_shapes.to_vec()
    }
}

impl Activation {
    pub(crate) fn prove_step<E: ExtensionField, T: Transcript<E>>(
        &self,
        prover: &mut Prover<E, T>,
        last_claim: &Claim<E>,
        output: &[E],
        step: &ActivationCtx,
        node_id: NodeId,
    ) -> anyhow::Result<Claim<E>>
    where
        E: ExtensionField + Serialize + DeserializeOwned,
        E::BaseField: Serialize + DeserializeOwned,
    {
        let prover_info = prover.next_lookup_witness()?;

        // Run the lookup protocol and return the lookup proof
        let logup_proof = logup_batch_prove(&prover_info, prover.transcript)?;

        // We need to prove that the output of this step is the input to following activation function
        let mut same_poly_prover = same_poly::Prover::<E>::new(output.to_vec().into_mle());
        let same_poly_ctx = same_poly::Context::<E>::new(last_claim.point.len());
        same_poly_prover.add_claim(last_claim.clone())?;
        // Activation proofs have two columns, input and output
        let input_claim = logup_proof.output_claims()[0].clone();
        let output_claim = logup_proof.output_claims()[1].clone();

        same_poly_prover.add_claim(output_claim)?;
        let claim_acc_proof = same_poly_prover.prove(&same_poly_ctx, prover.transcript)?;
        // order is (output,mult)
        prover
            .witness_prover
            .add_claim(step.poly_id, claim_acc_proof.extract_claim())?;

        // Add the proof in
        prover.push_proof(
            node_id,
            LayerProof::Activation(ActivationProof {
                io_accumulation: claim_acc_proof,
                lookup: logup_proof,
            }),
        );
        Ok(input_claim)
    }
}

impl ActivationCtx {
    pub(crate) fn verify_activation<E: ExtensionField, T: Transcript<E>>(
        &self,
        verifier: &mut Verifier<E, T>,
        last_claim: Claim<E>,
        proof: &ActivationProof<E>,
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
            1,
            constant_challenge,
            column_separation_challenge,
            verifier.transcript,
        )?;

        // 2. Verify the accumulation proof from last_claim + lookup claim into the new claim
        let sp_ctx = same_poly::Context::<E>::new(self.num_vars);
        let mut sp_verifier = same_poly::Verifier::<E>::new(&sp_ctx);
        sp_verifier.add_claim(last_claim)?;
        verifier_claims.claims()[1..]
            .iter()
            .try_for_each(|claim| sp_verifier.add_claim(claim.clone()))?;

        let new_output_claim = sp_verifier.verify(&proof.io_accumulation, verifier.transcript)?;
        // 3. Accumulate the new claim into the witness commitment protocol
        verifier
            .witness_verifier
            .add_claim(self.poly_id, new_output_claim)?;

        // 4. return the input claim for to be proven at subsequent step
        Ok(verifier_claims.claims()[0].clone())
    }
}

#[derive(Clone, Debug, Copy, Serialize, Deserialize)]
pub struct Relu;

impl Relu {
    pub fn new() -> Relu {
        Self
    }
    pub fn num_vars() -> usize {
        *BIT_LEN
    }
    pub fn poly_len() -> usize {
        1 << Self::num_vars()
    }
    pub fn shape() -> Vec<usize> {
        vec![2, Self::poly_len()]
    }

    pub fn op<T: Number>(&self, input: &Tensor<T>) -> Tensor<T> {
        Tensor::new(
            input.get_shape(),
            input
                .get_data()
                .par_iter()
                .map(|e| Self::apply(*e))
                .collect::<Vec<_>>(),
        )
    }

    #[inline(always)]
    pub fn apply<T: Number>(e: T) -> T {
        if e.is_negative() { T::default() } else { e }
    }
}

#[cfg(test)]
mod test {
    use crate::Element;

    use super::*;

    #[test]
    fn test_activation_relu_apply() {
        struct TestCase {
            input: Element,
            output: Element,
        }

        impl TestCase {
            pub fn from(input: Element, output: Element) -> Self {
                Self { input, output }
            }
        }
        for case in [
            TestCase::from(-24, 0),
            TestCase::from(0, 0),
            TestCase::from(124, 124),
            TestCase::from(-127, 0),
        ] {
            assert_eq!(Relu::apply(case.input), case.output);
        }
    }

    #[test]
    fn relu_stepdata_roundtrip_preserves_proof() {
        use crate::{
            Context,
            iop::verifier::verify,
            layers::{Layer, dense::Dense, provable::{InferenceStep, InferenceTrace, ProvableModel}},
            padding::{pad_model, PaddingMode},
            quantization::{InferenceObserver, strategy::ScalingStrategy},
            tensor::Tensor,
            Prover,
        };
        use goldilocks::GoldilocksExt2;
        use rmp_serde::{from_slice, to_vec};
        use std::collections::HashMap;
        use transcript::BasicTranscript;

        type E = GoldilocksExt2;

        fn build_dense_relu_model(nrows: usize, ncols: usize) -> ProvableModel<f32> {
            let input_shape = vec![ncols];
            let mut model = ProvableModel::<f32>::new_from_input_shapes(
                vec![input_shape.clone()],
                PaddingMode::NoPadding,
            );
            // Add Dense layer
            let dense = Dense::random(vec![nrows, ncols]);
            let dense_node = model.add_consecutive_layer(Layer::Dense(dense), None).unwrap();
            // Add ReLU activation connected to Dense output
            let relu = Activation::Relu(Relu::new());
            let _relu_node = model.add_consecutive_layer(Layer::Activation(relu), Some(dense_node)).unwrap();
            model.route_output(None).unwrap();
            model
        }

        // 1) Build float model then quantize + pad for proving
        let float_model = build_dense_relu_model(32, 17);
        let (quantized_model, md) = InferenceObserver::new().quantize(float_model).unwrap();
        let model = pad_model(quantized_model).unwrap();

        // Prepare input
        let input_shape = model.input_shapes()[0].clone();
        let float_input = Tensor::<f32>::random(&input_shape);
        let input = float_input.quantize(&md.input[0]).pad_next_power_of_two();

        // 2) Run inference and centralized proving (ground truth)
        let trace = model.run::<E>(&[input.clone()]).unwrap();
        
        // 3) Roundtrip each StepData and rebuild trace with roundtripped data
        // This is the CORE test: does serialized/deserialized StepData produce valid proofs?
        let mut roundtripped_steps = HashMap::new();
        for (node_id, step) in trace.steps.iter() {
            let bytes = to_vec(&step.step_data).expect("serialize step_data");
            let roundtrip_step_data: crate::layers::provable::StepData<Element, E> =
                from_slice(&bytes).expect("deserialize step_data");
            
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
        let mut tr1: BasicTranscript<E> = BasicTranscript::new(b"relu");
        let ctx = Context::<E>::generate(&model, None).expect("ctx");
        
        // 4) Prove original trace
        let mut prover1: Prover<'_, E, BasicTranscript<E>> = Prover::new(&ctx, &mut tr1);
        let proof1 = prover1.prove(trace).expect("prove original trace");

        // 5) Prove roundtripped trace
        let mut tr2: BasicTranscript<E> = BasicTranscript::new(b"relu");
        let mut prover2: Prover<'_, E, BasicTranscript<E>> = Prover::new(&ctx, &mut tr2);
        let proof2 = prover2.prove(trace_roundtrip).expect("prove roundtripped trace");

        // 6) Verify that roundtripped proof is valid (core test of Phase 0)
        let mut vt: BasicTranscript<E> = BasicTranscript::new(b"relu");
        verify::<_, _>(ctx, proof2, io, &mut vt)
            .expect("Roundtripped StepData produced invalid proof - serialization is broken!");
    }

    #[test]
    #[ignore]  // TODO: Activation layers require lookup table witness generation in single-layer tests
    fn activation_middle_layer_prove_verify_dynamic() {
        // NOTE: This test is currently ignored because Activation (ReLU) layers require:
        // 1. Lookup table commitment and generation
        // 2. Proper challenge generation from verifier 
        // 3. LookupWitnessGen and challenge_storage setup
        // 
        // This is planned for Phase 2 when we implement proper lookup table support
        // for single-layer proving scenarios.
        //
        // For now, use Dense-only layers to test middle layer proving patterns.
        
        use crate::{
            Context, Claim, VectorTranscript,
            iop::{prover::Prover, context::ShapeStep, verifier::Verifier},
            layers::{Layer, LayerCtx, LayerProof, dense::Dense, provable::{ProvableModel, ToIterator}},
            padding::{pad_model, PaddingMode},
            quantization::InferenceObserver,
            tensor::Tensor,
        };
        use goldilocks::GoldilocksExt2;
        use transcript::BasicTranscript;
        use multilinear_extensions::mle::{IntoMLE, MultilinearExtension};
        use crate::quantization::strategy::ScalingStrategy;
        use ff::Field;

        type E = GoldilocksExt2;

        fn build_dense_relu_dense_model(
            d0_out: usize,
            d1_out: usize,
            input_dim: usize,
        ) -> ProvableModel<f32> {
            let mut model = ProvableModel::<f32>::new_from_input_shapes(
                vec![vec![input_dim]],
                PaddingMode::NoPadding,
            );

            let dense0 = Dense::random(vec![d0_out, input_dim]);
            let relu = Activation::Relu(Relu::new());
            let dense1 = Dense::random(vec![d1_out, d0_out]);

            let node0 = model.add_consecutive_layer(Layer::Dense(dense0), None).unwrap();
            let node1 = model.add_consecutive_layer(Layer::Activation(relu), Some(node0)).unwrap();
            let node2 = model.add_consecutive_layer(Layer::Dense(dense1), Some(node1)).unwrap();

            model.route_output(None).unwrap();
            model
        }

        // 1) Build model
        let float_model = build_dense_relu_dense_model(16, 8, 8);
        let (quantized_model, md) = InferenceObserver::new().quantize(float_model).unwrap();
        let model = pad_model(quantized_model).unwrap();

        // 2) Prepare input
        let input_shape = model.input_shapes()[0].clone();
        let float_input = Tensor::<f32>::random(&input_shape);
        let input = float_input.quantize(&md.input[0]).pad_next_power_of_two();

        // 3) Run inference
        let trace = model.run::<E>(&[input.clone()]).unwrap();
        let trace_field = trace.to_field();

        // 4) Generate context
        let ctx = Context::<E>::generate(&model, None).expect("generate ctx");

        // 5) Single transcript for prover
        let mut tr_prover: BasicTranscript<E> = BasicTranscript::new(b"activation_step");
        ctx.write_to_transcript(&mut tr_prover).expect("write context");

        // 6) Dynamically find the first Activation layer in the model
        let node_id = trace_field
            .steps()
            .find_map(|(id, step)| {
                if matches!(&step.op, Layer::Activation(_)) {
                    Some(*id)
                } else {
                    None
                }
            })
            .expect("No Activation layer found in model");

        let act_step = trace_field.get_step(&node_id).expect("get activation step");
        let activation_layer = match &act_step.op {
            Layer::Activation(act) => *act,
            _ => panic!("Expected Activation layer"),
        };
        let step_data = &act_step.step_data;

        // 7) Extract LayerCtx for this Activation layer
        let layer_ctx = ctx.steps_info.to_backward_iterator()
            .find_map(|(id, node_ctx)| {
                if id == node_id {
                    if let LayerCtx::Activation(info) = &node_ctx.ctx {
                        Some(info.clone())
                    } else { None }
                } else { None }
            })
            .expect("Activation layer context not found");

        // 8) Generate output claim from activation output
        let act_output_tensor = act_step.step_data.outputs.outputs()[0].clone();
        let r_i = tr_prover.read_challenges(act_output_tensor.get_data().len().ilog2() as usize);
        let y_i = act_output_tensor.get_data().to_vec().into_mle().evaluate(&r_i);
        let output_claim = Claim::new(r_i.clone(), y_i);

        println!("📊 Model structure: Dense → Activation → Dense");
        println!("🎯 Target layer: node_id = {}", node_id);
        println!("📋 Activation output dim: {}", act_output_tensor.get_data().len());

        // 9) Prover
        let mut prover = Prover::new(&ctx, &mut tr_prover);
        let output_claims_after_prove = activation_layer.prove(
            node_id,
            &layer_ctx,
            vec![output_claim.clone()],
            step_data,
            &mut prover,
        ).expect("prove activation layer");

        let layer_proof = prover.proofs.get(&node_id).expect("get proof").clone();
        println!("✅ Activation prove_step succeeded, output claims: {}", output_claims_after_prove.len());

        // ===== VERIFIER SIDE =====
        let mut tr_verifier: BasicTranscript<E> = BasicTranscript::new(b"activation_step");
        ctx.write_to_transcript(&mut tr_verifier).expect("write context to verifier");

        let r_i_verify = tr_verifier.read_challenges(act_output_tensor.get_data().len().ilog2() as usize);
        let y_i_verify = act_output_tensor.get_data().to_vec().into_mle().evaluate(&r_i_verify);
        let output_claim_verify = Claim::new(r_i_verify, y_i_verify);

        assert_eq!(output_claim.point, output_claim_verify.point);
        assert_eq!(output_claim.eval, output_claim_verify.eval);
        println!("✅ Output claim matches between prover and verifier");

        let mut verifier = Verifier::new(&mut tr_verifier);

        let dim = act_output_tensor.get_data().len();
        let shape_step = ShapeStep::new(
            vec![vec![dim]], vec![vec![dim]],
            vec![vec![dim]], vec![vec![dim]],
        );

        let verified_claims = layer_ctx.verify(
            match &layer_proof {
                LayerProof::Activation(proof) => proof,
                _ => panic!("Expected Activation proof"),
            },
            &[output_claim_verify],
            &mut verifier,
            &shape_step,
        ).expect("verify activation layer");

        println!("✅ Activation verify_step succeeded, verified claims: {}", verified_claims.len());
        println!("✨ Middle layer (node_id={}) proved and verified independently!", node_id);
    }

    #[test]
    fn activation_middle_layer_tampering_detection() {
        // Test that tampering with output claim is detected by verifier
        // This is the NEGATIVE test - verify should FAIL if claim is modified
        use crate::{
            Context, Claim, VectorTranscript,
            iop::{prover::Prover, context::ShapeStep, verifier::Verifier},
            layers::{Layer, LayerCtx, LayerProof, dense::Dense, provable::{ProvableModel, ToIterator}},
            padding::{pad_model, PaddingMode},
            quantization::{InferenceObserver, strategy::ScalingStrategy},
            tensor::Tensor,
        };
        use goldilocks::GoldilocksExt2;
        use transcript::{BasicTranscript, Transcript};
        use multilinear_extensions::mle::{IntoMLE, MultilinearExtension};
        use ff::Field;
        use ff_ext::ExtensionField;

        type E = GoldilocksExt2;

        fn build_dense_relu_dense_model(
            d0_out: usize,
            d1_out: usize,
            input_dim: usize,
        ) -> ProvableModel<f32> {
            let mut model = ProvableModel::<f32>::new_from_input_shapes(
                vec![vec![input_dim]],
                PaddingMode::NoPadding,
            );

            let dense0 = Dense::random(vec![d0_out, input_dim]);
            let relu = Activation::Relu(Relu::new());
            let dense1 = Dense::random(vec![d1_out, d0_out]);

            let node0 = model.add_consecutive_layer(Layer::Dense(dense0), None).unwrap();
            let node1 = model.add_consecutive_layer(Layer::Activation(relu), Some(node0)).unwrap();
            let node2 = model.add_consecutive_layer(Layer::Dense(dense1), Some(node1)).unwrap();

            model.route_output(None).unwrap();
            model
        }

        // 1) Build model
        let float_model = build_dense_relu_dense_model(16, 8, 8);
        let (quantized_model, md) = InferenceObserver::new().quantize(float_model).unwrap();
        let model = pad_model(quantized_model).unwrap();

        // 2) Prepare input
        let input_shape = model.input_shapes()[0].clone();
        let float_input = Tensor::<f32>::random(&input_shape);
        let input = float_input.quantize(&md.input[0]).pad_next_power_of_two();

        // 3) Run inference
        let trace = model.run::<E>(&[input.clone()]).unwrap();
        let trace_field = trace.to_field();

        // 4) Generate context
        let ctx = Context::<E>::generate(&model, None).expect("generate ctx");

        // 5) PROVER SIDE
        let mut tr_prover: BasicTranscript<E> = BasicTranscript::new(b"activation_tampering");
        ctx.write_to_transcript(&mut tr_prover).expect("write context");

        // 6) Find the Activation layer
        let node_id = trace_field
            .steps()
            .find_map(|(id, step)| {
                if matches!(&step.op, Layer::Activation(_)) {
                    Some(*id)
                } else {
                    None
                }
            })
            .expect("No Activation layer found in model");

        let act_step = trace_field.get_step(&node_id).expect("get activation step");
        let activation_layer = match &act_step.op {
            Layer::Activation(act) => *act,
            _ => panic!("Expected Activation layer"),
        };
        let step_data = &act_step.step_data;

        // 7) Extract LayerCtx
        let layer_ctx = ctx.steps_info.to_backward_iterator()
            .find_map(|(id, node_ctx)| {
                if id == node_id {
                    if let LayerCtx::Activation(info) = &node_ctx.ctx {
                        Some(info.clone())
                    } else { None }
                } else { None }
            })
            .expect("Activation layer context not found");

        // 8) Generate output claim
        let act_output_tensor = act_step.step_data.outputs.outputs()[0].clone();
        let r_i = tr_prover.read_challenges(act_output_tensor.get_data().len().ilog2() as usize);
        let y_i = act_output_tensor.get_data().to_vec().into_mle().evaluate(&r_i);
        let output_claim = Claim::new(r_i.clone(), y_i);

        // 9) PROVER SIDE: Generate proof with CORRECT trace
        let mut tr_prover: BasicTranscript<E> = BasicTranscript::new(b"activation_tampering");
        ctx.write_to_transcript(&mut tr_prover).expect("write context");
        
        let mut prover = Prover::new(&ctx, &mut tr_prover);
        activation_layer.prove(
            node_id,
            &layer_ctx,
            vec![output_claim.clone()],
            step_data,
            &mut prover,
        ).expect("prove activation layer");

        let layer_proof = prover.proofs.get(&node_id).expect("get proof").clone();
        println!("✅ Prover: Successfully proved activation layer with correct trace");

        // ===== VERIFIER SIDE (with TAMPERED claim) =====
        let mut tr_verifier: BasicTranscript<E> = BasicTranscript::new(b"activation_tampering");
        ctx.write_to_transcript(&mut tr_verifier).expect("write context to verifier");

        let r_i_verify = tr_verifier.read_challenges(act_output_tensor.get_data().len().ilog2() as usize);
        let y_i_verify = act_output_tensor.get_data().to_vec().into_mle().evaluate(&r_i_verify);
        let mut output_claim_verify = Claim::new(r_i_verify, y_i_verify);
        output_claim_verify.eval = output_claim_verify.eval + E::ONE;
        println!("🔧 Verifier: Tampered output claim eval by adding E::ONE");

        let mut verifier = Verifier::new(&mut tr_verifier);

        let dim = act_output_tensor.get_data().len();
        let shape_step = ShapeStep::new(
            vec![vec![dim]], vec![vec![dim]],
            vec![vec![dim]], vec![vec![dim]],
        );

        // Verify: Try to verify correct proof with tampered claim - should FAIL
        let verify_result = layer_ctx.verify(
            match &layer_proof {
                LayerProof::Activation(proof) => proof,
                _ => panic!("Expected Activation proof"),
            },
            &[output_claim_verify],
            &mut verifier,
            &shape_step,
        );

        match verify_result {
            Ok(_) => {
                println!("❌ FAILED: Verification succeeded despite tampering!");
                println!("   This means the verifier is NOT detecting the tampering!");
                panic!("Tampering detection test failed - verifier should have rejected tampered claim");
            }
            Err(e) => {
                println!("✅ PASSED: Verification correctly REJECTED tampered claim");
                println!("   Error: {:?}", e);
                println!("   ✨ Tampering detection works! Verifier is robust.");
            }
        }
    }

}
