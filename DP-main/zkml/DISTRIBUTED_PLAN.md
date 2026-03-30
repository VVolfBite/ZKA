# 分布式证明系统实施计划

## 🎯 核心目标（Phase 0：Ground Truth）

### ⚠️ 第一件事（也是唯一正确的第一步）

**目标**: 把 `StepData` 中「真正参与证明的状态」变成：
1. ✅ 可序列化
2. ✅ 可 round-trip（存下来 → 读回来）
3. ✅ 不改变证明结果（字节级一致）

**一句话版本**:
> 👉 "我能把单机 prove 中用到的中间 witness 拿出来、存下来、再喂回去，证明结果完全不变。"

**为什么这是第一步？**
- ❌ 不能直接改分布式：一旦出问题，无法区分是「网络/同步」还是「证明语义」的问题
- ❌ 不能假设「可推导」：ConvData 包含 FFT 中间结果，必须精确保存
- ✅ 必须先证明「状态可迁移」：单进程中先验证「拆分 → 合成」不破坏证明

---

## 📐 Phase 0: 证明可重放性（必须在任何分布式改动前完成）

### 0.1 确认确定性执行 ✅（已验证）
- [x] 固定 model + input + transcript seed → 证明字节级一致
- [x] inference trace 是确定的
- [x] prove(trace) 不依赖全局状态/隐式随机数

### 0.2 识别证明关键状态
**StepData 中必须序列化的字段**:

```rust
pub struct StepData<D, E: ExtensionField> {
    pub(crate) inputs: Vec<Tensor<D>>,           // ✅ 已序列化
    pub(crate) outputs: LayerOut<D, E>,          // ⚠️ 需要检查
    pub(crate) unpadded_output_shapes: Vec<Vec<usize>>, // ✅ 已序列化
}

pub struct LayerOut<T, E: ExtensionField> {
    pub(crate) outputs: Vec<Tensor<T>>,          // ✅ 已序列化
    pub(crate) proving_data: Option<ConvData<E>>, // ❌ 关键炸点！
}

pub struct ConvData<E> {
    pub real_input: Vec<E>,        // ❌ 参与证明，必须序列化
    pub input: Vec<Vec<E>>,        // ❌ 参与证明，必须序列化
    pub input_fft: Vec<Vec<E>>,    // ❌ 参与 MLE 评估，必须序列化
    pub prod: Vec<Vec<E>>,         // ❌ 用于 prove_batch_ifft，必须序列化
    pub output: Vec<Vec<E>>,       // ❌ 参与证明，必须序列化
    pub output_as_element: Vec<Element>, // ⚠️ 需要确认是否参与证明
}
```

### 0.3 添加序列化支持（P0 - 阻塞一切）

**修改清单**:
```rust
// zkml/src/tensor.rs
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(bound(serialize = "E: Serialize", deserialize = "E: DeserializeOwned"))]
pub struct ConvData<E> where E: Clone + ExtensionField {
    // NOTE: 所有字段都参与证明约束，必须全部序列化
    // 不要删除任何字段，不要添加 #[serde(skip)]
    pub real_input: Vec<E>,
    pub input: Vec<Vec<E>>,
    pub input_fft: Vec<Vec<E>>,  // CRITICAL: MLE 评估依赖精确值
    pub prod: Vec<Vec<E>>,        // CRITICAL: prove_batch_ifft 依赖精确值
    pub output: Vec<Vec<E>>,
    pub output_as_element: Vec<Element>,
}
```

⚠️ **重要注意事项**:
1. **不要试图"优化"字段**: 先全部序列化，等 Phase 0 测试通过再考虑优化
2. **不要在此阶段引入 NodeContext**: 先序列化完整 Context，Phase 2 再裁剪
3. **不要碰 Transcript**: Phase 0 只关心数据序列化，不涉及 transcript 同步

### 0.4 Round-trip 测试（核心验证）

**测试目标**: 证明序列化不破坏证明语义

```rust
// zkml/src/distributed/tests/mod.rs (新建)

#[test]
fn test_convdata_roundtrip_preserves_proof() {
    let model = load_test_model();
    let input = load_test_input();
    
    // 1. 完整单机证明（ground truth）
    let proof1 = centralized_prove(&model, &input);
    
    // 2. 提取 StepData（包含 ConvData）
    let trace = model.infer(&input).unwrap();
    let step_data_list: Vec<StepData<_, _>> = trace.steps.collect();
    
    // 3. 序列化 + 反序列化所有 StepData
    let roundtrip_steps: Vec<StepData<_, _>> = step_data_list
        .iter()
        .map(|step| {
            let bytes = bincode::serialize(step).unwrap();
            bincode::deserialize(&bytes).unwrap()
        })
        .collect();
    
    // 4. 用 roundtrip 后的数据重新证明
    let proof2 = prove_with_cached_steps(&model, roundtrip_steps);
    
    // 5. 验证：字节级一致（不只是 verify OK）
    assert_eq!(proof1, proof2, "Proof must be byte-identical after roundtrip");
}

#[test]
fn test_stepdata_serialization_size() {
    // 测量实际序列化大小，确保符合预期（2-3MB per conv layer）
    let step_data = generate_convolution_stepdata();
    let bytes = bincode::serialize(&step_data).unwrap();
    eprintln!("StepData size: {} MB", bytes.len() / 1_000_000);
}
```

**成功标准**:
- ✅ `test_convdata_roundtrip_preserves_proof` 通过（proof1 == proof2）
- ✅ ConvData 序列化大小在合理范围（< 5MB per layer）
- ✅ 反序列化后的数据可以正常 prove

---

## 🎯 Phase 1: 单进程分层验证（在 Phase 0 通过后）

**前置条件**: Phase 0 的 `test_convdata_roundtrip_preserves_proof` 必须通过

**目标**: 在单进程中验证"逐层 prove → 合成"等价于"整体 prove"

### 1.1 单层 Prover 接口提取

```rust
// zkml/src/distributed/layer_prover.rs (新建)

pub struct SingleLayerProver<E: ExtensionField> {
    layer: Layer<Element>,
    ctx: LayerCtx<E>,
}

impl<E> SingleLayerProver<E> {
    /// 单层证明（不访问全局 model）
    pub fn prove_layer(
        &self,
        incoming_claims: Vec<Claim<E>>,
        step_data: &StepData<Element, E>,
        transcript: &mut impl Transcript<E>,
    ) -> Result<(Vec<Claim<E>>, LayerProof<E>)> {
        // 调用现有的单层 prove 逻辑
        // 返回输入 claims + 该层的 proof
    }
}
```

### 1.2 分层验证测试（关键）

```rust
#[test]
fn test_layerwise_proof_composition() {
    let model = load_test_model();
    let input = load_test_input();
    
    // 1. 单机完整证明（ground truth）
    let centralized_proof = centralized_prove(&model, &input);
    
    // 2. 分层证明（但仍在单进程）
    let trace = model.infer(&input).unwrap();
    let mut transcript = Transcript::new(seed);
    let mut layer_proofs = HashMap::new();
    
    // 逐层 prove（从后向前）
    for (node_id, step) in trace.steps.enumerate().rev() {
        let prover = SingleLayerProver::new(&step.op, &ctx);
        let (input_claims, proof) = prover.prove_layer(
            current_claims,
            &step.step_data,
            &mut transcript,
        )?;
        layer_proofs.insert(node_id, proof);
        current_claims = input_claims;
    }
    
    // 3. 合成证明
    let composed_proof = Proof {
        layer_proofs,
        table_proofs,
        commit_proof,
    };
    
    // 4. 验证：字节级一致
    assert_eq!(
        hash(&centralized_proof),
        hash(&composed_proof),
        "Layerwise proof must be identical to centralized proof"
    );
    
    // 5. 验证：都能通过 verify
    assert!(verify(&ctx, centralized_proof, &io).is_ok());
    assert!(verify(&ctx, composed_proof, &io).is_ok());
}
```

**成功标准**:
- ✅ 分层证明 == 单机证明（字节级或 hash 级）
- ✅ Transcript 状态在分层和单机中完全一致

**如果失败**: 不要进入 Phase 2，先修复证明组合性问题

---

## 🎯 Phase 2: 网络传输（在 Phase 1 通过后）

**前置条件**: Phase 1 的 `test_layerwise_proof_composition` 必须通过

### 2.1 定义消息结构
文件: `zkml/src/distributed/messages.rs` (新建)

```rust
use serde::{Serialize, Deserialize};
use crate::{Claim, Element, Tensor};

/// Forward Pass: 节点 i → 节点 i+1
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ForwardMessage {
    pub node_id: NodeId,
    pub tensors: Vec<Tensor<Element>>,
    pub shapes: Vec<Vec<usize>>,
}

/// Backward Pass: 节点 i+1 → 节点 i  
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BackwardMessage<E: ExtensionField> {
    pub node_id: NodeId,
    pub claims: Vec<Claim<E>>,
    pub proof: LayerProof<E>,
}

/// 初始化消息
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InitMessage<E: ExtensionField> {
    pub node_id: NodeId,
    pub context: NodeContext<E>,
    pub transcript_seed: Vec<u8>,
    pub lookup_witness: Option<LogUpInput<E>>,
}
```

#### 1.2 添加必要的序列化支持
修改清单:
- [x] `Tensor<T>` - 已有
- [x] `Claim<E>` - 已有
- [x] `LayerProof<E>` - 已有
- [x] `Context<E>` - 已有
- [ ] **`ConvData<E>` - 必须添加** (~20行)
  ```rust
  #[derive(Serialize, Deserialize)]
  #[serde(bound(serialize = "E: Serialize", deserialize = "E: DeserializeOwned"))]
  pub struct ConvData<E> where E: ExtensionField + Serialize
  ```
- [ ] `LayerOut<T, E>` - 依赖 ConvData (~5行)
- [ ] `NodeContext<E>` - 从 `Context` 提取 (~50行)

---

### **Phase 2: 结构分层化执行** (预计 300-400 行)

#### 2.1 抽取单层证明接口
文件: `zkml/src/distributed/layer_prover.rs` (新建)

```rust
pub struct LayerProver<E: ExtensionField> {
    node_id: NodeId,
    layer: Layer<Element>,
    ctx: LayerCtx<E>,
    transcript_seed: Vec<u8>,
}

impl<E> LayerProver<E> {
    /// 单层推理
    pub fn infer(
        &self,
        inputs: Vec<Tensor<Element>>,
    ) -> Result<ForwardMessage>;
    
    /// 单层证明
    pub fn prove<T: Transcript<E>>(
        &self,
        incoming_claims: Vec<Claim<E>>,
        step_data: &StepData<Element, E>,
    ) -> Result<BackwardMessage<E>>;
}
```

#### 2.2 Transcript 确定性重建
文件: `zkml/src/distributed/transcript.rs` (新建)

```rust
pub struct DeterministicTranscript<E: ExtensionField> {
    seed: Vec<u8>,
    operations: Vec<TranscriptOp>,
}

impl<E> DeterministicTranscript<E> {
    /// 从种子和操作历史重建状态
    pub fn rebuild(seed: Vec<u8>, ops: &[TranscriptOp]) -> Self;
    
    /// 确保在节点 i 的第 step 步产生相同挑战
    pub fn sync_to_step(&mut self, step: usize);
}
```

---

### **Phase 3: 完整证明确认** (预计 200-250 行)

#### 3.1 证明收集器
文件: `zkml/src/distributed/coordinator.rs` (新建)

```rust
pub struct ProofCollector<E: ExtensionField> {
    layer_proofs: HashMap<NodeId, LayerProof<E>>,
    table_proofs: Vec<TableProof<E>>,
    commit_proof: Option<CommitProof<E>>,
}

impl<E> ProofCollector<E> {
    /// 添加来自节点的层证明
    pub fn add_layer_proof(&mut self, node_id: NodeId, proof: LayerProof<E>);
    
    /// 合成完整证明
    pub fn finalize(self, weights_ctx: &Context<E>) -> Result<Proof<E>>;
}
```

#### 3.2 验证流程
确保分布式生成的证明可以通过 `verify()`:

```rust
// 测试: 分布式证明 vs 单机证明
#[test]
fn test_distributed_proof_equivalence() {
    let distributed_proof = run_distributed_prove(...);
    let centralized_proof = run_centralized_prove(...);
    assert!(verify(ctx, distributed_proof, io).is_ok());
    // 可选: 比较两个证明是否等价
}
```

---

### **Phase 4: 传输机制** (预计 300-400 行)

#### 4.1 抽象传输接口
文件: `zkml/src/distributed/transport.rs` (新建)

```rust
pub trait Transport {
    /// 发送消息到指定节点
    fn send(&mut self, to: NodeId, msg: Message) -> Result<()>;
    
    /// 接收来自指定节点的消息
    fn receive(&mut self, from: NodeId) -> Result<Message>;
}

/// 内存传输(用于测试)
pub struct MemoryTransport {
    channels: HashMap<(NodeId, NodeId), VecDeque<Message>>,
}

/// TCP/gRPC传输(生产)
#[cfg(feature = "network")]
pub struct NetworkTransport { ... }
```

#### 4.2 消息类型
```rust
#[derive(Serialize, Deserialize)]
pub enum Message {
    Init(InitMessage),
    Forward(ForwardMessage),
    Backward(BackwardMessage),
    ProofFragment(LayerProof),
}
```

---

### **Phase 5: 分布式设计** (预计 400-500 行)

#### 5.1 节点实现
文件: `zkml/src/distributed/node.rs` (新建)

```rust
pub struct DistributedNode<E: ExtensionField, T: Transport> {
    node_id: NodeId,
    prover: LayerProver<E>,
    transport: T,
    
    // 缓存 forward pass 数据用于 backward
    cached_step_data: Option<StepData<Element, E>>,
}

impl<E, T> DistributedNode<E, T> {
    /// 初始化节点
    pub async fn init(config: NodeConfig, transport: T) -> Result<Self>;
    
    /// 运行 Forward Pass
    pub async fn run_forward(&mut self) -> Result<()> {
        // 1. 接收来自前一节点的输入
        let input_msg = self.transport.receive(self.node_id - 1)?;
        
        // 2. 本地推理
        let output_msg = self.prover.infer(input_msg.tensors)?;
        
        // 3. 缓存数据用于后续证明
        self.cached_step_data = Some(...);
        
        // 4. 发送到下一节点
        self.transport.send(self.node_id + 1, output_msg)?;
    }
    
    /// 运行 Backward Pass  
    pub async fn run_backward(&mut self) -> Result<()> {
        // 1. 接收来自后一节点的 claim
        let backward_msg = self.transport.receive(self.node_id + 1)?;
        
        // 2. 本地生成证明
        let proof_msg = self.prover.prove(
            backward_msg.claims,
            self.cached_step_data.as_ref().unwrap(),
        )?;
        
        // 3. 发送到前一节点
        self.transport.send(self.node_id - 1, proof_msg)?;
    }
}
```

#### 5.2 协调器实现
```rust
pub struct Coordinator<E: ExtensionField> {
    nodes: Vec<NodeId>,
    transport: Box<dyn Transport>,
    collector: ProofCollector<E>,
}

impl<E> Coordinator<E> {
    /// 初始化所有节点
    pub async fn initialize_network(&mut self, model: &ProvableModel) -> Result<()>;
    
    /// 协调 Forward Pass
    pub async fn coordinate_forward(&mut self, input: Vec<Tensor<Element>>) -> Result<Vec<Tensor<Element>>>;
    
    /// 协调 Backward Pass  
    pub async fn coordinate_backward(&mut self) -> Result<Proof<E>>;
    
    /// 完整流程
    pub async fn prove_distributed(
        &mut self,
        model: &ProvableModel,
        input: Vec<Tensor<Element>>,
    ) -> Result<Proof<E>> {
        // 1. Forward pass
        let output = self.coordinate_forward(input).await?;
        
        // 2. Backward pass
        let proof = self.coordinate_backward().await?;
        
        // 3. 验证
        Ok(proof)
    }
}
```

---

---

## 📊 修订后的工作量估算

| 阶段 | 新增代码 | 修改现有 | 风险 | 阻塞关系 |
|------|---------|---------|------|---------|
| **Phase 0** | 100-150行 | 20-30行 | **极高** | 阻塞一切 |
| Phase 1 | 200-300行 | 0行 | 高 | 阻塞 Phase 2+ |
| Phase 2 | 300-400行 | 0行 | 中 | 阻塞 Phase 3+ |
| Phase 3 | 200-250行 | 0行 | 低 | - |
| Phase 4 | 400-500行 | 0行 | 中 | - |
| **总计** | **1200-1600行** | **20-30行** | **中等** | 严格顺序 |

**关键路径**: Phase 0 → Phase 1 → Phase 2 → (Phase 3 + Phase 4 可并行)

---

## 🚧 关键风险点（修订版）

### P0: Phase 0 失败 = 项目失败
**风险**: ConvData 序列化后证明不一致
**影响**: 如果 `test_convdata_roundtrip_preserves_proof` 失败，说明：
- 可能有隐藏的不可序列化状态
- 可能有浮点数/确定性问题
- 可能需要重新设计 ConvData

**缓解措施**:
1. ✅ 先序列化所有字段（不优化）
2. ✅ 用 bincode（确定性格式）
3. ✅ 逐字段验证序列化/反序列化
4. ❌ 不要跳过这一步直接做分布式

### P1: Transcript 确定性（Phase 1）
**风险**: 分层 prove 和单机 prove 的 transcript 状态不同步
**检测**: `test_layerwise_proof_composition` 失败
**解决**: 
- 确保每层 prove 前 transcript 状态一致
- 记录 transcript 操作日志对比
- 必要时重构 Transcript API

### P2: ConvData 大小（Phase 2）
**风险**: 每层 2-3MB，网络传输可能成瓶颈
**当前方案**: 先全部传输，Phase 2+ 再优化
**优化选项**:
- 压缩（zstd/lz4）
- 只传输 `prod` + `output`（最小必要集）
- 流式传输

---

## ✅ 立即行动计划

### 当前状态
- ✅ 已明确 Phase 0 为第一优先级
- ⚠️ 等待指令开始实施

### 第一步（Phase 0）
**仅做三件事**:
1. 为 `ConvData<E>` 添加 `Serialize + Deserialize`（~20行）
2. 为 `LayerOut` 和 `StepData` 确认序列化支持（~10行）
3. 编写 `test_convdata_roundtrip_preserves_proof` 测试（~80行）

**不做的事**:
- ❌ 不定义 ForwardMessage / BackwardMessage
- ❌ 不创建 Transport / Node / Coordinator
- ❌ 不碰 Transcript
- ❌ 不优化序列化大小

**成功标准**: 测试通过，证明字节级一致

---

## 📋 待确认

**请确认是否开始 Phase 0？**
- [ ] 同意先做 Phase 0（序列化 + roundtrip 测试）
- [ ] 同意不跳过任何阶段
- [ ] 同意用 `assert_eq!(proof1, proof2)` 作为成功标准

**确认后立即开始实施！**
