# Context 依赖关系完整分析 (Phase 1 规划文档)

## 当前状态

```rust
pub struct Context<E: ExtensionField> {
    pub steps_info: ModelCtx<E>,                    // HashMap<NodeId, NodeCtx<E>>
    pub weights: precommit::Context<E>,             // 全模型 commitment
    pub lookup: LookupContext,                      // 所有 lookup tables
    pub unpadded_input_shapes: Vec<Vec<usize>>,    // 模型初始输入
}
```

---

## 📋 Context 字段依赖表

| Context 字段 | Conv | ReLU | Pooling | Dense | Requant | 说明 |
|-------------|------|------|---------|-------|---------|------|
| **steps_info** | ✅ | ✅ | ✅ | ✅ | ✅ | 每个 layer 都需要自己的 LayerCtx |
| **weights** | ✅ | ❌ | ❌ | ✅ | ❌ | 只有参数化 layer 需要 |
| **lookup** | ❌ | ✅ | ❌ | ❌ | ✅ | 只有 Activation/Requant 用 lookup table |
| **unpadded_input_shapes** | ❌ | ❌ | ❌ | ❌ | ❌ | 只在 verifier IO 初始化时用 |

---

## 🔍 详细依赖分析

### 1. **steps_info: ModelCtx<E>**

```rust
pub struct ModelCtx<E> {
    pub nodes: HashMap<NodeId, NodeCtx<E>>
    // 每个 node 有独立的 NodeCtx
}

pub struct NodeCtx<E> {
    pub inputs: Vec<Edge>,
    pub outputs: Vec<Edge>,
    pub ctx: LayerCtx<E>,  // Conv/Dense/ReLU 各有不同的 LayerCtx
}
```

**使用场景**：

#### Conv2D
```rust
// 在 convolution.rs 中：
impl<E> ProveInfo<E> for Convolution<Element> {
    fn step_info(&self, id: PolyID, mut aux: ContextAux) -> Result<(LayerCtx<E>, ContextAux)> {
        let conv_info = LayerCtx::Convolution(ConvCtx {
            poly_id,                           // ✅ 权重多项式 ID
            bias_poly_id,
            filter_size,
            padded_filter_shape,
            delegation_fft,                    // ✅ FFT 委托证明信息
            delegation_ifft,
            fft_aux,
            ifft_aux,
            hadamard,
            ...
        });
    }
}
```

#### ReLU
```rust
// 在 activation.rs 中：
impl<E> ProveInfo<E> for Activation {
    fn step_info(&self, id: PolyID, mut aux: ContextAux) -> Result<(LayerCtx<E>, ContextAux)> {
        let activation_info = LayerCtx::Activation(ActivationCtx {
            poly_id,           // ✅ lookup table ID
            num_vars,
            table_commitment,
        });
    }
}
```

#### Pooling
```rust
// 在 pooling.rs 中：
impl<E> ProveInfo<E> for Pooling {
    fn step_info(&self, id: PolyID, mut aux: ContextAux) -> Result<(LayerCtx<E>, ContextAux)> {
        let pool_info = LayerCtx::Pooling(PoolingCtx {
            poolinfo: { kernel_size: 2, stride: 2 },  // ✅ 从 layer 定义获取，不需要全局状态
        });
    }
}
```

**结论**：
- ✅ **可以切片**：每个 node 可以独立生成 `NodeCtx`
- ✅ **不是全局依赖**：不需要"遍历所有 node"才能生成单个 node 的 ctx
- ⚠️ **隐含问题**：`node.step_info()` 需要 shape 信息，这依赖于"前序 node 的输出"

---

### 2. **weights: precommit::Context<E>**

```rust
pub struct precommit::Context<E> {
    commitment: CommitmentWithWitness,   // 单个大 commitment
    polys: DenseMultilinearExtension<E>, // 所有权重拼接
    poly_info: HashMap<PolyID, (usize, usize)>,
    // PolyID → (在拼接向量中的索引, 长度)
}
```

**生成方式**：
```rust
// 在 Context::generate 中：
let commit_ctx = precommit::Context::generate_from_model(model)?;

// 而 generate_from_model 做的是：
pub fn generate_from_model(m: &ProvableModel<Element>) -> Result<Self> {
    Self::generate(
        m.provable_nodes()
            .flat_map(|(id, l)| l.operation.commit_info(*id))  // ✅ 全模型遍历
            .flatten()
            .collect_vec(),
    )
}
```

**各 layer 的使用**：

#### Conv 的使用
```rust
// 在 prove_convolution_step 中：
prover.commit_prover.add_claim(
    info.poly_id,                   // ✅ Conv 权重 ID
    Claim::new(weights_point, y_weights),
)?;
```

#### Dense 的使用
```rust
// 在 prove_dense_step 中：
prover.commit_prover.add_claim(
    info.matrix_poly_id,            // ✅ Dense 矩阵 ID
    Claim::new(r, result),
)?;
```

#### ReLU 的使用
```rust
// 在 ReLU 中：
// ❌ 不使用 weights context
```

#### Pooling 的使用
```rust
// 在 Pooling 中：
// ❌ 不使用 weights context
```

#### Requant 的使用
```rust
// 在 prove_requant_step 中：
// ❌ 不使用 weights context（只用 lookup）
```

**关键问题**：

🚨 **poly_info 的全局索引问题**

```rust
// 现在的逻辑：
poly_info: HashMap<PolyID, (usize, usize)> = {
    1: (0, 27),        // Conv kernel [1,1,3,3]
    2: (27, 1),        // Conv bias [1]
    3: (28, 100),      // Dense weight [10,10]
    4: (128, 10),      // Dense bias [10]
}

// 如果只 prove Conv：
// - Conv 只需要 poly_id=1,2
// - 但 poly_info 中包含所有 4 个
// - 且索引 (0, 27) 是基于"所有权重 concatenate"后的位置
```

**结论**：
- ❌ **不能直接切片**：`poly_info` 的索引是全局的
- ❌ **全局依赖**：必须一次性 commit 所有权重
- ✅ **但可以修复**：我们需要 `WeightsSlice { only_needed_polys }`

---

### 3. **lookup: LookupContext**

```rust
pub struct LookupContext {
    tables: HashMap<TableType, TableCtx<E>>,
    // TableType 包括: ReLU, Quant, etc.
}
```

**生成方式**：
```rust
// 在 Context::generate 中：
for (id, node) in model.to_forward_iterator() {
    let (info, new_aux) = node.step_info(id, ctx_aux)?;
    ctx_aux = new_aux;  // 👈 tables 被添加到 ctx_aux
}

let lookup_ctx = LookupContext::new(&ctx_aux.tables);  // 👈 全模型的 tables
```

**各 layer 的使用**：

```rust
// Conv: ❌
// ReLU: ✅ 需要 ReLU lookup table
// Pooling: ❌
// Dense: ❌
// Requant: ✅ 需要 Quant lookup table
```

**结论**：
- ✅ **表 commitment 是全局的**（这是对的）
- ❌ **但 step 只用自己的 table**
- 🔧 **修复方案**：`step_lookup_tables: HashMap<TableType, &TableCtx>`

---

### 4. **unpadded_input_shapes**

```rust
pub unpadded_input_shapes: Vec<Vec<usize>>,
```

**使用场景**：
```rust
// 在 verifier.rs 中：
let shapes: ShapeTable = ctx.to_shape_table()?;  // 用于初始化验证器
```

**各 layer 是否需要**：
- ✅ Verifier 需要（但只在最开始）
- ❌ Prover 不需要
- ❌ Step-level proving 不需要（只需要该 step 的 input/output shape）

**结论**：
- ❌ **不属于 proving context**
- ✅ **应该移到 VerifierIO**

---

## 🎯 现在该做什么（超具体）

### 第一步：创建依赖表（我已经做了👆）

结论表：

| 字段 | 是否全局 | 是否 step-local | 如何修复 |
|------|----------|-----------------|---------|
| `steps_info` | ❌ | ✅ | ✅ 已经是 HashMap，可切片 |
| `weights` | ✅ | ❌ | 需要 `WeightsSlice` |
| `lookup` | ✅ (表) / ❌ (哪个表) | 半 | 需要 `step_lookup_ids` |
| `unpadded_input_shapes` | ✅ | ❌ | 移出 Context，放进 VerifierIO |

---

### 第二步：确定 prove_step 的 signature（推导而来，不是设计）

基于上面的分析，prove_step 应该是：

```rust
pub fn prove_step(
    &mut self,
    node_id: NodeId,
    step: &InferenceStep<E, E>,
    step_ctx: &StepCtx<E>,                    // ✅ 单个 node 的 context
    step_weights: Option<&WeightsSlice<E>>,   // ✅ 该 node 需要的权重
    step_lookup: Option<&LookupSlice<E>>,     // ✅ 该 node 需要的 lookup
) -> anyhow::Result<Claim<E>> {
    // ...
}
```

---

## ✅ 你现在要做的具体行动（不是抽象的）

1. **画一张表**（我已经画了）
2. **找出 weights 被添加 claim 的所有位置**
   ```bash
   grep -n "add_claim.*poly_id" zkml/src/layers/*.rs
   ```
3. **找出 lookup 被使用的所有位置**
   ```bash
   grep -n "lookup" zkml/src/iop/prover.rs
   ```
4. **找出 transcript 在哪些地方被写入全局信息**
   ```bash
   grep -n "write_to_transcript\|append" zkml/src/iop/context.rs
   ```

然后我们就能看清：**到底是什么阻止了 prove_step 的独立化**

要不要我现在做这三个搜索？
