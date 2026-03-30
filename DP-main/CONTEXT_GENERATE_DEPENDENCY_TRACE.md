# Context::generate 完整依赖追踪

## 代码流程（逐行分析）

```rust
pub fn generate(
    model: &ProvableModel<Element>,
    input_shapes: Option<Vec<Vec<usize>>>,
) -> anyhow::Result<Self> {
    // ============ 第 1 部分：初始化 ============
    let tables = BTreeSet::new();
    let input_shapes = if let Some(shape) = input_shapes {
        shape
    } else {
        model.input_shapes.clone()  // 🔴 依赖 1：model.input_shapes
    };
    let mut ctx_aux = ContextAux {
        tables,
        last_output_shape: input_shapes.clone(),
    };
    let mut step_infos = HashMap::new();
    let mut shapes: HashMap<u64, Vec<Vec<usize>>> = HashMap::new();
    
    // ============ 第 2 部分：核心循环（逐 node）============
    for (id, node) in model.to_forward_iterator() {  // 🔴 依赖 2：model.to_forward_iterator()
        // 这里 node 是 &ProvableNode<Element>
        // 包含：
        // - node.inputs: Vec<Edge>       🔴 依赖 3a
        // - node.outputs: Vec<Edge>      🔴 依赖 3b
        // - node.operation: Layer<Element> 🔴 依赖 3c
        
        // 计算这个 node 的输入 shapes
        let node_input_shapes = node
            .inputs
            .iter()
            .map(|edge| {
                Ok(if let Some(node_id) = &edge.node {
                    // 从前面 node 的输出 shape
                    let node_shapes = shapes.get(node_id).ok_or(...)?;
                    node_shapes[edge.index].clone()
                } else {
                    // 从模型输入
                    input_shapes[edge.index].clone()
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        
        ctx_aux.last_output_shape = node_input_shapes;
        
        // 🔴 核心依赖 4：每个 layer 的 step_info 方法
        // Conv::step_info() 或 Dense::step_info() 等
        // 每个 layer 都会：
        // - 读取 ctx_aux（包含 tables、输入 shapes）
        // - 可能更新 tables（比如 ReLU 添加 TableType::Lookup）
        // - 返回该 layer 的 LayerCtx<E>
        let (info, new_aux) = node.step_info(id as PolyID, ctx_aux)?;
        
        step_infos.insert(id, NodeCtx {
            inputs: node.inputs.clone(),        // 🔴 依赖 3a
            outputs: node.outputs.clone(),      // 🔴 依赖 3b
            ctx: info,                          // LayerCtx<E> 生成结果
        });
        
        ctx_aux = new_aux;  // 累积表信息
        shapes.insert(id, ctx_aux.last_output_shape.clone());  // 记录输出 shape
    }

    // ============ 第 3 部分：权重 commitment ============
    let commit_ctx = precommit::Context::generate_from_model(model)
        .context("can't generate context for commitment part")?;
    // 这里调用：
    // model.provable_nodes()
    //   .flat_map(|(id, l)| l.operation.commit_info(*id))  // 🔴 依赖 5
    //   .flatten()
    //   .collect_vec()
    // 提取所有 layer 的权重信息：
    // - Conv: kernel poly_id + bias poly_id
    // - Dense: matrix poly_id + bias poly_id
    // - ReLU/Pooling: 没有权重

    // ============ 第 4 部分：Lookup context ============
    let lookup_ctx = LookupContext::new(&ctx_aux.tables);
    // 🔴 依赖 6：ctx_aux.tables 累积的所有 table types

    Ok(Self {
        steps_info: ModelCtx { nodes: step_infos },
        weights: commit_ctx,
        lookup: lookup_ctx,
        unpadded_input_shapes: model.unpadded_input_shapes(),  // 🔴 依赖 7
    })
}
```

---

## 🔴 关键依赖总结表

| # | 依赖源 | 何时读取 | 用途 | 是否全局 | 能否 per-step 切分 |
|---|--------|---------|------|---------|------------------|
| 1 | `model.input_shapes` | 初始化 | 第一个 node 的输入 shape | ✅ 全局 | ❌ 必须全局 |
| 2 | `model.to_forward_iterator()` | 循环 | 遍历所有 nodes | ✅ 全局 | ✅ 可以，但需要 node id 和 Edge 信息 |
| 3a | `node.inputs: Vec<Edge>` | 循环内 | 链接前序 nodes | ❌ step-local | ✅ step 内可读取 |
| 3b | `node.outputs: Vec<Edge>` | 循环内 | 链接后序 nodes | ❌ step-local | ✅ step 内可读取 |
| 3c | `node.operation: Layer<Element>` | 循环内 | 调用 layer 的 step_info | ❌ step-local | ✅ step 内可读取 |
| 4 | `node.step_info(id, ctx_aux)` | 循环内 | 生成 LayerCtx<E> | ❌ step-local | ✅ step 内执行 |
| 5 | `layer.commit_info(id)` | 第 3 部分 | 提取权重 poly_id 列表 | ✅ 全局 | ⚠️ 可按需切分 |
| 6 | `ctx_aux.tables` | 第 4 部分 | 创建 lookup context | ✅ 全局 | ⚠️ 需要按 table type 切分 |
| 7 | `model.unpadded_input_shapes()` | 返回 | 存储原始输入 shape | ✅ 全局 | ❌ 必须全局 |

---

## 🎯 隐含的**顺序依赖**

### 问题 1：Shape 计算的顺序依赖

```
Step 0 的 shapes → Step 1 的输入 shape 依赖 Step 0 的输出 shape
```

**当前实现**：
```rust
for (id, node) in model.to_forward_iterator() {
    // 必须前序执行才能知道 node.inputs 的 shape
}
```

**Step-level 的冲击**：
- ❌ 不能随意跳跃执行 step，必须按顺序
- ✅ 但可以预先计算 `all_shapes: HashMap<NodeId, Vec<Vec<usize>>>`
- 如果有了 `all_shapes`，就可以独立生成每个 step 的 context

### 问题 2：Tables 的累积依赖

```rust
ctx_aux.tables.insert(TableType::Range);  // ReLU 添加
ctx_aux.tables.insert(TableType::Range);  // Pooling 添加
// 最后 lookup_ctx = LookupContext::new(&ctx_aux.tables)
```

**当前实现**：
- tables 是全模型级别的
- 但每个 layer 只用到其中一部分

**Step-level 的冲击**：
- ❌ 无法提前知道一个 step 需要哪些 tables
- ✅ 但可以在初始化时扫一遍，生成 `step_table_map: HashMap<NodeId, Vec<TableType>>`

---

## 📊 对 prove_step 设计的直接影响

### 要让 prove_step 工作，必须提供：

```rust
pub fn prove_step(
    &mut self,
    node_id: NodeId,
    step: &InferenceStep<E, E>,
    
    // 1️⃣ 这个 step 的完整 context（来自原始 Context）
    step_ctx: &StepCtx<E>,
    
    // 2️⃣ 如果这个 step 有权重，需要 weights 的 commitment
    step_weights: Option<&WeightsSlice<E>>,
    
    // 3️⃣ 如果这个 step 用 lookup，需要该 table 的信息
    step_lookup: Option<&LookupSlice<E>>,
    
    // 4️⃣ Node 之间的连接信息（输入来自哪个 step 的输出）
    input_claims: Vec<Claim<E>>,  // 前序 step 的输出 claims
    
) -> anyhow::Result<Vec<Claim<E>>>
```

### 关键观察：

1. **全局状态必须传入**：
   - `StepCtx` 包含 PolyID（但这些 ID 是相对于全 commitment 的）
   - `WeightsSlice` 包含该 layer 的权重在全 commitment 中的索引
   - `LookupSlice` 包含该 layer 用到的 tables

2. **Step 的内部逻辑可以完全独立**：
   - 调用 `layer.prove_step(prover, last_claim, input, output, ctx)`
   - 不需要知道其他 step 的存在

3. **唯一的全局约束**：
   - Transcript 是共享的（顺序很重要）
   - Claim 需要按正确的顺序传递

---

## 🚀 下一步：应该预先计算什么

在调用 `prove_step` 之前，应该提前执行一次"Context 的静态分析"：

```rust
pub struct ContextAnalysis {
    // 所有 node 的输入/输出 shape
    pub all_shapes: HashMap<NodeId, (Vec<Vec<usize>>, Vec<Vec<usize>>)>,
    
    // 每个 step 需要的 tables
    pub step_tables: HashMap<NodeId, Vec<TableType>>,
    
    // 每个 step 的权重 PolyID
    pub step_weights: HashMap<NodeId, Vec<PolyID>>,
}
```

这样，`prove_step(node_id)` 就可以从 `ContextAnalysis` 中快速查询，而不需要重新遍历整个模型。

