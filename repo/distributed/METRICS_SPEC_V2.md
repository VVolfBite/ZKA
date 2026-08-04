# 分布式证明指标口径说明 V2

本文档定义论文中使用的指标口径，特别强调网络指标只统计 B/C，不统计 A。

## 网络统计口径：A/B/C 定义

### A = StageProveTaskPayload（推理残留同步）

**定义：**
- 消息类型：`Message::StageProveTaskPayload`
- 内容：推理残留同步数据
  - `layer_ctx`: 层上下文数据
  - `input`: 输入张量
  - `output`: 输出张量
  - `dense_layer_data`: Dense 层权重（如果适用）
  - `conv_layer_data`: Convolution 层权重（如果适用）
  - `unpadded_output_shape`: 未填充输出形状
  - `conv_data`: Convolution 相关数据（FFT 等）

**统计规则：**
- ❌ **不统计** `bytes`：不计算 `network_bytes_A`
- ❌ **不统计** `time`：不计算 `network_ser_ms_A`
- **原因**：A 阶段是"模拟分布式推理残留"，属于推理阶段的数据同步，不属于 ZK 证明协议的额外网络开销

### B = ExecuteProveTask（证明协议额外交互）

**定义：**
- 消息类型：`Message::ExecuteProveTask`
- 内容：证明协议额外交互数据
  - `last_claim`: 上一个 claim（小数据）
  - `task_id`, `node_id`, `previous_node_id`: 控制信息

**统计规则：**
- ✅ **统计** `network_bytes_B`：计算 B 消息的序列化字节数
- ✅ **统计** `network_ser_ms_B`：计算 B 消息的序列化时间（master 端序列化 `last_claim` 的时间）

### C = ProveTaskResult（证明协议额外交互）

**定义：**
- 消息类型：`Message::ProveTaskResult`
- 内容：证明协议额外交互数据
  - `intermediate_data`: 中间证明数据 **【不统计，排除】**
  - `new_claim`: 新的 claim **【统计，协议开销】**
  - `commit_claims`: commit claims **【统计，协议开销】**
  - `witness_claims`: witness claims **【统计，协议开销】**
  - `task_id`, `node_id`, `layer_type`, `success`, `error`: 控制信息 **【统计，协议开销】**

**统计规则：**
- ✅ **统计** `network_bytes_C`：计算 C 消息的**协议额外开销字节数**（frame_len_bytes - intermediate_data.len()）
  - **明确排除** `intermediate_data` 的字节数（这是推理残留数据，不是协议开销）
  - 只统计协议控制信息：new_claim + commit_claims + witness_claims + 控制字段
- ✅ **统计** `network_ser_ms_C`：计算 C 消息的**协议字段序列化时间**（worker 端序列化协议字段的时间）
  - **明确排除** `intermediate_data` 的序列化时间（来自 worker_ser_ms 字段，且 worker_ser_ms 不包含 intermediate_data 序列化时间）

## 网络指标汇总

### 总网络字节数

```
network_bytes_total = network_bytes_B + network_bytes_C
```

**明确说明：**
- 不包含 A 阶段的任何字节数
- 不包含 roundtrip 等待时间
- 不包含网络传输等待时间
- 只包含 B/C 消息的序列化字节数

### 总网络序列化时间

```
network_ser_ms_total = network_ser_ms_B + network_ser_ms_C
```

**明确说明：**
- 不包含 A 阶段的任何序列化时间
- 不包含 roundtrip 等待时间
- 不包含网络传输等待时间
- 只包含 B/C 消息的序列化时间（master 端序列化 B，worker 端序列化 C）

## 计算指标（prove/verify）

### 端到端指标

- `e2e_master_compute_ms`: Master 端总计算时间（包括 ZK 初始化、per-layer finalize、proof finalize）
- `e2e_worker_compute_ms`: Worker 端总计算时间（所有层的 worker compute 时间之和）
- `e2e_peak_mem_bytes`: 峰值内存使用（master 和 worker 的最大值）

### 逐层指标

- `layer_master_compute_ms`: 单层 Master 端计算时间（finalize 时间）
- `layer_worker_compute_ms`: 单层 Worker 端计算时间（纯计算，不含 I/O）
- `layer_peak_mem_bytes`: 单层峰值内存使用

### 证明与验证指标

- `proof_size_bytes`: 最终证明大小（字节）
- `verify_time_ms`: 验证时间（毫秒）

## Local vs Distributed 导出字段

### Local 模式

- 仅填写 `master_*` 相关字段：
  - `e2e_master_compute_ms`
  - `layer_master_compute_ms`
  - `e2e_peak_mem_bytes`（master 内存）
  - `layer_peak_mem_bytes`（master 内存）
  - `proof_size_bytes`
  - `verify_time_ms`
- `worker_*` 字段设为 `0` 或 `None`：
  - `e2e_worker_compute_ms = 0`
  - `layer_worker_compute_ms = 0`
  - `network_bytes_B = 0`
  - `network_bytes_C = 0`
  - `network_ser_ms_B = 0`
  - `network_ser_ms_C = 0`

### Distributed 模式

- 填写所有字段：
  - `e2e_master_compute_ms` 和 `e2e_worker_compute_ms`
  - `layer_master_compute_ms` 和 `layer_worker_compute_ms`
  - `network_bytes_B` 和 `network_bytes_C`
  - `network_ser_ms_B` 和 `network_ser_ms_C`
  - `e2e_peak_mem_bytes`（master 和 worker 的最大值）
  - `layer_peak_mem_bytes`（master 和 worker 的最大值）
  - `proof_size_bytes`
  - `verify_time_ms`

## 论文主结果使用的指标

### 网络开销指标（仅 B/C）

- `network_bytes_total = network_bytes_B + network_bytes_C`
- `network_ser_ms_total = network_ser_ms_B + network_ser_ms_C`

### 计算时间指标

- `e2e_master_compute_ms`: Master 端总计算时间
- `e2e_worker_compute_ms`: Worker 端总计算时间
- `layer_master_compute_ms`: 逐层 Master 计算时间
- `layer_worker_compute_ms`: 逐层 Worker 计算时间

### 内存指标

- `e2e_peak_mem_bytes`: 端到端峰值内存
- `layer_peak_mem_bytes`: 逐层峰值内存

### 证明与验证指标

- `proof_size_bytes`: 证明大小
- `verify_time_ms`: 验证时间

## 不使用的指标（Legacy）

以下指标在论文主结果中**不使用**，后续将移除或改为 debug 导出：

- `roundtrip_ms`: 往返时间（包含等待，不纯网络）
- `network_transmission_ms`: 网络传输时间（derived，不直接测量）
- `estimated_*`: 任何 estimated 前缀的指标
- A 阶段相关的所有字节和时间指标

**说明：**
- 这些字段在代码中可能仍然存在（向后兼容）
- 论文分析时忽略这些列
- 未来版本将移除或标记为 debug-only
