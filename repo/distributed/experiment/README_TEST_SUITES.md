# ZKML 测试套件配置文件说明

## 📋 配置文件列表

### 1. 完整测试套件（推荐）
**文件**: `suite_all_45models_full.yaml`

- **包含**: 全部 45 个模型（5 families × 9 codes）
- **测试数**: 90 个实验
  - 45 个等价测试（每个模型 1 次）
  - 45 个性能测试（每个模型 1 次，内部 repeat=3）
- **Worker数**: 3 个
- **模式**: 全部使用 `both` 模式

**使用场景**: 一次性运行所有模型的完整测试

### 2. 按家族分类的测试套件

#### 2.1 MNIST MLP 家族
**文件**: `suite_mnist_mlp_9codes.yaml`
- **模型**: S, M, L, ES, EM, EL, WS, WM, WL (9个)
- **测试数**: 18 个实验（9×2）

#### 2.2 MNIST CNN (LeNet) 家族
**文件**: `suite_mnist_cnn_9codes.yaml`
- **模型**: S, M, L, ES, EM, EL, WS, WM, WL (9个)
- **测试数**: 18 个实验（9×2）

#### 2.3 CIFAR CNN 家族
**文件**: `suite_cifar_cnn_9codes.yaml`
- **模型**: S, M, L, ES, EM, EL, WS, WM, WL (9个)
- **测试数**: 18 个实验（9×2）

#### 2.4 CIFAR VGG 家族
**文件**: `suite_cifar_vgg_9codes.yaml`
- **模型**: S, M, L, ES, EM, EL, WS, WM, WL (9个)
- **测试数**: 18 个实验（9×2）

#### 2.5 CIFAR AlexNet 家族
**文件**: `suite_cifar_alexnet_9codes.yaml`
- **模型**: S, M, L, ES, EM, EL, WS, WM, WL (9个)
- **测试数**: 18 个实验（9×2）

**使用场景**: 单独测试某个模型家族

## 🎯 模型代码说明

每个家族包含 9 个模型代码：

| 代码 | 说明 | 变化维度 |
|------|------|----------|
| **S** | Small - 基础小模型 | 基准 |
| **M** | Medium - 基础中模型 | 基准 |
| **L** | Large - 基础大模型 | 基准 |
| **ES** | Extended Small - 深度扩展小模型 | 深度×2 |
| **EM** | Extended Medium - 深度扩展中模型 | 深度×2 |
| **EL** | Extended Large - 深度扩展大模型 | 深度×2 |
| **WS** | Wide Small - 宽度扩展小模型 | 宽度×2 |
| **WM** | Wide Medium - 宽度扩展中模型 | 宽度×2 |
| **WL** | Wide Large - 宽度扩展大模型 | 宽度×2 |

## 🚀 使用方法

### 方法 1: 运行完整测试套件

```bash
# 启动 Master
zkml-master --suite src/distributed/experiment/suite_all_45models_full.yaml

# 启动 3 个 Worker（在不同终端）
# Terminal 1
zkml-worker --suite src/distributed/experiment/suite_all_45models_full.yaml

# Terminal 2
zkml-worker --suite src/distributed/experiment/suite_all_45models_full.yaml

# Terminal 3
zkml-worker --suite src/distributed/experiment/suite_all_45models_full.yaml
```

### 方法 2: 运行单个家族测试

```bash
# 例如：只测试 MNIST MLP 家族
zkml-master --suite src/distributed/experiment/suite_mnist_mlp_9codes.yaml

# 启动 3 个 Worker
zkml-worker --suite src/distributed/experiment/suite_mnist_mlp_9codes.yaml
# (重复 3 次)
```

## 📊 测试统计

### 总体统计
- **总配置文件**: 6 个（1 个完整 + 5 个家族）
- **总模型数**: 45 个
- **总实验数**: 90 个
- **等价测试**: 45 次
- **性能测试**: 135 次（45 模型 × 3 重复）

### 按家族统计
| 家族 | 模型数 | 实验数 | 模型类型 |
|------|--------|--------|----------|
| MNIST MLP | 9 | 18 | MLP |
| MNIST CNN | 9 | 18 | CNN |
| CIFAR CNN | 9 | 18 | CNN |
| CIFAR VGG | 9 | 18 | CNN |
| CIFAR AlexNet | 9 | 18 | CNN |

## ⚙️ 配置详情

### 通用配置
- **Worker数量**: 3 个
- **测试模式**: `both`（本地 + 分布式）
- **超时设置**:
  - worker_register_s: 120
  - stage_ack_s: 120
  - execute_result_s: 600

### 集群配置
- **Master**: 127.0.0.1:43111
- **Worker 1**: 127.0.0.1:43121
- **Worker 2**: 127.0.0.1:43122
- **Worker 3**: 127.0.0.1:43123

### 模型路径
所有模型位于: `assets/models/`

## 🔍 验证工具

### verify_suite.py
用于验证配置文件的完整性和正确性

```bash
cd src/distributed/experiment
python verify_suite.py
```

输出包括：
- Suite 名称和配置
- 实验数统计
- 模型家族分布
- 测试完整性验证

## 📝 注意事项

1. **模型路径**: 所有配置文件使用相对路径 `assets/models/`，确保从项目根目录运行
2. **Worker数量**: 所有测试配置为 3 个 worker，需要同时启动 3 个 worker 进程
3. **端口配置**: 使用 localhost 端口 43111-43123，确保端口未被占用
4. **性能测试**: 每个性能测试内部 repeat=3，实际会运行 3 次取平均值

## 🎉 快速开始

最简单的测试方式：

```bash
# 1. 运行完整测试套件
zkml-master --suite src/distributed/experiment/suite_all_45models_full.yaml

# 2. 在 3 个不同终端启动 worker
zkml-worker --suite src/distributed/experiment/suite_all_45models_full.yaml
```

这将自动运行所有 45 个模型的 90 个测试实验！

