# 模型代号映射表与使用说明

## 型号代号映射

| 代号 | 基准 | 深度倍率 | 宽度倍率 | 说明 |
|------|------|----------|----------|------|
| **S** | S | 1 | 1 | 基准版本（小） |
| **M** | M | 1 | 1 | 基准版本（中） |
| **L** | L | 1 | 1 | 基准版本（大） |
| **ES** | S | 2 | 1 | 深度扩展（层数×2） |
| **EM** | M | 2 | 1 | 深度扩展（层数×2） |
| **EL** | L | 2 | 1 | 深度扩展（层数×2） |
| **WS** | S | 1 | 2 | 宽度扩展（通道×2） |
| **WM** | M | 1 | 2 | 宽度扩展（通道×2） |
| **WL** | L | 1 | 2 | 宽度扩展（通道×2） |

## 快速使用

### 生成单个模型

```bash
# 基准版本
python gen_mnist_mlp.py --model S

# 深度扩展版本（层数×2）
python gen_mnist_mlp.py --model ES

# 宽度扩展版本（通道×2）
python gen_mnist_mlp.py --model WS
```

### 生成所有模型

```bash
# 生成所有 45 个模型（5 架构 × 9 型号）
pwsh gen_all_models_9codes.ps1
```

### 验证

```bash
# 运行验证脚本
python verify_9codes.py
```

## 关键保证

✅ **不改变模型内部结构** - Layer 类型与顺序完全不变  
✅ **不引入新的 Flatten** - 继续使用 Reshape  
✅ **不改变卷积超参** - kernel_size、padding、stride 保持不变  
✅ **兼容现有测试** - 可被现有 pipeline 直接加载  

## 实现方式

- **Extend（深度×2）**：重复主体 block/stage 序列
- **Width（宽度×2）**：对所有通道数/宽度参数×2

## 输出文件

```
src/distributed/asset/models/
├── mnist_mlp_S.onnx, mnist_mlp_M.onnx, mnist_mlp_L.onnx
├── mnist_mlp_ES.onnx, mnist_mlp_EM.onnx, mnist_mlp_EL.onnx
├── mnist_mlp_WS.onnx, mnist_mlp_WM.onnx, mnist_mlp_WL.onnx
└── ... (共 45 个模型)
```

## 详细文档

- 完整说明：`MODEL_CODES_REFACTOR.md`
- 重构总结：`REFACTOR_SUMMARY.md`

