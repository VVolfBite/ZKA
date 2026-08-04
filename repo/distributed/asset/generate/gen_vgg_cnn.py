# src/distributed/asset/generate/gen_cifar_vgg_tiny_nopad.py
"""
Generate CIFAR VGG-Tiny ONNX with NO padding, using Reshape not Flatten.

支持 9 个固定型号代号：S, M, L, ES, EM, EL, WS, WM, WL

Architecture: 2 Conv blocks + 2 FC layers
Input: 1x3x64x64 -> Conv(5x5) -> Pool -> Conv(5x5) -> Pool -> Reshape -> FC -> FC

Depth extension (ES/EM/EL): Repeat Conv+Relu within each block, but MaxPool only once per block.
Width extension (WS/WM/WL): Scale channels and FC dimensions by 2x.
"""
import argparse
from pathlib import Path
import os
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

# 导入统一配置模块
try:
    from model_config import parse_model_code, get_all_model_codes
except ImportError:
    print("ERROR: Cannot import model_config.py. Make sure it's in the same directory.", file=sys.stderr)
    sys.exit(1)


def make_conv(name, input_name, weight_name, bias_name, output_name, kernel_shape, pads, strides):
    return helper.make_node(
        'Conv',
        inputs=[input_name, weight_name, bias_name],
        outputs=[output_name],
        name=name,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )


def make_relu(name, input_name, output_name):
    return helper.make_node('Relu', inputs=[input_name], outputs=[output_name], name=name)


def make_maxpool(name, input_name, output_name, kernel_shape, pads, strides):
    return helper.make_node(
        'MaxPool',
        inputs=[input_name],
        outputs=[output_name],
        name=name,
        kernel_shape=kernel_shape,
        pads=pads,
        strides=strides,
    )


def make_reshape(name, input_name, shape_name, output_name):
    return helper.make_node('Reshape', inputs=[input_name, shape_name], outputs=[output_name], name=name)


def make_gemm(name, x, w, b, y):
    return helper.make_node(
        "Gemm",
        inputs=[x, w, b],
        outputs=[y],
        name=name,
        alpha=1.0,
        beta=1.0,
        transB=1,
    )


def main():
    ap = argparse.ArgumentParser(description="Generate CIFAR VGG-Tiny ONNX - 支持 9 个固定型号代号")
    ap.add_argument("--model", type=str, choices=get_all_model_codes(), 
                    help=f"Model code: {', '.join(get_all_model_codes())}")
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--out", type=str, help="Output path (default: auto-generated from model code)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.model:
        print("ERROR: --model is required. Choose from: " + ", ".join(get_all_model_codes()), file=sys.stderr)
        sys.exit(1)

    # 解析模型代号
    spec = parse_model_code(args.model)

    # 基准配置 (S/M/L)
    base_configs = {
        "S": {"c1": 32, "c2": 64, "fc": 128},
        "M": {"c1": 48, "c2": 96, "fc": 192},
        "L": {"c1": 64, "c2": 128, "fc": 256},
    }

    # 获取基准配置
    base_config = base_configs[spec.base_size]
    
    # 应用宽度倍率 (W* 版本通道×2)
    c1 = base_config["c1"] * spec.width_mult
    c2 = base_config["c2"] * spec.width_mult
    fc = base_config["fc"] * spec.width_mult

    # Auto-generate output path
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = Path(f"src/distributed/asset/models/cifar_vgg_tiny_nopad_{spec.code.value}.onnx")

    # Ensure output directory exists
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # VGG architecture (CIFAR family, 64x64 input):
    # Input: 1x3x64x64
    # Conv Block 1: Repeat Conv+Relu depth_mult times, then MaxPool once
    # Conv Block 2: Repeat Conv+Relu depth_mult times, then MaxPool once
    # Reshape -> FC -> FC

    nodes = []
    inits = []

    # Conv Block 1: 重复 Conv+Relu depth_mult 次，但 MaxPool 只做一次
    input_name = "input"
    for block_idx in range(spec.depth_mult):
        if block_idx == 0:
            in_ch = 3
            conv_name_prefix = "conv1"
        else:
            in_ch = c1
            conv_name_prefix = f"conv1_ext{block_idx}"
        
        out_name_c = f"C1_ext{block_idx}" if block_idx > 0 else "C1"
        out_name_r = f"R1_ext{block_idx}" if block_idx > 0 else "R1"
        
        w1 = rng.standard_normal((c1, in_ch, 5, 5), dtype=np.float32) * 0.02
        b1 = np.zeros((c1,), dtype=np.float32)
        inits.append(numpy_helper.from_array(w1, name=f"{conv_name_prefix}.weight"))
        inits.append(numpy_helper.from_array(b1, name=f"{conv_name_prefix}.bias"))
        nodes.append(make_conv(f"Conv1_b{block_idx}", input_name, f"{conv_name_prefix}.weight", f"{conv_name_prefix}.bias", out_name_c, 
                              kernel_shape=[5, 5], pads=[0, 0, 0, 0], strides=[1, 1]))
        nodes.append(make_relu(f"Relu1_b{block_idx}", out_name_c, out_name_r))
        
        input_name = out_name_r
    
    # 在所有 Conv Block 1 之后加一次 MaxPool
    last_r1 = input_name
    nodes.append(make_maxpool("MaxPool1", last_r1, "P1", kernel_shape=[2, 2], pads=[0, 0, 0, 0], strides=[2, 2]))

    # Conv Block 2: 重复 Conv+Relu depth_mult 次，但 MaxPool 只做一次
    input_name = "P1"
    for block_idx in range(spec.depth_mult):
        if block_idx == 0:
            in_ch = c1
            conv_name_prefix = "conv2"
        else:
            in_ch = c2
            conv_name_prefix = f"conv2_ext{block_idx}"
        
        out_name_c = f"C2_ext{block_idx}" if block_idx > 0 else "C2"
        out_name_r = f"R2_ext{block_idx}" if block_idx > 0 else "R2"
        
        w2 = rng.standard_normal((c2, in_ch, 5, 5), dtype=np.float32) * 0.02
        b2 = np.zeros((c2,), dtype=np.float32)
        inits.append(numpy_helper.from_array(w2, name=f"{conv_name_prefix}.weight"))
        inits.append(numpy_helper.from_array(b2, name=f"{conv_name_prefix}.bias"))
        nodes.append(make_conv(f"Conv2_b{block_idx}", input_name, f"{conv_name_prefix}.weight", f"{conv_name_prefix}.bias", out_name_c, 
                              kernel_shape=[5, 5], pads=[0, 0, 0, 0], strides=[1, 1]))
        nodes.append(make_relu(f"Relu2_b{block_idx}", out_name_c, out_name_r))
        
        input_name = out_name_r
    
    # 在所有 Conv Block 2 之后加一次 MaxPool
    last_r2 = input_name
    nodes.append(make_maxpool("MaxPool2", last_r2, "P2", kernel_shape=[2, 2], pads=[0, 0, 0, 0], strides=[2, 2]))

    # 动态计算 flatten 维度
    # 输入: 64x64
    # Conv1 (depth_mult次, k=5): 每次 -4
    # MaxPool1: /2
    # Conv2 (depth_mult次, k=5): 每次 -4
    # MaxPool2: /2
    h = 64
    for _ in range(spec.depth_mult):
        h = h - 4  # Conv k=5, pad=0: h - 5 + 1 = h - 4
    h = h // 2  # MaxPool
    for _ in range(spec.depth_mult):
        h = h - 4  # Conv k=5, pad=0
    h = h // 2  # MaxPool
    flat_dim = c2 * h * h
    
    # Reshape: flatten to (batch, flat_dim)
    reshape_shape = np.array([1, flat_dim], dtype=np.int64)
    inits.append(numpy_helper.from_array(reshape_shape, name="reshape_shape"))
    nodes.append(make_reshape("Reshape", "P2", "reshape_shape", "F"))

    # FC1: flat_dim -> fc
    w_fc1 = rng.standard_normal((fc, flat_dim), dtype=np.float32) * 0.02
    b_fc1 = np.zeros((fc,), dtype=np.float32)
    inits.append(numpy_helper.from_array(w_fc1, name="fc1.weight"))
    inits.append(numpy_helper.from_array(b_fc1, name="fc1.bias"))
    nodes.append(make_gemm("Gemm1", "F", "fc1.weight", "fc1.bias", "D1"))
    nodes.append(make_relu("Relu4", "D1", "R4"))

    # FC2 (output): fc -> 10
    w_fc2 = rng.standard_normal((10, fc), dtype=np.float32) * 0.02
    b_fc2 = np.zeros((10,), dtype=np.float32)
    inits.append(numpy_helper.from_array(w_fc2, name="fc2.weight"))
    inits.append(numpy_helper.from_array(b_fc2, name="fc2.bias"))
    nodes.append(make_gemm("Gemm_out", "R4", "fc2.weight", "fc2.bias", "output"))

    # Create graph
    graph = helper.make_graph(
        nodes,
        "cifar_vgg_tiny_nopad",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])],
        outputs=[helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])],
        initializer=inits,
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", args.opset)])
    onnx.checker.check_model(model)
    
    # Save
    onnx.save(model, str(out_path))
    
    # Check for external data files
    data_path = Path(str(out_path) + ".data")
    if data_path.exists():
        print(f"ERROR: External data file detected: {data_path}", file=sys.stderr)
        sys.exit(1)
    
    # Count params
    total_params = sum(np.prod(init.dims) for init in inits)
    
    print(f"✓ Saved: {out_path}")
    print(f"  Model: {spec.code.value} (base={spec.base_size}, depth_mult={spec.depth_mult}, width_mult={spec.width_mult})")
    print(f"  c1={c1}, c2={c2}, fc={fc}, Params: {total_params:,}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
