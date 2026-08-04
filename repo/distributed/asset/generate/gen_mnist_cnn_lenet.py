#!/usr/bin/env python3
"""
Generate MNIST CNN (LeNet-ish) ONNX with NO padding (pads=0), using Reshape not Flatten.

支持 9 个固定型号代号：S, M, L, ES, EM, EL, WS, WM, WL

Architecture (input 1x1x64x64 to support depth extension without dimension collapse):
Conv(1->6m,k3) -> Relu -> MaxPool2x2
Conv(6m->16m,k3) -> Relu -> MaxPool2x2
Reshape -> Gemm(flat -> 120m) -> Relu -> Gemm(120m -> 10)

Notes:
- Input is NCHW [1,1,64,64]. Larger input size allows depth extension (ES/EM/EL).
- All conv pads are 0 (required by zkml onnx_parse.rs)
- No external data (.data)
- Weight/bias names MUST contain "weight"/"bias" substring for onnx_parse.rs
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper, checker

# 导入统一配置模块
try:
    from model_config import parse_model_code, get_all_model_codes
except ImportError:
    print("ERROR: Cannot import model_config.py. Make sure it's in the same directory.", file=sys.stderr)
    sys.exit(1)


def check_no_external_data(out_path: Path):
    data_file = out_path.with_suffix(out_path.suffix + ".data")
    if data_file.exists():
        print(f"ERROR: External data detected: {data_file}", file=sys.stderr)
        sys.exit(1)


def add_conv_weight(inits, rng, name_w, name_b, out_ch, in_ch, k=3, scale=0.02):
    W = rng.normal(0, scale, size=(out_ch, in_ch, k, k)).astype(np.float32)
    B = np.zeros((out_ch,), dtype=np.float32)
    inits.append(numpy_helper.from_array(W, name=name_w))
    inits.append(numpy_helper.from_array(B, name=name_b))


def add_gemm_weight(inits, rng, name_w, name_b, out_dim, in_dim, scale=0.02):
    W = rng.normal(0, scale, size=(out_dim, in_dim)).astype(np.float32)
    B = np.zeros((out_dim,), dtype=np.float32)
    inits.append(numpy_helper.from_array(W, name=name_w))
    inits.append(numpy_helper.from_array(B, name=name_b))


def make_gemm(name, x, w_name, b_name, y):
    return helper.make_node("Gemm", inputs=[x, w_name, b_name], outputs=[y], name=name, transB=1)


def main():
    ap = argparse.ArgumentParser(description="Generate MNIST CNN ONNX - 支持 9 个固定型号代号")
    ap.add_argument("--model", type=str, choices=get_all_model_codes(), 
                    help=f"Model code: {', '.join(get_all_model_codes())}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, help="Output path (default: auto-generated from model code)")
    args = ap.parse_args()

    if not args.model:
        print("ERROR: --model is required. Choose from: " + ", ".join(get_all_model_codes()), file=sys.stderr)
        sys.exit(1)

    # 解析模型代号
    spec = parse_model_code(args.model)

    # 基准配置 (S/M/L)
    base_configs = {"S": {"m": 1}, "M": {"m": 2}, "L": {"m": 3}}

    # 获取基准配置
    base_config = base_configs[spec.base_size]
    
    # 应用宽度倍率 (W* 版本通道×2)
    m = base_config["m"] * spec.width_mult

    if m < 1:
        raise SystemExit("m must be >= 1")

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = Path(f"src/distributed/asset/models/mnist_cnn_lenet_{spec.code.value}.onnx")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 64, 64])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])

    inits = []
    nodes = []

    c1_out = 6 * m
    c2_out = 16 * m
    fc1_out = 120 * m

    # Conv Block 1: 主体序列开始
    # 深度扩展：重复 Conv+Relu，但只在最后加一次 MaxPool
    input_name = "input"
    for block_idx in range(spec.depth_mult):
        if block_idx == 0:
            in_ch = 1
            conv_name_prefix = "conv1"
        else:
            in_ch = c1_out
            conv_name_prefix = f"conv1_ext{block_idx}"
        
        out_name_c = f"c1_ext{block_idx}" if block_idx > 0 else "c1"
        out_name_r = f"r1_ext{block_idx}" if block_idx > 0 else "r1"
        
        add_conv_weight(inits, rng, f"{conv_name_prefix}.weight", f"{conv_name_prefix}.bias", c1_out, in_ch, k=3)
        nodes.append(helper.make_node("Conv", [input_name, f"{conv_name_prefix}.weight", f"{conv_name_prefix}.bias"], [out_name_c],
                                      name=f"Conv1_b{block_idx}", strides=[1,1], pads=[0,0,0,0], dilations=[1,1], kernel_shape=[3,3]))
        nodes.append(helper.make_node("Relu", [out_name_c], [out_name_r], name=f"Relu1_b{block_idx}"))
        
        input_name = out_name_r
    
    # 在所有 Conv Block 1 之后加一次 MaxPool
    last_r1 = input_name
    nodes.append(helper.make_node("MaxPool", [last_r1], ["p1"], name="Pool1",
                                  kernel_shape=[2,2], strides=[2,2], pads=[0,0,0,0]))

    # Conv Block 2: 主体序列
    input_name = "p1"
    for block_idx in range(spec.depth_mult):
        if block_idx == 0:
            in_ch = c1_out
            conv_name_prefix = "conv2"
        else:
            in_ch = c2_out
            conv_name_prefix = f"conv2_ext{block_idx}"
        
        out_name_c = f"c2_ext{block_idx}" if block_idx > 0 else "c2"
        out_name_r = f"r2_ext{block_idx}" if block_idx > 0 else "r2"
        
        add_conv_weight(inits, rng, f"{conv_name_prefix}.weight", f"{conv_name_prefix}.bias", c2_out, in_ch, k=3)
        nodes.append(helper.make_node("Conv", [input_name, f"{conv_name_prefix}.weight", f"{conv_name_prefix}.bias"], [out_name_c],
                                      name=f"Conv2_b{block_idx}", strides=[1,1], pads=[0,0,0,0], dilations=[1,1], kernel_shape=[3,3]))
        nodes.append(helper.make_node("Relu", [out_name_c], [out_name_r], name=f"Relu2_b{block_idx}"))
        
        input_name = out_name_r
    
    # 在所有 Conv Block 2 之后加一次 MaxPool
    last_r2 = input_name
    nodes.append(helper.make_node("MaxPool", [last_r2], ["p2"], name="Pool2",
                                  kernel_shape=[2,2], strides=[2,2], pads=[0,0,0,0]))

    # 动态计算 flatten 维度
    # 输入: 64x64
    # Conv1 (depth_mult次): 每次 -2 (k=3, pad=0)
    # MaxPool1: /2
    # Conv2 (depth_mult次): 每次 -2
    # MaxPool2: /2
    h = 64
    for _ in range(spec.depth_mult):
        h = h - 2  # Conv k=3, pad=0: h - 3 + 1 = h - 2
    h = h // 2  # MaxPool
    for _ in range(spec.depth_mult):
        h = h - 2  # Conv k=3, pad=0
    h = h // 2  # MaxPool
    flat_dim = c2_out * h * h
    
    shape_name = "shape_flat"
    inits.append(numpy_helper.from_array(np.array([1, flat_dim], dtype=np.int64), name=shape_name))
    nodes.append(helper.make_node("Reshape", ["p2", shape_name], ["flat"], name="ReshapeFlat"))

    add_gemm_weight(inits, rng, "fc1.weight", "fc1.bias", fc1_out, flat_dim)
    nodes.append(make_gemm("FC1", "flat", "fc1.weight", "fc1.bias", "h1"))
    nodes.append(helper.make_node("Relu", ["h1"], ["a1"], name="Relu3"))

    add_gemm_weight(inits, rng, "fc2.weight", "fc2.bias", 10, fc1_out)
    nodes.append(make_gemm("FC2", "a1", "fc2.weight", "fc2.bias", "output"))

    graph = helper.make_graph(nodes, "mnist_cnn_lenet", [x], [y], initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 8
    checker.check_model(model)

    onnx.save_model(model, str(out_path))
    check_no_external_data(out_path)
    
    total_params = sum(np.prod(init.dims) for init in inits)
    print(f"✓ Saved: {out_path}")
    print(f"  Model: {spec.code.value} (base={spec.base_size}, depth_mult={spec.depth_mult}, width_mult={spec.width_mult})")
    print(f"  Multiplier: {m}, Params: {total_params:,}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
