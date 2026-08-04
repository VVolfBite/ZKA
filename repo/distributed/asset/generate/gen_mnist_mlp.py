#!/usr/bin/env python3
"""
Generate MNIST MLP ONNX (Gemm + Relu), with embedded weights (no external data).

支持 9 个固定型号代号：S, M, L, ES, EM, EL, WS, WM, WL

Constraints aligned with zkml:
- No external data (.data) allowed
- Input is a flat vector length 784 (batch=1)
- Use Gemm (transB=1) instead of MatMul+Add
- Weight/bias names MUST contain "weight"/"bias" substring for onnx_parse.rs
"""

import argparse
import os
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
    """Check for external data files and fail if found."""
    data_file = out_path.with_suffix(out_path.suffix + ".data")
    if data_file.exists():
        print(f"ERROR: External data detected: {data_file}", file=sys.stderr)
        print("ONNX models must have embedded weights (no external data)", file=sys.stderr)
        sys.exit(1)


def make_gemm(name, x, w_name, b_name, y, transB=1):
    return helper.make_node(
        "Gemm",
        inputs=[x, w_name, b_name],
        outputs=[y],
        name=name,
        alpha=1.0,
        beta=1.0,
        transA=0,
        transB=transB,
    )


def main():
    ap = argparse.ArgumentParser(description="Generate MNIST MLP ONNX - 支持 9 个固定型号代号")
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
    base_configs = {
        "S": {"width": 64, "depth": 3},
        "M": {"width": 128, "depth": 4},
        "L": {"width": 192, "depth": 6},
    }

    # 获取基准配置
    base_config = base_configs[spec.base_size]
    
    # 应用宽度倍率 (W* 版本宽度×2)
    width = base_config["width"] * spec.width_mult
    
    # 应用深度倍率 (E* 版本深度×2)
    depth = base_config["depth"] * spec.depth_mult

    if depth < 1:
        raise SystemExit("depth must be >= 1")

    # Auto-generate output path if not specified
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = Path(f"src/distributed/asset/models/mnist_mlp_{spec.code.value}.onnx")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # Input: [1, 784]
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 784])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10])

    nodes = []
    inits = []

    def add_weight(name, shape, scale=0.02):
        arr = rng.normal(0, scale, size=shape).astype(np.float32)
        inits.append(numpy_helper.from_array(arr, name=name))

    def add_bias(name, shape):
        arr = np.zeros(shape, dtype=np.float32)
        inits.append(numpy_helper.from_array(arr, name=name))

    # layer 0: 784 -> width (FIXED: use gemm0.weight/bias instead of W0/B0)
    add_weight("gemm0.weight", (width, 784))
    add_bias("gemm0.bias", (width,))
    nodes.append(make_gemm("Gemm0", "input", "gemm0.weight", "gemm0.bias", "h0"))
    nodes.append(helper.make_node("Relu", ["h0"], ["a0"], name="Relu0"))

    # hidden layers: width -> width
    for i in range(1, depth):
        add_weight(f"gemm{i}.weight", (width, width))
        add_bias(f"gemm{i}.bias", (width,))
        nodes.append(make_gemm(f"Gemm{i}", f"a{i-1}", f"gemm{i}.weight", f"gemm{i}.bias", f"h{i}"))
        nodes.append(helper.make_node("Relu", [f"h{i}"], [f"a{i}"], name=f"Relu{i}"))

    # output: width -> 10
    add_weight("gemm_out.weight", (10, width))
    add_bias("gemm_out.bias", (10,))
    last_a = f"a{depth-1}"
    nodes.append(make_gemm("GemmOut", last_a, "gemm_out.weight", "gemm_out.bias", "output"))

    graph = helper.make_graph(
        nodes=nodes,
        name="mnist_mlp",
        inputs=[x],
        outputs=[y],
        initializer=inits,
    )

    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 18)])
    model.ir_version = 8

    checker.check_model(model)
    onnx.save_model(model, str(out_path))

    check_no_external_data(out_path)
    
    # Calculate parameter count
    total_params = sum(np.prod(init.dims) for init in inits)
    
    print(f"✓ Saved: {out_path}")
    print(f"  Model: {spec.code.value} (base={spec.base_size}, depth_mult={spec.depth_mult}, width_mult={spec.width_mult})")
    print(f"  Width: {width}, Depth: {depth}, Params: {total_params:,}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
