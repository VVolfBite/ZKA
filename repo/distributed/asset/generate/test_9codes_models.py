#!/usr/bin/env python3
"""
测试新生成的 9 个型号代号模型

这个脚本会：
1. 生成 9 个型号代号的模型（每个架构选一个代表）
2. 验证模型文件存在
3. 使用 Rust 测试 pipeline 验证模型可加载
"""

import subprocess
import sys
from pathlib import Path
import time

# 测试用例：每个架构测试所有 9 个代号
test_cases = [
    # (架构名称, 脚本, 模型代号列表)
    ("MNIST-MLP", "gen_mnist_mlp.py", ["S", "M", "L", "ES", "EM", "EL", "WS", "WM", "WL"]),
    ("MNIST-CNN", "gen_mnist_cnn_lenet.py", ["S", "M", "L", "ES", "EM", "EL", "WS", "WM", "WL"]),
    ("CIFAR-CNN", "gen_cifar_cnn.py", ["S", "M", "L", "ES", "EM", "EL", "WS", "WM", "WL"]),
]

def main():
    print("=" * 80)
    print("🧪 测试 9 个型号代号的模型生成与加载")
    print("=" * 80)
    print()
    
    script_dir = Path(__file__).parent
    project_root = script_dir.parent.parent.parent  # zkml 根目录
    
    total_models = sum(len(codes) for _, _, codes in test_cases)
    current = 0
    success_count = 0
    fail_count = 0
    results = []
    
    # 步骤 1: 生成所有测试模型
    print("📦 步骤 1/3: 生成测试模型")
    print("-" * 80)
    
    for arch_name, script, model_codes in test_cases:
        print(f"\n[{arch_name}]")
        for code in model_codes:
            current += 1
            model_name = f"{arch_name}-{code}"
            print(f"  [{current}/{total_models}] 生成 {model_name}...", end=" ", flush=True)
            
            script_path = script_dir / script
            try:
                result = subprocess.run(
                    [sys.executable, str(script_path), "--model", code],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=project_root
                )
                
                if result.returncode == 0:
                    print("✅")
                    success_count += 1
                    results.append((model_name, "生成", True, ""))
                else:
                    print("❌")
                    fail_count += 1
                    error_msg = result.stderr[:200] if result.stderr else "Unknown error"
                    results.append((model_name, "生成", False, error_msg))
            except Exception as e:
                print(f"❌ ({e})")
                fail_count += 1
                results.append((model_name, "生成", False, str(e)))
    
    print()
    print(f"生成完成: {success_count} 成功, {fail_count} 失败")
    print()
    
    # 步骤 2: 验证文件存在
    print("📁 步骤 2/3: 验证模型文件")
    print("-" * 80)
    
    model_dir = project_root / "src" / "distributed" / "asset" / "models"
    file_check_results = []
    
    for arch_name, script, model_codes in test_cases:
        # 确定文件名模式
        if "mlp" in script:
            file_pattern = "mnist_mlp_{}.onnx"
        elif "lenet" in script:
            file_pattern = "mnist_cnn_lenet_{}.onnx"
        elif "cifar_cnn" in script:
            file_pattern = "cifar_cnn_{}.onnx"
        else:
            continue
        
        print(f"\n[{arch_name}]")
        for code in model_codes:
            model_file = model_dir / file_pattern.format(code)
            exists = model_file.exists()
            status = "✅" if exists else "❌"
            print(f"  {status} {model_file.name}")
            file_check_results.append((model_file.name, exists))
    
    files_exist = sum(1 for _, exists in file_check_results if exists)
    print()
    print(f"文件检查: {files_exist}/{len(file_check_results)} 存在")
    print()
    
    # 步骤 3: 使用 Rust 测试加载（可选，需要 cargo）
    print("🦀 步骤 3/3: Rust 加载测试（可选）")
    print("-" * 80)
    print()
    
    # 检查是否有 cargo
    try:
        cargo_check = subprocess.run(
            ["cargo", "--version"],
            capture_output=True,
            timeout=5
        )
        has_cargo = cargo_check.returncode == 0
    except:
        has_cargo = False
    
    if has_cargo:
        print("检测到 Cargo，运行 Rust 测试...")
        print()
        
        # 运行一个简单的模型加载测试
        test_models = [
            ("MNIST-MLP-S", "test_model_load_mnist_mlp"),
            ("MNIST-MLP-ES", None),  # 新模型暂时没有专门的测试
            ("MNIST-MLP-WS", None),
        ]
        
        for model_name, test_name in test_models:
            if test_name:
                print(f"  测试 {model_name}...", end=" ", flush=True)
                try:
                    result = subprocess.run(
                        ["cargo", "test", "--features", "distributed", test_name, "--", "--nocapture"],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        cwd=project_root
                    )
                    if result.returncode == 0:
                        print("✅")
                    else:
                        print("❌")
                        if "FAILED" in result.stdout:
                            print(f"    错误: 测试失败")
                except Exception as e:
                    print(f"❌ ({e})")
            else:
                print(f"  {model_name}: 跳过（新模型，需要添加测试）")
    else:
        print("⚠️  未检测到 Cargo，跳过 Rust 测试")
        print("   如需运行 Rust 测试，请手动执行：")
        print("   cargo test --features distributed test_model_load_mnist_mlp -- --nocapture")
    
    print()
    
    # 最终总结
    print("=" * 80)
    print("📊 测试总结")
    print("=" * 80)
    print()
    
    print("生成结果：")
    for model_name, stage, success, error in results:
        status = "✅" if success else "❌"
        print(f"  {status} {model_name}")
        if not success and error:
            print(f"      错误: {error[:100]}")
    
    print()
    print(f"总计: {total_models} 个模型")
    print(f"  生成成功: {success_count}")
    print(f"  生成失败: {fail_count}")
    print(f"  文件存在: {files_exist}/{len(file_check_results)}")
    print()
    
    if fail_count == 0 and files_exist == len(file_check_results):
        print("🎉 所有测试通过！")
        print()
        print("下一步：")
        print("  1. 运行完整的 Rust 测试套件：")
        print("     cargo test --features distributed test_all_models_unified -- --nocapture")
        print()
        print("  2. 或生成所有 45 个模型：")
        print("     pwsh gen_all_models_9codes.ps1")
        return 0
    else:
        print("⚠️  部分测试失败")
        return 1

if __name__ == "__main__":
    sys.exit(main())

