#!/usr/bin/env python3
"""
一口气测试 test_model_pipeline.rs 内所有模型

运行所有模型的完整 pipeline 测试：
- 加载模型
- 推理
- 量化
- 本地证明+验证
- 分布式证明+验证
- 等价性检查
"""

import subprocess
import sys
from pathlib import Path
import time
from datetime import datetime

# 所有模型的测试函数列表
ALL_TESTS = [
    # 基准模型 (S/M/L)
    ("MNIST-MLP-S", "test_model_pipeline_mnist_mlp"),
    ("MNIST-CNN-S", "test_model_pipeline_mnist_cnn"),
    ("CIFAR-CNN-S", "test_model_pipeline_cifar_cnn"),
    ("CIFAR-VGG-S", "test_model_pipeline_cifar_vgg_tiny_nopad"),
    ("CIFAR-AlexNet-S", "test_model_pipeline_cifar_alexnet_lite_nopad"),
    
    # 深度扩展模型 (ES/EM/EL)
    ("MNIST-MLP-ES", "test_model_pipeline_mnist_mlp_es"),
    ("MNIST-MLP-EM", "test_model_pipeline_mnist_mlp_em"),
    ("MNIST-CNN-ES", "test_model_pipeline_mnist_cnn_es"),
    ("MNIST-CNN-EM", "test_model_pipeline_mnist_cnn_em"),
    ("CIFAR-CNN-EM", "test_model_pipeline_cifar_cnn_em"),
    ("CIFAR-CNN-EL", "test_model_pipeline_cifar_cnn_el"),
    
    # 宽度扩展模型 (WS/WM/WL)
    ("MNIST-MLP-WS", "test_model_pipeline_mnist_mlp_ws"),
    ("MNIST-MLP-WM", "test_model_pipeline_mnist_mlp_wm"),
    ("MNIST-CNN-WS", "test_model_pipeline_mnist_cnn_ws"),
    ("MNIST-CNN-WM", "test_model_pipeline_mnist_cnn_wm"),
    ("CIFAR-CNN-WM", "test_model_pipeline_cifar_cnn_wm"),
    ("CIFAR-CNN-WL", "test_model_pipeline_cifar_cnn_wl"),
]

def run_test(test_name, timeout=600):
    """运行单个测试"""
    try:
        result = subprocess.run(
            ["cargo", "test", "--features", "distributed", test_name, "--", "--nocapture"],
            capture_output=True,
            text=True,
            timeout=timeout
        )
        return result.returncode == 0, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return False, "", f"Timeout after {timeout}s"
    except Exception as e:
        return False, "", str(e)

def main():
    print("=" * 100)
    print("🚀 一口气测试所有模型的完整 Pipeline")
    print("=" * 100)
    print()
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总测试数: {len(ALL_TESTS)}")
    print()
    print("测试内容（每个模型）：")
    print("  1. 加载模型")
    print("  2. 推理")
    print("  3. 量化")
    print("  4. 本地证明+验证")
    print("  5. 分布式证明+验证")
    print("  6. 等价性检查")
    print()
    print("=" * 100)
    print()
    
    project_root = Path(__file__).parent.parent.parent.parent
    
    # 检查 cargo
    try:
        cargo_check = subprocess.run(
            ["cargo", "--version"],
            capture_output=True,
            timeout=5,
            cwd=project_root
        )
        if cargo_check.returncode != 0:
            print("❌ Cargo 不可用")
            return 1
    except:
        print("❌ Cargo 不可用")
        return 1
    
    print("✅ Cargo 可用")
    print()
    
    results = []
    total_time = 0
    passed_count = 0
    failed_count = 0
    
    for idx, (model_name, test_name) in enumerate(ALL_TESTS, 1):
        print("-" * 100)
        print(f"[{idx}/{len(ALL_TESTS)}] 🔬 测试 {model_name}")
        print(f"    测试函数: {test_name}")
        print("-" * 100)
        
        start_time = time.time()
        success, stdout, stderr = run_test(test_name, timeout=600)
        elapsed = time.time() - start_time
        total_time += elapsed
        
        if success:
            print(f"    ✅ 通过 ({elapsed:.1f}s)")
            passed_count += 1
            results.append({
                "model": model_name,
                "test": test_name,
                "status": "✅ PASS",
                "time": f"{elapsed:.1f}s",
                "error": None
            })
        else:
            print(f"    ❌ 失败 ({elapsed:.1f}s)")
            failed_count += 1
            
            # 提取错误信息
            error_msg = ""
            if "FAILED" in stdout or "panicked" in stdout:
                lines = stdout.split('\n')
                for i, line in enumerate(lines):
                    if "FAILED" in line or "panicked" in line or "assertion" in line:
                        error_msg += line + "\n"
                        if i + 1 < len(lines):
                            error_msg += lines[i+1] + "\n"
            elif stderr:
                error_msg = stderr[:300]
            else:
                error_msg = "Unknown error"
            
            print(f"    错误: {error_msg[:200]}")
            
            results.append({
                "model": model_name,
                "test": test_name,
                "status": "❌ FAIL",
                "time": f"{elapsed:.1f}s",
                "error": error_msg
            })
        
        print()
    
    # 总结报告
    print("=" * 100)
    print("📊 测试总结报告")
    print("=" * 100)
    print()
    
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"总耗时: {total_time/60:.1f} 分钟 ({total_time:.1f}s)")
    print()
    
    print(f"总测试数: {len(ALL_TESTS)}")
    print(f"  ✅ 通过: {passed_count}")
    print(f"  ❌ 失败: {failed_count}")
    print(f"  通过率: {passed_count/len(ALL_TESTS)*100:.1f}%")
    print()
    
    # 详细结果
    print("-" * 100)
    print("详细结果：")
    print("-" * 100)
    
    for result in results:
        print(f"{result['status']} {result['model']:<20} {result['time']:>8}")
        if result['error']:
            print(f"     错误: {result['error'][:150]}")
    
    print()
    print("=" * 100)
    
    # 分类统计
    print()
    print("📈 分类统计：")
    print()
    
    # 按类型分组
    base_models = [r for r in results if r['model'].endswith(('-S', '-M', '-L')) and 'E' not in r['model'] and 'W' not in r['model']]
    extended_models = [r for r in results if 'E' in r['model'] and r['model'][0] != 'W']
    wide_models = [r for r in results if 'W' in r['model']]
    
    print(f"基准模型 (S/M/L): {sum(1 for r in base_models if r['status'] == '✅ PASS')}/{len(base_models)} 通过")
    print(f"深度扩展 (ES/EM/EL): {sum(1 for r in extended_models if r['status'] == '✅ PASS')}/{len(extended_models)} 通过")
    print(f"宽度扩展 (WS/WM/WL): {sum(1 for r in wide_models if r['status'] == '✅ PASS')}/{len(wide_models)} 通过")
    print()
    
    # 按架构分组
    mlp_models = [r for r in results if 'MLP' in r['model']]
    cnn_models = [r for r in results if 'CNN' in r['model'] and 'VGG' not in r['model'] and 'AlexNet' not in r['model']]
    vgg_models = [r for r in results if 'VGG' in r['model']]
    alex_models = [r for r in results if 'AlexNet' in r['model']]
    
    print(f"MNIST-MLP: {sum(1 for r in mlp_models if r['status'] == '✅ PASS')}/{len(mlp_models)} 通过")
    print(f"MNIST/CIFAR-CNN: {sum(1 for r in cnn_models if r['status'] == '✅ PASS')}/{len(cnn_models)} 通过")
    print(f"CIFAR-VGG: {sum(1 for r in vgg_models if r['status'] == '✅ PASS')}/{len(vgg_models)} 通过")
    print(f"CIFAR-AlexNet: {sum(1 for r in alex_models if r['status'] == '✅ PASS')}/{len(alex_models)} 通过")
    print()
    
    print("=" * 100)
    
    if failed_count == 0:
        print()
        print("🎉 恭喜！所有测试都通过了！")
        print()
        print("✅ 所有 9 个型号代号的模型都成功通过完整 pipeline 测试")
        print("✅ 包括：加载、推理、量化、本地证明、分布式证明、等价性验证")
        print()
        return 0
    else:
        print()
        print(f"⚠️  {failed_count} 个测试失败")
        print()
        print("失败的测试：")
        for result in results:
            if result['status'] == '❌ FAIL':
                print(f"  - {result['model']}")
        print()
        return 1

if __name__ == "__main__":
    sys.exit(main())

