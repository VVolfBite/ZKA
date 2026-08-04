#!/usr/bin/env python3
"""
快速验证脚本 - 验证 9 个型号代号的参数规模是否符合预期
"""

import subprocess
import sys
from pathlib import Path

# 测试用例：每个架构测试 3 个代号（基准、深度扩展、宽度扩展）
test_cases = [
    # (脚本, 模型代号, 预期特征)
    ("gen_mnist_mlp.py", "S", "depth_mult=1, width_mult=1"),
    ("gen_mnist_mlp.py", "ES", "depth_mult=2, width_mult=1"),
    ("gen_mnist_mlp.py", "WM", "depth_mult=1, width_mult=2"),
    
    ("gen_cifar_cnn.py", "M", "depth_mult=1, width_mult=1"),
    ("gen_cifar_cnn.py", "EL", "depth_mult=2, width_mult=1"),
    ("gen_cifar_cnn.py", "WS", "depth_mult=1, width_mult=2"),
    
    ("gen_mnist_cnn_lenet.py", "L", "depth_mult=1, width_mult=1"),
    ("gen_mnist_cnn_lenet.py", "EM", "depth_mult=2, width_mult=1"),
    ("gen_mnist_cnn_lenet.py", "WL", "depth_mult=1, width_mult=2"),
]

print("=" * 80)
print("验证 9 个型号代号的模型生成")
print("=" * 80)
print()

script_dir = Path(__file__).parent
success_count = 0
fail_count = 0

for script, model_code, expected_feature in test_cases:
    script_path = script_dir / script
    print(f"测试: {script} --model {model_code}")
    print(f"  预期: {expected_feature}")
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path), "--model", model_code],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=script_dir.parent.parent.parent  # 回到 zkml 根目录
        )
        
        if result.returncode == 0:
            # 检查输出是否包含预期特征
            if expected_feature in result.stdout:
                print(f"  ✅ 成功")
                # 提取参数信息
                for line in result.stdout.split('\n'):
                    if 'Model:' in line or 'Params:' in line:
                        print(f"     {line.strip()}")
                success_count += 1
            else:
                print(f"  ⚠️  生成成功但输出不符合预期")
                print(f"     输出: {result.stdout}")
                fail_count += 1
        else:
            print(f"  ❌ 失败")
            print(f"     错误: {result.stderr}")
            fail_count += 1
    except Exception as e:
        print(f"  ❌ 异常: {e}")
        fail_count += 1
    
    print()

print("=" * 80)
print(f"验证完成: {success_count} 成功, {fail_count} 失败")
print("=" * 80)

if fail_count > 0:
    sys.exit(1)
else:
    print()
    print("🎉 所有验证通过！")
    print()
    print("下一步：运行 gen_all_models_9codes.ps1 生成所有 45 个模型")
    sys.exit(0)

