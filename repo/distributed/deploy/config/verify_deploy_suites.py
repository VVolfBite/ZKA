#!/usr/bin/env python3
"""
验证部署测试套件配置文件
"""

import yaml
import os
from pathlib import Path

def verify_suite(suite_file):
    """验证单个配置文件"""
    print(f"\n{'='*60}")
    print(f"验证: {suite_file}")
    print('='*60)
    
    with open(suite_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    suite_name = config['suite']['name']
    experiments = config['experiments']
    
    print(f"Suite名称: {suite_name}")
    print(f"总实验数: {len(experiments)}")
    
    # 统计各类测试
    equiv_tests = [e for e in experiments if e['kind'] == 'equivalence']
    perf_tests = [e for e in experiments if e['kind'] == 'performance']
    mal_tests = [e for e in experiments if e['kind'] == 'malicious']
    
    print(f"  - 等价测试: {len(equiv_tests)}")
    print(f"  - 性能测试: {len(perf_tests)}")
    print(f"  - 恶意检测: {len(mal_tests)}")
    
    # 提取唯一模型
    models = set()
    for e in experiments:
        model_path = e['model']['path']
        model_name = model_path.split('/')[-1].replace('.onnx', '')
        models.add(model_name)
    
    print(f"唯一模型数: {len(models)}")
    print(f"模型列表: {sorted(models)}")
    
    # 验证模型顺序
    expected_order = ['S', 'M', 'L', 'WS', 'WM', 'WL', 'ES', 'EM', 'EL']
    model_scales = [m.split('_')[-1] for m in sorted(models)]
    
    if model_scales == expected_order:
        print("✅ 模型顺序正确")
    else:
        print(f"❌ 模型顺序错误: {model_scales}")
    
    # 验证每个模型的测试数量
    print("\n每个模型的测试数量:")
    for model in sorted(models):
        model_exps = [e for e in experiments if model in e['model']['path']]
        equiv = sum(1 for e in model_exps if e['kind'] == 'equivalence')
        perf = sum(1 for e in model_exps if e['kind'] == 'performance')
        mal = sum(1 for e in model_exps if e['kind'] == 'malicious')
        
        status = "✅" if (equiv == 3 and perf == 1 and mal == 1) else "❌"
        print(f"  {status} {model}: equiv={equiv}, perf={perf}, mal={mal}")
    
    # 验证 mode 配置
    print("\n验证 mode 配置:")
    equiv_modes = set([e['mode'] for e in equiv_tests])
    perf_modes = set([e['mode'] for e in perf_tests])
    mal_modes = set([e['mode'] for e in mal_tests])
    
    print(f"  等价测试 mode: {equiv_modes} (应为 {{'both'}})")
    print(f"  性能测试 mode: {perf_modes} (应为 {{'both'}})")
    print(f"  恶意检测 mode: {mal_modes} (应为 {{'distributed'}})")
    
    if equiv_modes == {'both'} and perf_modes == {'both'} and mal_modes == {'distributed'}:
        print("  ✅ mode 配置正确")
    else:
        print("  ❌ mode 配置错误")
    
    # 验证 repeat 配置
    print("\n验证 repeat 配置:")
    perf_repeats = set([e.get('repeat', 1) for e in perf_tests])
    mal_repeats = set([e.get('repeat', 1) for e in mal_tests])
    
    print(f"  性能测试 repeat: {perf_repeats} (应为 {{10}})")
    print(f"  恶意检测 repeat: {mal_repeats} (应为 {{100}})")
    
    if perf_repeats == {10} and mal_repeats == {100}:
        print("  ✅ repeat 配置正确")
    else:
        print("  ❌ repeat 配置错误")
    
    # 验证路径
    print("\n验证模型路径:")
    all_paths_correct = True
    for e in experiments:
        path = e['model']['path']
        if not path.startswith('models/'):
            print(f"  ❌ 错误路径: {path}")
            all_paths_correct = False
    
    if all_paths_correct:
        print("  ✅ 所有路径正确 (以 'models/' 开头)")
    
    return {
        'suite_name': suite_name,
        'total_experiments': len(experiments),
        'equiv_tests': len(equiv_tests),
        'perf_tests': len(perf_tests),
        'mal_tests': len(mal_tests),
        'unique_models': len(models)
    }

def main():
    print("="*60)
    print("部署测试套件配置文件验证")
    print("="*60)
    
    # 配置文件列表
    suite_files = [
        'suite_mnist_mlp_family.yaml',
        'suite_mnist_cnn_family.yaml',
        'suite_cifar_cnn_family.yaml',
        'suite_cifar_vgg_family.yaml',
        'suite_cifar_alexnet_family.yaml'
    ]
    
    # 验证每个配置文件
    results = []
    for suite_file in suite_files:
        if os.path.exists(suite_file):
            result = verify_suite(suite_file)
            results.append(result)
        else:
            print(f"\n❌ 文件不存在: {suite_file}")
    
    # 总结
    print("\n" + "="*60)
    print("总结")
    print("="*60)
    
    total_experiments = sum(r['total_experiments'] for r in results)
    total_equiv = sum(r['equiv_tests'] for r in results)
    total_perf = sum(r['perf_tests'] for r in results)
    total_mal = sum(r['mal_tests'] for r in results)
    total_models = sum(r['unique_models'] for r in results)
    
    print(f"配置文件数: {len(results)}")
    print(f"总模型数: {total_models}")
    print(f"总实验数: {total_experiments}")
    print(f"  - 等价测试: {total_equiv}")
    print(f"  - 性能测试: {total_perf}")
    print(f"  - 恶意检测: {total_mal}")
    
    print("\n各家族统计:")
    for r in results:
        print(f"  {r['suite_name']}: {r['total_experiments']} 实验, {r['unique_models']} 模型")
    
    print("\n✅ 验证完成！")

if __name__ == '__main__':
    main()

