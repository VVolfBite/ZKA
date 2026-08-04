#!/usr/bin/env python3
"""
更新所有配置文件，设置正确的 worker 数量分配
S/ES/WS = 3 workers
M/EM/WM = 6 workers
L/EL/WL = 9 workers
"""

import yaml
import os

# Worker 分配规则
WORKER_ALLOCATION = {
    'S': 3, 'ES': 3, 'WS': 3,
    'M': 6, 'EM': 6, 'WM': 6,
    'L': 9, 'EL': 9, 'WL': 9
}

# 配置文件列表
CONFIG_FILES = [
    'suite_mnist_mlp_family.yaml',
    'suite_mnist_cnn_family.yaml',
    'suite_cifar_cnn_family.yaml',
    'suite_cifar_vgg_family.yaml',
    'suite_cifar_alexnet_family.yaml'
]

def get_scale_from_path(path):
    """从模型路径提取 scale"""
    filename = path.split('/')[-1]
    # 提取最后的 _XX.onnx 部分
    scale = filename.replace('.onnx', '').split('_')[-1]
    return scale

def create_worker_list(num_workers):
    """创建 worker 列表，最后一个为 Abnormal"""
    workers = []
    for i in range(1, num_workers + 1):
        role = "Abnormal" if i == num_workers else "Normal"
        workers.append({
            'worker_id': i,
            'role': role
        })
    return workers

def update_config_file(filename):
    """更新单个配置文件"""
    print(f"\n处理: {filename}")
    
    with open(filename, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 更新 cluster workers 为 9 个
    config['cluster']['workers'] = []
    for i in range(1, 10):
        config['cluster']['workers'].append({
            'worker_id': i,
            'role': 'Normal',
            'bind': f'0.0.0.0:5006{i}',
            'master': 'MASTER_IP:50060',
            'name': f'worker-{i}'
        })
    
    # 更新每个实验的 worker 数量
    updated_count = 0
    for exp in config['experiments']:
        model_path = exp['model']['path']
        scale = get_scale_from_path(model_path)
        
        if scale in WORKER_ALLOCATION:
            num_workers = WORKER_ALLOCATION[scale]
            exp['distributed']['num_workers'] = num_workers
            
            # 如果是 malicious 测试，更新 workers 列表
            if exp['kind'] == 'malicious':
                exp['distributed']['workers'] = create_worker_list(num_workers)
            
            updated_count += 1
    
    # 写回文件
    with open(filename, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f"  ✅ 更新了 {updated_count} 个实验")
    
    # 统计各规模的实验数
    scale_counts = {}
    for exp in config['experiments']:
        scale = get_scale_from_path(exp['model']['path'])
        scale_counts[scale] = scale_counts.get(scale, 0) + 1
    
    print(f"  规模分布:")
    for scale in ['S', 'M', 'L', 'WS', 'WM', 'WL', 'ES', 'EM', 'EL']:
        if scale in scale_counts:
            workers = WORKER_ALLOCATION.get(scale, 0)
            print(f"    {scale}: {scale_counts[scale]} 实验 ({workers} workers)")

def main():
    print("="*60)
    print("更新配置文件 - Worker 数量分配")
    print("="*60)
    print("\nWorker 分配规则:")
    print("  S/ES/WS: 3 workers")
    print("  M/EM/WM: 6 workers")
    print("  L/EL/WL: 9 workers")
    print("\nMalicious 测试: 最后一个 worker 为 Abnormal")
    
    for filename in CONFIG_FILES:
        if os.path.exists(filename):
            update_config_file(filename)
        else:
            print(f"\n❌ 文件不存在: {filename}")
    
    print("\n" + "="*60)
    print("✅ 所有配置文件已更新")
    print("="*60)

if __name__ == '__main__':
    main()

