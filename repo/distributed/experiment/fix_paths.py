import yaml

files = [
    'suite_all_45models_full.yaml',
    'suite_mnist_mlp_9codes.yaml',
    'suite_mnist_cnn_9codes.yaml',
    'suite_cifar_cnn_9codes.yaml',
    'suite_cifar_vgg_9codes.yaml',
    'suite_cifar_alexnet_9codes.yaml'
]

for filename in files:
    # 读取配置文件
    with open(filename, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 修正所有实验的路径
    for exp in config['experiments']:
        old_path = exp['model']['path']
        new_path = old_path.replace('src/distributed/asset/models/', 'assets/models/')
        exp['model']['path'] = new_path
    
    # 写回文件
    with open(filename, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    
    print(f'✅ 修正: {filename}')

print('\n所有配置文件路径已修正完成！')

