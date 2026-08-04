import yaml

# 读取配置文件
with open('suite_all_45models_full.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

exps = config['experiments']
equiv = [e for e in exps if e['kind'] == 'equivalence']
perf = [e for e in exps if e['kind'] == 'performance']
models = set([e['model']['path'].split('/')[-1] for e in equiv])

print('=' * 60)
print('完整配置文件统计 - suite_all_45models_full.yaml')
print('=' * 60)
print(f'Suite名称: {config["suite"]["name"]}')
print(f'Run Tag: {config["suite"]["run_tag"]}')
print(f'Worker数量: {len(config["cluster"]["workers"])}')
print()
print(f'总实验数: {len(exps)}')
print(f'  - 等价测试: {len(equiv)}')
print(f'  - 性能测试: {len(perf)} (每个模型3次)')
print(f'唯一模型数: {len(models)}')
print()

# 按家族分组
families = {
    'MNIST MLP': [],
    'MNIST CNN': [],
    'CIFAR CNN': [],
    'CIFAR VGG': [],
    'CIFAR AlexNet': []
}

for m in sorted(models):
    if 'mnist_mlp' in m:
        families['MNIST MLP'].append(m)
    elif 'mnist_cnn' in m:
        families['MNIST CNN'].append(m)
    elif 'cifar_cnn' in m:
        families['CIFAR CNN'].append(m)
    elif 'cifar_vgg' in m:
        families['CIFAR VGG'].append(m)
    elif 'cifar_alexnet' in m:
        families['CIFAR AlexNet'].append(m)

print('模型家族分布:')
for family, models_list in families.items():
    print(f'  {family}: {len(models_list)} 模型')
    for m in models_list:
        print(f'    - {m}')
print()

# 验证每个模型都有等价和性能测试
print('验证测试完整性:')
all_good = True
for model_file in sorted(models):
    model_exps = [e for e in exps if e['model']['path'].endswith(model_file)]
    equiv_count = sum(1 for e in model_exps if e['kind'] == 'equivalence')
    perf_count = sum(1 for e in model_exps if e['kind'] == 'performance')
    
    if equiv_count != 1 or perf_count != 1:
        print(f'  ❌ {model_file}: equiv={equiv_count}, perf={perf_count}')
        all_good = False

if all_good:
    print('  ✅ 所有模型都有完整的测试配置 (1个等价 + 1个性能测试)')

print()
print('=' * 60)
print('配置文件验证完成！')
print('=' * 60)

