import yaml
import os

# 找到所有 example_suite 文件
example_files = [f for f in os.listdir('.') if f.startswith('example_suite_') and f.endswith('.yaml')]

print('=' * 60)
print('检查并修正 example_suite 文件路径')
print('=' * 60)

for filename in sorted(example_files):
    print(f'\n处理: {filename}')
    
    try:
        # 读取配置文件
        with open(filename, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 检查是否有实验配置
        if 'experiments' not in config:
            print(f'  ⚠️  没有 experiments 字段，跳过')
            continue
        
        # 统计需要修正的路径
        modified_count = 0
        for exp in config['experiments']:
            if 'model' in exp and 'path' in exp['model']:
                old_path = exp['model']['path']
                
                # 检查是否需要修正
                if old_path.startswith('src/distributed/asset/models/'):
                    new_path = old_path.replace('src/distributed/asset/models/', 'assets/models/')
                    exp['model']['path'] = new_path
                    modified_count += 1
        
        if modified_count > 0:
            # 写回文件
            with open(filename, 'w', encoding='utf-8') as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            print(f'  ✅ 修正了 {modified_count} 个路径')
        else:
            print(f'  ✓  路径已正确，无需修改')
    
    except Exception as e:
        print(f'  ❌ 错误: {e}')

print('\n' + '=' * 60)
print('所有 example_suite 文件处理完成！')
print('=' * 60)

