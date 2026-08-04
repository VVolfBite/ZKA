# ZKML 分布式实验部署指南

本目录包含用于分布式 ZKML 实验的部署脚本和配置文件。

## 📁 目录结构

```
deploy/
├── scripts/              # 部署脚本
│   ├── 01_check_hosts.sh    # 检查 SSH 连通性和远程目录
│   ├── 02_deploy.sh         # 构建并部署到所有节点
│   └── 03_run_suite.sh      # 运行分布式实验套件
├── config/               # 配置文件
│   ├── hosts.txt            # 节点列表（需要创建）
│   ├── suite_*.yaml         # 实验套件配置（5个family）
│   └── update_*.py          # 配置更新工具
├── models/               # 模型文件目录（需要复制模型）
├── bin/                  # 编译后的二进制文件（自动生成）
└── results/              # 实验结果（自动生成）
```

## 🚀 快速开始

### 1. 准备工作

#### 1.1 配置 hosts.txt

创建 `config/hosts.txt`，格式如下：

```
# node_id  ip_address      bind_address
master     192.168.1.10    0.0.0.0:50060
worker1    192.168.1.11    0.0.0.0:50061
worker2    192.168.1.12    0.0.0.0:50062
worker3    192.168.1.13    0.0.0.0:50063
worker4    192.168.1.14    0.0.0.0:50064
worker5    192.168.1.15    0.0.0.0:50065
worker6    192.168.1.16    0.0.0.0:50066
worker7    192.168.1.17    0.0.0.0:50067
worker8    192.168.1.18    0.0.0.0:50068
```

**注意：**
- 支持 tab 或多空格分隔
- 必须有一个 `master` 节点
- 至少需要 9 个 worker 节点（用于 L 规模实验）

#### 1.2 配置 SSH 免密登录

```bash
# 生成 SSH 密钥（如果没有）
ssh-keygen -t rsa -b 4096

# 复制公钥到所有节点
ssh-copy-id root@192.168.1.10
ssh-copy-id root@192.168.1.11
# ... 对所有节点执行
```

#### 1.3 复制模型文件

将 45 个模型文件复制到 `models/` 目录：

```bash
cp ../../assets/models/*.onnx models/
```

### 2. 部署流程

#### 步骤 1: 检查主机连通性

```bash
cd scripts
chmod +x *.sh
./01_check_hosts.sh
```

**功能：**
- 验证 hosts.txt 格式
- 测试 SSH 连接
- 创建远程目录结构

#### 步骤 2: 构建并部署

```bash
./02_deploy.sh
```

**功能：**
- 构建 release 版本二进制（zkml-master、zkml-worker）
- 将二进制文件暂存到 `bin/`
- 同步 bin/、config/、models/ 到所有节点

**可选参数：**
- `--clean`: 删除远程 config/ 和 models/ 中本地不存在的文件

```bash
# 清理部署（删除远程多余文件）
./02_deploy.sh --clean
```

#### 步骤 3: 运行实验

```bash
./03_run_suite.sh --suite suite_mnist_mlp_family.yaml
```

**可选参数：**
- `--suite <file>`: 指定实验套件配置文件（必需）
- `--tag <name>`: 自定义运行标签（默认：时间戳）
- `--clean-metrics`: 删除旧的 CSV 文件（默认：移动到 preexisting/）

**示例：**

```bash
# 基本用法
./03_run_suite.sh --suite suite_mnist_mlp_family.yaml

# 指定运行标签
./03_run_suite.sh --suite suite_mnist_cnn_family.yaml --tag exp_001

# 清理旧指标文件
./03_run_suite.sh --suite suite_cifar_vgg_family.yaml --clean-metrics
```

### 3. 查看结果

```bash
# 查看本地结果目录
ls -lh ../results/

# 查看特定实验的结果
cat ../results/suite_mnist_mlp_family/20260204_123456/*.csv

# 查看日志
cat ../results/suite_mnist_mlp_family/20260204_123456/master_stdout.log
```

## 📊 实验套件说明

项目包含 5 个预配置的实验套件，每个套件测试一个模型家族：

| 套件文件 | 模型家族 | 模型数量 | 实验数量 |
|---------|---------|---------|---------|
| `suite_mnist_mlp_family.yaml` | MNIST MLP | 9 | 113 |
| `suite_mnist_cnn_family.yaml` | MNIST CNN | 9 | 113 |
| `suite_cifar_cnn_family.yaml` | CIFAR CNN | 9 | 113 |
| `suite_cifar_vgg_family.yaml` | CIFAR VGG | 9 | 113 |
| `suite_cifar_alexnet_family.yaml` | CIFAR AlexNet | 9 | 113 |

### 每个套件包含：

**模型规模：** 9 个模型（S/ES/WS, M/EM/WM, L/EL/WL）

**测试类型：**
- 语义等价测试：3 次/模型（mode: both）
- 性能测试：10 次/模型（mode: both）
- 恶意检测测试：100 次/模型（mode: distributed，最后一个 worker 标记为 Abnormal）

**Worker 分配：**
- S/ES/WS 规模：3 个 worker
- M/EM/WM 规模：6 个 worker
- L/EL/WL 规模：9 个 worker

## 🔧 脚本详细说明

### 01_check_hosts.sh

**功能：** 检查 SSH 连通性和远程环境

**特性：**
- 统一 SSH 选项（ConnectTimeout、StrictHostKeyChecking=no）
- 支持 tab/多空格分隔的 hosts.txt
- 校验 node_id/ip/bind_address 三列齐全
- 使用 `bash -lc` 创建远程目录，避免 shell 差异
- 失败提示包含完整节点信息

**输出：**
```
== Phase 1: Validate hosts file ==
✅ Found hosts file: /path/to/hosts.txt

== Phase 2: Check SSH connectivity ==
Checking master (192.168.1.10, 0.0.0.0:50060)... ✅ OK
Checking worker1 (192.168.1.11, 0.0.0.0:50061)... ✅ OK
...

== Phase 3: Check remote directory setup ==
Checking directories on master (192.168.1.10, 0.0.0.0:50060)... ✅ OK
...

✅ All nodes are reachable via SSH
✅ All remote directories created successfully
```

### 02_deploy.sh

**功能：** 构建并部署到所有节点

**特性：**
- 统一 SSH 选项，rsync 使用 `-e "ssh ..."` 复用
- 部署前预创建远程目录
- bin/ 始终使用 `--delete`（保持二进制同步）
- config/ 和 models/ 默认不删除远程文件，`--clean` 模式才启用 `--delete`
- 支持 tab/多空格分隔的 hosts.txt
- Summary 显示期望二进制数量和实际可执行文件数量

**输出：**
```
== Phase A: Build binaries ==
Building in: /path/to/zkml
Command: cargo build --release --features distributed
✅ Build completed successfully

== Phase B: Stage binaries ==
Staging zkml-master... ✅ OK
Staging zkml-worker... ✅ OK
✅ All binaries staged successfully
Staged executables: 2 (expected: 2)

== Phase C: Sync to remote nodes ==
Files to sync:
  - bin/:    2 files
  - config/: 10 files
  - models/: 45 files

Syncing to master (192.168.1.10, 0.0.0.0:50060)...
  - Creating remote directories... ✅
  - bin/... ✅
  - config/... ✅
  - models/... ✅
...

✅ All files synced successfully
```

### 03_run_suite.sh

**功能：** 运行分布式实验套件

**特性：**
- 使用 suite basename 而非完整路径
- 启动前检查远端 suite 文件是否存在
- Pre-run 阶段处理旧 CSV 文件（移动到 preexisting/ 或删除）
- 统一 SSH 选项用于所有 ssh/scp
- Master 启动后等待 ready 信号（最多 60 秒），不再固定 sleep
- 使用 PID 文件监控进程（`kill -0` 检查），避免 pgrep 误判
- Cleanup 阶段将生成的 CSV 移动到 results 目录
- 使用 `scp -r` 整目录复制，失败时提供详细路径信息
- Master/Worker 都添加 `--hosts config/hosts.txt` 参数

**输出：**
```
== Phase Pre-run: Prepare and validate ==
Checking suite file on master...
✅ Suite file exists: /root/ZKDI_Deploy/config/suite_mnist_mlp_family.yaml

Creating remote results directory on master...
✅ Created: /root/ZKDI_Deploy/results/suite_mnist_mlp_family/20260204_123456

Checking for pre-existing metrics files...
✅ No pre-existing CSV files found

== Phase Start: Launch master and workers ==
Starting master on 192.168.1.10...
✅ Master started (PID: 12345)

Waiting for master to be ready (max 60 seconds)...
✅ Master is ready (after 3s)

Starting workers...
  Starting worker on worker1 (192.168.1.11, 0.0.0.0:50061)... ✅
  Starting worker on worker2 (192.168.1.12, 0.0.0.0:50062)... ✅
  ...
✅ Started 9 workers

== Phase Wait: Monitor master process ==
Monitoring master process on 192.168.1.10 (PID: 12345)...
Still running... (1 minutes elapsed, Master PID: 12345)
Still running... (2 minutes elapsed, Master PID: 12345)
...
Master process has exited (PID: 12345)
✅ Master exited normally

== Phase Cleanup: Stop workers and collect metrics ==
Stopping all workers...
  Stopping worker on worker1 (192.168.1.11, 0.0.0.0:50061)... ✅
  ...
✅ All workers stopped

Collecting generated CSV files on master...
✅ Moved 3 CSV files to /root/ZKDI_Deploy/results/...

== Phase Collect: Retrieve results ==
Copying results from master (192.168.1.10)...
✅ Results copied successfully

Collected files:
  Total files: 15
  - Log files:  10
  - CSV files:  3
  - JSON files: 2

  CSV files:
    - metrics_unified.csv
    - performance_summary.csv
    - malicious_detection.csv

✅ Experiment completed successfully
```

## 🛠️ 故障排查

### SSH 连接失败

```bash
# 检查 SSH 连接
ssh root@192.168.1.10 "echo OK"

# 重新配置 SSH 密钥
ssh-copy-id root@192.168.1.10
```

### 模型文件缺失

```bash
# 检查模型目录
ls -lh models/

# 从 assets 复制
cp ../../assets/models/*.onnx models/
```

### Master 启动失败

```bash
# 查看远程日志
ssh root@192.168.1.10 "cat /root/ZKDI_Deploy/results/.../master_stderr.log"

# 检查端口占用
ssh root@192.168.1.10 "netstat -tuln | grep 50060"
```

### 实验结果为空

```bash
# 查看本地结果
cat ../results/suite_name/tag/master_stdout.log

# 查看远程结果
ssh root@192.168.1.10 "ls -lh /root/ZKDI_Deploy/results/suite_name/tag/"
```

## 📝 配置更新工具

### update_worker_allocation.py

用于批量更新所有套件配置中的 worker 数量：

```bash
cd config
python3 update_worker_allocation.py
```

**功能：**
- 自动识别模型规模（S/M/L）
- 设置对应的 worker 数量（3/6/9）
- 更新所有 5 个套件配置文件

## 🔒 安全注意事项

1. **SSH 密钥管理**
   - 使用强密码保护私钥
   - 定期轮换 SSH 密钥
   - 限制密钥访问权限（`chmod 600 ~/.ssh/id_rsa`）

2. **网络安全**
   - 使用防火墙限制端口访问
   - 仅允许必要的 IP 地址连接
   - 考虑使用 VPN 或专用网络

3. **数据保护**
   - 定期备份实验结果
   - 清理敏感日志信息
   - 限制结果目录访问权限

## 📚 相关文档

- 实验配置格式：`../../experiment/README.md`
- 分布式架构：`../../README.md`
- 模型说明：`../../assets/models/README.md`

## 🆘 获取帮助

如遇问题，请检查：
1. 脚本输出的详细错误信息
2. 远程节点的日志文件
3. SSH 连接和网络配置
4. 模型文件和配置文件完整性

---

**最后更新：** 2026-02-04

