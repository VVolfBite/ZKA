# 本机多进程部署 - 验证清单

## 📋 验证步骤

### 前置检查

- [ ] 确认所有模型文件已生成（13个 .onnx 文件）
- [ ] 确认端口 43111-43123 未被占用
- [ ] 确认有足够磁盘空间（至少 500MB）

### 快速验证命令

```powershell
# Windows - 检查模型文件
Get-ChildItem src\distributed\asset\models\*.onnx | Measure-Object

# Windows - 检查端口占用
netstat -ano | findstr "43111"
netstat -ano | findstr "43121"
netstat -ano | findstr "43122"
netstat -ano | findstr "43123"

# Windows - 运行烟雾测试
.\src\distributed\script\local_cluster_smoke.ps1
```

```bash
# Linux/macOS - 检查模型文件
ls -lh src/distributed/asset/models/*.onnx | wc -l

# Linux/macOS - 检查端口占用
lsof -i :43111
lsof -i :43121
lsof -i :43122
lsof -i :43123

# Linux/macOS - 运行烟雾测试
./src/distributed/script/local_cluster_smoke.sh
```

---

## ✅ 验收标准

### 1. 脚本执行成功

- [ ] 脚本正常启动，无语法错误
- [ ] 显示彩色输出和进度信息
- [ ] 所有步骤（1-8）都成功完成

### 2. 进程管理

- [ ] Master 进程成功启动（PID 显示）
- [ ] 3 个 Worker 进程成功启动（PID 显示）
- [ ] 脚本结束后所有进程被清理
- [ ] 运行 `Get-Process zkml-*` 或 `ps aux | grep zkml` 无结果

### 3. Worker 注册

- [ ] 所有 3 个 workers 在 60 秒内注册
- [ ] Master 日志显示 "Worker 1 registered"
- [ ] Master 日志显示 "Worker 2 registered"
- [ ] Master 日志显示 "Worker 3 registered"

### 4. 实验执行

- [ ] 2 个实验在 5 分钟内完成
- [ ] 无错误或异常退出
- [ ] Master 日志显示实验进度

### 5. 输出生成

- [ ] `outputs/localhost_smoke_<timestamp>/` 目录存在
- [ ] `metrics_unified.csv` 文件存在
- [ ] `metrics_unified.csv` 文件非空（> 100 bytes）
- [ ] `logs/` 目录包含 8 个日志文件
- [ ] 所有日志文件非空

### 6. 日志内容验证

```powershell
# Windows - 检查 master 日志
Select-String -Path "outputs/localhost_smoke_*/logs/master_stdout.log" -Pattern "Worker.*registered"
Select-String -Path "outputs/localhost_smoke_*/logs/master_stdout.log" -Pattern "Experiment.*complete"

# Linux/macOS - 检查 master 日志
grep "Worker.*registered" outputs/localhost_smoke_*/logs/master_stdout.log
grep "Experiment.*complete" outputs/localhost_smoke_*/logs/master_stdout.log
```

- [ ] Master 日志包含 "Worker registered" (至少 3 次)
- [ ] Master 日志包含实验完成信息
- [ ] Worker 日志包含 "Registered with master"
- [ ] 无 "ERROR" 或 "PANIC" 关键字

### 7. Metrics 验证

```powershell
# Windows - 查看 metrics
Get-Content outputs/localhost_smoke_*/metrics_unified.csv | Select-Object -First 10

# Linux/macOS - 查看 metrics
head -10 outputs/localhost_smoke_*/metrics_unified.csv
```

- [ ] CSV 文件包含表头
- [ ] CSV 文件包含至少 2 行数据（2 个实验）
- [ ] 包含必要的列：experiment_name, e2e_time_ms, proving_time_ms 等

---

## 🔍 详细验证

### 验证 1: 文件结构

```powershell
# Windows
tree /F outputs\localhost_smoke_* | Select-String -Pattern "\.log|\.csv"

# Linux/macOS
find outputs/localhost_smoke_* -type f
```

期望输出：
```
outputs/localhost_smoke_<timestamp>/
├── logs/
│   ├── master_stdout.log
│   ├── master_stderr.log
│   ├── worker1_stdout.log
│   ├── worker1_stderr.log
│   ├── worker2_stdout.log
│   ├── worker2_stderr.log
│   ├── worker3_stdout.log
│   └── worker3_stderr.log
└── metrics_unified.csv
```

### 验证 2: 进程清理

```powershell
# Windows - 运行脚本后检查
Get-Process zkml-* -ErrorAction SilentlyContinue
# 应该返回空（无进程）

# Linux/macOS - 运行脚本后检查
ps aux | grep zkml | grep -v grep
# 应该返回空（无进程）
```

### 验证 3: 端口释放

```powershell
# Windows
netstat -ano | findstr "43111"
netstat -ano | findstr "4312"
# 应该返回空（端口已释放）

# Linux/macOS
lsof -i :43111
lsof -i :43121-43123
# 应该返回空（端口已释放）
```

### 验证 4: 日志内容

```powershell
# Windows - 检查关键日志
$masterLog = Get-Content "outputs/localhost_smoke_*/logs/master_stdout.log" -Raw

# 应该包含这些关键字
$masterLog -match "Master.*listening"
$masterLog -match "Worker 1 registered"
$masterLog -match "Worker 2 registered"
$masterLog -match "Worker 3 registered"
$masterLog -match "smoke_performance"
$masterLog -match "smoke_equivalence"
```

### 验证 5: Metrics 内容

```powershell
# Windows - 解析 CSV
Import-Csv "outputs/localhost_smoke_*/metrics_unified.csv" | Format-Table

# 应该看到 2 行数据
# experiment_name 应该包含 "smoke_performance" 和 "smoke_equivalence"
# e2e_time_ms 应该是正数
# proving_time_ms 应该是正数
```

---

## 🐛 故障排查

### 问题 1: 脚本无法启动

**症状**: 脚本报错或无法执行

**检查**:
```powershell
# Windows - 检查执行策略
Get-ExecutionPolicy
# 应该是 RemoteSigned 或 Unrestricted

# 如果不是，运行：
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

```bash
# Linux/macOS - 检查脚本权限
ls -l src/distributed/script/local_cluster_smoke.sh
# 应该有执行权限 (x)

# 如果没有，运行：
chmod +x src/distributed/script/local_cluster_smoke.sh
```

### 问题 2: 构建失败

**症状**: "Failed to build zkml-master" 或 "Failed to build zkml-worker"

**检查**:
```powershell
# 手动构建测试
cargo build --release --features distributed --bin zkml-master
cargo build --release --features distributed --bin zkml-worker

# 查看详细错误
```

### 问题 3: Worker 注册失败

**症状**: "Workers failed to register within 60s"

**检查**:
```powershell
# 查看 master 日志
cat outputs/localhost_smoke_*/logs/master_stdout.log
cat outputs/localhost_smoke_*/logs/master_stderr.log

# 查看 worker 日志
cat outputs/localhost_smoke_*/logs/worker1_stdout.log
cat outputs/localhost_smoke_*/logs/worker1_stderr.log
```

**常见原因**:
- 端口被占用
- 防火墙阻止
- Suite 配置错误
- 模型文件缺失

### 问题 4: 实验超时

**症状**: "Experiments did not complete within 300s"

**检查**:
```powershell
# 实时查看 master 日志
tail -f outputs/localhost_smoke_*/logs/master_stdout.log
```

**常见原因**:
- 模型文件损坏
- Worker 计算卡住
- 内存不足
- 磁盘空间不足

### 问题 5: Metrics 文件缺失

**症状**: "Metrics file not found"

**检查**:
```powershell
# 查看输出目录
ls -R outputs/localhost_smoke_*

# 查看 master 日志末尾
tail -50 outputs/localhost_smoke_*/logs/master_stdout.log
```

**常见原因**:
- 实验未完成
- 输出路径配置错误
- 磁盘写入失败

---

## 📊 性能基准

### 预期时间（参考）

| 阶段 | 预期时间 | 说明 |
|------|---------|------|
| 构建 | 30-60s | 首次构建，后续更快 |
| 启动 | 3-5s | Master + 3 Workers |
| 注册 | 2-5s | Workers 注册到 Master |
| 实验 | 60-120s | 2 个实验 |
| 清理 | 1-2s | 进程清理 |
| **总计** | **2-3 分钟** | 完整流程 |

### 预期资源使用

| 资源 | 预期值 | 说明 |
|------|--------|------|
| CPU | 50-80% | 4 个进程并行 |
| 内存 | 1-2 GB | 总计 |
| 磁盘 | 100-200 MB | 输出文件 |
| 网络 | 本地回环 | 无外网流量 |

---

## ✅ 最终验收

### 完整验收命令

```powershell
# Windows - 完整验收脚本
$timestamp = (Get-ChildItem outputs/localhost_smoke_* | Sort-Object LastWriteTime -Descending | Select-Object -First 1).Name

Write-Host "=== 验收报告 ===" -ForegroundColor Cyan

# 1. 检查进程
Write-Host "`n1. 进程清理:" -ForegroundColor Yellow
$processes = Get-Process zkml-* -ErrorAction SilentlyContinue
if ($processes) {
    Write-Host "  ❌ 发现残留进程: $($processes.Count)" -ForegroundColor Red
} else {
    Write-Host "  ✅ 无残留进程" -ForegroundColor Green
}

# 2. 检查文件
Write-Host "`n2. 输出文件:" -ForegroundColor Yellow
$metricsFile = "outputs/$timestamp/metrics_unified.csv"
if (Test-Path $metricsFile) {
    $size = (Get-Item $metricsFile).Length
    Write-Host "  ✅ Metrics 文件存在 ($size bytes)" -ForegroundColor Green
} else {
    Write-Host "  ❌ Metrics 文件缺失" -ForegroundColor Red
}

# 3. 检查日志
Write-Host "`n3. 日志文件:" -ForegroundColor Yellow
$logCount = (Get-ChildItem "outputs/$timestamp/logs/*.log").Count
if ($logCount -eq 8) {
    Write-Host "  ✅ 所有日志文件存在 ($logCount/8)" -ForegroundColor Green
} else {
    Write-Host "  ❌ 日志文件不完整 ($logCount/8)" -ForegroundColor Red
}

# 4. 检查 Worker 注册
Write-Host "`n4. Worker 注册:" -ForegroundColor Yellow
$masterLog = Get-Content "outputs/$timestamp/logs/master_stdout.log" -Raw
$registeredCount = ([regex]::Matches($masterLog, "Worker \d+ registered")).Count
if ($registeredCount -ge 3) {
    Write-Host "  ✅ 所有 Workers 已注册 ($registeredCount/3)" -ForegroundColor Green
} else {
    Write-Host "  ❌ Workers 注册不完整 ($registeredCount/3)" -ForegroundColor Red
}

# 5. 检查实验
Write-Host "`n5. 实验执行:" -ForegroundColor Yellow
$experiments = Import-Csv $metricsFile
if ($experiments.Count -ge 2) {
    Write-Host "  ✅ 实验完成 ($($experiments.Count)/2)" -ForegroundColor Green
    $experiments | Format-Table experiment_name, e2e_time_ms, proving_time_ms
} else {
    Write-Host "  ❌ 实验未完成 ($($experiments.Count)/2)" -ForegroundColor Red
}

Write-Host "`n=== 验收完成 ===" -ForegroundColor Cyan
```

### 通过标准

所有以下条件必须满足：

- ✅ 无残留进程
- ✅ Metrics 文件存在且 > 100 bytes
- ✅ 8 个日志文件都存在
- ✅ 3 个 Workers 都注册成功
- ✅ 2 个实验都完成
- ✅ 无 ERROR 或 PANIC 日志

---

## 📝 验证报告模板

```markdown
# 本机多进程部署验证报告

**验证时间**: <timestamp>
**验证人**: <name>
**操作系统**: <Windows/Linux/macOS>

## 验证结果

- [ ] 脚本执行成功
- [ ] 进程管理正常
- [ ] Worker 注册成功
- [ ] 实验执行完成
- [ ] 输出文件正确
- [ ] 进程清理完成

## 性能数据

- 总运行时间: <X> 分钟
- 构建时间: <X> 秒
- 实验时间: <X> 秒
- Metrics 文件大小: <X> bytes
- 日志总大小: <X> MB

## 问题记录

<如有问题，记录在此>

## 结论

[ ] ✅ 验收通过
[ ] ❌ 验收失败（原因：<reason>）
```

---

**创建时间**: 2026-02-03  
**版本**: v1.0
