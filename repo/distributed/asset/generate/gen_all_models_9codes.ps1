#!/usr/bin/env pwsh
# 生成所有 9 个型号代号的 ZKML 模型
# 
# 型号代号：
# - 基准：S, M, L
# - Extend（深度×2）：ES, EM, EL
# - Width（宽度×2）：WS, WM, WL
#
# 每个模型架构都会生成全部 9 个型号

$ErrorActionPreference = "Stop"

Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "🚀 生成所有 9 个型号代号的 ZKML 模型" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# 9 个型号代号
$modelCodes = @("S", "M", "L", "ES", "EM", "EL", "WS", "WM", "WL")

# 模型架构脚本映射
$architectures = @{
    "MNIST-MLP" = "gen_mnist_mlp.py"
    "MNIST-CNN-LeNet" = "gen_mnist_cnn_lenet.py"
    "CIFAR-CNN" = "gen_cifar_cnn.py"
    "CIFAR-VGG-Tiny-NoPad" = "gen_vgg_cnn.py"
    "CIFAR-AlexNet-Lite-NoPad" = "gen_alex.py"
}

$totalModels = $architectures.Count * $modelCodes.Count
$currentModel = 0
$successCount = 0
$failCount = 0
$results = @()

function Generate-Model {
    param(
        [string]$ArchName,
        [string]$Script,
        [string]$ModelCode
    )
    
    $script:currentModel++
    $modelName = "$ArchName-$ModelCode"
    
    Write-Host "----------------------------------------------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host "[$script:currentModel/$totalModels] 生成: $modelName" -ForegroundColor Yellow
    Write-Host "----------------------------------------------------------------------------------------------------" -ForegroundColor Yellow
    
    $scriptPath = Join-Path $scriptDir $Script
    
    try {
        $output = & python $scriptPath --model $ModelCode 2>&1
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✅ 成功: $modelName" -ForegroundColor Green
            $script:successCount++
            $script:results += @{Name=$modelName; Status="✅ PASS"; Output=$output}
        } else {
            Write-Host "❌ 失败: $modelName" -ForegroundColor Red
            Write-Host "错误输出: $output" -ForegroundColor Red
            $script:failCount++
            $script:results += @{Name=$modelName; Status="❌ FAIL"; Output=$output}
        }
    } catch {
        Write-Host "❌ 异常: $modelName - $_" -ForegroundColor Red
        $script:failCount++
        $script:results += @{Name=$modelName; Status="❌ FAIL"; Output=$_.Exception.Message}
    }
    
    Write-Host ""
}

# 为每个架构生成所有 9 个型号
foreach ($arch in $architectures.GetEnumerator()) {
    $archName = $arch.Key
    $script = $arch.Value
    
    Write-Host "====================================================================================================" -ForegroundColor Magenta
    Write-Host "📦 架构: $archName" -ForegroundColor Magenta
    Write-Host "====================================================================================================" -ForegroundColor Magenta
    Write-Host ""
    
    foreach ($code in $modelCodes) {
        Generate-Model -ArchName $archName -Script $script -ModelCode $code
    }
}

# 汇总报告
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "📊 生成汇总报告" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""

# 按架构分组显示
foreach ($arch in $architectures.Keys) {
    Write-Host "[$arch]" -ForegroundColor Cyan
    $archResults = $results | Where-Object { $_.Name -like "$arch-*" }
    foreach ($result in $archResults) {
        $code = $result.Name -replace "^$arch-", ""
        Write-Host "  $($result.Status) $code" -NoNewline
        
        # 显示参数信息（从输出中提取）
        if ($result.Status -eq "✅ PASS" -and $result.Output -match "Params: ([\d,]+)") {
            Write-Host " - Params: $($matches[1])" -ForegroundColor Gray
        } else {
            Write-Host ""
        }
    }
    Write-Host ""
}

Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "总计: $totalModels | 成功: $successCount | 失败: $failCount" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan

if ($failCount -gt 0) {
    Write-Host ""
    Write-Host "⚠️  部分模型生成失败，请检查上面的输出。" -ForegroundColor Red
    Write-Host ""
    Write-Host "失败的模型：" -ForegroundColor Red
    foreach ($result in $results) {
        if ($result.Status -eq "❌ FAIL") {
            Write-Host "  - $($result.Name)" -ForegroundColor Red
        }
    }
    exit 1
} else {
    Write-Host ""
    Write-Host "🎉 所有 $totalModels 个模型生成成功！" -ForegroundColor Green
    Write-Host ""
    Write-Host "模型保存位置: src/distributed/asset/models/" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "型号代号说明：" -ForegroundColor Cyan
    Write-Host "  基准版本：S (小), M (中), L (大)" -ForegroundColor White
    Write-Host "  深度扩展：ES, EM, EL (层数×2)" -ForegroundColor White
    Write-Host "  宽度扩展：WS, WM, WL (通道×2)" -ForegroundColor White
    exit 0
}

