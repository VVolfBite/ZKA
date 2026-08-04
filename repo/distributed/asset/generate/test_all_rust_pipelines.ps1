#!/usr/bin/env pwsh
# 一口气运行所有模型的完整 Pipeline 测试
# 
# 这个脚本会运行 test_model_pipeline.rs 中所有模型的测试

$ErrorActionPreference = "Stop"

Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "🚀 一口气测试所有模型的完整 Pipeline" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "测试内容（每个模型）："
Write-Host "  1. 加载模型"
Write-Host "  2. 推理"
Write-Host "  3. 量化"
Write-Host "  4. 本地证明+验证"
Write-Host "  5. 分布式证明+验证"
Write-Host "  6. 等价性检查"
Write-Host ""
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""

# 所有测试列表
$tests = @(
    # 基准模型 (S/M/L)
    @{Name="MNIST-MLP-S"; Test="test_model_pipeline_mnist_mlp"},
    @{Name="MNIST-CNN-S"; Test="test_model_pipeline_mnist_cnn"},
    @{Name="CIFAR-CNN-S"; Test="test_model_pipeline_cifar_cnn"},
    
    # 深度扩展模型 (ES/EM/EL)
    @{Name="MNIST-MLP-ES"; Test="test_model_pipeline_mnist_mlp_es"},
    @{Name="MNIST-MLP-EM"; Test="test_model_pipeline_mnist_mlp_em"},
    @{Name="MNIST-CNN-ES"; Test="test_model_pipeline_mnist_cnn_es"},
    @{Name="MNIST-CNN-EM"; Test="test_model_pipeline_mnist_cnn_em"},
    @{Name="CIFAR-CNN-EM"; Test="test_model_pipeline_cifar_cnn_em"},
    @{Name="CIFAR-CNN-EL"; Test="test_model_pipeline_cifar_cnn_el"},
    
    # 宽度扩展模型 (WS/WM/WL)
    @{Name="MNIST-MLP-WS"; Test="test_model_pipeline_mnist_mlp_ws"},
    @{Name="MNIST-MLP-WM"; Test="test_model_pipeline_mnist_mlp_wm"},
    @{Name="MNIST-CNN-WS"; Test="test_model_pipeline_mnist_cnn_ws"},
    @{Name="MNIST-CNN-WM"; Test="test_model_pipeline_mnist_cnn_wm"},
    @{Name="CIFAR-CNN-WM"; Test="test_model_pipeline_cifar_cnn_wm"},
    @{Name="CIFAR-CNN-WL"; Test="test_model_pipeline_cifar_cnn_wl"}
)

$totalTests = $tests.Count
$passedCount = 0
$failedCount = 0
$results = @()

$startTime = Get-Date

foreach ($i in 0..($tests.Count - 1)) {
    $test = $tests[$i]
    $current = $i + 1
    
    Write-Host "----------------------------------------------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host "[$current/$totalTests] 🔬 测试 $($test.Name)" -ForegroundColor Yellow
    Write-Host "    测试函数: $($test.Test)" -ForegroundColor Yellow
    Write-Host "----------------------------------------------------------------------------------------------------" -ForegroundColor Yellow
    
    $testStartTime = Get-Date
    
    try {
        $output = cargo test --features distributed $($test.Test) -- --nocapture 2>&1
        $exitCode = $LASTEXITCODE
        
        $elapsed = (Get-Date) - $testStartTime
        $elapsedSeconds = [math]::Round($elapsed.TotalSeconds, 1)
        
        if ($exitCode -eq 0) {
            Write-Host "    ✅ 通过 ($elapsedSeconds`s)" -ForegroundColor Green
            $passedCount++
            $results += @{Name=$test.Name; Status="✅ PASS"; Time="$elapsedSeconds`s"}
        } else {
            Write-Host "    ❌ 失败 ($elapsedSeconds`s)" -ForegroundColor Red
            $failedCount++
            $results += @{Name=$test.Name; Status="❌ FAIL"; Time="$elapsedSeconds`s"}
        }
    } catch {
        $elapsed = (Get-Date) - $testStartTime
        $elapsedSeconds = [math]::Round($elapsed.TotalSeconds, 1)
        Write-Host "    ❌ 异常 ($elapsedSeconds`s): $_" -ForegroundColor Red
        $failedCount++
        $results += @{Name=$test.Name; Status="❌ FAIL"; Time="$elapsedSeconds`s"}
    }
    
    Write-Host ""
}

$totalElapsed = (Get-Date) - $startTime
$totalMinutes = [math]::Round($totalElapsed.TotalMinutes, 1)
$totalSeconds = [math]::Round($totalElapsed.TotalSeconds, 1)

# 总结报告
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "📊 测试总结报告" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "总耗时: $totalMinutes 分钟 ($totalSeconds`s)"
Write-Host ""
Write-Host "总测试数: $totalTests"
Write-Host "  ✅ 通过: $passedCount" -ForegroundColor Green
Write-Host "  ❌ 失败: $failedCount" -ForegroundColor Red
Write-Host "  通过率: $([math]::Round($passedCount/$totalTests*100, 1))%"
Write-Host ""

Write-Host "----------------------------------------------------------------------------------------------------"
Write-Host "详细结果："
Write-Host "----------------------------------------------------------------------------------------------------"

foreach ($result in $results) {
    $status = $result.Status
    $name = $result.Name
    $time = $result.Time
    
    if ($status -eq "✅ PASS") {
        Write-Host "$status $name" -NoNewline -ForegroundColor Green
        Write-Host " ($time)" -ForegroundColor Gray
    } else {
        Write-Host "$status $name" -NoNewline -ForegroundColor Red
        Write-Host " ($time)" -ForegroundColor Gray
    }
}

Write-Host ""
Write-Host "=====================================================================================================" -ForegroundColor Cyan

if ($failedCount -eq 0) {
    Write-Host ""
    Write-Host "🎉 恭喜！所有 $totalTests 个测试都通过了！" -ForegroundColor Green
    Write-Host ""
    Write-Host "✅ 所有 9 个型号代号的模型都成功通过完整 pipeline 测试" -ForegroundColor Green
    Write-Host "✅ 包括：加载、推理、量化、本地证明、分布式证明、等价性验证" -ForegroundColor Green
    Write-Host ""
    exit 0
} else {
    Write-Host ""
    Write-Host "⚠️  $failedCount 个测试失败" -ForegroundColor Red
    Write-Host ""
    Write-Host "失败的测试："
    foreach ($result in $results) {
        if ($result.Status -eq "❌ FAIL") {
            Write-Host "  - $($result.Name)" -ForegroundColor Red
        }
    }
    Write-Host ""
    exit 1
}

