#!/usr/bin/env pwsh
# Generate all required ZKML models in one go
# 
# Models to generate:
# - MNIST-MLP: S/M/L
# - MNIST-CNN: S/M/L
# - CIFAR-CNN: S/M/L
# - CIFAR-VGG-Tiny-NoPad: S/M
# - CIFAR-AlexNet-Lite-NoPad: S/M

$ErrorActionPreference = "Stop"

Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "🚀 Generating ALL ZKML Models" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$totalModels = 13
$currentModel = 0
$successCount = 0
$failCount = 0
$results = @()

function Generate-Model {
    param(
        [string]$Script,
        [string]$Scale,
        [string]$Name
    )
    
    $script:currentModel++
    Write-Host "----------------------------------------------------------------------------------------------------" -ForegroundColor Yellow
    Write-Host "[$script:currentModel/$totalModels] Generating: $Name (Scale: $Scale)" -ForegroundColor Yellow
    Write-Host "----------------------------------------------------------------------------------------------------" -ForegroundColor Yellow
    
    $scriptPath = Join-Path $scriptDir $Script
    
    try {
        if ($Scale) {
            $output = & python $scriptPath --scale $Scale 2>&1
        } else {
            $output = & python $scriptPath 2>&1
        }
        
        if ($LASTEXITCODE -eq 0) {
            Write-Host "✅ SUCCESS: $Name" -ForegroundColor Green
            $script:successCount++
            $script:results += @{Name=$Name; Status="✅ PASS"; Output=$output}
        } else {
            Write-Host "❌ FAILED: $Name" -ForegroundColor Red
            Write-Host "Error output: $output" -ForegroundColor Red
            $script:failCount++
            $script:results += @{Name=$Name; Status="❌ FAIL"; Output=$output}
        }
    } catch {
        Write-Host "❌ EXCEPTION: $Name - $_" -ForegroundColor Red
        $script:failCount++
        $script:results += @{Name=$Name; Status="❌ FAIL"; Output=$_.Exception.Message}
    }
    
    Write-Host ""
}

# MNIST-MLP: S/M/L
Generate-Model "gen_mnist_mlp.py" "S" "MNIST-MLP-S"
Generate-Model "gen_mnist_mlp.py" "M" "MNIST-MLP-M"
Generate-Model "gen_mnist_mlp.py" "L" "MNIST-MLP-L"

# MNIST-CNN: S/M/L
Generate-Model "gen_mnist_cnn_lenet.py" "S" "MNIST-CNN-S"
Generate-Model "gen_mnist_cnn_lenet.py" "M" "MNIST-CNN-M"
Generate-Model "gen_mnist_cnn_lenet.py" "L" "MNIST-CNN-L"

# CIFAR-CNN: S/M/L
Generate-Model "gen_cifar_cnn.py" "S" "CIFAR-CNN-S"
Generate-Model "gen_cifar_cnn.py" "M" "CIFAR-CNN-M"
Generate-Model "gen_cifar_cnn.py" "L" "CIFAR-CNN-L"

# CIFAR-VGG-Tiny-NoPad: S/M
Generate-Model "gen_vgg_cnn.py" "S" "CIFAR-VGG-Tiny-NoPad-S"
Generate-Model "gen_vgg_cnn.py" "M" "CIFAR-VGG-Tiny-NoPad-M"

# CIFAR-AlexNet-Lite-NoPad: S/M
Generate-Model "gen_alex.py" "S" "CIFAR-AlexNet-Lite-NoPad-S"
Generate-Model "gen_alex.py" "M" "CIFAR-AlexNet-Lite-NoPad-M"

# Summary
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "📊 GENERATION SUMMARY" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host ""

foreach ($result in $results) {
    Write-Host "$($result.Status) - $($result.Name)"
}

Write-Host ""
Write-Host "=====================================================================================================" -ForegroundColor Cyan
Write-Host "Total: $totalModels | Success: $successCount | Failed: $failCount" -ForegroundColor Cyan
Write-Host "=====================================================================================================" -ForegroundColor Cyan

if ($failCount -gt 0) {
    Write-Host ""
    Write-Host "⚠️  Some models failed to generate. Check the output above for details." -ForegroundColor Red
    exit 1
} else {
    Write-Host ""
    Write-Host "🎉 ALL $totalModels MODELS GENERATED SUCCESSFULLY!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Models saved to: src/distributed/asset/models/" -ForegroundColor Cyan
    exit 0
}
