# PowerShell script to generate all ONNX model scales
# Usage: .\src\distributed\script\gen_models.ps1 [--scale S|M|L] [--only model_name]

param(
    [string]$Scale = "",
    [string]$Only = ""
)

$ErrorActionPreference = "Stop"

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  ZKML Model Family Generator - All Scales (S/M/L)" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
try {
    $pythonVersion = python --version 2>&1
    Write-Host "✓ Python found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Python not found! Please install Python 3.8+ and add to PATH" -ForegroundColor Red
    exit 1
}

# Check required packages
Write-Host ""
Write-Host "Checking Python dependencies..." -ForegroundColor Yellow
$packages = @("numpy", "onnx")
foreach ($pkg in $packages) {
    try {
        python -c "import $pkg" 2>$null
        Write-Host "  ✓ $pkg" -ForegroundColor Green
    } catch {
        Write-Host "  ✗ $pkg not found" -ForegroundColor Red
        Write-Host ""
        Write-Host "Installing missing packages..." -ForegroundColor Yellow
        python -m pip install numpy onnx
        break
    }
}

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Generating Model Families" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

# Define model families
$models = @(
    @{Name="mnist_mlp"; Script="src\distributed\asset\generate\gen_mnist_mlp.py"},
    @{Name="mnist_cnn_lenet"; Script="src\distributed\asset\generate\gen_mnist_cnn_lenet.py"},
    @{Name="cifar_cnn"; Script="src\distributed\asset\generate\gen_cifar_cnn.py"},
    @{Name="cifar_vgg_tiny_nopad"; Script="src\distributed\asset\generate\gen_vgg_cnn.py"},
    @{Name="cifar_alexnet_lite_nopad"; Script="src\distributed\asset\generate\gen_alex.py"}
)

# Determine scales to generate
if ($Scale -ne "") {
    $scales = @($Scale)
} else {
    $scales = @("S", "M", "L")
}

# Filter models if --only specified
if ($Only -ne "") {
    $models = $models | Where-Object { $_.Name -eq $Only }
    if ($models.Count -eq 0) {
        Write-Host "ERROR: Model '$Only' not found" -ForegroundColor Red
        exit 1
    }
}

$success = 0
$failed = 0
$total = $models.Count * $scales.Count

foreach ($model in $models) {
    foreach ($scale in $scales) {
        $current = $success + $failed + 1
        Write-Host ""
        Write-Host "[$current/$total] Generating $($model.Name) scale=$scale..." -ForegroundColor Yellow
        
        $cmd = "python $($model.Script) --scale $scale"
        Write-Host "  Command: $cmd" -ForegroundColor Gray
        
        try {
            Invoke-Expression $cmd
            if ($LASTEXITCODE -eq 0) {
                $success++
            } else {
                Write-Host "  ✗ Generation failed!" -ForegroundColor Red
                $failed++
            }
        } catch {
            Write-Host "  ✗ Exception: $_" -ForegroundColor Red
            $failed++
        }
    }
}

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Checking for external data files..." -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

$dataFiles = Get-ChildItem "assets\models\*.onnx.data" -ErrorAction SilentlyContinue
if ($dataFiles) {
    Write-Host "ERROR: Found external data files:" -ForegroundColor Red
    $dataFiles | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    exit 1
} else {
    Write-Host "✓ No external data files found - all models have embedded weights" -ForegroundColor Green
}

Write-Host ""
Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "  Generation Summary" -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

if ($failed -eq 0) {
    Write-Host "  ✓ All $success models generated successfully!" -ForegroundColor Green
} else {
    Write-Host "  Generation complete: $success succeeded, $failed failed" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Generated models:" -ForegroundColor White
Get-ChildItem "assets\models\*.onnx" | ForEach-Object {
    $size = [math]::Round($_.Length / 1MB, 2)
    Write-Host "  - $($_.Name) ($size MB)" -ForegroundColor Gray
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Yellow
Write-Host "  1. Run pipeline tests:" -ForegroundColor White
Write-Host "     cargo test --features distributed --lib test_model_pipeline -- --nocapture --test-threads=1" -ForegroundColor Gray
Write-Host ""
Write-Host "  2. Run smoke tests:" -ForegroundColor White
Write-Host "     cargo test --features distributed test_smoke --lib -- --nocapture --test-threads=1" -ForegroundColor Gray
Write-Host ""

if ($failed -gt 0) {
    exit 1
}
