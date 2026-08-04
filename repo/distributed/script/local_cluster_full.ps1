#!/usr/bin/env pwsh
# ZKML Local Cluster Full Test - Windows PowerShell (Workdir Version)
# 
# Runs a local multi-process cluster (1 master + 3 workers) with workdir isolation
# Usage: .\local_cluster_full.ps1 [suite_path]
# Example: .\local_cluster_full.ps1 src/distributed/experiment/example_suite_localhost_full_correct.yaml

param(
    [string]$SuitePath = "src/distributed/experiment/example_suite_localhost_full_correct.yaml"
)

$ErrorActionPreference = "Stop"

# Get repo root (script is in src/distributed/script/)
$SCRIPT_DIR = Split-Path -Parent $MyInvocation.MyCommand.Path
$REPO_ROOT = Resolve-Path "$SCRIPT_DIR\..\..\..\"

# Configuration
$MASTER_BIND = "127.0.0.1:43111"
$WORKER_BINDS = @("127.0.0.1:43121", "127.0.0.1:43122", "127.0.0.1:43123")
$TIMESTAMP = Get-Date -Format "yyyyMMdd_HHmmss"

# Workdir configuration
$ZKDI_WORKDIR = if ($env:ZKDI_WORKDIR) { $env:ZKDI_WORKDIR } else { "D:\ZKDI" }
$RUN_DIR = "$ZKDI_WORKDIR\localhost_full_$TIMESTAMP"
$OUTPUTS_DIR = "$RUN_DIR\outputs"
$LOG_DIR = "$OUTPUTS_DIR\logs"

# Binary paths (use repo root target dir)
$MASTER_EXE = "$REPO_ROOT\target\release\zkml-master.exe"
$WORKER_EXE = "$REPO_ROOT\target\release\zkml-worker.exe"

# Color output functions
function Write-Info { param($msg) Write-Host "[INFO] $msg" -ForegroundColor Cyan }
function Write-Success { param($msg) Write-Host "[SUCCESS] $msg" -ForegroundColor Green }
function Write-Error { param($msg) Write-Host "[ERROR] $msg" -ForegroundColor Red }
function Write-Step { param($msg) Write-Host "`n========================================" -ForegroundColor Yellow; Write-Host $msg -ForegroundColor Yellow; Write-Host "========================================`n" -ForegroundColor Yellow }

# Cleanup function
function Cleanup-Processes {
    Write-Info "Cleaning up processes..."
    
    # Kill workers
    Get-Process -Name "zkml-worker" -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Info "Killing worker process (PID: $($_.Id))"
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    
    # Kill master
    Get-Process -Name "zkml-master" -ErrorAction SilentlyContinue | ForEach-Object {
        Write-Info "Killing master process (PID: $($_.Id))"
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    
    Start-Sleep -Seconds 1
    Write-Success "Cleanup complete"
}

# Trap to ensure cleanup on exit
trap {
    Write-Error "Script interrupted or failed: $_"
    Cleanup-Processes
    exit 1
}

# Main script
try {
    Write-Step "ZKML Local Cluster Full Test (Workdir Version)"
    
    # Resolve suite path
    $resolvedSuitePath = if ([System.IO.Path]::IsPathRooted($SuitePath)) {
        $SuitePath
    } else {
        Join-Path $REPO_ROOT $SuitePath
    }
    
    # Verify suite file exists
    if (-not (Test-Path $resolvedSuitePath)) {
        Write-Error "Suite file not found: $resolvedSuitePath"
        exit 1
    }
    Write-Info "Using suite: $resolvedSuitePath"
    Write-Info "Repo root: $REPO_ROOT"
    Write-Info "Workdir: $ZKDI_WORKDIR"
    
    # Create workdir structure
    Write-Info "Creating workdir structure..."
    New-Item -ItemType Directory -Force -Path $RUN_DIR | Out-Null
    New-Item -ItemType Directory -Force -Path $OUTPUTS_DIR | Out-Null
    New-Item -ItemType Directory -Force -Path $LOG_DIR | Out-Null
    Write-Success "Workdir created: $RUN_DIR"
    Write-Info "Logs will be written to: $LOG_DIR"
    
    # Clean up any existing processes
    Write-Step "Step 1: Cleanup existing processes"
    Cleanup-Processes
    
    # Stage Assets: Copy models and suite to run dir
    Write-Step "Step 2: Stage Assets"
    Write-Info "Locating model assets..."
    
    # Try to find model source directory (按优先级)
    $modelSourceDir = $null
    $candidateDirs = @(
        "$REPO_ROOT\src\distributed\asset\models",
        "$REPO_ROOT\assets\models"
    )
    
    foreach ($dir in $candidateDirs) {
        if (Test-Path $dir) {
            $modelSourceDir = $dir
            Write-Info "Found model directory: $modelSourceDir"
            break
        }
    }
    
    if (-not $modelSourceDir) {
        Write-Error "Model directory not found! Tried:"
        foreach ($dir in $candidateDirs) {
            Write-Error "  - $dir"
        }
        Write-Error "Please run model generation scripts first."
        exit 1
    }
    
    # Copy models to run dir
    $modelTargetDir = "$RUN_DIR\assets\models"
    Write-Info "Copying models to: $modelTargetDir"
    New-Item -ItemType Directory -Force -Path $modelTargetDir | Out-Null
    Copy-Item "$modelSourceDir\*" $modelTargetDir -Force
    
    # Verify critical model exists
    $criticalModel = "$modelTargetDir\mnist_mlp_S.onnx"
    if (-not (Test-Path $criticalModel)) {
        Write-Error "Critical model not found after copy: $criticalModel"
        Write-Error "Files in target directory:"
        Get-ChildItem $modelTargetDir | ForEach-Object { Write-Error "  - $($_.Name)" }
        exit 1
    }
    Write-Success "Models copied successfully (verified mnist_mlp_S.onnx exists)"
    
    # Copy suite file to run dir
    $suiteTargetPath = "$RUN_DIR\suite.yaml"
    Write-Info "Copying suite file to: $suiteTargetPath"
    Copy-Item $resolvedSuitePath $suiteTargetPath -Force
    Write-Success "Suite file copied successfully"
    
    # Build binaries (once in repo)
    Write-Step "Step 3: Building binaries"
    Write-Info "Repo root: $REPO_ROOT"
    Write-Info "Current directory: $(Get-Location)"
    
    # Change to repo root for build
    Push-Location $REPO_ROOT
    
    try {
        # Set CARGO_TARGET_DIR to ensure consistent target directory
        $env:CARGO_TARGET_DIR = Join-Path $REPO_ROOT "target"
        Write-Info "CARGO_TARGET_DIR: $env:CARGO_TARGET_DIR"
        
        Write-Info "Building zkml-master..."
        cargo build --release --features distributed --bin zkml-master
        $masterBuildExit = $LASTEXITCODE
        
        Write-Info "Building zkml-worker..."
        cargo build --release --features distributed --bin zkml-worker
        $workerBuildExit = $LASTEXITCODE
        
        # Verify binaries exist
        if (-not (Test-Path $MASTER_EXE)) {
            Write-Error "zkml-master.exe not found after build!"
            Write-Error "  Current directory: $(Get-Location)"
            Write-Error "  Repo root: $REPO_ROOT"
            Write-Error "  Expected path: $MASTER_EXE"
            Write-Error "  Master build exit code: $masterBuildExit"
            Write-Error "  Files in target\release:"
            Get-ChildItem "$REPO_ROOT\target\release\zkml-*.exe" -ErrorAction SilentlyContinue | ForEach-Object {
                Write-Error "    $($_.FullName)"
            }
            exit 1
        }
        
        if (-not (Test-Path $WORKER_EXE)) {
            Write-Error "zkml-worker.exe not found after build!"
            Write-Error "  Current directory: $(Get-Location)"
            Write-Error "  Repo root: $REPO_ROOT"
            Write-Error "  Expected path: $WORKER_EXE"
            Write-Error "  Worker build exit code: $workerBuildExit"
            Write-Error "  Files in target\release:"
            Get-ChildItem "$REPO_ROOT\target\release\zkml-*.exe" -ErrorAction SilentlyContinue | ForEach-Object {
                Write-Error "    $($_.FullName)"
            }
            exit 1
        }
        
        Write-Success "Binaries built successfully"
        Write-Info "  Master: $MASTER_EXE"
        Write-Info "  Worker: $WORKER_EXE"
        
    } finally {
        Pop-Location
    }
    
    # Start master
    Write-Step "Step 4: Starting master"
    $env:MASTER_BIND_ADDRESS = $MASTER_BIND
    $env:ZKML_LOG_DIR = $LOG_DIR
    Write-Info "Master bind address: $MASTER_BIND"
    Write-Info "ZKML_LOG_DIR: $LOG_DIR"
    Write-Info "Master working directory: $RUN_DIR"
    Write-Info "Master suite path: $suiteTargetPath"
    Write-Info "Master stdout: $LOG_DIR\master_stdout.log"
    Write-Info "Master stderr: $LOG_DIR\master_stderr.log"
    
    $masterProcess = Start-Process -FilePath $MASTER_EXE `
        -ArgumentList "--suite", $suiteTargetPath `
        -WorkingDirectory $RUN_DIR `
        -RedirectStandardOutput "$LOG_DIR\master_stdout.log" `
        -RedirectStandardError "$LOG_DIR\master_stderr.log" `
        -PassThru `
        -NoNewWindow
    
    Write-Success "Master started (PID: $($masterProcess.Id))"
    Start-Sleep -Seconds 2
    
    # Start workers
    Write-Step "Step 5: Starting workers"
    $workerProcesses = @()
    
    for ($i = 0; $i -lt $WORKER_BINDS.Length; $i++) {
        $workerBind = $WORKER_BINDS[$i]
        $workerId = $i + 1
        
        Write-Info "Starting worker $workerId at $workerBind"
        
        $env:ZKML_BIND_ADDR = $workerBind
        $env:ZKML_LOG_DIR = $LOG_DIR
        
        $workerProcess = Start-Process -FilePath $WORKER_EXE `
            -ArgumentList "--suite", $suiteTargetPath `
            -WorkingDirectory $RUN_DIR `
            -RedirectStandardOutput "$LOG_DIR\worker${workerId}_stdout.log" `
            -RedirectStandardError "$LOG_DIR\worker${workerId}_stderr.log" `
            -PassThru `
            -NoNewWindow
        
        $workerProcesses += $workerProcess
        Write-Success "Worker $workerId started (PID: $($workerProcess.Id))"
        Start-Sleep -Seconds 1
    }
    
    # Wait for workers to register
    Write-Step "Step 6: Waiting for workers to register"
    Write-Info "Checking master log for worker registration..."
    Write-Info "Master stdout log: $LOG_DIR\master_stdout.log"
    Write-Info "Master stderr log: $LOG_DIR\master_stderr.log"
    
    # Wait a moment for logs to be created
    Start-Sleep -Seconds 2
    
    $maxWaitSeconds = 60
    $waitedSeconds = 0
    $allRegistered = $false
    
    while ($waitedSeconds -lt $maxWaitSeconds) {
        Start-Sleep -Seconds 2
        $waitedSeconds += 2
        
        # Check if master process has exited early (likely crashed)
        if ($masterProcess.HasExited) {
            Write-Error "Master process has exited early (likely crashed or YAML parse error)"
            Write-Error "Master exit code: $($masterProcess.ExitCode)"
            Write-Error ""
            Write-Error "Master stdout:"
            if (Test-Path "$LOG_DIR\master_stdout.log") {
                Get-Content "$LOG_DIR\master_stdout.log" -ErrorAction SilentlyContinue | ForEach-Object {
                    Write-Host "  $_" -ForegroundColor Yellow
                }
            } else {
                Write-Host "  (no stdout)" -ForegroundColor Gray
            }
            Write-Error ""
            Write-Error "Master stderr:"
            if (Test-Path "$LOG_DIR\master_stderr.log") {
                Get-Content "$LOG_DIR\master_stderr.log" -ErrorAction SilentlyContinue | ForEach-Object {
                    Write-Host "  $_" -ForegroundColor Yellow
                }
            } else {
                Write-Host "  (no stderr)" -ForegroundColor Gray
            }
            Cleanup-Processes
            exit 1
        }
        
        # Read both stdout and stderr logs safely
        $masterStdout = ""
        $masterStderr = ""
        
        if (Test-Path "$LOG_DIR\master_stdout.log") {
            $content = Get-Content "$LOG_DIR\master_stdout.log" -Raw -ErrorAction SilentlyContinue
            if ($null -ne $content) {
                $masterStdout = $content
            }
        }
        
        if (Test-Path "$LOG_DIR\master_stderr.log") {
            $content = Get-Content "$LOG_DIR\master_stderr.log" -Raw -ErrorAction SilentlyContinue
            if ($null -ne $content) {
                $masterStderr = $content
            }
        }
        
        # Combine both logs for checking (force string concatenation)
        $masterLog = "$masterStdout$masterStderr"
        
        # Check for all workers registered (only if log is not empty)
        if (-not [string]::IsNullOrEmpty($masterLog)) {
            $registeredCount = ([regex]::Matches($masterLog, "Worker \d+ registered")).Count
            
            if ($registeredCount -ge 3) {
                $allRegistered = $true
                break
            }
            
            Write-Info "Workers registered: $registeredCount/3 (waited ${waitedSeconds}s)"
        } else {
            Write-Info "Waiting for master logs... (waited ${waitedSeconds}s)"
        }
    }
    
    if (-not $allRegistered) {
        Write-Error "Workers failed to register within ${maxWaitSeconds}s"
        Write-Error "Please check master logs:"
        Write-Error "  stdout: $LOG_DIR\master_stdout.log"
        Write-Error "  stderr: $LOG_DIR\master_stderr.log"
        
        # Show last 20 lines of master logs for debugging
        if (Test-Path "$LOG_DIR\master_stdout.log") {
            Write-Error "`nLast 20 lines of master stdout:"
            Get-Content "$LOG_DIR\master_stdout.log" -Tail 20 -ErrorAction SilentlyContinue | ForEach-Object {
                Write-Host "  $_" -ForegroundColor Yellow
            }
        }
        if (Test-Path "$LOG_DIR\master_stderr.log") {
            Write-Error "`nLast 20 lines of master stderr:"
            Get-Content "$LOG_DIR\master_stderr.log" -Tail 20 -ErrorAction SilentlyContinue | ForEach-Object {
                Write-Host "  $_" -ForegroundColor Yellow
            }
        }
        
        Cleanup-Processes
        exit 1
    }
    
    Write-Success "All workers registered successfully"
    
    # Wait for experiments to complete
    Write-Step "Step 7: Running experiments"
    Write-Info "Waiting for master to complete all experiments..."
    Write-Info "This is a FULL test suite - may take 30-60 minutes or more..."
    Write-Info "Master will automatically exit when all experiments are done"
    Write-Info "Master PID: $($masterProcess.Id)"
    
    $maxExperimentWaitSeconds = 7200  # 2 hours for full test
    $waitedSeconds = 0
    $experimentsComplete = $false
    $masterExitedAbnormally = $false
    
    while ($waitedSeconds -lt $maxExperimentWaitSeconds) {
        Start-Sleep -Seconds 10
        $waitedSeconds += 10
        
        # Check if master process still exists
        $masterStillRunning = Get-Process -Id $masterProcess.Id -ErrorAction SilentlyContinue
        
        if (-not $masterStillRunning) {
            Write-Info "Master process (PID: $($masterProcess.Id)) has exited"
            
            # Refresh process object to get exit code
            $masterProcess.Refresh()
            $exitCode = $masterProcess.ExitCode
            
            Write-Info "Master exit code: $exitCode"
            
            # Check if exit was normal (0) or abnormal (non-zero)
            if ($exitCode -eq 0) {
                Write-Success "Master exited normally (exit code 0)"
                $experimentsComplete = $true
            } else {
                Write-Error "Master exited abnormally (exit code $exitCode)"
                $masterExitedAbnormally = $true
                
                # Show last lines of logs for debugging
                Write-Error "`nLast 30 lines of master stdout:"
                if (Test-Path "$LOG_DIR\master_stdout.log") {
                    Get-Content "$LOG_DIR\master_stdout.log" -Tail 30 -ErrorAction SilentlyContinue | ForEach-Object {
                        Write-Host "  $_" -ForegroundColor Yellow
                    }
                }
                
                Write-Error "`nLast 30 lines of master stderr:"
                if (Test-Path "$LOG_DIR\master_stderr.log") {
                    Get-Content "$LOG_DIR\master_stderr.log" -Tail 30 -ErrorAction SilentlyContinue | ForEach-Object {
                        Write-Host "  $_" -ForegroundColor Yellow
                    }
                }
                
                # Check for common error patterns
                $stderrContent = ""
                if (Test-Path "$LOG_DIR\master_stderr.log") {
                    $stderrContent = Get-Content "$LOG_DIR\master_stderr.log" -Raw -ErrorAction SilentlyContinue
                }
                
                if ($stderrContent -match "StageAck timeout") {
                    Write-Error "`n⚠️  Detected StageAck timeout - worker may have crashed or hung"
                    Write-Error "   Check worker logs in: $LOG_DIR"
                }
                elseif ($stderrContent -match "Worker.*disconnected") {
                    Write-Error "`n⚠️  Detected worker disconnection"
                    Write-Error "   Check worker logs in: $LOG_DIR"
                }
                elseif ($stderrContent -match "panic") {
                    Write-Error "`n⚠️  Detected panic in master process"
                }
            }
            
            break
        }
        
        # Show progress updates
        if ($waitedSeconds % 60 -eq 0) {
            $minutesElapsed = $waitedSeconds / 60
            Write-Info "Still running... (${minutesElapsed} minutes elapsed, Master PID: $($masterProcess.Id))"
            
            # Show progress hint if metrics file exists
            if (Test-Path "$OUTPUTS_DIR\metrics_unified.csv") {
                $lineCount = (Get-Content "$OUTPUTS_DIR\metrics_unified.csv" | Measure-Object -Line).Lines
                Write-Info "  (Metrics file has $lineCount lines - experiments in progress)"
            }
        }
    }
    
    # Handle timeout case
    if (-not $experimentsComplete -and -not $masterExitedAbnormally) {
        Write-Error "Master did not complete within ${maxExperimentWaitSeconds}s"
        Write-Error "Master may still be running - check logs for details"
        Write-Error "Master PID: $($masterProcess.Id)"
        Cleanup-Processes
        exit 1
    }
    
    # Handle abnormal exit case
    if ($masterExitedAbnormally) {
        Write-Error "`nExperiments FAILED - Master exited abnormally"
        Write-Error "Full logs available at:"
        Write-Error "  stdout: $LOG_DIR\master_stdout.log"
        Write-Error "  stderr: $LOG_DIR\master_stderr.log"
        Write-Error "  worker logs: $LOG_DIR\worker*_*.log"
        Cleanup-Processes
        exit 1
    }
    
    Write-Success "Master completed all experiments and exited normally"
    
    # Cleanup processes
    Write-Step "Step 8: Cleanup"
    Cleanup-Processes
    
    # Verify outputs
    Write-Step "Step 9: Verification"
    
    $metricsFile = "$OUTPUTS_DIR\metrics_unified.csv"
    if (Test-Path $metricsFile) {
        $metricsSize = (Get-Item $metricsFile).Length
        $lineCount = (Get-Content $metricsFile | Measure-Object -Line).Lines
        Write-Success "Metrics file generated: $metricsFile ($metricsSize bytes, $lineCount lines)"
        
        # Show first few lines
        Write-Info "Metrics preview:"
        Get-Content $metricsFile -Head 5 | ForEach-Object { Write-Host "  $_" }
    } else {
        Write-Error "Metrics file not found: $metricsFile"
        exit 1
    }
    
    # Check logs
    Write-Info "Log files:"
    Get-ChildItem $LOG_DIR | ForEach-Object {
        $size = $_.Length
        Write-Host "  $($_.Name) - $size bytes"
    }
    
    # Final summary
    Write-Step "FULL TEST COMPLETED SUCCESSFULLY"
    Write-Success "Workdir: $RUN_DIR"
    Write-Success "Metrics file: $metricsFile"
    Write-Success "Logs directory: $LOG_DIR"
    
    Write-Host "`nTo view results:" -ForegroundColor Cyan
    Write-Host "  cat $metricsFile" -ForegroundColor White
    Write-Host "  cat $LOG_DIR\master_stdout.log" -ForegroundColor White
    
    exit 0
    
} catch {
    Write-Error "Unexpected error: $_"
    Write-Error $_.ScriptStackTrace
    Cleanup-Processes
    exit 1
}

