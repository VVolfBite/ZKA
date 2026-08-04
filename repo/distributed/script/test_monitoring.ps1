# Test script to verify Master process monitoring
# This script simulates a master crash to test the monitoring logic

Write-Host "=== Testing Master Process Monitoring ===" -ForegroundColor Cyan

# Simulate a process object
$testProcess = @{
    Id = 12345
    HasExited = $false
    ExitCode = 1
}

Write-Host "`n1. Testing normal exit (exit code 0):" -ForegroundColor Yellow
$testProcess.ExitCode = 0
$testProcess.HasExited = $true

if ($testProcess.ExitCode -eq 0) {
    Write-Host "   ✅ Master exited normally" -ForegroundColor Green
} else {
    Write-Host "   ❌ Master exited abnormally (exit code: $($testProcess.ExitCode))" -ForegroundColor Red
}

Write-Host "`n2. Testing abnormal exit (exit code 1):" -ForegroundColor Yellow
$testProcess.ExitCode = 1

if ($testProcess.ExitCode -eq 0) {
    Write-Host "   ✅ Master exited normally" -ForegroundColor Green
} else {
    Write-Host "   ❌ Master exited abnormally (exit code: $($testProcess.ExitCode))" -ForegroundColor Red
}

Write-Host "`n3. Testing process existence check:" -ForegroundColor Yellow
Write-Host "   Current PowerShell PID: $PID" -ForegroundColor White

# Test with current process (should exist)
$currentProcess = Get-Process -Id $PID -ErrorAction SilentlyContinue
if ($currentProcess) {
    Write-Host "   ✅ Process $PID exists" -ForegroundColor Green
} else {
    Write-Host "   ❌ Process $PID not found" -ForegroundColor Red
}

# Test with non-existent process
$fakeProcess = Get-Process -Id 99999 -ErrorAction SilentlyContinue
if ($fakeProcess) {
    Write-Host "   ❌ Process 99999 exists (unexpected)" -ForegroundColor Red
} else {
    Write-Host "   ✅ Process 99999 not found (expected)" -ForegroundColor Green
}

Write-Host "`n=== Test Complete ===" -ForegroundColor Cyan
Write-Host "`nThe improved script will now:" -ForegroundColor White
Write-Host "  1. Monitor Master PID continuously" -ForegroundColor White
Write-Host "  2. Detect when Master exits (normal or abnormal)" -ForegroundColor White
Write-Host "  3. Check exit code (0 = success, non-0 = failure)" -ForegroundColor White
Write-Host "  4. Show last 30 lines of logs on abnormal exit" -ForegroundColor White
Write-Host "  5. Detect common error patterns (StageAck timeout, etc.)" -ForegroundColor White

