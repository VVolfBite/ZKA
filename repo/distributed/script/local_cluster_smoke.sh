#!/bin/bash
# ZKML Local Cluster Smoke Test - Linux/macOS Bash
# 
# Runs a local multi-process cluster (1 master + 3 workers) for smoke testing
# Usage: ./local_cluster_smoke.sh [suite_path]
# Example: ./local_cluster_smoke.sh src/distributed/experiment/example_suite_localhost_smoke.yaml

set -e

# Configuration
SUITE_PATH="${1:-src/distributed/experiment/example_suite_localhost_smoke.yaml}"
MASTER_BIND="127.0.0.1:43111"
WORKER_BINDS=("127.0.0.1:43121" "127.0.0.1:43122" "127.0.0.1:43123")
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Get repo root (script is in src/distributed/script/)
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)

# Workdir configuration
ZKDI_WORKDIR="${ZKDI_WORKDIR:-/tmp/ZKDI}"
RUN_DIR="$ZKDI_WORKDIR/localhost_$TIMESTAMP"
OUTPUTS_DIR="$RUN_DIR/outputs"
LOG_DIR="$OUTPUTS_DIR/logs"

# Process tracking
MASTER_PID=""
WORKER_PIDS=()

# Color output functions
info() { echo -e "\033[0;36m[INFO]\033[0m $1"; }
success() { echo -e "\033[0;32m[SUCCESS]\033[0m $1"; }
error() { echo -e "\033[0;31m[ERROR]\033[0m $1"; }
step() { echo -e "\n\033[0;33m========================================\033[0m"; echo -e "\033[0;33m$1\033[0m"; echo -e "\033[0;33m========================================\033[0m\n"; }

# Cleanup function
cleanup_processes() {
    info "Cleaning up processes..."
    
    # Kill workers
    for pid in "${WORKER_PIDS[@]}"; do
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            info "Killing worker process (PID: $pid)"
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
    
    # Kill master
    if [ -n "$MASTER_PID" ] && kill -0 "$MASTER_PID" 2>/dev/null; then
        info "Killing master process (PID: $MASTER_PID)"
        kill -9 "$MASTER_PID" 2>/dev/null || true
    fi
    
    # Also kill by name (backup)
    pkill -9 zkml-worker 2>/dev/null || true
    pkill -9 zkml-master 2>/dev/null || true
    
    sleep 1
    success "Cleanup complete"
}

# Trap to ensure cleanup on exit
trap cleanup_processes EXIT INT TERM

# Main script
main() {
    step "ZKML Local Cluster Smoke Test"
    
    # Resolve suite path
    if [[ "$SUITE_PATH" = /* ]]; then
        resolved_suite_path="$SUITE_PATH"
    else
        resolved_suite_path="$REPO_ROOT/$SUITE_PATH"
    fi
    
    # Verify suite file exists
    if [ ! -f "$resolved_suite_path" ]; then
        error "Suite file not found: $resolved_suite_path"
        exit 1
    fi
    info "Using suite: $resolved_suite_path"
    info "Repo root: $REPO_ROOT"
    info "Workdir: $ZKDI_WORKDIR"
    
    # Create workdir structure
    info "Creating workdir structure..."
    mkdir -p "$RUN_DIR"
    mkdir -p "$OUTPUTS_DIR"
    mkdir -p "$LOG_DIR"
    success "Workdir created: $RUN_DIR"
    info "Logs will be written to: $LOG_DIR"
    
    # Clean up any existing processes
    step "Step 1: Cleanup existing processes"
    cleanup_processes
    
    # Stage Assets: Copy models and suite to run dir
    step "Step 2: Stage Assets"
    info "Locating model assets..."
    
    # Try to find model source directory (按优先级)
    model_source_dir=""
    candidate_dirs=(
        "$REPO_ROOT/src/distributed/asset/models"
        "$REPO_ROOT/assets/models"
    )
    
    for dir in "${candidate_dirs[@]}"; do
        if [ -d "$dir" ]; then
            model_source_dir="$dir"
            info "Found model directory: $model_source_dir"
            break
        fi
    done
    
    if [ -z "$model_source_dir" ]; then
        error "Model directory not found! Tried:"
        for dir in "${candidate_dirs[@]}"; do
            error "  - $dir"
        done
        error "Please run model generation scripts first."
        exit 1
    fi
    
    # Copy models to run dir
    model_target_dir="$RUN_DIR/assets/models"
    info "Copying models to: $model_target_dir"
    mkdir -p "$model_target_dir"
    cp "$model_source_dir"/* "$model_target_dir/"
    
    # Verify critical model exists
    critical_model="$model_target_dir/mnist_mlp_S.onnx"
    if [ ! -f "$critical_model" ]; then
        error "Critical model not found after copy: $critical_model"
        error "Files in target directory:"
        ls -la "$model_target_dir" | while read line; do
            error "  $line"
        done
        exit 1
    fi
    success "Models copied successfully (verified mnist_mlp_S.onnx exists)"
    
    # Copy suite file to run dir
    suite_target_path="$RUN_DIR/suite.yaml"
    info "Copying suite file to: $suite_target_path"
    cp "$resolved_suite_path" "$suite_target_path"
    success "Suite file copied successfully"
    
    # Build binaries
    step "Step 3: Building binaries"
    info "Building zkml-master..."
    cd "$REPO_ROOT"
    cargo build --release --features distributed --bin zkml-master
    
    info "Building zkml-worker..."
    cargo build --release --features distributed --bin zkml-worker
    success "Binaries built successfully"
    
    # Start master
    step "Step 4: Starting master"
    export MASTER_BIND_ADDRESS="$MASTER_BIND"
    export ZKML_LOG_DIR="$LOG_DIR"
    info "Master bind address: $MASTER_BIND"
    info "ZKML_LOG_DIR: $LOG_DIR"
    info "Master working directory: $RUN_DIR"
    info "Master suite path: $suite_target_path"
    info "Master log: $LOG_DIR/master_stdout.log"
    
    cd "$RUN_DIR"
    "$REPO_ROOT/target/release/zkml-master" --suite "$suite_target_path" \
        > "$LOG_DIR/master_stdout.log" \
        2> "$LOG_DIR/master_stderr.log" &
    MASTER_PID=$!
    
    success "Master started (PID: $MASTER_PID)"
    sleep 3
    
    # Verify master is running
    if ! kill -0 "$MASTER_PID" 2>/dev/null; then
        error "Master process failed to start"
        error "Master stderr:"
        cat "$LOG_DIR/master_stderr.log"
        exit 1
    fi
    
    # Start workers
    step "Step 5: Starting workers"
    
    for i in "${!WORKER_BINDS[@]}"; do
        worker_bind="${WORKER_BINDS[$i]}"
        worker_id=$((i + 1))
        
        info "Starting worker $worker_id at $worker_bind"
        
        export ZKML_BIND_ADDR="$worker_bind"
        export ZKML_LOG_DIR="$LOG_DIR"
        
        cd "$RUN_DIR"
        "$REPO_ROOT/target/release/zkml-worker" --suite "$suite_target_path" \
            > "$LOG_DIR/worker${worker_id}_stdout.log" \
            2> "$LOG_DIR/worker${worker_id}_stderr.log" &
        
        worker_pid=$!
        WORKER_PIDS+=("$worker_pid")
        success "Worker $worker_id started (PID: $worker_pid)"
        sleep 1
    done
    
    # Wait for workers to register
    step "Step 6: Waiting for workers to register"
    info "Checking master log for worker registration..."
    
    max_wait_seconds=60
    waited_seconds=0
    all_registered=false
    
    while [ $waited_seconds -lt $max_wait_seconds ]; do
        sleep 2
        waited_seconds=$((waited_seconds + 2))
        
        # Check if master process has exited early
        if ! kill -0 "$MASTER_PID" 2>/dev/null; then
            error "Master process has exited early (likely crashed or YAML parse error)"
            error "Master stdout:"
            cat "$LOG_DIR/master_stdout.log" || true
            error ""
            error "Master stderr:"
            cat "$LOG_DIR/master_stderr.log" || true
            exit 1
        fi
        
        if [ -f "$LOG_DIR/master_stdout.log" ]; then
            registered_count=$(grep -c "Worker [0-9]* registered" "$LOG_DIR/master_stdout.log" 2>/dev/null || echo "0")
            
            if [ "$registered_count" -ge 3 ]; then
                all_registered=true
                break
            fi
            
            info "Workers registered: $registered_count/3 (waited ${waited_seconds}s)"
        fi
    done
    
    if [ "$all_registered" = false ]; then
        error "Workers failed to register within ${max_wait_seconds}s"
        error "Master log:"
        tail -20 "$LOG_DIR/master_stdout.log" || true
        exit 1
    fi
    
    success "All workers registered successfully"
    
    # Wait for experiments to complete
    step "Step 7: Running experiments"
    info "Waiting for experiments to complete..."
    info "This may take 2-3 minutes..."
    
    max_experiment_wait_seconds=300
    waited_seconds=0
    experiments_complete=false
    
    while [ $waited_seconds -lt $max_experiment_wait_seconds ]; do
        sleep 5
        waited_seconds=$((waited_seconds + 5))
        
        # Check if master process is still running
        if ! kill -0 "$MASTER_PID" 2>/dev/null; then
            info "Master process has exited"
            experiments_complete=true
            break
        fi
        
        # Check for metrics output
        if [ -f "$OUTPUTS_DIR/metrics_unified.csv" ]; then
            info "Metrics file detected"
            sleep 2  # Give it a moment to finish writing
            experiments_complete=true
            break
        fi
        
        if [ $((waited_seconds % 20)) -eq 0 ]; then
            info "Still running... (${waited_seconds}s elapsed)"
        fi
    done
    
    if [ "$experiments_complete" = false ]; then
        error "Experiments did not complete within ${max_experiment_wait_seconds}s"
        exit 1
    fi
    
    success "Experiments completed"
    
    # Cleanup processes
    step "Step 8: Cleanup"
    cleanup_processes
    
    # Verify outputs
    step "Step 9: Verification"
    
    metrics_file="$OUTPUTS_DIR/metrics_unified.csv"
    if [ -f "$metrics_file" ]; then
        metrics_size=$(stat -f%z "$metrics_file" 2>/dev/null || stat -c%s "$metrics_file" 2>/dev/null)
        success "Metrics file generated: $metrics_file ($metrics_size bytes)"
        
        # Show first few lines
        info "Metrics preview:"
        head -5 "$metrics_file" | while read line; do
            echo "  $line"
        done
    else
        error "Metrics file not found: $metrics_file"
        exit 1
    fi
    
    # Check logs
    info "Log files:"
    ls -lh "$LOG_DIR" | tail -n +2 | awk '{print "  " $9 " - " $5}'
    
    # Final summary
    step "SMOKE TEST COMPLETED SUCCESSFULLY"
    success "Workdir: $RUN_DIR"
    success "Metrics file: $metrics_file"
    success "Logs directory: $LOG_DIR"
    
    echo -e "\n\033[0;36mTo view results:\033[0m"
    echo -e "  cat $metrics_file"
    echo -e "  cat $LOG_DIR/master_stdout.log"
    
    exit 0
}

# Run main function
main "$@"
