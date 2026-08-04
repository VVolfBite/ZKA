#!/bin/bash
# 03_run_suite.sh - Run distributed experiment suite
# Usage: ./03_run_suite.sh --suite <suite.yaml> [--tag <name>] [--clean-metrics]

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKDIR="$(cd "$DEPLOY_ROOT/../.." && pwd)"

# Config directory (handle typo: conifg -> config)
if [ -d "$DEPLOY_ROOT/config" ]; then
    CONFIG_DIR="$DEPLOY_ROOT/config"
elif [ -d "$DEPLOY_ROOT/conifg" ]; then
    CONFIG_DIR="$DEPLOY_ROOT/conifg"
    echo "⚠️  Warning: Using 'conifg' directory (typo detected)"
else
    echo "❌ Error: Neither config/ nor conifg/ directory found in $DEPLOY_ROOT"
    exit 1
fi

HOSTS_FILE="$CONFIG_DIR/hosts.txt"
REMOTE_DEPLOY_ROOT="/root/ZKDI_Deploy"
LOCAL_RESULTS_DIR="$DEPLOY_ROOT/results"

# SSH options (reused across all SSH/scp commands)
SSH_OPTS=(
    -o ConnectTimeout=10
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
    -o LogLevel=ERROR
)

# Parse arguments
SUITE_FILE=""
RUN_TAG=""
CLEAN_METRICS=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --suite)
            SUITE_FILE="$2"
            shift 2
            ;;
        --tag)
            RUN_TAG="$2"
            shift 2
            ;;
        --clean-metrics)
            CLEAN_METRICS=true
            shift
            ;;
        *)
            echo "❌ Unknown option: $1"
            echo "Usage: $0 --suite <suite.yaml> [--tag <name>] [--clean-metrics]"
            exit 1
            ;;
    esac
done

# Validate suite file
if [ -z "$SUITE_FILE" ]; then
    echo "❌ Error: --suite parameter is required"
    echo "Usage: $0 --suite <suite.yaml> [--tag <name>] [--clean-metrics]"
    exit 1
fi

# Extract suite name and basename
SUITE_NAME=$(basename "$SUITE_FILE" .yaml)
SUITE_BASENAME=$(basename "$SUITE_FILE")

# Generate tag if not provided
if [ -z "$RUN_TAG" ]; then
    RUN_TAG=$(date +"%Y%m%d_%H%M%S")
fi

# Find master node
MASTER_IP=""
MASTER_BIND=""
while read -r node_id ip bind_address _; do
    [[ -z "$node_id" || "$node_id" =~ ^# ]] && continue
    
    # Validate required fields
    if [[ -z "$node_id" || -z "$ip" || -z "$bind_address" ]]; then
        echo "⚠️  Warning: Skipping invalid line in hosts.txt (missing fields)"
        continue
    fi
    
    if [ "$node_id" = "master" ]; then
        MASTER_IP="$ip"
        MASTER_BIND="$bind_address"
        break
    fi
done < "$HOSTS_FILE"

if [ -z "$MASTER_IP" ]; then
    echo "❌ Error: Master node not found in hosts.txt"
    echo "Please ensure hosts.txt contains a line with node_id='master'"
    exit 1
fi

REMOTE_RESULTS_DIR="$REMOTE_DEPLOY_ROOT/results/$SUITE_NAME/$RUN_TAG"
LOCAL_RUN_RESULTS="$LOCAL_RESULTS_DIR/$SUITE_NAME/$RUN_TAG"

# Print configuration
echo "============================================================================"
echo "Run Suite Configuration"
echo "============================================================================"
echo "WORKDIR:              $WORKDIR"
echo "DEPLOY_ROOT:          $DEPLOY_ROOT"
echo "CONFIG_DIR:           $CONFIG_DIR"
echo "HOSTS_FILE:           $HOSTS_FILE"
echo "REMOTE_DEPLOY_ROOT:   $REMOTE_DEPLOY_ROOT"
echo ""
echo "Suite:                $SUITE_NAME"
echo "Suite file:           $SUITE_FILE"
echo "Suite basename:       $SUITE_BASENAME"
echo "Run tag:              $RUN_TAG"
echo "Clean metrics:        $CLEAN_METRICS"
echo "Master node:          $MASTER_IP ($MASTER_BIND)"
echo ""
echo "Remote results:       $REMOTE_RESULTS_DIR"
echo "Local results:        $LOCAL_RUN_RESULTS"
echo ""

# ============================================================================
# Phase Pre-run: Prepare and validate
# ============================================================================
echo "== Phase Pre-run: Prepare and validate =="
echo ""

# Check if suite file exists on master
echo "Checking suite file on master..."
REMOTE_SUITE_PATH="$REMOTE_DEPLOY_ROOT/config/$SUITE_BASENAME"
if ! ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "test -f $REMOTE_SUITE_PATH" &>/dev/null; then
    echo "❌ Error: Suite file not found on master"
    echo "   Expected: $REMOTE_SUITE_PATH"
    echo "   Please run 02_deploy.sh first to sync config files"
    exit 1
fi
echo "✅ Suite file exists: $REMOTE_SUITE_PATH"
echo ""

# Create remote results directory
echo "Creating remote results directory on master..."
ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "mkdir -p $REMOTE_RESULTS_DIR"
echo "✅ Created: $REMOTE_RESULTS_DIR"
echo ""

# Handle pre-existing metrics files
echo "Checking for pre-existing metrics files..."
PREEXISTING_CSVS=$(ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" \
    "find $REMOTE_DEPLOY_ROOT -maxdepth 1 -name '*.csv' 2>/dev/null | wc -l" || echo "0")

if [ "$PREEXISTING_CSVS" -gt 0 ]; then
    if [ "$CLEAN_METRICS" = true ]; then
        echo "⚠️  Found $PREEXISTING_CSVS pre-existing CSV files, deleting (--clean-metrics enabled)..."
        ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "rm -f $REMOTE_DEPLOY_ROOT/*.csv"
        echo "✅ Deleted pre-existing CSV files"
    else
        echo "⚠️  Found $PREEXISTING_CSVS pre-existing CSV files, moving to preexisting/..."
        ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" \
            "mkdir -p $REMOTE_RESULTS_DIR/preexisting && \
             mv $REMOTE_DEPLOY_ROOT/*.csv $REMOTE_RESULTS_DIR/preexisting/ 2>/dev/null || true"
        echo "✅ Moved to: $REMOTE_RESULTS_DIR/preexisting/"
    fi
else
    echo "✅ No pre-existing CSV files found"
fi
echo ""

# ============================================================================
# Phase Start: Launch master and workers
# ============================================================================
echo "== Phase Start: Launch master and workers =="
echo ""

# Start master
echo "Starting master on $MASTER_IP..."
MASTER_CMD="cd $REMOTE_DEPLOY_ROOT && \
            nohup ./bin/zkml-master --suite config/$SUITE_BASENAME --hosts config/hosts.txt \
            > $REMOTE_RESULTS_DIR/master_stdout.log \
            2> $REMOTE_RESULTS_DIR/master_stderr.log & \
            echo \$! > $REMOTE_RESULTS_DIR/master.pid"

ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "$MASTER_CMD"

# Read master PID
MASTER_PID=$(ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "cat $REMOTE_RESULTS_DIR/master.pid 2>/dev/null || echo ''")
if [ -z "$MASTER_PID" ]; then
    echo "❌ Failed to get master PID"
    exit 1
fi

echo "✅ Master started (PID: $MASTER_PID)"
echo "   stdout: $REMOTE_RESULTS_DIR/master_stdout.log"
echo "   stderr: $REMOTE_RESULTS_DIR/master_stderr.log"
echo "   pid:    $REMOTE_RESULTS_DIR/master.pid"
echo ""

# Wait for master to be ready
echo "Waiting for master to be ready (max 60 seconds)..."
READY_WAIT=0
MASTER_READY=false
while [ $READY_WAIT -lt 60 ]; do
    # Check if master process is still alive
    if ! ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "kill -0 $MASTER_PID 2>/dev/null"; then
        echo "❌ Master process died during startup"
        echo "Check logs: ssh root@$MASTER_IP cat $REMOTE_RESULTS_DIR/master_stderr.log"
        exit 1
    fi
    
    # Check for ready signal in logs
    READY_CHECK=$(ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" \
        "grep -i 'listening\\|ready\\|started' $REMOTE_RESULTS_DIR/master_stdout.log 2>/dev/null || echo ''")
    
    if [ -n "$READY_CHECK" ]; then
        MASTER_READY=true
        echo "✅ Master is ready (after ${READY_WAIT}s)"
        break
    fi
    
    sleep 1
    READY_WAIT=$((READY_WAIT + 1))
    
    # Progress indicator every 10 seconds
    if [ $((READY_WAIT % 10)) -eq 0 ]; then
        echo "   Still waiting... (${READY_WAIT}s elapsed)"
    fi
done

if [ "$MASTER_READY" = false ]; then
    echo "⚠️  Warning: Master ready signal not detected after 60s, proceeding anyway..."
fi
echo ""

# Start workers
echo "Starting workers..."
WORKER_COUNT=0
while read -r node_id ip bind_address _; do
    [[ -z "$node_id" || "$node_id" =~ ^# ]] && continue
    
    # Validate required fields
    if [[ -z "$node_id" || -z "$ip" || -z "$bind_address" ]]; then
        continue
    fi
    
    [ "$node_id" = "master" ] && continue
    
    WORKER_COUNT=$((WORKER_COUNT + 1))
    echo -n "  Starting worker on $node_id ($ip, $bind_address)... "
    
    WORKER_CMD="cd $REMOTE_DEPLOY_ROOT && \
                export ZKML_BIND_ADDR=$bind_address && \
                nohup ./bin/zkml-worker --suite config/$SUITE_BASENAME --hosts config/hosts.txt \
                > $REMOTE_RESULTS_DIR/worker_${node_id}_stdout.log \
                2> $REMOTE_RESULTS_DIR/worker_${node_id}_stderr.log &"
    
    ssh "${SSH_OPTS[@]}" root@"$ip" "$WORKER_CMD"
    echo "✅"
done < "$HOSTS_FILE"

echo ""
echo "✅ Started $WORKER_COUNT workers"
echo ""

# ============================================================================
# Phase Wait: Monitor master process
# ============================================================================
echo "== Phase Wait: Monitor master process =="
echo ""

echo "Monitoring master process on $MASTER_IP (PID: $MASTER_PID)..."
echo "Check interval: 10 seconds"
echo ""

WAIT_COUNT=0
MASTER_EXITED=false
MASTER_EXIT_CODE=-1

while true; do
    WAIT_COUNT=$((WAIT_COUNT + 1))
    
    # Check if master process is still running using PID file
    if ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" "kill -0 $MASTER_PID 2>/dev/null"; then
        # Master is still running
        
        # Show progress every minute
        if [ $((WAIT_COUNT % 6)) -eq 0 ]; then
            MINUTES=$((WAIT_COUNT / 6))
            echo "Still running... ($MINUTES minutes elapsed, Master PID: $MASTER_PID)"
        fi
        
        sleep 10
    else
        # Master process has exited
        echo "Master process has exited (PID: $MASTER_PID)"
        MASTER_EXITED=true
        
        # Try to get exit status from log
        LAST_LOG=$(ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" \
            "tail -20 $REMOTE_RESULTS_DIR/master_stderr.log 2>/dev/null || echo ''")
        
        if echo "$LAST_LOG" | grep -qi "panic\|error\|Error\|FAILED"; then
            echo "❌ Master exited abnormally (detected error in logs)"
            MASTER_EXIT_CODE=1
        else
            echo "✅ Master exited normally"
            MASTER_EXIT_CODE=0
        fi
        
        break
    fi
done

echo ""

# ============================================================================
# Phase Cleanup: Stop workers and collect metrics
# ============================================================================
echo "== Phase Cleanup: Stop workers and collect metrics =="
echo ""

echo "Stopping all workers..."
while read -r node_id ip bind_address _; do
    [[ -z "$node_id" || "$node_id" =~ ^# ]] && continue
    
    # Validate required fields
    if [[ -z "$node_id" || -z "$ip" || -z "$bind_address" ]]; then
        continue
    fi
    
    [ "$node_id" = "master" ] && continue
    
    echo -n "  Stopping worker on $node_id ($ip, $bind_address)... "
    ssh "${SSH_OPTS[@]}" root@"$ip" "pkill -f 'zkml-worker' || true" &>/dev/null
    echo "✅"
done < "$HOSTS_FILE"

echo ""
echo "✅ All workers stopped"
echo ""

# Move generated CSV files to results directory
echo "Collecting generated CSV files on master..."
CSV_MOVED=$(ssh "${SSH_OPTS[@]}" root@"$MASTER_IP" \
    "find $REMOTE_DEPLOY_ROOT -maxdepth 1 -name '*.csv' -exec mv {} $REMOTE_RESULTS_DIR/ \; 2>/dev/null && \
     find $REMOTE_RESULTS_DIR -name '*.csv' | wc -l" || echo "0")

if [ "$CSV_MOVED" -gt 0 ]; then
    echo "✅ Moved $CSV_MOVED CSV files to $REMOTE_RESULTS_DIR/"
else
    echo "⚠️  No CSV files found to move"
fi
echo ""

# ============================================================================
# Phase Collect: Retrieve results
# ============================================================================
echo "== Phase Collect: Retrieve results =="
echo ""

# Create local results directory
mkdir -p "$LOCAL_RUN_RESULTS"
echo "Created local results directory: $LOCAL_RUN_RESULTS"
echo ""

# Copy entire results directory from master
echo "Copying results from master ($MASTER_IP)..."
echo "  Remote: $REMOTE_RESULTS_DIR"
echo "  Local:  $LOCAL_RUN_RESULTS"
echo ""

if scp "${SSH_OPTS[@]}" -r root@"$MASTER_IP":"$REMOTE_RESULTS_DIR"/* "$LOCAL_RUN_RESULTS/" &>/dev/null; then
    echo "✅ Results copied successfully"
else
    echo "❌ Warning: Failed to copy results"
    echo "   Remote path: root@$MASTER_IP:$REMOTE_RESULTS_DIR"
    echo "   Local path:  $LOCAL_RUN_RESULTS"
    echo ""
    echo "   Try manually: scp -r root@$MASTER_IP:$REMOTE_RESULTS_DIR/* $LOCAL_RUN_RESULTS/"
fi
echo ""

# List collected files
echo "Collected files:"
if [ -d "$LOCAL_RUN_RESULTS" ]; then
    FILE_COUNT=$(find "$LOCAL_RUN_RESULTS" -type f 2>/dev/null | wc -l)
    echo "  Total files: $FILE_COUNT"
    
    LOG_COUNT=$(find "$LOCAL_RUN_RESULTS" -name "*.log" 2>/dev/null | wc -l)
    CSV_COUNT=$(find "$LOCAL_RUN_RESULTS" -name "*.csv" 2>/dev/null | wc -l)
    JSON_COUNT=$(find "$LOCAL_RUN_RESULTS" -name "*.json" 2>/dev/null | wc -l)
    
    echo "  - Log files:  $LOG_COUNT"
    echo "  - CSV files:  $CSV_COUNT"
    echo "  - JSON files: $JSON_COUNT"
    
    if [ $CSV_COUNT -gt 0 ]; then
        echo ""
        echo "  CSV files:"
        find "$LOCAL_RUN_RESULTS" -name "*.csv" -exec basename {} \; | sed 's/^/    - /'
    fi
fi
echo ""

# ============================================================================
# Summary
# ============================================================================
echo "============================================================================"
echo "Run Suite Summary"
echo "============================================================================"

if [ $MASTER_EXIT_CODE -eq 0 ]; then
    echo "✅ Experiment completed successfully"
else
    echo "❌ Experiment failed"
fi

echo ""
echo "Suite:        $SUITE_NAME"
echo "Run tag:      $RUN_TAG"
echo "Duration:     $((WAIT_COUNT * 10 / 60)) minutes"
echo ""
echo "Results location:"
echo "  Remote: $REMOTE_RESULTS_DIR"
echo "  Local:  $LOCAL_RUN_RESULTS"
echo ""

if [ $MASTER_EXIT_CODE -eq 0 ]; then
    echo "To view results:"
    echo "  cat $LOCAL_RUN_RESULTS/master_stdout.log"
    echo "  cat $LOCAL_RUN_RESULTS/*.csv"
else
    echo "To debug:"
    echo "  cat $LOCAL_RUN_RESULTS/master_stderr.log"
    echo "  cat $LOCAL_RUN_RESULTS/worker_*_stderr.log"
fi

echo "============================================================================"

exit $MASTER_EXIT_CODE

