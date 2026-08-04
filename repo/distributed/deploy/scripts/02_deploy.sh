#!/bin/bash
# 02_deploy.sh - Build binaries and deploy to remote nodes
# Usage: ./02_deploy.sh [--clean]
#   --clean: Enable --delete for config/ and models/ directories

set -e

# ============================================================================
# Parse arguments
# ============================================================================
CLEAN_MODE=false
if [[ "$1" == "--clean" ]]; then
    CLEAN_MODE=true
    echo "⚠️  Clean mode enabled: will delete remote files not in local config/ and models/"
    echo ""
fi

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

# Model directory (handle typo: model -> models)
if [ -d "$DEPLOY_ROOT/models" ]; then
    MODEL_DIR="$DEPLOY_ROOT/models"
elif [ -d "$DEPLOY_ROOT/model" ]; then
    MODEL_DIR="$DEPLOY_ROOT/model"
else
    echo "❌ Error: Neither models/ nor model/ directory found in $DEPLOY_ROOT"
    exit 1
fi

HOSTS_FILE="$CONFIG_DIR/hosts.txt"
BIN_DIR="$DEPLOY_ROOT/bin"
CARGO_TARGET_DIR="$WORKDIR/target/release"
REMOTE_DEPLOY_ROOT="/root/ZKDI_Deploy"

# SSH options (reused across all SSH/rsync commands)
SSH_OPTS=(
    -o ConnectTimeout=10
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
    -o LogLevel=ERROR
)

# Binary names to deploy
BINARIES=(
    "zkml-master"
    "zkml-worker"
)

# Print configuration
echo "============================================================================"
echo "Deploy Configuration"
echo "============================================================================"
echo "WORKDIR:              $WORKDIR"
echo "DEPLOY_ROOT:          $DEPLOY_ROOT"
echo "CONFIG_DIR:           $CONFIG_DIR"
echo "MODEL_DIR:            $MODEL_DIR"
echo "BIN_DIR:              $BIN_DIR"
echo "CARGO_TARGET_DIR:     $CARGO_TARGET_DIR"
echo "HOSTS_FILE:           $HOSTS_FILE"
echo "REMOTE_DEPLOY_ROOT:   $REMOTE_DEPLOY_ROOT"
echo "CLEAN_MODE:           $CLEAN_MODE"
echo ""
echo "Binaries to deploy:"
for binary in "${BINARIES[@]}"; do
    echo "  - $binary"
done
echo ""

# ============================================================================
# Phase A: Build binaries
# ============================================================================
echo "== Phase A: Build binaries =="
echo ""

cd "$WORKDIR"
echo "Building in: $(pwd)"
echo "Command: cargo build --release --features distributed"
echo ""

if ! cargo build --release --features distributed; then
    echo ""
    echo "❌ Build failed!"
    exit 1
fi

echo ""
echo "✅ Build completed successfully"
echo ""

# ============================================================================
# Phase B: Stage binaries
# ============================================================================
echo "== Phase B: Stage binaries =="
echo ""

# Create bin directory
mkdir -p "$BIN_DIR"
echo "Created staging directory: $BIN_DIR"
echo ""

# Copy binaries
MISSING_BINARIES=()
for binary in "${BINARIES[@]}"; do
    SOURCE="$CARGO_TARGET_DIR/$binary"
    DEST="$BIN_DIR/$binary"
    
    echo -n "Staging $binary... "
    
    if [ -f "$SOURCE" ]; then
        cp "$SOURCE" "$DEST"
        chmod +x "$DEST"
        echo "✅ OK"
    else
        echo "❌ NOT FOUND"
        MISSING_BINARIES+=("$binary")
    fi
done

echo ""

if [ ${#MISSING_BINARIES[@]} -gt 0 ]; then
    echo "❌ Missing binaries:"
    for binary in "${MISSING_BINARIES[@]}"; do
        echo "   - $binary (expected at: $CARGO_TARGET_DIR/$binary)"
    done
    echo ""
    echo "Please ensure:"
    echo "  1. Cargo build completed successfully"
    echo "  2. Binary names are correct"
    echo "  3. --features distributed is enabled"
    exit 1
fi

echo "✅ All binaries staged successfully"
echo ""

# Count staged executables
STAGED_EXEC_COUNT=$(find "$BIN_DIR" -type f -executable 2>/dev/null | wc -l)
echo "Staged executables: $STAGED_EXEC_COUNT (expected: ${#BINARIES[@]})"
echo ""

# ============================================================================
# Phase C: Sync to remote nodes
# ============================================================================
echo "== Phase C: Sync to remote nodes =="
echo ""

# Check if hosts file exists
if [ ! -f "$HOSTS_FILE" ]; then
    echo "❌ Error: hosts.txt not found at $HOSTS_FILE"
    exit 1
fi

# Count files to sync
BIN_COUNT=$(ls -1 "$BIN_DIR" 2>/dev/null | wc -l)
CONFIG_COUNT=$(ls -1 "$CONFIG_DIR" 2>/dev/null | wc -l)
MODEL_COUNT=$(ls -1 "$MODEL_DIR" 2>/dev/null | wc -l)

echo "Files to sync:"
echo "  - bin/:    $BIN_COUNT files"
echo "  - config/: $CONFIG_COUNT files"
echo "  - models/: $MODEL_COUNT files"
echo ""

# Prepare rsync SSH options
RSYNC_SSH="ssh $(printf '%s ' "${SSH_OPTS[@]}")"

# Prepare rsync delete flags
if [ "$CLEAN_MODE" = true ]; then
    CONFIG_DELETE="--delete"
    MODELS_DELETE="--delete"
else
    CONFIG_DELETE=""
    MODELS_DELETE=""
fi

FAILED_SYNCS=()

while read -r node_id ip bind_address _; do
    # Skip empty lines and comments
    [[ -z "$node_id" || "$node_id" =~ ^# ]] && continue
    
    # Validate required fields
    if [[ -z "$node_id" || -z "$ip" || -z "$bind_address" ]]; then
        echo "⚠️  Warning: Skipping invalid line (missing fields)"
        continue
    fi
    
    echo "Syncing to $node_id ($ip, $bind_address)..."
    
    SYNC_FAILED=false
    
    # Pre-create remote directories
    echo -n "  - Creating remote directories... "
    if ssh "${SSH_OPTS[@]}" root@"$ip" "mkdir -p $REMOTE_DEPLOY_ROOT/{bin,config,models,results}" &>/dev/null; then
        echo "✅"
    else
        echo "❌"
        SYNC_FAILED=true
    fi
    
    # Sync bin/ (always with --delete)
    echo -n "  - bin/... "
    if rsync -az --delete -e "$RSYNC_SSH" "$BIN_DIR/" root@"$ip":"$REMOTE_DEPLOY_ROOT/bin/" &>/dev/null; then
        echo "✅"
    else
        echo "❌"
        SYNC_FAILED=true
    fi
    
    # Sync config/ (--delete only in clean mode)
    echo -n "  - config/... "
    if rsync -az $CONFIG_DELETE -e "$RSYNC_SSH" "$CONFIG_DIR/" root@"$ip":"$REMOTE_DEPLOY_ROOT/config/" &>/dev/null; then
        echo "✅"
    else
        echo "❌"
        SYNC_FAILED=true
    fi
    
    # Sync models/ (--delete only in clean mode)
    echo -n "  - models/... "
    if rsync -az $MODELS_DELETE -e "$RSYNC_SSH" "$MODEL_DIR/" root@"$ip":"$REMOTE_DEPLOY_ROOT/models/" &>/dev/null; then
        echo "✅"
    else
        echo "❌"
        SYNC_FAILED=true
    fi
    
    if [ "$SYNC_FAILED" = true ]; then
        FAILED_SYNCS+=("$node_id ($ip, $bind_address)")
    fi
    
    echo ""
done < "$HOSTS_FILE"

if [ ${#FAILED_SYNCS[@]} -gt 0 ]; then
    echo "❌ Sync failed for:"
    for node in "${FAILED_SYNCS[@]}"; do
        echo "   - $node"
    done
    echo ""
    echo "Please check:"
    echo "  1. SSH connectivity"
    echo "  2. Remote directory permissions"
    echo "  3. Disk space on remote nodes"
    exit 1
fi

echo "✅ All files synced successfully"
echo ""

# ============================================================================
# Summary
# ============================================================================
echo "============================================================================"
echo "Deploy Summary"
echo "============================================================================"
echo "✅ Build: OK"
echo "✅ Stage: OK (${#BINARIES[@]} binaries expected, $STAGED_EXEC_COUNT executables staged)"
echo "✅ Sync:  OK (to all nodes)"
echo ""
echo "Deployed files:"
echo "  - Binaries: $BIN_COUNT files in $REMOTE_DEPLOY_ROOT/bin/"
echo "  - Config:   $CONFIG_COUNT files in $REMOTE_DEPLOY_ROOT/config/"
echo "  - Models:   $MODEL_COUNT files in $REMOTE_DEPLOY_ROOT/models/"
echo ""
if [ "$CLEAN_MODE" = true ]; then
    echo "⚠️  Clean mode: Remote files not in local config/ and models/ were deleted"
    echo ""
fi
echo "Ready to run experiments!"
echo "============================================================================"

