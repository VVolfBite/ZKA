#!/bin/bash
# 01_check_hosts.sh - Check SSH connectivity and remote directory setup
# Usage: ./01_check_hosts.sh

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

# SSH options (reused across all SSH commands)
SSH_OPTS=(
    -o ConnectTimeout=5
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
    -o LogLevel=ERROR
)

# Print configuration
echo "============================================================================"
echo "Check Hosts Configuration"
echo "============================================================================"
echo "WORKDIR:              $WORKDIR"
echo "DEPLOY_ROOT:          $DEPLOY_ROOT"
echo "CONFIG_DIR:           $CONFIG_DIR"
echo "HOSTS_FILE:           $HOSTS_FILE"
echo "REMOTE_DEPLOY_ROOT:   $REMOTE_DEPLOY_ROOT"
echo ""

# ============================================================================
# Phase 1: Validate hosts file
# ============================================================================
echo "== Phase 1: Validate hosts file =="
echo ""

if [ ! -f "$HOSTS_FILE" ]; then
    echo "❌ Error: hosts.txt not found at $HOSTS_FILE"
    exit 1
fi

echo "✅ Found hosts file: $HOSTS_FILE"
echo ""

# ============================================================================
# Phase 2: Check SSH connectivity
# ============================================================================
echo "== Phase 2: Check SSH connectivity =="
echo ""

FAILED_NODES=()

while read -r node_id ip bind_address _; do
    # Skip empty lines and comments
    [[ -z "$node_id" || "$node_id" =~ ^# ]] && continue
    
    # Validate required fields
    if [[ -z "$node_id" || -z "$ip" || -z "$bind_address" ]]; then
        echo "⚠️  Warning: Skipping invalid line (missing fields)"
        continue
    fi
    
    echo -n "Checking $node_id ($ip, $bind_address)... "
    
    if ssh "${SSH_OPTS[@]}" root@"$ip" "echo OK" &>/dev/null; then
        echo "✅ OK"
    else
        echo "❌ FAILED"
        FAILED_NODES+=("$node_id ($ip, $bind_address)")
    fi
done < "$HOSTS_FILE"

echo ""

if [ ${#FAILED_NODES[@]} -gt 0 ]; then
    echo "❌ SSH connectivity check failed for:"
    for node in "${FAILED_NODES[@]}"; do
        echo "   - $node"
    done
    echo ""
    echo "Please ensure:"
    echo "  1. SSH is running on remote nodes"
    echo "  2. Root login is enabled"
    echo "  3. SSH keys are properly configured"
    exit 1
fi

echo "✅ All nodes are reachable via SSH"
echo ""

# ============================================================================
# Phase 3: Check remote directory setup
# ============================================================================
echo "== Phase 3: Check remote directory setup =="
echo ""

FAILED_DIRS=()

while read -r node_id ip bind_address _; do
    # Skip empty lines and comments
    [[ -z "$node_id" || "$node_id" =~ ^# ]] && continue
    
    # Validate required fields
    if [[ -z "$node_id" || -z "$ip" || -z "$bind_address" ]]; then
        continue
    fi
    
    echo -n "Checking directories on $node_id ($ip, $bind_address)... "
    
    # Create directories and test write permission using bash -lc with quoted paths
    if ssh "${SSH_OPTS[@]}" root@"$ip" bash -lc \
        "\"mkdir -p '$REMOTE_DEPLOY_ROOT'/{bin,config,models,results} && \
          echo test > '$REMOTE_DEPLOY_ROOT/.write_test' && \
          rm -f '$REMOTE_DEPLOY_ROOT/.write_test'\"" &>/dev/null; then
        echo "✅ OK"
    else
        echo "❌ FAILED"
        FAILED_DIRS+=("$node_id ($ip, $bind_address)")
    fi
done < "$HOSTS_FILE"

echo ""

if [ ${#FAILED_DIRS[@]} -gt 0 ]; then
    echo "❌ Directory setup failed for:"
    for node in "${FAILED_DIRS[@]}"; do
        echo "   - $node"
    done
    exit 1
fi

echo "✅ All remote directories created successfully"
echo ""

# ============================================================================
# Summary
# ============================================================================
echo "============================================================================"
echo "Check Hosts Summary"
echo "============================================================================"
echo "✅ SSH connectivity: OK"
echo "✅ Remote directories: OK"
echo "✅ Write permissions: OK"
echo ""
echo "Remote directory structure on all nodes:"
echo "  $REMOTE_DEPLOY_ROOT/"
echo "  ├── bin/"
echo "  ├── config/"
echo "  ├── models/"
echo "  └── results/"
echo ""
echo "Ready for deployment!"
echo "============================================================================"

