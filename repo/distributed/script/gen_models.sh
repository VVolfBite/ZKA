#!/bin/bash
# Bash script to generate all ONNX model scales
# Usage: ./src/distributed/script/gen_models.sh [--scale S|M|L] [--only model_name]

set -e

SCALE=""
ONLY=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --scale)
            SCALE="$2"
            shift 2
            ;;
        --only)
            ONLY="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "=================================================================="
echo "  ZKML Model Family Generator - All Scales (S/M/L)"
echo "=================================================================="
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "✗ Python3 not found! Please install Python 3.8+"
    exit 1
fi

PYTHON_VERSION=$(python3 --version)
echo "✓ Python found: $PYTHON_VERSION"

# Check required packages
echo ""
echo "Checking Python dependencies..."
for pkg in numpy onnx; do
    if python3 -c "import $pkg" 2>/dev/null; then
        echo "  ✓ $pkg"
    else
        echo "  ✗ $pkg not found"
        echo ""
        echo "Installing missing packages..."
        python3 -m pip install numpy onnx
        break
    fi
done

echo ""
echo "=================================================================="
echo "  Generating Model Families"
echo "=================================================================="

# Define model families
declare -A MODELS
MODELS[mnist_mlp]="src/distributed/asset/generate/gen_mnist_mlp.py"
MODELS[mnist_cnn_lenet]="src/distributed/asset/generate/gen_mnist_cnn_lenet.py"
MODELS[cifar_cnn]="src/distributed/asset/generate/gen_cifar_cnn.py"
MODELS[cifar_vgg_tiny_nopad]="src/distributed/asset/generate/gen_vgg_cnn.py"
MODELS[cifar_alexnet_lite_nopad]="src/distributed/asset/generate/gen_alex.py"

# Determine scales to generate
if [ -n "$SCALE" ]; then
    SCALES=("$SCALE")
else
    SCALES=("S" "M" "L")
fi

# Filter models if --only specified
if [ -n "$ONLY" ]; then
    if [ -z "${MODELS[$ONLY]}" ]; then
        echo "ERROR: Model '$ONLY' not found"
        exit 1
    fi
    TEMP_MODELS=()
    TEMP_MODELS[$ONLY]="${MODELS[$ONLY]}"
    unset MODELS
    declare -A MODELS
    for key in "${!TEMP_MODELS[@]}"; do
        MODELS[$key]="${TEMP_MODELS[$key]}"
    done
fi

SUCCESS=0
FAILED=0
TOTAL=$((${#MODELS[@]} * ${#SCALES[@]}))
CURRENT=0

for model_name in "${!MODELS[@]}"; do
    script="${MODELS[$model_name]}"
    for scale in "${SCALES[@]}"; do
        CURRENT=$((CURRENT + 1))
        echo ""
        echo "[$CURRENT/$TOTAL] Generating $model_name scale=$scale..."
        
        cmd="python3 $script --scale $scale"
        echo "  Command: $cmd"
        
        if $cmd; then
            SUCCESS=$((SUCCESS + 1))
        else
            echo "  ✗ Generation failed!"
            FAILED=$((FAILED + 1))
        fi
    done
done

echo ""
echo "=================================================================="
echo "  Checking for external data files..."
echo "=================================================================="

if ls assets/models/*.onnx.data 1> /dev/null 2>&1; then
    echo "ERROR: Found external data files:"
    ls -1 assets/models/*.onnx.data
    exit 1
else
    echo "✓ No external data files found - all models have embedded weights"
fi

echo ""
echo "=================================================================="
echo "  Generation Summary"
echo "=================================================================="

if [ $FAILED -eq 0 ]; then
    echo "  ✓ All $SUCCESS models generated successfully!"
else
    echo "  Generation complete: $SUCCESS succeeded, $FAILED failed"
fi

echo ""
echo "Generated models:"
ls -lh assets/models/*.onnx | awk '{print "  - " $9 " (" $5 ")"}'

echo ""
echo "Next steps:"
echo "  1. Run pipeline tests:"
echo "     cargo test --features distributed --lib test_model_pipeline -- --nocapture --test-threads=1"
echo ""
echo "  2. Run smoke tests:"
echo "     cargo test --features distributed test_smoke --lib -- --nocapture --test-threads=1"
echo ""

if [ $FAILED -gt 0 ]; then
    exit 1
fi
