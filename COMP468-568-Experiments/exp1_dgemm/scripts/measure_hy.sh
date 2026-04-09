#!/bin/bash

# Detailed performance comparison with speedup calculation

cd "$(dirname "$0")"

# Parse command line arguments
BIN="../bin/dgemm"
VERSION="optimized"
if [ "$1" == "baseline" ]; then
    BIN="../bin/dgemm_baseline"
    VERSION="baseline"
    echo "Using baseline version (gemm_kernel_baseline.cuh)"
elif [ "$1" == "optimized" ] || [ "$1" == "" ]; then
    BIN="../bin/dgemm"
    VERSION="optimized"
    echo "Using optimized version (gemm_kernel.cuh)"
else
    echo "Usage: $0 [optimized|baseline]"
    echo "  optimized (default): Use ../bin/dgemm"
    echo "  baseline:            Use ../bin/dgemm_baseline"
    exit 1
fi

# Create data directory and output file
mkdir -p ../data
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_FILE="../data/${TIMESTAMP}_${VERSION}_comparison.txt"

# Function to output to both terminal and file
output() {
    echo "$1" | tee -a "$OUTPUT_FILE"
}

output "======================================"
output "GEMM Performance Comparison"
output "Version: $VERSION"
output "======================================"
output ""

# Test configurations
SIZES=(512 1024 2048 4096)

output "| Size    | naive (GFLOP/s) | tiled (GFLOP/s) | cublas (GFLOP/s) | tiled speedup | tiled vs cublas |"
output "|---------|-----------------|-----------------|------------------|---------------|-----------------|"

for size in "${SIZES[@]}"; do
    # Run tests and extract GFLOP/s
    naive_result=$($BIN --impl naive --m $size --n $size --k $size --no-verify 2>&1 | grep "GFLOP/s=" | tail -1 | sed 's/.*GFLOP\/s=//')
    tiled_result=$($BIN --impl tiled --m $size --n $size --k $size --no-verify 2>&1 | grep "GFLOP/s=" | tail -1 | sed 's/.*GFLOP\/s=//')
    cublas_result=$($BIN --impl cublas --m $size --n $size --k $size --no-verify 2>&1 | grep "GFLOP/s=" | tail -1 | sed 's/.*GFLOP\/s=//')
    
    # Check if results are valid
    if [ -z "$naive_result" ] || [ -z "$tiled_result" ] || [ -z "$cublas_result" ]; then
        output "| ${size}³   | ERROR: Failed to run tests for size $size |"
        continue
    fi
    
    # Calculate speedups with bc
    speedup=$(echo "scale=2; $tiled_result / $naive_result" | bc 2>/dev/null)
    efficiency=$(echo "scale=1; 100 * $tiled_result / $cublas_result" | bc 2>/dev/null)
    
    # Handle bc errors
    if [ -z "$speedup" ]; then speedup="N/A"; fi
    if [ -z "$efficiency" ]; then efficiency="N/A"; fi
    
    result=$(printf "| %-7s | %15s | %15s | %16s | %13sx | %14s%% |" \
        "${size}³" "$naive_result" "$tiled_result" "$cublas_result" "$speedup" "$efficiency")
    output "$result"
done

output ""
output "Note: speedup = tiled/naive, efficiency = tiled/cublas * 100%"
output ""
output "Results saved to: $OUTPUT_FILE"

echo ""
echo "Results saved to: $OUTPUT_FILE"
