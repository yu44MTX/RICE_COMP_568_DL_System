#!/usr/bin/env bash
set -euo pipefail

# Parse command line arguments
VERSION="optimized"
BIN="../bin/dgemm"

if [ "$#" -eq 0 ] || [ "$1" == "optimized" ]; then
    VERSION="optimized"
    BIN="../bin/dgemm"
    echo "Using optimized version (gemm_kernel.cuh)"
elif [ "$1" == "baseline" ]; then
    VERSION="baseline"
    BIN="../bin/dgemm_baseline"
    echo "Using baseline version (gemm_kernel_baseline.cuh)"
else
    echo "Usage: $0 [optimized|baseline]"
    echo "  optimized (default): Use ../bin/dgemm"
    echo "  baseline:            Use ../bin/dgemm_baseline"
    exit 1
fi

SIZES=(512 1024 2048 4096)
IMPLS=(cublas tiled naive)

mkdir -p ../data
LOG="../data/$(date +%Y%m%d_%H%M%S)_${VERSION}_sweep.csv"
echo "version,impl,m,n,k,time_ms,gflops" > "$LOG"

for n in "${SIZES[@]}"; do
  for impl in "${IMPLS[@]}"; do
    echo "Running $impl N=$n"
    # TODO(student): parse binary output and append to CSV (e.g., using grep/awk)
    output=$("$BIN" --m "$n" --n "$n" --k "$n" --impl "$impl" --no-verify)
    
    # Display output to terminal
    echo "$output"
    
    # Extract time_ms and gflops from output
    time_ms=$(echo "$output" | grep "Time(ms)=" | sed 's/.*Time(ms)=\([0-9.]*\).*/\1/')
    gflops=$(echo "$output" | grep "GFLOP\/s=" | sed 's/.*GFLOP\/s=\([0-9.]*\).*/\1/')
    
    # Append to CSV with version tag
    if [ -n "$time_ms" ] && [ -n "$gflops" ]; then
      echo "$VERSION,$impl,$n,$n,$n,$time_ms,$gflops" >> "$LOG"
    fi
  done
done

echo ""
echo "Results stored in $LOG"

