#!/usr/bin/env bash
set -euo pipefail

BIN="../bin/dlenet"
BATCHES=(32 64 128)
ALGOS=(implicit_gemm implicit_precomp fft)
IMPLS=(baseline fused)

mkdir -p ../data
LOG="../data/$(date +%Y%m%d_%H%M%S)_lenet_sweep.csv"
echo "impl,batch,algo,time_ms,gflops,workspace_bytes" > "$LOG"

for batch in "${BATCHES[@]}"; do
  for algo in "${ALGOS[@]}"; do
    for impl in "${IMPLS[@]}"; do
      echo "Running $impl batch=$batch algo=$algo"
      # TODO(student): parse stdout and append to CSV (e.g., grep GFLOP/s, awk fields).
      OUTPUT=$("$BIN" --batch "$batch" --algo "$algo" --impl "$impl" --no-verify 2>&1 || true)
      echo "$OUTPUT"
      TIME_MS=$(echo "$OUTPUT" | grep -oP 'Time\(ms\)=\K[0-9.]+' || echo "0")
      GFLOPS=$(echo "$OUTPUT" | grep -oP 'GFLOP/s=\K[0-9.]+' || echo "0")
      WS_BYTES=$(echo "$OUTPUT" | grep -oP 'Workspace\(bytes\)=\K[0-9]+' || echo "0")
      echo "$impl,$batch,$algo,$TIME_MS,$GFLOPS,$WS_BYTES" >> "$LOG"
    done
  done
done

echo ""
echo "Results stored in $LOG"
cat "$LOG"
