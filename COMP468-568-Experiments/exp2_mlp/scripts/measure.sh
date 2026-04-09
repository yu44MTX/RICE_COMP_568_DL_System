#!/usr/bin/env bash
set -euo pipefail

BIN="../bin/dmlp"
LAYERS=("512,512,512" "1024,2048,1024" "2048,2048,2048")
BATCHES=(64 128 256 512)
IMPLS=(baseline activation_fused)
ACTIVATION="gelu"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-100}"

mkdir -p ../data
LOG="../data/$(date +%Y%m%d_%H%M%S)_mlp_sweep.csv"
echo "impl,layers,batch,activation,time_ms,gflops" > "$LOG"

for layers in "${LAYERS[@]}"; do
  for batch in "${BATCHES[@]}"; do
    for impl in "${IMPLS[@]}"; do
      echo "Running $impl layers=$layers batch=$batch"
      # TODO(student): parse stdout from the binary and append to the CSV.
      output=$("$BIN" --layers "$layers" --batch "$batch" --activation "$ACTIVATION" --impl "$impl" --warmup "$WARMUP" --iters "$ITERS" --no-verify)
      
      # Parse the output line: "Impl=baseline Batch=128 Layers=1024x2048x1024 Time(ms)=1.23 GFLOP/s=45.67"
      time_ms=$(echo "$output" | grep -oP 'Time\(ms\)=\K[0-9.]+' || echo "0.00")
      gflops=$(echo "$output" | grep -oP 'GFLOP/s=\K[0-9.]+' || echo "0.00")
      
      # Convert layers format from "1024,2048,1024" to "1024x2048x1024" for CSV
      layers_formatted=$(echo "$layers" | tr ',' 'x')
      
      # Append to CSV
      echo "$impl,$layers_formatted,$batch,$ACTIVATION,$time_ms,$gflops" >> "$LOG"
    done
  done
done

echo "Results stored in $LOG"
