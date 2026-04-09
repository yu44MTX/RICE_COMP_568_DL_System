#!/usr/bin/env bash
set -euo pipefail

BIN="../bin/dgcn"
GRAPHS=("../data/cora" "../data/citeseer")
HIDDENS=(64 128 256)
IMPLS=(baseline fused)
LAYERS=2

mkdir -p ../data
LOG="../data/$(date +%Y%m%d_%H%M%S)_gcn_sweep.csv"
echo "graph,hidden,impl,time_ms,edges_per_s,gflops,spmm_bw_gbs,accuracy" > "$LOG"

for graph in "${GRAPHS[@]}"; do
  for hidden in "${HIDDENS[@]}"; do
    for impl in "${IMPLS[@]}"; do
      echo "Running $impl graph=$graph hidden=$hidden"
      # Run binary and capture output
      OUTPUT=$("$BIN" --graph "$graph" --hidden "$hidden" --layers "$LAYERS" --impl "$impl" 2>&1)
      echo "$OUTPUT"
      TIME_MS=$(echo "$OUTPUT" | grep -oP 'Time\(ms\)=\K[0-9.]+' || echo "0")
      EDGES_S=$(echo "$OUTPUT" | grep -oP 'Edges/s=\K[0-9.e+]+' || echo "0")
      GFLOPS=$(echo "$OUTPUT" | grep -oP 'GFLOP/s=\K[0-9.]+' || echo "0")
      SPMM_BW=$(echo "$OUTPUT" | grep -oP 'SpMM_BW\(GB/s\)=\K[0-9.]+' || echo "0")
      ACCURACY=$(echo "$OUTPUT" | grep -oP 'accuracy=\K[0-9.]+' || echo "0")
      echo "$graph,$hidden,$impl,$TIME_MS,$EDGES_S,$GFLOPS,$SPMM_BW,$ACCURACY" >> "$LOG"
    done
  done
done

echo "Results stored in $LOG"
