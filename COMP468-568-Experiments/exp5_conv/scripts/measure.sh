#!/usr/bin/env bash
set -euo pipefail

BIN="../bin/dconv2d"
SPATIAL=(256 512 1024)
FILTERS=(32 64 128)
IMPLS=(tiled naive)
CIN=32
K=3
STRIDE=1
PADDING=1

mkdir -p ../data
LOG="../data/$(date +%Y%m%d_%H%M%S)_conv_sweep.csv"
echo "impl,height,width,cin,cout,k,stride,padding,time_ms,gflops" > "$LOG"

for h in "${SPATIAL[@]}"; do
  for cout in "${FILTERS[@]}"; do
    for impl in "${IMPLS[@]}"; do
      echo "Running $impl H=$h Cout=$cout"
      # TODO(student): parse stdout from the binary and append to the CSV.
      output=$("$BIN" --height "$h" --width "$h" --channels "$CIN" --filters "$cout" \
        --ksize "$K" --stride "$STRIDE" --padding "$PADDING" --impl "$impl" --no-verify)
      echo "$output"
      time_ms=$(echo "$output" | sed -n 's/.*Time(ms)=\([0-9.]*\).*/\1/p' | tail -n1)
      gflops=$(echo "$output" | sed -n 's/.*GFLOP\/s=\([0-9.]*\).*/\1/p' | tail -n1)
      if [[ -n "$time_ms" && -n "$gflops" ]]; then
        echo "$impl,$h,$h,$CIN,$cout,$K,$STRIDE,$PADDING,$time_ms,$gflops" >> "$LOG"
      else
        echo "Failed to parse timing output for $impl H=$h Cout=$cout" >&2
      fi
    done
  done
done

echo "Results stored in $LOG"
