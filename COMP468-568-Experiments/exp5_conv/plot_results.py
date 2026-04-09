#!/usr/bin/env python3
"""Generate performance plots for 2D convolution benchmark results.
Usage: python plot_results.py data/<csv_file>.csv
"""

import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import csv

def main():
    if len(sys.argv) < 2:
        print("Usage: python plot_results.py data/<csv_file>.csv")
        sys.exit(1)

    csv_path = sys.argv[1]

    # Parse CSV
    naive_data = []  # (label, gflops, time_ms)
    tiled_data = []

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = f"H={row['height']}\nCout={row['cout']}"
            gflops = float(row['gflops'])
            time_ms = float(row['time_ms'])
            entry = (label, gflops, time_ms)
            if row['impl'] in ('naive', 'baseline'):
                naive_data.append(entry)
            elif row['impl'] == 'tiled':
                tiled_data.append(entry)

    # Match labels
    labels = [d[0] for d in naive_data]
    naive_gflops = [d[1] for d in naive_data]
    tiled_gflops = [d[1] for d in tiled_data]
    speedups = [t / n if n > 0 else 0 for t, n in zip(tiled_gflops, naive_gflops)]

    os.makedirs("Figures", exist_ok=True)
    x = np.arange(len(labels))
    w = 0.35

    # --- Figure 1: Throughput ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, naive_gflops, w, label="Naive", color="#5B9BD5")
    ax.bar(x + w/2, tiled_gflops, w, label="Tiled (Shared Mem)", color="#ED7D31")
    ax.set_ylabel("Throughput (GFLOP/s)")
    ax.set_title("2D Convolution: Naive vs Tiled Throughput")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig("Figures/throughput.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved: Figures/throughput.png")

    # --- Figure 2: Speedup ---
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#ED7D31" if s >= 1.0 else "#C00000" for s in speedups]
    bars = ax.bar(x, speedups, 0.6, color=colors)
    ax.axhline(y=1.0, color="black", linestyle="--", linewidth=0.8, label="1.0x (no speedup)")
    ax.set_ylabel("Speedup (Tiled / Naive)")
    ax.set_title("2D Convolution: Tiled Speedup over Naive")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.2f}x", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig("Figures/speedup.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved: Figures/speedup.png")

if __name__ == "__main__":
    main()
