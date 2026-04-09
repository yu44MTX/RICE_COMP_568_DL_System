#!/usr/bin/env python3
"""Generate performance plots for SDDMM + SpMM benchmark results."""

import matplotlib.pyplot as plt
import numpy as np
import os

# Data from benchmark output
configs = [
    (256, 0.005, 330),
    (256, 0.01, 652),
    (256, 0.02, 1314),
    (512, 0.005, 1287),
    (512, 0.01, 2573),
    (512, 0.02, 5171),
    (1024, 0.005, 5220),
    (1024, 0.01, 10527),
    (1024, 0.02, 20955),
    (2048, 0.005, 20950),
    (2048, 0.01, 41989),
    (2048, 0.02, 84281),
]

sddmm_base_gflops = [1.17, 2.57, 5.72, 4.86, 17.28, 36.80, 34.93, 74.86, 165.42, 160.20, 184.80, 201.09]
sddmm_opt_gflops  = [4.61, 8.67, 15.37, 16.25, 46.45, 70.09, 71.53, 97.80, 129.75, 153.46, 182.69, 199.30]

spmm_base_gflops = [0.29, 0.33, 0.38, 0.91, 1.21, 1.31, 2.41, 2.70, 2.91, 5.50, 5.73, 5.97]
spmm_opt_gflops  = [5.09, 7.45, 13.67, 23.26, 41.39, 61.83, 76.48, 132.29, 185.97, 242.39, 346.49, 468.75]

spmm_speedup  = [17.74, 22.60, 35.65, 25.50, 34.31, 47.23, 31.76, 48.99, 63.87, 44.05, 60.52, 78.53]
sddmm_speedup = [3.95, 3.37, 2.69, 3.34, 2.69, 1.90, 2.05, 1.31, 0.78, 0.96, 0.99, 0.99]

labels = [f"M={M}\nd={d}" for M, d, _ in configs]
x = np.arange(len(configs))
w = 0.35

os.makedirs("Figures", exist_ok=True)

# --- Figure 1: Throughput comparison (two subplots) ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# SDDMM throughput
ax1.bar(x - w/2, sddmm_base_gflops, w, label="Baseline", color="#5B9BD5")
ax1.bar(x + w/2, sddmm_opt_gflops, w, label="Optimized (Warp)", color="#ED7D31")
ax1.set_ylabel("Throughput (GFLOP/s)")
ax1.set_title("SDDMM Throughput")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
ax1.legend()
ax1.set_yscale("log")
ax1.grid(axis="y", alpha=0.3)

# SpMM throughput
ax2.bar(x - w/2, spmm_base_gflops, w, label="Baseline", color="#5B9BD5")
ax2.bar(x + w/2, spmm_opt_gflops, w, label="Optimized (Warp)", color="#ED7D31")
ax2.set_ylabel("Throughput (GFLOP/s)")
ax2.set_title("SpMM Throughput")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
ax2.legend()
ax2.set_yscale("log")
ax2.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("Figures/throughput.png", dpi=200, bbox_inches="tight")
plt.close()

# --- Figure 2: Speedup comparison ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

colors_sddmm = ["#ED7D31" if s >= 1.0 else "#C00000" for s in sddmm_speedup]
bars1 = ax1.bar(x, sddmm_speedup, 0.6, color=colors_sddmm)
ax1.axhline(y=1.0, color="black", linestyle="--", linewidth=0.8, label="1.0x (no speedup)")
ax1.set_ylabel("Speedup (Opt / Baseline)")
ax1.set_title("SDDMM Speedup")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
ax1.legend(fontsize=8)
ax1.grid(axis="y", alpha=0.3)
for bar, val in zip(bars1, sddmm_speedup):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
             f"{val:.1f}x", ha="center", va="bottom", fontsize=7)

bars2 = ax2.bar(x, spmm_speedup, 0.6, color="#ED7D31")
ax2.set_ylabel("Speedup (Opt / Baseline)")
ax2.set_title("SpMM Speedup")
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
ax2.grid(axis="y", alpha=0.3)
for bar, val in zip(bars2, spmm_speedup):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.1f}x", ha="center", va="bottom", fontsize=7)

plt.tight_layout()
plt.savefig("Figures/speedup.png", dpi=200, bbox_inches="tight")
plt.close()

print("Saved: Figures/throughput.png")
print("Saved: Figures/speedup.png")
