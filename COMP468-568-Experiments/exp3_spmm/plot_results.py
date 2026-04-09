
#!/usr/bin/env python3
import argparse
import csv
import glob
import os
from collections import defaultdict

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError as exc:
    raise SystemExit(
        "matplotlib is required. Install with: python3 -m pip install matplotlib"
    ) from exc



def latest_csv(data_dir: str) -> str:
    candidates = sorted(glob.glob(os.path.join(data_dir, "*_spmm_sweep.csv")))
    if not candidates:
        raise FileNotFoundError(f"No *_spmm_sweep.csv found in {data_dir}")
    return candidates[-1]


def load_rows(csv_path: str):
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["m"] = int(row["m"])
            row["k"] = int(row["k"])
            row["n"] = int(row["n"])
            row["density"] = float(row["density"])
            row["time_ms"] = float(row["time_ms"])
            row["gflops"] = float(row["gflops"])
            row["max_error"] = float(row["max_error"])
            rows.append(row)
    return rows


def plot_metric(rows, metric: str, ylabel: str, out_path: str, title_suffix: str):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["impl"]].append(row)

    plt.figure(figsize=(8, 5))
    for impl in sorted(grouped.keys()):
        series = sorted(grouped[impl], key=lambda r: r["density"])
        x = [r["density"] for r in series]
        y = [r[metric] for r in series]
        plt.plot(x, y, marker="o", linewidth=2, label=impl)

    plt.xscale("log")
    plt.xlabel("Density (nnz ratio)")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs Density ({title_suffix})")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_metric_on_axis(ax, rows, metric: str, ylabel: str, title_suffix: str):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["impl"]].append(row)

    for impl in sorted(grouped.keys()):
        series = sorted(grouped[impl], key=lambda r: r["density"])
        x = [r["density"] for r in series]
        y = [r[metric] for r in series]
        ax.plot(x, y, marker="o", linewidth=2, label=impl)

    ax.set_xscale("log")
    ax.set_xlabel("Density (nnz ratio)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} vs Density ({title_suffix})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()


def plot_combined_figure(by_cfg, out_path: str):
    cfg_items = sorted(by_cfg.items())
    n_cfg = len(cfg_items)
    if n_cfg == 0:
        return

    fig, axes = plt.subplots(n_cfg, 2, figsize=(14, 4 * n_cfg), squeeze=False)
    for row_idx, ((m, k, n), cfg_rows) in enumerate(cfg_items):
        title_suffix = f"M={m}, K={k}, N={n}"
        plot_metric_on_axis(
            axes[row_idx][0],
            cfg_rows,
            metric="gflops",
            ylabel="GFLOP/s",
            title_suffix=title_suffix,
        )
        plot_metric_on_axis(
            axes[row_idx][1],
            cfg_rows,
            metric="time_ms",
            ylabel="Runtime (ms)",
            title_suffix=title_suffix,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def print_speedup_summary(rows):
    by_density = defaultdict(dict)
    for row in rows:
        by_density[row["density"]][row["impl"]] = row["gflops"]

    print("Density,baseline_gflops,opt_gflops,speedup_percent")
    speedups = []
    for density in sorted(by_density.keys()):
        baseline = by_density[density].get("baseline")
        opt = by_density[density].get("opt")
        if baseline is None or opt is None or baseline == 0.0:
            continue
        speedup = (opt - baseline) * 100.0 / baseline
        speedups.append(speedup)
        print(f"{density:.6f},{baseline:.6f},{opt:.6f},{speedup:.2f}")

    if speedups:
        avg_speedup = sum(speedups) / len(speedups)
        print(f"Average speedup (%): {avg_speedup:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Plot SpMM benchmark results.")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to input CSV. If omitted, use the latest CSV in --data-dir.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing *_spmm_sweep.csv files.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data",
        help="Directory to save generated plots.",
    )
    parser.add_argument("--m", type=int, default=None, help="Filter by M dimension.")
    parser.add_argument("--k", type=int, default=None, help="Filter by K dimension.")
    parser.add_argument("--n", type=int, default=None, help="Filter by N dimension.")
    args = parser.parse_args()

    csv_path = args.csv if args.csv else latest_csv(args.data_dir)
    rows = load_rows(csv_path)
    if not rows:
        raise RuntimeError(f"No data rows found in {csv_path}")

    if args.m is not None:
        rows = [r for r in rows if r["m"] == args.m]
    if args.k is not None:
        rows = [r for r in rows if r["k"] == args.k]
    if args.n is not None:
        rows = [r for r in rows if r["n"] == args.n]
    if not rows:
        raise RuntimeError("No rows left after applying m/k/n filters.")

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(csv_path))[0]

    by_cfg = defaultdict(list)
    for row in rows:
        by_cfg[(row["m"], row["k"], row["n"])].append(row)

    print(f"Input CSV: {csv_path}")
    for (m, k, n), cfg_rows in sorted(by_cfg.items()):
        suffix = f"m{m}_k{k}_n{n}"
        title_suffix = f"M={m}, K={k}, N={n}"
        gflops_png = os.path.join(args.out_dir, f"{stem}_{suffix}_gflops_vs_density.png")
        time_png = os.path.join(args.out_dir, f"{stem}_{suffix}_time_vs_density.png")
        plot_metric(cfg_rows, metric="gflops", ylabel="GFLOP/s", out_path=gflops_png, title_suffix=title_suffix)
        plot_metric(cfg_rows, metric="time_ms", ylabel="Runtime (ms)", out_path=time_png, title_suffix=title_suffix)
        print(f"Saved: {gflops_png}")
        print(f"Saved: {time_png}")
        print(f"Speedup summary ({suffix}):")
        print_speedup_summary(cfg_rows)

    combined_png = os.path.join(args.out_dir, f"{stem}_combined.png")
    plot_combined_figure(by_cfg, combined_png)
    print(f"Saved: {combined_png}")


if __name__ == "__main__":
    main()
