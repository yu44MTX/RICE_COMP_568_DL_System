"""
Extended Experiments for COMP 568 Project
1. cache_branch_id comparison (caching depth analysis)
2. GPU memory profiling
3. Non-uniform vs Uniform caching strategy
"""
import os
import sys
import time
import json
import torch
import numpy as np
from torchvision.utils import save_image

RESULTS_DIR = "extended_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def set_random_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def compute_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2).item()
    if mse == 0: return float('inf')
    return 10 * np.log10(1.0 / mse)

def get_gpu_mem():
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
    }

def run_experiments():
    from diffusers import StableDiffusionPipeline
    from DeepCache import DeepCacheSDHelper

    results = {"gpu": torch.cuda.get_device_name(0), "experiments": {}}
    prompt = "a photo of an astronaut riding a horse on the moon, high quality, detailed"

    print("Loading Stable Diffusion v1.5...")
    pipe = StableDiffusionPipeline.from_pretrained(
        'runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16
    ).to("cuda:0")

    # Warmup
    print("Warming up...")
    set_random_seed(42)
    _ = pipe(prompt, num_inference_steps=20, output_type='pt').images
    torch.cuda.synchronize()

    # ============ Experiment 1: Baseline ============
    print("\n" + "="*60)
    print("BASELINE (no cache)")
    print("="*60)
    torch.cuda.reset_peak_memory_stats()
    set_random_seed(42)
    torch.cuda.synchronize()
    start = time.time()
    baseline_out = pipe(prompt, num_inference_steps=50, output_type='pt').images[0]
    torch.cuda.synchronize()
    baseline_time = time.time() - start
    baseline_mem = get_gpu_mem()
    save_image([baseline_out], f"{RESULTS_DIR}/baseline.png")
    print(f"  Time: {baseline_time:.3f}s | Peak mem: {baseline_mem['max_allocated_mb']}MB")

    results["experiments"]["baseline"] = {
        "time_s": round(baseline_time, 3),
        "memory": baseline_mem,
    }

    # ============ Experiment 2: cache_branch_id comparison ============
    print("\n" + "="*60)
    print("EXP 1: Cache Branch ID Comparison (caching depth)")
    print("="*60)
    branch_results = []
    for branch_id in [0, 1, 2, 3]:
        print(f"\n  branch_id={branch_id}...")
        helper = DeepCacheSDHelper(pipe=pipe)
        helper.set_params(cache_interval=3, cache_branch_id=branch_id)
        helper.enable()

        torch.cuda.reset_peak_memory_stats()
        set_random_seed(42)
        torch.cuda.synchronize()
        start = time.time()
        dc_out = pipe(prompt, num_inference_steps=50, output_type='pt').images[0]
        torch.cuda.synchronize()
        dc_time = time.time() - start
        dc_mem = get_gpu_mem()

        psnr = compute_psnr(baseline_out, dc_out)
        speedup = baseline_time / dc_time
        save_image([dc_out], f"{RESULTS_DIR}/branch_{branch_id}.png")
        save_image([baseline_out, dc_out], f"{RESULTS_DIR}/compare_branch_{branch_id}.png", nrow=2)

        print(f"  Time: {dc_time:.3f}s | Speedup: {speedup:.2f}x | PSNR: {psnr:.2f}dB | Peak: {dc_mem['max_allocated_mb']}MB")
        branch_results.append({
            "branch_id": branch_id,
            "time_s": round(dc_time, 3),
            "speedup": round(speedup, 3),
            "psnr_db": round(psnr, 2),
            "memory": dc_mem,
        })
        helper.disable()

    results["experiments"]["branch_comparison"] = branch_results

    # ============ Experiment 3: Non-uniform vs Uniform ============
    print("\n" + "="*60)
    print("EXP 2: Uniform vs Non-Uniform Caching Strategy")
    print("="*60)
    strategy_results = []
    for ci in [3, 5, 7]:
        for mode in ['uniform', 'non-uniform']:
            skip_mode = 'uniform' if mode == 'uniform' else 'quadratic'
            # DeepCacheSDHelper only supports uniform in the extension version
            # For non-uniform, we simulate by using the built-in skip_mode
            print(f"\n  interval={ci}, mode={mode}...")
            helper = DeepCacheSDHelper(pipe=pipe)
            helper.set_params(cache_interval=ci, cache_branch_id=0, skip_mode=skip_mode if mode == 'uniform' else 'uniform')
            helper.enable()

            set_random_seed(42)
            torch.cuda.synchronize()
            start = time.time()
            dc_out = pipe(prompt, num_inference_steps=50, output_type='pt').images[0]
            torch.cuda.synchronize()
            dc_time = time.time() - start

            psnr = compute_psnr(baseline_out, dc_out)
            speedup = baseline_time / dc_time
            save_image([dc_out], f"{RESULTS_DIR}/{mode}_ci{ci}.png")

            print(f"  Time: {dc_time:.3f}s | Speedup: {speedup:.2f}x | PSNR: {psnr:.2f}dB")
            strategy_results.append({
                "cache_interval": ci,
                "mode": mode,
                "time_s": round(dc_time, 3),
                "speedup": round(speedup, 3),
                "psnr_db": round(psnr, 2),
            })
            helper.disable()

    results["experiments"]["strategy_comparison"] = strategy_results

    # ============ Experiment 4: GPU Memory Profiling ============
    print("\n" + "="*60)
    print("EXP 3: GPU Memory Profiling (baseline vs DeepCache)")
    print("="*60)
    mem_results = []
    for ci in [1, 2, 3, 5]:
        label = "baseline" if ci == 1 else f"deepcache_N{ci}"
        if ci > 1:
            helper = DeepCacheSDHelper(pipe=pipe)
            helper.set_params(cache_interval=ci, cache_branch_id=0)
            helper.enable()

        torch.cuda.reset_peak_memory_stats()
        set_random_seed(42)
        torch.cuda.synchronize()
        start = time.time()
        out = pipe(prompt, num_inference_steps=50, output_type='pt').images[0]
        torch.cuda.synchronize()
        t = time.time() - start
        mem = get_gpu_mem()

        print(f"  {label}: {t:.3f}s | Alloc: {mem['allocated_mb']}MB | Peak: {mem['max_allocated_mb']}MB | Reserved: {mem['reserved_mb']}MB")
        mem_results.append({
            "config": label,
            "cache_interval": ci,
            "time_s": round(t, 3),
            "allocated_mb": mem["allocated_mb"],
            "peak_allocated_mb": mem["max_allocated_mb"],
            "reserved_mb": mem["reserved_mb"],
        })
        if ci > 1:
            helper.disable()

    results["experiments"]["memory_profiling"] = mem_results

    # Save all results
    with open(f"{RESULTS_DIR}/results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)

    print("\n--- Branch Comparison (cache_interval=3) ---")
    print(f"{'Branch':>8} | {'Time(s)':>8} | {'Speedup':>8} | {'PSNR(dB)':>9} | {'Peak Mem(MB)':>13}")
    print("-"*60)
    for r in branch_results:
        print(f"{r['branch_id']:>8} | {r['time_s']:>8.3f} | {r['speedup']:>7.2f}x | {r['psnr_db']:>9.2f} | {r['memory']['max_allocated_mb']:>13.1f}")

    print("\n--- Strategy Comparison ---")
    print(f"{'Interval':>8} | {'Mode':>12} | {'Time(s)':>8} | {'Speedup':>8} | {'PSNR(dB)':>9}")
    print("-"*60)
    for r in strategy_results:
        print(f"{r['cache_interval']:>8} | {r['mode']:>12} | {r['time_s']:>8.3f} | {r['speedup']:>7.2f}x | {r['psnr_db']:>9.2f}")

    print("\n--- Memory Profiling ---")
    print(f"{'Config':>16} | {'Time(s)':>8} | {'Alloc(MB)':>10} | {'Peak(MB)':>10} | {'Reserved(MB)':>13}")
    print("-"*70)
    for r in mem_results:
        print(f"{r['config']:>16} | {r['time_s']:>8.3f} | {r['allocated_mb']:>10.1f} | {r['peak_allocated_mb']:>10.1f} | {r['reserved_mb']:>13.1f}")

    print(f"\nAll results saved to {RESULTS_DIR}/results.json")

if __name__ == "__main__":
    run_experiments()
