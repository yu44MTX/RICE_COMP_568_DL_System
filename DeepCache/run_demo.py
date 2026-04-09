"""
DeepCache Demo Script for COMP 468/568 Project
Runs SD1.5 baseline vs DeepCache with different cache_interval settings.
Measures speedup and saves generated images for comparison.
"""
import os
import sys
import time
import json
import torch
import numpy as np
from torchvision.utils import save_image

RESULTS_DIR = "demo_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

def set_random_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def get_gpu_info():
    if torch.cuda.is_available():
        return {
            "device": torch.cuda.get_device_name(0),
            "memory_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        }
    return {"device": "CPU"}

def compute_psnr(img1, img2):
    """Compute PSNR between two tensors."""
    mse = torch.mean((img1 - img2) ** 2).item()
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)

def run_experiment():
    from diffusers import StableDiffusionPipeline
    from DeepCache import DeepCacheSDHelper

    results = {"gpu_info": get_gpu_info(), "experiments": []}
    print(f"GPU: {results['gpu_info']}")

    # Load model once
    print("Loading Stable Diffusion v1.5...")
    pipe = StableDiffusionPipeline.from_pretrained(
        'runwayml/stable-diffusion-v1-5', torch_dtype=torch.float16
    ).to("cuda:0")

    prompts = [
        "a photo of an astronaut riding a horse on the moon, high quality, detailed",
        "a beautiful landscape painting of mountains at sunset, oil on canvas",
        "a cute cat sitting on a windowsill, photorealistic, 4k",
    ]

    cache_intervals = [2, 3, 5]

    # Warmup
    print("Warming up GPU...")
    set_random_seed(42)
    _ = pipe("warmup", num_inference_steps=20, output_type='pt').images
    torch.cuda.synchronize()

    for pi, prompt in enumerate(prompts):
        print(f"\n{'='*60}")
        print(f"Prompt {pi+1}: {prompt}")
        print(f"{'='*60}")

        # Baseline
        print("  Running baseline (no cache)...")
        set_random_seed(42)
        torch.cuda.synchronize()
        start = time.time()
        baseline_output = pipe(prompt, num_inference_steps=50, output_type='pt').images[0]
        torch.cuda.synchronize()
        baseline_time = time.time() - start
        print(f"  Baseline time: {baseline_time:.2f}s")
        save_image([baseline_output], f"{RESULTS_DIR}/prompt{pi}_baseline.png")

        for ci in cache_intervals:
            print(f"  Running DeepCache (cache_interval={ci})...")
            helper = DeepCacheSDHelper(pipe=pipe)
            helper.set_params(cache_interval=ci, cache_branch_id=0)
            helper.enable()

            set_random_seed(42)
            torch.cuda.synchronize()
            start = time.time()
            dc_output = pipe(prompt, num_inference_steps=50, output_type='pt').images[0]
            torch.cuda.synchronize()
            dc_time = time.time() - start

            psnr = compute_psnr(baseline_output, dc_output)
            speedup = baseline_time / dc_time
            print(f"  DeepCache(interval={ci}): {dc_time:.2f}s, speedup={speedup:.2f}x, PSNR={psnr:.2f}dB")

            save_image([dc_output], f"{RESULTS_DIR}/prompt{pi}_deepcache_ci{ci}.png")

            # Side-by-side comparison
            save_image([baseline_output, dc_output], f"{RESULTS_DIR}/prompt{pi}_compare_ci{ci}.png", nrow=2)

            results["experiments"].append({
                "prompt": prompt,
                "cache_interval": ci,
                "baseline_time_s": round(baseline_time, 3),
                "deepcache_time_s": round(dc_time, 3),
                "speedup": round(speedup, 3),
                "psnr_db": round(psnr, 2),
                "num_inference_steps": 50,
            })
            helper.disable()

    # Save results JSON
    with open(f"{RESULTS_DIR}/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nAll results saved to {RESULTS_DIR}/")

    # Print summary table
    print("\n" + "="*80)
    print("SUMMARY TABLE")
    print("="*80)
    print(f"{'Prompt':>8} | {'Interval':>8} | {'Baseline(s)':>11} | {'DeepCache(s)':>12} | {'Speedup':>7} | {'PSNR(dB)':>8}")
    print("-"*80)
    for e in results["experiments"]:
        print(f"{'P'+str(prompts.index(e['prompt'])+1):>8} | {e['cache_interval']:>8} | {e['baseline_time_s']:>11.3f} | {e['deepcache_time_s']:>12.3f} | {e['speedup']:>6.2f}x | {e['psnr_db']:>8.2f}")

if __name__ == "__main__":
    run_experiment()
