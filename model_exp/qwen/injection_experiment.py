#!/usr/bin/env python3
"""
Hub-Layer Positive Injection Experiment (Qwen3-VL-8B)
======================================================
Test whether injecting the VL axis at the hub layer (L8) during text-only
inference selectively enhances spatial reasoning without affecting control tasks.

Conditions:
  1  Baseline          no intervention
  2  Remove            L8: h = h - (h·axis)·axis     (reproduce existing result)
  3  Amplify           L8: h = h + β·(h·axis)·axis   (amplify existing projection)
  4  Shift             L8: h = h + β·axis             (constant shift)
  5  RandomShift       L8: h = h + β·random_axis      (direction control)

β sweep:
  Condition 3 (amplify): [0.05, 0.10, 0.20, 0.30, 0.50]
  Conditions 4 & 5 (shift): calibrated to σ of L8 projections, 5 values [0.5σ–5σ]

Pre-calibration: 50 baseline samples → L8 projection stats.

Outputs: qwen/results/8B/injection/
  results.json       full per-condition per-β results
  calibration.json   L8 projection stats
  summary_table.txt  formatted table per spec

Usage:
  python injection_experiment.py --gpu 0
  python injection_experiment.py --gpu 0 --n_samples 250 --n_calibrate 50
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from models import MODELS, get_text_layers, load_model_and_processor  # noqa: E402
from bbh_tasks import build_prompt, extract_answer, get_demos, is_correct  # noqa: E402

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_KEY = "8B"
HUB_LAYER = 8
OUTPUT_DIR = os.path.join(BASE_DIR, "results", MODEL_KEY, "injection")
AXES_PATH = os.path.join(BASE_DIR, "results", MODEL_KEY, "diffmean", "layer_axes.pt")

MAX_NEW_TOKENS = 16
TASKS = ["reasoning_about_colored_objects", "web_of_lies", "boolean_expressions"]
SPATIAL_TASKS = {"reasoning_about_colored_objects"}
CONTROL_TASKS = {"web_of_lies", "boolean_expressions"}

# β values for amplify mode (multipliers, not absolute)
AMPLIFY_BETAS = [0.05, 0.10, 0.20, 0.30, 0.50]

# β values for shift mode: per spec [0.5, 1.0, 2.0, 5.0, 10.0]
# (σ-based calibration yields ~206–2061 which is >>h norm and destroys the model)
SHIFT_BETAS = [0.5, 1.0, 2.0, 5.0, 10.0]


def random_unit_vector(dim, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return torch.tensor(v / np.linalg.norm(v))


# ── Hook factories ────────────────────────────────────────────────────────────
def make_remove_hook(axis):
    """Remove: h ← h - (h·axis)·axis."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        h32 = h.to(torch.float32)
        proj = (h32 * ax).sum(-1, keepdim=True)
        h_mod = (h32 - proj * ax).to(h.dtype)
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


def make_amplify_hook(axis, beta):
    """Amplify: h ← h + β·(h·axis)·axis."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        h32 = h.to(torch.float32)
        proj = (h32 * ax).sum(-1, keepdim=True)
        h_mod = (h32 + beta * proj * ax).to(h.dtype)
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


def make_shift_hook(direction, beta):
    """Constant shift: h ← h + β·direction."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = direction.to(dev).to(torch.float32)
        d = cache[dev]
        h_mod = (h.to(torch.float32) + beta * d).to(h.dtype)
        return (h_mod,) + out[1:] if was_tuple else h_mod
    return hook


def make_capture_hook(axis, storage):
    """Capture projection values for calibration (no modification)."""
    cache = {}

    def hook(_mod, _inp, out):
        was_tuple = isinstance(out, tuple)
        h = out[0] if was_tuple else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        proj = (h.to(torch.float32) * ax).sum(-1)  # [batch, seq_len]
        storage.append(proj.detach().cpu().float().numpy())
        return out
    return hook


# ── Eval ──────────────────────────────────────────────────────────────────────
def eval_task(model, tokenizer, task_name, n_samples, device):
    demos, exs = get_demos(task_name, n_samples=n_samples)
    exs = exs[:n_samples]
    correct = 0
    for ex in tqdm(exs, desc=f"  {task_name}", leave=False):
        prompt = build_prompt(demos, ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(
                ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if is_correct(pred, ex["target"], task_name):
            correct += 1
    return correct / max(1, len(exs)), len(exs)


# ── Calibration ───────────────────────────────────────────────────────────────
def calibrate(model, tokenizer, layers, axis, n_calibrate, device):
    print(f"\n{'='*60}")
    print(f"Calibration: {n_calibrate} colored_objects samples at L{HUB_LAYER}")
    print(f"{'='*60}")

    storage = []
    hook = layers[HUB_LAYER].register_forward_hook(
        make_capture_hook(axis, storage)
    )

    demos, exs = get_demos("reasoning_about_colored_objects", n_samples=n_calibrate)
    for ex in tqdm(exs[:n_calibrate], desc="  calibrate", leave=False):
        prompt = build_prompt(demos, ex["input"])
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            model(ids)

    hook.remove()

    all_proj = np.concatenate([p.flatten() for p in storage])
    mean_proj = float(all_proj.mean())
    std_proj = float(all_proj.std())
    abs_mean = float(np.abs(all_proj).mean())

    print(f"  L{HUB_LAYER} projection stats across {len(all_proj):,} positions:")
    print(f"    mean  = {mean_proj:.4f}")
    print(f"    std   = {std_proj:.4f}")
    print(f"    |mean|= {abs_mean:.4f}")

    sigma = std_proj
    # Shift β uses fixed spec values [0.5,1,2,5,10]; σ-based values (~206-2061)
    # are in units of projection magnitude which is >>h norm and destroys output.
    shift_betas = SHIFT_BETAS
    print(f"\n  σ = {sigma:.4f}  (projection std; shift β uses fixed spec values)")
    print(f"  Shift β values (fixed): {shift_betas}")
    print(f"  Amplify β values: {AMPLIFY_BETAS}")

    calib_info = {
        "layer": HUB_LAYER,
        "n_positions": int(len(all_proj)),
        "mean": mean_proj,
        "std": std_proj,
        "abs_mean": abs_mean,
        "sigma": sigma,
        "shift_beta_note": "fixed per spec [0.5,1,2,5,10]; sigma-based values destroy model",
        "shift_beta_values": shift_betas,
        "amplify_beta_values": AMPLIFY_BETAS,
    }
    return shift_betas, calib_info


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--n_calibrate", type=int, default=50)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Hub-Layer Positive Injection (Qwen3-VL-8B)")
    print(f"n_samples={args.n_samples}  n_calibrate={args.n_calibrate}")
    print(f"Hub layer: L{HUB_LAYER}")
    print("=" * 60)

    # ── Load model ─────────────────────────────────────────────────────────────
    print("\nLoading model…")
    t0 = time.time()
    model, processor = load_model_and_processor(MODEL_KEY)
    tokenizer = processor.tokenizer
    layers = get_text_layers(model)
    num_layers = len(layers)
    device = next(model.parameters()).device
    print(f"  Loaded in {time.time()-t0:.1f}s  num_layers={num_layers}  device={device}")

    # ── Load axis ──────────────────────────────────────────────────────────────
    print(f"\nLoading per-layer DiffMean axes from {AXES_PATH}…")
    axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=False)
    all_axes = axes_data["axes"]
    assert all_axes.shape[0] == num_layers, \
        f"axes shape {all_axes.shape} != num_layers {num_layers}"
    axis = all_axes[HUB_LAYER]  # [d_model]
    axis = (axis / axis.norm()).float()
    rand_axis = random_unit_vector(axis.shape[0], seed=42)
    print(f"  axis L{HUB_LAYER} norm={axis.norm():.6f}  "
          f"cos(axis,rand)={torch.dot(axis, rand_axis).item():.4f}")

    # ── Calibration ────────────────────────────────────────────────────────────
    shift_betas, calib_info = calibrate(
        model, tokenizer, layers, axis, args.n_calibrate, device
    )

    # ── Baseline (Condition 1) ─────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("Condition 1 — Baseline")
    print(f"{'─'*60}")
    baseline_acc = {}
    for t in TASKS:
        acc, n = eval_task(model, tokenizer, t, args.n_samples, device)
        baseline_acc[t] = acc
        print(f"  {t:<40} {acc:.3f}  (n={n})")

    all_results = []

    def run_condition(cond_name, hook_fn, beta_val, mode):
        hook = layers[HUB_LAYER].register_forward_hook(hook_fn)
        try:
            task_res = {}
            for t in TASKS:
                acc, n = eval_task(model, tokenizer, t, args.n_samples, device)
                task_res[t] = {
                    "accuracy": acc,
                    "delta_vs_baseline": acc - baseline_acc[t],
                    "n": n,
                }
            co = task_res["reasoning_about_colored_objects"]
            wol = task_res["web_of_lies"]
            bl = task_res["boolean_expressions"]
            entry = {
                "condition": cond_name,
                "mode": mode,
                "beta": beta_val,
                "tasks": task_res,
            }
            all_results.append(entry)
            beta_str = f" β={beta_val}" if beta_val is not None else ""
            print(f"  {cond_name}{beta_str}: "
                  f"co={co['accuracy']:.3f}(Δ={co['delta_vs_baseline']:+.3f})  "
                  f"wol={wol['accuracy']:.3f}(Δ={wol['delta_vs_baseline']:+.3f})  "
                  f"bool={bl['accuracy']:.3f}(Δ={bl['delta_vs_baseline']:+.3f})")
            return entry
        finally:
            hook.remove()

    # Condition 2 — Remove (reproduce)
    print(f"\n{'─'*60}")
    print("Condition 2 — Remove (α=1.0)")
    print(f"{'─'*60}")
    run_condition("remove", make_remove_hook(axis), beta_val=None, mode="remove")

    # Condition 3 — Amplify (β sweep)
    print(f"\n{'─'*60}")
    print("Condition 3 — Amplify")
    print(f"{'─'*60}")
    for beta in AMPLIFY_BETAS:
        run_condition(
            "amplify",
            make_amplify_hook(axis, beta),
            beta_val=beta, mode="amplify",
        )

    # Condition 4 — Shift (β sweep)
    print(f"\n{'─'*60}")
    print("Condition 4 — Shift (constant injection)")
    print(f"{'─'*60}")
    best_shift_beta = None
    best_shift_co_delta = -999.0
    for beta in shift_betas:
        entry = run_condition(
            "shift",
            make_shift_hook(axis, beta),
            beta_val=beta, mode="shift",
        )
        co_delta = entry["tasks"]["reasoning_about_colored_objects"]["delta_vs_baseline"]
        if co_delta > best_shift_co_delta:
            best_shift_co_delta = co_delta
            best_shift_beta = beta

    # Condition 5 — Random shift (at best shift β)
    print(f"\n{'─'*60}")
    print(f"Condition 5 — RandomShift (at best shift β={best_shift_beta})")
    print(f"{'─'*60}")
    for beta in shift_betas:
        run_condition(
            "random_shift",
            make_shift_hook(rand_axis, beta),
            beta_val=beta, mode="random_shift",
        )

    # ── Save results ───────────────────────────────────────────────────────────
    output = {
        "model": MODEL_KEY,
        "hf_id": MODELS[MODEL_KEY]["hf_id"],
        "hub_layer": HUB_LAYER,
        "n_samples": args.n_samples,
        "n_calibrate": args.n_calibrate,
        "baseline": {t: {"accuracy": baseline_acc[t]} for t in TASKS},
        "calibration": calib_info,
        "amplify_betas": AMPLIFY_BETAS,
        "shift_betas": shift_betas,
        "best_shift_beta": best_shift_beta,
        "results": all_results,
    }

    results_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "calibration.json"), "w") as f:
        json.dump(calib_info, f, indent=2)
    print(f"\nSaved → {results_path}")

    # ── Print summary table ────────────────────────────────────────────────────
    b_co = baseline_acc["reasoning_about_colored_objects"]
    b_wol = baseline_acc["web_of_lies"]
    b_bool = baseline_acc["boolean_expressions"]

    lines = [
        "=" * 95,
        "SUMMARY TABLE",
        "=" * 95,
        f"Baseline: colored_obj={b_co:.3f}  web_lies={b_wol:.3f}  boolean={b_bool:.3f}",
        "",
        f"{'Condition':<18} {'β':>7}  {'colored_obj':>12}  {'web_lies':>10}  "
        f"{'boolean':>9}  {'Δ_co vs base':>13}",
        "-" * 95,
        f"{'1-Baseline':<18} {'—':>7}  {b_co:>12.3f}  {b_wol:>10.3f}  "
        f"{b_bool:>9.3f}  {'—':>13}",
    ]

    for r in all_results:
        beta_str = f"{r['beta']}" if r["beta"] is not None else "—"
        co = r["tasks"]["reasoning_about_colored_objects"]
        wol = r["tasks"]["web_of_lies"]
        bl = r["tasks"]["boolean_expressions"]
        cname = f"{r['condition']}"
        lines.append(
            f"{cname:<18} {beta_str:>7}  {co['accuracy']:>12.3f}  {wol['accuracy']:>10.3f}  "
            f"{bl['accuracy']:>9.3f}  {co['delta_vs_baseline']:>+13.3f}"
        )

    lines += [
        "=" * 95,
        "Success: Δ_co ≥ +0.03 AND |Δ_wol| < 0.03 → selective positive injection",
        f"Best shift β = {best_shift_beta}  (Δ_co = {best_shift_co_delta:+.3f})",
    ]

    table_str = "\n".join(lines)
    print("\n" + table_str)
    with open(os.path.join(OUTPUT_DIR, "summary_table.txt"), "w") as f:
        f.write(table_str + "\n")

    print(f"\nAll done. Results in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
