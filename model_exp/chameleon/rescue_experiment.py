#!/usr/bin/env python3
"""
Remove-then-Rescue Experiment (Chameleon-7B)
=============================================
Bidirectional causal control: remove VL axis at L5 (hub), then attempt rescue
by re-injecting the axis at L6, L7, or same layer. Compare to random direction
control to confirm direction-specificity of rescue.

Conditions:
  1  Baseline          no intervention
  2  Remove           L5: h = h - (h·axis)·axis
  3  Rescue@L6        L5: remove + L6: h += β·axis (constant shift)
  4  Rescue@L7        L5: remove + L7: h += β·axis (constant shift)
  5  Rescue@L5_same   L5: h = h - (h·axis)·axis + β·axis (same layer)
  6  RandomRescue@L6  L5: remove + L6: h += β·random_unit_vector

β sweep: calibrated to σ of L5 projections, 5 values covering [0.5σ, 5σ].
Pre-calibration runs 50 baseline samples to estimate σ before full eval.

Outputs: chameleon/rescue/
  results.json        full per-condition per-β results
  summary_table.txt   formatted table per spec
  calibration.json    L5 projection stats

Usage:
  python rescue_experiment.py --gpu 0
  python rescue_experiment.py --gpu 0 --n_calibrate 50 --n_samples 250
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = "./LLMs/chameleon-7b"
BBH_DIR = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR = os.path.join(BASE_DIR, "rescue")

# ── Chameleon token ranges ─────────────────────────────────────────────────────
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
TEXT_TOKEN_START = 16384

# ── Hub layer (from layer-scan: L5, DD=+0.332) ────────────────────────────────
REMOVE_LAYER = 5
RESCUE_LAYERS = {"L6": 6, "L7": 7}

# ── Eval config ───────────────────────────────────────────────────────────────
# Use CoT format (same as original layer-scan experiments that found L5 hub).
# 3-shot BBH format with max_new_tokens=16 bypasses the CoT reasoning pathway
# and shows no intervention effect at L5.
MAX_NEW_TOKENS = 128
TASKS = ["navigate", "boolean_expressions"]
YES_NO_TASKS = {"navigate", "web_of_lies"}
TRUE_FALSE_TASKS = {"boolean_expressions", "formal_fallacies"}

COT_PROMPT = "Q: {question}\nLet's think step by step.\nA:"


# ── Data loading ──────────────────────────────────────────────────────────────
def load_task(task_name, n_samples=250, skip_first=0):
    path = os.path.join(BBH_DIR, f"{task_name}.json")
    with open(path) as f:
        data = json.load(f)
    return data["examples"][skip_first: skip_first + n_samples]


def get_demos_and_examples(task_name, n_samples=250):
    exs = load_task(task_name, n_samples=n_samples)
    return [], exs  # no demos for CoT format


def build_prompt(demos, test_input):
    return COT_PROMPT.format(question=test_input)


def extract_answer(text, task_name):
    import re
    # First try "the answer is X" marker (CoT output)
    t_lower = text.lower().strip()
    for marker in ["the answer is ", "answer is "]:
        idx = t_lower.rfind(marker)
        if idx != -1:
            answer = t_lower[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            answer = answer.strip().rstrip(".")
            if answer:
                return answer.capitalize()
    # Fallback: regex match for task-specific answer patterns
    if task_name in YES_NO_TASKS:
        m = re.search(r"\b(yes|no)\b", t_lower)
        if m:
            return m.group(1).capitalize()
    if task_name in TRUE_FALSE_TASKS:
        m = re.search(r"\b(true|false)\b", t_lower)
        if m:
            return m.group(1).capitalize()
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1].rstrip(".") if lines else "no_match"


def is_correct(pred, target, task_name):
    if pred == "no_match":
        return False
    return pred.lower().strip() == target.lower().strip()


# ── Axis ──────────────────────────────────────────────────────────────────────
def compute_embedding_axis(model):
    embed = model.model.embed_tokens.weight.data.float()
    vis_centroid = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END].mean(dim=0)
    txt_centroid = embed[TEXT_TOKEN_START:].mean(dim=0)
    axis = txt_centroid - vis_centroid
    return (axis / axis.norm()).cpu()


def random_unit_vector(dim, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return torch.tensor(v / np.linalg.norm(v))


# ── Hook factories ────────────────────────────────────────────────────────────
def make_remove_hook(axis):
    """Remove axis component: h ← h - (h·axis)·axis."""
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


def make_remove_and_shift_hook(axis, beta):
    """Same-layer rescue: h ← h - (h·axis)·axis + β·axis."""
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
        h_mod = (h32 - proj * ax + beta * ax).to(h.dtype)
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
        h32 = h.to(torch.float32)
        proj = (h32 * ax).sum(-1)  # [batch, seq_len]
        storage.append(proj.detach().cpu().float().numpy())
        return out
    return hook


# ── Eval ──────────────────────────────────────────────────────────────────────
def eval_task(model, tokenizer, task_name, n_samples, device):
    demos, exs = get_demos_and_examples(task_name, n_samples)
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
def calibrate(model, tokenizer, axis, n_calibrate, n_samples, device):
    """Run n_calibrate navigate samples, capture L5 projection stats."""
    print(f"\n{'='*60}")
    print(f"Calibration: {n_calibrate} navigate samples at L5")
    print(f"{'='*60}")
    storage = []
    hook = model.model.layers[REMOVE_LAYER].register_forward_hook(
        make_capture_hook(axis, storage)
    )

    demos, exs = get_demos_and_examples("navigate", n_calibrate)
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

    print(f"  L5 projection stats across {len(all_proj):,} positions:")
    print(f"    mean  = {mean_proj:.4f}")
    print(f"    std   = {std_proj:.4f}")
    print(f"    |mean|= {abs_mean:.4f}")

    sigma = std_proj
    beta_mults = [0.5, 1.0, 2.0, 3.5, 5.0]
    beta_values = [round(m * sigma, 4) for m in beta_mults]
    print(f"\n  σ = {sigma:.4f}")
    print(f"  β range ({[f'{m}σ' for m in beta_mults]}): {beta_values}")

    calib_info = {
        "layer": REMOVE_LAYER,
        "n_positions": int(len(all_proj)),
        "mean": mean_proj,
        "std": std_proj,
        "abs_mean": abs_mean,
        "sigma": sigma,
        "beta_multipliers": beta_mults,
        "beta_values": beta_values,
    }
    return beta_values, calib_info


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
    print("Remove-then-Rescue Experiment (Chameleon-7B)")
    print(f"n_samples={args.n_samples}  n_calibrate={args.n_calibrate}")
    print(f"Remove layer: L{REMOVE_LAYER}")
    print("=" * 60)

    # ── Load model ─────────────────────────────────────────────────────────────
    print("\nLoading model…")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    device = next(model.parameters()).device
    print(f"  Loaded in {time.time()-t0:.1f}s  device={device}")

    # ── Compute axis ───────────────────────────────────────────────────────────
    print("\nComputing embedding axis…")
    axis = compute_embedding_axis(model)
    rand_axis = random_unit_vector(axis.shape[0], seed=42)
    print(f"  axis norm={axis.norm():.6f}  "
          f"cos(axis,rand)={torch.dot(axis, rand_axis).item():.4f}")

    # ── Calibration ────────────────────────────────────────────────────────────
    beta_values, calib_info = calibrate(
        model, tokenizer, axis, args.n_calibrate, args.n_samples, device
    )

    # ── Baseline (Condition 1) ─────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("Condition 1 — Baseline")
    print(f"{'─'*60}")
    baseline_acc = {}
    for t in TASKS:
        acc, n = eval_task(model, tokenizer, t, args.n_samples, device)
        baseline_acc[t] = acc
        print(f"  {t:<35} {acc:.3f}  (n={n})")

    # ── All intervention conditions ────────────────────────────────────────────
    all_results = []

    def run_condition(cond_name, hook_setups, beta_val=None):
        """Register hooks, eval, remove hooks. hook_setups: list of (layer_idx, hook_fn)."""
        hooks = [model.model.layers[li].register_forward_hook(fn)
                 for li, fn in hook_setups]
        try:
            task_res = {}
            for t in TASKS:
                acc, n = eval_task(model, tokenizer, t, args.n_samples, device)
                task_res[t] = {
                    "accuracy": acc,
                    "delta_vs_baseline": acc - baseline_acc[t],
                    "n": n,
                }
            delta_nav = task_res["navigate"]["delta_vs_baseline"]
            delta_bool = task_res["boolean_expressions"]["delta_vs_baseline"]
            dd = delta_nav - delta_bool
            entry = {
                "condition": cond_name,
                "beta": beta_val,
                "tasks": task_res,
                "delta_nav": delta_nav,
                "delta_bool": delta_bool,
                "dd": dd,
            }
            all_results.append(entry)
            beta_str = f" β={beta_val:.4f}" if beta_val is not None else ""
            print(f"  {cond_name}{beta_str}: nav={task_res['navigate']['accuracy']:.3f}"
                  f" (Δ={delta_nav:+.3f})  bool={task_res['boolean_expressions']['accuracy']:.3f}"
                  f" (Δ={delta_bool:+.3f})  DD={dd:+.3f}")
            return entry
        finally:
            for h in hooks:
                h.remove()

    # Condition 2 — Remove only
    print(f"\n{'─'*60}")
    print("Condition 2 — Remove only (L5, α=1.0)")
    print(f"{'─'*60}")
    remove_entry = run_condition(
        "remove_only",
        [(REMOVE_LAYER, make_remove_hook(axis))],
        beta_val=None,
    )
    nav_loss = -remove_entry["delta_nav"]  # positive number = amount lost

    # Conditions 3, 4, 5 — Rescue with varying β
    for beta in beta_values:
        # Condition 3 — Rescue at L6
        print(f"\n{'─'*60}")
        print(f"Condition 3 — Rescue@L6  β={beta:.4f}")
        print(f"{'─'*60}")
        run_condition(
            "rescue_L6",
            [(REMOVE_LAYER, make_remove_hook(axis)),
             (6, make_shift_hook(axis, beta))],
            beta_val=beta,
        )

        # Condition 4 — Rescue at L7
        print(f"\n{'─'*60}")
        print(f"Condition 4 — Rescue@L7  β={beta:.4f}")
        print(f"{'─'*60}")
        run_condition(
            "rescue_L7",
            [(REMOVE_LAYER, make_remove_hook(axis)),
             (7, make_shift_hook(axis, beta))],
            beta_val=beta,
        )

        # Condition 5 — Rescue at L5 (same layer)
        print(f"\n{'─'*60}")
        print(f"Condition 5 — Rescue@L5_same  β={beta:.4f}")
        print(f"{'─'*60}")
        run_condition(
            "rescue_L5_same",
            [(REMOVE_LAYER, make_remove_and_shift_hook(axis, beta))],
            beta_val=beta,
        )

        # Condition 6 — Random rescue at L6
        print(f"\n{'─'*60}")
        print(f"Condition 6 — RandomRescue@L6  β={beta:.4f}")
        print(f"{'─'*60}")
        run_condition(
            "random_rescue_L6",
            [(REMOVE_LAYER, make_remove_hook(axis)),
             (6, make_shift_hook(rand_axis, beta))],
            beta_val=beta,
        )

    # ── Save results ───────────────────────────────────────────────────────────
    output = {
        "model": "chameleon-7b",
        "remove_layer": REMOVE_LAYER,
        "n_samples": args.n_samples,
        "n_calibrate": args.n_calibrate,
        "baseline": {t: {"accuracy": baseline_acc[t]} for t in TASKS},
        "calibration": calib_info,
        "beta_values": beta_values,
        "nav_loss_from_remove": nav_loss,
        "results": all_results,
    }

    results_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved → {results_path}")

    # ── Save calibration separately ────────────────────────────────────────────
    with open(os.path.join(OUTPUT_DIR, "calibration.json"), "w") as f:
        json.dump(calib_info, f, indent=2)

    # ── Print summary table ────────────────────────────────────────────────────
    b_nav = baseline_acc["navigate"]
    b_bool = baseline_acc["boolean_expressions"]
    remove_nav = remove_entry["tasks"]["navigate"]["accuracy"]
    remove_bool = remove_entry["tasks"]["boolean_expressions"]["accuracy"]

    lines = ["=" * 90,
             "SUMMARY TABLE",
             "=" * 90,
             f"Baseline: navigate={b_nav:.3f}  boolean={b_bool:.3f}",
             f"Remove only (C2): navigate={remove_nav:.3f} (Δ={remove_nav-b_nav:+.3f})  "
             f"boolean={remove_bool:.3f} (Δ={remove_bool-b_bool:+.3f})  "
             f"nav_loss={nav_loss:.3f}",
             "",
             f"{'Condition':<22} {'β':>8}  {'navigate':>8}  {'boolean':>8}  "
             f"{'Δ_nav vs base':>14}  {'Δ_nav vs remove':>16}",
             "-" * 90,
             f"{'1-Baseline':<22} {'—':>8}  {b_nav:>8.3f}  {b_bool:>8.3f}  "
             f"{'—':>14}  {'—':>16}",
             f"{'2-Remove':<22} {'—':>8}  {remove_nav:>8.3f}  {remove_bool:>8.3f}  "
             f"{remove_nav-b_nav:>+14.3f}  {'0.000':>16}",
             ]

    for r in all_results:
        if r["condition"] == "remove_only":
            continue
        beta_str = f"{r['beta']:.4f}"
        nav_acc = r["tasks"]["navigate"]["accuracy"]
        bool_acc = r["tasks"]["boolean_expressions"]["accuracy"]
        delta_vs_base = nav_acc - b_nav
        delta_vs_remove = nav_acc - remove_nav
        rescue_pct = (delta_vs_remove / nav_loss * 100) if nav_loss > 0 else 0.0
        lines.append(
            f"{r['condition']:<22} {beta_str:>8}  {nav_acc:>8.3f}  {bool_acc:>8.3f}  "
            f"{delta_vs_base:>+14.3f}  {delta_vs_remove:>+16.3f} ({rescue_pct:+.1f}%)"
        )

    lines += ["=" * 90,
              f"* nav_loss (remove only) = {nav_loss:.3f}",
              f"* Rescue success threshold: Δ_nav_vs_remove >= +{0.3*nav_loss:.3f} (30% of loss)"]

    table_str = "\n".join(lines)
    print("\n" + table_str)
    with open(os.path.join(OUTPUT_DIR, "summary_table.txt"), "w") as f:
        f.write(table_str + "\n")

    print(f"\nAll done. Results in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
