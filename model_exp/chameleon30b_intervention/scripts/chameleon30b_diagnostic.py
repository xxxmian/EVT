#!/usr/bin/env python3
"""
Chameleon-30B Diagnostic Scan: Why does the intervention fail on 30B?

Three experiments:
  1. Layer range scan (single centroid axis, varying layer ranges)
  2. Subspace projection (fix best layer range, vary # of directions k)
  3. Combined optimal (best layers × best k)

Only runs navigate + boolean_expressions, n=50, 3-shot.

Usage:
    python chameleon30b_diagnostic.py --gpu 0,1 [--n_samples 50]
"""

import argparse
import json
import os
import re
import gc
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 10

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}

FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}

SKIP_INDICES = {"boolean_expressions": {0, 1, 2}}

# ─── Layer range conditions for Experiment 1 ─────────────────────────────────
LAYER_CONDITIONS = {
    "L0-7":   list(range(0, 8)),     # 前15%
    "L0-11":  list(range(0, 12)),    # 前25% (等比7B的L0-7)
    "L0-15":  list(range(0, 16)),    # 前33%
    "L0-23":  list(range(0, 24)),    # 前50%
    "L8-15":  list(range(8, 16)),    # 中间层
    "L16-23": list(range(16, 24)),   # 中后层
}


# ─── Shared utilities ────────────────────────────────────────────────────────

def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    with open(path) as f:
        data = json.load(f)
    examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    shots = FEWSHOT[task_name]
    parts = [f"Q: {q}\nA: {a}" for q, a in shots]
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    text_lower = text.lower().strip()
    if task_name == "navigate":
        m = re.search(r'\b(yes|no)\b', text_lower)
        if m:
            return m.group(1).capitalize()
    else:
        m = re.search(r'\b(true|false)\b', text_lower)
        if m:
            return m.group(1).capitalize()
    m = re.search(r'\b(true|false|yes|no)\b', text_lower)
    if m:
        return {"yes": "Yes", "no": "No", "true": "True", "false": "False"}[m.group(1)]
    return "no_match"


def eval_task(model, tokenizer, task_name, n_samples):
    examples = load_task_data(task_name, n_samples)
    device = next(model.parameters()).device
    correct = 0
    no_match = 0
    for ex in examples:
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if pred == "no_match":
            no_match += 1
        elif pred.lower() == ex["target"].lower():
            correct += 1
    n = len(examples)
    return correct / n, no_match / n, n


def eval_both(model, tokenizer, n_samples, label=""):
    """Evaluate navigate and boolean_expressions, return dict."""
    nav_acc, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", n_samples)
    bool_acc, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", n_samples)
    if label:
        print(f"  {label}: nav={nav_acc:.1%}(nm={nav_nm:.0%}) "
              f"bool={bool_acc:.1%}(nm={bool_nm:.0%})", flush=True)
    return {"nav": nav_acc, "bool": bool_acc, "nav_nm": nav_nm, "bool_nm": bool_nm}


def compute_centroid_axis(model):
    """Compute the single text↔visual centroid axis (same as before)."""
    embed = model.model.embed_tokens.weight.data.cpu().float()
    vis = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt = embed[RESERVED_END:]
    axis = txt.mean(0) - vis.mean(0)
    return axis / axis.norm()


def make_single_axis_hook(axis_cpu):
    """Hook: remove single axis component (α=1)."""
    _cache = {}
    def hook(module, input, output):
        h = output[0]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev)
        ax = _cache[dev]
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = h.float() - proj * ax
        return (h_mod.to(h.dtype),) + output[1:]
    return hook


def make_subspace_hook(axes_cpu):
    """Hook: remove k-dimensional subspace component.
    axes_cpu: [k, hidden_dim], orthonormal rows.
    """
    _cache = {}
    def hook(module, input, output):
        h = output[0]  # [batch, seq, hidden]
        dev = h.device
        if dev not in _cache:
            _cache[dev] = axes_cpu.to(dev)
        axes = _cache[dev]  # [k, hidden]
        h_f = h.float()
        # Project out each axis: h = h - sum_i (h·a_i) a_i
        # Equivalent to: h = h - h @ axes^T @ axes  (since axes are orthonormal)
        proj = h_f @ axes.T  # [batch, seq, k]
        h_mod = h_f - proj @ axes  # [batch, seq, hidden]
        return (h_mod.to(h.dtype),) + output[1:]
    return hook


def register_hooks(model, layers, hook_fn):
    hooks = []
    for idx in layers:
        h = model.model.layers[idx].register_forward_hook(hook_fn)
        hooks.append(h)
    return hooks


def remove_hooks(hooks):
    for h in hooks:
        h.remove()


# ─── Experiment 1: Layer range scan ──────────────────────────────────────────

def experiment1(model, tokenizer, axis, n_samples):
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: Layer Range Scan (single centroid axis)")
    print("=" * 80)

    # Baseline
    print("\nRunning baseline...", flush=True)
    base = eval_both(model, tokenizer, n_samples, "baseline")

    results = [{"condition": "baseline", "layers": [], "pct": 0,
                **base, "drop_nav": 0, "drop_bool": 0}]

    for name, layers in LAYER_CONDITIONS.items():
        pct = len(layers) / 48 * 100
        print(f"\n{name} ({pct:.0f}% of layers)...", flush=True)

        hook_fn = make_single_axis_hook(axis)
        hooks = register_hooks(model, layers, hook_fn)
        r = eval_both(model, tokenizer, n_samples, name)
        remove_hooks(hooks)

        drop_nav = r["nav"] - base["nav"]
        drop_bool = r["bool"] - base["bool"]
        results.append({"condition": name, "layers": layers, "pct": pct,
                        **r, "drop_nav": drop_nav, "drop_bool": drop_bool})

    # Print table
    print(f"\n{'─'*80}")
    print(f"{'Layer Range':<12} {'% layers':>8} {'navigate':>10} {'boolean':>10} "
          f"{'Δ_nav':>10} {'Δ_bool':>10} {'DD':>10}")
    print(f"{'─'*80}")
    for r in results:
        dd = r["drop_nav"] - r["drop_bool"]
        print(f"{r['condition']:<12} {r['pct']:>7.0f}% {r['nav']:>9.1%} {r['bool']:>9.1%} "
              f"{r['drop_nav']:>+9.1%} {r['drop_bool']:>+9.1%} {dd:>+9.1%}")

    return results


# ─── Experiment 2: Subspace projection ───────────────────────────────────────

def compute_pca_diff_axes(model, k_max=50):
    """Compute top-k directions where visual tokens have more variance than text tokens.

    Method: SVD-based, avoids explicit 8192×8192 covariance matrices.
    - Sample N visual and N text embeddings
    - Center each group
    - Compute cov_diff = cov(V) - cov(T) via SVD trick
    - Return top-k eigenvectors of cov_diff
    """
    print("\nComputing PCA-diff axes...", flush=True)
    embed = model.model.embed_tokens.weight.data.cpu().float()

    # Sample embeddings (use all visual, subsample text to match)
    vis = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]  # [8188, 8192]
    txt = embed[RESERVED_END:]  # [~49152, 8192]

    # Subsample text to same size as visual for balanced comparison
    n_vis = vis.shape[0]
    torch.manual_seed(42)
    idx = torch.randperm(txt.shape[0])[:n_vis]
    txt_sub = txt[idx]

    print(f"  Visual: {vis.shape}, Text subsample: {txt_sub.shape}")

    # Center
    vis_c = vis - vis.mean(0, keepdim=True)
    txt_c = txt_sub - txt_sub.mean(0, keepdim=True)

    # Covariance difference via: cov(V) - cov(T) = V_c^T V_c / n - T_c^T T_c / n
    # We want eigenvectors of this difference.
    # Direct approach: compute the difference matrix and do eigen decomposition.
    # But 8192×8192 is manageable (~256MB in float32).
    n = n_vis
    cov_vis = (vis_c.T @ vis_c) / n  # [8192, 8192]
    cov_txt = (txt_c.T @ txt_c) / n
    cov_diff = cov_vis - cov_txt

    print(f"  Covariance matrices computed ({cov_diff.shape})")
    print(f"  cov_diff trace: {cov_diff.trace().item():.4f}")

    # Eigendecomposition (symmetric matrix)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov_diff)
    # eigh returns ascending order; we want largest (most positive = visual > text variance)
    eigenvalues = eigenvalues.flip(0)
    eigenvectors = eigenvectors.flip(1)

    print(f"  Top-10 eigenvalues: {eigenvalues[:10].tolist()}")
    print(f"  Bottom-5 eigenvalues: {eigenvalues[-5:].tolist()}")

    # Take top k_max eigenvectors (directions where visual variance > text variance)
    axes = eigenvectors[:, :k_max].T  # [k_max, 8192]

    # Verify orthonormality
    ortho_check = (axes @ axes.T - torch.eye(k_max)).abs().max().item()
    print(f"  Orthonormality check (max deviation): {ortho_check:.8f}")

    # Also include the centroid axis as axis 0 for comparison
    centroid_axis = compute_centroid_axis(model)

    # Check overlap between centroid axis and PCA-diff axes
    overlaps = (axes @ centroid_axis).abs()
    print(f"  Centroid axis overlap with PCA-diff axes:")
    print(f"    max overlap: {overlaps.max().item():.4f} (axis {overlaps.argmax().item()})")
    print(f"    mean overlap: {overlaps.mean().item():.4f}")

    return axes, eigenvalues[:k_max]


def experiment2(model, tokenizer, best_layers, n_samples, k_max=50):
    print("\n" + "=" * 80)
    print(f"EXPERIMENT 2: Subspace Projection (layers={best_layers[0]}-{best_layers[-1]})")
    print("=" * 80)

    axes_all, eigenvalues = compute_pca_diff_axes(model, k_max)

    # Baseline (already have from exp1, but re-run for safety)
    print("\nRunning baseline...", flush=True)
    base = eval_both(model, tokenizer, n_samples, "baseline")

    # Also test centroid axis alone for comparison
    print("\nCentroid axis (k=1, original method)...", flush=True)
    centroid_axis = compute_centroid_axis(model)
    hooks = register_hooks(model, best_layers, make_single_axis_hook(centroid_axis))
    r_centroid = eval_both(model, tokenizer, n_samples, "centroid k=1")
    remove_hooks(hooks)

    results = [{"k": 0, "method": "baseline", **base, "drop_nav": 0, "drop_bool": 0}]
    results.append({
        "k": 1, "method": "centroid",
        **r_centroid,
        "drop_nav": r_centroid["nav"] - base["nav"],
        "drop_bool": r_centroid["bool"] - base["bool"],
    })

    # PCA-diff subspace for k = 1, 5, 10, 20, 50
    k_values = [1, 5, 10, 20, 50]
    for k in k_values:
        if k > k_max:
            break
        print(f"\nPCA-diff k={k}...", flush=True)
        axes_k = axes_all[:k]  # [k, 8192]
        hook_fn = make_subspace_hook(axes_k)
        hooks = register_hooks(model, best_layers, hook_fn)
        r = eval_both(model, tokenizer, n_samples, f"PCA-diff k={k}")
        remove_hooks(hooks)

        drop_nav = r["nav"] - base["nav"]
        drop_bool = r["bool"] - base["bool"]
        results.append({"k": k, "method": "pca_diff",
                        **r, "drop_nav": drop_nav, "drop_bool": drop_bool})

    # Print table
    print(f"\n{'─'*90}")
    print(f"{'Method':<20} {'k':>4} {'navigate':>10} {'boolean':>10} "
          f"{'Δ_nav':>10} {'Δ_bool':>10} {'DD':>10} {'dissoc?':>8}")
    print(f"{'─'*90}")
    for r in results:
        dd = r["drop_nav"] - r["drop_bool"]
        # Double dissociation: nav drops, bool doesn't (or improves)
        dissoc = "✓" if (r["drop_nav"] < -0.05 and r["drop_bool"] > -0.05) else ""
        print(f"{r['method']:<20} {r['k']:>4} {r['nav']:>9.1%} {r['bool']:>9.1%} "
              f"{r['drop_nav']:>+9.1%} {r['drop_bool']:>+9.1%} {dd:>+9.1%} {dissoc:>8}")

    return results


# ─── Experiment 3: Combined optimal ──────────────────────────────────────────

def experiment3(model, tokenizer, exp1_results, exp2_results, n_samples):
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: Combined Optimal")
    print("=" * 80)

    # Find best layer range from exp1 (most negative drop_nav with least drop_bool)
    exp1_nonbase = [r for r in exp1_results if r["condition"] != "baseline"]
    # Score = drop_nav - drop_bool (most negative = best dissociation)
    best_layer = min(exp1_nonbase, key=lambda r: r["drop_nav"] - r["drop_bool"])

    # Find best k from exp2 (best dissociation)
    exp2_nonbase = [r for r in exp2_results if r["k"] > 0]
    best_k_entry = min(exp2_nonbase, key=lambda r: r["drop_nav"] - r["drop_bool"])

    print(f"\nBest layer range: {best_layer['condition']} "
          f"(DD={best_layer['drop_nav']-best_layer['drop_bool']:+.1%})")
    print(f"Best subspace: {best_k_entry['method']} k={best_k_entry['k']} "
          f"(DD={best_k_entry['drop_nav']-best_k_entry['drop_bool']:+.1%})")

    # If they differ from what was tested, run the combination
    best_layers = best_layer["layers"]
    best_k = best_k_entry["k"]
    best_method = best_k_entry["method"]

    print(f"\nRunning combined: {best_layer['condition']} × {best_method} k={best_k}")

    base = eval_both(model, tokenizer, n_samples, "baseline")

    if best_method == "centroid":
        axis = compute_centroid_axis(model)
        hook_fn = make_single_axis_hook(axis)
    else:
        axes_all, _ = compute_pca_diff_axes(model, best_k)
        axes_k = axes_all[:best_k]
        hook_fn = make_subspace_hook(axes_k)

    hooks = register_hooks(model, best_layers, hook_fn)
    r = eval_both(model, tokenizer, n_samples, "combined")
    remove_hooks(hooks)

    drop_nav = r["nav"] - base["nav"]
    drop_bool = r["bool"] - base["bool"]
    dd = drop_nav - drop_bool

    print(f"\n{'─'*70}")
    print(f"Combined result: {best_layer['condition']} × k={best_k}")
    print(f"  navigate:  {r['nav']:.1%} (Δ={drop_nav:+.1%})")
    print(f"  boolean:   {r['bool']:.1%} (Δ={drop_bool:+.1%})")
    print(f"  DD score:  {dd:+.1%}")
    dissoc = drop_nav < -0.05 and drop_bool > -0.05
    print(f"  Double dissociation: {'YES ✓' if dissoc else 'NO ✗'}")

    return {
        "best_layers": best_layer["condition"],
        "best_k": best_k,
        "best_method": best_method,
        "nav": r["nav"], "bool": r["bool"],
        "drop_nav": drop_nav, "drop_bool": drop_bool, "dd": dd,
        "dissociation": dissoc,
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_samples", type=int, default=50)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("Loading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, "
          f"hidden: {model.config.hidden_size}")

    axis = compute_centroid_axis(model)
    print(f"Centroid axis computed.")

    # ── Experiment 1 ──
    exp1_results = experiment1(model, tokenizer, axis, args.n_samples)

    # Pick best layer range for experiment 2
    exp1_nonbase = [r for r in exp1_results if r["condition"] != "baseline"]
    best_layer_entry = min(exp1_nonbase, key=lambda r: r["drop_nav"] - r["drop_bool"])
    best_layers = best_layer_entry["layers"]
    print(f"\n→ Best layer range for Exp2: {best_layer_entry['condition']}")

    # ── Experiment 2 ──
    exp2_results = experiment2(model, tokenizer, best_layers, args.n_samples)

    # ── Experiment 3 ──
    exp3_result = experiment3(model, tokenizer, exp1_results, exp2_results, args.n_samples)

    # ── Final summary ──
    print("\n" + "=" * 80)
    print("FINAL RECOMMENDATION")
    print("=" * 80)
    if exp3_result["dissociation"]:
        print(f"\n✓ Double dissociation found!")
        print(f"  Config: {exp3_result['best_layers']} × {exp3_result['best_method']} k={exp3_result['best_k']}")
        print(f"  navigate: Δ={exp3_result['drop_nav']:+.1%}")
        print(f"  boolean:  Δ={exp3_result['drop_bool']:+.1%}")
        print(f"\n→ Recommend: run full n=250 with this config")
    else:
        print(f"\n✗ No double dissociation found in any configuration.")
        print(f"  Best DD score: {exp3_result['dd']:+.1%}")
        print(f"\n→ Interpretation: 30B has learned more distributed representations")
        print(f"  that don't depend on the text↔visual embedding axis.")
        print(f"  Use 30B as a 'same architecture, effect disappears' control.")

    # Save all results
    out_path = os.path.join(BASE_DIR, "results", "diagnostic_30b.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_data = {
        "n_samples": args.n_samples,
        "exp1_layer_scan": exp1_results,
        "exp2_subspace": exp2_results,
        "exp3_combined": exp3_result,
    }
    # Clean non-serializable items
    for r in save_data["exp1_layer_scan"]:
        r["layers"] = [int(x) for x in r.get("layers", [])]
    with open(out_path, "w") as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
