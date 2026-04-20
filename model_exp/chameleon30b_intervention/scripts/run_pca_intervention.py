#!/usr/bin/env python3
"""
PCA Subspace Intervention for Chameleon-30B
============================================
Instead of removing a single text↔visual axis, remove the top-k directions
from the covariance difference between text and visual token embeddings.

This captures the multi-dimensional subspace that distinguishes text from
visual representations, rather than just the centroid difference.

Method:
  1. Compute covariance matrices for text and visual token embeddings
  2. Compute Σ_text - Σ_visual (difference matrix)
  3. Eigendecompose → top-k eigenvectors (directions where text has MORE variance than visual)
  4. Intervention: project out these k directions from hidden states at target layers

Sweep: k ∈ {1, 5, 10, 20, 50}
Tasks: navigate + boolean_expressions (quick pilot)

Usage:
    python run_pca_intervention.py --gpu 0,1 --n_samples 50
    python run_pca_intervention.py --gpu 0,1 --n_samples 250 --ks 1,5,10,20,50
"""

import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384
MAX_NEW_TOKENS = 10
TARGET_LAYERS = list(range(0, 8))  # L0-L7

TASKS = ["navigate", "boolean_expressions"]

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}

SKIP_INDICES = {
    "boolean_expressions": {0, 1, 2},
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


def compute_pca_subspace(model, max_k=50):
    """Compute top-k directions from Σ_text - Σ_visual eigendecomposition.

    Returns:
        eigenvectors: (hidden_dim, max_k) tensor — columns are the top-k directions
        eigenvalues: (max_k,) tensor — corresponding eigenvalues
        centroid_axis: (hidden_dim,) tensor — the original centroid difference axis
    """
    embed = model.model.embed_tokens.weight.data.cpu().float()
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]   # (8188, 8192)
    txt_embed = embed[RESERVED_END:]                          # (~49152, 8192)

    # Centroid difference (original axis)
    vis_centroid = vis_embed.mean(dim=0)
    txt_centroid = txt_embed.mean(dim=0)
    centroid_axis = txt_centroid - vis_centroid
    centroid_axis = centroid_axis / centroid_axis.norm()

    # Covariance matrices (centered)
    vis_centered = vis_embed - vis_centroid
    txt_centered = txt_embed - txt_centroid

    # Σ_text - Σ_visual
    # For memory efficiency, compute directly: X^T X / n
    n_vis = vis_centered.shape[0]
    n_txt = txt_centered.shape[0]

    print(f"  Computing covariance matrices...")
    print(f"    Visual tokens: {n_vis}, Text tokens: {n_txt}")

    # Use float64 for numerical stability in eigendecomposition
    cov_txt = (txt_centered.T @ txt_centered).double() / n_txt
    cov_vis = (vis_centered.T @ vis_centered).double() / n_vis
    cov_diff = cov_txt - cov_vis

    print(f"  Eigendecomposing {cov_diff.shape} matrix...")
    # eigh returns eigenvalues in ascending order
    eigenvalues, eigenvectors = torch.linalg.eigh(cov_diff)

    # Take top-k (largest eigenvalues = directions where text has most excess variance)
    # Reverse to descending order
    eigenvalues = eigenvalues.flip(0)[:max_k].float()
    eigenvectors = eigenvectors.flip(1)[:, :max_k].float()

    # Report
    print(f"  Top eigenvalues: {eigenvalues[:10].tolist()}")
    print(f"  Eigenvalue sum (top-{max_k}): {eigenvalues.sum().item():.4f}")
    print(f"  Total variance explained by top-{max_k}: "
          f"{eigenvalues.sum().item() / eigenvalues.abs().sum().item():.1%}")

    # Check overlap with centroid axis
    overlaps = (centroid_axis.unsqueeze(0) @ eigenvectors).squeeze(0)
    print(f"  Centroid axis overlap with top-5 PCA dirs: {overlaps[:5].tolist()}")
    print(f"  Centroid axis total energy in top-{max_k}: "
          f"{(overlaps**2).sum().item():.4f}")

    return eigenvectors, eigenvalues, centroid_axis


def make_subspace_hook_fn(basis_cpu):
    """Create a hook that projects out a k-dimensional subspace.

    basis_cpu: (hidden_dim, k) — orthonormal columns defining the subspace.
    h_modified = h - basis @ basis^T @ h  (remove subspace component)
    """
    _cache = {}

    def remove_subspace(module, input, output):
        h = output[0]  # (batch, seq, hidden_dim)
        device = h.device
        if device not in _cache:
            _cache[device] = basis_cpu.to(device).to(h.dtype)
        B = _cache[device]  # (hidden_dim, k)
        # Project: h @ B gives (batch, seq, k) coefficients
        # Then B @ coefficients^T gives the subspace component
        coeffs = h @ B          # (batch, seq, k)
        h_sub = coeffs @ B.T    # (batch, seq, hidden_dim)
        h_modified = h - h_sub
        return (h_modified,) + output[1:]

    return remove_subspace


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
        match = re.search(r'\b(yes|no)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    else:
        match = re.search(r'\b(true|false)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    match = re.search(r'\b(true|false|yes|no)\b', text_lower)
    if match:
        return {"yes": "Yes", "no": "No", "true": "True", "false": "False"}[match.group(1)]
    return "no_match"


def eval_task(model, tokenizer, task_name, n_samples):
    examples = load_task_data(task_name, n_samples)
    device = next(model.parameters()).device
    correct = 0
    no_match = 0
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if pred.lower() == ex["target"].lower():
            correct += 1
        if pred == "no_match":
            no_match += 1
    return correct / len(examples), no_match / len(examples), len(examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--ks", type=str, default="1,5,10,20,50",
                        help="Comma-separated k values to sweep")
    parser.add_argument("--layers", type=str, default="0-8",
                        help="Layer range, e.g., '0-8' or '0-12'")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    ks = [int(x) for x in args.ks.split(",")]
    start, end = map(int, args.layers.split("-"))
    target_layers = list(range(start, end))
    max_k = max(ks)

    print("=" * 70)
    print(f"PCA Subspace Intervention (Chameleon-30B)")
    print(f"Layers: L{start}-L{end-1}, k ∈ {ks}, n={args.n_samples}")
    print("=" * 70)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    # Compute PCA subspace
    print("\nComputing PCA subspace from embeddings...")
    eigenvectors, eigenvalues, centroid_axis = compute_pca_subspace(model, max_k)

    # Baseline (no hooks)
    print(f"\n{'='*70}")
    print(f"k=0 (baseline)")
    results = []
    nav_acc, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", args.n_samples)
    bool_acc, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", args.n_samples)
    print(f"  navigate:  {nav_acc:.1%} ({int(nav_acc*nav_n)}/{nav_n}), no_match={nav_nm:.1%}")
    print(f"  boolean:   {bool_acc:.1%} ({int(bool_acc*bool_n)}/{bool_n}), no_match={bool_nm:.1%}")
    results.append({"k": 0, "navigate": nav_acc, "boolean": bool_acc,
                     "nav_nomatch": nav_nm, "bool_nomatch": bool_nm})

    # Sweep k values
    for k in ks:
        print(f"\n{'='*70}")
        print(f"k={k}, layers L{start}-L{end-1}")

        # Extract top-k basis vectors (already orthonormal from eigh)
        basis = eigenvectors[:, :k]  # (hidden_dim, k)

        # Register hooks
        hooks = []
        hook_fn = make_subspace_hook_fn(basis)
        for idx in target_layers:
            h = model.model.layers[idx].register_forward_hook(hook_fn)
            hooks.append(h)

        nav_acc, nav_nm, nav_n = eval_task(model, tokenizer, "navigate", args.n_samples)
        bool_acc, bool_nm, bool_n = eval_task(model, tokenizer, "boolean_expressions", args.n_samples)

        for h in hooks:
            h.remove()

        print(f"  navigate:  {nav_acc:.1%} ({int(nav_acc*nav_n)}/{nav_n}), no_match={nav_nm:.1%}")
        print(f"  boolean:   {bool_acc:.1%} ({int(bool_acc*bool_n)}/{bool_n}), no_match={bool_nm:.1%}")
        results.append({"k": k, "navigate": nav_acc, "boolean": bool_acc,
                         "nav_nomatch": nav_nm, "bool_nomatch": bool_nm})

    # Summary table
    print(f"\n{'='*70}")
    print(f"PCA SUBSPACE SWEEP SUMMARY (L{start}-L{end-1}, n={args.n_samples})")
    print(f"{'='*70}")
    print(f"{'k':>6} {'navigate':>10} {'boolean':>10} {'Δ_nav':>10} {'Δ_bool':>10} "
          f"{'DD':>10} {'nav_nm':>8} {'bool_nm':>9}")
    print("-" * 75)
    base_nav = results[0]["navigate"]
    base_bool = results[0]["boolean"]
    for r in results:
        d_nav = r["navigate"] - base_nav
        d_bool = r["boolean"] - base_bool
        dd = d_nav - d_bool
        print(f"{r['k']:>6} {r['navigate']:>9.1%} {r['boolean']:>9.1%} "
              f"{d_nav:>+9.1%} {d_bool:>+9.1%} {dd:>+9.1%} "
              f"{r['nav_nomatch']:>7.1%} {r['bool_nomatch']:>8.1%}")

    # Save
    out_path = os.path.join(BASE_DIR, "results",
                            f"pca_sweep_L{start}-{end-1}_k{'-'.join(map(str,ks))}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "method": "pca_subspace",
            "layers": target_layers,
            "n_samples": args.n_samples,
            "eigenvalues_top50": eigenvalues.tolist(),
            "results": results,
        }, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
