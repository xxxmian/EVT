#!/usr/bin/env python3
"""
Axis Comparison: Embedding-Centroid vs Per-Layer DiffMean
==========================================================
Robustness check: run the same hub-layer intervention (L24-31) with two
independently-constructed axes and verify the spatial-selective effect is
not an artefact of how the axis is built.

  centroid  — the existing embedding-centroid axis (txt_centroid - vis_centroid
               from the embedding weight matrix, single vector for all layers)
  difmean   — per-layer DiffMean axis: for each hub layer L, collect hidden
               states of a sample of text tokens and visual tokens, compute
               mean(h_txt_L) - mean(h_vis_L), normalise.  Each layer gets its
               own axis vector.

Both conditions use the same layer set (L24-31, the "final" hub range).

Usage:
  python run_axis_comparison.py --axis centroid --gpu 0
  python run_axis_comparison.py --axis difmean  --gpu 1
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH  = "./LLMs/chameleon-7b"
DATA_DIR    = "./BIG-Bench-Hard/bbh"
OUTPUT_DIR  = "./pilot/hiddenstate_intervene/axis_comparison/results"

TASKS = {
    "spatial":  ["navigate", "geometric_shapes"],
    "grayzone": ["tracking_shuffled_objects_three_objects"],
    "control":  ["boolean_expressions", "multistep_arithmetic_two"],
}
ALL_TASKS  = [t for g in ["spatial", "grayzone", "control"] for t in TASKS[g]]
TASK_GROUP = {t: g for g, ts in TASKS.items() for t in ts}

MAX_EXAMPLES    = 250
MAX_NEW_TOKENS  = 128
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END   = 8192
RESERVED_END       = 16384

HUB_LAYERS = list(range(0, 8))     # "early" range — where the spatial-selective effect peaks
DIFMEAN_SAMPLES = 512               # tokens per class for DiffMean axes
DIFMEAN_SEED    = 0
DIFMEAN_BATCH   = 64                # forward-pass batch size during collection

COT_PROMPT_TEMPLATE = "Q: {question}\nLet's think step by step.\nA:"


# ─── Axis construction ────────────────────────────────────────────────────────

def compute_centroid_axis(model):
    """Single embedding-centroid axis (identical to main experiment)."""
    embed = model.model.embed_tokens.weight.data.float()
    vis_centroid = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END].mean(dim=0)
    txt_centroid = embed[RESERVED_END:].mean(dim=0)
    axis = txt_centroid - vis_centroid
    return (axis / axis.norm()).cpu()


def _collect_layer_acts(model, token_ids_np, target_layers, device):
    """Run token_ids (1-token sequences) through the model; return per-layer means."""
    storage = {l: [] for l in target_layers}

    def make_hook(layer_idx):
        def hook(module, input, output):
            h = output[0].float()          # [batch, seq_len, hidden]
            storage[layer_idx].append(h[:, 0].detach().cpu())
        return hook

    hooks = [model.model.layers[l].register_forward_hook(make_hook(l))
             for l in target_layers]

    ids = torch.tensor(token_ids_np, dtype=torch.long, device=device)
    for start in range(0, len(ids), DIFMEAN_BATCH):
        batch = ids[start:start + DIFMEAN_BATCH].unsqueeze(1)  # [B, 1]
        with torch.no_grad():
            model(batch)

    for h in hooks:
        h.remove()

    return {l: torch.cat(storage[l], dim=0) for l in target_layers}   # [N, D]


def compute_difmean_axes(model):
    """
    Per-layer DiffMean axes for HUB_LAYERS.
    Returns dict: layer_idx -> unit CPU tensor of shape [hidden_dim].
    """
    rng    = np.random.RandomState(DIFMEAN_SEED)
    n_vis  = VISUAL_TOKEN_END - VISUAL_TOKEN_START
    n_txt  = model.config.vocab_size - RESERVED_END
    n_samp = min(DIFMEAN_SAMPLES, n_vis, n_txt)

    vis_ids = rng.choice(n_vis,  n_samp, replace=False) + VISUAL_TOKEN_START
    txt_ids = rng.choice(n_txt,  n_samp, replace=False) + RESERVED_END

    device = next(model.parameters()).device
    print(f"  Collecting DiffMean activations ({n_samp} visual + {n_samp} text tokens)…")
    vis_acts = _collect_layer_acts(model, vis_ids, HUB_LAYERS, device)
    txt_acts = _collect_layer_acts(model, txt_ids, HUB_LAYERS, device)

    axes = {}
    for l in HUB_LAYERS:
        diff = txt_acts[l].mean(dim=0) - vis_acts[l].mean(dim=0)
        axes[l] = (diff / diff.norm()).cpu()
        cos = torch.nn.functional.cosine_similarity(
            axes[l].unsqueeze(0),
            compute_centroid_axis.__wrapped__ if hasattr(compute_centroid_axis, '__wrapped__')
            else None,
            dim=1
        ) if False else None   # cosine vs centroid printed in analyze.py
    return axes


# ─── Hook helpers ─────────────────────────────────────────────────────────────

def make_hook_centroid(axis_cpu):
    """Remove a single (shared) axis component at every hooked layer."""
    def hook(module, input, output):
        h  = output[0]
        ax = axis_cpu.to(h.device)
        proj   = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod  = (h.float() - proj * ax).to(h.dtype)
        return (h_mod,) + output[1:]
    return hook


def make_hook_difmean(layer_axes_cpu):
    """Factory: returns a hook for layer l that removes the per-layer axis."""
    def make_one(layer_idx):
        ax_cpu = layer_axes_cpu[layer_idx]
        def hook(module, input, output):
            h  = output[0]
            ax = ax_cpu.to(h.device)
            proj  = (h.float() * ax).sum(dim=-1, keepdim=True)
            h_mod = (h.float() - proj * ax).to(h.dtype)
            return (h_mod,) + output[1:]
        return hook
    return make_one


# ─── Inference helpers ────────────────────────────────────────────────────────

def load_task_data(task_name):
    with open(os.path.join(DATA_DIR, f"{task_name}.json")) as f:
        return json.load(f)["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    text = text.strip()
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            return answer.strip().rstrip(".")
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1].rstrip(".") if lines else text


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt  = target.strip().lower().rstrip(".")
    if pred == tgt or tgt in pred or pred.endswith(tgt):
        return True
    if task_name == "boolean_expressions":
        for val in ["true", "false"]:
            if val in pred and val == tgt:
                return True
    if task_name == "navigate":
        for val in ["yes", "no"]:
            if val in pred and val == tgt:
                return True
    return False


def run_task(model, tokenizer, task_name, device):
    examples = load_task_data(task_name)
    correct, results = 0, []
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt   = COT_PROMPT_TEMPLATE.format(question=ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            outputs = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen_text  = tokenizer.decode(outputs[0, input_ids.shape[1]:], skip_special_tokens=True)
        predicted = extract_answer(gen_text, task_name)
        is_correct = check_answer(predicted, ex["target"], task_name)
        if is_correct:
            correct += 1
        results.append({
            "input": ex["input"][:200], "target": ex["target"],
            "predicted": predicted, "correct": is_correct,
            "gen_text": gen_text[:500],
        })
    return correct / len(examples), results


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", required=True, choices=["centroid", "difmean"],
                        help="Which axis construction to use")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    out_dir = os.path.join(OUTPUT_DIR, args.axis)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Axis Comparison: axis={args.axis}  layers=L{HUB_LAYERS[0]}–L{HUB_LAYERS[-1]}")
    print("=" * 60)

    print("\nLoading model…")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device

    # ── Build axis(es) and register hooks ────────────────────────────────────
    print("\nBuilding axis…")
    hooks = []
    axis_info = {}

    if args.axis == "centroid":
        axis = compute_centroid_axis(model)
        print(f"  Centroid axis norm = {axis.norm().item():.6f}")
        hook_fn = make_hook_centroid(axis)
        for l in HUB_LAYERS:
            hooks.append(model.model.layers[l].register_forward_hook(hook_fn))
        axis_info["type"]       = "centroid"
        axis_info["hub_layers"] = HUB_LAYERS

    else:  # difmean
        layer_axes = compute_difmean_axes(model)
        make_one   = make_hook_difmean(layer_axes)
        centroid_axis = compute_centroid_axis(model)
        for l in HUB_LAYERS:
            hooks.append(model.model.layers[l].register_forward_hook(make_one(l)))
            cos = float(torch.dot(layer_axes[l], centroid_axis).item())
            print(f"  Layer {l}: DiffMean axis norm={layer_axes[l].norm().item():.4f}  "
                  f"cos(centroid)={cos:.4f}")
        axis_info["type"]             = "difmean"
        axis_info["hub_layers"]       = HUB_LAYERS
        axis_info["difmean_n_samples"] = DIFMEAN_SAMPLES
        axis_info["cosine_vs_centroid"] = {
            str(l): float(torch.dot(layer_axes[l], centroid_axis).item())
            for l in HUB_LAYERS
        }

    # ── Run all tasks ─────────────────────────────────────────────────────────
    print("\nRunning inference…")
    summary = {"axis": args.axis, "hub_layers": HUB_LAYERS, "tasks": {}, **axis_info}

    for task_name in ALL_TASKS:
        group = TASK_GROUP[task_name]
        print(f"\n--- {task_name} ({group}) ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")
        summary["tasks"][task_name] = {
            "group": group, "accuracy": accuracy,
            "n_examples": len(results), "n_correct": n_correct,
        }
        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    for h in hooks:
        h.remove()

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("Results:")
    for t, info in summary["tasks"].items():
        print(f"  {t:45s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
