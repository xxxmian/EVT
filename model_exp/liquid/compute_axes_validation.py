#!/usr/bin/env python3
"""
Validation of per-layer DiffMean stability for Liquid_V1_7B.

Question: is 50 samples enough? If the DiffMean direction is noisy, the claim that
"per-layer DiffMean and embedding axis are nearly orthogonal at L27" could be spurious.

Test 1 — split-half: collect 100 samples, split into two independent halves of 50,
compute DiffMean on each half, report per-layer cos(axis_A, axis_B).

Test 2 — 100-sample vs 50-sample agreement: use original 50-sample axes (already
saved) vs the new 100-sample axes and report cosine similarity per layer.

Test 3 — does the cos(DiffMean, embedding_axis) pattern hold with N=100?
"""

import os, json, argparse, torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"
OUT = "./pilot/liquid/results/axes_validation.json"
OLD_AXES = "./pilot/liquid/results/layer_axes.pt"

VISUAL_TOKEN_START = 256000
VISUAL_TOKEN_END = 264192
BOI_ID = 7
EOI_ID = 8
NUM_LAYERS = 28
N_SAMPLES = 100
IMG_HW = 16

TEXT_PROMPTS = [
    "Describe the image in detail.", "What objects do you see in this picture?",
    "Is there a person in this image?", "What color is the main object?",
    "Where was this photo taken?", "What is happening in this scene?",
    "How many items are visible?", "What is the background of this image?",
    "Describe the spatial layout of objects.", "What emotions does this image convey?",
    "Is this an indoor or outdoor scene?", "What time of day does this appear to be?",
    "Identify any text visible in the image.", "What is the dominant color in this image?",
    "Describe the texture of the main object.", "Are there any animals in this image?",
    "What geometric shapes can you identify?", "Describe the lighting in this image.",
    "What is in the foreground vs background?", "Does this image contain any food items?",
    "What season does this image suggest?", "Are there any vehicles in this image?",
    "Describe the relationship between objects.", "What patterns do you notice?",
    "Is there any motion captured in this image?", "What is the overall mood of this scene?",
    "Describe any shadows visible.", "What materials are the objects made of?",
    "Is this a natural or artificial scene?", "What would happen next in this scene?",
    "Describe the perspective of this image.", "Are there any reflections visible?",
    "What is the focal point of this image?", "Describe the composition of this image.",
    "What cultural elements do you see?", "Is this image symmetric or asymmetric?",
    "What sounds might you hear in this scene?", "Describe any movement or action.",
    "What is unusual about this image?", "How would you categorize this image?",
    "What is the scale of the objects shown?", "Describe the edges and boundaries.",
    "What is the most prominent feature?", "Are there any repetitive elements?",
    "Describe the depth of this image.", "What tools or instruments are visible?",
    "Is there any water in this image?", "What architectural elements are present?",
    "Describe any clothing or fabric visible.", "What natural elements do you see?",
]


def build_synthetic_input(tokenizer, prompt_text, rng):
    bos_id = tokenizer.bos_token_id
    prefix_ids = tokenizer.encode("User: " + prompt_text + " ", add_special_tokens=False)
    suffix_ids = tokenizer.encode(" Assistant:", add_special_tokens=False)
    n_vis = IMG_HW * IMG_HW
    vis_ids = rng.integers(VISUAL_TOKEN_START, VISUAL_TOKEN_END, size=n_vis).tolist()
    ids = [bos_id] + prefix_ids + [BOI_ID] + vis_ids + [EOI_ID] + suffix_ids
    input_ids = torch.tensor([ids], dtype=torch.long)
    L = len(ids)
    text_mask = torch.zeros(L, dtype=torch.bool)
    vis_mask = torch.zeros(L, dtype=torch.bool)
    start_prefix = 1
    end_prefix = 1 + len(prefix_ids)
    text_mask[start_prefix:end_prefix] = True
    start_vis = end_prefix + 1
    end_vis = start_vis + n_vis
    vis_mask[start_vis:end_vis] = True
    start_suffix = end_vis + 1
    end_suffix = start_suffix + len(suffix_ids)
    text_mask[start_suffix:end_suffix] = True
    return input_ids, text_mask, vis_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()
    device = next(model.parameters()).device

    # Old 50-sample axes
    old = torch.load(OLD_AXES, map_location="cpu", weights_only=True)
    old_axes = old["axes"]  # [28, 3072]
    embedding_axis = old["old_embedding_axis"]  # [3072]

    # Store per-sample per-layer (text_mean, vis_mean)
    per_sample_text = [[] for _ in range(NUM_LAYERS)]
    per_sample_vis = [[] for _ in range(NUM_LAYERS)]
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(i):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            layer_hidden[i] = h.detach().float()
            return out
        return hook

    hooks = [model.model.layers[i].register_forward_hook(make_collector(i))
             for i in range(NUM_LAYERS)]

    rng = np.random.default_rng(42)  # same seed as original
    for s in tqdm(range(N_SAMPLES), desc="forward"):
        prompt = TEXT_PROMPTS[s % len(TEXT_PROMPTS)]
        input_ids, text_mask, vis_mask = build_synthetic_input(tokenizer, prompt, rng)
        input_ids = input_ids.to(device)
        with torch.no_grad():
            model(input_ids)
        for i in range(NUM_LAYERS):
            h = layer_hidden[i][0]
            tm = text_mask.to(h.device)
            vm = vis_mask.to(h.device)
            per_sample_text[i].append(h[tm].mean(0).cpu())
            per_sample_vis[i].append(h[vm].mean(0).cpu())

    for h in hooks:
        h.remove()

    # Stack into tensors: [N_SAMPLES, 3072] per layer
    txt_all = [torch.stack(per_sample_text[i]) for i in range(NUM_LAYERS)]
    vis_all = [torch.stack(per_sample_vis[i]) for i in range(NUM_LAYERS)]

    def compute_axis(txt_stack, vis_stack, layer_idx, sample_idx):
        t = txt_stack[layer_idx][sample_idx].mean(0)
        v = vis_stack[layer_idx][sample_idx].mean(0)
        d = t - v
        return d / d.norm()

    # Test 1: split-half (first 50 vs last 50)
    half_a = torch.arange(0, 50)
    half_b = torch.arange(50, 100)
    full = torch.arange(100)

    print("\nPer-layer stability:")
    print(f"{'L':>3} {'cos(A,B)':>10} {'cos(full100,old50)':>20} "
          f"{'cos(full100,embed)':>20} {'cos(old50,embed)':>18}")
    print("-" * 78)
    results = []
    for i in range(NUM_LAYERS):
        axis_a = compute_axis(txt_all, vis_all, i, half_a)
        axis_b = compute_axis(txt_all, vis_all, i, half_b)
        axis_full = compute_axis(txt_all, vis_all, i, full)
        axis_old = old_axes[i]
        cos_ab = torch.nn.functional.cosine_similarity(
            axis_a.unsqueeze(0), axis_b.unsqueeze(0)).item()
        cos_full_old = torch.nn.functional.cosine_similarity(
            axis_full.unsqueeze(0), axis_old.unsqueeze(0)).item()
        cos_full_embed = torch.nn.functional.cosine_similarity(
            axis_full.unsqueeze(0), embedding_axis.unsqueeze(0)).item()
        cos_old_embed = torch.nn.functional.cosine_similarity(
            axis_old.unsqueeze(0), embedding_axis.unsqueeze(0)).item()
        print(f"{i:>3} {cos_ab:>10.4f} {cos_full_old:>20.4f} "
              f"{cos_full_embed:>20.4f} {cos_old_embed:>18.4f}")
        results.append({
            "layer": i,
            "split_half_cos": cos_ab,
            "full100_vs_old50_cos": cos_full_old,
            "full100_vs_embedding_axis_cos": cos_full_embed,
            "old50_vs_embedding_axis_cos": cos_old_embed,
        })

    with open(OUT, "w") as f:
        json.dump({"n_samples_total": N_SAMPLES, "per_layer": results}, f, indent=2)
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
