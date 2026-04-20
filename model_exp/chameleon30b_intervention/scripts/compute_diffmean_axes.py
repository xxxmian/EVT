#!/usr/bin/env python3
"""
Compute per-layer text↔visual DiffMean axes for Chameleon-30B.

Strategy: Construct input sequences containing both text and visual tokens.
Chameleon uses a unified vocabulary where visual tokens are in [4, 8192).
Run forward passes and collect hidden states at text vs visual positions.
Compute DiffMean (text_centroid - visual_centroid) per layer.

Output: results/diffmean/layer_axes.pt

Usage:
    CUDA_VISIBLE_DEVICES=4,5 python compute_diffmean_axes.py
"""

import os
import json
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "diffmean")

VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384    # text tokens start at 16384

NUM_LAYERS = 48
N_SAMPLES = 50
IMG_TOKENS = 16  # number of visual tokens per sample

# Diverse text prompts
TEXT_PROMPTS = [
    "Describe the image in detail.",
    "What objects do you see in this picture?",
    "Is there a person in this image?",
    "What color is the main object?",
    "Where was this photo taken?",
    "What is happening in this scene?",
    "How many items are visible?",
    "What is the background of this image?",
    "Describe the spatial layout of objects.",
    "What emotions does this image convey?",
    "Is this an indoor or outdoor scene?",
    "What time of day does this appear to be?",
    "Identify any text visible in the image.",
    "What is the dominant color in this image?",
    "Describe the texture of the main object.",
    "Are there any animals in this image?",
    "What geometric shapes can you identify?",
    "Describe the lighting in this image.",
    "What is in the foreground vs background?",
    "Does this image contain any food items?",
    "What season does this image suggest?",
    "Are there any vehicles in this image?",
    "Describe the relationship between objects.",
    "What patterns do you notice?",
    "Is there any motion captured in this image?",
    "What is the overall mood of this scene?",
    "Describe any shadows visible.",
    "What materials are the objects made of?",
    "Is this a natural or artificial scene?",
    "What would happen next in this scene?",
    "Describe the perspective of this image.",
    "Are there any reflections visible?",
    "What is the focal point of this image?",
    "Describe the composition of this image.",
    "What cultural elements do you see?",
    "Is this image symmetric or asymmetric?",
    "What sounds might you hear in this scene?",
    "Describe any movement or action.",
    "What is unusual about this image?",
    "How would you categorize this image?",
    "What is the scale of the objects shown?",
    "Describe the edges and boundaries.",
    "What is the most prominent feature?",
    "Are there any repetitive elements?",
    "Describe the depth of this image.",
    "What tools or instruments are visible?",
    "Is there any water in this image?",
    "What architectural elements are present?",
    "Describe any clothing or fabric visible.",
    "What natural elements do you see?",
]


def build_synthetic_input(tokenizer, prompt_text, n_vis_tokens):
    """Build a synthetic input with both text and visual tokens.

    Chameleon can process visual tokens directly in the input sequence.
    We interleave: [text_prefix] [visual_tokens] [text_suffix]

    Returns:
        input_ids: [1, seq_len] tensor
        text_mask: [seq_len] bool (True for text token positions)
        vis_mask:  [seq_len] bool (True for visual token positions)
    """
    # Tokenize the text prompt
    text_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    # Split text roughly in half for prefix/suffix
    mid = len(text_ids) // 2
    prefix_ids = text_ids[:mid]
    suffix_ids = text_ids[mid:]

    # Generate random visual tokens
    rng = np.random.default_rng()
    vis_ids = rng.integers(VISUAL_TOKEN_START, VISUAL_TOKEN_END, size=n_vis_tokens).tolist()

    # Assemble: [BOS] prefix visual_tokens suffix
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1
    all_ids = [bos_id] + prefix_ids + vis_ids + suffix_ids

    # Build masks
    vis_start = 1 + len(prefix_ids)
    vis_end = vis_start + n_vis_tokens

    vis_mask = torch.zeros(len(all_ids), dtype=torch.bool)
    vis_mask[vis_start:vis_end] = True

    text_mask = torch.zeros(len(all_ids), dtype=torch.bool)
    # Mark prefix and suffix as text (exclude BOS)
    text_mask[1:vis_start] = True
    text_mask[vis_end:] = True

    input_ids = torch.tensor([all_ids], dtype=torch.long)
    return input_ids, text_mask, vis_mask


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0,1")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("=" * 60)
    print("Computing per-layer DiffMean axes for Chameleon-30B")
    print(f"  N_SAMPLES = {N_SAMPLES}")
    print(f"  IMG_TOKENS = {IMG_TOKENS}")
    print(f"  NUM_LAYERS = {NUM_LAYERS}")
    print("=" * 60)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    device = next(model.parameters()).device

    # Also compute old embedding-based axis for comparison
    embed = model.model.embed_tokens.weight.data.cpu().float()
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt_embed = embed[RESERVED_END:]
    old_axis = txt_embed.mean(0) - vis_embed.mean(0)
    old_axis = old_axis / old_axis.norm()

    # Collect hidden states
    print(f"\nCollecting hidden states from {N_SAMPLES} synthetic sequences...")

    layer_text_states = [[] for _ in range(NUM_LAYERS)]
    layer_vis_states = [[] for _ in range(NUM_LAYERS)]
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(layer_idx):
        def hook(module, input, output):
            layer_hidden[layer_idx] = output[0].detach().cpu().float()
            return output
        return hook

    hooks = []
    for i in range(NUM_LAYERS):
        h = model.model.layers[i].register_forward_hook(make_collector(i))
        hooks.append(h)

    for sample_idx in tqdm(range(N_SAMPLES), desc="  Forward passes"):
        prompt = TEXT_PROMPTS[sample_idx % len(TEXT_PROMPTS)]
        input_ids, text_mask, vis_mask = build_synthetic_input(
            tokenizer, prompt, IMG_TOKENS)
        input_ids = input_ids.to(device)

        with torch.no_grad():
            model(input_ids)

        for i in range(NUM_LAYERS):
            h = layer_hidden[i][0]  # [seq_len, hidden_dim]
            if text_mask.any():
                layer_text_states[i].append(h[text_mask].mean(0))
            if vis_mask.any():
                layer_vis_states[i].append(h[vis_mask].mean(0))

    for h in hooks:
        h.remove()

    # Compute per-layer axes
    print("\nComputing per-layer DiffMean axes...")
    axes = []
    diagnostics = {"n_samples": N_SAMPLES, "img_tokens": IMG_TOKENS, "layers": {}}

    print(f"\n{'Layer':>6} {'separation':>12} {'txt_norm':>10} {'vis_norm':>10} "
          f"{'cos(new,old)':>14} {'proj/h_ratio':>14}")
    print("-" * 72)

    for i in range(NUM_LAYERS):
        txt_mean = torch.stack(layer_text_states[i]).mean(0)
        vis_mean = torch.stack(layer_vis_states[i]).mean(0)

        diff = txt_mean - vis_mean
        separation = diff.norm().item()
        axis = diff / diff.norm()
        axes.append(axis)

        txt_norm = txt_mean.norm().item()
        vis_norm = vis_mean.norm().item()

        cos_with_old = torch.nn.functional.cosine_similarity(
            axis.unsqueeze(0), old_axis.unsqueeze(0)).item()

        # Projection ratio
        all_h = torch.stack(layer_text_states[i])
        proj_mag = (all_h @ axis).abs().mean().item()
        h_norm = all_h.norm(dim=-1).mean().item()
        proj_ratio = proj_mag / h_norm if h_norm > 0 else 0

        print(f"{i:>6} {separation:>12.4f} {txt_norm:>10.4f} {vis_norm:>10.4f} "
              f"{cos_with_old:>14.4f} {proj_ratio:>14.6f}")

        diagnostics["layers"][str(i)] = {
            "separation": separation,
            "txt_centroid_norm": txt_norm,
            "vis_centroid_norm": vis_norm,
            "cosine_with_embedding_axis": cos_with_old,
            "projection_ratio": proj_ratio,
        }

    expected_random = 1.0 / (8192 ** 0.5)
    print(f"\n  Expected proj/h_ratio for random direction: {expected_random:.6f}")

    # Save
    axes_tensor = torch.stack(axes)  # [48, 8192]
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    save_path = os.path.join(OUTPUT_DIR, "layer_axes.pt")
    torch.save({
        "axes": axes_tensor,
        "old_embedding_axis": old_axis,
        "diagnostics": diagnostics,
    }, save_path)
    print(f"\nSaved {NUM_LAYERS} per-layer axes to {save_path}")

    diag_path = os.path.join(OUTPUT_DIR, "axes_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"Saved diagnostics to {diag_path}")


if __name__ == "__main__":
    main()
