#!/usr/bin/env python3
"""
Compute per-layer text↔visual DiffMean axes for Liquid_V1_7B.

Liquid is Gemma-7B + 8192 appended VQGAN visual tokens. Multimodal format uses
<boi> (id 7) and <eoi> (id 8) to bracket a 16x16=256 visual-token block.

Strategy: build ~50 synthetic sequences <bos> PROMPT <boi> [256 random vis ids]
<eoi> SUFFIX. Collect per-layer hidden states, compute per-layer DiffMean:
    axis_i = normalize(text_mean_i - vis_mean_i)  for i in 0..27
Save results/layer_axes.pt.
"""

import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"
OUTPUT_DIR = "./pilot/liquid/results"

VISUAL_TOKEN_START = 256000
VISUAL_TOKEN_END = 264192
BOI_ID = 7
EOI_ID = 8

NUM_LAYERS = 28
N_SAMPLES = 50
IMG_HW = 16  # 16x16 = 256 visual tokens per sample (standard Liquid image grid)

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


def build_synthetic_input(tokenizer, prompt_text, rng):
    """Return input_ids, text_mask, vis_mask (all length L)."""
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
    # Mark content text positions (prefix and suffix, excluding <bos><boi><eoi>)
    start_prefix = 1
    end_prefix = 1 + len(prefix_ids)
    text_mask[start_prefix:end_prefix] = True
    start_vis = end_prefix + 1           # after <boi>
    end_vis = start_vis + n_vis
    vis_mask[start_vis:end_vis] = True
    start_suffix = end_vis + 1           # after <eoi>
    end_suffix = start_suffix + len(suffix_ids)
    text_mask[start_suffix:end_suffix] = True

    return input_ids, text_mask, vis_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("=" * 60)
    print("Liquid_V1_7B: per-layer text↔visual DiffMean axes")
    print("=" * 60)

    print("\nLoading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    device = next(model.parameters()).device
    assert model.config.num_hidden_layers == NUM_LAYERS
    hidden_dim = model.config.hidden_size
    print(f"  Layers: {NUM_LAYERS}, hidden_dim: {hidden_dim}")

    # Reference: v1 embedding-level axis
    embed = model.model.embed_tokens.weight.data.float()
    txt_embed = embed[:VISUAL_TOKEN_START]
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    old_axis = (txt_embed.mean(0) - vis_embed.mean(0))
    old_axis = old_axis / old_axis.norm()
    old_axis_cpu = old_axis.cpu()

    print(f"\nCollecting hidden states from {N_SAMPLES} synthetic sequences "
          f"({IMG_HW}x{IMG_HW}={IMG_HW*IMG_HW} visual tokens each)...")

    layer_text_states = [[] for _ in range(NUM_LAYERS)]
    layer_vis_states = [[] for _ in range(NUM_LAYERS)]
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(i):
        def hook(module, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            layer_hidden[i] = h.detach().float()
            return out
        return hook

    hooks = [model.model.layers[i].register_forward_hook(make_collector(i))
             for i in range(NUM_LAYERS)]

    rng = np.random.default_rng(42)
    for s in tqdm(range(N_SAMPLES), desc="  forward"):
        prompt = TEXT_PROMPTS[s % len(TEXT_PROMPTS)]
        input_ids, text_mask, vis_mask = build_synthetic_input(tokenizer, prompt, rng)
        input_ids = input_ids.to(device)
        with torch.no_grad():
            model(input_ids)
        for i in range(NUM_LAYERS):
            h = layer_hidden[i][0]  # [seq, dim]
            tm = text_mask.to(h.device)
            vm = vis_mask.to(h.device)
            if tm.any():
                layer_text_states[i].append(h[tm].mean(0).cpu())
            if vm.any():
                layer_vis_states[i].append(h[vm].mean(0).cpu())

    for h in hooks:
        h.remove()

    print("\nPer-layer axes:")
    print(f"{'Layer':>6} {'sep':>10} {'txt_norm':>10} {'vis_norm':>10} "
          f"{'cos_embed':>10} {'proj/h':>10}")
    print("-" * 60)

    axes = []
    diagnostics = {"n_samples": N_SAMPLES, "img_size": f"{IMG_HW}x{IMG_HW}", "layers": {}}
    for i in range(NUM_LAYERS):
        tm = torch.stack(layer_text_states[i]).mean(0)
        vm = torch.stack(layer_vis_states[i]).mean(0)
        diff = tm - vm
        sep = diff.norm().item()
        axis = diff / diff.norm()
        axes.append(axis)
        cos_old = torch.nn.functional.cosine_similarity(
            axis.unsqueeze(0), old_axis_cpu.unsqueeze(0)).item()
        all_h = torch.stack(layer_text_states[i])
        proj_mag = (all_h @ axis).abs().mean().item()
        h_norm = all_h.norm(dim=-1).mean().item()
        proj_ratio = proj_mag / h_norm if h_norm > 0 else 0
        print(f"{i:>6} {sep:>10.4f} {tm.norm().item():>10.4f} "
              f"{vm.norm().item():>10.4f} {cos_old:>10.4f} {proj_ratio:>10.6f}")
        diagnostics["layers"][i] = {
            "separation": sep,
            "txt_centroid_norm": tm.norm().item(),
            "vis_centroid_norm": vm.norm().item(),
            "cosine_with_embedding_axis": cos_old,
            "projection_ratio": proj_ratio,
        }

    expected_random = 1.0 / (hidden_dim ** 0.5)
    print(f"\n  Expected random proj/h: {expected_random:.6f}")

    axes_tensor = torch.stack(axes)  # [28, 3072]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "layer_axes.pt")
    torch.save({
        "axes": axes_tensor,
        "old_embedding_axis": old_axis_cpu,
        "diagnostics": diagnostics,
    }, save_path)
    print(f"\nSaved to {save_path}")

    with open(os.path.join(OUTPUT_DIR, "axes_diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)
    print("Done.")


if __name__ == "__main__":
    main()
