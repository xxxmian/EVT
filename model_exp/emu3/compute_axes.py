#!/usr/bin/env python3
"""
Compute per-layer text↔visual DiffMean axes from synthetic multimodal inputs.

Strategy: Construct input sequences containing both text tokens and visual tokens
in the format Emu3 was trained on. Run forward passes and collect hidden states
at each layer. Compute DiffMean (text_centroid - visual_centroid) per layer.

Even with synthetic (random) visual token IDs, the model's learned representations
at visual-token positions vs text-token positions will differ systematically,
because the model was trained to process them differently.

Output: results/layer_axes.pt  (dict with 'axes', 'diagnostics')
"""

import os
import json
import torch
import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ─── Config ──────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/Emu3-Chat"
OUTPUT_DIR = "./pilot/emu3/results"

TEXT_TOKEN_END = 151643
VISUAL_TOKEN_START = 151854
VISUAL_TOKEN_END = 184622

NUM_LAYERS = 32
N_SAMPLES = 50         # number of synthetic multimodal sequences
IMG_H, IMG_W = 4, 4    # visual token grid size (small, just need positions)
CODEBOOK_SIZE = 32768   # visual codebook size

# Text prompts to wrap around the images (diverse to get varied text representations)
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


def build_synthetic_input(tokenizer, prompt_text, img_h, img_w):
    """Build a synthetic multimodal input_ids sequence in Emu3 format.

    Format: <bos> You are a helpful assistant. USER: <boi>{H}*{W}<img>{vis_tokens}<eol>...<eof><eoi>{text}. ASSISTANT:

    Returns:
        input_ids: [1, seq_len] tensor
        text_mask: [seq_len] bool tensor (True for text token positions)
        vis_mask:  [seq_len] bool tensor (True for visual token positions)
    """
    # Get special token IDs
    bos_id = tokenizer.convert_tokens_to_ids(tokenizer.bos_token)
    boi_id = tokenizer.convert_tokens_to_ids(tokenizer.boi_token)
    eoi_id = tokenizer.convert_tokens_to_ids(tokenizer.eoi_token)
    img_id = tokenizer.convert_tokens_to_ids(tokenizer.img_token)
    eol_id = tokenizer.convert_tokens_to_ids(tokenizer.eol_token)
    eof_id = tokenizer.convert_tokens_to_ids(tokenizer.eof_token)

    # Build the prefix: <bos> + "You are a helpful assistant. USER: "
    prefix_text = "You are a helpful assistant. USER: "
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)

    # Build the size prefix string: "{H}*{W}"
    size_str = f"{img_h}*{img_w}"
    size_ids = tokenizer.encode(size_str, add_special_tokens=False)

    # Build visual token grid: img_h rows of img_w visual tokens, separated by eol
    rng = np.random.default_rng()
    vis_rows = []
    for r in range(img_h):
        row_vis_ids = rng.integers(VISUAL_TOKEN_START, VISUAL_TOKEN_END, size=img_w).tolist()
        vis_rows.append(row_vis_ids)

    # Build suffix: "{text}. ASSISTANT:"
    suffix_text = f"{prompt_text}. ASSISTANT:"
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)

    # Assemble full sequence
    ids = [bos_id] + prefix_ids + [boi_id] + size_ids + [img_id]

    # Track which positions are visual tokens
    vis_positions = set()
    for r in range(img_h):
        for vid in vis_rows[r]:
            vis_positions.add(len(ids))
            ids.append(vid)
        ids.append(eol_id)

    ids += [eof_id, eoi_id]
    ids += suffix_ids

    input_ids = torch.tensor([ids], dtype=torch.long)

    # Build masks
    id_tensor = input_ids[0]
    vis_mask = torch.zeros(len(ids), dtype=torch.bool)
    for pos in vis_positions:
        vis_mask[pos] = True

    # Text mask: tokens in [0, TEXT_TOKEN_END) that are not special
    text_mask = (id_tensor < TEXT_TOKEN_END) & (~vis_mask)
    # Exclude very short tokens or special positions (bos etc)
    # Keep only the actual text content tokens (prefix + suffix)

    return input_ids, text_mask, vis_mask


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("=" * 60)
    print("Computing per-layer text↔visual DiffMean axes")
    print("=" * 60)

    # Load model
    print("\nLoading Emu3-Chat model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    device = next(model.parameters()).device

    # Also compute the old embedding-based axis for comparison
    embed = model.model.embed_tokens.weight.data.float()
    txt_embed = embed[:TEXT_TOKEN_END]
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    old_axis = txt_embed.mean(0) - vis_embed.mean(0)
    old_axis = old_axis / old_axis.norm()
    print(f"  Old axis (embedding centroid diff) norm check: {old_axis.norm().item():.4f}")

    # Collect hidden states
    print(f"\nCollecting hidden states from {N_SAMPLES} synthetic multimodal sequences...")
    print(f"  Image grid: {IMG_H}×{IMG_W} = {IMG_H * IMG_W} visual tokens per sample")

    # Storage: per-layer lists of text and visual hidden state vectors
    layer_text_states = [[] for _ in range(NUM_LAYERS)]
    layer_vis_states = [[] for _ in range(NUM_LAYERS)]

    # Hook infrastructure
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(layer_idx):
        def hook(module, input, output):
            layer_hidden[layer_idx] = output[0].detach().float()
            return output  # don't modify
        return hook

    hooks = []
    for i in range(NUM_LAYERS):
        h = model.model.layers[i].register_forward_hook(make_collector(i))
        hooks.append(h)

    for sample_idx in tqdm(range(N_SAMPLES), desc="  Forward passes"):
        prompt = TEXT_PROMPTS[sample_idx % len(TEXT_PROMPTS)]
        input_ids, text_mask, vis_mask = build_synthetic_input(
            tokenizer, prompt, IMG_H, IMG_W
        )
        input_ids = input_ids.to(device)

        with torch.no_grad():
            model(input_ids)

        # Collect per-layer means for this sample
        for i in range(NUM_LAYERS):
            h = layer_hidden[i][0]  # [seq, 4096]
            text_mask_dev = text_mask.to(h.device)
            vis_mask_dev = vis_mask.to(h.device)

            if text_mask_dev.any():
                layer_text_states[i].append(h[text_mask_dev].mean(0).cpu())
            if vis_mask_dev.any():
                layer_vis_states[i].append(h[vis_mask_dev].mean(0).cpu())

    # Remove hooks
    for h in hooks:
        h.remove()

    # Compute per-layer axes
    print("\nComputing per-layer DiffMean axes...")
    axes = []
    diagnostics = {
        "n_samples": N_SAMPLES,
        "img_size": f"{IMG_H}x{IMG_W}",
        "layers": {},
    }

    print(f"\n{'Layer':>6} {'separation':>12} {'txt_norm':>10} {'vis_norm':>10} "
          f"{'cos(new,old)':>14} {'proj/h_ratio':>14}")
    print("-" * 72)

    for i in range(NUM_LAYERS):
        txt_mean = torch.stack(layer_text_states[i]).mean(0)  # [4096]
        vis_mean = torch.stack(layer_vis_states[i]).mean(0)   # [4096]

        diff = txt_mean - vis_mean
        separation = diff.norm().item()
        axis = diff / diff.norm()
        axes.append(axis)

        # Diagnostics
        txt_norm = txt_mean.norm().item()
        vis_norm = vis_mean.norm().item()

        # Compare with old embedding axis
        cos_with_old = torch.nn.functional.cosine_similarity(
            axis.unsqueeze(0), old_axis.cpu().unsqueeze(0)
        ).item()

        # Estimate projection ratio: how much of hidden states lie along this axis
        # Use the collected text states as representative hidden states
        all_h = torch.stack(layer_text_states[i])  # [N, 4096]
        proj_mag = (all_h @ axis).abs().mean().item()
        h_norm = all_h.norm(dim=-1).mean().item()
        proj_ratio = proj_mag / h_norm if h_norm > 0 else 0

        print(f"{i:>6} {separation:>12.4f} {txt_norm:>10.4f} {vis_norm:>10.4f} "
              f"{cos_with_old:>14.4f} {proj_ratio:>14.6f}")

        diagnostics["layers"][i] = {
            "separation": separation,
            "txt_centroid_norm": txt_norm,
            "vis_centroid_norm": vis_norm,
            "cosine_with_embedding_axis": cos_with_old,
            "projection_ratio": proj_ratio,
        }

    expected_random = 1.0 / (4096 ** 0.5)
    print(f"\n  Expected proj/h_ratio for random direction: {expected_random:.6f}")

    # Stack axes into tensor
    axes_tensor = torch.stack(axes)  # [32, 4096]

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "layer_axes.pt")
    torch.save({
        "axes": axes_tensor,
        "old_embedding_axis": old_axis.cpu(),
        "diagnostics": diagnostics,
    }, save_path)
    print(f"\nSaved {NUM_LAYERS} per-layer axes to {save_path}")

    # Also save diagnostics as JSON
    diag_path = os.path.join(OUTPUT_DIR, "axes_diagnostics.json")
    with open(diag_path, "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"Saved diagnostics to {diag_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
