#!/usr/bin/env python3
"""Compute per-layer text↔visual DiffMean axes for a Qwen3-VL dense model.

For each layer of the language model, we:
  1. feed image+text chat inputs through the full vision→projection→LM pipeline
  2. hook the layer output
  3. split token positions by whether input_ids == image_token_id (visual) or not (text)
  4. accumulate per-sample centroids and, finally, take (text_centroid − visual_centroid)

Usage:
    python compute_diffmean_axes.py --model 2B --gpu 0
    python compute_diffmean_axes.py --model 32B --gpu 0,1,2,3
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, IMAGE_TOKEN_ID, get_text_layers, load_model_and_processor  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
N_SAMPLES = 48

TEXT_PROMPTS = [
    "Describe the image in detail.",
    "What objects do you see in this picture?",
    "Is there a person in this image?",
    "What color is the main object?",
    "Where was this photo taken?",
    "What is happening in this scene?",
    "How many items are visible?",
    "What is in the background of this image?",
    "Describe the spatial layout of the objects.",
    "Is this an indoor or outdoor scene?",
    "What time of day does this appear to be?",
    "Identify any text visible in the image.",
    "What is the dominant color?",
    "Describe the texture of the main object.",
    "Are there any animals in this image?",
    "What geometric shapes can you identify?",
    "Describe the lighting in this image.",
    "What is in the foreground vs background?",
    "Does this image contain any food items?",
    "What season does this image suggest?",
    "Are there any vehicles in this image?",
    "What patterns do you notice?",
    "What is the overall mood of this scene?",
    "Describe any shadows visible.",
]


def make_synthetic_image(rng: np.random.Generator, size: int = 384) -> Image.Image:
    """Return a random RGB PIL image — diverse pixel content ensures varied vision tokens."""
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=N_SAMPLES)
    parser.add_argument("--img_size", type=int, default=384)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    hf_id = MODELS[args.model]["hf_id"]
    out_dir = os.path.join(BASE_DIR, "results", args.model, "diffmean")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 70)
    print(f"DiffMean axes for {hf_id}")
    print(f"  n_samples = {args.n_samples}")
    print("=" * 70)

    print("\nLoading model + processor…")
    model, processor = load_model_and_processor(args.model)
    device = next(model.parameters()).device

    layers = get_text_layers(model)
    num_layers = len(layers)
    print(f"  text LM layers = {num_layers}")

    layer_hidden = [None] * num_layers

    def make_hook(idx):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            layer_hidden[idx] = h.detach().float().cpu()
            return out
        return _hook

    hooks = [layers[i].register_forward_hook(make_hook(i)) for i in range(num_layers)]

    rng = np.random.default_rng(0)
    layer_txt_sums = [torch.zeros(model.config.text_config.hidden_size) for _ in range(num_layers)]
    layer_vis_sums = [torch.zeros(model.config.text_config.hidden_size) for _ in range(num_layers)]
    layer_txt_counts = [0] * num_layers
    layer_vis_counts = [0] * num_layers

    for s_idx in tqdm(range(args.n_samples), desc="forward"):
        image = make_synthetic_image(rng, args.img_size)
        prompt = TEXT_PROMPTS[s_idx % len(TEXT_PROMPTS)]
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text": prompt},
            ],
        }]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        input_ids = inputs["input_ids"][0]
        vis_mask_1d = (input_ids == IMAGE_TOKEN_ID).cpu()
        txt_mask_1d = ~vis_mask_1d
        # drop bos-ish / trivial positions — none in Qwen; keep both masks as-is

        with torch.no_grad():
            model(**inputs)

        for li in range(num_layers):
            h = layer_hidden[li][0]  # [seq, hidden]
            if vis_mask_1d.any():
                v = h[vis_mask_1d]
                layer_vis_sums[li] += v.sum(0)
                layer_vis_counts[li] += v.shape[0]
            if txt_mask_1d.any():
                t = h[txt_mask_1d]
                layer_txt_sums[li] += t.sum(0)
                layer_txt_counts[li] += t.shape[0]
            layer_hidden[li] = None

    for h in hooks:
        h.remove()

    print("\nLayer   sep   txt_norm  vis_norm  n_txt  n_vis")
    axes = []
    diagnostics = {"n_samples": args.n_samples, "num_layers": num_layers, "layers": {}}
    for li in range(num_layers):
        txt_mean = layer_txt_sums[li] / max(1, layer_txt_counts[li])
        vis_mean = layer_vis_sums[li] / max(1, layer_vis_counts[li])
        diff = txt_mean - vis_mean
        sep = diff.norm().item()
        axis = diff / (diff.norm() + 1e-8)
        axes.append(axis)
        diagnostics["layers"][str(li)] = {
            "separation": sep,
            "txt_centroid_norm": txt_mean.norm().item(),
            "vis_centroid_norm": vis_mean.norm().item(),
            "n_txt_tokens": layer_txt_counts[li],
            "n_vis_tokens": layer_vis_counts[li],
        }
        if li < 4 or li % 8 == 0 or li == num_layers - 1:
            print(f"{li:>5} {sep:>7.3f} {txt_mean.norm():>9.3f} {vis_mean.norm():>9.3f} "
                  f"{layer_txt_counts[li]:>6} {layer_vis_counts[li]:>6}")

    axes_tensor = torch.stack(axes)
    save_path = os.path.join(out_dir, "layer_axes.pt")
    torch.save({"axes": axes_tensor, "diagnostics": diagnostics}, save_path)
    with open(os.path.join(out_dir, "axes_diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(f"\nSaved axes → {save_path}  (shape={tuple(axes_tensor.shape)})")


if __name__ == "__main__":
    main()
