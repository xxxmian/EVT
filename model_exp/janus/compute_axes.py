#!/usr/bin/env python3
"""Compute per-layer text<->visual DiffMean axes for Janus-Pro-7B.

Mirrors emu3/compute_axes.py: feed synthetic sequences containing both text
tokens and image tokens (IDs 100017-100594), collect per-layer hidden states,
and compute DiffMean axis = normalize(text_centroid - visual_centroid) at
each of the 30 Llama layers.

Output: results/layer_axes.pt
"""
import os
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from transformers import LlamaForCausalLM, LlamaConfig, AutoTokenizer

JANUS_PATH = "./LLMs/Janus-Pro-7B"
OUTPUT_DIR = "./pilot/exp_janus/results"

IMAGE_TOKEN_START = 100017
IMAGE_TOKEN_END = 100595  # exclusive
TEXT_TOKEN_END = 100017
NUM_LAYERS = 30
N_SAMPLES = 50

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


def load_janus_language_model():
    with open(f"{JANUS_PATH}/config.json") as f:
        cfg = json.load(f)
    lm_config = LlamaConfig(**cfg["language_config"])
    state_dict = {}
    for shard in ["pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"]:
        sd = torch.load(f"{JANUS_PATH}/{shard}", map_location="cpu", weights_only=True)
        for k, v in sd.items():
            if k.startswith("language_model."):
                state_dict[k[len("language_model."):]] = v
        del sd
    model = LlamaForCausalLM(lm_config)
    model.load_state_dict(state_dict, strict=True)
    return model


def build_synthetic_input(tokenizer, prompt_text, n_vis=576):
    """Prefix text + block of random image-token ids + suffix text."""
    prefix_text = "You are a helpful assistant. USER: "
    suffix_text = f" {prompt_text} ASSISTANT:"
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=True)
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)

    rng = np.random.default_rng()
    vis_ids = rng.integers(IMAGE_TOKEN_START, IMAGE_TOKEN_END, size=n_vis).tolist()

    ids = prefix_ids + vis_ids + suffix_ids
    input_ids = torch.tensor([ids], dtype=torch.long)

    seq_len = len(ids)
    vis_mask = torch.zeros(seq_len, dtype=torch.bool)
    vis_mask[len(prefix_ids):len(prefix_ids) + n_vis] = True
    id_tensor = input_ids[0]
    text_mask = (id_tensor < TEXT_TOKEN_END) & (~vis_mask)
    return input_ids, text_mask, vis_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("Loading Janus language model...")
    tokenizer = AutoTokenizer.from_pretrained(JANUS_PATH)
    model = load_janus_language_model()
    model = model.to(dtype=torch.bfloat16, device="cuda:0")
    model.eval()
    device = next(model.parameters()).device
    print(f"  {model.config.num_hidden_layers} layers, vocab {model.config.vocab_size}")

    embed = model.model.embed_tokens.weight.data.float()
    txt_embed = embed[:TEXT_TOKEN_END]
    vis_embed = embed[IMAGE_TOKEN_START:IMAGE_TOKEN_END]
    old_axis = txt_embed.mean(0) - vis_embed.mean(0)
    old_axis = old_axis / old_axis.norm()

    layer_text_states = [[] for _ in range(NUM_LAYERS)]
    layer_vis_states = [[] for _ in range(NUM_LAYERS)]
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(idx):
        def hook(module, inp, output):
            h = output[0] if isinstance(output, tuple) else output
            layer_hidden[idx] = h.detach().float()
            return output
        return hook

    hooks = [model.model.layers[i].register_forward_hook(make_collector(i)) for i in range(NUM_LAYERS)]

    print(f"Collecting hidden states from {N_SAMPLES} synthetic sequences...")
    for sample_idx in tqdm(range(N_SAMPLES)):
        prompt = TEXT_PROMPTS[sample_idx % len(TEXT_PROMPTS)]
        input_ids, text_mask, vis_mask = build_synthetic_input(tokenizer, prompt)
        input_ids = input_ids.to(device)
        with torch.no_grad():
            model(input_ids)
        for i in range(NUM_LAYERS):
            h = layer_hidden[i][0]
            tm = text_mask.to(h.device)
            vm = vis_mask.to(h.device)
            if tm.any():
                layer_text_states[i].append(h[tm].mean(0).cpu())
            if vm.any():
                layer_vis_states[i].append(h[vm].mean(0).cpu())

    for h in hooks:
        h.remove()

    axes = []
    diagnostics = {"n_samples": N_SAMPLES, "layers": {}}
    print(f"\n{'Layer':>6} {'separation':>12} {'cos(new,emb)':>14} {'proj_ratio':>12}")
    print("-" * 50)
    for i in range(NUM_LAYERS):
        txt_mean = torch.stack(layer_text_states[i]).mean(0)
        vis_mean = torch.stack(layer_vis_states[i]).mean(0)
        diff = txt_mean - vis_mean
        sep = diff.norm().item()
        axis = diff / diff.norm()
        axes.append(axis)
        cos_old = torch.nn.functional.cosine_similarity(
            axis.unsqueeze(0), old_axis.cpu().unsqueeze(0)
        ).item()
        all_h = torch.stack(layer_text_states[i])
        proj_ratio = (all_h @ axis).abs().mean().item() / all_h.norm(dim=-1).mean().item()
        print(f"{i:>6} {sep:>12.4f} {cos_old:>14.4f} {proj_ratio:>12.6f}")
        diagnostics["layers"][i] = {
            "separation": sep, "cosine_with_embedding_axis": cos_old,
            "projection_ratio": proj_ratio,
        }

    axes_tensor = torch.stack(axes)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "layer_axes.pt")
    torch.save({
        "axes": axes_tensor,
        "old_embedding_axis": old_axis.cpu(),
        "diagnostics": diagnostics,
    }, save_path)
    print(f"\nSaved {NUM_LAYERS} per-layer axes to {save_path}")
    with open(os.path.join(OUTPUT_DIR, "axes_diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)


if __name__ == "__main__":
    main()
