#!/usr/bin/env python3
"""
Compute per-layer DiffMean axes for BAGEL using Emu3's method.

Key difference from bagel_compute_axis.py:
- Text and visual centroids are extracted from the **same multimodal context**
  (shared past_key_values), not from separate unrelated forward passes.
- For each synthetic sample, we:
    1. Forward the text prompt through decoder layers (hooks capture text hidden states)
    2. Forward the ViT image tokens through decoder layers with text in KV cache
       (hooks capture vit hidden states, and these see the text via self-attention)
- This mirrors Emu3's single-forward synthetic multimodal approach as closely as
  BAGEL's cache_update inference API allows.

Axis formula (matches Emu3 convention):
    axis = normalize(text_centroid - visual_centroid)

Usage:
    python bagel_compute_diffmean_axis.py \\
        --model_path /path/to/BAGEL-7B-MoT \\
        --output_path bagel_diffmean_axis.pt \\
        --n_samples 50 \\
        --layers 0,1,...,27
"""

import os
import sys
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

BAGEL_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bagel_repo")
sys.path.insert(0, BAGEL_REPO)

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
if "default" not in ROPE_INIT_FUNCTIONS:
    def _rope_init_default(config, device=None, **kwargs):
        base = config.rope_theta
        dim = config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        if device is not None:
            inv_freq = inv_freq.to(device)
        return inv_freq, 1.0
    ROPE_INIT_FUNCTIONS["default"] = _rope_init_default


# Text prompts for multimodal context (same style as Emu3 — diverse visual-grounded queries)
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--output_path", type=str, default="bagel_diffmean_axis.pt")
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument(
        "--layers", type=str,
        default=",".join(str(i) for i in range(28)),
        help="Comma-separated layer indices (default: all 28 layers)",
    )
    return p.parse_args()


def make_reference_image(idx):
    """Different random noise image per sample for diversity."""
    rng = np.random.default_rng(seed=1000 + idx)
    arr = rng.integers(0, 256, (280, 280, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def load_bagel_model(model_path):
    from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from modeling.bagel import (
        BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
        SiglipVisionConfig, SiglipVisionModel,
    )
    from modeling.qwen2 import Qwen2Tokenizer

    print("  Loading configs ...")
    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"
    llm_config.freeze_und = False
    if not hasattr(llm_config, "pad_token_id") or llm_config.pad_token_id is None:
        llm_config.pad_token_id = llm_config.eos_token_id

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers -= 1

    from types import SimpleNamespace
    vae_config = SimpleNamespace(z_channels=16, downsample=8)

    config = BagelConfig(
        visual_gen=False, visual_und=True,
        llm_config=llm_config, vit_config=vit_config, vae_config=vae_config,
        vit_max_num_patch_per_side=70, connector_act="gelu_pytorch_tanh",
        latent_patch_size=2, max_latent_size=64,
    )

    print("  Initializing model skeleton ...")
    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    print("  Loading tokenizer ...")
    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
    vit_transform = ImageTransform(980, 224, 14)

    print("  Loading weights & dispatching to GPU ...")
    device_map = infer_auto_device_map(
        model,
        max_memory={i: "80GiB" for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    same_device_modules = ["language_model.model.embed_tokens", "connector", "vit_pos_embed"]
    first_device = device_map.get(same_device_modules[0], "cuda:0")
    for k in same_device_modules:
        device_map[k] = first_device

    model = load_checkpoint_and_dispatch(
        model, checkpoint=os.path.join(model_path, "ema.safetensors"),
        device_map=device_map, offload_buffers=True, offload_folder="offload",
        dtype=torch.bfloat16, force_hooks=True,
    ).eval()

    print(f"  Model loaded: {type(model).__name__}")
    return model, tokenizer, new_token_ids, vit_transform


def run_multimodal_forward_collect(
    model, tokenizer, new_token_ids, vit_transform, prompt, image, target_layers
):
    """
    Single multimodal session:
      Step 1: text prompt forward (hooks capture TEXT hidden states)
      Step 2: ViT image forward with text in KV cache (hooks capture VIT hidden states)

    Both steps share the same past_key_values, so the vit hidden states are
    computed with access to text via self-attention — a shared context.

    Returns:
        text_states: dict {layer_idx: tensor [n_text_tokens, hidden_dim]}
        vit_states:  dict {layer_idx: tensor [n_vit_tokens,  hidden_dim]}
    """
    # Collectors — each hook writes into the appropriate dict depending on phase
    text_states = {}
    vit_states = {}
    phase = ["text"]  # mutable container so hooks can read it

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            h_cpu = h.detach().float().cpu()
            if phase[0] == "text":
                text_states[layer_idx] = h_cpu
            else:  # "vit"
                vit_states[layer_idx] = h_cpu
        return hook_fn

    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx < len(layers):
            hooks.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

    try:
        from modeling.bagel.qwen2_navit import NaiveCache
        from data.data_utils import pil_img2rgb
        num_layers = model.config.llm_config.num_hidden_layers

        past_key_values = NaiveCache(num_layers)
        kv_lens = [0]
        ropes = [0]

        # ── Step 1: Text forward (captures TEXT hidden states) ────────────────
        phase[0] = "text"
        gen_input_text, kv_lens, ropes = model.prepare_prompts(
            curr_kvlens=kv_lens, curr_rope=ropes,
            prompts=[prompt], tokenizer=tokenizer, new_token_ids=new_token_ids,
        )
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = model.forward_cache_update_text(past_key_values, **gen_input_text)

        # ── Step 2: ViT forward with text in KV cache (captures VIT hidden states) ─
        phase[0] = "vit"
        image_for_vit = vit_transform.resize_transform(pil_img2rgb(image))
        gen_input_vit, kv_lens, ropes = model.prepare_vit_images(
            curr_kvlens=kv_lens, curr_rope=ropes,
            images=[image_for_vit], transforms=vit_transform,
            new_token_ids=new_token_ids,
        )

        # Count vit tokens (excluding boundary markers)
        total_vit_seqlen = gen_input_vit["packed_seqlens"].sum().item()
        n_boundary = gen_input_vit["packed_text_ids"].shape[0]
        n_vit = total_vit_seqlen - n_boundary

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = model.forward_cache_update_vit(past_key_values, **gen_input_vit)

    finally:
        for h in hooks:
            h.remove()

    # Trim vit_states to only the actual vit tokens (skip start/end markers at 0, -1)
    for layer_idx in vit_states:
        h = vit_states[layer_idx]  # [total_vit_seqlen, hidden_dim]
        if h.shape[0] >= n_vit + 2:
            vit_states[layer_idx] = h[1 : 1 + n_vit]

    return text_states, vit_states


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]
    n_samples = min(args.n_samples, len(TEXT_PROMPTS))

    print(f"Model path:    {args.model_path}")
    print(f"Output path:   {args.output_path}")
    print(f"N samples:     {n_samples}")
    print(f"Target layers: {target_layers}")
    print()

    print("Loading BAGEL model ...")
    model, tokenizer, new_token_ids, vit_transform = load_bagel_model(args.model_path)
    print()

    # Accumulate per-layer centroids across samples
    text_accum = {layer: [] for layer in target_layers}
    vit_accum = {layer: [] for layer in target_layers}

    print(f"Collecting hidden states from {n_samples} multimodal samples ...")
    for i in tqdm(range(n_samples), desc="  samples"):
        prompt = TEXT_PROMPTS[i % len(TEXT_PROMPTS)]
        image = make_reference_image(i)

        with torch.no_grad():
            text_hs, vit_hs = run_multimodal_forward_collect(
                model, tokenizer, new_token_ids, vit_transform, prompt, image, target_layers
            )

        # Per-sample mean for each layer (so each sample weights equally regardless of length)
        for layer_idx in target_layers:
            if layer_idx in text_hs:
                text_accum[layer_idx].append(text_hs[layer_idx].mean(dim=0))
            if layer_idx in vit_hs and vit_hs[layer_idx].shape[0] > 0:
                vit_accum[layer_idx].append(vit_hs[layer_idx].mean(dim=0))

    # Compute per-layer DiffMean axes
    print("\nComputing per-layer DiffMean axes ...")
    axes = {}
    text_centroids = {}
    visual_centroids = {}
    cosine_sims = {}
    raw_norms = {}
    proj_ratios = {}

    print(f"\n  {'Layer':>5}  {'Separation':>11}  {'Cos(T,V)':>10}  {'proj/h':>10}")
    print(f"  {'-' * 44}")

    for layer_idx in sorted(target_layers):
        if not text_accum[layer_idx] or not vit_accum[layer_idx]:
            print(f"  [WARN] Layer {layer_idx} has no data, skipping.")
            continue

        t_all = torch.stack(text_accum[layer_idx])  # [n_samples, hidden_dim]
        v_all = torch.stack(vit_accum[layer_idx])

        t_centroid = t_all.mean(dim=0)
        v_centroid = v_all.mean(dim=0)

        diff = t_centroid - v_centroid  # Emu3 convention: text - visual
        sep = diff.norm().item()
        axis = diff / diff.norm() if diff.norm() > 0 else diff

        cos = torch.nn.functional.cosine_similarity(
            t_centroid.unsqueeze(0), v_centroid.unsqueeze(0)
        ).item()

        # Projection ratio: how much of a typical hidden state lies along this axis
        proj_mag = (t_all @ axis).abs().mean().item()
        h_norm = t_all.norm(dim=-1).mean().item()
        proj_ratio = proj_mag / h_norm if h_norm > 0 else 0.0

        axes[layer_idx] = axis
        text_centroids[layer_idx] = t_centroid
        visual_centroids[layer_idx] = v_centroid
        cosine_sims[layer_idx] = cos
        raw_norms[layer_idx] = sep
        proj_ratios[layer_idx] = proj_ratio

        print(f"  {layer_idx:>5}  {sep:>11.4f}  {cos:>10.4f}  {proj_ratio:>10.6f}")

    # Save
    print(f"\nSaving to {args.output_path} ...")
    torch.save({
        "axes": axes,
        "text_centroids": text_centroids,
        "visual_centroids": visual_centroids,
        "cosine_similarities": cosine_sims,
        "raw_norms": raw_norms,
        "projection_ratios": proj_ratios,
        "model_path": args.model_path,
        "n_samples": n_samples,
        "method": "diffmean (text-visual from shared multimodal context)",
    }, args.output_path)

    # Cross-layer axis stability
    print(f"\n  {'Layer':>5}  {'Cos(adj)':>10}")
    print(f"  {'-' * 20}")
    sorted_layers = sorted(axes.keys())
    for i, layer_idx in enumerate(sorted_layers):
        if i == 0:
            print(f"  {layer_idx:>5}  {'---':>10}")
            continue
        prev = sorted_layers[i - 1]
        adj_cos = torch.nn.functional.cosine_similarity(
            axes[layer_idx].unsqueeze(0), axes[prev].unsqueeze(0)
        ).item()
        print(f"  {layer_idx:>5}  {adj_cos:>+10.4f}")

    print(f"\nSaved to {args.output_path}")


if __name__ == "__main__":
    main()
