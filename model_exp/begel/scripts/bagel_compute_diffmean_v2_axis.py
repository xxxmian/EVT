#!/usr/bin/env python3
"""
Compute DiffMean axes for BAGEL — TRUE single-forward Emu3 style.

Key difference from bagel_compute_diffmean_axis.py:
- Builds an interleaved [prefix_text, vit_tokens, suffix_text] sequence
  and processes it in a SINGLE forward pass through the language model
  (NOT two separate forward_cache_update_text + forward_cache_update_vit calls).
- Both text and visual hidden states are collected from the SAME forward,
  so text centroids include suffix text that has attended to vit tokens.

This matches Emu3's compute_axes.py methodology exactly.

Usage:
    python bagel_compute_diffmean_v2_axis.py \\
        --model_path /path/to/BAGEL-7B-MoT \\
        --output_path bagel_diffmean_v2_axis.pt \\
        --n_samples 50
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


# Multimodal prompts: prefix + suffix, with image inserted between
PROMPTS = [
    ("Look at the following image:", "Describe what you see in detail."),
    ("Here is an image:", "What objects appear in this picture?"),
    ("Examine this picture:", "Is there a person in the image?"),
    ("Consider this image:", "What is the dominant color?"),
    ("Observe the image:", "Where might this photo have been taken?"),
    ("Study this picture:", "What is happening in this scene?"),
    ("View this image:", "How many distinct items are visible?"),
    ("Look at this:", "Describe the background."),
    ("Here's a photo:", "Describe the spatial arrangement of objects."),
    ("Image attached:", "What emotions does this image evoke?"),
    ("Take a look:", "Is this an indoor or outdoor scene?"),
    ("Picture below:", "What time of day does this appear to be?"),
    ("This image shows:", "Identify any visible text."),
    ("Observe carefully:", "What is the primary color present?"),
    ("Image to analyze:", "Describe the textures you observe."),
    ("Here is a snapshot:", "Are there animals in this image?"),
    ("Visual input:", "What geometric shapes do you notice?"),
    ("Photo provided:", "Describe the lighting conditions."),
    ("Image given:", "What is in the foreground versus background?"),
    ("Look here:", "Does this image contain food items?"),
    ("Picture displayed:", "What season does this image suggest?"),
    ("Image shown:", "Are there vehicles in this image?"),
    ("Photo here:", "Describe the relationship between objects."),
    ("This picture:", "What patterns do you notice?"),
    ("Examine:", "Is there motion captured in this image?"),
    ("View this:", "What is the overall mood?"),
    ("Image presented:", "Describe any visible shadows."),
    ("Picture seen:", "What materials make up the objects?"),
    ("Here is a scene:", "Is this natural or artificial?"),
    ("Look at this image:", "What might happen next in this scene?"),
    ("Here's a visual:", "Describe the perspective."),
    ("Photo to view:", "Are there reflections visible?"),
    ("Image displayed:", "What is the focal point?"),
    ("This visual:", "Describe the composition."),
    ("Picture given:", "What cultural elements appear?"),
    ("Snapshot below:", "Is the image symmetric?"),
    ("Look closely:", "What sounds might accompany this scene?"),
    ("Image input:", "Describe any movement or action."),
    ("Picture here:", "What is unusual about this image?"),
    ("Visual shown:", "How would you categorize this image?"),
    ("This image:", "What is the scale of the objects shown?"),
    ("Take this image:", "Describe the edges and boundaries."),
    ("Photo input:", "What is the most prominent feature?"),
    ("Look at the picture:", "Are there repetitive elements?"),
    ("Image provided:", "Describe the depth of the scene."),
    ("View the image:", "What tools or instruments are visible?"),
    ("Picture attached:", "Is there water in this image?"),
    ("Examine this:", "What architectural elements are present?"),
    ("Image shown:", "Describe any clothing or fabric."),
    ("Photo here:", "What natural elements do you see?"),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--output_path", type=str, default="bagel_diffmean_v2_axis.pt")
    p.add_argument("--n_samples", type=int, default=50)
    p.add_argument(
        "--layers", type=str,
        default=",".join(str(i) for i in range(28)),
    )
    return p.parse_args()


def make_reference_image(idx):
    rng = np.random.default_rng(seed=2000 + idx)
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


def run_single_forward_interleaved(
    model, tokenizer, new_token_ids, vit_transform, prefix_text, suffix_text, image, target_layers
):
    """
    Build sequence: [prefix_text][start_of_image][vit_tokens][end_of_image][suffix_text]
    Forward through language_model in a SINGLE pass with empty KV cache.
    Capture text and vit hidden states from the same forward.
    """
    from modeling.bagel.qwen2_navit import NaiveCache
    from data.data_utils import pil_img2rgb, patchify

    device = next(model.language_model.model.embed_tokens.parameters()).device
    num_layers = model.config.llm_config.num_hidden_layers
    hidden_size = model.config.llm_config.hidden_size

    # ── 1. Tokenize prefix and suffix text ────────────────────────────────────
    prefix_ids = tokenizer.encode(prefix_text)
    suffix_ids = tokenizer.encode(suffix_text)
    bos_id = new_token_ids['bos_token_id']
    eos_id = new_token_ids['eos_token_id']
    soi_id = new_token_ids['start_of_image']
    eoi_id = new_token_ids['end_of_image']

    # Sequence layout (token IDs / placeholders):
    #   [bos] [prefix_ids] [soi] [VIT_EMBEDS] [eoi] [suffix_ids] [eos]
    text_ids_prefix = [bos_id] + prefix_ids + [soi_id]   # ends right before vit
    text_ids_suffix = [eoi_id] + suffix_ids + [eos_id]    # starts right after vit

    # ── 2. Process image through ViT pipeline ────────────────────────────────
    image_tensor = vit_transform(pil_img2rgb(image))
    image_tensor = image_tensor.to(device)

    vit_position_ids = model.get_flattened_position_ids(
        image_tensor.size(1), image_tensor.size(2),
        model.vit_patch_size,
        max_num_patches_per_side=model.vit_max_num_patch_per_side,
    ).to(device)

    vit_tokens_patched = patchify(image_tensor, model.vit_patch_size).to(device)
    n_vit = vit_tokens_patched.shape[0]

    cu_seqlens = torch.tensor([0, n_vit], dtype=torch.int32, device=device)

    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        packed_vit_token_embed = model.vit_model(
            packed_pixel_values=vit_tokens_patched,
            packed_flattened_position_ids=vit_position_ids,
            cu_seqlens=cu_seqlens,
            max_seqlen=n_vit,
        )
        packed_vit_token_embed = model.connector(packed_vit_token_embed)
        vit_pos_emb = model.vit_pos_embed(vit_position_ids)
        packed_vit_token_embed = packed_vit_token_embed + vit_pos_emb

    # ── 3. Build text embeddings ──────────────────────────────────────────────
    text_prefix_tensor = torch.tensor(text_ids_prefix, dtype=torch.long, device=device)
    text_suffix_tensor = torch.tensor(text_ids_suffix, dtype=torch.long, device=device)
    prefix_embed = model.language_model.model.embed_tokens(text_prefix_tensor)  # [n_pre, H]
    suffix_embed = model.language_model.model.embed_tokens(text_suffix_tensor)  # [n_suf, H]

    n_pre = prefix_embed.shape[0]
    n_suf = suffix_embed.shape[0]

    # Cast vit embeddings to match
    if packed_vit_token_embed.dtype != prefix_embed.dtype:
        packed_vit_token_embed = packed_vit_token_embed.to(prefix_embed.dtype)

    # ── 4. Concatenate into single packed_sequence ────────────────────────────
    combined_seq = torch.cat([prefix_embed, packed_vit_token_embed, suffix_embed], dim=0)
    total_len = n_pre + n_vit + n_suf

    # ── 5. Build position IDs (BAGEL convention) ──────────────────────────────
    # - prefix tokens get sequential 0..n_pre-1
    # - all vit tokens (and the soi marker which is the last token of prefix) share one position
    #   But wait, in BAGEL the soi/eoi are actually placed in separate "text" embeddings while
    #   vit tokens get the same "image position id". Looking at prepare_vit_images in bagel.py:
    #     packed_position_ids.extend([curr_position_id] * (num_img_tokens + 2))
    #   So the boundary markers (soi, eoi) AND vit tokens all share one position_id.
    # - suffix tokens continue from position n_pre (since image got 1 position)
    #
    # To match BAGEL's convention exactly:
    # - prefix tokens (excluding soi): positions 0..n_pre-2
    # - soi + vit + eoi: all share position n_pre-1
    # - suffix tokens (after eoi): positions n_pre..n_pre+n_suf-2
    #
    # But our prefix already includes soi, and our suffix already includes eoi.
    # So:
    #   prefix without soi: 0..n_pre-2 (len = n_pre - 1)
    #   soi + vit + eoi: shared position n_pre - 1 (len = 1 + n_vit + 1)
    #   suffix without eoi: positions n_pre..n_pre+n_suf-2 (len = n_suf - 1)
    img_position = n_pre - 1
    pre_positions = torch.arange(0, n_pre - 1, dtype=torch.long, device=device)  # bos..(soi-1)
    soi_pos = torch.tensor([img_position], dtype=torch.long, device=device)
    vit_positions_shared = torch.full((n_vit,), img_position, dtype=torch.long, device=device)
    eoi_pos = torch.tensor([img_position], dtype=torch.long, device=device)
    suf_positions = torch.arange(n_pre, n_pre + n_suf - 1, dtype=torch.long, device=device)

    packed_query_position_ids = torch.cat([
        pre_positions, soi_pos, vit_positions_shared, eoi_pos, suf_positions
    ])
    assert packed_query_position_ids.shape[0] == total_len, (
        f"position id length mismatch: {packed_query_position_ids.shape[0]} vs {total_len}"
    )

    # Indexes
    query_lens = torch.tensor([total_len], dtype=torch.int32, device=device)
    packed_query_indexes = torch.arange(0, total_len, dtype=torch.long, device=device)
    key_values_lens = torch.tensor([0], dtype=torch.int32, device=device)
    packed_key_value_indexes = torch.tensor([], dtype=torch.long, device=device)

    # Empty cache
    past_key_values = NaiveCache(num_layers)

    # ── 6. Hooks: capture text and vit hidden states from same forward ───────
    text_states = {}
    vit_states = {}

    # Position ranges:
    # [0..n_pre-1] = prefix text (incl soi at the end)
    # [n_pre..n_pre+n_vit-1] = vit tokens
    # [n_pre+n_vit..total_len-1] = suffix text (incl eoi at the start)
    # For text centroids: use prefix (excl soi) + suffix (excl eoi)
    # For vit centroids: use vit positions only
    text_idx_pre = list(range(0, n_pre - 1))   # exclude soi (last token of prefix)
    text_idx_suf = list(range(n_pre + n_vit + 1, total_len))  # exclude eoi (first token of suffix)
    text_idx_all = text_idx_pre + text_idx_suf
    vit_idx = list(range(n_pre, n_pre + n_vit))
    text_idx_t = torch.tensor(text_idx_all, dtype=torch.long)
    vit_idx_t = torch.tensor(vit_idx, dtype=torch.long)

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            h_cpu = h.detach().float().cpu()
            text_states[layer_idx] = h_cpu[text_idx_t]
            vit_states[layer_idx] = h_cpu[vit_idx_t]
        return hook_fn

    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx < len(layers):
            hooks.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

    # ── 7. Single forward through language model ─────────────────────────────
    try:
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            model.language_model.forward_inference(
                packed_query_sequence=combined_seq,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                packed_query_indexes=packed_query_indexes,
                past_key_values=past_key_values,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes,
                update_past_key_values=False,
                is_causal=True,
                mode="und",
            )
    finally:
        for h in hooks:
            h.remove()

    return text_states, vit_states


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]
    n_samples = min(args.n_samples, len(PROMPTS))

    print(f"Model path:    {args.model_path}")
    print(f"Output path:   {args.output_path}")
    print(f"N samples:     {n_samples}")
    print(f"Target layers: {target_layers}")
    print()

    print("Loading BAGEL model ...")
    model, tokenizer, new_token_ids, vit_transform = load_bagel_model(args.model_path)
    print()

    text_accum = {layer: [] for layer in target_layers}
    vit_accum = {layer: [] for layer in target_layers}

    print(f"Collecting hidden states from {n_samples} interleaved multimodal sequences ...")
    print(f"  Format: [bos][prefix_text][soi][vit][eoi][suffix_text][eos]")
    print(f"  Single forward pass, hooks capture text+vit hidden states together")
    print()

    for i in tqdm(range(n_samples), desc="  samples"):
        prefix, suffix = PROMPTS[i % len(PROMPTS)]
        image = make_reference_image(i)

        with torch.no_grad():
            text_hs, vit_hs = run_single_forward_interleaved(
                model, tokenizer, new_token_ids, vit_transform,
                prefix, suffix, image, target_layers,
            )

        for layer_idx in target_layers:
            if layer_idx in text_hs and text_hs[layer_idx].shape[0] > 0:
                text_accum[layer_idx].append(text_hs[layer_idx].mean(dim=0))
            if layer_idx in vit_hs and vit_hs[layer_idx].shape[0] > 0:
                vit_accum[layer_idx].append(vit_hs[layer_idx].mean(dim=0))

    # Compute axes
    print("\nComputing per-layer DiffMean axes (Emu3 convention: text - visual) ...")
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
            continue

        t_all = torch.stack(text_accum[layer_idx])
        v_all = torch.stack(vit_accum[layer_idx])

        t_centroid = t_all.mean(dim=0)
        v_centroid = v_all.mean(dim=0)

        diff = t_centroid - v_centroid
        sep = diff.norm().item()
        axis = diff / diff.norm() if diff.norm() > 0 else diff

        cos = torch.nn.functional.cosine_similarity(
            t_centroid.unsqueeze(0), v_centroid.unsqueeze(0)
        ).item()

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
        "method": "diffmean v2 (single forward, interleaved text-vit-text)",
    }, args.output_path)

    # Cross-layer stability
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
