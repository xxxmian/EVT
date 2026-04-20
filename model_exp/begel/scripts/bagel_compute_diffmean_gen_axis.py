#!/usr/bin/env python3
"""
Compute DiffMean axes for BAGEL via the GENERATION path.

Uses:
- Visual encoder: VAE (FLUX autoencoder) — not SigLIP ViT
- LLM mode: "gen" — uses Gen Expert FFN & LayerNorm for VAE token positions,
  while text tokens still flow through text expert (they share the residual stream).
- Single forward pass with interleaved [bos][prefix][soi][VAE_tokens][eoi][suffix][eos],
  non-causal attention (gen mode default).

Both text and VAE hidden states are collected from the same forward, so axes
reflect the text↔visual separation in the generation pathway.

This is the "visual imagination" path: when BAGEL generates text tokens, the
Gen Expert is latent but the shared hidden stream still carries directions
that the Gen Expert would use for visual content.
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
    p.add_argument("--output_path", type=str, default="bagel_diffmean_gen_axis.pt")
    p.add_argument("--n_samples", type=int, default=30)
    p.add_argument("--image_size", type=int, default=256,
                   help="VAE image size (256 for smaller = less compute)")
    p.add_argument("--image_dir", type=str, default=None,
                   help="Directory of real images to use (if None, uses random noise)")
    p.add_argument("--layers", type=str,
                   default=",".join(str(i) for i in range(28)))
    return p.parse_args()


def make_reference_image(idx, size):
    """Random noise reference image (fallback when --image_dir not set)."""
    rng = np.random.default_rng(seed=3000 + idx)
    arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def load_real_images(image_dir):
    """Load all images from a directory, sorted by filename for reproducibility."""
    import glob
    paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) +
                   glob.glob(os.path.join(image_dir, "*.png")))
    images = []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
            images.append((os.path.basename(p), img))
        except Exception as e:
            print(f"  [WARN] Failed to load {p}: {e}")
    return images


def load_bagel_model_gen(model_path):
    """Load BAGEL with visual_gen=True (generation path enabled)."""
    from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
    from data.data_utils import add_special_tokens
    from data.transforms import ImageTransform
    from modeling.autoencoder import load_ae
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

    print("  Loading VAE model ...")
    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True,   # <-- ENABLE generation path
        visual_und=True,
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

    # VAE uses larger images, stride 16
    vae_transform = ImageTransform(1024, 512, 16)

    print("  Loading weights & dispatching to GPU ...")
    device_map = infer_auto_device_map(
        model,
        max_memory={i: "80GiB" for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )
    same_device_modules = [
        "language_model.model.embed_tokens", "connector", "vit_pos_embed",
        "time_embedder", "vae2llm", "llm2vae", "latent_pos_embed",
    ]
    first_device = device_map.get(same_device_modules[0], "cuda:0")
    for k in same_device_modules:
        device_map[k] = first_device

    model = load_checkpoint_and_dispatch(
        model, checkpoint=os.path.join(model_path, "ema.safetensors"),
        device_map=device_map, offload_buffers=True, offload_folder="offload",
        dtype=torch.bfloat16, force_hooks=True,
    ).eval()

    # Move VAE to same device as vae2llm
    vae_device = first_device if isinstance(first_device, (str, torch.device)) else f"cuda:{first_device}"
    vae_model = vae_model.to(vae_device).to(torch.bfloat16).eval()

    print(f"  Model loaded: {type(model).__name__} (visual_gen=True)")
    return model, vae_model, tokenizer, new_token_ids, vae_transform


def run_single_forward_gen(
    model, vae_model, tokenizer, new_token_ids, vae_transform,
    prefix_text, suffix_text, image, target_layers
):
    """
    Single forward pass through language_model with mode='gen'.
    Sequence: [bos][prefix][soi][VAE_tokens][eoi][suffix][eos]
    Text tokens go through text expert, VAE tokens go through gen expert.
    Non-causal attention (gen mode default) lets both modalities see each other.
    """
    from modeling.bagel.qwen2_navit import NaiveCache
    from data.data_utils import pil_img2rgb

    device = next(model.language_model.model.embed_tokens.parameters()).device
    num_layers = model.config.llm_config.num_hidden_layers

    # ── Tokenize text parts ───────────────────────────────────────────────────
    prefix_ids = tokenizer.encode(prefix_text)
    suffix_ids = tokenizer.encode(suffix_text)
    bos_id = new_token_ids['bos_token_id']
    eos_id = new_token_ids['eos_token_id']
    soi_id = new_token_ids['start_of_image']
    eoi_id = new_token_ids['end_of_image']

    text_ids_prefix = [bos_id] + prefix_ids + [soi_id]
    text_ids_suffix = [eoi_id] + suffix_ids + [eos_id]

    # ── VAE encode image ──────────────────────────────────────────────────────
    image_tensor = vae_transform(pil_img2rgb(image))  # [3, H, W]
    image_tensor_batched = image_tensor.to(device).to(torch.bfloat16).unsqueeze(0)  # [1, 3, H, W]
    H_img, W_img = image_tensor.shape[1], image_tensor.shape[2]

    with torch.no_grad():
        latent = vae_model.encode(image_tensor_batched)  # [1, z_channels, H/8, W/8]

    # Patchify latent into tokens
    p = model.latent_patch_size
    _, C, H_lat, W_lat = latent.shape
    h = H_lat // p
    w = W_lat // p
    latent_trimmed = latent[:, :, :h * p, :w * p]
    latent_reshaped = latent_trimmed.reshape(1, C, h, p, w, p)
    packed_latent = torch.einsum("nchpwq->nhwpqc", latent_reshaped).reshape(-1, p * p * C)
    # packed_latent: [h*w, patch_latent_dim] — h*w LLM-level VAE tokens
    n_vae = packed_latent.shape[0]

    # VAE position IDs — use image dimensions + latent_downsample (=16), matching prepare_vae_images
    vae_position_ids = model.get_flattened_position_ids(
        H_img, W_img,
        model.latent_downsample,
        max_num_patches_per_side=model.max_latent_size,
    ).to(device)
    assert vae_position_ids.shape[0] == n_vae, (
        f"vae_position_ids {vae_position_ids.shape[0]} vs n_vae {n_vae}"
    )

    with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
        # Project VAE latent → LLM hidden space + timestep + position
        packed_pos_embed = model.latent_pos_embed(vae_position_ids)
        timestep = torch.tensor([0.0], dtype=torch.float, device=device)  # clean image (no noise)
        packed_timestep_embeds = model.time_embedder(timestep)  # [1, hidden_size]
        packed_timestep_embeds = packed_timestep_embeds.expand(n_vae, -1)

        packed_vae_embed = model.vae2llm(packed_latent.to(device))  # [n_vae, hidden_size]
        packed_vae_embed = packed_vae_embed + packed_timestep_embeds + packed_pos_embed

    # ── Build text embeddings ─────────────────────────────────────────────────
    text_prefix_tensor = torch.tensor(text_ids_prefix, dtype=torch.long, device=device)
    text_suffix_tensor = torch.tensor(text_ids_suffix, dtype=torch.long, device=device)
    prefix_embed = model.language_model.model.embed_tokens(text_prefix_tensor)
    suffix_embed = model.language_model.model.embed_tokens(text_suffix_tensor)

    n_pre = prefix_embed.shape[0]
    n_suf = suffix_embed.shape[0]

    if packed_vae_embed.dtype != prefix_embed.dtype:
        packed_vae_embed = packed_vae_embed.to(prefix_embed.dtype)

    # ── Concatenate into single packed_sequence ───────────────────────────────
    combined_seq = torch.cat([prefix_embed, packed_vae_embed, suffix_embed], dim=0)
    total_len = n_pre + n_vae + n_suf

    # Position IDs: text sequential; VAE + boundary markers share one position
    img_position = n_pre - 1
    pre_positions = torch.arange(0, n_pre - 1, dtype=torch.long, device=device)  # bos..(soi-1)
    soi_pos = torch.tensor([img_position], dtype=torch.long, device=device)
    vae_positions_shared = torch.full((n_vae,), img_position, dtype=torch.long, device=device)
    eoi_pos = torch.tensor([img_position], dtype=torch.long, device=device)
    suf_positions = torch.arange(n_pre, n_pre + n_suf - 1, dtype=torch.long, device=device)

    packed_query_position_ids = torch.cat([
        pre_positions, soi_pos, vae_positions_shared, eoi_pos, suf_positions
    ])
    assert packed_query_position_ids.shape[0] == total_len

    # ── Indexes for gen mode ──────────────────────────────────────────────────
    # In gen mode, text (including boundary markers) goes through text expert,
    # VAE tokens go through gen expert. So we need to tell the model which
    # positions are "text" and which are "vae".
    text_position_list = list(range(0, n_pre)) + list(range(n_pre + n_vae, total_len))
    vae_position_list = list(range(n_pre, n_pre + n_vae))
    packed_text_indexes = torch.tensor(text_position_list, dtype=torch.long, device=device)
    packed_vae_token_indexes = torch.tensor(vae_position_list, dtype=torch.long, device=device)

    query_lens = torch.tensor([total_len], dtype=torch.int32, device=device)
    packed_query_indexes = torch.arange(0, total_len, dtype=torch.long, device=device)
    key_values_lens = torch.tensor([0], dtype=torch.int32, device=device)
    packed_key_value_indexes = torch.tensor([], dtype=torch.long, device=device)

    past_key_values = NaiveCache(num_layers)

    # ── Hooks ─────────────────────────────────────────────────────────────────
    # For centroids: text (content only, excluding soi/eoi), VAE tokens
    text_content_idx = list(range(0, n_pre - 1)) + list(range(n_pre + n_vae + 1, total_len))
    vae_idx = list(range(n_pre, n_pre + n_vae))
    text_capture_idx = torch.tensor(text_content_idx, dtype=torch.long)
    vae_capture_idx = torch.tensor(vae_idx, dtype=torch.long)

    text_states = {}
    vae_states = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            h_cpu = h.detach().float().cpu()
            text_states[layer_idx] = h_cpu[text_capture_idx]
            vae_states[layer_idx] = h_cpu[vae_capture_idx]
        return hook_fn

    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx < len(layers):
            hooks.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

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
                is_causal=False,  # gen mode default
                mode="gen",
                packed_vae_token_indexes=packed_vae_token_indexes,
                packed_text_indexes=packed_text_indexes,
            )
    finally:
        for h in hooks:
            h.remove()

    return text_states, vae_states


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]
    n_samples = min(args.n_samples, len(PROMPTS))

    print(f"Model path:     {args.model_path}")
    print(f"Output path:    {args.output_path}")
    print(f"N samples:      {n_samples}")
    print(f"Image size:     {args.image_size}")
    print(f"Target layers:  {target_layers}")
    print()

    print("Loading BAGEL model (visual_gen=True) ...")
    model, vae_model, tokenizer, new_token_ids, vae_transform = load_bagel_model_gen(args.model_path)
    print()

    # Load real images if directory provided
    real_images = None
    if args.image_dir:
        print(f"Loading real images from {args.image_dir} ...")
        real_images = load_real_images(args.image_dir)
        print(f"  Found {len(real_images)} images")
        n_samples = min(n_samples, len(real_images))
        print()

    text_accum = {layer: [] for layer in target_layers}
    vae_accum = {layer: [] for layer in target_layers}

    print(f"Collecting hidden states from {n_samples} interleaved gen-mode sequences ...")
    print(f"  Format: [bos][prefix][soi][VAE_tokens][eoi][suffix][eos]")
    print(f"  Mode: gen (non-causal), VAE tokens use Gen Expert FFN")
    print(f"  Image source: {'REAL (' + args.image_dir + ')' if real_images else 'random noise'}")
    print()

    for i in tqdm(range(n_samples), desc="  samples"):
        prefix, suffix = PROMPTS[i % len(PROMPTS)]
        if real_images:
            _, image = real_images[i]
        else:
            image = make_reference_image(i, args.image_size)

        with torch.no_grad():
            text_hs, vae_hs = run_single_forward_gen(
                model, vae_model, tokenizer, new_token_ids, vae_transform,
                prefix, suffix, image, target_layers,
            )

        for layer_idx in target_layers:
            if layer_idx in text_hs and text_hs[layer_idx].shape[0] > 0:
                text_accum[layer_idx].append(text_hs[layer_idx].mean(dim=0))
            if layer_idx in vae_hs and vae_hs[layer_idx].shape[0] > 0:
                vae_accum[layer_idx].append(vae_hs[layer_idx].mean(dim=0))

    print("\nComputing per-layer DiffMean axes (gen path) ...")
    axes = {}
    text_centroids = {}
    visual_centroids = {}
    cosine_sims = {}
    raw_norms = {}
    proj_ratios = {}

    print(f"\n  {'Layer':>5}  {'Separation':>11}  {'Cos(T,V)':>10}  {'proj/h':>10}")
    print(f"  {'-' * 44}")

    for layer_idx in sorted(target_layers):
        if not text_accum[layer_idx] or not vae_accum[layer_idx]:
            continue

        t_all = torch.stack(text_accum[layer_idx])
        v_all = torch.stack(vae_accum[layer_idx])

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
        "method": "diffmean gen (single forward, mode=gen, VAE encoder, non-causal)",
    }, args.output_path)

    print(f"\nSaved to {args.output_path}")


if __name__ == "__main__":
    main()
