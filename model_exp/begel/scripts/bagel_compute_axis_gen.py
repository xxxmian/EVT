#!/usr/bin/env python3
"""
Compute text↔visual axis for BAGEL using the GENERATION path
(VAE + Gen Expert), in "old style" independent forwards.

Mirrors the original bagel_compute_axis.py but replaces ViT with VAE
and uses mode="gen" for the visual processing:

  - text_centroid: collected from a pure text-only forward
    (forward_cache_update_text, mode="und" — matches intervention eval)
  - visual_centroid: collected from a VAE forward
    (forward_cache_update_vae, mode="gen")

axis = normalize(visual_centroid - text_centroid)

Usage:
    python bagel_compute_axis_gen.py \\
        --model_path /path/to/BAGEL-7B-MoT \\
        --output_path bagel_axis_gen.pt \\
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


# Diverse text prompts (same as original bagel_compute_axis.py)
TEXT_PROMPTS = [
    "Explain how photosynthesis converts sunlight into chemical energy.",
    "What causes the northern lights to appear in polar regions?",
    "Describe the life cycle of a butterfly from egg to adult.",
    "How do black holes form and what happens at the event horizon?",
    "Why does the moon have phases and how do they cycle?",
    "Explain the theory of plate tectonics and continental drift.",
    "What is the role of mitochondria in cellular respiration?",
    "How do vaccines work to protect against infectious diseases?",
    "Describe the water cycle and its importance for ecosystems.",
    "What is dark matter and why do physicists believe it exists?",
    "How does a transistor work at the semiconductor level?",
    "Explain the basic principles behind quantum computing.",
    "What is blockchain technology and how does it ensure security?",
    "How do neural networks learn from data during training?",
    "Describe the difference between TCP and UDP protocols.",
    "What makes solid-state drives faster than hard disk drives?",
    "How does GPS determine your precise location on Earth?",
    "Explain how a compiler translates source code to machine code.",
    "What is the difference between symmetric and asymmetric encryption?",
    "How do recommendation algorithms work on streaming platforms?",
    "What were the main causes of the French Revolution?",
    "Describe the significance of the Silk Road in ancient trade.",
    "How did the printing press change European society?",
    "What led to the fall of the Roman Empire?",
    "Explain the cultural impact of the Renaissance period.",
    "What was the significance of the Rosetta Stone?",
    "How did the Industrial Revolution transform manufacturing?",
    "Describe the main philosophical ideas of Confucianism.",
    "What were the key events of the Space Race?",
    "How did ancient Egyptians build the pyramids?",
    "Explain what a prime number is and why they matter in cryptography.",
    "What is the Pythagorean theorem and how is it applied?",
    "Describe the concept of infinity in mathematics.",
    "What is Bayes' theorem and how is it used in statistics?",
    "Explain the difference between correlation and causation.",
    "What are fractals and where do they appear in nature?",
    "How does the Fibonacci sequence relate to the golden ratio?",
    "What is game theory and how is it applied in economics?",
    "Explain the concept of limits in calculus.",
    "What is the traveling salesman problem and why is it hard?",
    "What are the health benefits of regular physical exercise?",
    "How does sourdough bread differ from regular bread?",
    "Explain the basics of personal financial budgeting.",
    "What are the best practices for getting quality sleep?",
    "How does composting work and why is it beneficial?",
    "What factors should you consider when buying a used car?",
    "Explain the difference between weather and climate.",
    "How does a refrigerator keep food cold?",
    "What are the basic principles of good nutrition?",
    "How do noise-canceling headphones work?",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--output_path", type=str, default="bagel_axis_gen.pt")
    p.add_argument("--n_samples", type=int, default=30)
    p.add_argument("--layers", type=str,
                   default=",".join(str(i) for i in range(28)))
    return p.parse_args()


def make_reference_image(idx):
    """Random noise reference image (content doesn't matter)."""
    rng = np.random.default_rng(seed=4000 + idx)
    arr = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    return Image.fromarray(arr)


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
        visual_gen=True,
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

    vae_device = first_device if isinstance(first_device, (str, torch.device)) else f"cuda:{first_device}"
    vae_model = vae_model.to(vae_device).to(torch.bfloat16).eval()

    print(f"  Model loaded: {type(model).__name__} (visual_gen=True)")
    return model, vae_model, tokenizer, new_token_ids, vae_transform


def run_text_forward(model, tokenizer, new_token_ids, prompt, target_layers):
    """
    Text-only forward via forward_cache_update_text (mode="und", causal).
    This matches how text generation works during intervention evaluation.
    """
    from modeling.bagel.qwen2_navit import NaiveCache

    collected = {}
    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            h = output[0] if isinstance(output, tuple) else output
            collected[layer_idx] = h.detach().float().cpu()
        return hook_fn

    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx < len(layers):
            hooks.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

    try:
        num_layers = model.config.llm_config.num_hidden_layers
        past_key_values = NaiveCache(num_layers)
        gen_input, _, _ = model.prepare_prompts(
            curr_kvlens=[0], curr_rope=[0],
            prompts=[prompt], tokenizer=tokenizer, new_token_ids=new_token_ids,
        )
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            model.forward_cache_update_text(past_key_values, **gen_input)
    finally:
        for h in hooks:
            h.remove()

    return collected


def run_vae_forward(model, vae_model, tokenizer, new_token_ids, vae_transform, image, target_layers):
    """
    VAE forward via forward_cache_update_vae (mode="gen").
    Processes image through VAE encoder + Gen Expert FFN.

    Note: forward_cache_update_vae requires some text context in the KV cache,
    so we first process a minimal "<bos>" via forward_cache_update_text,
    then process the VAE image. Hooks capture only the VAE step.
    """
    from modeling.bagel.qwen2_navit import NaiveCache
    from data.data_utils import pil_img2rgb

    device = next(model.language_model.model.embed_tokens.parameters()).device
    num_layers = model.config.llm_config.num_hidden_layers

    collected = {}
    capturing = [False]

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            if not capturing[0]:
                return
            h = output[0] if isinstance(output, tuple) else output
            collected[layer_idx] = h.detach().float().cpu()
        return hook_fn

    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx < len(layers):
            hooks.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))

    try:
        past_key_values = NaiveCache(num_layers)
        kv_lens = [0]
        ropes = [0]

        # Minimal text context: just a short prompt so cache is initialized
        # (forward_cache_update_vae needs non-empty past_kv structure)
        min_prompt = "Image:"
        gen_input_text, kv_lens, ropes = model.prepare_prompts(
            curr_kvlens=kv_lens, curr_rope=ropes,
            prompts=[min_prompt], tokenizer=tokenizer, new_token_ids=new_token_ids,
        )
        capturing[0] = False  # Don't capture text step
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = model.forward_cache_update_text(past_key_values, **gen_input_text)

        # VAE forward (gen mode)
        gen_input_vae, kv_lens, ropes = model.prepare_vae_images(
            curr_kvlens=kv_lens, curr_rope=ropes,
            images=[pil_img2rgb(image)], transforms=vae_transform,
            new_token_ids=new_token_ids,
        )
        for k, v in gen_input_vae.items():
            if torch.is_tensor(v):
                gen_input_vae[k] = v.to(device)

        # Track n_vae for later trimming (exclude soi/eoi markers)
        total_seq = gen_input_vae["packed_seqlens"].sum().item()
        n_boundary = gen_input_vae["packed_text_ids"].shape[0]
        n_vae = total_seq - n_boundary

        capturing[0] = True  # Capture VAE step
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = model.forward_cache_update_vae(
                vae_model, past_key_values, **gen_input_vae
            )
    finally:
        for h in hooks:
            h.remove()

    # Trim: skip start_of_image (position 0) and end_of_image (position -1)
    for layer_idx in list(collected.keys()):
        h = collected[layer_idx]
        if h.shape[0] >= n_vae + 2:
            collected[layer_idx] = h[1 : 1 + n_vae]

    return collected


def main():
    args = parse_args()
    target_layers = [int(x) for x in args.layers.split(",")]
    n_samples = min(args.n_samples, len(TEXT_PROMPTS))

    print(f"Model path:     {args.model_path}")
    print(f"Output path:    {args.output_path}")
    print(f"N samples:      {n_samples}")
    print(f"Target layers:  {target_layers}")
    print()

    print("Loading BAGEL model (visual_gen=True) ...")
    model, vae_model, tokenizer, new_token_ids, vae_transform = load_bagel_model_gen(args.model_path)
    print()

    text_accum = {layer: [] for layer in target_layers}
    vae_accum = {layer: [] for layer in target_layers}

    print(f"Phase 1: Collecting TEXT hidden states (und mode, causal) ...")
    for i, prompt in enumerate(tqdm(TEXT_PROMPTS[:n_samples], desc="  text-only")):
        with torch.no_grad():
            hs = run_text_forward(model, tokenizer, new_token_ids, prompt, target_layers)
        for layer_idx, h in hs.items():
            text_accum[layer_idx].append(h.mean(dim=0))

    print(f"\nPhase 2: Collecting VAE hidden states (gen mode, non-causal) ...")
    for i in tqdm(range(n_samples), desc="  vae-only"):
        image = make_reference_image(i)
        with torch.no_grad():
            hs = run_vae_forward(
                model, vae_model, tokenizer, new_token_ids, vae_transform,
                image, target_layers,
            )
        for layer_idx, h in hs.items():
            if h.shape[0] > 0:
                vae_accum[layer_idx].append(h.mean(dim=0))

    # Compute axes
    print("\nComputing per-layer axes (visual - text, normalized) ...")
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

        diff = v_centroid - t_centroid  # visual - text (original convention)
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
        "method": "old-style axis gen (independent forwards: text und-mode, VAE gen-mode)",
    }, args.output_path)

    print(f"\nSaved to {args.output_path}")


if __name__ == "__main__":
    main()
