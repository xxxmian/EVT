#!/usr/bin/env python3
"""
Compute text↔visual axis for the BAGEL model (ByteDance-Seed/BAGEL-7B-MoT).

Unlike discrete-vocabulary models (Chameleon, Emu3, Liquid) where the axis
can be computed directly from the embedding matrix, BAGEL uses a continuous
ViT encoder (SigLIP) for visual understanding.  We therefore compute the axis
from hidden-state centroids obtained via forward passes through the MoT
language model backbone (Und Expert path):

  text_centroid   = mean hidden state over all text tokens in pure-text inputs
  visual_centroid = mean hidden state over ViT-encoded tokens in image+text inputs
  axis            = normalize(visual_centroid - text_centroid)

Usage:
  python bagel_compute_axis.py --model_path /path/to/BAGEL-7B-MoT
  python bagel_compute_axis.py --model_path /path/to/BAGEL-7B-MoT \\
      --output_path bagel_axis.pt --n_samples 100 --layers 0,1,2,3,4,5,6,7
"""

import os
import sys
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# Add the BAGEL repo to path so we can import its modules
BAGEL_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bagel_repo")
sys.path.insert(0, BAGEL_REPO)

# Patch: newer transformers removed "default" from ROPE_INIT_FUNCTIONS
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


# ─── Diverse text prompts (100) ──────────────────────────────────────────────
TEXT_PROMPTS = [
    # Science & nature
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
    # Technology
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
    # History & culture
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
    # Mathematics & logic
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
    # Daily life & practical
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
    # Arts & literature
    "What makes Shakespeare's works enduring in literature?",
    "Describe the characteristics of Impressionist painting.",
    "How does music theory explain why certain chords sound good?",
    "What is the significance of stream of consciousness in literature?",
    "Explain the principles of composition in photography.",
    "How did jazz music evolve in the early 20th century?",
    "What are the key elements of Gothic architecture?",
    "Describe the role of symbolism in poetry.",
    "How does film editing affect storytelling and pacing?",
    "What makes a compelling narrative structure in fiction?",
    # Geography & environment
    "Why are coral reefs important for marine ecosystems?",
    "How do ocean currents affect global climate patterns?",
    "What causes earthquakes and how are they measured?",
    "Describe the unique ecosystem of the Amazon rainforest.",
    "How does deforestation contribute to climate change?",
    "What is the greenhouse effect and how does it warm Earth?",
    "Explain how rivers shape landscapes over geological time.",
    "What are the main causes of ocean acidification?",
    "How do volcanic eruptions affect the atmosphere?",
    "What is biodiversity and why is it important to preserve?",
    # Philosophy & ethics
    "What is the trolley problem and what does it reveal about ethics?",
    "Explain the difference between utilitarianism and deontology.",
    "What is the concept of free will in philosophy?",
    "How did Socrates influence Western philosophical thought?",
    "What is existentialism and who were its key thinkers?",
    "Explain the concept of the social contract.",
    "What is epistemology and why does it matter?",
    "How does the philosophy of science define knowledge?",
    "What is the difference between moral relativism and absolutism?",
    "Explain the concept of Occam's Razor.",
    # Language & communication
    "How do children acquire language in their early years?",
    "What is the Sapir-Whorf hypothesis about language and thought?",
    "Explain the difference between syntax and semantics.",
    "How do sign languages differ from spoken languages?",
    "What makes a language endangered and how can it be preserved?",
    "Explain the concept of pragmatics in linguistics.",
    "How did the English language evolve from Old English?",
    "What is the role of metaphor in everyday communication?",
    "How do writing systems differ across world languages?",
    "What is code-switching and why do bilingual speakers do it?",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute text-visual axis for BAGEL via hidden-state centroids."
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="BAGEL model path (local directory with ema.safetensors, config.json, etc.)",
    )
    parser.add_argument(
        "--output_path", type=str, default="bagel_axis.pt",
        help="Output axis file path (default: bagel_axis.pt)",
    )
    parser.add_argument(
        "--n_samples", type=int, default=100,
        help="Number of samples for centroid computation (default: 100)",
    )
    parser.add_argument(
        "--layers", type=str, default="0,1,2,3,4,5,6,7",
        help="Comma-separated layer indices for hidden-state extraction (default: 0,1,2,3,4,5,6,7)",
    )
    return parser.parse_args()


def make_reference_image(size=280):
    """Create a simple random-noise reference image (content doesn't matter).
    Size 280 is divisible by 14 (ViT patch_size) to avoid resize issues.
    """
    np.random.seed(42)
    arr = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
    return Image.fromarray(arr)


def load_bagel_model(model_path):
    """Load BAGEL model following the official loading procedure from app.py."""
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

    # We don't need the VAE for understanding-only axis computation,
    # but BagelConfig needs vae_config with z_channels and downsample attrs
    from types import SimpleNamespace
    vae_config = SimpleNamespace(z_channels=16, downsample=8)

    config = BagelConfig(
        visual_gen=False,  # disable generation path — we only need understanding
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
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

    # Image transforms for ViT (understanding path)
    vit_transform = ImageTransform(980, 224, 14)

    print("  Loading weights & dispatching to GPU ...")
    device_map = infer_auto_device_map(
        model,
        max_memory={i: "80GiB" for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )

    # Ensure related modules land on the same device
    same_device_modules = [
        "language_model.model.embed_tokens",
        "connector",
        "vit_pos_embed",
    ]
    if torch.cuda.device_count() == 1:
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            device_map[k] = first_device
    else:
        first_device = device_map.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map:
                device_map[k] = first_device

    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(model_path, "ema.safetensors"),
        device_map=device_map,
        offload_buffers=True,
        offload_folder="offload",
        dtype=torch.bfloat16,
        force_hooks=True,
    ).eval()

    print(f"  Model loaded: {type(model).__name__}")
    print(f"  LLM layers: {llm_config.num_hidden_layers}")
    print(f"  Hidden size: {llm_config.hidden_size}")

    return model, tokenizer, new_token_ids, vit_transform


def run_text_forward_with_hooks(model, tokenizer, new_token_ids, prompt, target_layers):
    """
    Run a text-only forward pass through the BAGEL model and collect
    hidden states from specified Und Expert layers.

    Returns: dict {layer_idx: tensor [n_text_tokens, hidden_dim]}
    """
    collected = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            # Qwen2MoTDecoderLayer.forward_inference returns (hidden_states, past_kv)
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output
            collected[layer_idx] = h.detach().float().cpu()
        return hook_fn

    # Access the transformer layers
    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx >= len(layers):
            continue
        h = layers[layer_idx].register_forward_hook(make_hook(layer_idx))
        hooks.append(h)

    try:
        # Build text-only input using BAGEL's prepare_prompts interface
        from modeling.bagel.qwen2_navit import NaiveCache
        num_layers = model.config.llm_config.num_hidden_layers

        past_key_values = NaiveCache(num_layers)
        kv_lens = [0]
        ropes = [0]

        generation_input, kv_lens, ropes = model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[prompt],
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
        )

        # Run forward through the Und Expert path
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            model.forward_cache_update_text(past_key_values, **generation_input)
    finally:
        for h in hooks:
            h.remove()

    return collected


def run_image_text_forward_with_hooks(
    model, tokenizer, new_token_ids, vit_transform, prompt, image, target_layers
):
    """
    Run an image+text forward pass through the BAGEL model (understanding path)
    and collect hidden states from specified layers.

    The image is encoded via ViT → connector → injected into packed_sequence.
    We track which token positions are ViT tokens vs text tokens.

    Returns:
        collected: dict {layer_idx: tensor [total_seq_len, hidden_dim]}
        n_vit_tokens: int, number of ViT-encoded image tokens
        n_text_tokens: int, number of text tokens (including boundary markers)
    """
    collected = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output
            collected[layer_idx] = h.detach().float().cpu()
        return hook_fn

    layers = model.language_model.model.layers
    hooks = []
    for layer_idx in target_layers:
        if layer_idx >= len(layers):
            continue
        h = layers[layer_idx].register_forward_hook(make_hook(layer_idx))
        hooks.append(h)

    try:
        from modeling.bagel.qwen2_navit import NaiveCache
        from data.data_utils import pil_img2rgb
        num_layers = model.config.llm_config.num_hidden_layers

        past_key_values = NaiveCache(num_layers)
        kv_lens = [0]
        ropes = [0]

        # Step 1: Process text prompt first
        generation_input_text, kv_lens, ropes = model.prepare_prompts(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            prompts=[prompt],
            tokenizer=tokenizer,
            new_token_ids=new_token_ids,
        )
        n_text_tokens_part1 = generation_input_text["packed_text_ids"].shape[0]
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = model.forward_cache_update_text(past_key_values, **generation_input_text)

        # Step 2: Process ViT image (understanding path)
        image_for_vit = vit_transform.resize_transform(pil_img2rgb(image))
        generation_input_vit, kv_lens, ropes = model.prepare_vit_images(
            curr_kvlens=kv_lens,
            curr_rope=ropes,
            images=[image_for_vit],
            transforms=vit_transform,
            new_token_ids=new_token_ids,
        )

        # Count ViT tokens: total seqlen minus 2 boundary markers (<|vision_start|> + <|vision_end|>)
        total_vit_seqlen = generation_input_vit["packed_seqlens"].sum().item()
        n_boundary_markers = generation_input_vit["packed_text_ids"].shape[0]  # start + end tokens
        n_vit_tokens = total_vit_seqlen - n_boundary_markers

        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            past_key_values = model.forward_cache_update_vit(past_key_values, **generation_input_vit)

    finally:
        for h in hooks:
            h.remove()

    return collected, n_vit_tokens, n_text_tokens_part1


def main():
    args = parse_args()
    target_layers = [int(x.strip()) for x in args.layers.split(",")]
    n_samples = min(args.n_samples, len(TEXT_PROMPTS))

    print(f"Model path:    {args.model_path}")
    print(f"Output path:   {args.output_path}")
    print(f"Samples:       {n_samples}")
    print(f"Target layers: {target_layers}")
    print()

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading BAGEL model ...")
    model, tokenizer, new_token_ids, vit_transform = load_bagel_model(args.model_path)
    print()

    prompts = TEXT_PROMPTS[:n_samples]
    ref_image = make_reference_image()

    # ── Phase 1: Collect text-only hidden states ──────────────────────────────
    print("Phase 1: Collecting hidden states from text-only inputs ...")
    text_accum = {layer: [] for layer in target_layers}

    for prompt in tqdm(prompts, desc="  text-only"):
        with torch.no_grad():
            hs = run_text_forward_with_hooks(
                model, tokenizer, new_token_ids, prompt, target_layers
            )
        for layer_idx, h in hs.items():
            # h: [n_tokens, hidden_dim] — all text tokens
            text_accum[layer_idx].append(h)

    # ── Phase 2: Collect image+text hidden states ─────────────────────────────
    # We process text first, then ViT image. The hooks capture the hidden states
    # from the ViT image forward pass. In that pass, the packed_sequence contains:
    #   [<|vision_start|>] [vit_token_0 ... vit_token_N] [<|vision_end|>]
    # We want only the ViT tokens (excluding boundary markers).
    print("Phase 2: Collecting hidden states from image+text inputs ...")
    visual_accum = {layer: [] for layer in target_layers}

    for prompt in tqdm(prompts, desc="  image+text"):
        with torch.no_grad():
            hs, n_vit, n_txt = run_image_text_forward_with_hooks(
                model, tokenizer, new_token_ids, vit_transform,
                prompt, ref_image, target_layers
            )
        for layer_idx, h in hs.items():
            # h is from the ViT update step: [total_vit_seqlen, hidden_dim]
            # total_vit_seqlen = 1 (start_of_image) + n_vit + 1 (end_of_image)
            # Extract only the ViT-encoded tokens (skip boundary markers)
            # The packed_vit_token_indexes place ViT tokens at positions 1..n_vit
            if h.shape[0] >= n_vit + 2:
                vit_hidden = h[1 : 1 + n_vit]  # skip start marker, take n_vit tokens
            else:
                vit_hidden = h  # fallback: use all
            visual_accum[layer_idx].append(vit_hidden)

    # ── Phase 3: Compute centroids and axes ───────────────────────────────────
    print("Phase 3: Computing centroids and axes ...")
    axes = {}
    text_centroids = {}
    visual_centroids = {}
    cosine_sims = {}
    raw_norms = {}

    for layer_idx in target_layers:
        # Text centroid: from pure text-only inputs
        if text_accum[layer_idx]:
            all_text = torch.cat(text_accum[layer_idx], dim=0)
            t_centroid = all_text.mean(dim=0)
        else:
            print(f"  [WARN] No text hidden states for layer {layer_idx}")
            continue

        # Visual centroid: from ViT token positions in image+text inputs
        if visual_accum[layer_idx]:
            all_visual = torch.cat(visual_accum[layer_idx], dim=0)
            v_centroid = all_visual.mean(dim=0)
        else:
            print(f"  [WARN] No visual hidden states for layer {layer_idx}")
            continue

        # Axis: visual_centroid - text_centroid, normalized
        diff = v_centroid - t_centroid
        norm = diff.norm()
        axis = diff / norm if norm > 0 else diff

        cos_sim = torch.nn.functional.cosine_similarity(
            t_centroid.unsqueeze(0), v_centroid.unsqueeze(0)
        ).item()

        axes[layer_idx] = axis
        text_centroids[layer_idx] = t_centroid
        visual_centroids[layer_idx] = v_centroid
        cosine_sims[layer_idx] = cos_sim
        raw_norms[layer_idx] = norm.item()

    # ── Phase 4: Save results ─────────────────────────────────────────────────
    print(f"\nSaving results to {args.output_path} ...")
    torch.save({
        "axes": axes,
        "text_centroids": text_centroids,
        "visual_centroids": visual_centroids,
        "cosine_similarities": cosine_sims,
        "raw_norms": raw_norms,
        "model_path": args.model_path,
        "n_samples": n_samples,
    }, args.output_path)

    # ── Phase 5: Print summary ────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  BAGEL Text<->Visual Axis Summary")
    print("=" * 72)
    print(f"  {'Layer':>5}  {'Cos(T,V)':>10}  {'||axis||':>10}  {'Cos(adj)':>10}")
    print("-" * 72)

    sorted_layers = sorted(axes.keys())
    for i, layer_idx in enumerate(sorted_layers):
        cos = cosine_sims[layer_idx]
        norm = raw_norms[layer_idx]

        if i > 0:
            prev_layer = sorted_layers[i - 1]
            adj_cos = torch.nn.functional.cosine_similarity(
                axes[layer_idx].unsqueeze(0),
                axes[prev_layer].unsqueeze(0),
            ).item()
            adj_str = f"{adj_cos:+.4f}"
        else:
            adj_str = "   ---"

        print(f"  {layer_idx:>5}  {cos:>10.4f}  {norm:>10.4f}  {adj_str:>10}")

    print("-" * 72)
    print(f"  Axis file saved to: {args.output_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
