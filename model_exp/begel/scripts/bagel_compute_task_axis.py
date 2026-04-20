#!/usr/bin/env python3
"""
Compute spatial↔control task axis for the BAGEL model.

Instead of text vs visual centroid (modality axis), this computes the
direction that separates spatial-task hidden states from control-task
hidden states.  The resulting axis directly encodes "what is different
about spatial reasoning in hidden-state space".

  spatial_centroid = mean hidden state when the model processes spatial-task prompts
  control_centroid = mean hidden state when the model processes control-task prompts
  axis = normalize(spatial_centroid - control_centroid)

Usage:
  python bagel_compute_task_axis.py \
      --model_path /path/to/BAGEL-7B-MoT \
      --data_dir /path/to/BIG-Bench-Hard/bbh \
      --output_path bagel_task_axis.pt \
      --layers 0,1,2,3,4,5,6,7
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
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


# ─── Task definitions ────────────────────────────────────────────────────────
# Use tasks with reasonable baseline accuracy from bagel_baseline_results.json
SPATIAL_TASKS = [
    "navigate",                        # 58.0% — core spatial
    "reasoning_about_colored_objects",  # 73.2% — spatial/visual reasoning
]

CONTROL_TASKS = [
    "boolean_expressions",             # 70.0% — pure logic
    "logical_deduction_three_objects",  # 84.8% — deductive reasoning
    "hyperbaton",                       # 78.0% — syntactic judgment
    "formal_fallacies",                # 100.0% — formal logic
]

# Held-out tasks for validation (not used in axis computation)
HOLDOUT_SPATIAL = [
    "geometric_shapes",                # 36.0%
    "tracking_shuffled_objects_three_objects",  # 24.8%
]
HOLDOUT_CONTROL = [
    "dyck_languages",                  # 49.2%
    "temporal_sequences",              # 74.4%
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute spatial vs control task axis for BAGEL."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--data_dir", type=str,
        default="./BIG-Bench-Hard/bbh",
    )
    parser.add_argument("--output_path", type=str, default="bagel_task_axis.pt")
    parser.add_argument("--n_samples", type=int, default=50,
                        help="Samples per task for centroid computation (default: 50)")
    parser.add_argument("--layers", type=str, default="0,1,2,3,4,5,6,7")
    return parser.parse_args()


def load_bagel_model(model_path):
    from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
    from data.data_utils import add_special_tokens
    from modeling.bagel import (
        BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
        SiglipVisionConfig, SiglipVisionModel,
    )
    from modeling.qwen2 import Qwen2Tokenizer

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

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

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

    return model, tokenizer, new_token_ids


def collect_hidden_states(model, tokenizer, new_token_ids, prompt, target_layers):
    """Run a text-only forward pass and collect hidden states via hooks.
    Returns dict {layer_idx: tensor [n_tokens, hidden_dim]}.
    """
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
        from modeling.bagel.qwen2_navit import NaiveCache
        num_layers = model.config.llm_config.num_hidden_layers
        past_key_values = NaiveCache(num_layers)

        generation_input, _, _ = model.prepare_prompts(
            curr_kvlens=[0], curr_rope=[0],
            prompts=[prompt], tokenizer=tokenizer, new_token_ids=new_token_ids,
        )
        with torch.autocast(device_type="cuda", enabled=True, dtype=torch.bfloat16):
            model.forward_cache_update_text(past_key_values, **generation_input)
    finally:
        for h in hooks:
            h.remove()

    return collected


def main():
    args = parse_args()
    target_layers = [int(x.strip()) for x in args.layers.split(",")]

    print(f"Model path:    {args.model_path}")
    print(f"Data dir:      {args.data_dir}")
    print(f"Output path:   {args.output_path}")
    print(f"N samples/task:{args.n_samples}")
    print(f"Target layers: {target_layers}")
    print(f"Spatial tasks: {SPATIAL_TASKS}")
    print(f"Control tasks: {CONTROL_TASKS}")
    print()

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading BAGEL model ...")
    model, tokenizer, new_token_ids = load_bagel_model(args.model_path)
    print()

    # ── Load task data ────────────────────────────────────────────────────────
    def load_task(name):
        path = os.path.join(args.data_dir, f"{name}.json")
        with open(path) as f:
            data = json.load(f)
        return data["examples"][:args.n_samples]

    # ── Collect hidden states ─────────────────────────────────────────────────
    # We collect the LAST token's hidden state for each prompt, since that is
    # the position from which the model would generate — it summarizes the
    # model's representation of the full input.
    # We also collect the mean over all tokens as an alternative.

    spatial_last = {layer: [] for layer in target_layers}
    spatial_mean = {layer: [] for layer in target_layers}
    control_last = {layer: [] for layer in target_layers}
    control_mean = {layer: [] for layer in target_layers}

    for group_name, task_list, accum_last, accum_mean in [
        ("spatial", SPATIAL_TASKS, spatial_last, spatial_mean),
        ("control", CONTROL_TASKS, control_last, control_mean),
    ]:
        for task_name in task_list:
            examples = load_task(task_name)
            print(f"Collecting {group_name}/{task_name} ({len(examples)} examples) ...")

            for ex in tqdm(examples, desc=f"  {task_name}"):
                prompt = f"Q: {ex['input']}\nGive the answer directly with no explanation.\nA:"

                with torch.no_grad():
                    hs = collect_hidden_states(
                        model, tokenizer, new_token_ids, prompt, target_layers
                    )

                for layer_idx, h in hs.items():
                    # h: [seq_len, hidden_dim]
                    accum_last[layer_idx].append(h[-1:].cpu())   # last token
                    accum_mean[layer_idx].append(h.mean(dim=0, keepdim=True).cpu())  # mean

    # ── Compute axes ──────────────────────────────────────────────────────────
    print("\nComputing task axes ...")

    results = {"last_token": {}, "mean_token": {}}

    for method_name, s_accum, c_accum in [
        ("last_token", spatial_last, control_last),
        ("mean_token", spatial_mean, control_mean),
    ]:
        axes = {}
        spatial_centroids = {}
        control_centroids = {}
        cosine_sims = {}
        raw_norms = {}

        for layer_idx in target_layers:
            if not s_accum[layer_idx] or not c_accum[layer_idx]:
                continue

            s_all = torch.cat(s_accum[layer_idx], dim=0)  # [N_spatial, hidden_dim]
            c_all = torch.cat(c_accum[layer_idx], dim=0)  # [N_control, hidden_dim]

            s_centroid = s_all.mean(dim=0)
            c_centroid = c_all.mean(dim=0)

            diff = s_centroid - c_centroid
            norm = diff.norm()
            axis = diff / norm if norm > 0 else diff

            cos_sim = torch.nn.functional.cosine_similarity(
                s_centroid.unsqueeze(0), c_centroid.unsqueeze(0)
            ).item()

            axes[layer_idx] = axis
            spatial_centroids[layer_idx] = s_centroid
            control_centroids[layer_idx] = c_centroid
            cosine_sims[layer_idx] = cos_sim
            raw_norms[layer_idx] = norm.item()

        results[method_name] = {
            "axes": axes,
            "spatial_centroids": spatial_centroids,
            "control_centroids": control_centroids,
            "cosine_similarities": cosine_sims,
            "raw_norms": raw_norms,
        }

    # ── Save ──────────────────────────────────────────────────────────────────
    print(f"\nSaving to {args.output_path} ...")
    torch.save({
        "last_token": results["last_token"],
        "mean_token": results["mean_token"],
        "model_path": args.model_path,
        "n_samples": args.n_samples,
        "spatial_tasks": SPATIAL_TASKS,
        "control_tasks": CONTROL_TASKS,
    }, args.output_path)

    # ── Print summary ─────────────────────────────────────────────────────────
    for method_name in ["last_token", "mean_token"]:
        r = results[method_name]
        print(f"\n{'=' * 72}")
        print(f"  Task Axis Summary — {method_name}")
        print(f"{'=' * 72}")
        print(f"  {'Layer':>5}  {'Cos(S,C)':>10}  {'||axis||':>10}  {'Cos(adj)':>10}")
        print(f"{'-' * 72}")

        sorted_layers = sorted(r["axes"].keys())
        for i, layer_idx in enumerate(sorted_layers):
            cos = r["cosine_similarities"][layer_idx]
            norm = r["raw_norms"][layer_idx]

            if i > 0:
                prev = sorted_layers[i - 1]
                adj_cos = torch.nn.functional.cosine_similarity(
                    r["axes"][layer_idx].unsqueeze(0),
                    r["axes"][prev].unsqueeze(0),
                ).item()
                adj_str = f"{adj_cos:+.4f}"
            else:
                adj_str = "   ---"

            print(f"  {layer_idx:>5}  {cos:>10.4f}  {norm:>10.4f}  {adj_str:>10}")

        print(f"{'-' * 72}")

    # ── Cross-validate: project held-out tasks ────────────────────────────────
    print(f"\n{'=' * 72}")
    print(f"  Cross-validation: project held-out task prompts onto axis")
    print(f"{'=' * 72}")

    holdout_tasks = {
        "spatial": HOLDOUT_SPATIAL,
        "control": HOLDOUT_CONTROL,
    }

    for method_name in ["last_token"]:
        r = results[method_name]
        print(f"\n  Method: {method_name}")

        for task_name in HOLDOUT_SPATIAL + HOLDOUT_CONTROL:
            path = os.path.join(args.data_dir, f"{task_name}.json")
            if not os.path.exists(path):
                continue
            examples = load_task(task_name)[:20]  # small sample
            group = "spatial" if task_name in HOLDOUT_SPATIAL else "control"

            projections = {layer: [] for layer in target_layers}
            for ex in examples:
                prompt = f"Q: {ex['input']}\nGive the answer directly with no explanation.\nA:"
                with torch.no_grad():
                    hs = collect_hidden_states(
                        model, tokenizer, new_token_ids, prompt, target_layers
                    )
                for layer_idx, h in hs.items():
                    if layer_idx in r["axes"]:
                        proj = (h[-1] @ r["axes"][layer_idx]).item()
                        projections[layer_idx].append(proj)

            # Report mean projection (positive = spatial side, negative = control side)
            proj_str = "  ".join(
                f"L{l}:{np.mean(projections[l]):+.2f}"
                for l in sorted(projections.keys())
                if projections[l]
            )
            print(f"    {task_name:<45} ({group:>7})  {proj_str}")

    print(f"\n  (Positive projection = spatial side of axis)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    main()
