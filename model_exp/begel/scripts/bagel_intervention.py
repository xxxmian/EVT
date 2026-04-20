#!/usr/bin/env python3
"""
Hidden State Intervention on BAGEL.

Removes the text-visual axis component from hidden states at specified
transformer layers via forward hooks, then measures accuracy impact.

Two hook positions are tested:
  - "layer": after the full Qwen2MoTDecoderLayer (post-residual, shared + expert)
  - "attn":  after self-attention output only (shared across Und/Gen experts)

Usage:
  python bagel_intervention.py \
      --model_path /path/to/BAGEL-7B-MoT \
      --axis_path bagel_axis.pt \
      --tasks navigate,boolean_expressions,web_of_lies \
      --intervention_layers 0-7

  python bagel_intervention.py \
      --model_path /path/to/BAGEL-7B-MoT \
      --axis_path bagel_axis.pt \
      --tasks navigate,boolean_expressions \
      --intervention_layers 3-7 \
      --hook_position attn
"""

import os
import sys
import json
import argparse
import re
import torch
import numpy as np
from scipy import stats
from tqdm import tqdm

# Add the BAGEL repo to path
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


# ─── Task metadata ───────────────────────────────────────────────────────────
TASK_META = {
    "navigate":                              {"answer_type": "yesno",       "chance": 50.0, "group": "spatial"},
    "web_of_lies":                           {"answer_type": "yesno",       "chance": 50.0, "group": "spatial"},
    "sports_understanding":                  {"answer_type": "yesno",       "chance": 50.0, "group": "grayzone"},
    "boolean_expressions":                   {"answer_type": "truefalse",   "chance": 50.0, "group": "control"},
    "causal_judgement":                      {"answer_type": "yesno",       "chance": 50.0, "group": "grayzone"},
    "geometric_shapes":                      {"answer_type": "multichoice", "chance": 9.1,  "group": "spatial"},
    "date_understanding":                    {"answer_type": "multichoice", "chance": 16.7, "group": "grayzone"},
    "disambiguation_qa":                     {"answer_type": "multichoice", "chance": 33.3, "group": "grayzone"},
    "hyperbaton":                            {"answer_type": "multichoice", "chance": 50.0, "group": "control"},
    "logical_deduction_three_objects":        {"answer_type": "multichoice", "chance": 33.3, "group": "control"},
    "logical_deduction_five_objects":         {"answer_type": "multichoice", "chance": 20.0, "group": "control"},
    "logical_deduction_seven_objects":        {"answer_type": "multichoice", "chance": 14.3, "group": "control"},
    "movie_recommendation":                  {"answer_type": "multichoice", "chance": 20.0, "group": "grayzone"},
    "ruin_names":                            {"answer_type": "multichoice", "chance": 25.0, "group": "grayzone"},
    "salient_translation_error_detection":   {"answer_type": "multichoice", "chance": 16.7, "group": "grayzone"},
    "snarks":                                {"answer_type": "multichoice", "chance": 50.0, "group": "grayzone"},
    "temporal_sequences":                    {"answer_type": "multichoice", "chance": 25.0, "group": "grayzone"},
    "reasoning_about_colored_objects":       {"answer_type": "multichoice", "chance": 5.6,  "group": "spatial"},
    "penguins_in_a_table":                   {"answer_type": "multichoice", "chance": 20.0, "group": "grayzone"},
    "tracking_shuffled_objects_three_objects":{"answer_type": "multichoice", "chance": 33.3, "group": "spatial"},
    "tracking_shuffled_objects_five_objects": {"answer_type": "multichoice", "chance": 20.0, "group": "spatial"},
    "tracking_shuffled_objects_seven_objects":{"answer_type": "multichoice", "chance": 14.3, "group": "spatial"},
    "multistep_arithmetic_two":              {"answer_type": "numeric",     "chance": 0.0,  "group": "control"},
    "object_counting":                       {"answer_type": "numeric",     "chance": 0.0,  "group": "grayzone"},
    "dyck_languages":                        {"answer_type": "freeform",    "chance": 0.0,  "group": "control"},
    "word_sorting":                          {"answer_type": "freeform",    "chance": 0.0,  "group": "control"},
    "formal_fallacies":                      {"answer_type": "freeform",    "chance": 50.0, "group": "control"},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hidden state intervention on BAGEL."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--axis_path", type=str, default="bagel_axis.pt")
    parser.add_argument(
        "--data_dir", type=str,
        default="./BIG-Bench-Hard/bbh",
    )
    parser.add_argument(
        "--tasks", type=str,
        default="navigate,boolean_expressions,web_of_lies",
    )
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument(
        "--intervention_layers", type=str, default="0-7",
        help="Layer range, e.g. '0-7' or '3-7' or '0,2,4,6'",
    )
    parser.add_argument(
        "--hook_position", type=str, default="layer",
        choices=["layer", "attn"],
        help="Where to register hooks: 'layer' (full decoder layer) or 'attn' (self-attention only)",
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0,
        help="Scaling factor for axis projection removal (1.0 = full removal, 0.0 = no intervention)",
    )
    parser.add_argument("--output_path", type=str, default="bagel_intervention_results.json")
    return parser.parse_args()


def parse_layer_spec(spec):
    """Parse layer specification like '0-7', '3-7', '0,2,4,6'."""
    if "-" in spec and "," not in spec:
        start, end = spec.split("-")
        return list(range(int(start), int(end) + 1))
    return [int(x.strip()) for x in spec.split(",")]


def load_bagel_model(model_path):
    """Load BAGEL model following the official loading procedure."""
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
        visual_gen=False,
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

    print("  Loading weights & dispatching to GPU ...")
    device_map = infer_auto_device_map(
        model,
        max_memory={i: "80GiB" for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )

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
    return model, tokenizer, new_token_ids


# ─── Intervention hooks ──────────────────────────────────────────────────────

def make_layer_hook(axis, alpha=1.0):
    """Hook for Qwen2MoTDecoderLayer output.

    The layer returns (packed_query_sequence, past_key_values).
    packed_query_sequence shape: [seq_len, hidden_dim] (no batch dim, packed format).
    We remove `alpha` fraction of the axis component:
        h' = h - alpha * (h . axis) * axis
    alpha=1.0: full removal; alpha=0.0: no intervention; alpha=0.5: half removal.
    """
    def hook_fn(module, input, output):
        hidden = output[0]  # [seq_len, hidden_dim]
        ax = axis.to(hidden.device, dtype=hidden.dtype)
        projection = (hidden.float() @ ax.float()).unsqueeze(-1) * ax.float().unsqueeze(0)
        hidden_modified = hidden.float() - alpha * projection
        hidden_modified = hidden_modified.to(hidden.dtype)
        return (hidden_modified, output[1])
    return hook_fn


def make_attn_hook(axis, alpha=1.0):
    """Hook for PackedAttentionMoT output (self-attention, shared across experts)."""
    def hook_fn(module, input, output):
        hidden = output[0]  # [seq_len, hidden_dim]
        ax = axis.to(hidden.device, dtype=hidden.dtype)
        projection = (hidden.float() @ ax.float()).unsqueeze(-1) * ax.float().unsqueeze(0)
        hidden_modified = hidden.float() - alpha * projection
        hidden_modified = hidden_modified.to(hidden.dtype)
        return (hidden_modified, output[1])
    return hook_fn


def register_hooks(model, axes, intervention_layers, hook_position, alpha=1.0):
    """Register intervention hooks on the specified layers.

    Returns list of hook handles for later removal.
    """
    handles = []
    layers = model.language_model.model.layers

    for layer_idx in intervention_layers:
        if layer_idx >= len(layers):
            print(f"  [WARN] Layer {layer_idx} does not exist (model has {len(layers)} layers), skipping.")
            continue

        # Use the axis for this layer, or the closest available
        if layer_idx in axes:
            axis = axes[layer_idx]
        else:
            available = sorted(axes.keys())
            closest = min(available, key=lambda x: abs(x - layer_idx))
            axis = axes[closest]
            print(f"  [INFO] No axis for layer {layer_idx}, using layer {closest}")

        if hook_position == "layer":
            hook_fn = make_layer_hook(axis, alpha=alpha)
            h = layers[layer_idx].register_forward_hook(hook_fn)
        elif hook_position == "attn":
            hook_fn = make_attn_hook(axis, alpha=alpha)
            h = layers[layer_idx].self_attn.register_forward_hook(hook_fn)

        handles.append(h)

    return handles


def remove_hooks(handles):
    for h in handles:
        h.remove()


# ─── Answer extraction (same as baseline eval) ───────────────────────────────

def extract_answer(text, answer_type):
    """Extract the predicted answer from generated text."""
    text = text.strip()
    if not text:
        return ""

    text_lower = text.lower()
    for marker in ["the answer is ", "answer is ", "answer: ", "therefore, ", "so, ", "thus, "]:
        idx = text_lower.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in tail:
                    tail = tail[:tail.index(sep)]
            tail = tail.strip().rstrip(".")
            if tail:
                return _extract_typed(tail, answer_type)

    return _extract_typed(text, answer_type)


def _extract_typed(text, answer_type):
    text = text.strip()
    if not text:
        return ""

    if answer_type == "yesno":
        text_lower = text.lower()
        yes_pos = text_lower.rfind("yes")
        no_pos = text_lower.rfind("no")
        if yes_pos == -1 and no_pos == -1:
            return text.split("\n")[0].strip()
        if yes_pos == -1:
            return "No"
        if no_pos == -1:
            return "Yes"
        return "Yes" if yes_pos > no_pos else "No"

    if answer_type == "truefalse":
        text_lower = text.lower()
        true_pos = text_lower.rfind("true")
        false_pos = text_lower.rfind("false")
        if true_pos == -1 and false_pos == -1:
            return text.split("\n")[0].strip()
        if true_pos == -1:
            return "False"
        if false_pos == -1:
            return "True"
        return "True" if true_pos > false_pos else "False"

    if answer_type == "multichoice":
        matches = list(re.finditer(r'\(([A-K])\)', text))
        if matches:
            return f"({matches[-1].group(1)})"
        matches = list(re.finditer(r'\b([A-K])\b', text))
        if matches:
            return f"({matches[-1].group(1)})"
        return text.split("\n")[0].strip()

    if answer_type == "numeric":
        matches = list(re.finditer(r'-?\d+', text))
        if matches:
            return matches[-1].group(0)
        return text.split("\n")[0].strip()

    return text.split("\n")[0].strip().rstrip(".")


def check_answer(predicted, target, answer_type):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    # CRITICAL: empty prediction is never correct (previous bug: "" in "(A)" == True)
    if not pred or not tgt:
        return False

    if pred == tgt:
        return True

    if answer_type in ("yesno", "truefalse"):
        return pred == tgt

    if answer_type == "multichoice":
        pred_letter = re.search(r'[a-k]', pred)
        tgt_letter = re.search(r'[a-k]', tgt)
        if pred_letter and tgt_letter:
            return pred_letter.group(0) == tgt_letter.group(0)
        return False  # no letter found → wrong

    if answer_type == "numeric":
        pred_num = re.search(r'-?\d+', pred)
        tgt_num = re.search(r'-?\d+', tgt)
        if pred_num and tgt_num:
            return pred_num.group(0) == tgt_num.group(0)
        return False

    # freeform: require meaningful substring match (both sides non-empty, already checked)
    if tgt in pred or pred in tgt:
        return True

    return False


# ─── Inference ────────────────────────────────────────────────────────────────

def run_inference(model, tokenizer, new_token_ids, examples, answer_type, desc=""):
    """Run inference on examples and return per-example results."""
    results = []
    correct = 0

    for ex in tqdm(examples, desc=desc):
        prompt = (
            f"Q: {ex['input']}\n"
            f"Give the answer directly with no explanation.\n"
            f"A:"
        )

        try:
            output = model.chat(
                tokenizer=tokenizer,
                new_token_ids=new_token_ids,
                image_transform=None,
                images=[],
                prompt=prompt,
                max_length=50,
                do_sample=False,
                temperature=1.0,
            )
        except Exception as e:
            output = f"[ERROR: {e}]"

        predicted = extract_answer(output, answer_type)
        is_correct = check_answer(predicted, ex["target"], answer_type)
        if is_correct:
            correct += 1

        results.append({
            "target": ex["target"],
            "raw_output": output,
            "predicted": predicted,
            "correct": is_correct,
        })

    return correct, results


# ─── Statistical tests ───────────────────────────────────────────────────────

def mcnemar_test(baseline_results, intervention_results):
    """McNemar's test for paired nominal data."""
    n = len(baseline_results)
    # b: baseline correct, intervention wrong
    # c: baseline wrong, intervention correct
    b = sum(1 for br, ir in zip(baseline_results, intervention_results)
            if br["correct"] and not ir["correct"])
    c = sum(1 for br, ir in zip(baseline_results, intervention_results)
            if not br["correct"] and ir["correct"])

    if b + c == 0:
        return 1.0, b, c

    # McNemar's chi-squared (with continuity correction)
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1 - stats.chi2.cdf(chi2, df=1)
    return p_value, b, c


def double_dissociation_test(task_results):
    """Compute double dissociation z-score between spatial and control groups."""
    spatial_drops = []
    control_drops = []

    for task_name, tr in task_results.items():
        group = TASK_META.get(task_name, {}).get("group", "grayzone")
        n = tr["n"]
        if n == 0:
            continue
        drop = (tr["baseline_acc"] - tr["intervention_acc"]) / 100.0
        se = np.sqrt(tr["baseline_acc"] / 100 * (1 - tr["baseline_acc"] / 100) / n +
                     tr["intervention_acc"] / 100 * (1 - tr["intervention_acc"] / 100) / n)

        if group == "spatial":
            spatial_drops.append((drop, se, task_name))
        elif group == "control":
            control_drops.append((drop, se, task_name))

    if not spatial_drops or not control_drops:
        return None

    # Average drops and pooled SEs
    avg_spatial = np.mean([d for d, _, _ in spatial_drops])
    avg_control = np.mean([d for d, _, _ in control_drops])
    se_spatial = np.sqrt(np.mean([se ** 2 for _, se, _ in spatial_drops]))
    se_control = np.sqrt(np.mean([se ** 2 for _, se, _ in control_drops]))
    se_pooled = np.sqrt(se_spatial ** 2 + se_control ** 2)

    if se_pooled == 0:
        return None

    z = (avg_spatial - avg_control) / se_pooled
    p = 1 - stats.norm.cdf(z)

    return {
        "z": round(z, 4),
        "p": round(p, 6),
        "avg_spatial_drop": round(avg_spatial * 100, 2),
        "avg_control_drop": round(avg_control * 100, 2),
        "spatial_tasks": [(t, round(d * 100, 2)) for d, _, t in spatial_drops],
        "control_tasks": [(t, round(d * 100, 2)) for d, _, t in control_drops],
    }


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    task_names = [t.strip() for t in args.tasks.split(",")]
    intervention_layers = parse_layer_spec(args.intervention_layers)

    print(f"Model path:          {args.model_path}")
    print(f"Axis path:           {args.axis_path}")
    print(f"Tasks:               {task_names}")
    print(f"N samples:           {args.n_samples}")
    print(f"Intervention layers: {intervention_layers}")
    print(f"Hook position:       {args.hook_position}")
    print(f"Alpha:               {args.alpha}")
    print(f"Output path:         {args.output_path}")
    print()

    # ── Load axis ─────────────────────────────────────────────────────────────
    print("Loading axis file ...")
    axis_data = torch.load(args.axis_path, map_location="cpu")
    axes = axis_data["axes"]
    print(f"  Available axis layers: {sorted(axes.keys())}")
    print()

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading BAGEL model ...")
    model, tokenizer, new_token_ids = load_bagel_model(args.model_path)
    n_layers = len(model.language_model.model.layers)
    print(f"  Model has {n_layers} layers")
    print()

    # ── Load task data ────────────────────────────────────────────────────────
    task_data = {}
    for task_name in task_names:
        path = os.path.join(args.data_dir, f"{task_name}.json")
        if not os.path.exists(path):
            print(f"  [WARN] Task file not found: {path}, skipping.")
            continue
        with open(path) as f:
            data = json.load(f)
        examples = data["examples"][: args.n_samples]
        task_data[task_name] = examples
        meta = TASK_META.get(task_name, {"answer_type": "freeform", "group": "?"})
        print(f"  {task_name}: {len(examples)} examples (type={meta.get('answer_type', '?')}, group={meta.get('group', '?')})")
    print()

    # ── Run experiments ───────────────────────────────────────────────────────
    task_results = {}

    for task_name, examples in task_data.items():
        meta = TASK_META.get(task_name, {"answer_type": "freeform", "chance": 0.0, "group": "?"})
        answer_type = meta["answer_type"]

        print(f"{'=' * 60}")
        print(f"Task: {task_name} ({len(examples)} examples)")
        print(f"{'=' * 60}")

        # Phase A: Baseline (no hooks)
        print("  Phase A: Baseline ...")
        with torch.no_grad():
            baseline_correct, baseline_results = run_inference(
                model, tokenizer, new_token_ids, examples, answer_type,
                desc=f"    baseline/{task_name}",
            )
        baseline_acc = baseline_correct / len(examples) * 100
        print(f"    Baseline: {baseline_correct}/{len(examples)} = {baseline_acc:.1f}%")

        # Phase B: Intervention (with hooks)
        print(f"  Phase B: Intervention (layers {intervention_layers}, position={args.hook_position}, alpha={args.alpha}) ...")
        handles = register_hooks(model, axes, intervention_layers, args.hook_position, alpha=args.alpha)
        try:
            with torch.no_grad():
                interv_correct, interv_results = run_inference(
                    model, tokenizer, new_token_ids, examples, answer_type,
                    desc=f"    interv/{task_name}",
                )
        finally:
            remove_hooks(handles)

        interv_acc = interv_correct / len(examples) * 100
        drop = baseline_acc - interv_acc
        print(f"    Intervention: {interv_correct}/{len(examples)} = {interv_acc:.1f}%")
        print(f"    Drop: {drop:+.1f}pp")

        # McNemar's test
        p_value, b, c = mcnemar_test(baseline_results, interv_results)
        print(f"    McNemar's test: p={p_value:.4f} (b={b}, c={c})")
        print()

        task_results[task_name] = {
            "n": len(examples),
            "group": meta.get("group", "?"),
            "chance": meta["chance"],
            "baseline_correct": baseline_correct,
            "baseline_acc": round(baseline_acc, 1),
            "intervention_correct": interv_correct,
            "intervention_acc": round(interv_acc, 1),
            "drop": round(drop, 1),
            "mcnemar_p": round(p_value, 6),
            "mcnemar_b": b,
            "mcnemar_c": c,
            "baseline_per_example": baseline_results,
            "intervention_per_example": interv_results,
        }

    # ── Double dissociation ───────────────────────────────────────────────────
    dd = double_dissociation_test(task_results)

    # ── Save results ──────────────────────────────────────────────────────────
    print(f"Saving results to {args.output_path} ...")
    save_data = {
        "config": {
            "model_path": args.model_path,
            "axis_path": args.axis_path,
            "intervention_layers": intervention_layers,
            "hook_position": args.hook_position,
            "alpha": args.alpha,
            "n_samples": args.n_samples,
        },
        "tasks": {
            k: {key: v for key, v in val.items()
                if key not in ("baseline_per_example", "intervention_per_example")}
            for k, val in task_results.items()
        },
        "double_dissociation": dd,
        "per_example": {
            k: {
                "baseline": val["baseline_per_example"],
                "intervention": val["intervention_per_example"],
            }
            for k, val in task_results.items()
        },
    }
    with open(args.output_path, "w") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    # ── Print summary table ───────────────────────────────────────────────────
    print()
    print("=" * 90)
    print(f"  {'Task':<40} {'Group':<10} {'Base%':>6} {'Intv%':>6} {'Drop':>7} {'p-value':>8}")
    print("-" * 90)

    for task_name in task_names:
        if task_name not in task_results:
            continue
        r = task_results[task_name]
        print(
            f"  {task_name:<40} {r['group']:<10} "
            f"{r['baseline_acc']:>5.1f}% {r['intervention_acc']:>5.1f}% "
            f"{r['drop']:>+6.1f}pp {r['mcnemar_p']:>8.4f}"
        )

    print("-" * 90)

    if dd:
        print(f"  Double dissociation: z={dd['z']:.4f}, p={dd['p']:.6f}")
        print(f"    Spatial avg drop:  {dd['avg_spatial_drop']:+.2f}pp")
        print(f"    Control avg drop:  {dd['avg_control_drop']:+.2f}pp")
        for t, d in dd["spatial_tasks"]:
            print(f"      {t}: {d:+.2f}pp")
        print(f"    ---")
        for t, d in dd["control_tasks"]:
            print(f"      {t}: {d:+.2f}pp")
    else:
        print("  Double dissociation: insufficient data (need both spatial and control tasks)")

    print(f"\n  Hook position: {args.hook_position}")
    print(f"  Intervention layers: {intervention_layers}")
    print(f"  Results saved to: {args.output_path}")
    print("=" * 90)


if __name__ == "__main__":
    main()
