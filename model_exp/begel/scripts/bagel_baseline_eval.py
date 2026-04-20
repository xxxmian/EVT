#!/usr/bin/env python3
"""
BAGEL Baseline Evaluation on BIG-Bench Hard tasks.

Evaluates BAGEL's text-only accuracy on all BBH tasks to determine which
tasks are viable for hidden-state intervention experiments.

Usage:
  python bagel_baseline_eval.py \
      --model_path /path/to/BAGEL-7B-MoT \
      --data_dir /path/to/BIG-Bench-Hard/bbh \
      --n_samples 250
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
# answer_type: "yesno", "truefalse", "multichoice", "numeric", "freeform"
TASK_META = {
    "navigate":                              {"answer_type": "yesno",       "chance": 50.0},
    "web_of_lies":                           {"answer_type": "yesno",       "chance": 50.0},
    "sports_understanding":                  {"answer_type": "yesno",       "chance": 50.0},
    "boolean_expressions":                   {"answer_type": "truefalse",   "chance": 50.0},
    "causal_judgement":                       {"answer_type": "yesno",       "chance": 50.0},
    "geometric_shapes":                      {"answer_type": "multichoice", "chance": 9.1},
    "date_understanding":                    {"answer_type": "multichoice", "chance": 16.7},
    "disambiguation_qa":                     {"answer_type": "multichoice", "chance": 33.3},
    "hyperbaton":                            {"answer_type": "multichoice", "chance": 50.0},
    "logical_deduction_three_objects":        {"answer_type": "multichoice", "chance": 33.3},
    "logical_deduction_five_objects":         {"answer_type": "multichoice", "chance": 20.0},
    "logical_deduction_seven_objects":        {"answer_type": "multichoice", "chance": 14.3},
    "movie_recommendation":                  {"answer_type": "multichoice", "chance": 20.0},
    "ruin_names":                            {"answer_type": "multichoice", "chance": 25.0},
    "salient_translation_error_detection":   {"answer_type": "multichoice", "chance": 16.7},
    "snarks":                                {"answer_type": "multichoice", "chance": 50.0},
    "temporal_sequences":                    {"answer_type": "multichoice", "chance": 25.0},
    "reasoning_about_colored_objects":        {"answer_type": "multichoice", "chance": 5.6},
    "penguins_in_a_table":                   {"answer_type": "multichoice", "chance": 20.0},
    "tracking_shuffled_objects_three_objects":{"answer_type": "multichoice", "chance": 33.3},
    "tracking_shuffled_objects_five_objects": {"answer_type": "multichoice", "chance": 20.0},
    "tracking_shuffled_objects_seven_objects":{"answer_type": "multichoice", "chance": 14.3},
    "multistep_arithmetic_two":              {"answer_type": "numeric",     "chance": 0.0},
    "object_counting":                       {"answer_type": "numeric",     "chance": 0.0},
    "dyck_languages":                        {"answer_type": "freeform",    "chance": 0.0},
    "word_sorting":                          {"answer_type": "freeform",    "chance": 0.0},
    "formal_fallacies":                      {"answer_type": "freeform",    "chance": 50.0},
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate BAGEL baseline on BIG-Bench Hard tasks."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument(
        "--data_dir", type=str,
        default="./BIG-Bench-Hard/bbh",
    )
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--output_path", type=str, default="bagel_baseline_results.json")
    return parser.parse_args()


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

    vit_transform = ImageTransform(980, 224, 14)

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
    return model, tokenizer, new_token_ids, vit_transform


def extract_answer(text, answer_type, target):
    """Extract the predicted answer from generated text.

    Strategy: if the output is short (likely a direct answer), use it directly.
    If long (model is reasoning), look for conclusion markers like "the answer is",
    "so the answer", etc. and extract from there. Otherwise use the LAST occurrence
    of the answer keyword (model typically concludes at the end).
    """
    text = text.strip()
    if not text:
        return ""

    # First try: look for explicit answer markers (works for verbose outputs)
    text_lower = text.lower()
    for marker in ["the answer is ", "answer is ", "answer: ", "therefore, ", "so, ", "thus, "]:
        idx = text_lower.rfind(marker)
        if idx != -1:
            tail = text[idx + len(marker):].strip()
            # Take first line/sentence from the marker
            for sep in ["\n", ".", ","]:
                if sep in tail:
                    tail = tail[:tail.index(sep)]
            tail = tail.strip().rstrip(".")
            if tail:
                # Re-parse this short tail with the appropriate type
                return _extract_typed(tail, answer_type)

    # Fallback: type-specific extraction
    return _extract_typed(text, answer_type)


def _extract_typed(text, answer_type):
    """Type-specific answer extraction, preferring the LAST occurrence."""
    text = text.strip()
    if not text:
        return ""

    if answer_type == "yesno":
        text_lower = text.lower()
        # Use LAST occurrence (model concludes at the end)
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
        # Use LAST (A)/(B)/... match
        matches = list(re.finditer(r'\(([A-K])\)', text))
        if matches:
            return f"({matches[-1].group(1)})"
        matches = list(re.finditer(r'\b([A-K])\b', text))
        if matches:
            return f"({matches[-1].group(1)})"
        return text.split("\n")[0].strip()

    if answer_type == "numeric":
        # Use LAST number match
        matches = list(re.finditer(r'-?\d+', text))
        if matches:
            return matches[-1].group(0)
        return text.split("\n")[0].strip()

    # freeform: return first line
    return text.split("\n")[0].strip().rstrip(".")


def check_answer(predicted, target, answer_type):
    """Check if predicted answer matches target."""
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    # CRITICAL: empty prediction is never correct
    if not pred or not tgt:
        return False

    if pred == tgt:
        return True

    if answer_type in ("yesno", "truefalse"):
        return pred == tgt

    if answer_type == "multichoice":
        # Normalize: "(b)" == "(B)" == "B" == "b"
        pred_letter = re.search(r'[a-k]', pred)
        tgt_letter = re.search(r'[a-k]', tgt)
        if pred_letter and tgt_letter:
            return pred_letter.group(0) == tgt_letter.group(0)
        return False

    if answer_type == "numeric":
        pred_num = re.search(r'-?\d+', pred)
        tgt_num = re.search(r'-?\d+', tgt)
        if pred_num and tgt_num:
            return pred_num.group(0) == tgt_num.group(0)
        return False

    # Freeform: exact match or containment (both non-empty, already checked)
    if tgt in pred or pred in tgt:
        return True

    return False


def run_task(model, tokenizer, new_token_ids, task_name, examples, answer_type):
    """Run inference on a single task."""
    results = []
    correct = 0

    for ex in tqdm(examples, desc=f"  {task_name}"):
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

        predicted = extract_answer(output, answer_type, ex["target"])
        is_correct = check_answer(predicted, ex["target"], answer_type)
        if is_correct:
            correct += 1

        results.append({
            "input": ex["input"][:200],  # truncate for storage
            "target": ex["target"],
            "raw_output": output,
            "predicted": predicted,
            "correct": is_correct,
        })

    return correct, results


def main():
    args = parse_args()

    print(f"Model path:  {args.model_path}")
    print(f"Data dir:    {args.data_dir}")
    print(f"N samples:   {args.n_samples}")
    print(f"Output path: {args.output_path}")
    print()

    # ── Load model ────────────────────────────────────────────────────────────
    print("Loading BAGEL model ...")
    model, tokenizer, new_token_ids, vit_transform = load_bagel_model(args.model_path)
    print()

    # ── Discover tasks ────────────────────────────────────────────────────────
    task_files = sorted([
        f[:-5] for f in os.listdir(args.data_dir)
        if f.endswith(".json") and f != "README.md"
    ])
    print(f"Found {len(task_files)} tasks: {', '.join(task_files)}")
    print()

    # ── Evaluate each task ────────────────────────────────────────────────────
    all_results = {}

    for task_name in task_files:
        path = os.path.join(args.data_dir, f"{task_name}.json")
        with open(path) as f:
            data = json.load(f)
        examples = data["examples"][: args.n_samples]

        meta = TASK_META.get(task_name, {"answer_type": "freeform", "chance": 0.0})
        answer_type = meta["answer_type"]
        chance = meta["chance"]

        print(f"Evaluating: {task_name} ({len(examples)} examples, type={answer_type})")

        with torch.no_grad():
            n_correct, results = run_task(
                model, tokenizer, new_token_ids, task_name, examples, answer_type
            )

        accuracy = n_correct / len(examples) * 100
        n = len(examples)

        # Binomial test: is accuracy significantly above chance?
        if chance > 0:
            binom_result = stats.binomtest(n_correct, n, chance / 100, alternative="greater")
            p_value = binom_result.pvalue
        else:
            p_value = 0.0 if n_correct > 0 else 1.0

        viable = accuracy > chance and p_value < 0.05
        if accuracy > 95:
            viable_str = "Ceiling"
        elif accuracy <= chance:
            viable_str = "No (<=chance)"
        elif p_value >= 0.05:
            viable_str = "No (p>=0.05)"
        else:
            viable_str = "Yes"

        all_results[task_name] = {
            "n": n,
            "n_correct": n_correct,
            "accuracy": round(accuracy, 1),
            "chance": chance,
            "p_value": round(p_value, 6),
            "viable": viable_str,
            "answer_type": answer_type,
            "per_example": results,
        }

        print(f"  -> {n_correct}/{n} = {accuracy:.1f}% (chance={chance}%, p={p_value:.4f}, {viable_str})")
        print()

    # ── Save results ──────────────────────────────────────────────────────────
    print(f"Saving results to {args.output_path} ...")
    with open(args.output_path, "w") as f:
        json.dump({
            "model_path": args.model_path,
            "n_samples": args.n_samples,
            "tasks": {
                k: {key: v for key, v in val.items() if key != "per_example"}
                for k, val in all_results.items()
            },
            "per_example": {
                k: val["per_example"] for k, val in all_results.items()
            },
        }, f, indent=2, ensure_ascii=False)

    # ── Print summary table ───────────────────────────────────────────────────
    print()
    print("=" * 95)
    print(f"  {'Task':<45} {'N':>4}  {'Acc%':>6}  {'Chance':>6}  {'p-value':>8}  {'Viable?':>14}")
    print("-" * 95)

    sorted_tasks = sorted(all_results.keys(), key=lambda t: -all_results[t]["accuracy"])
    for task_name in sorted_tasks:
        r = all_results[task_name]
        print(
            f"  {task_name:<45} {r['n']:>4}  {r['accuracy']:>5.1f}%  {r['chance']:>5.1f}%  "
            f"{r['p_value']:>8.4f}  {r['viable']:>14}"
        )

    print("-" * 95)

    viable_tasks = [t for t, r in all_results.items() if r["viable"] == "Yes"]
    ceiling_tasks = [t for t, r in all_results.items() if r["viable"] == "Ceiling"]
    bad_tasks = [t for t, r in all_results.items() if r["viable"].startswith("No")]

    print(f"  Viable for intervention: {len(viable_tasks)} tasks")
    print(f"  At ceiling (>95%):       {len(ceiling_tasks)} tasks")
    print(f"  Not viable:              {len(bad_tasks)} tasks")
    print(f"  Results saved to: {args.output_path}")
    print("=" * 95)


if __name__ == "__main__":
    main()
