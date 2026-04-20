#!/usr/bin/env python3
"""
Janus-Pro-7B Hidden State Intervention Experiment
===================================================
Replicate the key Chameleon findings on Janus-Pro-7B:
1. Baseline accuracy on navigate, boolean_expressions, web_of_lies, variant_A, variant_C
2. Early (L0-7) axis removal intervention
3. L5 single-layer intervention (Chameleon's critical layer)
4. L4 single-layer (Janus equivalent position: L4 = layer 4 of 30)
   Note: Janus has 30 layers vs Chameleon's 32. We test both L5 and
   proportionally-equivalent layers.

Janus-Pro-7B architecture:
  - Language model: LlamaForCausalLM, 30 layers, hidden_dim=4096
  - Vocab: 102400 (text: 0-100016, image: 100017-100594)
  - tie_word_embeddings=False

Usage:
  python run_experiment.py --condition baseline --gpu 0
  python run_experiment.py --condition early --gpu 1
  python run_experiment.py --condition layer_5 --gpu 2
"""

import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import LlamaForCausalLM, LlamaConfig, AutoTokenizer

# ─── Config ───────────────────────────────────────────────────────────────────
JANUS_PATH = "./LLMs/Janus-Pro-7B"
BBH_DIR = "./BIG-Bench-Hard/bbh"
VARIANT_DIR = "./pilot/spatialtask/navigate_variants/data"
OUTPUT_DIR = "./pilot/exp_janus/results"

# Janus image token range
IMAGE_TOKEN_START = 100017
IMAGE_TOKEN_END = 100595  # exclusive
TEXT_TOKEN_END = 100017    # text tokens are 0 to 100016

TASKS = ["navigate", "boolean_expressions", "web_of_lies", "variant_A", "variant_C"]
TASK_GROUP = {
    "navigate": "spatial",
    "variant_A": "spatial",
    "variant_C": "spatial",
    "boolean_expressions": "control",
    "web_of_lies": "control",
}

CONDITION_LAYERS = {
    "baseline": [],
    "early": list(range(0, 8)),       # L0-L7 (same as Chameleon)
    "layer_5": [5],                    # Chameleon's critical layer
    "layer_4": [4],                    # One layer before
    "early_5_7": list(range(5, 8)),   # Just L5-L7 (Chameleon's critical sub-range)
}

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128
COT_PROMPT_TEMPLATE = "Q: {question}\nLet's think step by step.\nA:"


def load_janus_language_model():
    """Load Janus-Pro-7B language model as LlamaForCausalLM."""
    with open(f"{JANUS_PATH}/config.json") as f:
        cfg = json.load(f)
    lm_config = LlamaConfig(**cfg["language_config"])

    # Load weights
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


def compute_text_visual_axis(model):
    """Compute text↔visual axis from embedding matrix."""
    embed = model.model.embed_tokens.weight.data.float()
    vis_embed = embed[IMAGE_TOKEN_START:IMAGE_TOKEN_END]
    txt_embed = embed[:TEXT_TOKEN_END]
    vis_centroid = vis_embed.mean(dim=0)
    txt_centroid = txt_embed.mean(dim=0)
    axis = txt_centroid - vis_centroid
    return axis / axis.norm()


def make_hook_fn(axis_cpu):
    def remove_axis_component(module, input, output):
        # Llama layers return a plain Tensor (not a tuple)
        if isinstance(output, tuple):
            h = output[0]
        else:
            h = output
        ax = axis_cpu.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - proj * ax).to(h.dtype)
        if isinstance(output, tuple):
            return (h_mod,) + output[1:]
        else:
            return h_mod
    return remove_axis_component


def load_task_data(task_name):
    if task_name.startswith("variant_"):
        path = os.path.join(VARIANT_DIR, f"{task_name}.json")
    else:
        path = os.path.join(BBH_DIR, f"{task_name}.json")
    with open(path) as f:
        return json.load(f)["examples"][:MAX_EXAMPLES]


def extract_answer(text, task_name):
    text = text.strip()
    for marker in ["the answer is ", "answer is ", "Answer: ", "answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            return answer.strip().rstrip(".")
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1].rstrip(".") if lines else text


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")
    if pred == tgt or tgt in pred or pred.endswith(tgt):
        return True
    if task_name in ["navigate", "variant_A", "variant_C", "web_of_lies"]:
        for val in ["yes", "no"]:
            if val in pred.split() and val == tgt:
                return True
    if task_name == "boolean_expressions":
        for val in ["true", "false"]:
            if val in pred and val == tgt:
                return True
    return False


def run_task(model, tokenizer, task_name, device):
    examples = load_task_data(task_name)
    correct = 0
    results = []
    for ex in tqdm(examples, desc=f"  {task_name}"):
        prompt = COT_PROMPT_TEMPLATE.format(question=ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen_text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        predicted = extract_answer(gen_text, task_name)
        is_correct = check_answer(predicted, ex["target"], task_name)
        if is_correct:
            correct += 1
        results.append({
            "input": ex["input"][:300], "target": ex["target"],
            "predicted": predicted, "correct": is_correct,
            "gen_text": gen_text[:500],
        })
    return correct / len(examples), results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", required=True, choices=list(CONDITION_LAYERS.keys()))
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    condition = args.condition
    target_layers = CONDITION_LAYERS[condition]

    out_dir = os.path.join(OUTPUT_DIR, condition)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Janus-Pro-7B Experiment: {condition}")
    print(f"Target layers: {target_layers if target_layers else 'none (baseline)'}")
    print("=" * 60)

    print("\nLoading Janus language model...")
    tokenizer = AutoTokenizer.from_pretrained(JANUS_PATH)
    model = load_janus_language_model()
    model = model.to(dtype=torch.bfloat16, device="cuda:0")
    model.eval()
    device = next(model.parameters()).device
    print(f"  Loaded: {model.config.num_hidden_layers} layers, vocab {model.config.vocab_size}")

    # Register hooks
    hooks = []
    if target_layers:
        print("\nComputing text↔visual axis...")
        axis = compute_text_visual_axis(model)
        print(f"  Axis norm: {axis.norm().item():.6f}")
        hook_fn = make_hook_fn(axis)
        for layer_idx in target_layers:
            h = model.model.layers[layer_idx].register_forward_hook(hook_fn)
            hooks.append(h)
        print(f"  {len(hooks)} hooks registered on layers {target_layers}")

    # Run tasks
    summary = {"condition": condition, "target_layers": target_layers,
               "model": "Janus-Pro-7B", "tasks": {}}

    for task_name in TASKS:
        group = TASK_GROUP[task_name]
        print(f"\n--- {task_name} ({group}) ---")
        accuracy, results = run_task(model, tokenizer, task_name, device)
        n_correct = sum(1 for r in results if r["correct"])
        print(f"  Accuracy: {accuracy:.4f} ({n_correct}/{len(results)})")

        summary["tasks"][task_name] = {
            "group": group, "accuracy": accuracy,
            "n_examples": len(results), "n_correct": n_correct,
        }
        with open(os.path.join(out_dir, f"{task_name}_results.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    for h in hooks:
        h.remove()

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    for t, info in summary["tasks"].items():
        print(f"  {t:30s} ({info['group']:8s}): {info['accuracy']:.4f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
