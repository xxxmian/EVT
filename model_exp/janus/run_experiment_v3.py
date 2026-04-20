#!/usr/bin/env python3
"""Janus-Pro-7B intervention v3: GEN-path DiffMean axes + alpha sweep.

Same intervention mechanic as v2 (alpha-scaled projection removal on LLM
layer outputs during text-only BBH inference), but loads the axes computed
from the Generation pathway (VQ-16 codes on real COCO images) saved at
results_v3/layer_axes_gen.pt.

Layer grouping tuned to the proj_ratio profile of gen axes — final (L22-28)
has the lowest proj/h and is the analog of BAGEL's L21-27 final block that
first produced spatial-selective separation.
"""
import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import LlamaForCausalLM, LlamaConfig, AutoTokenizer

JANUS_PATH = "./LLMs/Janus-Pro-7B"
BBH_DIR = "./BIG-Bench-Hard/bbh"
VARIANT_DIR = "./pilot/chameleon/spatialtask/navigate_variants/data"
OUTPUT_DIR = "./pilot/exp_janus/results_v3"
AXES_PATH = "./pilot/exp_janus/results_v3/layer_axes_gen.pt"

TASKS = ["navigate", "boolean_expressions", "web_of_lies", "variant_A", "variant_C"]
TASK_GROUP = {
    "navigate": "spatial", "variant_A": "spatial", "variant_C": "spatial",
    "boolean_expressions": "control", "web_of_lies": "control",
}

CONDITION_LAYERS = {
    "early":   list(range(0, 8)),    # L0-7
    "mid":     list(range(8, 16)),   # L8-15
    "late":    list(range(16, 22)),  # L16-21
    "final":   list(range(22, 29)),  # L22-28 (low proj/h region, analog of BAGEL final)
    "all":     list(range(0, 30)),
}

MAX_EXAMPLES = 250
MAX_NEW_TOKENS = 128
COT_PROMPT_TEMPLATE = "Q: {question}\nLet's think step by step.\nA:"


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


def make_hook_fn(axis_cpu, alpha):
    def hook(module, inp, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        ax = axis_cpu.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + output[1:] if is_tuple else h_mod
    return hook


def load_task_data(task_name):
    path = os.path.join(VARIANT_DIR if task_name.startswith("variant_") else BBH_DIR,
                        f"{task_name}.json")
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
    if not pred:
        return False  # empty-string fix (BAGEL lesson)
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
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--only", default=None)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    condition = args.condition
    alpha = args.alpha
    target_layers = CONDITION_LAYERS[condition]

    cond_dir = f"{condition}_alpha_{alpha:.2f}"
    out_dir = os.path.join(OUTPUT_DIR, cond_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 60)
    print(f"Janus v3 (GEN path): {condition} x alpha={alpha:.2f}")
    print(f"  Target layers: {target_layers}")
    print("=" * 60)

    print("\nLoading Janus language model...")
    tokenizer = AutoTokenizer.from_pretrained(JANUS_PATH)
    model = load_janus_language_model()
    model = model.to(dtype=torch.bfloat16, device="cuda:0")
    model.eval()
    device = next(model.parameters()).device

    print(f"Loading gen-path axes from {AXES_PATH}...")
    axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=True)
    all_axes = axes_data["axes"]

    hooks = []
    for layer_idx in target_layers:
        axis = all_axes[layer_idx]
        h = model.model.layers[layer_idx].register_forward_hook(make_hook_fn(axis, alpha))
        hooks.append(h)
    print(f"  {len(hooks)} hooks registered")

    summary = {"condition": condition, "alpha": alpha, "target_layers": target_layers,
               "model": "Janus-Pro-7B", "axes_source": "gen_path", "tasks": {}}

    tasks_to_run = args.only.split(",") if args.only else TASKS
    for t in TASKS:
        rp = os.path.join(out_dir, f"{t}_results.json")
        if t not in tasks_to_run and os.path.exists(rp):
            r = json.load(open(rp))
            n_corr = sum(1 for x in r if x["correct"])
            summary["tasks"][t] = {"group": TASK_GROUP[t], "accuracy": n_corr/len(r),
                                   "n_examples": len(r), "n_correct": n_corr}

    for task_name in tasks_to_run:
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
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
