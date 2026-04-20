"""
Janus-Pro-7B: baseline + final intervention on 7-task spatial→logic spectrum.
Uses Gen-path (VQ-16) per-layer DiffMean axes with alpha=0.70.
Intervention on final layers L22-28.

Usage:
    python run_janus_spectrum.py --n_samples 250
"""
import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from transformers import LlamaForCausalLM, LlamaConfig, AutoTokenizer

JANUS_PATH = "./LLMs/Janus-Pro-7B"
AXES_PATH = "./pilot/exp_janus/results_v3/layer_axes_gen.pt"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TARGET_LAYERS = list(range(22, 29))  # L22-28 (final)
ALPHA = 0.70
MAX_NEW_TOKENS = 128

# ─── Tasks ──────────────────────────────────────────────────────────────────
TASK_ORDER = [
    "navigate", "relative_position", "reasoning_about_colored_objects",
    "temporal_simple", "date_understanding", "causal_judgement",
    "boolean_expressions",
]

SPATIAL_SCORES = {
    "navigate": 5, "relative_position": 4,
    "reasoning_about_colored_objects": 3, "temporal_simple": 2,
    "date_understanding": 1.5, "causal_judgement": 1, "boolean_expressions": 0,
}

SHORT_NAMES = {
    "navigate": "navigate", "relative_position": "relative_pos",
    "reasoning_about_colored_objects": "colored_obj", "temporal_simple": "temporal",
    "date_understanding": "date", "causal_judgement": "causal",
    "boolean_expressions": "boolean",
}

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "relative_position": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/relative_position.jsonl"),
    "reasoning_about_colored_objects": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/reasoning_about_colored_objects.json"),
    "temporal_simple": os.path.join(DATA_ROOT, "pilot/collect_data/data/gradient_tasks/temporal_simple.jsonl"),
    "date_understanding": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/date_understanding.json"),
    "causal_judgement": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/causal_judgement.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
}


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = data["examples"]
    else:
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    """0-shot CoT prompt (matching other spectrum scripts)."""
    if task_name in ("relative_position", "temporal_simple"):
        return f"Q: {test_input}\nAnswer with True or False. Let's think step by step.\nA:"
    return f"Q: {test_input}\nLet's think step by step.\nA:"


def extract_answer_raw(text):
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
        return False
    if pred == tgt or tgt in pred or pred.endswith(tgt):
        return True

    # Multi-choice
    if task_name in ("reasoning_about_colored_objects", "date_understanding"):
        m = re.search(r'\(([A-Z])\)', target)
        if m:
            letter = m.group(1).lower()
            if f"({letter})" in pred or pred.startswith(letter):
                return True
        return False

    # Yes/No
    if task_name in ("navigate", "causal_judgement"):
        if "yes" in pred and tgt == "yes":
            return True
        if "no" in pred and tgt == "no":
            return True

    # True/False (also accept Yes/No equivalence)
    if task_name in ("relative_position", "temporal_simple", "boolean_expressions"):
        if "true" in pred and tgt == "true":
            return True
        if "false" in pred and tgt == "false":
            return True
        if "yes" in pred and tgt == "true":
            return True
        if "no" in pred and tgt == "false":
            return True

    return False


# ─── Model loading ─────────────────────────────────────────────────────────

def load_janus_language_model():
    """Load only the language model weights from Janus-Pro-7B."""
    print("  Loading Janus-Pro-7B language model...")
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
    del state_dict
    model = model.to(dtype=torch.bfloat16, device="cuda:0")
    model.eval()
    print(f"  Loaded: {lm_config.num_hidden_layers} layers, hidden={lm_config.hidden_size}")
    return model


# ─── Intervention hooks ────────────────────────────────────────────────────

def make_hook_fn(axis_cpu, alpha):
    def hook(module, inp, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        ax = axis_cpu.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + output[1:] if is_tuple else h_mod
    return hook


# ─── Evaluation ────────────────────────────────────────────────────────────

def eval_all_tasks(model, tokenizer, n_samples, condition_name):
    device = next(model.parameters()).device
    results = {}
    for task_name in TASK_ORDER:
        examples = load_task_data(task_name, n_samples)
        correct = 0
        for ex in tqdm(examples, desc=f"  {SHORT_NAMES[task_name]} ({condition_name})"):
            prompt = build_prompt(task_name, ex["input"])
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
            pred = extract_answer_raw(gen)
            if check_answer(pred, ex["target"], task_name):
                correct += 1
        n = len(examples)
        results[task_name] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    model = load_janus_language_model()
    tokenizer = AutoTokenizer.from_pretrained(JANUS_PATH)

    print(f"\nLoading per-layer axes from {AXES_PATH}...")
    axes_data = torch.load(AXES_PATH, map_location="cpu", weights_only=True)
    all_axes = axes_data["axes"]  # [30, 4096]
    print(f"  Axes shape: {all_axes.shape}")

    # ── Baseline ──
    print(f"\n{'='*70}\nBASELINE (no intervention)\n{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, args.n_samples, "baseline")

    # ── Intervention ──
    print(f"\n{'='*70}")
    print(f"INTERVENTION (L{TARGET_LAYERS[0]}-{TARGET_LAYERS[-1]}, alpha={ALPHA})")
    print(f"{'='*70}")
    hooks = []
    for layer_idx in TARGET_LAYERS:
        axis = all_axes[layer_idx]
        h = model.model.layers[layer_idx].register_forward_hook(make_hook_fn(axis, ALPHA))
        hooks.append(h)
    print(f"  Hooks registered on {len(hooks)} layers")

    intervened = eval_all_tasks(model, tokenizer, args.n_samples, "intervened")

    for h in hooks:
        h.remove()

    # ── Summary ──
    print(f"\n{'='*90}")
    print(f"JANUS-PRO-7B SPECTRUM RESULTS (n={args.n_samples}, L{TARGET_LAYERS[0]}-{TARGET_LAYERS[-1]}, alpha={ALPHA})")
    print(f"{'='*90}")
    print(f"{'Task':<18} {'Score':>6} {'Baseline':>10} {'Intervened':>10} {'Δ':>10} {'Δ%':>10}")
    print("-" * 70)
    for t in TASK_ORDER:
        b = baseline[t]["accuracy"]
        e = intervened[t]["accuracy"]
        delta = e - b
        delta_pct = (delta / b * 100) if b > 0 else 0
        print(f"{SHORT_NAMES[t]:<18} {SPATIAL_SCORES[t]:>6} {b:>9.1%} {e:>9.1%} "
              f"{delta:>+9.1%} {delta_pct:>+9.1f}%")

    # ── Save ──
    out = {
        "model": "Janus-Pro-7B",
        "n_samples": args.n_samples,
        "intervention_layers": TARGET_LAYERS,
        "alpha": ALPHA,
        "axis_method": "Per-layer DiffMean (Gen path, VQ-16, real COCO)",
        "axis_path": AXES_PATH,
        "tasks": {},
    }
    for t in TASK_ORDER:
        out["tasks"][t] = {
            "spatial_score": SPATIAL_SCORES[t],
            "short_name": SHORT_NAMES[t],
            "baseline_accuracy": baseline[t]["accuracy"],
            "baseline_n": baseline[t]["n"],
            "early_accuracy": intervened[t]["accuracy"],
            "early_n": intervened[t]["n"],
            "delta": intervened[t]["accuracy"] - baseline[t]["accuracy"],
        }
    out_path = os.path.join(BASE_DIR, "janus_spectrum_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
