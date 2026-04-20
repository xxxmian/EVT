"""
Liquid_V1_7B: baseline + final-layer intervention on 7-task spatial→logic spectrum.
Few-shot prompts (Liquid/Gemma needs in-context examples), final layers L21-27.

Usage:
    python run_liquid_spectrum.py --gpu 0 --n_samples 250
"""
import argparse
import json
import os
import re
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

VISUAL_TOKEN_START = 256000
MAX_NEW_TOKENS = 64

# ─── Tasks ───────────────────────────────────────────────────────────────────
TASK_ORDER = ["navigate", "relative_position",
              "reasoning_about_colored_objects", "temporal_simple",
              "date_understanding", "causal_judgement", "boolean_expressions"]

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

SKIP_INDICES = {
    "boolean_expressions": {0, 1, 2},
    "reasoning_about_colored_objects": {3, 5, 24},
    "date_understanding": {0, 2, 13},
}

# Few-shot prompts for Liquid (Gemma base needs examples to follow format)
PROMPTS = {
    "navigate": (
        "If you follow these instructions, do you return to the starting point? "
        "Answer Yes or No.\n\n"
        "Example 1:\nTake 1 step. Take 1 step. Turn around. Take 2 steps.\n"
        "Answer: Yes\n\n"
        "Example 2:\nTake 3 steps. Take 1 step. Turn around. Take 2 steps.\n"
        "Answer: No\n\n"
        "Question:\n{input}\nAnswer:"
    ),
    "relative_position": (
        "Answer with True or False.\n\n"
        "A is to the left of B. Is A to the right of B?\nAnswer: False\n\n"
        "A is above B. Is A above B?\nAnswer: True\n\n"
        "A is to the right of B. Is A to the left of B?\nAnswer: False\n\n"
        "{input}\nAnswer:"
    ),
    "reasoning_about_colored_objects": (
        "Answer with the correct option letter.\n\n"
        "Q: On the table, you see several items arranged in a row: a fuchsia teddy bear, a red jug, "
        "a gold puzzle, a burgundy bracelet, and a green notebook. How many non-magenta items do "
        "you see to the right of the red item?\n"
        "Options:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six\n"
        "Answer: (D)\n\n"
        "Q: {input}\nAnswer:"
    ),
    "temporal_simple": (
        "Answer with True or False.\n\n"
        "Alice ate breakfast before going to school. Did Alice go to school before eating breakfast?\n"
        "Answer: False\n\n"
        "Alice did her homework after eating dinner. Did Alice eat dinner before doing her homework?\n"
        "Answer: True\n\n"
        "Alice brushed her teeth before taking a shower. Did Alice brush her teeth before taking a shower?\n"
        "Answer: True\n\n"
        "{input}\nAnswer:"
    ),
    "date_understanding": (
        "Answer with the correct option letter.\n\n"
        "Q: Today is Christmas Eve of 1937. What is the date tomorrow in MM/DD/YYYY?\n"
        "Options:\n(A) 12/11/1937\n(B) 12/25/1937\n(C) 01/04/1938\n(D) 12/04/1937\n"
        "(E) 12/25/2006\n(F) 07/25/1937\nAnswer: (B)\n\n"
        "Q: {input}\nAnswer:"
    ),
    "causal_judgement": (
        "How would a typical person answer? Answer Yes or No.\n\n"
        "Billy and Suzy each throw a rock at a bottle. Suzy's rock arrives first, shattering the bottle. "
        "If Suzy hadn't thrown her rock, Billy's rock would have shattered the bottle. "
        "Did Suzy cause the bottle to shatter?\nAnswer: Yes\n\n"
        "An intern notices a patient is fine. The intern sees a prescription but decides not to administer "
        "the medication. Did the intern cause the patient to be fine?\nAnswer: No\n\n"
        "{input}\nAnswer:"
    ),
    "boolean_expressions": (
        "Evaluate the boolean expression and answer with True or False.\n\n"
        "not ( True ) and ( True ) = False\n"
        "True and not not ( not False ) = True\n"
        "not True and ( True ) = False\n\n"
        "{input} ="
    ),
}

# Liquid intervention: final layers (L21-27, where DD was found)
FINAL_LAYERS = list(range(21, 28))


def load_task_data(task_name, n_samples):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    else:
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]
    return examples[:n_samples]


def build_prompt(task_name, test_input):
    return PROMPTS[task_name].format(input=test_input)


def extract_answer(text, task_name):
    """Extract answer — Liquid with few-shot typically outputs answer as first word."""
    text = text.strip()
    first_word = text.split()[0].strip(".,!;:\"'") if text.split() else ""

    if task_name in ("navigate", "causal_judgement"):
        if first_word.lower() in ("yes", "no"):
            return first_word.capitalize()
    elif task_name in ("relative_position", "temporal_simple", "boolean_expressions"):
        if first_word.lower() in ("true", "false"):
            return first_word.capitalize()
    elif task_name in ("reasoning_about_colored_objects", "date_understanding"):
        # Check for (A) format
        m = re.match(r'^\s*\(?([A-Z])\)?', text)
        if m:
            return f"({m.group(1)})"

    # Fallback: search in full text
    for marker in ["the answer is ", "answer is ", "Answer: "]:
        idx = text.lower().rfind(marker.lower())
        if idx != -1:
            answer = text[idx + len(marker):].strip()
            for sep in ["\n", ".", ","]:
                if sep in answer:
                    answer = answer[:answer.index(sep)]
            return answer.strip().rstrip(".")

    return first_word if first_word else "no_match"


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    if pred == tgt:
        return True
    if tgt in pred:
        return True

    # Multi-choice
    if task_name in ("reasoning_about_colored_objects", "date_understanding"):
        m = re.search(r'[A-Z]', target)
        if m and m.group(0).lower() in pred:
            return True

    # Yes/No
    if task_name in ("navigate", "causal_judgement"):
        if "yes" in pred and tgt == "yes":
            return True
        if "no" in pred and tgt == "no":
            return True

    # True/False
    if task_name in ("relative_position", "temporal_simple", "boolean_expressions"):
        if "true" in pred and tgt == "true":
            return True
        if "false" in pred and tgt == "false":
            return True

    return False


def compute_axis(model):
    embed = model.model.embed_tokens.weight.data.cpu().float()
    total_vocab = embed.shape[0]
    vis = embed[VISUAL_TOKEN_START:total_vocab]
    txt = embed[:VISUAL_TOKEN_START]
    axis = txt.mean(0) - vis.mean(0)
    print(f"  Axis norm (pre-norm): {axis.norm().item():.4f}")
    print(f"  Text centroid norm: {txt.mean(0).norm().item():.4f}")
    print(f"  Visual centroid norm: {vis.mean(0).norm().item():.4f}")
    return axis / axis.norm()


def make_hook_fn(axis_cpu):
    _cache = {}
    def hook(module, input, output):
        if isinstance(output, torch.Tensor):
            h = output
        elif isinstance(output, tuple):
            h = output[0]
        else:
            h = output[0]

        dev = h.device
        if dev not in _cache:
            _cache[dev] = axis_cpu.to(dev)
        ax = _cache[dev]
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = (h.float() - proj * ax).to(h.dtype)

        if isinstance(output, torch.Tensor):
            return h_mod
        elif isinstance(output, tuple):
            return (h_mod,) + tuple(output[1:])
        return h_mod
    return hook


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
            pred = extract_answer(gen, task_name)
            if check_answer(pred, ex["target"], task_name):
                correct += 1
        n = len(examples)
        results[task_name] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print(f"Loading Liquid_V1_7B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    print(f"Model loaded. Layers: {model.config.num_hidden_layers}, hidden: {model.config.hidden_size}")

    print("\nComputing axis...")
    axis = compute_axis(model)

    # Baseline
    print(f"\n{'='*70}")
    print(f"BASELINE (no intervention)")
    print(f"{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, args.n_samples, "baseline")

    # Final intervention (L21-27)
    print(f"\n{'='*70}")
    print(f"FINAL INTERVENTION (L21-27, remove axis)")
    print(f"{'='*70}")
    hooks = []
    hook_fn = make_hook_fn(axis)
    for idx in FINAL_LAYERS:
        h = model.model.layers[idx].register_forward_hook(hook_fn)
        hooks.append(h)
    print(f"Hooks registered on layers {FINAL_LAYERS}")

    final = eval_all_tasks(model, tokenizer, args.n_samples, "final")

    for h in hooks:
        h.remove()

    # Summary
    print(f"\n{'='*90}")
    print(f"LIQUID_V1_7B SPECTRUM RESULTS (n={args.n_samples})")
    print(f"{'='*90}")
    print(f"{'Task':<18} {'Score':>6} {'Baseline':>10} {'Final':>10} {'Δ':>10} {'Δ%':>10}")
    print("-" * 70)
    for t in TASK_ORDER:
        b = baseline[t]["accuracy"]
        e = final[t]["accuracy"]
        delta = e - b
        delta_pct = (delta / b * 100) if b > 0 else 0
        print(f"{SHORT_NAMES[t]:<18} {SPATIAL_SCORES[t]:>6} {b:>9.1%} {e:>9.1%} "
              f"{delta:>+9.1%} {delta_pct:>+9.1f}%")

    # Save
    out = {
        "model": "Liquid_V1_7B",
        "n_samples": args.n_samples,
        "intervention_layers": FINAL_LAYERS,
        "tasks": {}
    }
    for t in TASK_ORDER:
        out["tasks"][t] = {
            "spatial_score": SPATIAL_SCORES[t],
            "short_name": SHORT_NAMES[t],
            "baseline_accuracy": baseline[t]["accuracy"],
            "baseline_n": baseline[t]["n"],
            "early_accuracy": final[t]["accuracy"],
            "early_n": final[t]["n"],
            "delta": final[t]["accuracy"] - baseline[t]["accuracy"],
        }
    out_path = os.path.join(BASE_DIR, "liquid_spectrum_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
