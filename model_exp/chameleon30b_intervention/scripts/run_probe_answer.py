#!/usr/bin/env python3
"""
Answer-Probe Intervention for Chameleon-30B
============================================
Probe for the model's ANSWER representation within a single task, then
intervene along that direction.

Hypothesis: the direction encoding "Yes vs No" in navigate's hidden states
carries spatial computation results. Removing it should:
  - Hurt navigate (spatial answer disrupted)
  - NOT hurt causal_judgement (also Yes/No, but non-spatial)
  - NOT hurt boolean_expressions (True/False, non-spatial)

If navigate drops but causal doesn't, the direction is spatial-specific,
not generic Yes/No.

Phase 1: Collect hidden states from navigate, label by answer
Phase 2: Train probe to predict answer at each layer
Phase 3: Intervene at high-accuracy probe layers
Phase 4: Evaluate on navigate, causal_judgement, boolean_expressions

Usage:
    python run_probe_answer.py --gpu 0,1 --n_probe 80 --n_eval 120
"""

import argparse
import json
import os
import re
import torch
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/chameleon-30b"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_NEW_TOKENS = 10

TASK_SOURCES = {
    "navigate": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/navigate.json"),
    "boolean_expressions": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/boolean_expressions.json"),
    "causal_judgement": os.path.join(DATA_ROOT, "BIG-Bench-Hard/bbh/causal_judgement.json"),
}

SKIP_INDICES = {"boolean_expressions": {0, 1, 2}}

FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
    "causal_judgement": [
        ("How would a typical person answer each of the following questions about causation?\n"
         "Billy and Suzy each throw a rock at a bottle. Suzy's rock arrives first, shattering the bottle. "
         "If Suzy hadn't thrown her rock, Billy's rock would have shattered the bottle. "
         "Did Suzy cause the bottle to shatter?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\n"
         "A bear and a hunter are in the woods. The hunter shoots at the bear. The bullet misses. "
         "The sound of the gunshot startles the bear, causing it to run away. "
         "Did the hunter cause the bear to run away?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\n"
         "An intern is taking care of a patient in a hospital. The intern notices that the patient is "
         "doing fine. The intern checks the patient's chart and sees that a doctor prescribed a "
         "particular medication for the patient. The intern cannot figure out the reason for the "
         "prescription but decides not to administer the medication. "
         "Did the intern cause the patient to be fine?\nOptions:\n- Yes\n- No", "No"),
    ],
}

ANSWER_TYPE = {
    "navigate": "yes_no",
    "boolean_expressions": "true_false",
    "causal_judgement": "yes_no",
}

EVAL_TASKS = ["navigate", "causal_judgement", "boolean_expressions"]


def load_task_data(task_name, n_samples=None):
    path = TASK_SOURCES[task_name]
    skip = SKIP_INDICES.get(task_name, set())
    if path.endswith(".json"):
        with open(path) as f:
            data = json.load(f)
        examples = [ex for i, ex in enumerate(data["examples"]) if i not in skip]
    else:
        with open(path) as f:
            examples = [json.loads(line) for line in f if line.strip()]
    if n_samples:
        examples = examples[:n_samples]
    return examples


def build_prompt(task_name, test_input):
    shots = FEWSHOT[task_name]
    parts = [f"Q: {q}\nA: {a}" for q, a in shots]
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    text_lower = text.lower().strip()
    atype = ANSWER_TYPE[task_name]
    if atype == "yes_no":
        match = re.search(r'\b(yes|no)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    else:
        match = re.search(r'\b(true|false)\b', text_lower)
        if match:
            return match.group(1).capitalize()
    match = re.search(r'\b(true|false|yes|no)\b', text_lower)
    if match:
        return {"yes": "Yes", "no": "No", "true": "True", "false": "False"}[match.group(1)]
    return "no_match"


# ─── Hidden state collection ────────────────────────────────────────────────
def collect_hidden_states(model, tokenizer, task_name, examples, target_layers):
    device = next(model.parameters()).device
    layer_states = {l: [] for l in target_layers}
    captured = {}

    def make_capture_hook(layer_idx):
        def hook(module, input, output):
            captured[layer_idx] = output[0][:, -1, :].detach().cpu().float()
        return hook

    hooks = []
    for l in target_layers:
        h = model.model.layers[l].register_forward_hook(make_capture_hook(l))
        hooks.append(h)

    for ex in tqdm(examples, desc=f"  Collecting {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        captured.clear()
        with torch.no_grad():
            model(input_ids)
        for l in target_layers:
            layer_states[l].append(captured[l].squeeze(0))

    for h in hooks:
        h.remove()
    for l in target_layers:
        layer_states[l] = torch.stack(layer_states[l])

    return layer_states


# ─── Probe training ─────────────────────────────────────────────────────────
def train_answer_probes(states, labels, target_layers):
    """Train probe to predict answer (Yes=1/No=0 or True=1/False=0)."""
    probes = {}
    for l in target_layers:
        X = states[l].numpy()
        y = labels

        # Check class balance
        n_pos = y.sum()
        n_neg = len(y) - n_pos
        if n_pos < 3 or n_neg < 3:
            probes[l] = {"cv_accuracy": 0.5, "cv_std": 0.0,
                         "direction": torch.zeros(X.shape[1]), "skipped": True}
            continue

        clf = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')
        cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
        cv_acc = cv_scores.mean()

        clf.fit(X, y)
        direction = clf.coef_[0]
        direction = direction / np.linalg.norm(direction)

        probes[l] = {
            "cv_accuracy": cv_acc,
            "cv_std": cv_scores.std(),
            "direction": torch.from_numpy(direction.astype(np.float32)),
            "skipped": False,
        }

    return probes


# ─── Intervention ────────────────────────────────────────────────────────────
def make_hook_fn(direction_cpu, alpha=1.0):
    _cache = {}

    def hook(module, input, output):
        h = output[0]
        device = h.device
        if device not in _cache:
            _cache[device] = direction_cpu.to(device).to(h.dtype)
        d = _cache[device]
        proj = (h * d).sum(dim=-1, keepdim=True)
        h_modified = h - alpha * proj * d
        return (h_modified,) + output[1:]

    return hook


def eval_task(model, tokenizer, task_name, examples):
    device = next(model.parameters()).device
    correct = 0
    no_match = 0
    for ex in tqdm(examples, desc=f"  Eval {task_name}"):
        prompt = build_prompt(task_name, ex["input"])
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
        pred = extract_answer(gen, task_name)
        if pred.lower() == ex["target"].lower():
            correct += 1
        if pred == "no_match":
            no_match += 1
    return correct / len(examples), no_match / len(examples), len(examples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0,1")
    parser.add_argument("--n_probe", type=int, default=80,
                        help="Navigate examples for probe training")
    parser.add_argument("--n_eval", type=int, default=120,
                        help="Examples per task for evaluation")
    parser.add_argument("--alphas", type=str, default="1,2,3,5")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    alphas = [float(x) for x in args.alphas.split(",")]

    # Probe every 2 layers for finer resolution
    probe_layers = list(range(0, 48, 2))

    print("=" * 70)
    print("Answer-Probe Intervention (Chameleon-30B)")
    print(f"  Probe: navigate answer (Yes/No), {args.n_probe} examples")
    print(f"  Eval:  navigate + causal_judgement + boolean, {args.n_eval} each")
    print(f"  Layers: {probe_layers}")
    print(f"  Alphas: {alphas}")
    print("=" * 70)

    # Load model
    print("\nLoading Chameleon-30B...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    # Load navigate data — split probe/eval
    nav_all = load_task_data("navigate", args.n_probe + args.n_eval)
    nav_probe_data = nav_all[:args.n_probe]
    nav_eval_data = nav_all[args.n_probe:args.n_probe + args.n_eval]

    # Other eval data
    causal_eval_data = load_task_data("causal_judgement", args.n_eval)
    bool_eval_data = load_task_data("boolean_expressions", args.n_eval)

    # Check navigate answer balance in probe set
    yes_count = sum(1 for ex in nav_probe_data if ex["target"].lower() == "yes")
    no_count = len(nav_probe_data) - yes_count
    print(f"\nNavigate probe set: {yes_count} Yes + {no_count} No = {len(nav_probe_data)}")

    # ─── Phase 1: Collect hidden states ──────────────────────────
    print(f"\n{'='*70}")
    print("Phase 1: Collecting navigate hidden states for probe")
    print(f"{'='*70}")

    nav_states = collect_hidden_states(model, tokenizer, "navigate", nav_probe_data, probe_layers)

    # Labels: Yes=1, No=0
    nav_labels = np.array([1 if ex["target"].lower() == "yes" else 0
                           for ex in nav_probe_data])

    # ─── Phase 2: Train answer probes ────────────────────────────
    print(f"\n{'='*70}")
    print("Phase 2: Training answer probes (Yes vs No)")
    print(f"{'='*70}")

    probes = train_answer_probes(nav_states, nav_labels, probe_layers)

    print(f"\n{'Layer':>6} {'CV Acc':>8} {'±std':>6} {'Note':>10}")
    print("-" * 34)
    best_layer = None
    best_acc = 0
    for l in probe_layers:
        p = probes[l]
        note = "skip" if p.get("skipped") else ""
        print(f"  L{l:<4} {p['cv_accuracy']:>7.1%} ±{p['cv_std']:.3f} {note:>10}")
        if p['cv_accuracy'] > best_acc and not p.get("skipped"):
            best_acc = p['cv_accuracy']
            best_layer = l

    print(f"\nBest answer probe: L{best_layer} ({best_acc:.1%})")

    # Layers where probe accuracy is significantly above chance (>60%)
    good_layers = [l for l in probe_layers
                   if probes[l]['cv_accuracy'] > 0.60 and not probes[l].get("skipped")]
    print(f"Layers with probe acc > 60%: {good_layers}")

    # ─── Phase 3: Intervention ───────────────────────────────────
    print(f"\n{'='*70}")
    print("Phase 3: Answer-probe intervention")
    print(f"{'='*70}")

    # Baseline
    print(f"\nBaseline (no intervention):")
    baseline = {}
    for task_name, eval_data in [("navigate", nav_eval_data),
                                  ("causal_judgement", causal_eval_data),
                                  ("boolean_expressions", bool_eval_data)]:
        acc, nm, n = eval_task(model, tokenizer, task_name, eval_data)
        baseline[task_name] = {"acc": acc, "nm": nm, "n": n}
        print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")

    results = [{"condition": "baseline", "alpha": 0, "layers": [],
                **{t: baseline[t]["acc"] for t in EVAL_TASKS},
                **{f"{t}_nm": baseline[t]["nm"] for t in EVAL_TASKS}}]

    # Strategy A: single best layer
    if best_layer is not None:
        for alpha in alphas:
            cond = f"L{best_layer}"
            print(f"\n--- {cond}, α={alpha} ---")
            direction = probes[best_layer]["direction"]
            hook_fn = make_hook_fn(direction, alpha)
            h = model.model.layers[best_layer].register_forward_hook(hook_fn)

            row = {"condition": cond, "alpha": alpha, "layers": [best_layer]}
            for task_name, eval_data in [("navigate", nav_eval_data),
                                          ("causal_judgement", causal_eval_data),
                                          ("boolean_expressions", bool_eval_data)]:
                acc, nm, n = eval_task(model, tokenizer, task_name, eval_data)
                row[task_name] = acc
                row[f"{task_name}_nm"] = nm
                print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")
            h.remove()
            results.append(row)

    # Strategy B: all good layers (each with its own probe direction)
    if good_layers and len(good_layers) >= 2:
        for alpha in alphas:
            cond = f"good_{len(good_layers)}L"
            print(f"\n--- {cond}, α={alpha} ---")
            hooks = []
            for l in good_layers:
                direction = probes[l]["direction"]
                hook_fn = make_hook_fn(direction, alpha)
                h = model.model.layers[l].register_forward_hook(hook_fn)
                hooks.append(h)

            row = {"condition": cond, "alpha": alpha, "layers": good_layers}
            for task_name, eval_data in [("navigate", nav_eval_data),
                                          ("causal_judgement", causal_eval_data),
                                          ("boolean_expressions", bool_eval_data)]:
                acc, nm, n = eval_task(model, tokenizer, task_name, eval_data)
                row[task_name] = acc
                row[f"{task_name}_nm"] = nm
                print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")
            for h in hooks:
                h.remove()
            results.append(row)

    # Strategy C: band of layers around best (±2)
    if best_layer is not None:
        band = [l for l in probe_layers
                if abs(l - best_layer) <= 4 and not probes[l].get("skipped")]
        if len(band) >= 2:
            for alpha in alphas:
                cond = f"band_L{band[0]}-{band[-1]}"
                print(f"\n--- {cond}, α={alpha} ---")
                hooks = []
                for l in band:
                    direction = probes[l]["direction"]
                    hook_fn = make_hook_fn(direction, alpha)
                    h = model.model.layers[l].register_forward_hook(hook_fn)
                    hooks.append(h)

                row = {"condition": cond, "alpha": alpha, "layers": band}
                for task_name, eval_data in [("navigate", nav_eval_data),
                                              ("causal_judgement", causal_eval_data),
                                              ("boolean_expressions", bool_eval_data)]:
                    acc, nm, n = eval_task(model, tokenizer, task_name, eval_data)
                    row[task_name] = acc
                    row[f"{task_name}_nm"] = nm
                    print(f"  {task_name:<25} {acc:.1%} ({int(acc*n)}/{n})")
                for h in hooks:
                    h.remove()
                results.append(row)

    # ─── Summary ─────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("ANSWER-PROBE INTERVENTION SUMMARY")
    print(f"{'='*70}")
    print(f"{'Condition':<20} {'α':>3} {'navigate':>10} {'causal':>10} {'boolean':>10} "
          f"{'Δ_nav':>8} {'Δ_cau':>8} {'Δ_bool':>8}")
    print("-" * 84)
    for r in results:
        d_nav = r["navigate"] - baseline["navigate"]["acc"]
        d_cau = r["causal_judgement"] - baseline["causal_judgement"]["acc"]
        d_bool = r["boolean_expressions"] - baseline["boolean_expressions"]["acc"]
        print(f"{r['condition']:<20} {r['alpha']:>3.0f} {r['navigate']:>9.1%} "
              f"{r['causal_judgement']:>9.1%} {r['boolean_expressions']:>9.1%} "
              f"{d_nav:>+7.1%} {d_cau:>+7.1%} {d_bool:>+7.1%}")

    # ─── Save ────────────────────────────────────────────────────
    out_dir = os.path.join(BASE_DIR, "results", "probe_answer")
    os.makedirs(out_dir, exist_ok=True)

    probe_info = {f"L{l}": {"cv_accuracy": float(probes[l]["cv_accuracy"]),
                              "cv_std": float(probes[l]["cv_std"])}
                  for l in probe_layers if not probes[l].get("skipped")}

    save_data = {
        "method": "answer_probe_intervention",
        "probe_task": "navigate",
        "probe_target": "Yes_vs_No",
        "n_probe": args.n_probe,
        "n_eval": args.n_eval,
        "best_layer": best_layer,
        "best_probe_acc": float(best_acc),
        "good_layers": good_layers,
        "probe_accuracies": probe_info,
        "results": results,
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(save_data, f, indent=2)

    torch.save({l: probes[l]["direction"] for l in probe_layers
                if not probes[l].get("skipped")},
               os.path.join(out_dir, "probe_directions.pt"))

    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
