#!/usr/bin/env python3
"""Task spectrum: 7-task spatial→logic gradient (matching Chameleon/Emu3/Liquid).

Uses the same task ordering and spatial scores as the existing spectrum pipeline.
Evaluates baseline + best-block intervention for one Qwen3-VL dense model.

Usage:
    python run_task_spectrum.py --model 8B --gpu 0 --n_samples 250 --block early
"""
import argparse, json, os, re, sys, torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS, get_text_layers, layer_blocks, load_model_and_processor

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = "."
MAX_NEW_TOKENS = 16  # short direct answer — avoids CoT truncation on Instruct models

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

FEWSHOT = {
    "navigate": [
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.", "Yes"),
        ("If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.", "No"),
        ("If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.", "No"),
    ],
    "relative_position": [
        ("A is to the left of B. Is A to the right of B?", "False"),
        ("A is above B. Is A above B?", "True"),
        ("A is to the right of B. Is A to the left of B?", "False"),
    ],
    "reasoning_about_colored_objects": [
        ("On the table, you see several items arranged in a row: a fuchsia teddy bear, a red jug, a gold puzzle, a burgundy bracelet, and a green notebook. How many non-magenta items do you see to the right of the red item?\nOptions:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six", "(D)"),
        ("On the floor, you see a green bracelet, a purple cat toy, a brown pair of sunglasses, a black fidget spinner, a red dog leash, and an orange pen. How many objects are neither black nor blue?\nOptions:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six", "(F)"),
        ("On the table, you see several objects arranged in a row: a yellow cat toy, a pink stress ball, a silver teddy bear, and a brown booklet. How many non-teal objects do you see to the left of the yellow object?\nOptions:\n(A) zero\n(B) one\n(C) two\n(D) three\n(E) four\n(F) five\n(G) six", "(A)"),
    ],
    "temporal_simple": [
        ("Alice ate breakfast before going to school. Did Alice go to school before eating breakfast?", "False"),
        ("Alice did her homework after eating dinner. Did Alice eat dinner before doing her homework?", "True"),
        ("Alice brushed her teeth before taking a shower. Did Alice brush her teeth before taking a shower?", "True"),
    ],
    "date_understanding": [
        ("Today is Christmas Eve of 1937. What is the date tomorrow in MM/DD/YYYY?\nOptions:\n(A) 12/11/1937\n(B) 12/25/1937\n(C) 01/04/1938\n(D) 12/04/1937\n(E) 12/25/2006\n(F) 07/25/1937", "(B)"),
        ("Jane and John married on Jan 2, 1958. It is their 5-year anniversary today. What is the date one week from today in MM/DD/YYYY?\nOptions:\n(A) 01/16/1961\n(B) 01/09/1963\n(C) 01/09/1996\n(D) 01/09/2063\n(E) 01/09/1960\n(F) 08/09/1963", "(B)"),
        ("Today is the palindrome day of 2020, because the MMDDYYYY format of the date is the same backwards as forwards. What is the date a month ago in MM/DD/YYYY?\nOptions:\n(A) 01/01/2020\n(B) 01/02/2020\n(C) 10/02/2019\n(D) 11/05/2019\n(E) 01/02/1931\n(F) 01/03/2020", "(B)"),
    ],
    "causal_judgement": [
        ("How would a typical person answer each of the following questions about causation?\nBilly and Suzy each throw a rock at a bottle. Suzy's rock arrives first, shattering the bottle. If Suzy hadn't thrown her rock, Billy's rock would have shattered the bottle. Did Suzy cause the bottle to shatter?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\nA bear and a hunter are in the woods. The hunter shoots at the bear. The bullet misses. The sound of the gunshot startles the bear, causing it to run away. Did the hunter cause the bear to run away?\nOptions:\n- Yes\n- No", "Yes"),
        ("How would a typical person answer each of the following questions about causation?\nAn intern is taking care of a patient in a hospital. The intern notices that the patient is doing fine. The intern checks the patient's chart and sees that a doctor prescribed a particular medication for the patient. The intern cannot figure out the reason for the prescription but decides not to administer the medication. Did the intern cause the patient to be fine?\nOptions:\n- Yes\n- No", "No"),
    ],
    "boolean_expressions": [
        ("not ( True ) and ( True ) is", "False"),
        ("True and not not ( not False ) is", "True"),
        ("not True or False or ( False ) is", "False"),
    ],
}

SKIP_INDICES = {
    "boolean_expressions": {0, 1, 2},
    "reasoning_about_colored_objects": {3, 5, 24},
    "date_understanding": {0, 2, 13},
}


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
    shots = FEWSHOT[task_name]
    parts = [f"Q: {q}\nA: {a}" for q, a in shots]
    parts.append(f"Q: {test_input}\nA:")
    return "\n\n".join(parts)


def extract_answer(text, task_name):
    """Extract answer from first line of generation — matches BBH pipeline."""
    text = text.strip().split("\n")[0].strip()  # take first line only
    t = text.lower()
    if task_name in ("navigate", "causal_judgement"):
        m = re.search(r"\b(yes|no)\b", t)
        if m:
            return m.group(1).capitalize()
    elif task_name in ("relative_position", "temporal_simple", "boolean_expressions"):
        m = re.search(r"\b(true|false)\b", t)
        if m:
            return m.group(1).capitalize()
    elif task_name in ("reasoning_about_colored_objects", "date_understanding"):
        m = re.search(r"\(([A-Z])\)", text)
        if m:
            return f"({m.group(1)})"
    # fallback
    return text.strip()


def check_answer(predicted, target, task_name):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")
    if pred == tgt:
        return True
    if tgt in pred:
        return True
    return False


def make_hook(axis, alpha=1.0):
    cache = {}
    def hook(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        dev = h.device
        if dev not in cache:
            cache[dev] = axis.to(dev).to(torch.float32)
        ax = cache[dev]
        proj = (h.float() * ax).sum(-1, keepdim=True)
        h_mod = (h.float() - alpha * proj * ax).to(h.dtype)
        return (h_mod,) + out[1:] if isinstance(out, tuple) else h_mod
    return hook


def eval_all(model, tokenizer, n_samples, label):
    device = next(model.parameters()).device
    results = {}
    for t in TASK_ORDER:
        exs = load_task_data(t, n_samples)
        correct = 0
        for ex in tqdm(exs, desc=f"  {SHORT_NAMES[t]} ({label})", leave=False):
            prompt = build_prompt(t, ex["input"])
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     pad_token_id=tokenizer.eos_token_id)
            gen = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            pred = extract_answer(gen, t)
            if check_answer(pred, ex["target"], t):
                correct += 1
        n = len(exs)
        results[t] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[t]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODELS.keys()))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_samples", type=int, default=250)
    parser.add_argument("--block", default="early")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    hf_id = MODELS[args.model]["hf_id"]
    axes_path = os.path.join(BASE_DIR, "results", args.model, "diffmean", "layer_axes.pt")

    print(f"Task spectrum: {hf_id}, block={args.block}")
    processor = AutoProcessor.from_pretrained(hf_id)
    tokenizer = processor.tokenizer
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        hf_id, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    text_layers = get_text_layers(model)
    num_layers = len(text_layers)
    blocks = layer_blocks(num_layers)
    target = blocks[args.block]

    axes_data = torch.load(axes_path, map_location="cpu")
    all_axes = axes_data["axes"]

    print(f"\nBaseline:")
    baseline = eval_all(model, tokenizer, args.n_samples, "baseline")

    print(f"\nIntervention ({args.block} L{target[0]}-{target[-1]}):")
    hooks = []
    for li in target:
        hooks.append(text_layers[li].register_forward_hook(make_hook(all_axes[li])))
    early = eval_all(model, tokenizer, args.n_samples, args.block)
    for h in hooks:
        h.remove()

    # Summary
    print(f"\n{'='*70}")
    print(f"{'Task':<18} {'Score':>6} {'Baseline':>10} {args.block.title():>10} {'Δ':>10}")
    print("-" * 60)
    out_tasks = {}
    for t in TASK_ORDER:
        b = baseline[t]["accuracy"]
        e = early[t]["accuracy"]
        d = e - b
        print(f"{SHORT_NAMES[t]:<18} {SPATIAL_SCORES[t]:>6} {b:>9.1%} {e:>9.1%} {d:>+9.1%}")
        out_tasks[t] = {
            "spatial_score": SPATIAL_SCORES[t], "short_name": SHORT_NAMES[t],
            "baseline_accuracy": b, "baseline_n": baseline[t]["n"],
            "early_accuracy": e, "early_n": early[t]["n"], "delta": d,
        }

    out = {"model": f"qwen3vl-{args.model}", "n_samples": args.n_samples,
           "intervention_layers": list(target), "block": args.block, "tasks": out_tasks}
    out_dir = os.path.join(BASE_DIR, "results", args.model)
    out_path = os.path.join(out_dir, f"spectrum_{args.block}_n{args.n_samples}.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
