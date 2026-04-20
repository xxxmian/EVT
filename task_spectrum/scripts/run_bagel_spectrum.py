"""
BAGEL-7B-MoT: baseline + final intervention on 7-task spatial→logic spectrum.
Uses DiffMean Gen path axes (real COCO images) with alpha=0.50.
Intervention on final layers L21-27.

Usage:
    python run_bagel_spectrum.py --n_samples 250
"""
import argparse
import json
import os
import re
import sys
import torch
from tqdm import tqdm

# ─── Paths ──────────────────────────────────────────────────────────────────
MODEL_PATH = "./LLMs/BAGEL-7B-MoT"
AXES_PATH = "./pilot/begel/bagel_diffmean_gen_real_axis.pt"
DATA_ROOT = "."
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BAGEL_REPO = "./pilot/begel/bagel_repo"

TARGET_LAYERS = list(range(21, 28))  # L21-27 (final)
ALPHA = 0.50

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

ANSWER_TYPES = {
    "navigate": "yesno",
    "relative_position": "truefalse",
    "reasoning_about_colored_objects": "multichoice",
    "temporal_simple": "truefalse",
    "date_understanding": "multichoice",
    "causal_judgement": "yesno",
    "boolean_expressions": "truefalse",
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


# ─── Answer extraction (from bagel_intervention.py) ─────────────────────────

def extract_answer(text, answer_type):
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

    return text.split("\n")[0].strip().rstrip(".")


def check_answer(predicted, target, answer_type):
    pred = predicted.strip().lower().rstrip(".")
    tgt = target.strip().lower().rstrip(".")

    if not pred or not tgt:
        return False
    if pred == tgt:
        return True

    if answer_type == "yesno":
        return pred == tgt

    if answer_type == "truefalse":
        if pred == tgt:
            return True
        # BAGEL outputs Yes/No for True/False tasks
        if pred == "yes" and tgt == "true":
            return True
        if pred == "no" and tgt == "false":
            return True
        return False

    if answer_type == "multichoice":
        pred_letter = re.search(r'[a-k]', pred)
        tgt_letter = re.search(r'[a-k]', tgt)
        if pred_letter and tgt_letter:
            return pred_letter.group(0) == tgt_letter.group(0)
        return False

    if tgt in pred or pred in tgt:
        return True
    return False


# ─── Model loading (from bagel_intervention.py) ────────────────────────────

def load_bagel_model(model_path):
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

    from accelerate import infer_auto_device_map, load_checkpoint_and_dispatch, init_empty_weights
    from data.data_utils import add_special_tokens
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


# ─── Intervention hooks ────────────────────────────────────────────────────

def make_layer_hook(axis, alpha):
    def hook_fn(module, input, output):
        hidden = output[0]  # [seq_len, hidden_dim] (packed, no batch dim)
        ax = axis.to(hidden.device, dtype=hidden.dtype)
        projection = (hidden.float() @ ax.float()).unsqueeze(-1) * ax.float().unsqueeze(0)
        hidden_modified = hidden.float() - alpha * projection
        return (hidden_modified.to(hidden.dtype), output[1])
    return hook_fn


def register_hooks(model, axes, layers, alpha):
    handles = []
    model_layers = model.language_model.model.layers
    for layer_idx in layers:
        if layer_idx in axes:
            axis = axes[layer_idx]
        else:
            closest = min(axes.keys(), key=lambda x: abs(x - layer_idx))
            axis = axes[closest]
        h = model_layers[layer_idx].register_forward_hook(make_layer_hook(axis, alpha))
        handles.append(h)
    return handles


# ─── Evaluation ────────────────────────────────────────────────────────────

def eval_all_tasks(model, tokenizer, new_token_ids, n_samples, condition_name):
    results = {}
    for task_name in TASK_ORDER:
        examples = load_task_data(task_name, n_samples)
        answer_type = ANSWER_TYPES[task_name]
        correct = 0

        for ex in tqdm(examples, desc=f"  {SHORT_NAMES[task_name]} ({condition_name})"):
            prompt = f"Q: {ex['input']}\nGive the answer directly with no explanation.\nA:"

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
            if check_answer(predicted, ex["target"], answer_type):
                correct += 1

        n = len(examples)
        results[task_name] = {"accuracy": correct / n, "correct": correct, "n": n}
        print(f"    {SHORT_NAMES[task_name]}: {correct/n:.1%} ({correct}/{n})")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=250)
    args = parser.parse_args()

    print(f"Loading BAGEL-7B-MoT...")
    model, tokenizer, new_token_ids = load_bagel_model(MODEL_PATH)
    n_layers = len(model.language_model.model.layers)
    print(f"  {n_layers} layers, intervention target: L{TARGET_LAYERS[0]}-{TARGET_LAYERS[-1]}, alpha={ALPHA}")

    print(f"\nLoading per-layer axes from {AXES_PATH}...")
    axes_data = torch.load(AXES_PATH, map_location="cpu")
    all_axes = axes_data["axes"]
    print(f"  {len(all_axes)} layer axes loaded")

    # ── Baseline ──
    print(f"\n{'='*70}\nBASELINE (no intervention)\n{'='*70}")
    baseline = eval_all_tasks(model, tokenizer, new_token_ids, args.n_samples, "baseline")

    # ── Intervention ──
    print(f"\n{'='*70}")
    print(f"INTERVENTION (L{TARGET_LAYERS[0]}-{TARGET_LAYERS[-1]}, alpha={ALPHA})")
    print(f"{'='*70}")
    handles = register_hooks(model, all_axes, TARGET_LAYERS, ALPHA)
    print(f"  Hooks registered on {len(handles)} layers")

    intervened = eval_all_tasks(model, tokenizer, new_token_ids, args.n_samples, "intervened")

    for h in handles:
        h.remove()

    # ── Summary ──
    print(f"\n{'='*90}")
    print(f"BAGEL-7B-MoT SPECTRUM RESULTS (n={args.n_samples}, L{TARGET_LAYERS[0]}-{TARGET_LAYERS[-1]}, alpha={ALPHA})")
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
        "model": "BAGEL-7B-MoT",
        "n_samples": args.n_samples,
        "intervention_layers": TARGET_LAYERS,
        "alpha": ALPHA,
        "axis_method": "DiffMean Gen path (real COCO images)",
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
    out_path = os.path.join(BASE_DIR, "bagel_spectrum_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
