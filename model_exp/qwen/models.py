"""Shared Qwen3-VL model registry + helpers for the intervention pipeline."""
import os

HF_CACHE = os.path.expanduser("~/.cache/huggingface/hub")

MODELS = {
    "2B":  {"hf_id": "Qwen/Qwen3-VL-2B-Instruct",  "num_layers": None, "moe": False},
    "4B":  {"hf_id": "Qwen/Qwen3-VL-4B-Instruct",  "num_layers": None, "moe": False},
    "8B":  {"hf_id": "Qwen/Qwen3-VL-8B-Instruct",  "num_layers": 36,   "moe": False},
    "32B": {"hf_id": "Qwen/Qwen3-VL-32B-Instruct", "num_layers": None, "moe": False},
    "30B-A3B": {"hf_id": "Qwen/Qwen3-VL-30B-A3B-Instruct", "num_layers": 48, "moe": True},
}

IMAGE_TOKEN_ID = 151655
VISION_START_ID = 151652
VISION_END_ID = 151653


def layer_blocks(num_layers: int) -> dict:
    """Split layers into 4 contiguous blocks + 'all'."""
    q = num_layers // 4
    return {
        "early":  list(range(0, q)),
        "mid":    list(range(q, 2 * q)),
        "late":   list(range(2 * q, 3 * q)),
        "final":  list(range(3 * q, num_layers)),
        "all":    list(range(0, num_layers)),
    }


def get_text_layers(model):
    """Return the list of transformer decoder layers inside the text LM."""
    return model.model.language_model.layers


def load_model_and_processor(model_key, dtype=None):
    """Load the correct model class (dense or MoE) + processor."""
    import torch
    from transformers import AutoProcessor
    if dtype is None:
        dtype = torch.bfloat16
    info = MODELS[model_key]
    hf_id = info["hf_id"]
    processor = AutoProcessor.from_pretrained(hf_id)
    if info.get("moe"):
        from transformers import Qwen3VLMoeForConditionalGeneration
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            hf_id, torch_dtype=dtype, device_map="auto")
    else:
        from transformers import Qwen3VLForConditionalGeneration
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            hf_id, torch_dtype=dtype, device_map="auto")
    model.eval()
    return model, processor
