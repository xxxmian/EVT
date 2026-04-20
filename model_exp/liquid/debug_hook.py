#!/usr/bin/env python3
"""Debug: check what GemmaDecoderLayer output type is."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model.eval()

def debug_hook(module, input, output):
    print(f"  output type: {type(output)}")
    if isinstance(output, tuple):
        print(f"  tuple length: {len(output)}")
        for i, o in enumerate(output):
            print(f"    [{i}] type={type(o)}, shape={o.shape if hasattr(o, 'shape') else 'N/A'}")
    elif isinstance(output, torch.Tensor):
        print(f"  tensor shape: {output.shape}")
    else:
        print(f"  dir: {[a for a in dir(output) if not a.startswith('_')]}")
    # Don't modify, just observe
    return output

# Register on layer 0
h = model.model.layers[0].register_forward_hook(debug_hook)

prompt = "Q: Take 1 step.\nAnswer:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)

print("Forward pass (no generate):")
with torch.no_grad():
    out = model(input_ids)

h.remove()

# Now test with generate
h = model.model.layers[0].register_forward_hook(debug_hook)
print("\nGenerate (first 2 tokens):")
with torch.no_grad():
    out = model.generate(input_ids, max_new_tokens=2, do_sample=False)

h.remove()
print("Done")
