"""
Diagnose why intervention has no effect on 30B.
Check: (1) axis projection magnitude, (2) hook actually modifies hidden states,
(3) compare with 7B axis properties.
"""
import os
import torch
import json
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

os.environ["CUDA_VISIBLE_DEVICES"] = "6,7"

MODEL_PATH = "./LLMs/chameleon-30b"
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = ChameleonForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="auto"
)
model.eval()

# Compute axis
embed = model.model.embed_tokens.weight.data.cpu().float()
vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
txt_embed = embed[RESERVED_END:]
vis_centroid = vis_embed.mean(dim=0)
txt_centroid = txt_embed.mean(dim=0)
axis = txt_centroid - vis_centroid
axis_norm = axis.norm().item()
axis = axis / axis.norm()

print(f"\n=== Axis diagnostics ===")
print(f"Raw axis norm (before normalization): {axis_norm:.6f}")
print(f"Axis dim: {axis.shape[0]}")
print(f"Visual centroid norm: {vis_centroid.norm().item():.4f}")
print(f"Text centroid norm: {txt_centroid.norm().item():.4f}")

# Check: what fraction of variance does the axis explain?
vis_proj = (vis_embed @ axis).abs().mean().item()
txt_proj = (txt_embed @ axis).abs().mean().item()
print(f"\nMean |projection| on axis:")
print(f"  Visual tokens: {vis_proj:.6f}")
print(f"  Text tokens:   {txt_proj:.6f}")

# Check: projection of axis in bf16 vs float32
axis_bf16 = axis.to(torch.bfloat16)
print(f"\nAxis in bf16 - first 10 values: {axis_bf16[:10].tolist()}")
print(f"Axis in fp32 - first 10 values: {axis[:10].tolist()}")
print(f"Max abs diff (bf16 vs fp32): {(axis_bf16.float() - axis).abs().max().item():.8f}")

# Run a test prompt and measure projection magnitudes at each layer
test_prompt = "Q: If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.\nA:"
input_ids = tokenizer(test_prompt, return_tensors="pt").input_ids
device = next(model.parameters()).device
input_ids = input_ids.to(device)

# Collect hidden states
proj_magnitudes = {}

def make_diag_hook(layer_idx, axis_cpu):
    def hook_fn(module, input, output):
        h = output[0]  # [batch, seq, hidden]
        ax = axis_cpu.to(h.device).to(torch.float32)
        h_float = h.float()
        # Projection of each position onto axis
        proj = (h_float * ax).sum(dim=-1)  # [batch, seq]
        proj_magnitudes[layer_idx] = {
            "mean_abs": proj.abs().mean().item(),
            "max_abs": proj.abs().max().item(),
            "mean": proj.mean().item(),
            "std": proj.std().item(),
            "h_norm_mean": h_float.norm(dim=-1).mean().item(),
            "relative_proj": (proj.abs().mean() / h_float.norm(dim=-1).mean()).item(),
        }
    return hook_fn

hooks = []
for i in range(48):
    h = model.model.layers[i].register_forward_hook(make_diag_hook(i, axis))
    hooks.append(h)

with torch.no_grad():
    outputs = model.generate(input_ids, max_new_tokens=5, do_sample=False)

for h in hooks:
    h.remove()

gen_text = tokenizer.decode(outputs[0, input_ids.shape[1]:], skip_special_tokens=True)
print(f"\nGenerated: {gen_text}")

print(f"\n=== Projection magnitudes per layer ===")
print(f"{'Layer':>6} {'|proj| mean':>12} {'|proj| max':>12} {'h_norm mean':>12} {'relative':>10}")
print("-" * 60)
for i in range(48):
    p = proj_magnitudes[i]
    print(f"{i:>6} {p['mean_abs']:>12.4f} {p['max_abs']:>12.4f} {p['h_norm_mean']:>12.2f} {p['relative_proj']:>10.6f}")

# Summary
max_rel = max(p['relative_proj'] for p in proj_magnitudes.values())
max_rel_layer = max(proj_magnitudes, key=lambda i: proj_magnitudes[i]['relative_proj'])
print(f"\nMax relative projection: {max_rel:.6f} at layer {max_rel_layer}")
print(f"(In 7B, if the intervention works, this should be significant, e.g., > 0.01)")

# Check if removing axis actually changes the output
print(f"\n=== Verifying hook modifies output ===")
hook_list = []
axis_cached = {}

def removal_hook(module, input, output):
    h = output[0]
    dev = h.device
    if dev not in axis_cached:
        axis_cached[dev] = axis.to(dev).to(h.dtype)
    ax = axis_cached[dev]
    proj = (h * ax).sum(dim=-1, keepdim=True)
    h_mod = h - proj * ax
    diff = (h - h_mod).norm().item()
    print(f"  Hook diff norm: {diff:.6f}", flush=True)
    return (h_mod,) + output[1:]

# Just hook layer 0
h = model.model.layers[0].register_forward_hook(removal_hook)
print("Running with hook on layer 0:")
with torch.no_grad():
    outputs2 = model.generate(input_ids, max_new_tokens=5, do_sample=False)
h.remove()

gen_text2 = tokenizer.decode(outputs2[0, input_ids.shape[1]:], skip_special_tokens=True)
print(f"Without hook: {gen_text}")
print(f"With hook L0: {gen_text2}")
print(f"Same output: {gen_text == gen_text2}")
