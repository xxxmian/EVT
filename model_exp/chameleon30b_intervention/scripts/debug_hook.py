"""Debug: verify hooks actually fire and modify hidden states on 30B."""
import os, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"

from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-30b"
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = ChameleonForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="auto",
)
model.eval()

# Check device map
print("\nDevice map for first few layers:")
for k, v in list(model.hf_device_map.items())[:10]:
    print(f"  {k}: {v}")

# Compute axis
embed = model.model.embed_tokens.weight.data.cpu().float()
vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
txt_embed = embed[RESERVED_END:]
axis = (txt_embed.mean(0) - vis_embed.mean(0))
axis = axis / axis.norm()
print(f"\nAxis shape: {axis.shape}, norm: {axis.norm():.4f}")

# Test: run without hook
prompt = "Q: If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right.\nA:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
device = next(model.parameters()).device
input_ids = input_ids.to(device)

with torch.no_grad():
    out_no_hook = model.generate(input_ids, max_new_tokens=10, do_sample=False)
text_no_hook = tokenizer.decode(out_no_hook[0, input_ids.shape[1]:], skip_special_tokens=True)
print(f"\nNo hook: '{text_no_hook}'")

# Register hook with debug info
hook_calls = [0]
proj_norms = []

def debug_hook(module, input, output):
    h = output[0]
    ax = axis.to(h.device)
    proj = (h.float() * ax).sum(dim=-1, keepdim=True)
    proj_norm = proj.abs().mean().item()
    proj_norms.append(proj_norm)
    h_mod = h.float() - proj * ax
    h_mod = h_mod.to(h.dtype)
    hook_calls[0] += 1
    if hook_calls[0] <= 3:
        print(f"  Hook fired! Layer output shape={h.shape}, device={h.device}, "
              f"proj_norm={proj_norm:.6f}, delta_norm={(h.float()-h_mod.float()).norm().item():.6f}")
    return (h_mod,) + output[1:]

hooks = []
for i in range(8):
    h = model.model.layers[i].register_forward_hook(debug_hook)
    hooks.append(h)
print(f"\nRegistered {len(hooks)} hooks on layers 0-7")

# Test: run with hook
hook_calls[0] = 0
proj_norms.clear()
with torch.no_grad():
    out_hook = model.generate(input_ids, max_new_tokens=10, do_sample=False)
text_hook = tokenizer.decode(out_hook[0, input_ids.shape[1]:], skip_special_tokens=True)
print(f"\nWith hook: '{text_hook}'")
print(f"Hook was called {hook_calls[0]} times")
print(f"Avg proj_norm: {sum(proj_norms)/len(proj_norms):.6f}" if proj_norms else "No projections")
print(f"Texts identical: {text_no_hook == text_hook}")

for h in hooks:
    h.remove()
