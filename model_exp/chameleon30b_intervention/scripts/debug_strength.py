"""
Test intervention strength on 30B.
1. Check hidden state norms vs projection norms
2. Try scaled intervention (alpha=5, 10, 50)
3. Try random noise injection as a sanity check
"""
import os, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"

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

# Compute axis
embed = model.model.embed_tokens.weight.data.cpu().float()
vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
txt_embed = embed[RESERVED_END:]
axis = (txt_embed.mean(0) - vis_embed.mean(0))
axis = axis / axis.norm()

prompt = "Q: If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.\nA: Yes\n\nQ: If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.\nA: No\n\nQ: If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.\nA: No\n\nQ: If you follow these instructions, do you return to the starting point? Turn left. Turn left. Take 3 steps. Turn right. Take 2 steps. Turn left.\nA:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
device = next(model.parameters()).device
input_ids = input_ids.to(device)

# Baseline
with torch.no_grad():
    out = model.generate(input_ids, max_new_tokens=10, do_sample=False)
base_text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
print(f"Baseline: '{base_text}'")

# First: measure hidden state norms and projection magnitudes at each layer
h_norms = []
proj_norms = []
def measure_hook(module, input, output):
    h = output[0]
    h_norm = h.float().norm(dim=-1).mean().item()
    ax = axis.to(h.device)
    proj = (h.float() * ax).sum(dim=-1, keepdim=True).abs().mean().item()
    h_norms.append(h_norm)
    proj_norms.append(proj)
    return output

hooks = []
for i in range(48):
    hooks.append(model.model.layers[i].register_forward_hook(measure_hook))
with torch.no_grad():
    model.generate(input_ids, max_new_tokens=1, do_sample=False)
for h in hooks:
    h.remove()

print(f"\nHidden state norms vs projection norms (first forward pass):")
print(f"{'Layer':<8} {'H norm':>10} {'Proj':>10} {'Ratio':>10}")
for i in range(0, 48, 4):
    ratio = proj_norms[i] / h_norms[i] if h_norms[i] > 0 else 0
    print(f"L{i:<7} {h_norms[i]:>10.2f} {proj_norms[i]:>10.4f} {ratio:>10.6f}")

# Test scaled interventions on ALL 48 layers
for alpha in [1, 5, 10, 50, 100]:
    def make_scaled_hook(a):
        def hook(module, input, output):
            h = output[0]
            ax = axis.to(h.device)
            proj = (h.float() * ax).sum(dim=-1, keepdim=True)
            h_mod = h.float() - a * proj * ax
            h_mod = h_mod.to(h.dtype)
            return (h_mod,) + output[1:]
        return hook

    hooks = []
    for i in range(48):
        hooks.append(model.model.layers[i].register_forward_hook(make_scaled_hook(alpha)))
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=10, do_sample=False)
    for h in hooks:
        h.remove()
    text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"Alpha={alpha:<4}: '{text}'")

# Random noise injection sanity check
for noise_std in [0.1, 1.0, 5.0]:
    def make_noise_hook(std):
        def hook(module, input, output):
            h = output[0]
            noise = torch.randn_like(h.float()) * std
            h_mod = (h.float() + noise).to(h.dtype)
            return (h_mod,) + output[1:]
        return hook

    hooks = []
    for i in range(48):
        hooks.append(model.model.layers[i].register_forward_hook(make_noise_hook(noise_std)))
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=10, do_sample=False)
    for h in hooks:
        h.remove()
    text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"Noise={noise_std:<4}: '{text}'")
