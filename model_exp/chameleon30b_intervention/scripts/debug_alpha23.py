import os, torch
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5"
from transformers import AutoTokenizer, ChameleonForConditionalGeneration

MODEL_PATH = "./LLMs/chameleon-30b"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = ChameleonForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
model.eval()

embed = model.model.embed_tokens.weight.data.cpu().float()
axis = (embed[16384:].mean(0) - embed[4:8192].mean(0))
axis = axis / axis.norm()

# 3-shot prompt for navigate
prompt = "Q: If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right.\nA: Yes\n\nQ: If you follow these instructions, do you return to the starting point? Turn left. Take 2 steps. Turn right. Take 3 steps.\nA: No\n\nQ: If you follow these instructions, do you return to the starting point? Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step. Turn right. Take 1 step.\nA: No\n\nQ: If you follow these instructions, do you return to the starting point? Turn left. Turn left. Take 3 steps. Turn right. Take 2 steps. Turn left.\nA:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(next(model.parameters()).device)

# Test alpha 1.5, 2, 3, 4
for alpha in [1, 1.5, 2, 3, 4]:
    def make_hook(a):
        def hook(module, input, output):
            h = output[0]
            ax = axis.to(h.device)
            proj = (h.float() * ax).sum(dim=-1, keepdim=True)
            h_mod = h.float() - a * proj * ax
            return (h_mod.to(h.dtype),) + output[1:]
        return hook
    hooks = [model.model.layers[i].register_forward_hook(make_hook(alpha)) for i in range(48)]
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=10, do_sample=False)
    for h in hooks: h.remove()
    text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"Alpha={alpha:<4}: '{text}'")

# Also try only late layers (L36-47) with alpha=1 to see layer-specific effect
for layer_range, label in [((36, 48), "L36-47"), ((0, 12), "L0-11"), ((24, 36), "L24-35")]:
    def hook(module, input, output):
        h = output[0]
        ax = axis.to(h.device)
        proj = (h.float() * ax).sum(dim=-1, keepdim=True)
        h_mod = h.float() - proj * ax
        return (h_mod.to(h.dtype),) + output[1:]
    hooks = [model.model.layers[i].register_forward_hook(hook) for i in range(*layer_range)]
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=10, do_sample=False)
    for h in hooks: h.remove()
    text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"{label}: '{text}'")
