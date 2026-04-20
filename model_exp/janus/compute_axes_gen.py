#!/usr/bin/env python3
"""Compute per-layer text<->visual DiffMean axes for Janus-Pro-7B (GENERATION path).

Uses the Generation-side visual pathway (what corresponds to Chameleon/Emu3's
discrete visual tokens):
  - Load MultiModalityCausalLM with gen_vision_model (VQ-16, codebook=16384)
  - Encode each COCO image with gen_vision_model -> 576 discrete VQ code ids
  - Convert codes to LLM-space embeddings via mm.prepare_gen_img_embeds
    (= gen_aligner(gen_embed(code_ids))), shape [B, 576, 4096]
  - Build interleaved sequence:
        [text prefix tokens]
        <begin_of_image>
        [576 gen-visual embeddings]
        <end_of_image>
        [text suffix tokens]
    and feed to language_model via inputs_embeds (single causal forward)
  - Collect per-layer hidden states, compute DiffMean = text_centroid - visual_centroid

This is the Janus-side counterpart to BAGEL's gen-path method (which was the
only one that reproduced the Chameleon spatial-selective pattern).

Output: results_v3/layer_axes_gen.pt
"""
import os
import glob
import json
import argparse
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms

from janus.models import MultiModalityCausalLM, VLChatProcessor

JANUS_PATH = "./LLMs/Janus-Pro-7B"
IMAGE_DIR = "./pilot/begel/coco_images"
OUTPUT_DIR = "./pilot/exp_janus/results_v3"
NUM_LAYERS = 30

BOI_ID = 100016  # <begin_of_image>
EOI_ID = 100593  # <end_of_image>

QUESTION_TEMPLATES = [
    "Describe the image in detail.",
    "What objects do you see in this picture?",
    "What is happening in this scene?",
    "Describe the spatial layout of objects in the image.",
    "What is the main subject of this image?",
]


def preprocess_for_vq(pil_img, size=384):
    """Janus VQ expects 384x384 normalized to [-1, 1]."""
    tf = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),                    # [0,1], CHW
        transforms.Normalize([0.5]*3, [0.5]*3),   # -> [-1, 1]
    ])
    return tf(pil_img.convert("RGB"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_images", type=int, default=50)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading Janus-Pro-7B (full, gen_vision_model included)...")
    processor = VLChatProcessor.from_pretrained(JANUS_PATH)
    tokenizer = processor.tokenizer
    mm = MultiModalityCausalLM.from_pretrained(JANUS_PATH, torch_dtype=torch.bfloat16)
    mm = mm.to("cuda").eval()
    lm = mm.language_model
    print(f"  lang layers: {lm.config.num_hidden_layers}, hidden {lm.config.hidden_size}")

    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))[: args.n_images]
    print(f"  images: {len(image_paths)}")

    # Layer-wise accumulators
    layer_text_states = [[] for _ in range(NUM_LAYERS)]
    layer_vis_states = [[] for _ in range(NUM_LAYERS)]
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(idx):
        def hook(module, inp, output):
            h = output[0] if isinstance(output, tuple) else output
            layer_hidden[idx] = h.detach().float()
            return output
        return hook

    hooks = [lm.model.layers[i].register_forward_hook(make_collector(i))
             for i in range(NUM_LAYERS)]

    print(f"\nCollecting hidden states on {len(image_paths)} real images (gen path)...")
    code_stats = []
    for i, img_path in enumerate(tqdm(image_paths)):
        question = QUESTION_TEMPLATES[i % len(QUESTION_TEMPLATES)]

        # ── 1) Encode image with gen_vision_model VQ ──────────────────────────
        pil = Image.open(img_path)
        pv = preprocess_for_vq(pil).unsqueeze(0).to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            _, _, info = mm.gen_vision_model.encode(pv)
            code_ids = info[2]  # flat tensor of length 576 (24x24)
        code_ids = code_ids.view(1, -1).long()  # [1, 576]
        code_stats.append({"n_codes": code_ids.shape[1],
                           "min": code_ids.min().item(),
                           "max": code_ids.max().item()})

        # ── 2) Convert VQ codes to LLM-space embeddings ───────────────────────
        with torch.no_grad():
            vis_embeds = mm.prepare_gen_img_embeds(code_ids)  # [1, 576, 4096]

        # ── 3) Build interleaved sequence:
        #    USER: <question>\n<boi> [576 gen embeds] <eoi>\nASSISTANT:
        prefix_text = f"USER: {question}\n"
        suffix_text = "\nASSISTANT:"
        prefix_ids = torch.tensor(
            [tokenizer.encode(prefix_text, add_special_tokens=True)],
            device="cuda", dtype=torch.long)
        suffix_ids = torch.tensor(
            [tokenizer.encode(suffix_text, add_special_tokens=False)],
            device="cuda", dtype=torch.long)
        boi_ids = torch.tensor([[BOI_ID]], device="cuda", dtype=torch.long)
        eoi_ids = torch.tensor([[EOI_ID]], device="cuda", dtype=torch.long)

        embed = lm.model.embed_tokens
        prefix_emb = embed(prefix_ids)
        suffix_emb = embed(suffix_ids)
        boi_emb = embed(boi_ids)
        eoi_emb = embed(eoi_ids)

        inputs_embeds = torch.cat(
            [prefix_emb, boi_emb, vis_embeds.to(prefix_emb.dtype), eoi_emb, suffix_emb],
            dim=1,
        )  # [1, L, 4096]

        # Build masks
        L_pref = prefix_emb.shape[1]
        L_vis = vis_embeds.shape[1]
        T = inputs_embeds.shape[1]
        vis_mask = torch.zeros(T, dtype=torch.bool)
        vis_mask[L_pref + 1 : L_pref + 1 + L_vis] = True  # skip BOI
        text_mask = ~vis_mask
        # Treat BOI/EOI as text for mask purposes — they're language-vocab tokens
        attention_mask = torch.ones(1, T, device="cuda", dtype=torch.long)

        # ── 4) Forward through LM ─────────────────────────────────────────────
        with torch.no_grad():
            lm(inputs_embeds=inputs_embeds, attention_mask=attention_mask)

        for li in range(NUM_LAYERS):
            h = layer_hidden[li][0]  # [T, 4096]
            vm = vis_mask.to(h.device)
            tm = text_mask.to(h.device)
            if tm.any():
                layer_text_states[li].append(h[tm].mean(0).cpu())
            if vm.any():
                layer_vis_states[li].append(h[vm].mean(0).cpu())

    for h in hooks:
        h.remove()

    # Quick VQ code stats
    print(f"\nVQ code stats: n_codes={code_stats[0]['n_codes']}, "
          f"overall min={min(s['min'] for s in code_stats)}, "
          f"max={max(s['max'] for s in code_stats)}")

    axes = []
    diagnostics = {"n_images": len(image_paths), "source": "gen_path_real_coco_vq",
                   "layers": {}}
    print(f"\n{'Layer':>6} {'sep':>10} {'txt_norm':>10} {'vis_norm':>10} {'proj_ratio':>12}")
    print("-" * 56)
    for i in range(NUM_LAYERS):
        txt_mean = torch.stack(layer_text_states[i]).mean(0)
        vis_mean = torch.stack(layer_vis_states[i]).mean(0)
        diff = txt_mean - vis_mean
        sep = diff.norm().item()
        axis = diff / diff.norm()
        axes.append(axis)
        txt_norm = txt_mean.norm().item()
        vis_norm = vis_mean.norm().item()
        all_h = torch.stack(layer_text_states[i] + layer_vis_states[i])
        proj_ratio = (all_h @ axis).abs().mean().item() / all_h.norm(dim=-1).mean().item()
        print(f"{i:>6} {sep:>10.3f} {txt_norm:>10.3f} {vis_norm:>10.3f} {proj_ratio:>12.6f}")
        diagnostics["layers"][i] = {
            "separation": sep, "txt_centroid_norm": txt_norm,
            "vis_centroid_norm": vis_norm, "projection_ratio": proj_ratio,
        }

    axes_tensor = torch.stack(axes)
    save_path = os.path.join(OUTPUT_DIR, "layer_axes_gen.pt")
    torch.save({"axes": axes_tensor, "diagnostics": diagnostics,
                "source": "gen_path_real_coco_vq"}, save_path)
    print(f"\nSaved {NUM_LAYERS} per-layer axes to {save_path}")
    with open(os.path.join(OUTPUT_DIR, "axes_diagnostics_gen.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)


if __name__ == "__main__":
    main()
