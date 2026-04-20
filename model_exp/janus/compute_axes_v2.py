#!/usr/bin/env python3
"""Compute per-layer text<->visual DiffMean axes for Janus-Pro-7B (REAL images).

Loads the full MultiModalityCausalLM (SigLIP + aligner + Llama), processes real
COCO images through the understanding pathway (SigLIP -> aligner -> inject into
<image_N> placeholder positions via inputs_embeds), collects per-layer hidden
states, and computes DiffMean = normalize(text_centroid - visual_centroid) at
each of the 30 language layers.

Output: results_v2/layer_axes_real.pt
"""
import os
import glob
import json
import argparse
import torch
from tqdm import tqdm
from PIL import Image
from janus.models import MultiModalityCausalLM, VLChatProcessor

JANUS_PATH = "./LLMs/Janus-Pro-7B"
IMAGE_DIR = "./pilot/begel/coco_images"
OUTPUT_DIR = "./pilot/exp_janus/results_v2"
NUM_LAYERS = 30

QUESTION_TEMPLATES = [
    "Describe the image in detail.",
    "What objects do you see in this picture?",
    "What is happening in this scene?",
    "Describe the spatial layout of objects in the image.",
    "What is the main subject of this image?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--n_images", type=int, default=50)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading Janus-Pro-7B (full multimodal)...")
    processor = VLChatProcessor.from_pretrained(JANUS_PATH)
    tokenizer = processor.tokenizer
    mm = MultiModalityCausalLM.from_pretrained(JANUS_PATH, torch_dtype=torch.bfloat16)
    mm = mm.to("cuda").eval()
    lm = mm.language_model
    print(f"  lang layers: {lm.config.num_hidden_layers}, hidden {lm.config.hidden_size}")

    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))[: args.n_images]
    print(f"  images: {len(image_paths)} from {IMAGE_DIR}")

    layer_text_states = [[] for _ in range(NUM_LAYERS)]
    layer_vis_states = [[] for _ in range(NUM_LAYERS)]
    layer_hidden = [None] * NUM_LAYERS

    def make_collector(idx):
        def hook(module, inp, output):
            h = output[0] if isinstance(output, tuple) else output
            layer_hidden[idx] = h.detach().float()
            return output
        return hook

    hooks = [lm.model.layers[i].register_forward_hook(make_collector(i)) for i in range(NUM_LAYERS)]

    print(f"\nCollecting hidden states on {len(image_paths)} real images...")
    for i, img_path in enumerate(tqdm(image_paths)):
        question = QUESTION_TEMPLATES[i % len(QUESTION_TEMPLATES)]
        conv = [
            {"role": "User",
             "content": f"<image_placeholder>\n{question}",
             "images": [img_path]},
            {"role": "Assistant", "content": ""},
        ]
        pil_images = [Image.open(img_path).convert("RGB")]
        prepared = processor(conversations=conv, images=pil_images, force_batchify=True).to("cuda")

        inputs_embeds = mm.prepare_inputs_embeds(
            input_ids=prepared.input_ids,
            pixel_values=prepared.pixel_values.to(dtype=torch.bfloat16),
            images_seq_mask=prepared.images_seq_mask,
            images_emb_mask=prepared.images_emb_mask,
        )

        with torch.no_grad():
            lm(inputs_embeds=inputs_embeds, attention_mask=prepared.attention_mask)

        vis_mask = prepared.images_seq_mask[0]  # [T] bool, True at visual positions
        attn = prepared.attention_mask[0].bool()
        text_mask = attn & (~vis_mask)

        for li in range(NUM_LAYERS):
            h = layer_hidden[li][0]
            vm = vis_mask.to(h.device)
            tm = text_mask.to(h.device)
            if tm.any():
                layer_text_states[li].append(h[tm].mean(0).cpu())
            if vm.any():
                layer_vis_states[li].append(h[vm].mean(0).cpu())

    for h in hooks:
        h.remove()

    axes = []
    diagnostics = {"n_images": len(image_paths), "layers": {}}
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
    save_path = os.path.join(OUTPUT_DIR, "layer_axes_real.pt")
    torch.save({"axes": axes_tensor, "diagnostics": diagnostics,
                "source": "real_coco_siglip_understanding"}, save_path)
    print(f"\nSaved {NUM_LAYERS} per-layer axes to {save_path}")
    with open(os.path.join(OUTPUT_DIR, "axes_diagnostics_real.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)


if __name__ == "__main__":
    main()
