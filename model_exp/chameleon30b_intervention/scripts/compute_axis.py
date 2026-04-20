#!/usr/bin/env python3
"""
Step 1: Compute the text↔visual axis for Chameleon-30B and compare with 7B.

Usage:
    python compute_axis.py --gpu 0
"""

import argparse
import os
import torch
from transformers import ChameleonForConditionalGeneration

MODEL_7B = "./LLMs/chameleon-7b"
MODEL_30B = "./LLMs/chameleon-30b"

# Both models share the same VQ-VAE vocabulary layout
VISUAL_TOKEN_START = 4
VISUAL_TOKEN_END = 8192
RESERVED_END = 16384


def compute_text_visual_axis(model, model_name=""):
    """Compute the text↔visual axis from embedding matrix."""
    embed = model.model.embed_tokens.weight.data.float()
    vis_embed = embed[VISUAL_TOKEN_START:VISUAL_TOKEN_END]
    txt_embed = embed[RESERVED_END:]

    vis_centroid = vis_embed.mean(dim=0)
    txt_centroid = txt_embed.mean(dim=0)
    axis = txt_centroid - vis_centroid
    raw_norm = axis.norm().item()
    axis_normed = axis / axis.norm()

    print(f"  {model_name}:")
    print(f"    Embedding shape: {embed.shape}")
    print(f"    Visual tokens: [{VISUAL_TOKEN_START}, {VISUAL_TOKEN_END}) → {vis_embed.shape[0]} tokens")
    print(f"    Text tokens:   [{RESERVED_END}, {embed.shape[0]}) → {txt_embed.shape[0]} tokens")
    print(f"    Visual centroid norm: {vis_centroid.norm().item():.4f}")
    print(f"    Text centroid norm:   {txt_centroid.norm().item():.4f}")
    print(f"    Raw axis norm:        {raw_norm:.4f}")
    print(f"    Axis dim:             {axis_normed.shape[0]}")

    return axis_normed, vis_centroid, txt_centroid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("=" * 60)
    print("Step 1: Compute text↔visual axis for 7B and 30B")
    print("=" * 60)

    # Load 7B (just need embeddings, CPU is fine for 7B ~14GB)
    print("\nLoading Chameleon-7B...")
    model_7b = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_7B, dtype=torch.bfloat16, device_map="cpu",
    )
    model_7b.eval()
    axis_7b, vis_c_7b, txt_c_7b = compute_text_visual_axis(model_7b, "Chameleon-7B")

    # Free 7B memory
    del model_7b
    torch.cuda.empty_cache()
    import gc; gc.collect()

    # Load 30B on GPU (too large for CPU RAM)
    print("\nLoading Chameleon-30B...")
    model_30b = ChameleonForConditionalGeneration.from_pretrained(
        MODEL_30B, dtype=torch.bfloat16, device_map="auto",
    )
    model_30b.eval()
    axis_30b, vis_c_30b, txt_c_30b = compute_text_visual_axis(model_30b, "Chameleon-30B")

    # Cosine similarity comparison
    # Note: 7B has hidden_size=4096, 30B has hidden_size=8192
    # Direct cosine similarity is only meaningful if dimensions match
    dim_7b = axis_7b.shape[0]
    dim_30b = axis_30b.shape[0]

    print(f"\n{'='*60}")
    print("Comparison")
    print(f"{'='*60}")
    print(f"  7B axis dim:  {dim_7b}")
    print(f"  30B axis dim: {dim_30b}")

    if dim_7b == dim_30b:
        cosine_sim = torch.cosine_similarity(axis_7b.unsqueeze(0),
                                              axis_30b.unsqueeze(0)).item()
        print(f"  Cosine similarity: {cosine_sim:.6f}")
        if cosine_sim > 0.95:
            print("  → Axes are nearly identical (as expected with shared VQ vocab)")
        elif cosine_sim > 0.8:
            print("  → Axes are similar but 30B weights shifted the axis")
        else:
            print("  → Axes differ significantly — 30B learned different embedding geometry")
    else:
        print(f"  ⚠ Dimensions differ ({dim_7b} vs {dim_30b}), cannot compute cosine similarity directly")
        print("  This is expected: 7B uses 4096-dim, 30B uses 8192-dim embeddings")
        print("  Both models share the same VQ-VAE codebook (8192 visual tokens),")
        print("  but the embedding dimensions differ, so the axes live in different spaces.")
        print("  The intervention is still valid — each model's axis is computed from its own embeddings.")

    # Compare centroid separations (relative magnitude)
    sep_7b = (txt_c_7b - vis_c_7b).norm().item()
    sep_30b = (txt_c_30b - vis_c_30b).norm().item()
    print(f"\n  Text-Visual centroid separation:")
    print(f"    7B:  {sep_7b:.4f}")
    print(f"    30B: {sep_30b:.4f}")
    print(f"    Ratio (30B/7B): {sep_30b/sep_7b:.4f}")

    print(f"\n{'='*60}")
    print("Step 1 complete. Both axes computed successfully.")
    print("Proceed to Step 2: intervention experiment.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
