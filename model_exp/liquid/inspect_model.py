#!/usr/bin/env python3
"""
Inspect Liquid_V1_7B model architecture.
Verify layer count, hidden dim, vocab size, and token ranges
before running the full experiment.

Usage:
  python inspect_model.py --gpu 0
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Junfeng5/Liquid_V1_7B"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    print(f"  Vocab size (tokenizer): {tokenizer.vocab_size}")
    print(f"  Len(tokenizer):         {len(tokenizer)}")

    # Check for special image tokens
    for name in ["[boi]", "[eoi]", "<image>", "<img>", "boi", "eoi"]:
        tid = tokenizer.convert_tokens_to_ids(name)
        if tid != tokenizer.unk_token_id:
            print(f"  Special token '{name}' -> id {tid}")

    print("\nLoading model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Architecture info
    config = model.config
    print(f"\n=== Model Architecture ===")
    print(f"  Model class:       {type(model).__name__}")
    print(f"  Num layers:        {config.num_hidden_layers}")
    print(f"  Hidden size:       {config.hidden_size}")
    print(f"  Num attention heads: {config.num_attention_heads}")
    print(f"  Vocab size (config): {config.vocab_size}")
    if hasattr(config, 'intermediate_size'):
        print(f"  Intermediate size: {config.intermediate_size}")
    if hasattr(config, 'tie_word_embeddings'):
        print(f"  Tie word embeddings: {config.tie_word_embeddings}")

    # Embedding matrix
    embed = model.model.embed_tokens.weight.data
    print(f"\n=== Embedding Matrix ===")
    print(f"  Shape: {embed.shape}")

    # Determine text vs visual token ranges
    # Liquid: original Gemma vocab (~256K) + 8192 visual tokens appended
    gemma_vocab_size = 256000  # Standard Gemma tokenizer size
    total_vocab = embed.shape[0]
    num_visual = total_vocab - gemma_vocab_size

    print(f"\n=== Token Ranges (estimated) ===")
    print(f"  Text tokens:   0 - {gemma_vocab_size - 1} ({gemma_vocab_size} tokens)")
    print(f"  Visual tokens: {gemma_vocab_size} - {total_vocab - 1} ({num_visual} tokens)")

    # Verify by checking embedding norms
    txt_norms = embed[:gemma_vocab_size].float().norm(dim=1)
    vis_norms = embed[gemma_vocab_size:].float().norm(dim=1)
    print(f"\n=== Embedding Norms ===")
    print(f"  Text  - mean: {txt_norms.mean():.4f}, std: {txt_norms.std():.4f}")
    print(f"  Visual - mean: {vis_norms.mean():.4f}, std: {vis_norms.std():.4f}")

    # Compute text↔visual axis
    txt_centroid = embed[:gemma_vocab_size].float().mean(dim=0)
    vis_centroid = embed[gemma_vocab_size:].float().mean(dim=0)
    axis = txt_centroid - vis_centroid
    axis_norm = axis.norm()
    print(f"\n=== Text↔Visual Axis ===")
    print(f"  Axis norm (before normalization): {axis_norm.item():.6f}")
    print(f"  Cosine similarity(txt_centroid, vis_centroid): "
          f"{torch.nn.functional.cosine_similarity(txt_centroid.unsqueeze(0), vis_centroid.unsqueeze(0)).item():.4f}")

    # Layer access test
    print(f"\n=== Layer Access Test ===")
    n_layers = config.num_hidden_layers
    print(f"  model.model.layers[0]: {type(model.model.layers[0]).__name__}")
    print(f"  model.model.layers[{n_layers-1}]: {type(model.model.layers[n_layers-1]).__name__}")
    print(f"  Total layers accessible: {len(model.model.layers)}")

    # Quick inference test
    print(f"\n=== Quick Inference Test ===")
    prompt = "Q: What is 2 + 3?\nA:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=32, do_sample=False)
    gen = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)
    print(f"  Prompt: {prompt}")
    print(f"  Generated: {gen[:200]}")

    print("\n=== Inspection Complete ===")


if __name__ == "__main__":
    main()
