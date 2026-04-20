#!/usr/bin/env python3
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained('Junfeng5/Liquid_V1_7B', trust_remote_code=True)
print('Chat template:', tok.chat_template[:500] if tok.chat_template else 'None')
print('Special tokens:', tok.special_tokens_map)

messages = [{'role': 'user', 'content': 'What is 2+3?'}]
try:
    formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print('Formatted:', repr(formatted))
except Exception as e:
    print('Chat template error:', e)

# Test different prompt formats
prompts = [
    # Original CoT
    "Q: not ( True ) and ( True ) is\nLet's think step by step.\nA:",
    # Gemma instruction format
    "<start_of_turn>user\nQ: not ( True ) and ( True ) is\nAnswer with True or False. Let's think step by step.<end_of_turn>\n<start_of_turn>model\n",
    # Simple direct
    "Evaluate the following boolean expression. Answer with True or False.\n\nnot ( True ) and ( True ) is\n\nAnswer:",
    # Few-shot
    "Evaluate boolean expressions.\n\nnot ( True ) and ( True ) = False\nnot ( not True ) and True = True\nTrue and ( True and False ) is\nAnswer:",
]

for i, p in enumerate(prompts):
    print(f"\n--- Prompt {i} ---")
    print(repr(p[:100]))
