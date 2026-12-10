"""Counts the tokens in every prompt with the Qwen3 tokenizer, to prove the registry has at least 4,000.

    .venv/bin/python token_count.py

The first run downloads Qwen3's tokenizer file (a few MB) from Hugging Face.
We count each prompt's template: its instructions, business rules, few-shot examples and format rules.
The catalogue and JSON schema that are filled in at run time are not counted.
"""
from tokenizers import Tokenizer

import registry

tokenizer = Tokenizer.from_pretrained("Qwen/Qwen3-4B")

print(f"{'prompt':22} {'version':8} {'tokens':>6}")
latest_total = 0
for prompt in registry.list_prompts():
    tokens = len(tokenizer.encode(prompt["template"]).ids)
    is_latest = prompt["version"] == registry.get(prompt["id"])["version"]
    flag = "" if tokens >= 500 else "  <- under 500"
    print(f"{prompt['id']:22} {prompt['version']:8} {tokens:6}{'  (latest)' if is_latest else ''}{flag}")
    if is_latest:
        latest_total += tokens

print(f"\nLatest version of each prompt, together: {latest_total} tokens "
      f"({'meets' if latest_total >= 4000 else 'BELOW'} the 4,000 minimum)")
