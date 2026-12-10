"""The prompt registry: finds a prompt in the prompts folder and fills in its blanks."""
from pathlib import Path

import yaml
from jinja2 import Environment, StrictUndefined

PROMPTS_FOLDER = Path(__file__).parent / "prompts"


def list_prompts():
    """Load every prompt file."""
    return [yaml.safe_load(f.read_text()) for f in sorted(PROMPTS_FOLDER.glob("*.yaml"))]


def get(prompt_id, version="latest", model=None):
    """Find one prompt. Example: get("question_router", version="1.0.0", model="qwen3-4b")"""
    matches = [p for p in list_prompts() if p["id"] == prompt_id]
    if version != "latest":
        matches = [p for p in matches if p["version"] == version]
    if not matches:
        raise ValueError(f"No prompt called {prompt_id} with version {version}")

    # "1.10.0" becomes [1, 10, 0], so that 1.10.0 counts as newer than 1.9.0
    prompt = max(matches, key=lambda p: [int(n) for n in p["version"].split(".")])

    # Start with the default settings, then apply this model's own settings on top
    prompt["params"] = {**prompt["default_params"], **prompt["model_variants"].get(model, {})}
    return prompt


def render(prompt, **blanks):
    """Fill in the {{ blanks }}. StrictUndefined gives an error if we forget one."""
    return Environment(undefined=StrictUndefined).from_string(prompt["template"]).render(**blanks)
