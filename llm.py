"""Sends a prompt to an AI model and returns its reply.
Small models run on this laptop (Ollama). gpt-oss-20b runs online (Groq)."""
import os
import time

import httpx

# our name for the model -> (where it runs, that service's name for it)
MODELS = {
    "qwen3-4b": ("ollama", "qwen3:4b"),
    "deepseek-r1-8b": ("ollama", "deepseek-r1:8b"),
    "gpt-oss-20b": ("groq", "openai/gpt-oss-20b"),
}


def read_groq_key():
    """Reads GROQ_API_KEY from the .env file, so the key never sits in the code."""
    if "GROQ_API_KEY" in os.environ:
        return os.environ["GROQ_API_KEY"]
    for line in open(".env"):
        if line.startswith("GROQ_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("No GROQ_API_KEY found. Put it in the .env file.")


def ask_ollama(prompt_text, name, params):
    response = httpx.post(
        "http://localhost:11434/api/chat",
        json={
            "model": name,
            "messages": [{"role": "user", "content": prompt_text}],
            "stream": False,
            "think": params.get("think", False),
            "options": {
                "temperature": params["temperature"],
                "num_predict": params["max_tokens"],
                "num_ctx": 16384,  # how much text the model can handle at once
                "seed": 42,        # helps us get the same answer each time
            },
        },
        timeout=600,
    )
    response.raise_for_status()
    data = response.json()
    if data["done_reason"] == "length":
        print("WARNING: the model ran out of tokens before it finished. Try a higher max_tokens.")
    return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


def ask_groq(prompt_text, name, params):
    response = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {read_groq_key()}"},
        json={
            "model": name,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": params["temperature"],
            "max_completion_tokens": params["max_tokens"],
            "seed": 42,
        },
        timeout=600,
    )
    if response.status_code == 429:  # too many requests: wait and try once more
        time.sleep(30)
        return ask_groq(prompt_text, name, params)
    response.raise_for_status()
    data = response.json()
    if data["choices"][0]["finish_reason"] == "length":
        print("WARNING: the model ran out of tokens before it finished. Try a higher max_tokens.")
    usage = data["usage"]
    return data["choices"][0]["message"]["content"], usage["prompt_tokens"], usage["completion_tokens"]


def ask_with_details(prompt_text, model, params):
    """Returns the reply, plus how long it took and how many tokens it used."""
    start = time.time()
    where, name = MODELS[model]
    ask = ask_groq if where == "groq" else ask_ollama
    text, input_tokens, output_tokens = ask(prompt_text, name, params)
    return {
        "text": text,
        "seconds": time.time() - start,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def ask(prompt_text, model, params):
    """Returns just the reply."""
    return ask_with_details(prompt_text, model, params)["text"]
