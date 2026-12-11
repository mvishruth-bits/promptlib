"""Sends a prompt to an AI model and returns its reply.
Small models run on this laptop (Ollama). gpt-oss-20b runs online, on Groq's servers,
reached either directly or through OpenRouter (which has no free-plan daily limit)."""
import os
import time

import httpx

# our name for the model -> (where it runs, that service's name for it)
MODELS = {
    "qwen3-4b": ("ollama", "qwen3:4b"),
    "deepseek-r1-8b": ("ollama", "deepseek-r1:8b"),
    "gpt-oss-20b": ("openrouter", "openai/gpt-oss-20b"),   # change "openrouter" to "groq" to call Groq directly
}


# Online services: web address, and the name of its key in the .env file
SERVICES = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}


def read_key(name):
    """Reads an API key from the .env file, so the key never sits in the code."""
    if name in os.environ:
        return os.environ[name]
    for line in open(".env"):
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError(f"No {name} found. Put it in the .env file.")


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


def ask_online(service, prompt_text, name, params):
    url, key_name = SERVICES[service]
    extra = {}
    if service == "openrouter":   # always use Groq's servers, so results match our direct Groq runs
        extra = {"provider": {"order": ["groq"], "allow_fallbacks": False}}
    response = httpx.post(
        url,
        headers={"Authorization": f"Bearer {read_key(key_name)}"},
        json={
            **extra,
            "model": name,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": params["temperature"],
            "max_tokens": params["max_tokens"],
            "seed": 42,
        },
        timeout=600,
    )
    if response.status_code == 429:  # too many requests: wait as long as the service says, then try again
        wait = float(response.headers.get("retry-after", 30))
        print(f"  ({service} rate limit: waiting {wait:.0f}s)", flush=True)
        time.sleep(wait + 1)
        return ask_online(service, prompt_text, name, params)
    response.raise_for_status()
    data = response.json()
    if data["choices"][0]["finish_reason"] == "length":
        print("WARNING: the model ran out of tokens before it finished. Try a higher max_tokens.")
    usage = data["usage"]
    text = data["choices"][0]["message"]["content"] or ""   # empty if it ran out of tokens while thinking
    return text, usage["prompt_tokens"], usage["completion_tokens"]


def ask_with_details(prompt_text, model, params):
    """Returns the reply, plus how long it took and how many tokens it used."""
    start = time.time()
    where, name = MODELS[model]
    if where == "ollama":
        text, input_tokens, output_tokens = ask_ollama(prompt_text, name, params)
    else:
        text, input_tokens, output_tokens = ask_online(where, prompt_text, name, params)
    return {
        "text": text,
        "seconds": time.time() - start,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def ask(prompt_text, model, params):
    """Returns just the reply."""
    return ask_with_details(prompt_text, model, params)["text"]
