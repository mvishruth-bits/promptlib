# Marketing metadata explorer: a versioned prompt registry

A chatbot that helps data engineers and business analysts in marketing find out which columns
exist, what the columns and their labels mean, who owns the data and when it was last updated.
It runs four prompts in a row, each stored as a versioned YAML file and checked with Pydantic.

```
question → question_router → metadata_answerer → governance_checker → response_writer → reply
           (what is asked?)   (find the facts)    (are they right?)    (write it nicely)
```

All catalogue data is made up. See [DATA_STATEMENT.md](DATA_STATEMENT.md).

## Setup

You need Python 3.11+, [Ollama](https://ollama.com) and an [OpenRouter](https://openrouter.ai) API key (gpt-oss-20b runs on Groq through OpenRouter).

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull deepseek-r1:8b
echo "OPENROUTER_API_KEY=your-key-here" > .env
```

## Reproduce the evaluation (one command)

```
.venv/bin/python evaluate.py --prompt question_router --model qwen3-4b --prompt-version 1.2.0
```

- `--prompt`: question_router, metadata_answerer, governance_checker or response_writer
- `--model`: qwen3-4b, deepseek-r1-8b or gpt-oss-20b
- `--prompt-version`: a version such as 1.0.0, or latest

Temperature is 0 and the seed is 42 for every model, and the test date is fixed at 1 December 2026.
Per-case results go to `results/<model>/<prompt>_v<version>.csv`, and one summary line per run
goes to `results/summary.csv`. To run every prompt on every model (1–2 hours on a laptop):

```
sh run_all.sh
```

## Other commands

| Command | What it does |
|---|---|
| `.venv/bin/python token_count.py` | Counts each prompt's tokens with the Qwen3 tokenizer |
| `.venv/bin/python pipeline.py "Who owns the leads table?"` | Asks the chatbot one question |
| `.venv/bin/streamlit run app.py --server.address localhost` | Opens the chat page |
| `.venv/bin/python schemas.py` | Shows Pydantic accepting and rejecting example answers |

## Files

| File | What it holds |
|---|---|
| `prompts/*.yaml` | The prompts, one file per version, with their metadata |
| `registry.py` | `list_prompts()`, `get(id, version, model)` and `render(prompt, **blanks)` |
| `schemas.py` | Pydantic input and output models for every prompt, with business-rule validators |
| `catalogue/catalogue.yaml` | The made-up metadata catalogue: 4 domains, 6 tables |
| `golden_set.jsonl` | 20 test questions with expected answers, category and difficulty |
| `evaluate.py` | Runs the golden set on one prompt and one model |
| `models.yaml` | Each model's provider, quantisation, hardware and price |
| `model_routing.yaml` | Which model answers which kind of question |
| `llm.py` | Sends prompts to Ollama (local) or to Groq, directly or through OpenRouter (hosted) |
| `pipeline.py`, `app.py` | The chatbot, and its Streamlit chat page |

---

*Disclaimer: a Claude AI assistant was used while building this project.*
