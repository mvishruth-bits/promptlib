"""Run every golden test case with one command. For now, it tests the router.

    .venv/bin/python evaluate.py --model qwen3-4b --prompt-version latest
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

from pydantic import ValidationError

import llm
import registry
from schemas import RouterOutput
from tables import label_list, table_list

# 1. Read the options typed after "evaluate.py"
options = argparse.ArgumentParser()
options.add_argument("--model", default="qwen3-4b")
options.add_argument("--prompt-version", default="latest")
options.add_argument("--limit", type=int, help="only run the first few cases")
args = options.parse_args()

# 2. Load the test cases and the prompt
cases = [json.loads(line) for line in open("golden_set.jsonl")][: args.limit]
prompt = registry.get("question_router", version=args.prompt_version, model=args.model)
schema = json.dumps(RouterOutput.model_json_schema(), indent=2)


def check(reply):
    """Returns (answer, error). One of them is always None."""
    try:
        return RouterOutput.model_validate_json(reply[reply.find("{"): reply.rfind("}") + 1]), None
    except ValidationError as e:
        return None, e.errors()[0]["msg"]


# 3. Run each case
rows = []
for case in cases:
    prompt_text = registry.render(prompt, question=case["question"], table_list=table_list,
                                  label_list=label_list, output_schema=schema)
    result = llm.ask_with_details(prompt_text, args.model, prompt["params"])
    seconds, tokens_in, tokens_out = result["seconds"], result["input_tokens"], result["output_tokens"]
    answer, error = check(result["text"])
    valid_first = answer is not None
    first_error = error

    # If Pydantic rejected it, tell the model why and let it try once more
    if not valid_first:
        retry_text = f"{prompt_text}\n\nYour last reply was:\n{result['text']}\n\nIt was rejected: {error}\nTry again."
        result = llm.ask_with_details(retry_text, args.model, prompt["params"])
        seconds += result["seconds"]
        tokens_in += result["input_tokens"]
        tokens_out += result["output_tokens"]
        answer, error = check(result["text"])

    # Compare with the right answer
    expected = RouterOutput.model_validate(case["expected_router"])
    intent_ok = answer is not None and answer.intent == expected.intent
    tables_ok = answer is not None and set(answer.tables) == set(expected.tables)
    clarify_ok = answer is not None and answer.needs_clarification == expected.needs_clarification
    correct = intent_ok and tables_ok and clarify_ok
    rows.append({
        "id": case["id"], "category": case["category"], "question": case["question"],
        "valid_first_try": valid_first, "valid_after_retry": answer is not None, "first_error": first_error,
        "expected_intent": expected.intent.value, "got_intent": answer.intent.value if answer else "",
        "expected_tables": " ".join(expected.tables), "got_tables": " ".join(answer.tables) if answer else "",
        "intent_ok": intent_ok, "tables_ok": tables_ok, "clarify_ok": clarify_ok, "correct": correct,
        "seconds": round(seconds, 1), "input_tokens": tokens_in, "output_tokens": tokens_out, "reply": result["text"],
    })
    print(f"{case['id']} {'CORRECT' if correct else 'WRONG  '} {seconds:5.0f}s  {case['question']}", flush=True)

# 4. Save every row so we can study the mistakes
folder = Path("results") / args.model
folder.mkdir(parents=True, exist_ok=True)
path = folder / f"question_router_v{prompt['version']}{'_partial' if args.limit else ''}.csv"
with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

# 5. Print the scores
print(f"\nquestion_router v{prompt['version']} on {args.model}")
for name, label in [("valid_first_try", "Valid, first try"), ("valid_after_retry", "Valid, after retry"),
                    ("intent_ok", "Right intent"), ("tables_ok", "Right tables"),
                    ("clarify_ok", "Right about asking"), ("correct", "All correct")]:
    print(f"  {label:20} {sum(r[name] for r in rows)} of {len(rows)}")
times = [r["seconds"] for r in rows]
print(f"  {'Typical time':20} {statistics.median(times):.0f}s (slowest {max(times):.0f}s)")
print(f"Saved to {path}")
