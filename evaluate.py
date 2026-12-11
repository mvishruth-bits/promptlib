"""Run the golden set on one prompt and one model, with one command.

    .venv/bin/python evaluate.py --prompt question_router --model qwen3-4b --prompt-version latest

Each prompt is tested on its own, with fixed inputs, so a mistake in one prompt
does not spoil the test of the next one:
  question_router     the user's question         -> intent, tables, whether to ask back
  metadata_answerer   the user's question         -> found, the right columns
  governance_checker  a correct answer            -> should be approved
                      the same answer, wrong owner -> should be rejected as invented_fact
  response_writer     a correct answer            -> the reply must mention the key words
"""
import argparse
import csv
import json
import statistics
from datetime import date, timedelta
from pathlib import Path

import yaml
from pydantic import ValidationError

import llm
import registry
from schemas import AnswererOutput, CheckerOutput, ColumnFact, RouterOutput, WriterOutput
from tables import label_list, table_list, tables

TODAY = date(2026, 12, 1)                       # fixed, so results don't change from day to day
OLD_DATA_DATE = TODAY - timedelta(days=30)       # same rule as pipeline.py
catalogue_text = yaml.safe_dump(yaml.safe_load(open("catalogue/catalogue.yaml")), sort_keys=False, width=1000)
OUTPUT_MODELS = {"question_router": RouterOutput, "metadata_answerer": AnswererOutput,
                 "governance_checker": CheckerOutput, "response_writer": WriterOutput}

# 1. Read the options typed after "evaluate.py"
options = argparse.ArgumentParser()
options.add_argument("--prompt", default="question_router", choices=OUTPUT_MODELS)
options.add_argument("--model", default="qwen3-4b", choices=llm.MODELS)
options.add_argument("--prompt-version", default="latest")
options.add_argument("--limit", type=int, help="only run the first few cases")
args = options.parse_args()

output_model = OUTPUT_MODELS[args.prompt]
prompt = registry.get(args.prompt, version=args.prompt_version, model=args.model)
schema = json.dumps(output_model.model_json_schema(), indent=2)
golden = [json.loads(line) for line in open("golden_set.jsonl")]


# 2. Build the correct answer for a case from the catalogue (used to test prompts 3 and 4)
def golden_answer(case):
    facts = []
    for name in case["expected_answer"]["columns"]:
        table_name, column_name = name.split(".")
        table = next(t for t in tables if t["name"] == table_name)
        column = next(c for c in table["columns"] if c["name"] == column_name)
        facts.append(ColumnFact(table=table_name, column=column_name, meaning=column["meaning"],
                                owner=table["owner"], last_updated=table["last_updated"],
                                personal_data=column["personal_data"]))
    warnings = [f"{f.column} is personal data. Ask the owner before using it." for f in facts if f.personal_data]
    if "install base" in case["question"].lower():
        warnings.append("Joining leads to install_base drops all prospects.")
    return AnswererOutput(found=case["expected_answer"]["found"], direct_answer=case["must_say"],
                          columns=facts, warnings=warnings)


# 3. Make the list of tests for this prompt. Each test has the blanks to fill and a way to score the reply.
def mentions_all(text, words):
    return all(word.lower() in text.lower() for word in words)


def make_tests():
    tests = []
    for case in golden:
        q = case["question"]
        if args.prompt == "question_router":
            expected = RouterOutput.model_validate(case["expected_router"])  # the right answer must pass the schema too
            tests.append((case, "", {"table_list": table_list, "label_list": label_list}, expected))
            continue
        if "expected_answer" not in case:   # the router stops these cases, so later prompts never see them
            continue
        answer = golden_answer(case)
        if args.prompt == "metadata_answerer":
            tests.append((case, "", {"catalogue": catalogue_text, "old_data_date": OLD_DATA_DATE},
                          case["expected_answer"]))
        elif args.prompt == "governance_checker":
            blanks = {"catalogue": catalogue_text, "old_data_date": OLD_DATA_DATE}
            tests.append((case, "good", {**blanks, "answer": answer.model_dump_json(indent=2)}, "approve"))
            if answer.columns:   # the same answer with a made-up owner: the checker must catch it
                bad = answer.model_copy(deep=True)
                bad.columns[0].owner = "Finance team"
                tests.append((case, "wrong owner", {**blanks, "answer": bad.model_dump_json(indent=2)}, "reject"))
        elif args.prompt == "response_writer":
            check = CheckerOutput(approved=True, problems=[])
            tests.append((case, "", {"answer": answer.model_dump_json(indent=2), "check": check.model_dump_json()},
                          case["expected_answer"]["must_mention"]))
    return tests


def score(case, reply, expected):
    """Returns (correct, details): details is a short note for the results file."""
    if args.prompt == "question_router":
        intent_ok = reply.intent == expected.intent
        tables_ok = set(reply.tables) == set(expected.tables)
        clarify_ok = reply.needs_clarification == expected.needs_clarification
        return intent_ok and tables_ok and clarify_ok, {
            "expected_intent": expected.intent.value, "got_intent": reply.intent.value,
            "intent_ok": intent_ok, "tables_ok": tables_ok, "clarify_ok": clarify_ok,
            "got_tables": " ".join(reply.tables)}
    if args.prompt == "metadata_answerer":
        got = {f"{c.table}.{c.column}" for c in reply.columns}
        if not expected["columns"]:
            columns_ok = not got   # nothing should be listed when the catalogue has no answer
        elif case["expected_router"]["intent"] in ("owner_lookup", "freshness_check"):
            # owner and date belong to the whole table, so any column from that table is fine
            columns_ok = any(name.split(".")[0] in {g.split(".")[0] for g in got} for name in expected["columns"])
        else:
            columns_ok = set(expected["columns"]) <= got
        found_ok = reply.found == expected["found"]
        return found_ok and columns_ok, {"found_ok": found_ok, "columns_ok": columns_ok,
                                         "got_columns": " ".join(sorted(got)),
                                         "mentions_ok": mentions_all(reply.direct_answer, expected["must_mention"])}
    if args.prompt == "governance_checker":
        rules = [p.rule.value for p in reply.problems]
        if expected == "approve":
            return reply.approved, {"expected": "approve", "got_rules": " ".join(rules)}
        return (not reply.approved) and "invented_fact" in rules, {"expected": "reject", "got_rules": " ".join(rules)}
    if args.prompt == "response_writer":
        return mentions_all(reply.reply, expected), {"must_mention": ", ".join(expected)}


def parse(text):
    """Returns (reply, error). One of them is always None."""
    try:
        return output_model.model_validate_json(text[text.find("{"): text.rfind("}") + 1]), None
    except ValidationError as e:
        return None, e.errors()[0]["msg"]


# 4. Run each test
tests = make_tests()[: args.limit]
rows = []
for case, variant, blanks, expected in tests:
    prompt_text = registry.render(prompt, question=case["question"], output_schema=schema, **blanks)
    result = llm.ask_with_details(prompt_text, args.model, prompt["params"])
    seconds, tokens_in, tokens_out = result["seconds"], result["input_tokens"], result["output_tokens"]
    reply, error = parse(result["text"])
    valid_first, first_error = reply is not None, error

    # Repair: if Pydantic rejected it, tell the model why and let it try once more
    if not valid_first:
        retry_text = f"{prompt_text}\n\nYour last reply was:\n{result['text']}\n\nIt was rejected: {error}\nTry again."
        result = llm.ask_with_details(retry_text, args.model, prompt["params"])
        seconds += result["seconds"]
        tokens_in += result["input_tokens"]
        tokens_out += result["output_tokens"]
        reply, error = parse(result["text"])

    correct, details = score(case, reply, expected) if reply else (False, {})
    rows.append({"id": case["id"], "variant": variant, "category": case["category"],
                 "difficulty": case["difficulty"], "question": case["question"],
                 "valid_first_try": valid_first, "valid_after_retry": reply is not None, "first_error": first_error,
                 "correct": correct, **details, "seconds": round(seconds, 1),
                 "input_tokens": tokens_in, "output_tokens": tokens_out, "reply": result["text"]})
    label = f"{case['id']} {variant}".strip()
    print(f"{label:16} {'CORRECT' if correct else 'WRONG  '} {seconds:5.0f}s  {case['question']}", flush=True)

# 5. Save every row so we can study the mistakes
folder = Path("results") / args.model
folder.mkdir(parents=True, exist_ok=True)
name = f"{args.prompt}_v{prompt['version']}{'_partial' if args.limit else ''}"
path = folder / f"{name}.csv"
with path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)


# 6. Work out the scores
def macro_f1(rows):
    """Router only: the F1 score for each intent, then the average, so rare intents count as much as common ones."""
    intents = {r["expected_intent"] for r in rows if "expected_intent" in r}
    scores = []
    for intent in intents:
        tp = sum(r.get("got_intent") == intent and r["expected_intent"] == intent for r in rows)
        fp = sum(r.get("got_intent") == intent and r.get("expected_intent") != intent for r in rows)
        fn = sum(r.get("got_intent") != intent and r.get("expected_intent") == intent for r in rows)
        scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return sum(scores) / len(scores)


n = len(rows)
times = sorted(r["seconds"] for r in rows)
p95 = statistics.quantiles(times, n=20, method="inclusive")[18] if n > 1 else times[0]
price = yaml.safe_load(open("models.yaml"))[args.model]["price_per_million_tokens"]
avg_in = sum(r["input_tokens"] for r in rows) / n
avg_out = sum(r["output_tokens"] for r in rows) / n
summary = {
    "prompt": args.prompt, "version": prompt["version"], "model": args.model, "cases": n,
    "valid_first_try": sum(r["valid_first_try"] for r in rows), "valid_after_retry": sum(r["valid_after_retry"] for r in rows),
    "correct": sum(r["correct"] for r in rows),
    "intent_macro_f1": round(macro_f1(rows), 2) if args.prompt == "question_router" else "",
    "p50_seconds": round(statistics.median(times), 1), "p95_seconds": round(p95, 1),
    "avg_input_tokens": round(avg_in), "avg_output_tokens": round(avg_out),
    "cost_per_1000_questions_usd": round((avg_in * price["input"] + avg_out * price["output"]) / 1000, 2),
}

print(f"\n{args.prompt} v{prompt['version']} on {args.model}")
for key, value in summary.items():
    if key not in ("prompt", "version", "model") and value != "":
        print(f"  {key:30} {value}")
by_category = {}
for r in rows:
    by_category.setdefault(r["category"], []).append(r["correct"])
print("  correct by category:           " + ", ".join(f"{c} {sum(v)}/{len(v)}" for c, v in by_category.items()))
print(f"Saved to {path}")

# One summary line per run, so the report table can be built from one file
if not args.limit:
    summary_path = Path("results") / "summary.csv"
    old = [r for r in csv.DictReader(open(summary_path))] if summary_path.exists() else []
    old = [r for r in old if (r["prompt"], r["version"], r["model"]) != (args.prompt, prompt["version"], args.model)]
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary)
        writer.writeheader()
        writer.writerows(old + [summary])
