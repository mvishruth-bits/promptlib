"""Ask the answerer a question:  .venv/bin/python try_answerer.py "What does contact_email mean?" """
import json
import sys
from datetime import date, timedelta

import yaml
from pydantic import ValidationError

import llm
import registry
from schemas import AnswererInput, AnswererOutput

MODEL = "qwen3-4b"
OLD_AFTER_DAYS = 30  # data older than this gets a warning

# 1. Check the question. You can add a pretend date at the end, such as 2027-03-01, to test old data.
today = sys.argv[2] if len(sys.argv) > 2 else date.today()
inputs = AnswererInput(question=sys.argv[1], today=today)

# 2. Get the prompt and fill in its blanks. Python does the date sum, because AI models often get those wrong.
catalogue = yaml.safe_load(open("catalogue/catalogue.yaml"))
prompt = registry.get("metadata_answerer", model=MODEL)
prompt_text = registry.render(
    prompt,
    question=inputs.question,
    catalogue=yaml.safe_dump(catalogue, sort_keys=False, width=1000),
    old_data_date=inputs.today - timedelta(days=OLD_AFTER_DAYS),
    output_schema=json.dumps(AnswererOutput.model_json_schema(), indent=2),
)

# 3. Send it to the model
print("Thinking...")
reply = llm.ask(prompt_text, MODEL, prompt["params"])
print("\nThe model replied:\n" + reply)

# 4. Check the reply with Pydantic
start, end = reply.find("{"), reply.rfind("}")
if start == -1 or end == -1:
    print("\nFAILED: the model did not give a JSON answer.")
else:
    try:
        AnswererOutput.model_validate_json(reply[start : end + 1])
        print("\nPydantic ACCEPTED it.")
    except ValidationError as e:
        print("\nPydantic REJECTED it:", e.errors()[0]["msg"])
