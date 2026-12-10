"""Ask the router a question:  .venv/bin/python try_router.py "Who owns the leads table?" """
import json
import sys

from pydantic import ValidationError

import llm
import registry
from schemas import RouterInput, RouterOutput
from tables import label_list, table_list

MODEL = "qwen3-4b"

# 1. Check the question
question = RouterInput(question=sys.argv[1]).question

# 2. Get the prompt and fill in its blanks
prompt = registry.get("question_router", model=MODEL)
prompt_text = registry.render(
    prompt,
    question=question,
    table_list=table_list,
    label_list=label_list,
    output_schema=json.dumps(RouterOutput.model_json_schema(), indent=2),
)

# 3. Send it to the model
print("Thinking...")
reply = llm.ask(prompt_text, MODEL, prompt["params"])
print("\nThe model replied:\n" + reply)

# 4. Check the reply with Pydantic (keep only the part between the first { and the last })
start, end = reply.find("{"), reply.rfind("}")
if start == -1 or end == -1:
    print("\nFAILED: the model did not give a JSON answer.")
else:
    try:
        answer = RouterOutput.model_validate_json(reply[start : end + 1])
        print("\nPydantic ACCEPTED it. Intent:", answer.intent.value, "| Tables:", answer.tables)
    except ValidationError as e:
        print("\nPydantic REJECTED it:", e.errors()[0]["msg"])
