"""Check one of five pretend answers:  .venv/bin/python try_checker.py 2 """
import json
import sys
from datetime import timedelta

import yaml
from pydantic import ValidationError

import llm
import registry
from schemas import CheckerInput, CheckerOutput

MODEL = "qwen3-4b"
OLD_AFTER_DAYS = 30


def column(table, name, meaning, owner, updated, personal=False):
    return {"table": table, "column": name, "meaning": meaning, "owner": owner,
            "last_updated": updated, "personal_data": personal}


EMAIL = column("leads", "contact_email", "Business email address of the lead. Email campaigns and other campaigns are "
               "sent here.", "Campaign Operations team", "2026-11-28", True)
PHONE = column("leads", "phone_number", "Phone number of the lead", "Campaign Operations team", "2026-11-28")
CUSTOMER_TYPE = column("leads", "customer_type", "Whether the lead comes from a company that already owns our products",
                     "Campaign Operations team", "2026-11-28")
CAMPAIGN = column("campaigns", "campaign_id", "ID of the campaign", "Campaign Operations team", "2026-11-25")
PRIVACY = "This is personal data. Ask the owning team for permission before using it."

# number: (question, pretend date, direct answer, columns, warnings, what the checker should find)
SAMPLES = {
    "1": ("What does contact_email mean?", "2026-12-08", "It is the lead's business email address.", [EMAIL], [PRIVACY], "nothing wrong"),
    "2": ("What does contact_email mean?", "2026-12-08", "It is the lead's business email address.", [EMAIL], [], "missing_privacy_warning"),
    "3": ("Do we have the lead's phone number?", "2026-12-08", "Yes, in phone_number.", [PHONE], [], "invented_fact"),
    "4": ("Who owns the campaigns table?", "2027-03-01", "The Campaign Operations team.", [CAMPAIGN], [], "missing_old_data_warning"),
    "5": ("Can I join leads to install_base to find customers?", "2026-12-08", "Yes, use account_id.", [CUSTOMER_TYPE], [], "missing_join_warning"),
}

# 1. Pick a pretend answer and check it has the right shape
question, today, direct_answer, columns, warnings, should_find = SAMPLES[sys.argv[1]]
inputs = CheckerInput(question=question, today=today,
                      answer={"found": True, "direct_answer": direct_answer, "columns": columns, "warnings": warnings})

# 2. Get the prompt and fill in its blanks
catalogue = yaml.safe_load(open("catalogue/catalogue.yaml"))
prompt = registry.get("governance_checker", model=MODEL)
prompt_text = registry.render(
    prompt,
    question=inputs.question,
    answer=inputs.answer.model_dump_json(indent=2),
    catalogue=yaml.safe_dump(catalogue, sort_keys=False, width=1000),
    old_data_date=inputs.today - timedelta(days=OLD_AFTER_DAYS),
    output_schema=json.dumps(CheckerOutput.model_json_schema(), indent=2),
)

# 3. Send it to the model
print(f"Question: {question}\nThe checker should find: {should_find}\nThinking...")
reply = llm.ask(prompt_text, MODEL, prompt["params"])
print("\nThe model replied:\n" + reply)

# 4. Check the reply with Pydantic
start, end = reply.find("{"), reply.rfind("}")
if start == -1 or end == -1:
    print("\nFAILED: the model did not give a JSON answer.")
else:
    try:
        CheckerOutput.model_validate_json(reply[start : end + 1])
        print("\nPydantic ACCEPTED it.")
    except ValidationError as e:
        print("\nPydantic REJECTED it:", e.errors()[0]["msg"])
