"""The whole chatbot: runs the four prompts in order.

    .venv/bin/python pipeline.py "What does contact_email mean?"
"""
import json
import sys
from datetime import date, timedelta

import yaml

import llm
import registry
from schemas import (AnswererInput, AnswererOutput, CheckerInput, CheckerOutput, RouterInput, RouterOutput,
                     WriterInput, WriterOutput)
from tables import catalogue, label_list, table_list

routing = yaml.safe_load(open("model_routing.yaml"))
OLD_AFTER_DAYS = 30  # data older than this gets a warning

catalogue_text = yaml.safe_dump(catalogue, sort_keys=False, width=1000)
steps = []  # what each prompt did for the last question, so the chat page can show it


def choose_model(route):
    """Hard questions go to the strong model, the rest stay local. Rules are in model_routing.yaml."""
    if route.intent in routing["strong_intents"]:
        return routing["strong_model"]
    if any(table in routing["strong_tables"] for table in route.tables):
        return routing["strong_model"]
    return routing["local_model"]


def run(prompt_id, output_model, model, **blanks):
    """Run one prompt, and check the reply with Pydantic."""
    prompt = registry.get(prompt_id, model=model)
    schema = json.dumps(output_model.model_json_schema(), indent=2)
    reply = llm.ask(registry.render(prompt, output_schema=schema, **blanks), model, prompt["params"])
    result = output_model.model_validate_json(reply[reply.find("{"): reply.rfind("}") + 1])
    print(f"  {prompt_id} ({model}): {result.model_dump_json()}\n")
    steps.append({"prompt": prompt_id, "version": prompt["version"], "model": model, "result": result.model_dump()})
    return result


def answer_question(question, today):
    steps.clear()
    # 1. Router: what is the user asking?
    RouterInput(question=question)
    route = run("question_router", RouterOutput, routing["router_model"], question=question, table_list=table_list,
                label_list=label_list)
    if route.intent == "out_of_scope":
        return "Sorry, I can only answer questions about our marketing data."
    if route.needs_clarification:
        return route.clarifying_question
    model = choose_model(route)

    # 2. Answerer: find the facts
    old_data_date = AnswererInput(question=question, today=today).today - timedelta(days=OLD_AFTER_DAYS)
    answer = run("metadata_answerer", AnswererOutput, model, question=question, catalogue=catalogue_text,
                 old_data_date=old_data_date)

    # 3. Checker: are the facts right?
    CheckerInput(question=question, today=today, answer=answer)
    check = run("governance_checker", CheckerOutput, model, question=question, catalogue=catalogue_text,
                old_data_date=old_data_date, answer=answer.model_dump_json(indent=2))

    # 4. Writer: write a friendly reply
    WriterInput(question=question, answer=answer, check=check)
    final = run("response_writer", WriterOutput, model, question=question, answer=answer.model_dump_json(indent=2),
                check=check.model_dump_json(indent=2))
    return "\n".join([final.reply] + [f"  - {step}" for step in final.next_steps])


if __name__ == "__main__":
    # You can add a pretend date at the end, such as 2027-03-01, to test old data
    today = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
    print("Working... this can take a few minutes.\n")
    try:
        print("ANSWER:\n" + answer_question(sys.argv[1], today))
    except ValueError as error:  # Pydantic's errors are a kind of ValueError
        print("FAILED: the model gave a bad answer.\n", error)
