"""The shape of each prompt's input and output. Pydantic checks data against these."""
from enum import Enum
from typing import Literal
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


# ---------- Prompt 1: question_router ----------

class Intent(str, Enum):
    """What the user wants. The model must pick exactly one of these."""
    find_columns = "find_columns"            # "Which columns can I use for X?"
    explain_column = "explain_column"        # "What does lead_status mean?"
    explain_labels = "explain_labels"        # "What is the difference between MQL and SQL?"
    owner_lookup = "owner_lookup"            # "Who owns the leads table?"
    freshness_check = "freshness_check"      # "When was this last updated?"
    model_feasibility = "model_feasibility"  # "Can I build a model that predicts X?"
    business_rule = "business_rule"          # "Can I email AQL leads?"
    out_of_scope = "out_of_scope"            # "What's the weather?"


# These must match the table names in catalogue.yaml
TableName = Literal["leads", "accounts", "account_propensity", "install_base", "campaigns", "web_activity"]


class RouterInput(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class RouterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")  # reject any field not listed below

    intent: Intent
    tables: list[TableName]                    # tables needed to answer the question
    needs_clarification: bool                  # is the question too vague to answer?
    clarifying_question: str | None = None     # if so, what should we ask the user?

    @model_validator(mode="after")
    def vague_questions_need_a_follow_up(self):
        if self.needs_clarification and not self.clarifying_question:
            raise ValueError("needs_clarification is true, so clarifying_question is required")
        if self.intent == Intent.out_of_scope and self.clarifying_question:
            raise ValueError("intent is out_of_scope, so clarifying_question must be None")
        if self.intent == Intent.out_of_scope and self.tables:
            raise ValueError("intent is out_of_scope, so tables must be empty")
        return self

# ---------- Prompt 2: metadata_answerer ----------

class AnswererInput(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    today: date                  # used to work out which data is old


class ColumnFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table: TableName
    column: str
    meaning: str
    owner: str
    last_updated: date
    personal_data: bool


class AnswererOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    found: bool                  # is the answer in the catalogue?
    direct_answer: str = Field(min_length=5, max_length=500)   # the answer in 1-2 sentences
    columns: list[ColumnFact]    # the nested model
    warnings: list[str]          # things the user should be careful about

    @model_validator(mode="after")
    def not_found_means_no_columns(self):
        if not self.found and self.columns:
            raise ValueError("If found is False, then columns must be empty")
        return self

# ---------- Prompt 3: governance_checker ----------

class RuleName(str, Enum):
    invented_fact = "invented_fact"                  # not in the catalogue
    missing_privacy_warning = "missing_privacy_warning"
    missing_old_data_warning = "missing_old_data_warning"
    missing_join_warning = "missing_join_warning"    # leads joined to install_base
    missing_aql_warning = "missing_aql_warning"      # account_id for AQL leads


class Problem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: RuleName
    explanation: str = Field(min_length=10, max_length=300)


class CheckerInput(AnswererInput):   # question and today, plus...
    answer: AnswererOutput           # ...the answer to check


class CheckerOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved: bool
    problems: list[Problem]

    @model_validator(mode="after")
    def approved_must_match_problems(self):
        if self.approved and self.problems:
            raise ValueError("approved is true, so problems must be empty")
        if not self.approved and not self.problems:
            raise ValueError("approved is false, so there must be at least one problem")
        return self


# ---------- Prompt 4: response_writer ----------

class WriterInput(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    answer: AnswererOutput       # the facts
    check: CheckerOutput         # what the checker thought of them


class WriterOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str = Field(min_length=20, max_length=1000)   # what the user sees
    next_steps: list[str] = Field(max_length=3)          # up to 3 suggestions


# ---------- Try it: python schemas.py ----------

if __name__ == "__main__":
    examples = {
        "1. Good answer":
            {"intent": "explain_labels", "tables": ["leads"], "needs_clarification": False},
        "2. Intent that is not on the list":
            {"intent": "chit_chat", "tables": [], "needs_clarification": False},
        "3. Table that does not exist":
            {"intent": "find_columns", "tables": ["customers"], "needs_clarification": False},
        "4. Vague, but asks nothing":
            {"intent": "find_columns", "tables": [], "needs_clarification": True},
        "5. Out of scope, but lists a table":
            {"intent": "out_of_scope", "tables": [], "needs_clarification": False,
            "clarifying_question": "What is the weather?"},
        }   
    
    for name, data in examples.items():
        try:
            RouterOutput.model_validate(data)
            print(f"{name}: ACCEPTED")
        except ValidationError as e:
            print(f"{name}: REJECTED - {e.errors()[0]['msg']}")
