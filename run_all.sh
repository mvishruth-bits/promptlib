#!/bin/sh
# Runs the whole golden set: every prompt on every model. Takes 1-2 hours on a laptop.
#   sh run_all.sh
for model in gpt-oss-20b deepseek-r1-8b qwen3-4b; do
  for prompt in question_router metadata_answerer governance_checker response_writer; do
    .venv/bin/python evaluate.py --prompt $prompt --model $model || exit 1
  done
done
