#!/usr/bin/env python3
"""sojmmlu_prompt.py QUESTIONS_JSON OUT_TXT - one prompt with all SojMMLU-30 questions, answers requested as one JSON
object. Questions: https://github.com/Sojun80/SojMMLU-30v1 (questions.json for v1, v3/questions.json for v3)."""
import json, sys
q = json.load(open(sys.argv[1]))["questions"]
parts = ["Answer all 30 multiple-choice questions below. Work through each one carefully.",
         "When you are done, reply with ONLY a JSON object mapping each question id to the letter of its answer, for "
         "example {\"C01\": \"A\", \"C02\": \"D\", ...}. Include all 30 ids. No other text after the JSON.", ""]
for x in q:
    parts.append(f"### {x['id']} ({x['domain_name']}, {x['tier']})\n{x['question']}\n"
                 + "\n".join(f"{k}. {v}" for k, v in x["choices"].items()) + "\n")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(parts))
print(f"{len(q)} questions -> {sys.argv[2]}")
