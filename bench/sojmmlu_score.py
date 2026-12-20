#!/usr/bin/env python3
"""sojmmlu_score.py QUESTIONS_JSON KEY_JSON CLAUDE_OUTPUT_JSON - score the last {...} JSON object in the reply.
KEY_JSON maps id -> letter (v1: the repo's answer_key.json "answers"; the v3 key is not public - bring your own)."""
import collections, json, re, sys
q = {x["id"]: x for x in json.load(open(sys.argv[1]))["questions"]}
key = json.load(open(sys.argv[2]))
key = key.get("answers", key)
key = {i: (v if isinstance(v, str) else v.get("answer")) for i, v in key.items()}
got = json.loads(re.findall(r"\{[^{}]*\}", json.load(open(sys.argv[3]))["result"])[-1])
right = [i for i in key if got.get(i) == key[i]]
tiers = collections.defaultdict(lambda: [0, 0])
for i in key:
    tiers[q[i]["tier"]][0] += got.get(i) == key[i]
    tiers[q[i]["tier"]][1] += 1
print(f"score {len(right)}/{len(key)}  tiers " + " ".join(f"{t} {a}/{b}" for t, (a, b) in tiers.items()))
print("misses:", [(i, got.get(i), key[i]) for i in key if got.get(i) != key[i]])
