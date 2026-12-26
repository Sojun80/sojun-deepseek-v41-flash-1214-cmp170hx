#!/usr/bin/env python3
"""Checks that long file paths are copied exactly (see patches/fix-stale-lookback-lists.patch).

Each request is a ~1,700-token tool-calling chat that has already used one long folder path 12 times; the model must
write it once more. Safe to run on an unpatched image: it only gives wrong answers there (15 of 40 when
this was written).

    python3 bench/path-copy-check.py [CHATS=40] [PARALLEL=4] [URL=http://127.0.0.1:8000]

Exit code 0: every path was right. Python standard library only.
"""
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CHATS = int(sys.argv[1]) if len(sys.argv) > 1 else 40
PARALLEL = int(sys.argv[2]) if len(sys.argv) > 2 else 4
URL = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
FILES = ["billing", "orders", "users", "stock", "prices", "taxes", "refunds", "carts", "coupons", "returns", "labels",
         "vendors", "reports"]
TOOLS = [{"type": "function", "function": {
    "name": "Read", "description": "Reads a file. file_path must be an absolute path.",
    "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}}]


def folder(rng):
    d = lambda: "".join(rng.choice("0123456789") for _ in range(12))
    return f"C:\\Users\\4800z\\AppData\\Local\\Temp\\s\\{d()}\\scratchpad\\runs\\job-{d()}\\app-{d()}"


def check(root):
    msgs = [{"role": "user", "content": f"Project folder: {root}\n\nRead the files in the project folder's src folder "
             f"one at a time, using full absolute paths. Start with {FILES[0]}.py."}]
    for n in range(12):
        args = json.dumps({"file_path": f"{root}\\src\\{FILES[n]}.py"})
        msgs += [{"role": "assistant", "content": "", "tool_calls": [
                     {"id": f"t{n}", "type": "function", "function": {"name": "Read", "arguments": args}}]},
                 {"role": "tool", "tool_call_id": f"t{n}", "content": f"RATE = {n}"},
                 {"role": "user", "content": f"Now read {FILES[n + 1]}.py."}]
    body = json.dumps({"model": "deepseek-v4.1-flash", "messages": msgs, "tools": TOOLS, "temperature": 1,
                       "max_tokens": 1500, "chat_template_kwargs": {"thinking": True}}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]
    try:
        got = json.loads(msg["tool_calls"][0]["function"]["arguments"])["file_path"]
    except (KeyError, IndexError, TypeError, ValueError):
        return "none", ""
    want = f"{root}\\src\\{FILES[12]}.py"
    return ("ok" if got.replace("/", "\\").lower() == want.lower() else "wrong"), f"  expected {want}\n  got      {got}"


def main():
    rng = random.Random(77)
    start = time.time()
    with ThreadPoolExecutor(PARALLEL) as pool:
        results = list(pool.map(check, [folder(rng) for _ in range(CHATS)]))
    count = {k: sum(r[0] == k for r in results) for k in ("ok", "wrong", "none")}
    for kind, detail in [r for r in results if r[0] == "wrong"][:3]:
        print(detail)
    print(f"{count['ok']} right, {count['wrong']} wrong, {count['none']} without a tool call, of {CHATS} "
          f"({time.time() - start:.0f} s)")
    sys.exit(0 if count["ok"] == CHATS else 1)


if __name__ == "__main__":
    main()
