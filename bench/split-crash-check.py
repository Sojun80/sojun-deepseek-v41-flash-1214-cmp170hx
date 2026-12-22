#!/usr/bin/env python3
"""Load test for the split-step crash (Xid 31, "illegal memory access"; see patches/fix-split-step-crash.patch).

Sends new ~20-40K-token prompts one after another while SHORTS short requests generate beside them. On the unpatched
image this can CRASH THE SERVER (seen after 49 s with 3 shorts) and leave a ~16 GB core dump. Run it only when nothing
else uses the server.

    python3 bench/split-crash-check.py [SECONDS=330] [SHORTS=3] [URL=http://127.0.0.1:8000]

Exit code 0: no request failed. Also check `sudo dmesg -T | grep Xid`. Python standard library only.
"""
import glob
import json
import os
import random
import sys
import threading
import time
import urllib.request

SECONDS = int(sys.argv[1]) if len(sys.argv) > 1 else 330
SHORTS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
URL = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000").rstrip("/") + "/v1/completions"
# prompt text: random cuts of Python's own library source, each with a unique first line so no prefix is cached
SRC = "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))))


def text(chars, rng):
    o = rng.randrange(len(SRC) - chars)
    return f"# file {rng.random()}\n" + SRC[o:o + chars]


def call(prompt, n):
    body = json.dumps({"model": "deepseek-v4.1-flash", "prompt": prompt, "max_tokens": n, "temperature": 0,
                       "ignore_eos": True}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=300))["usage"]


def main():
    start, done, errors = time.time(), {"long": 0, "short": 0}, []

    def loop(kind, seed):
        rng = random.Random(seed)
        while time.time() - start < SECONDS and not errors:
            try:
                if kind == "long":
                    call(text(rng.randrange(85000, 125000), rng), 1)
                else:
                    call(text(rng.randrange(1900, 3500), rng), rng.randrange(400, 1100))
                done[kind] += 1
            except Exception as e:  # noqa: BLE001  any failure ends the test
                errors.append(f"after {time.time() - start:.0f} s: {e!r}")

    threads = [threading.Thread(target=loop, args=("short" if i else "long", random.random())) for i in range(SHORTS + 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{done['long']} long prompts beside {done['short']} short requests in {time.time() - start:.0f} s:",
          "FAILED " + errors[0] if errors else "no errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
