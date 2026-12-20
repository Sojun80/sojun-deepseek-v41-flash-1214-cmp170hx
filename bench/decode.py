#!/usr/bin/env python3
"""Single-stream decode benchmark used for results/: three prompt kinds (code, structured JSON, prose), 3 runs each,
streamed, temperature 0, thinking off, max 1024 tokens. Decode rate = completion_tokens / (last chunk - first content
chunk). Also samples GPU0 SM clock and power during the runs. Assumes the server on 127.0.0.1:8000.
"""
import json,time,urllib.request,threading,subprocess
def run(prompt):
    body={"model":"deepseek-v4.1-flash","messages":[{"role":"user","content":prompt}],"max_tokens":1024,"temperature":0,"chat_template_kwargs":{"enable_thinking":False},"stream":True,"stream_options":{"include_usage":True}}
    resp=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600)
    first=None;usage=None
    for line in resp:
        line=line.decode().strip()
        if not line.startswith("data:") or line=="data: [DONE]": continue
        d=json.loads(line[5:]); usage=d.get("usage") or usage
        if first is None and d["choices"] and d["choices"][0]["delta"].get("content"): first=time.time()
    return usage["completion_tokens"]/(time.time()-first)
run("hi")
clk=[]
def sample():
    for _ in range(6):
        time.sleep(2); clk.append(subprocess.run(["nvidia-smi","--query-gpu=clocks.sm,power.draw","--format=csv,noheader,nounits"],capture_output=True,text=True).stdout.split("\n")[0])
threading.Thread(target=sample,daemon=True).start()
for k,p in [("code","Write a JavaScript debounce and throttle implementation with JSDoc and examples."),("structured","Return a JSON array of 25 fictional employees with id, name, department, salary, start_date and skills fields."),("prose","Describe a walk through an autumn forest in about 500 words.")]:
    print(k, " ".join(f"{run(p):.1f}" for _ in range(3)), "tok/s")
print("GPU0 clock MHz, W during run:", clk)
