#!/bin/bash
# sojmmlu-claude-code.sh PROMPT_FILE LABEL : one SojMMLU pass through Claude Code (bench/claude-ds41), all questions
# in one prompt, no tools, timed. Writes v3-LABEL.json (Claude Code JSON output) and v3-LABEL.meta (time, tokens/s).
# Build PROMPT_FILE with sojmmlu_prompt.py; score with sojmmlu_score.py.
HERE=$(cd "$(dirname "$0")" && pwd)
P=$1; L=$2; T0=$(date +%s.%N)
timeout 3600 "$HERE/claude-ds41" -p --tools "" --output-format json < "$P" 2>/dev/null > v3-$L.json
RC=$?; T1=$(date +%s.%N)
python3 - "$L" "$T0" "$T1" "$RC" <<PY
import json,sys
L,t0,t1,rc=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
d=json.load(open(f"v3-{L}.json")); u=d["usage"]; wall=t1-t0; api=d.get("duration_api_ms",0)/1000
m={"label":L,"rc":rc,"wall_s":round(wall,1),"api_s":round(api,1),"output_tokens":u["output_tokens"],"input_tokens":u["input_tokens"],
   "tok_per_s_wall":round(u["output_tokens"]/wall,1),"tok_per_s_api":round(u["output_tokens"]/api,1) if api else None,"turns":d.get("num_turns"),"is_error":d.get("is_error")}
json.dump(m,open(f"v3-{L}.meta","w")); print(json.dumps(m)); print("tail:",d["result"][-700:])
PY
