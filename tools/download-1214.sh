#!/usr/bin/env bash
# Download everything the DeepSeek-V4.1-Flash-1214 hybrid needs into $MODELS_DIR (~404 GiB), verify it, assemble it.
# Adapted from GNmac-lab's tools/download.sh (MIT); every source is pinned to the revision this recipe was tested on.
#   1. LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw @ 014871e (MIT): routed experts, layers 0-39 (~197 GiB)
#   2. deepseek-ai/DeepSeek-V4.1-Flash-1214 @ 8108c1f (MIT): only the non-expert tensors, by HTTP range requests
#      (~17.5 GiB, tools/fetch_official_nonexpert.py as patched by this repo)
#   3. the same official revision's Engram tables: shards 47 and 48 with the index and config (~189 GiB)
#   4. Curtis White's quantization_config.json (the EXL3/FP8 split; unchanged from 1017) at a fixed commit
# Run from the patched GNmac directory (setup.sh copies this file to its tools/). Resumable: rerun after an
# interruption. PARALLEL (default 4) sets concurrent downloads; HF_TOKEN is optional.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
M=${MODELS_DIR:?set MODELS_DIR in .env}
P=${PARALLEL:-4}
SUMS=${SUMS:-$(cd "$(dirname "$0")" && pwd)/../../checksums}
LIB_REPO=LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
LIB_REV=014871e1a8cb08053af54f803dca48f638f70a8d
OFF_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
OFF_REV=8108c1f477ea07125394e8be834696f6f9b13cfe
QCFG_URL=https://raw.githubusercontent.com/CurtisAccelerate/DeepSeekv41-Flash-1017-EXL3-CMP170HX/b8b9e993e015f35c22ab7202b4ef3c05f8b663f0/quantization_config.json
QCFG_SHA256=80d5d87fdcd0e3ac6f51daf6fe9981509692c8e4634d99bb08b4c64ae589c52a
LIB=$M/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
ENG=$M/DeepSeek-V4.1-Flash-1214-engram
OFF=$M/DeepSeek-V4.1-Flash-1214-official-nonexpert
mkdir -p "$LIB" "$ENG" "$OFF"
AUTH=(); [ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")
export AUTH_HDR="${HF_TOKEN:+Authorization: Bearer $HF_TOKEN}"

fetch() {  # fetch REPO REV FILE DEST_DIR: resumable, retried
  local repo=$1 rev=$2 f=$3 dst=$4
  mkdir -p "$dst/$(dirname "$f")"
  for _ in 1 2 3 4 5; do
    if curl -sfL -C - --retry 3 ${AUTH_HDR:+-H "$AUTH_HDR"} -o "$dst/$f" "https://huggingface.co/$repo/resolve/$rev/$f"; then
      echo "ok   $repo/$f"; return 0
    fi
    sleep 5
  done
  echo "FAIL $repo/$f"; return 1
}
export -f fetch

verify() {  # verify SUMS_FILE DIR [FILE...]: sha256 of the listed files (all LFS files in SUMS_FILE if none given)
  local sums=$1 dir=$2; shift 2
  if [ $# -gt 0 ]; then
    local f; for f in "$@"; do grep "  $f\$" "$sums"; done
  else
    cat "$sums"
  fi | (cd "$dir" && sha256sum -c --quiet) && echo "verified $(basename "$sums") in $dir"
}

echo "== 1/4 LibertAI EXL3 pack -> $LIB"
curl -sfL "${AUTH[@]}" "https://huggingface.co/api/models/$LIB_REPO/tree/$LIB_REV?recursive=true" |
  python3 -c "import json, sys; [print(e['path']) for e in json.load(sys.stdin) if e['type'] == 'file']" > "$LIB/.files"
{ grep safetensors "$LIB/.files" || true; grep -v safetensors "$LIB/.files" || true; } |
  xargs -P "$P" -I{} bash -c 'fetch "$0" "$1" "$2" "$3"' "$LIB_REPO" "$LIB_REV" {} "$LIB"
verify "$SUMS/libertai-exl3-1214-014871e.sha256" "$LIB"

echo "== 2/4 official non-expert tensors -> $OFF"
python3 tools/fetch_official_nonexpert.py "$OFF"

echo "== 3/4 official Engram tables -> $ENG"
printf '%s\n' model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json config.json |
  xargs -P 2 -I{} bash -c 'fetch "$0" "$1" "$2" "$3"' "$OFF_REPO" "$OFF_REV" {} "$ENG"
verify "$SUMS/official-1214-8108c1f.sha256" "$ENG" model-00047-of-00048.safetensors model-00048-of-00048.safetensors

echo "== 4/4 hybrid view"
curl -sfL -o "$M/quantization_config.json" "$QCFG_URL"
echo "$QCFG_SHA256  $M/quantization_config.json" | sha256sum -c --quiet
python3 tools/make_hybrid.py "$M" "$M/quantization_config.json"
echo "done: $M/DeepSeek-V4.1-Flash-1214-hybrid"
