#!/usr/bin/env python3
"""extract_dealignai_patch.py REFERENCE_DIR OUT.safetensors - fetch only the tensors dealignai changed.

dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED edits attn.wo_b and ffn.shared_experts.w2 (weight + scale) in some
layers of the official 1214 checkpoint. This script reads those 160 candidate tensors from the pinned dealignai
revision with HTTP range requests (about 2.5 GiB transferred, no 300+ GiB download), compares each against
REFERENCE_DIR byte for byte, and writes only the differing tensors to OUT (a safetensors file, ~1.15 GiB) plus a JSON
report. REFERENCE_DIR is either the full official checkpoint or MODELS_DIR/DeepSeek-V4.1-Flash-1214-official-nonexpert
(both have a model.safetensors.index.json that lists these tensors).

The result is checked against dealignai-01c54b3-changed-tensors.json next to this script (names, dtypes, shapes and
SHA-256 of the 92 changed tensors measured on 2026-12-20); any difference stops the script before OUT is written.
The weights stay under the DealignAI Community Model License v0.3; this script only downloads them for local use.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import struct
import sys
import time
import urllib.request

REV = "01c54b3f3a9c33dae654f06f91df1248471afce0"
BASE = f"https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED/resolve/{REV}/"
EXPECTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dealignai-01c54b3-changed-tensors.json")
if len(sys.argv) != 3:
    sys.exit(__doc__)
REF, OUT = sys.argv[1], sys.argv[2]


def get(url, rng=None, tries=6):
    for a in range(tries):
        try:
            h = {"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}
            data = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120).read()
            if rng and len(data) != rng[1] - rng[0] + 1:
                raise IOError(f"short read {len(data)}")
            return data
        except Exception:
            if a == tries - 1:
                raise
            time.sleep(3 * (a + 1))


remote_idx = json.loads(get(BASE + "model.safetensors.index.json"))["weight_map"]
local_idx = json.load(open(os.path.join(REF, "model.safetensors.index.json")))["weight_map"]
names = [f"layers.{i}.{m}.{t}" for i in range(40) for m in ("attn.wo_b", "ffn.shared_experts.w2") for t in ("weight", "scale")]
missing = [n for n in names if n not in remote_idx or n not in local_idx]
if missing:
    sys.exit(f"{len(missing)} expected tensors missing, e.g. {missing[0]}; is {REF} an official 1214 directory?")

hdr_cache = {}


def remote_hdr(shard):
    if shard not in hdr_cache:
        n = struct.unpack("<Q", get(BASE + shard, (0, 7)))[0]
        hdr_cache[shard] = (json.loads(get(BASE + shard, (8, 7 + n))), 8 + n)
    return hdr_cache[shard]


def local_tensor(name):
    with open(os.path.join(REF, local_idx[name]), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        a, b = h[name]["data_offsets"]
        f.seek(8 + n + a)
        return h[name], f.read(b - a)


for s in sorted({remote_idx[n] for n in names}):
    remote_hdr(s)


def check(name):
    h, base = hdr_cache[remote_idx[name]]
    meta = h[name]
    a, b = meta["data_offsets"]
    data = get(BASE + remote_idx[name], (base + a, base + b - 1))
    lmeta, ldata = local_tensor(name)
    assert meta["dtype"] == lmeta["dtype"] and meta["shape"] == lmeta["shape"], name
    return name, meta, data, data != ldata


changed, report = {}, {"source": BASE, "checked": len(names), "changed": []}
with cf.ThreadPoolExecutor(8) as ex:
    for name, meta, data, diff in ex.map(check, names):
        if diff:
            changed[name] = (meta, data)
            report["changed"].append({"name": name, "dtype": meta["dtype"], "shape": meta["shape"],
                                      "sha256": hashlib.sha256(data).hexdigest()})
        print(("CHANGED " if diff else "same    ") + name, flush=True)

expected = {t["name"]: t for t in json.load(open(EXPECTED))["changed"]}
got = {t["name"]: t for t in report["changed"]}
if expected != got:
    bad = sorted(set(expected) ^ set(got)) + sorted(k for k in set(expected) & set(got) if expected[k] != got[k])
    sys.exit(f"result differs from {os.path.basename(EXPECTED)} for {len(bad)} tensors (e.g. {bad[0]}); nothing written")

hdr, chunks, off = {"__metadata__": {"source": "dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED@" + REV}}, [], 0
for name in sorted(changed):
    meta, data = changed[name]
    hdr[name] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [off, off + len(data)]}
    chunks.append(data)
    off += len(data)
hj = json.dumps(hdr, separators=(",", ":")).encode()
hj += b" " * (-len(hj) % 8)
with open(OUT + ".part", "wb") as fh:
    fh.write(struct.pack("<Q", len(hj)) + hj)
    for c in chunks:
        fh.write(c)
os.replace(OUT + ".part", OUT)
json.dump(report, open(OUT + ".json", "w"), indent=1)
print(f"checked {len(names)}, changed {len(changed)} (all match the expected SHA-256), "
      f"wrote {off / 2**30:.2f} GiB to {OUT}")
