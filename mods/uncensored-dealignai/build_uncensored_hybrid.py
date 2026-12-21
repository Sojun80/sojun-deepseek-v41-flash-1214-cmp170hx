#!/usr/bin/env python3
"""build_uncensored_hybrid.py MODELS_DIR PATCH.safetensors

Builds DeepSeek-V4.1-Flash-1214-hybrid-dealignai next to the stock hybrid, without touching the stock files.

MODELS_DIR/DeepSeek-V4.1-Flash-1214-official-nonexpert-dealignai/ gets copies of only the non-expert files that hold a
patched tensor, with the patch's bytes written over the same tensors (same dtype, shape and size, checked); every
patched tensor is read back and compared. The new hybrid dir is a copy of the stock hybrid's links and metadata in
which those files point at the patched copies. Needs ~4.5 GiB free in MODELS_DIR. Select it with
HYBRID=DeepSeek-V4.1-Flash-1214-hybrid-dealignai in the recipe's .env; remove the two -dealignai directories to undo.
"""
import json
import os
import shutil
import struct
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
M, PATCH = sys.argv[1], sys.argv[2]
STOCK = os.path.join(M, "DeepSeek-V4.1-Flash-1214-hybrid")
NE = os.path.join(M, "DeepSeek-V4.1-Flash-1214-official-nonexpert")
NE2 = os.path.join(M, "DeepSeek-V4.1-Flash-1214-official-nonexpert-dealignai")
OUT = os.path.join(M, "DeepSeek-V4.1-Flash-1214-hybrid-dealignai")
for d in (NE2, OUT):
    if os.path.exists(d):
        sys.exit(f"refusing to overwrite {d}")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


ph, pbase = header(PATCH)
pnames = sorted(k for k in ph if k != "__metadata__")
ne_idx = json.load(open(os.path.join(NE, "model.safetensors.index.json")))["weight_map"]
by_file = {}
for k in pnames:
    by_file.setdefault(ne_idx[k], []).append(k)
os.makedirs(NE2)
with open(PATCH, "rb") as pf:
    for fname, keys in sorted(by_file.items()):
        src, dst = os.path.join(NE, fname), os.path.join(NE2, fname)
        h, base = header(src)
        shutil.copyfile(src, dst)
        with open(dst, "r+b") as out:
            for k in keys:
                m, p = h[k], ph[k]
                assert m["dtype"] == p["dtype"] and m["shape"] == p["shape"], k
                a, b = m["data_offsets"]
                pa, pb = p["data_offsets"]
                assert b - a == pb - pa, k
                pf.seek(pbase + pa)
                out.seek(base + a)
                out.write(pf.read(pb - pa))
        with open(dst, "rb") as chk:
            for k in keys:
                a, b = h[k]["data_offsets"]
                pa, pb = ph[k]["data_offsets"]
                chk.seek(base + a)
                pf.seek(pbase + pa)
                assert chk.read(b - a) == pf.read(pb - pa), f"read-back mismatch {k}"
        print(f"patched {fname}: {len(keys)} tensors", flush=True)

os.makedirs(OUT)
for name in os.listdir(STOCK):
    p = os.path.join(STOCK, name)
    if name in by_file:
        os.symlink(os.path.join("..", os.path.basename(NE2), name), os.path.join(OUT, name))
    elif os.path.islink(p):
        os.symlink(os.readlink(p), os.path.join(OUT, name))
    elif os.path.isdir(p):
        shutil.copytree(p, os.path.join(OUT, name), symlinks=True)
    else:
        shutil.copy2(p, os.path.join(OUT, name))
bad = [n for n in os.listdir(OUT) if not os.path.exists(os.path.join(OUT, n))]
print(f"{OUT}: {len(pnames)} patched tensors in {len(by_file)} files, broken links: {len(bad)}")
