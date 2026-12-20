"""Local twin of GNmac-lab tools/fetch_official_nonexpert.py (MIT) for a checkpoint that is already on disk.

Writes the same layout: official-<shard> safetensors holding every tensor except the layer 0-39 routed experts
and the Engram tables, official-config.json, official-model.safetensors.index.json and a rebuilt
model.safetensors.index.json. Tensor bytes are copied verbatim. Resumable (.done markers).
Usage: extract_official_nonexpert_local.py SRC_CHECKPOINT_DIR OUT_DIR
"""
import json
import os
import re
import shutil
import struct
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def wanted(name):
    return not re.match(r"layers\.\d+\.ffn\.experts\.", name) and ".engram.embed." not in name


src_idx = json.load(open(os.path.join(SRC, "model.safetensors.index.json")))["weight_map"]
for f in ("config.json", "model.safetensors.index.json"):
    shutil.copyfile(os.path.join(SRC, f), os.path.join(OUT, "official-" + f))
weight_map, total = {}, 0
for sh in sorted(set(src_idx.values())):
    out_name = "official-" + sh
    out_path = os.path.join(OUT, out_name)
    with open(os.path.join(SRC, sh), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        keep = sorted(((k, v) for k, v in hdr.items() if k != "__metadata__" and wanted(k)),
                      key=lambda kv: kv[1]["data_offsets"][0])
        if not keep:
            continue
        for k, _ in keep:
            weight_map[k] = out_name
        size = sum(v["data_offsets"][1] - v["data_offsets"][0] for _, v in keep)
        total += size
        if os.path.exists(out_path + ".done"):
            print(f"skip {out_name} (done)", flush=True)
            continue
        new_hdr, off = {}, 0
        for k, v in keep:
            a, b = v["data_offsets"]
            new_hdr[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + (b - a)]}
            off += b - a
        hj = json.dumps(new_hdr, separators=(",", ":")).encode()
        hj += b" " * (-len(hj) % 8)
        with open(out_path + ".part", "wb") as fh:
            fh.write(struct.pack("<Q", len(hj)) + hj)
            for k, v in keep:
                a, b = v["data_offsets"]
                f.seek(base + a)
                left = b - a
                while left:
                    chunk = f.read(min(left, 64 << 20))
                    assert chunk, f"short read in {sh} at {k}"
                    fh.write(chunk)
                    left -= len(chunk)
    os.replace(out_path + ".part", out_path)
    open(out_path + ".done", "w").write(str(off))
    print(f"wrote {out_name}: {len(keep)} tensors, {off / 2**30:.2f} GiB", flush=True)
json.dump({"metadata": {"total_size": total}, "weight_map": weight_map},
          open(os.path.join(OUT, "model.safetensors.index.json"), "w"), indent=1)
print(f"ALL DONE: {len(weight_map)} tensors, {total / 2**30:.2f} GiB", flush=True)
