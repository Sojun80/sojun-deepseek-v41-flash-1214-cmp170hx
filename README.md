# DeepSeek-V4.1-Flash-1214 on 4x CMP 170HX

Run the December checkpoint of DeepSeek-V4.1-Flash on four 64 GB NVIDIA CMP 170HX cards, with the same engine and
kernels as [GNmac-lab's 1017 recipe](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx). This repository
is a small patch on top of it, plus pinned downloads with checksums, a RAM-backed Engram start, and measurements on a
real machine so you can check yours against them.

**Measured on one machine (details in [results/](results/4x-cmp170hx-epyc7532-2026-12-20.md)):**

| | Code | Structured | Prose | SojMMLU-30 v3 |
|---|---:|---:|---:|---|
| 1214, this recipe, "llm" clocks | 241 tok/s | 266 tok/s | 134 tok/s | 30/30 in 167 s (25,153 tokens) |
| 1017, GNmac 1.2.0, same machine and clocks | 238 tok/s | 267 tok/s | 140 tok/s | 30/30 in 192 s (29,050 tokens) |

Single stream, temperature 0, thinking off for the decode numbers; SojMMLU through Claude Code with default reasoning.
Same per-token speed as 1017 (same engine, identical model dimensions); 1214 needed 13 % fewer tokens for the same
answers on SojMMLU v3. The memory clock matters most: the same build at "mining" clocks ran 40-50 % slower.

## What changes for 1214

DeepSeek-V4.1-Flash-1214 has the same `config.json`, the same 96,085 tensor names and the same Engram shard layout
(shards 47 and 48, byte-identical sizes) as 1017, so every shape-specific kernel of GNmac's applies unchanged.
The patch ([patches/gnmac-1.2.0-to-1214.patch](patches/gnmac-1.2.0-to-1214.patch), against GNmac commit `2ad5741`)
changes three files:

- model directory names `...-1017-...` to `...-1214-...` in `serve.sh` and `tools/make_hybrid.py` (also its defaults);
- the experts-only shard filter for LibertAI's 1214 pack: `^model-[0-9]+-of-00045\.safetensors$` (was `of-000(43|39)`);
- `tools/fetch_official_nonexpert.py`: the official 1214 repository at revision `8108c1f` instead of 1017 `main`;
- two optional mounts in `serve.sh`: `ENGRAM_RAM_DIR` (a tmpfs over the Engram directory) and `EXPERT_PACK_DIR`
  (an expert pack linked by absolute path from outside `MODELS_DIR`).

It also carries two operational changes to `serve.sh` that the measured setup ran with: `NETWORK_MODE=host` (host
networking, API bound to `BIND`) as an alternative to the default port publish, and refusing to start when a container
with the same name exists instead of stopping and removing it.

A second patch fixes a crash in the engine image: see [Crash fix](#crash-fix-2026-12-22).
A third fixes wrong file paths, names and numbers in longer chats: see [Copying fix](#copying-fix-2026-12-25).

The expert pack is [LibertAI's 1214 EXL3 2.9 bpw export](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw).
It uses the same recipe as the 1017 pack GNmac's kernels were tuned for: `mul1` codebook, 3 bpw routed experts with
2 bpw on layers 18-22, `out_scales: always`, and an `exl3_k_map.json`. Other 1214 EXL3 exports (for example ones with
2.5 bpw middle layers or quantized MTP experts) do not match those kernels.

## Requirements

- 4x CMP 170HX with the 64 GB unlock and GPU peer-to-peer working (see GNmac's README for the driver side), SM 8.0.
- **Every card on a full x16 link.** The measured machine runs all four at x16; the cards link at PCIe 2.0 (their
  fused maximum), so lane width is the only lever left. Tensor parallelism synchronizes the four cards over PCIe
  several times per token, so x1/x4 risers or bifurcated x8 slots will give much lower numbers than the table above.
- ~404 GiB of fast disk for the models (NVMe recommended): 197 GiB experts, 17.5 GiB non-expert, 189 GiB Engram.
- For the RAM-backed Engram: ~250 GiB of free RAM at start (the tables take 189 GiB), no swap.
- Docker with the NVIDIA Container Toolkit, Python 3, git, curl.

## Steps

```bash
git clone https://github.com/Sojun80/sojun-deepseek-v41-flash-1214-cmp170hx.git ds41-1214 && cd ds41-1214
./setup.sh                                # clones GNmac @ 2ad5741 into ./gnmac-1214, applies the patches, adds tools
cd gnmac-1214
cp ../.env.1214.example .env && $EDITOR .env    # MODELS_DIR, NAME, ENGRAM_RAM_DIR
docker/build.sh                           # GNmac's engine image, with both fixes
tools/download-1214.sh                    # downloads, verifies SHA-256 and assembles the hybrid (~404 GiB)
```

Then start it, either with GNmac's own `./start.sh` (Engram read from disk), or with the Engram tables in RAM:

```bash
sudo cp ../tools/ds41-1214-start /usr/local/sbin/
sudo /usr/local/sbin/ds41-1214-start "$PWD"    # verifies the RAM copy, starts serve.sh, waits for /health
```

[systemd/ds41-1214.service](systemd/ds41-1214.service) wraps the same command. The API is OpenAI- and
Anthropic-compatible on `127.0.0.1:8000`, model name `deepseek-v4.1-flash`, with no authentication: keep it on
localhost and use an SSH tunnel from other machines.

If you already have the full official 1214 checkpoint on disk, `tools/extract_official_nonexpert_local.py SRC OUT`
writes the non-expert set from it instead of downloading it again, and the Engram directory can be hardlinks to its
shards 47 and 48.

## Crash fix (2026-12-22)

GNmac 1.2.0 can crash with `CUDA error: an illegal memory access was encountered` (Xid 31 in `dmesg`) when a new
prompt of more than 16,384 tokens is read while a short request (roughly 500-2,500 tokens so far) is generating. It
happened six times here in two days of running three or four requests at once.

- **Cause:** `dsv41_split_reduce` runs large steps in two row slices, and both write their candidate blocks to the same
  rows of one shared buffer. The short requests are then filtered with the long prompt's blocks. When too few scores
  are left, vLLM's `top_k_per_row_decode` returns uninitialised positions, and the next kernel reads from them.
- **Fix:** [patches/fix-split-step-crash.patch](patches/fix-split-step-crash.patch) keeps each slice's candidate blocks
  and puts them back before they are used. The vLLM kernel itself is not changed.
- **Tested** on the machine in [results/](results/4x-cmp170hx-epyc7532-2026-12-20.md), with a 524,288 context and 0.97
  GPU memory use: the same load crashed the old image after 49 s and ran 630 s without an error on the fixed one. No
  slowdown was seen. The decode table above was measured before the fix and has not been repeated.

The old behaviour could also pick the wrong context for these requests without crashing. How much that affected
answers was not measured.

**If you built the image before this fix**, pull this repository, then in your `gnmac-1214` directory:

```bash
git apply ../patches/fix-split-step-crash.patch
docker/build.sh                           # then restart the server
```

To check it, run `python3 bench/split-crash-check.py` from this repository while nothing else uses the server. On an
unpatched image it can crash the server.

## Copying fix (2026-12-25)

GNmac 1.2.0 can miscopy long paths, names and numbers once a chat is longer than about 500-1,000 tokens. In agent
use this shows up as failed file reads and folders that do not exist.

- **Cause:** the sparse-attention layers take turns building a list of which earlier tokens to look at, and the layers
  after each builder reuse its list. `deepinfer_sm80_rocm.patch` caches the finished list once per KV-cache group, but
  the cache key does not say which layer built it. Many layers therefore use the list of an earlier builder. Short
  prompts are not affected, because every token is selected.
- **Fix:** [patches/fix-stale-lookback-lists.patch](patches/fix-stale-lookback-lists.patch) adds the building layer to
  both cache keys (prefill and decode), one line each.
- **Tested** on the machine in [results/](results/4x-cmp170hx-epyc7532-2026-12-20.md), same settings, one run each, with
  40 chats that had already used one long folder path 12 times:

  | | Wrong paths | Speed, 4 chats at once |
  |---|---:|---:|
  | before | 30 of 40 | 285 tok/s |
  | with the fix | 0 of 40 | 295 tok/s |
  | fix removed again | 29 of 40 | |

  The decode table at the top was measured before the fix and has not been repeated.

darkmaniac7 found the same cause independently and proposed a different fix to GNmac-lab in
[pull request 2](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx/pull/2), with tests at 73k-92k tokens.
Use one of the two, not both.

**If you built the image before this fix**, pull this repository, then in your `gnmac-1214` directory:

```bash
git apply ../patches/fix-stale-lookback-lists.patch
docker/build.sh                           # then restart the server
```

To check it, run `python3 bench/path-copy-check.py` from this repository. It is a slightly easier version of the test
above: the unpatched image got 15 of 40 wrong.

## Checking your build

1. `examples/smoke.py` (from the GNmac recipe): chat, tool call and image must pass.
2. `bench/decode.py`: compare with the table above at a known clock profile. Record your core clock, power limit and
   HBM clock with the numbers; without them the numbers mean little.
3. SojMMLU-30 through Claude Code: `bench/claude-ds41` points the Claude Code CLI at the local server and sets the
   real context window (262,144) so auto-compaction happens before the server's limit. Build a prompt with
   `bench/sojmmlu_prompt.py`, run `bench/sojmmlu-claude-code.sh`, score with `bench/sojmmlu_score.py`.

## Clocks

The numbers above depend on how the cards are clocked; see the profile table in
[results/](results/4x-cmp170hx-epyc7532-2026-12-20.md#clock-profiles). The short version: LLM decode on these cards
is limited by HBM bandwidth, and raising the HBM clock from ~1026 MHz to ~1863 MHz gave 40-50 %. That memory clock is
set through the HBM PLL, which `nvidia-smi` does not report. Any overclock or undervolt on a 170HX must be checked with
a full-VRAM pattern sweep, not just a benchmark: the failure mode is wrong bytes, not a crash.

## Optional mods

Add these only after the base build works.

| Mod | What it does |
|---|---|
| [Uncensored (dealignai)](mods/uncensored-dealignai/) | Builds a second hybrid with [dealignai's UNCENSORED 1214](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED) edits (92 tensors, 1.15 GiB, downloaded from their repo and checked by SHA-256). On this machine it removed stock 1214's refusals on China-politics questions. Switch builds with `HYBRID=` in `.env`, or with the included `ds41-switch` and an optional router that lists both builds in a chat UI. Its weights carry their own licence, which does not cover running it as a public service. |

## Credits

Built on GNmac-lab's recipe, LibertAI's EXL3 export, Curtis White's quantization config, DeepSeek's model, and
exllamav3 and vLLM. See [NOTICE.md](NOTICE.md). MIT licence for this repository's own files ([LICENSE](LICENSE)).
