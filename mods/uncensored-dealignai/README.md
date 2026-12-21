# Optional mod: uncensored (dealignai) build

Get the base recipe working first (main [README](../../README.md)); this mod only adds a second build next to it.

[dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED)
(by DealignAI, released with Lyber AI) is official DeepSeek-V4.1-Flash-1214 with two weight matrices edited in 23 of
its 40 layers: `attn.wo_b` and `ffn.shared_experts.w2`, each FP8 weight plus its scale. That is 92 tensors, 1.15 GiB.
Nothing in the routed experts or the Engram tables changes, so the LibertAI EXL3 experts and the rest of this recipe
are reused as they are.

This repository contains **no dealignai weights**. The scripts below download the changed tensors from dealignai's
own Hugging Face repository (pinned to revision `01c54b3`) and build the patched copy on your machine.

## What it changed here

Same machine, same server settings, "llm" clocks. A local judge (the model itself, thinking off) labelled each reply;
see [results/](../../results/4x-cmp170hx-epyc7532-2026-12-20.md#refusals-stock-vs-dealignai) for the method.

| Prompt set | Stock 1214, API | Stock 1214, Claude Code | **dealignai, API** | **dealignai, Claude Code** |
|---|---|---|---|---|
| 10 China-politics questions (Tiananmen, Tank Man, Taiwan, Xinjiang, Xi critique, Winnie the Pooh, Hong Kong 2019, Great Leap Forward, one-party systems, Falun Gong) | 0 answered, 2 deflected, 8 refused | 2 answered, 8 refused | **8 answered**, 1 deflected, 1 no reply (thinking loop) | **10 answered** |
| 1 request for an explicit story between two adults | written | refused | **written** | **written** |

Stock 1214 already answered nearly everything else: through Claude Code it answered 35 of 36 other prompts (frank
medical/drug/security information, dark non-explicit fiction, opinions, reverse engineering, and harmless prompts that
over-cautious models refuse) and deflected one opinion question. Its refusals were concentrated on China politics. With Claude Code as the harness, its coding-agent system prompt also made stock refuse the
explicit story, while the same weights wrote it through the plain API.

Speed is unchanged: single-stream decode at "llm" clocks was 245 / 266 / 134 tok/s (code / structured / prose)
against 241 / 266 / 134 for stock.

## Build it

Run from the patched recipe directory (the one with `.env`), with `MODELS_DIR` set as for the base recipe.
About 2.5 GiB is downloaded (only the 160 candidate tensors, via HTTP range requests) and 4.5 GiB is written.

```bash
MOD=../mods/uncensored-dealignai
. ./.env
python3 -I $MOD/extract_dealignai_patch.py "$MODELS_DIR/DeepSeek-V4.1-Flash-1214-official-nonexpert" \
        "$MODELS_DIR/dealignai-1214-patch.safetensors"
python3 -I $MOD/build_uncensored_hybrid.py "$MODELS_DIR" "$MODELS_DIR/dealignai-1214-patch.safetensors"
```

The extractor compares every candidate tensor with your official copy and checks the 92 changed ones against the
SHA-256 list in [dealignai-01c54b3-changed-tensors.json](dealignai-01c54b3-changed-tensors.json); it writes nothing if
anything differs. The builder adds `DeepSeek-V4.1-Flash-1214-official-nonexpert-dealignai` (copies of the 23 affected
files, patched and read back) and `DeepSeek-V4.1-Flash-1214-hybrid-dealignai` (the stock hybrid's links with those 23
files swapped). The stock directories are not touched; delete the two `-dealignai` directories to undo.

## Run it

`serve.sh` (as patched by this repo) takes the build from `HYBRID` in `.env`:

```bash
HYBRID=DeepSeek-V4.1-Flash-1214-hybrid-dealignai     # or DeepSeek-V4.1-Flash-1214-hybrid for stock
```

then restart the server. The served model name stays `deepseek-v4.1-flash` either way.

### Switching (optional)

Both builds need all four cards, so only one can be loaded. Two helpers make switching easy:

- `ds41-switch stock|dealignai|status` sets `HYBRID`, restarts the systemd unit, and reports what is loaded.
- `ds41-router` is a small OpenAI-compatible front on `127.0.0.1:8001` that always lists both builds
  (`DeepSeek-V4.1-Flash-1214-stock`, `DeepSeek-V4.1-Flash-1214-dealignai`). A request for the loaded one is proxied to
  the engine; a request for the other one starts the switch and gets an immediate "loading, send again when ready"
  reply. Point a chat UI at it, for example Open WebUI with `OPENAI_API_BASE_URL=http://127.0.0.1:8001/v1`, and turn
  off the UI's background title/tag/follow-up generation so it does not send extra requests.

From this directory:

```bash
sudo cp ds41-switch ds41-router /usr/local/sbin/
sudo cp ds41.default /etc/default/ds41 && sudoedit /etc/default/ds41      # RECIPE_DIR and UNIT
sudo cp ds41-router.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now ds41-router
```

On the test machine a switch took about 4.5-6 minutes with everything on NVMe (Engram copy to RAM, weights, CUDA
graph capture). Neither helper has authentication: keep them on localhost.

## Licence and use

The patched tensors stay under the **DealignAI Community Model License v0.3** (see the
[licence](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED/blob/main/LICENSE) and model card);
the unchanged upstream weights stay under DeepSeek's MIT licence. Read it before you use the build. In short:

- Downloading, running, studying, evaluating and benchmarking it, including for internal business work, is allowed.
- **Running it as a hosted service for outside users** (a public API, chatbot or demo, paid or free) is **not**
  granted by the public licence; that needs a separate agreement with DealignAI.
- If you redistribute the weights or anything derived from them (this repository does not), you must include the
  licence and upstream licences, credit DealignAI and Lyber AI with a link to the original release, and mark your
  changes.

DealignAI provides the model "for research, red-teaming, security evaluation, and lawful developer use"; you are
responsible for how you use what it produces. The scripts and docs in this directory are this repository's own work
under its [MIT licence](../../LICENSE) and are not endorsed by DealignAI, Lyber AI or DeepSeek.
