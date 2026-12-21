# Credits and licences

This repository only adds a patch, tools and measurements on top of other people's work. It contains no model
weights and no engine code.

| Project | What it provides here | Licence |
|---|---|---|
| [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx) @ `2ad5741` (recipe 1.2.0) | the engine image, its CMP 170HX kernels and patches, `serve.sh`, `make_hybrid.py` and `fetch_official_nonexpert.py` (patched by `patches/gnmac-1.2.0-to-1214.patch`), and the download script that `tools/download-1214.sh` adapts | MIT; parts of the image it builds are Apache-2.0 (see that repo's NOTICE.md, including the Morrowmake tensor-core MoE kernels) |
| [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `8108c1f` | the model: non-expert FP8 tensors and the Engram tables | MIT |
| [LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw) @ `014871e` | the routed experts, EXL3 2.9 bpw | MIT |
| [CurtisAccelerate/DeepSeekv41-Flash-1017-EXL3-CMP170HX](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-1017-EXL3-CMP170HX) @ `b8b9e99` | `quantization_config.json`, the EXL3/FP8 split (unchanged for 1214) | see that repository |
| [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), [vLLM](https://github.com/vllm-project/vllm) | EXL3 format and kernels; the inference engine (both inside the GNmac image) | MIT; Apache-2.0 |
| [dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED](https://huggingface.co/dealignai/DeepSeek-V4.1-Flash-1214-UNCENSORED) @ `01c54b3` (DealignAI, with [Lyber AI](https://huggingface.co/lyber-ai/DeepSeek-V4.1-Flash-1214-UNCENSORED)) | the optional uncensored mod: its 92 edited tensors are downloaded from that repo by `mods/uncensored-dealignai/` and never redistributed here | DealignAI Community Model License v0.3 for the edits; MIT for the unchanged upstream weights |
| [Sojun80/SojMMLU-30v1](https://github.com/Sojun80/SojMMLU-30v1) | the SojMMLU-30 questions used in `results/` (not redistributed here) | see that repository |

`tools/download-1214.sh`, `tools/extract_official_nonexpert_local.py` and `patches/gnmac-1.2.0-to-1214.patch` are
adapted from GNmac-lab's MIT-licensed `tools/download.sh`, `tools/fetch_official_nonexpert.py`, `tools/make_hybrid.py`
and `serve.sh`; GNmac-lab's copyright and licence for that code are in [LICENSE.GNmac-lab](LICENSE.GNmac-lab). Everything
else here is under this repository's [LICENSE](LICENSE).
