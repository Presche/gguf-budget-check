# Choosing a local model download

**December 2, 2026, China Standard Time.** We selected a pre-download GGUF disk planner. A user choosing between quantizations needs the byte total for each complete variant and the space left on their own drive. The existing GGUF Budget Check can inspect exact sizes after download. A repository listing can answer the earlier question without reading weight data.

| Candidate | Direct comparisons | Adjacent comparisons |
| --- | --- | --- |
| Compare download variants against free disk | Hugging Face Hub CLI (per-selection dry runs), llmfit (model-library disk planning) | gguf-parser-go (artifact inspection), llama.cpp (quantization and inference) |
| Compare measured local inference speed | llmfit (hardware benchmarks), GuideLLM and AIPerf (serving benchmarks) | llama-swap (runtime monitoring) |
| Check whether a local model can request a tool | llmfit (served-model probe), Gorilla/BFCL (function-calling evaluation) | promptfoo (evaluation toolkit), Ollama (local model server) |

## Why start with download size?

On November 26, llama.cpp v1.1.0 introduced quantization targets for bit rate and file size. A publisher can now generate alternative artifacts at chosen sizes. The Hy3 GGUF model card illustrates the choice facing a downloader: some variants have one file and others have a directory of shards. A Hub maintainer documented users running out of disk space on large downloads. The existing `hf download --dry-run` already lists files and calculates an estimate for a supplied selection. The proposed interface compares several choices in one view and applies the user's space reserve to each. [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0) · [Hy3 download examples](https://huggingface.co/bartowski/Hy3-GGUF) · [Hub disk-space issue](https://github.com/huggingface/huggingface_hub/issues/1551) · [Hub CLI documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

For a complete listing with known file sizes, subtract the chosen variant's total from the entered free bytes and reserve. A missing shard or size leaves the decision unresolved. Bytes already cached, temporary files and filesystem allocation can change how much space a real download consumes. A separate Ollama report describes a 24 GB Mac reaching critical memory pressure despite the loader's initial estimate. Disk arithmetic alone cannot establish runtime memory use or speed. [Ollama issue #19757](https://github.com/ollama/ollama/issues/19757)

**Acceptance example.** With 9 GiB free and a 2 GiB reserve, the budget is 7 GiB. A complete 5 GiB variant leaves 2 GiB of that budget available. An 8 GiB variant exceeds it by 1 GiB. A listing with only the second of three shards should prompt the user to obtain the missing sizes. The next demand signal would be people using this comparison to choose a different download on their own drives.

## Alternatives

**Local speed comparison.** On November 30, llama-swap v278 replaced its monitoring backend and added mixed-GPU support. AIPerf v0.14.0 added a normalized interactivity metric on November 20. An earlier llmfit report traced inflated throughput to stopping the timer before reading the response body. A credible comparison tool would need recorded workload settings and end-to-end measurements from actual machines. [llama-swap release](https://github.com/mostlygeek/llama-swap/releases/tag/v278) · [AIPerf release](https://github.com/ai-dynamo/aiperf/releases/tag/v0.14.0) · [Measurement discrepancy](https://github.com/AlexsJones/llmfit/issues/1028)

**Tool-use verification.** An Ollama user found a model advertising tool support that returned text where the client expected a structured call. On November 23, llmfit v1.1.21 shipped a tool-call probe for a served model. A useful extension would have to cover failure cases beyond this existing test. [User reproduction](https://github.com/AlexsJones/llmfit/issues/1165) · [llmfit release](https://github.com/AlexsJones/llmfit/releases/tag/v1.1.21)

## Repository baselines

GitHub totals, creation dates and latest push dates were read on December 1 UTC. Age is the difference in calendar dates. Latest push includes automation. The last column links to the dated AwesomeRepos series for net changes over the preceding 7 and 30 complete days. A November 30 end date covers November 24–30 and November 1–30. A November 28 end date covers November 22–28 and October 30–November 28. A November 26 end date covers November 20–26 and October 28–November 26. The end dates vary by source. The unavailable history for gguf-parser-go has a 318-star baseline for later comparison.

| Repository | Stars | 7 days | 30 days | Created (age in days) | Latest push UTC | Growth through UTC |
| --- | ---: | ---: | ---: | --- | --- | --- |
| [huggingface/huggingface_hub](https://api.github.com/repos/huggingface/huggingface_hub) | 4,096 | +28 | +75 | 2020-12-22 (2,170) | 2026-12-01 | [Nov 30](https://awesomerepos.com/huggingface/huggingface_hub) |
| [AlexsJones/llmfit](https://api.github.com/repos/AlexsJones/llmfit) | 39,524 | +242 | +988 | 2026-02-15 (289) | 2026-12-01 | [Nov 30](https://awesomerepos.com/AlexsJones/llmfit) |
| [gpustack/gguf-parser-go](https://api.github.com/repos/gpustack/gguf-parser-go) | 318 | Unknown | Unknown | 2024-05-28 (917) | 2026-12-01 | Unknown |
| [ggml-org/llama.cpp](https://api.github.com/repos/ggml-org/llama.cpp) | 136,905 | +575 | +3,730 | 2023-03-10 (1,362) | 2026-12-01 | [Nov 28](https://awesomerepos.com/ggml-org/llama.cpp) |
| [vllm-project/guidellm](https://api.github.com/repos/vllm-project/guidellm) | 1,819 | +13 | +78 | 2024-05-29 (916) | 2026-12-01 | [Nov 30](https://awesomerepos.com/vllm-project/guidellm) |
| [ai-dynamo/aiperf](https://api.github.com/repos/ai-dynamo/aiperf) | 925 | +20 | +86 | 2025-04-16 (594) | 2026-12-01 | [Nov 30](https://awesomerepos.com/ai-dynamo/aiperf) |
| [mostlygeek/llama-swap](https://api.github.com/repos/mostlygeek/llama-swap) | 6,362 | +56 | +214 | 2024-10-04 (788) | 2026-12-01 | [Nov 30](https://awesomerepos.com/mostlygeek/llama-swap) |
| [ShishirPatil/gorilla](https://api.github.com/repos/ShishirPatil/gorilla) | 13,088 | +1 | +24 | 2023-05-19 (1,292) | 2026-10-17 | [Nov 30](https://awesomerepos.com/ShishirPatil/gorilla) |
| [promptfoo/promptfoo](https://api.github.com/repos/promptfoo/promptfoo) | 27,896 | +254 | +1,206 | 2023-04-28 (1,313) | 2026-12-01 | [Nov 26](https://awesomerepos.com/promptfoo/promptfoo) |
| [ollama/ollama](https://api.github.com/repos/ollama/ollama) | 188,737 | +626 | +3,167 | 2023-06-26 (1,254) | 2026-12-01 | [Nov 28](https://awesomerepos.com/ollama/ollama) |
