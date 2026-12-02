# GGUF Budget Check

[简体中文](README.zh-CN.md) · English

Keep a model release inside a storage budget after quantization. GGUF Budget Check reads the headers of one GGUF file or a complete shard set. It reports total on-disk bytes, tensor payload bytes, effective bits per weight, and changes to individual tensors relative to a baseline.

The checks run offline with Python 3.10 or later. No packages, GPU, or model server are required.

## Choose a model download

If a model repository offers several GGUF variants, compare each complete file set against the space on the disk where you plan to store it. **[Download the example planner](examples/download-planner.html?raw=1)** and open it in a browser. The example uses synthetic filenames and sizes. Change the free space and reserve to see which choices fit. Expand a choice to see which shards you need.

Use **Language** in the header to switch between English and Simplified Chinese. The planner preserves the current budget, model selection and file checks when you switch.

To build a report from the current file listing of a public Hugging Face model, run:

```sh
python gguf_budget.py plan --repo ggml-org/models-moved --free-gib 10 --reserve-gib 2 --html choices.html
```

The command fetches model metadata and writes a self-contained report. It also prints the plan as JSON. You can pin the metadata lookup with `--revision`, or reproduce the example offline with the bundled inventory:

```sh
python gguf_budget.py plan --metadata examples/download-options.json --free-gib 10 --reserve-gib 2 --html my-plan.html
```

With 10 GiB free and 2 GiB reserved, the sample's 8 GiB model exactly fits the 8 GiB budget. The two-part 6.5 GiB model leaves 1.5 GiB beyond the reserve. Selecting its 0.5 GiB projector leaves 1 GiB. A split set missing a part has an unknown total and cannot be selected for verification.

The totals describe the listed artifacts at their final sizes. Temporary download files, existing cached data and required inference RAM or VRAM depend on your setup. An unknown file size or incomplete shard set remains visible in the report. A completed comparison exits 0 even when all options exceed the budget. Invalid inputs or an unavailable metadata service exit 2. Choose a new filename for the HTML output.

[Candidate research and comparable projects](RESEARCH-DOWNLOAD-PLANNER.md)

### Check the files you downloaded

Select one model and any auxiliary files in the HTML planner. Choose your downloaded files to check them in your browser. For a folder, choose the download root that contains the paths shown in the planner. The browser processes one file at a time and shows progress as it checks the contents. A size-only result means the inventory supplied no SHA-256.

**Try it with a real 1.13 MiB model.** Save and open the [TinyStories offline verifier](https://github.com/Presche/gguf-budget-check/raw/refs/heads/main/examples/verify-tinystories.html). Download [stories260K.gguf from the pinned Hugging Face revision](https://huggingface.co/ggml-org/models-moved/resolve/7ae2acaf51ef0706af00804d8fdd6ae9e70829ae/tinyllamas/stories260K.gguf). Select the model in the planner, then choose the downloaded file. Its expected length is 1,185,376 bytes. The same checks work offline once both files are saved.

For terminal use, **Download file list** saves a JSON manifest containing the relative paths, exact sizes and available Hub LFS SHA-256 digests. Keep the relative paths under a single download folder and run:

```sh
python gguf_budget.py verify --manifest gguf-file-list.json --directory ./downloaded-model
```

Supply the actual name of your saved JSON. The command reads just the listed files and prints JSON with per-file results. A file with a matching SHA-256 has verified content. A size-only match means the source metadata omitted the digest, so a same-length change would go undetected. Choose a materialized download folder with ordinary files. Cache snapshots with links into the Hub's blob store require a materialized copy.

To generate the same list from a terminal, select each option by the **first actual file path** shown in the planner. For a split model, selecting the first shard includes its entire set.

```sh
python gguf_budget.py plan --metadata examples/download-options.json --free-gib 10 --reserve-gib 2 --choose Q6_K/Trail-7B-Q6_K-00001-of-00002.gguf --include-aux mmproj-Trail-f16.gguf --manifest selection.json
```

The verifier exits 0 if all listed files pass the available checks, 1 for a missing file or content mismatch, and 2 when an invalid manifest, inaccessible file or changing input prevents a reliable result. Its comparison uses the manifest you supply. Save the list from a known publisher and keep its revision alongside your download.

## Try the demo

The demo creates artificial GGUF records for testing storage calculations. It contains no trained weights.

```text
python demo.py .fixtures
python gguf_budget.py inspect --output .fixtures/baseline.json .fixtures/baseline-00001-of-00002.gguf .fixtures/baseline-00002-of-00002.gguf
python gguf_budget.py check --policy example-policy.json --baseline .fixtures/baseline.json .fixtures/baseline-00001-of-00002.gguf .fixtures/baseline-00002-of-00002.gguf
python gguf_budget.py check --policy example-policy.json --baseline .fixtures/baseline.json .fixtures/regression-00001-of-00002.gguf .fixtures/regression-00002-of-00002.gguf
```

The example policy allows 850 total bytes and 6 payload bits per weight. Changing one tensor from `Q4_K` to `Q6_K` leaves the shape intact and exceeds both limits.

| Synthetic artifact | On-disk bytes | Tensor payload bytes | Payload BPW | Exit status |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 736 | 352 | 5.333333 | 0 |
| Regression | 868 | 484 | 7.333333 | 1 |

## Use it in CI

Run `inspect` on an approved artifact and keep its JSON report with your release configuration. Run `check` on the candidate using a policy and, optionally, that baseline report. For sharded models, pass all shard paths. The inspector orders them by the embedded zero-based shard index.

```json
{
  "schema_version": 1,
  "max_artifact_bytes": 4294967296,
  "max_tensor_payload_bpw": 5.25,
  "architecture": "llama",
  "required_tensor_types": {
    "output_norm.weight": "F32"
  }
}
```

Every field after `schema_version` is optional. Set at least one. Byte limits include the entire artifact, including metadata and alignment padding. Payload BPW is eight times the serialized tensor bytes divided by the number of stored tensor elements. Block scales are part of the payload. The report rounds BPW for display and compares limits using the exact ratio.

An optional `--baseline` fails on changed architecture, added or missing tensors, and changed shapes. It records changes to quantization types so you can review a different allocation at the same budget. Use `required_tensor_types` to pin specific tensors.

The CLI writes JSON for a completed check. Exit status `0` means the check passed. Exit status `1` means a policy violation, with details in `failures`. Exit status `2` means an unreadable or unsupported input, incomplete shard set, or invalid policy, with details on stderr. Use `--output report.json` to write a UTF-8 report directly on Windows or Linux.

## Format support

- Little-endian GGUF v3 files and llama.cpp-style split metadata. The inspector checks duplicate names, inconsistent or missing shards, alignment, and declared tensor ranges.
- Types sized by the GGML block table in llama.cpp v1.1.0 include `F32`, `F16`, `F64`, `BF16`, `F8_E4M3`, `I8`, `I16`, `I32`, `I64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K` through `Q6_K`, `Q8_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, `TQ1_0`, `TQ2_0`, `MXFP4`, `NVFP4`, `Q1_0`, and `Q2_0`. An unknown or removed type ID stops inspection with status `2`.
- Header parsing is bounded by 128 MiB, 65,536 metadata keys and 4 million array items per shard. The complete artifact is limited to 256 shards and 100,000 tensors. Each JSON input may contain up to 64 MiB.
- The report describes storage and tensor layout. Weight integrity, model quality, and runtime memory require separate evidence.

[GGUF format specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [Quantization block definitions pinned to llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/blob/v1.1.0/gguf-py/gguf/constants.py)

## Run the tests

```text
python -m unittest -v
```

The suite covers the passing and failing artifacts, exact BPW thresholds, shape drift, incomplete shard sets, and unsupported input. The included CI tests Python 3.10 and 3.13 on Ubuntu and Windows.

### Smoke test a public trained model

Run `python scripts/verify_public_model.py` to fetch ggml-org's 1,185,376-byte conversion of the MIT-licensed TinyStories `stories260K` checkpoint at a pinned revision. The script verifies the published SHA-256 before inspecting the tensor headers. It checks that the CLI accepts a policy with the exact file-size limit and fails with the reported storage violation when the limit is one byte lower. It prints the measured tensor count, serialized weight bytes, effective payload BPW, and exit statuses as JSON. The script uses a temporary directory and never executes model inference.

Use `--model path/to/stories260K.gguf` to verify an existing copy with the same hash. Add `--cross-check` to compare every tensor with an installed upstream `gguf` reader. The [public model smoke workflow](.github/workflows/public-model-smoke.yml) can also run from GitHub Actions.

The pinned model passed on an Ubuntu GitHub Actions runner on December 1, 2026. Inspection found 48 tensors with 1,171,200 payload bytes and 32.0 payload bits per weight. The 1,185,376-byte limit passed. A limit one byte lower failed with only the storage violation. [Verified CI run](https://github.com/Presche/gguf-budget-check/actions/runs/46609782917)

[Original checkpoint and MIT license](https://huggingface.co/karpathy/tinyllamas) · [Pinned GGUF artifact and checksum](https://huggingface.co/ggml-org/models-moved/blob/7ae2acaf51ef0706af00804d8fdd6ae9e70829ae/tinyllamas/stories260K.gguf)

[MIT license](LICENSE) · [Project selection and alternatives](CANDIDATES.md)
