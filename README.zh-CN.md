# GGUF 下载规划与校验

简体中文 · [English](README.md)

下载本地模型前，先算清整套 GGUF 分片及辅助文件占多少磁盘空间。下载完成后，可以在浏览器里检查文件是否齐全，并核对已有的 SHA-256。维护量化模型的开发者也可以在 CI 中检查产物的大小、张量形状和量化类型。

## 先用真实模型试一次

1. 下载离线校验页和固定版本的 TinyStories 模型。模型大小为 **1,185,376 字节**，约 1.13 MiB。[离线校验页](https://github.com/Presche/gguf-budget-check/raw/refs/heads/main/examples/verify-tinystories.html) · [模型文件](https://huggingface.co/ggml-org/models-moved/resolve/7ae2acaf51ef0706af00804d8fdd6ae9e70829ae/tinyllamas/stories260K.gguf)
2. 在 Edge 或 Chrome 打开保存的 HTML，在右上角的 **Language** 选择 **简体中文**。展开模型，点 **设为主模型**，再点 **选择文件** 并选中下载好的 `stories260K.gguf`。
3. 查看结果。**SHA-256 一致** 表示文件内容通过校验。**仅核对大小** 表示清单没有提供 SHA-256，只能确认字节数。列表也会标出缺失、内容不匹配和重名的文件。

校验在本机浏览器中进行，可断网使用，无需安装 Python 或启动服务。多个文件可以按文件名批量选择。如果不同分片或辅助文件同名，请让文件夹结构保留清单里的相对路径，再选择下载根目录。

切换语言会保留预算、文件选择和校验进度。也可以在打开的本地 HTML 地址后加上 `#zh-CN`，直接以中文显示。

## 给自己的模型做规划

先打开[容量规划示例](https://github.com/Presche/gguf-budget-check/raw/refs/heads/main/examples/download-planner.html)，把可用空间和预留空间改成自己的数值，展开模型查看分片。当可用空间为 10 GiB、预留 2 GiB 时，示例中的 8 GiB 模型刚好放得下。预算按选中文件的最终大小计算，实际下载还可能使用缓存或临时空间。

在仓库根目录使用 Python 3.10 或更高版本执行以下命令。生成报告时只抓取公开模型的文件元数据，模型权重由你按需下载。

```sh
python gguf_budget.py plan --repo ggml-org/models-moved --free-gib 10 --reserve-gib 2 --html choices.html
```

用 `--revision` 固定公开仓库版本，或改用 `--metadata examples/download-options.json` 在离线环境下从已有的元数据生成报告。上述命令中的 `choices.html` 应为新文件名。若要在另一台机器核验，点 **下载文件清单** 保存 JSON。

```sh
python gguf_budget.py verify --manifest gguf-file-list.json --directory ./downloaded-model
```

校验以你选择的清单为准，应保留可信来源和版本信息。退出码 `0` 表示通过可执行的全部校验，`1` 表示存在缺失或不匹配，`2` 表示清单无效、文件不可读或读取期间发生变化。

## 模型维护者如何使用

用 `inspect` 查阅 GGUF v3 张量布局和实际存储，用 `check --policy` 在 CI 中约束文件大小或量化类型。分片模型传入所有文件。以下示例可在本机复现，不会下载模型权重。

```sh
python demo.py .fixtures
python gguf_budget.py inspect .fixtures/baseline-00001-of-00002.gguf .fixtures/baseline-00002-of-00002.gguf
python gguf_budget.py check --policy example-policy.json .fixtures/baseline-00001-of-00002.gguf .fixtures/baseline-00002-of-00002.gguf
python -m unittest -v
```

具体策略字段、格式支持和公开模型复验方法见[英文技术文档](README.md)。[许可证](LICENSE)
