# 环境记录（2026-11-03）

## 主机

| 项 | 值 |
| --- | --- |
| 主机名 | server25 |
| OS | Ubuntu 22.04.5 LTS (Jammy) |
| 内核 | 5.15.0-88-generic |
| CPU | 144 逻辑核 |
| 内存 | 976 GiB |
| GPU | 4 × NVIDIA A40 46 GB |
| 驱动 | 570.172.08 |
| 驱动支持的 CUDA | 12.8 |
| Compute Capability | 8.6 (sm_86) |

检查时 GPU 占用：

```text
0, 345 MiB / 46068 MiB, 12%
1, 25773 MiB / 46068 MiB, 100%
2, 25777 MiB / 46068 MiB, 100%
3, 3 MiB / 46068 MiB, 0%
```

跑任务前先看 `nvidia-smi`，用 `CUDA_VISIBLE_DEVICES` 选空闲卡。不要把 `cuda:0` 写死。

## 目录与磁盘

```text
/home/hejiarui/AI_infra_2 -> /data/hejiarui/AI_infra_2
```

| 项 | 值 |
| --- | --- |
| 项目真实路径 | `/data/hejiarui/AI_infra_2` |
| venv 真实路径 | `/data/hejiarui/AI_infra_2/.venv` |
| venv 大小 | 约 11 GB |
| `/data` 可用 | 约 3.0 TB |
| `/home` 可用 | 约 60 GB（已 100% 使用） |
| uv cache | `/data/hejiarui/.cache/uv` |

`/home` 空间很紧，venv、uv cache、模型缓存都放 `/data`。

## 工具链

| 项 | 值 |
| --- | --- |
| uv | 0.11.16（`~/.local/bin/uv`） |
| Python | 3.12.13（uv managed） |
| Python 路径 | `~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu` |
| PyTorch | 2.13.0+cu129 |
| PyTorch CUDA | 12.9 |
| Triton | 3.7.1 |
| vLLM | 0.31.0+cu129 |
| Transformers | 5.17.0 |
| NumPy | 2.3.5 |
| pytest | 9.2.0 |

驱动只支持到 CUDA 12.8；PyPI 默认的 torch 2.13 / vLLM 0.31 是 CUDA 13 构建，需要 r580+ 驱动。因此 `pyproject.toml` 固定使用：

- `pytorch-cu129`：`https://download.pytorch.org/whl/cu129`
- `vllm-cu129`：`https://wheels.vllm.ai/0.31.0/cu129/`
- 默认索引：清华 TUNA

不要删除 `[tool.uv.sources]` 里 torch / torchaudio / torchvision / torchcodec / vllm 的映射，否则 uv 会解析成 CUDA 13 wheel。

## 创建与复现

```bash
cd /data/hejiarui/AI_infra_2

export UV_CACHE_DIR=/data/hejiarui/.cache/uv
~/.local/bin/uv sync
```

当前 `uv.lock` 已生成，复现时用：

```bash
~/.local/bin/uv sync --frozen
```

## Smoke test

```text
python: 3.12.13
prefix: /data/hejiarui/AI_infra_2/.venv
torch: 2.13.0+cu129, cuda: 12.9
cuda_available: True
device0: NVIDIA A40
capability0: (8, 6)
matmul_ok: (256, 256), torch.bfloat16
triton: 3.7.1
vllm: 0.31.0
transformers: 5.17.0
```

`CUDA_VISIBLE_DEVICES=0` 下只看到 1 张 A40，BF16 matmul 正常。

## CUDA toolkit（2026-11-09 更新）

`nvcc` 已可用：

```text
/data/hejiarui/cuda-12.9/bin/nvcc
release 12.9, V12.9.86
```

`~/.bashrc` 已加入：

```bash
export CUDA_HOME=/data/hejiarui/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.6"
export TORCH_EXTENSIONS_DIR=/data/hejiarui/.cache/torch_extensions
```

验证：

```text
torch.utils.cpp_extension.CUDA_HOME -> /data/hejiarui/cuda-12.9
cuda_smoke_ok True
```

说明：

- 安装时 `/tmp/cuda-installer.log` 被其他用户占用，runfile 报 `Log file not open` + segfault。
- 解决方式：解包 runfile，使用 `LD_PRELOAD` 把 log 路径重定向到 `/data/hejiarui/cuda_tmp/cuda-installer.log`，无需 root，不装驱动。
- 运行 CUDA extension 时确保 `.venv/bin` 在 `PATH`（激活 venv 即可），否则 torch 找不到 `ninja`。

## 使用方式

```bash
cd /data/hejiarui/AI_infra_2
source .venv/bin/activate
# 或
~/.local/bin/uv run python your_script.py
```

不要把系统 Python 3.10 的包混进来，也不要使用 `--system-site-packages`。
