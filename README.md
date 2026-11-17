# AI_infra_2

MoE 训推算子项目（W1：PyTorch 参考、布局与确定性契约）。

## 当前状态

- 理论/源码阅读：完成。
- 环境：已建好，见 `docs/env.md`。
- Forward 参考：`naive_combine` + `layout_combine`，fixture 与布局测试通过。
- 确定性：契约与测试规范见 `docs/determinism.md`；W4/W5 补实测。
- 下一步：W1 接入侦察（OLMoE/vLLM）+ Phase 1 收尾；W2 开始 CUDA/Triton。
- 本阶段不写 Triton/CUDA kernel、自定义 backward、vLLM adapter，也不做性能调优。

## 环境

```bash
cd /data/hejiarui/AI_infra_2
source .venv/bin/activate
# 或
~/.local/bin/uv run python your_script.py
```

- Python 3.12.13
- torch 2.13.0+cu129
- triton 3.7.1
- vllm 0.31.0
- venv 实际路径：`/data/hejiarui/AI_infra_2/.venv`

不要使用系统 Python 3.10，也不要 `--system-site-packages`。

## 目录

```text
AI_infra_2/
├── README.md
├── pyproject.toml
├── pyrightconfig.json
├── docs/
│   ├── env.md
│   ├── hand_case.md
│   └── determinism.md
├── reference/
│   ├── naive_combine.py
│   └── layout_combine.py
├── scripts/
│   └── validate_test.py
└── tests/
    ├── fixture_utils.py
    ├── test_fixture_metadata.py
    ├── test_naive_combine.py
    ├── test_layout_combine.py
    └── fixtures/
        ├── hand_case_4t3e2.json
        └── hand_case_4t4e2_empty.json
```

## 运行

```bash
.venv/bin/pytest -q
.venv/bin/python scripts/validate_test.py
```

## 约定

- fixture 里的数不要改；需要新覆盖时另建 fixture。
- naive oracle、layout reference、kernel 不要共用同一套索引逻辑，避免同错。
- 手算用例在 FP32 中可精确表示，验收用位级相等，不用 `allclose`。
- 确定性测试与数值正确性分开报告；详见 `docs/determinism.md`。
