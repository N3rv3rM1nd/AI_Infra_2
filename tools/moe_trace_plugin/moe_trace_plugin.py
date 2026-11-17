from __future__ import annotations

import atexit
import functools
import importlib
import json
import os
import threading
from pathlib import Path

DEFAULT_OUT_DIR = "/data/hejiarui/AI_infra_2/logs/moe_trace"

_INSTALLED = False
_LOCK = threading.Lock()
_CALLS_SINCE_DUMP = 0
_COUNTS: dict[str, int] = {}
_ERRORS: list[str] = []

def _bump(key: str) -> None:
    global _CALLS_SINCE_DUMP
    _COUNTS[key] = _COUNTS.get(key, 0) + 1
    _CALLS_SINCE_DUMP += 1

    if _CALLS_SINCE_DUMP >= 64:
        _CALLS_SINCE_DUMP = 0
        _dump()

def _dump() -> None:
    out_dir = Path(os.environ.get("MOE_TRACE_OUT_DIR", DEFAULT_OUT_DIR))
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "counts": dict(_COUNTS),
        "errors": list(_ERRORS),
    }

    path = out_dir / f"trace_{os.getppid()}.json"
    tmp = path.with_name(path.name + ".tmp")

    with _LOCK:
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(path)

def _wrap_class(
    module_name: str, 
    class_name: str,
    method_name: str,
    key: str,
) -> None:
    try:
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        original = getattr(cls, method_name)

        @functools.wraps(original)    # 将原本的方法进行包装
        # functools.wraps把original的元信息抄到wrapper上
        def wrapper(*args, **wargs):
            _bump(key)
            return original(*args, **wargs)  # 原本的method被加了记录函数

        setattr(cls, method_name, wrapper) # 替换原来的method
    except Exception as exc:
        _ERRORS.append(f"{class_name}.{method_name}: {exc!r}")

def _wrap_function(
    module_name: str,
    func_name: str,
    key: str,
) -> None:
    try: 
        module = importlib.import_module(module_name)
        original = getattr(module, func_name)

        @functools.wraps(original)
        def wrapper(*args, **kwargs):
            _bump(key)
            return original(*args, **kwargs)

        setattr(module, func_name, wrapper)
    except Exception as exc:
        _ERRORS.append(f"{func_name}: {exc!r}")

def install() -> None:
    global _INSTALLED

    if _INSTALLED:
        return 
    _INSTALLED = True

    atexit.register(_dump)

    _wrap_class(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep",
        "MoEPrepareAndFinalizeNoDPEPModular",
        "prepare",
        "no_dp_ep.prepare",
    )
    _wrap_class(
        "vllm.model_executor.layers.fused_moe.prepare_finalize.no_dp_ep",
        "MoEPrepareAndFinalizeNoDPEPModular",
        "finalize",
        "no_dp_ep.finalize",
    )
    _wrap_class(
        "vllm.model_executor.layers.fused_moe.experts.triton_moe",
        "TritonExperts",
        "apply",
        "triton_moe.TritonExperts.apply",
    )
    _wrap_class(
        "vllm.model_executor.models.olmoe",
        "OlmoeMoE",
        "forward",
        "olmoe.OlmoeMoE.forward",
    )

    # 可能不走，但必须记录 0
    _wrap_function(
        "vllm.model_executor.layers.fused_moe.moe_permute_unpermute",
        "moe_permute",
        "moe_permute",
    )
    _wrap_function(
        "vllm.model_executor.layers.fused_moe.moe_permute_unpermute",
        "moe_unpermute",
        "moe_unpermute",
    )
    _wrap_function(
        "vllm.model_executor.layers.fused_moe.moe_permute_unpermute",
        "moe_prepare_scatter",
        "moe_prepare_scatter",
    )

    # 记录 no-op 路径是否被调用
    _wrap_class(
        "vllm.model_executor.layers.fused_moe.topk_weight_and_reduce",
        "TopKWeightAndReduceNoOP",
        "apply",
        "topk_noop.apply",
    )

    _dump()


        

    