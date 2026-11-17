from __future__ import annotations

import asyncio
import contextlib
import os
from dataclasses import dataclass
from typing import Iterable, Sequence
from functools import lru_cache

import pynvml

_MIB = 1024 * 1024
_NVML_READY = False

def _ensure_nvml() -> None:
    global _NVML_READY # 如果不加global声明 后面的赋值会被当作局部变量 如果是只读则不影响
    if not _NVML_READY:
        pynvml.nvmlInit()
        _NVML_READY = True

@lru_cache(maxsize=64) # 防止同一值多次计算 可直接从缓存访问
def _handle(index: int): # 根据索引拿句柄
    _ensure_nvml()
    return pynvml.nvmlDeviceGetHandleByIndex(index)

def _device_name(handle) -> str:
    name = pynvml.nvmlDeviceGetName(handle)
    return name.decode() if isinstance(name, bytes) else name

@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    total_mib: int
    used_mib: int
    free_mib: int
    utilization: int

@dataclass(frozen=True)
class MemoryAttribution:
    gpu_index: int
    baseline_mib: int
    loaded_mib: int
    peak_mib: int
    our_proc_mib: int
    attributed_load_mib: int
    attributed_peak_mib: int

def gpu_total_mib(index: int) -> int:
    mem = pynvml.nvmlDeviceGetMemoryInfo(_handle(index))
    return int(mem.total // _MIB)

def gpu_used_mib(index: int) -> int:
    mem = pynvml.nvmlDeviceGetMemoryInfo(_handle(index))
    return int(mem.used // _MIB)

def gpu_free_mib(index: int) -> int:
    return gpu_total_mib(index) - gpu_used_mib(index)

def gpu_utilization(index: int) -> int:
    return int(pynvml.nvmlDeviceGetUtilizationRates(_handle(index)).gpu)

def read_gpu(index: int) -> GpuInfo:
    handle = _handle(index)
    total = gpu_total_mib(index)
    used = gpu_used_mib(index)
    return GpuInfo(
        index=index,
        name=_device_name(handle),
        total_mib=total,
        used_mib=used,
        free_mib=total - used,
        utilization=gpu_utilization(index),
    )

def list_gpus() -> list[GpuInfo]:
    _ensure_nvml()
    return [read_gpu(i) for i in range(pynvml.nvmlDeviceGetCount())]

def pick_gpu(
    required_free_mib: int = 0,
    exclude: Iterable[int] = (),
) -> GpuInfo:
    excluded = set(exclude)
    candidates = [
        g
        for g in list_gpus()
        if g.index not in excluded and g.free_mib >= required_free_mib
    ]
    if not candidates:
        raise RuntimeError(
            f"no GPU with free_mib >= {required_free_mib}; "
            f"excluded={sorted(excluded)}"
        )
    return min(candidates, key=lambda g: (g.utilization, g.used_mib, g.index))

def format_gpu_table(gpus: Sequence[GpuInfo]) -> str:
    lines = ["idx  name                  used/total MiB   util"]
    for g in gpus:
        lines.append(
            f"{g.index:>3}  {g.name:<20} "
            f"{g.used_mib:>6}/{g.total_mib:<6}  {g.utilization:>3}%"
        )
    return "\n".join(lines)

def _running_compute_processes(handle):
    fn = getattr(
        pynvml,
        "nvmlDeviceGetComputeRunningProcesses_v3",
        None,
    )
    if fn is None:
        fn = pynvml.nvmlDeviceGetComputeRunningProcesses
    try:
        return fn(handle) or []
    except pynvml.NVMLError:
        return []

def _process_mib(proc) -> int:
    used = getattr(proc, "usedGpuMemory", None)
    if used is None or used >= 2**60:
        return 0
    return int(used // _MIB)

def process_group_memory_mib(pgid: int) -> dict[int, int]:
    _ensure_nvml()
    result: dict[int, int] = {}

    for index in range(pynvml.nvmlDeviceGetCount()):
        handle = _handle(index)
        for proc in _running_compute_processes(handle):
            pid = int(getattr(proc, "pid", 0) or 0)
            if pid <= 0:
                continue

            try:
                if os.getpgid(pid) != pgid:
                    continue
            except (ProcessLookupError, PermissionError):
                continue

            mib = _process_mib(proc)
            if mib > 0:
                result[index] = result.get(index, 0) + mib
    return result

def gpus_by_pgid(pgid: int) -> list[int]:
    return sorted(process_group_memory_mib(pgid))

def build_attribution(
    gpu_index: int,
    baseline_mib: int,
    loaded_mib: int,
    peak_mib: int,
    our_proc_mib: int,
) -> MemoryAttribution:
    return MemoryAttribution(
        gpu_index=gpu_index,
        baseline_mib=baseline_mib,
        loaded_mib=loaded_mib,
        peak_mib=peak_mib,
        our_proc_mib=our_proc_mib,
        attributed_load_mib=loaded_mib - baseline_mib,
        attributed_peak_mib=peak_mib - baseline_mib,
    )

class PeakMemorySampler:
    def __init__(self, index: int, interval_s: float = 0.5) -> None:
        if interval_s <= 0:
            raise ValueError("interval_s must be > 0")
        self.index = index
        self.interval_s = interval_s
        self.samples: list[int] = []
        self._task: asyncio.Task[None] | None = None

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval_s)
            self.samples.append(gpu_used_mib(self.index))

    async def __aenter__(self) -> "PeakMemorySampler":
        self.samples.append(gpu_used_mib(self.index))
        self._task = asyncio.create_task(self._run())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        return None

    @property
    def peak_mib(self) -> int:
        return max(self.samples, default=0)

if __name__ == "__main__":
    gpus = list_gpus()
    print(format_gpu_table(gpus))

    chosen = pick_gpu(required_free_mib=20_000)
    print(
        f"\npick: gpu={chosen.index} {chosen.name} "
        f"free={chosen.free_mib} MiB util={chosen.utilization}%"
    )

    current_pgid = os.getpgid(0)
    print("current pgid:", current_pgid)
    print("current pgid memory:", process_group_memory_mib(current_pgid))