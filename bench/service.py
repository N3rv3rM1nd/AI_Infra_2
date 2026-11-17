from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class ServiceStartError(RuntimeError):
    def __init__(self, message: str, log_tail: str = "") -> None:
        super().__init__(message)
        self.log_tail = log_tail

    def __str__(self) -> str:
        base = super().__str__()
        if not self.log_tail:
            return base
        return f"{base}\n--- vllm log tail ---\n{self.log_tail}"

@dataclass(frozen=True) # 可变类型的默认值必须用default_factory field函数提供参数接口
class ServiceConfig:
    model: str
    host: str = "127.0.0.1"
    port: int = 8000
    gpu_memory_utilization: float = 0.85
    max_model_len: int | None = None
    dtype: str = "bfloat16"
    served_model_name: str | None = None
    trust_remote_code: bool = False
    extra_args: tuple[str, ...] = ()
    cuda_visible_devices: str | None = None
    log_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "logs" / "vllm.log"
    )
    cwd: Path = field(default_factory=lambda: PROJECT_ROOT)
    ready_timeout_s: float = 300.0
    poll_interval_s: float = 3.0
    stop_timeout_s: float = 20.0
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (0 < self.port < 65536):
            raise ValueError(f"invalid port: {self.port}")
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                "gpu_memory_utilization must be in (0, 1], "
                f"got {self.gpu_memory_utilization}"
            )
        if self.ready_timeout_s <= 0:
            raise ValueError("ready_timeout_s must be > 0")
        if self.poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be > 0")
        if self.stop_timeout_s <= 0:
            raise ValueError("stop_timeout_s must be > 0")

class VLLMService:
    def __init__(self, config: ServiceConfig) -> None:
        self.config = config
        self.model_info: dict[str, Any] | None = None

        self._proc: subprocess.Popen | None = None
        self._pgid: int | None = None
        self._log_file: Any | None = None
        self._log_path: Path | None = None

    @property # 暴露成类属性和前面_私有属性配合使用
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def pgid(self) -> int | None:
        return self._pgid

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def log_path(self) -> Path:
        return self._log_path or self._resolve_log_path()

    def __repr__(self) -> str:
        return (
            f"VLLMService(model={self.config.model!r}, "
            f"host={self.config.host!r}, port={self.config.port}, "
            f"pid={self.pid})"
        )

    @staticmethod
    def _vllm_executable() -> str:
        candidate = Path(sys.executable).with_name("vllm")
        if candidate.is_file():
            return str(candidate)

        found = shutil.which("vllm")
        if found:
            return found
        
        raise RuntimeError(
            "vllm executable not found. "
            "Run inside AI_infra_2/.venv or install vllm."
        )    

    def build_command(self) -> list[str]:
        cfg = self.config
        cmd = [
            self._vllm_executable(),
            "serve",
            cfg.model,
            "--host",
            cfg.host,
            "--port",
            str(cfg.port),
            "--gpu-memory-utilization",
            str(cfg.gpu_memory_utilization),
            "--dtype",
            cfg.dtype,
        ]

        if cfg.max_model_len is not None:
            cmd += ["--max-model-len", str(cfg.max_model_len)]
        if cfg.served_model_name is not None:
            cmd += ["--served-model-name", cfg.served_model_name]
        if cfg.trust_remote_code:
            cmd.append("--trust-remote-code")

        cmd.extend(cfg.extra_args)
        return cmd

    def _resolve_log_path(self) -> Path:
        path = self.config.log_path.expanduser() # "~"
        if not path.is_absolute():
            path = self.config.cwd / path
        return path.resolve()

    def tail_log(self, lines: int = 40) -> str:
        path = self.log_path
        if not path.exists():
            return ""

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

        return "\n".join(text.splitlines()[-lines:])

    def start(self) -> None:
        if self.running:
            raise RuntimeError("vllm service is already running")

        self.config.cwd.mkdir(parents=True, exist_ok=True)
        self._log_path = self._resolve_log_path()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self._log_path.open("w", encoding="utf-8")

        env = os.environ.copy()
        env.update(self.config.env)
        if self.config.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.config.cuda_visible_devices

        cmd = self.build_command()

        # 为什么不设start_new_sesssion = true
        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.config.cwd),
            "env": env,
            "stdout": self._log_file,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True

        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
            if os.name == "posix":
                self._pgid = os.getpgid(self._proc.pid)
        except BaseException:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None
            raise

    def _match_model(self, models: list[dict[str, Any]]) -> dict[str, Any] | None:
        target = self.config.served_model_name or self.config.model
        for item in models:
            if item.get("id") == target:
                return item

        if len(models) == 1:
            return models[0]
        return None

    async def wait_ready(self) -> dict[str, Any]:
        if self._proc is None:
            raise RuntimeError("start() must be called before wait_ready()")

        base = f"http://{self.config.host}:{self.config.port}"
        deadline = time.monotonic() + self.config.ready_timeout_s
        last_error: str | None = None

        async with httpx.AsyncClient(timeout=5.0) as client:
            while time.monotonic() < deadline:
                returncode = self._proc.poll()
                if returncode is not None:
                    raise ServiceStartError(
                        f"vllm exited with code {returncode}",
                        self.tail_log(),
                    )
                try: 
                    response = await client.get(f"{base}/v1/models")
                    if response.status_code == 200:
                        payload = response.json()
                        models = payload.get("data") or []
                        if isinstance(models, list):
                            match = self._match_model(models)
                            if match is not None:
                                self.model_info = match
                                return match
                            last_error = (
                                "/v1/models returned no matching model: "
                                f"{models!r}"
                            )
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(self.config.poll_interval_s)
        raise ServiceStartError(
            "service not ready within "
            f"{self.config.ready_timeout_s:.0f}s; last error: {last_error}",
            self.tail_log(),
        )

    def stop(self) -> None:
        proc = self._proc
        pgid = self._pgid

        if proc is not None and proc.poll() is None:
            try:
                if os.name == "posix" and pgid is not None:
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=self.config.stop_timeout_s)
                except subprocess.TimeoutExpired:
                    if os.name == "posix" and pgid is not None:
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait()
            except ProcessLookupError:
                pass
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None

        self._proc = None
        self._pgid = None
        self.model_info = None

    async def __aenter__(self) -> "VLLMService":
        self.start()
        try:
            await self.wait_ready()
        except BaseException:
            self.stop()
            raise
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.stop()
        return None