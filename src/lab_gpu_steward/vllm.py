"""vLLM memory-utilization ladder planner and OOM-aware launcher."""

from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from typing import Callable, Sequence


DEFAULT_LADDER = (0.98, 0.97, 0.96, 0.95)

OOM_PATTERNS = (
    "cuda out of memory",
    "outofmemoryerror",
    "no available memory for the cache blocks",
    "free memory on device",
    "is less than desired gpu memory utilization",
    "gpu blocks: 0",
    "not enough memory for kv cache",
)


def parse_ladder(raw: str | Sequence[float]) -> list[float]:
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
        values = [float(x) for x in items]
    else:
        values = [float(x) for x in raw]
    if not values:
        raise ValueError("vLLM utilization ladder cannot be empty")
    for v in values:
        if not (0.05 <= v <= 1.0):
            raise ValueError(f"Utilization value out of range (0.05..1.0): {v}")
    return values


def format_vllm_command(base_cmd: Sequence[str], util: float) -> list[str]:
    util_str = f"{util:.2f}".rstrip("0").rstrip(".") if util != int(util) else f"{util:.1f}"
    if any("{util}" in token for token in base_cmd):
        return [token.replace("{util}", util_str) for token in base_cmd]
    cmd = list(base_cmd)
    if "--gpu-memory-utilization" not in cmd:
        cmd.extend(["--gpu-memory-utilization", util_str])
    return cmd


def is_oom_output(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in OOM_PATTERNS)


def build_ladder_plan(
    *,
    gpu_uuid: str,
    base_cmd: Sequence[str],
    ladder: Sequence[float] = DEFAULT_LADDER,
    gpu_free_mib: int | None = None,
    gpu_total_mib: int | None = None,
) -> dict:
    """Build a deterministic step-down plan without launching any process."""
    steps: list[dict] = []
    for rung_index, util in enumerate(ladder, start=1):
        cmd = format_vllm_command(base_cmd, util)
        feasible_estimate: bool | None = None
        if gpu_free_mib is not None and gpu_total_mib:
            feasible_estimate = (gpu_free_mib / gpu_total_mib) >= (util - 0.02)
        steps.append(
            {
                "rung": rung_index,
                "gpu_memory_utilization": util,
                "env": {"CUDA_VISIBLE_DEVICES": gpu_uuid},
                "command": cmd,
                "estimated_free_ratio_fits": feasible_estimate,
            }
        )
    return {
        "gpu_uuid": gpu_uuid,
        "ladder": list(ladder),
        "fallback_policy": "wait_recommended_never_force_kill",
        "steps": steps,
    }


def _default_health_check(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def launch_with_ladder(
    *,
    gpu_uuid: str,
    base_cmd: Sequence[str],
    ladder: Sequence[float] = DEFAULT_LADDER,
    health_url: str | None = None,
    startup_timeout: float = 120.0,
    poll_interval: float = 1.0,
    dry_run: bool = True,
    gpu_free_mib: int | None = None,
    gpu_total_mib: int | None = None,
    popen_fn: Callable = subprocess.Popen,
    health_check_fn: Callable[[str], bool] = _default_health_check,
) -> dict:
    """Attempt launching a vLLM server down the memory-utilization ladder."""
    plan = build_ladder_plan(
        gpu_uuid=gpu_uuid,
        base_cmd=base_cmd,
        ladder=ladder,
        gpu_free_mib=gpu_free_mib,
        gpu_total_mib=gpu_total_mib,
    )
    if dry_run:
        return {"status": "dry_run", "ok": True, "plan": plan}

    attempts: list[dict] = []
    for step in plan["steps"]:
        util = step["gpu_memory_utilization"]
        cmd = step["command"]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid

        proc = popen_fn(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )

        deadline = time.monotonic() + startup_timeout
        if health_url:
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                if health_check_fn(health_url):
                    ready = True
                    break
                time.sleep(poll_interval)
            if ready:
                attempts.append({"util": util, "result": "ready", "pid": proc.pid})
                return {
                    "status": "started",
                    "ok": True,
                    "gpu_uuid": gpu_uuid,
                    "selected_util": util,
                    "pid": proc.pid,
                    "command": cmd,
                    "attempts": attempts,
                }
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
                try:
                    out, _ = proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    out, _ = proc.communicate()
                attempts.append({"util": util, "result": "startup_timeout", "tail": (out or "")[-400:]})
                continue
            out, _ = proc.communicate()
        else:
            out, _ = proc.communicate(timeout=startup_timeout)

        rc = proc.returncode
        tail = (out or "")[-500:]
        if rc == 0:
            attempts.append({"util": util, "result": "exited_ok", "returncode": rc})
            return {
                "status": "completed",
                "ok": True,
                "gpu_uuid": gpu_uuid,
                "selected_util": util,
                "command": cmd,
                "attempts": attempts,
            }

        if is_oom_output(out or ""):
            attempts.append({"util": util, "result": "oom_step_down", "returncode": rc, "tail": tail})
            continue

        attempts.append({"util": util, "result": "non_oom_failure", "returncode": rc, "tail": tail})
        return {
            "status": "failed_non_oom",
            "ok": False,
            "gpu_uuid": gpu_uuid,
            "failed_util": util,
            "attempts": attempts,
        }

    return {
        "status": "wait_recommended",
        "ok": False,
        "gpu_uuid": gpu_uuid,
        "message": (
            f"All utilization rungs ({', '.join(str(x) for x in ladder)}) exhausted; "
            "wait for VRAM to free up instead of forcing launch."
        ),
        "attempts": attempts,
    }
