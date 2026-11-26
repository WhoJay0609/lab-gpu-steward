"""NVIDIA GPU inventory and process inspection via nvidia-smi and /proc."""

from __future__ import annotations

import os
import pwd
import socket
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence


Runner = Callable[[Sequence[str]], tuple[int, str, str]]


@dataclass(frozen=True)
class ComputeProcess:
    gpu_uuid: str
    pid: int
    process_name: str
    used_memory_mib: int
    username: str | None = None
    cmdline: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GpuDevice:
    index: int
    uuid: str
    name: str
    memory_used_mib: int
    memory_free_mib: int
    memory_total_mib: int
    utilization_gpu_pct: int | None
    processes: tuple[ComputeProcess, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["processes"] = [p.to_dict() for p in self.processes]
        return d


def default_runner(cmd: Sequence[str]) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"command timed out: {' '.join(cmd)}"


def _parse_int(value: str) -> int | None:
    cleaned = value.strip()
    if not cleaned or cleaned.startswith("["):
        return None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


def resolve_pid_info(pid: int, proc_root: Path = Path("/proc")) -> tuple[str | None, str | None]:
    """Best-effort resolve username and cmdline for a PID on Linux."""
    username: str | None = None
    cmdline: str | None = None
    pid_dir = proc_root / str(pid)
    try:
        status_text = (pid_dir / "status").read_text(encoding="utf-8", errors="ignore")
        for line in status_text.splitlines():
            if line.startswith("Uid:"):
                parts = line.split()
                if len(parts) >= 2:
                    uid = int(parts[1])
                    try:
                        username = pwd.getpwuid(uid).pw_name
                    except KeyError:
                        username = str(uid)
                break
    except (OSError, ValueError):
        pass

    try:
        raw = (pid_dir / "cmdline").read_bytes()
        if raw:
            cmdline = " ".join(
                chunk.decode("utf-8", errors="replace")
                for chunk in raw.split(b"\x00")
                if chunk
            )
    except OSError:
        pass

    return username, cmdline


def parse_gpu_csv(text: str) -> list[dict]:
    rows: list[dict] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx = _parse_int(parts[0])
        mem_used = _parse_int(parts[3])
        mem_free = _parse_int(parts[4])
        mem_total = _parse_int(parts[5])
        if idx is None or mem_used is None or mem_free is None or mem_total is None:
            continue
        rows.append(
            {
                "index": idx,
                "uuid": parts[1],
                "name": parts[2],
                "memory_used_mib": mem_used,
                "memory_free_mib": mem_free,
                "memory_total_mib": mem_total,
                "utilization_gpu_pct": _parse_int(parts[6]),
            }
        )
    return rows


def parse_compute_apps_csv(
    text: str,
    pid_resolver: Callable[[int], tuple[str | None, str | None]] | None = resolve_pid_info,
) -> list[ComputeProcess]:
    procs: list[ComputeProcess] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("no running"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpu_uuid = parts[0]
        pid = _parse_int(parts[1])
        used_mem = _parse_int(parts[-1])
        proc_name = ",".join(parts[2:-1]).strip()
        if not gpu_uuid or pid is None:
            continue
        username, cmdline = pid_resolver(pid) if pid_resolver is not None else (None, None)
        procs.append(
            ComputeProcess(
                gpu_uuid=gpu_uuid,
                pid=pid,
                process_name=proc_name,
                used_memory_mib=used_mem if used_mem is not None else 0,
                username=username,
                cmdline=cmdline,
            )
        )
    return procs


def query_gpus(
    runner: Runner = default_runner,
    pid_resolver: Callable[[int], tuple[str | None, str | None]] | None = resolve_pid_info,
) -> dict:
    """Query live GPU inventory and per-GPU compute processes."""
    rc, out, err = runner(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0:
        return {
            "ok": False,
            "error": err.strip() or f"nvidia-smi exited with code {rc}",
            "hostname": socket.gethostname(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpus": [],
        }

    gpu_rows = parse_gpu_csv(out)

    app_rc, app_out, app_err = runner(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    process_query_ok = app_rc == 0
    apps_by_uuid: dict[str, list[ComputeProcess]] = {}
    if process_query_ok and app_out.strip():
        for proc in parse_compute_apps_csv(app_out, pid_resolver=pid_resolver):
            apps_by_uuid.setdefault(proc.gpu_uuid, []).append(proc)

    devices: list[GpuDevice] = []
    for row in sorted(gpu_rows, key=lambda r: r["index"]):
        devices.append(
            GpuDevice(
                index=row["index"],
                uuid=row["uuid"],
                name=row["name"],
                memory_used_mib=row["memory_used_mib"],
                memory_free_mib=row["memory_free_mib"],
                memory_total_mib=row["memory_total_mib"],
                utilization_gpu_pct=row["utilization_gpu_pct"],
                processes=tuple(apps_by_uuid.get(row["uuid"], [])),
            )
        )

    return {
        "ok": True,
        "process_query_ok": process_query_ok,
        "process_query_error": None if process_query_ok else (app_err.strip() or f"compute-apps query exited {app_rc}"),
        "hostname": socket.gethostname(),
        "current_user": os.environ.get("USER") or pwd.getpwuid(os.getuid()).pw_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpus": [d.to_dict() for d in devices],
    }
