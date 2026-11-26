"""Cooperative flock-backed GPU lease registry with PID liveness reaping."""

from __future__ import annotations

import fcntl
import json
import os
import pwd
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


DEFAULT_LEASE_DIR = Path.home() / ".cache" / "lab-gpu-steward" / "leases"


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _sanitize_uuid(gpu_uuid: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in gpu_uuid)


class LeaseStore:
    """File-locked cooperative GPU lease store (multi-agent safe on one host)."""

    def __init__(self, lease_dir: Path | None = None) -> None:
        self.lease_dir = Path(lease_dir) if lease_dir is not None else DEFAULT_LEASE_DIR
        self.lease_dir.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.lease_dir / ".registry.lock"

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.lease_dir.mkdir(parents=True, exist_ok=True)
        with self._lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _lease_path(self, gpu_uuid: str) -> Path:
        return self.lease_dir / f"{_sanitize_uuid(gpu_uuid)}.json"

    def _is_expired_or_dead(self, record: dict, now: float) -> tuple[bool, str | None]:
        expires_at = record.get("expires_at_epoch")
        if isinstance(expires_at, (int, float)) and now >= expires_at:
            return True, "expired"
        pid = record.get("pid")
        if isinstance(pid, int) and not _pid_is_alive(pid):
            return True, "pid_dead"
        return False, None

    def list_leases(self, reap: bool = True) -> dict:
        now = time.time()
        active: list[dict] = []
        reaped: list[dict] = []
        with self._locked():
            for path in sorted(self.lease_dir.glob("*.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    if reap:
                        path.unlink(missing_ok=True)
                    continue
                stale, reason = self._is_expired_or_dead(record, now)
                if stale:
                    if reap:
                        path.unlink(missing_ok=True)
                    reaped.append({"gpu_uuid": record.get("gpu_uuid"), "reason": reason, "owner": record.get("owner")})
                else:
                    active.append(record)
        return {"active": active, "reaped": reaped, "lease_dir": str(self.lease_dir)}

    def acquire(
        self,
        gpu_uuid: str,
        mode: str = "timing",
        owner: str | None = None,
        pid: int | None = None,
        ttl_seconds: int = 3600,
        note: str = "",
        shared: bool = False,
    ) -> dict:
        now = time.time()
        owner_name = owner or os.environ.get("USER") or pwd.getpwuid(os.getuid()).pw_name
        holder_pid = pid if pid is not None else os.getpid()
        path = self._lease_path(gpu_uuid)

        with self._locked():
            if path.exists():
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    existing = None
                if existing is not None:
                    stale, _ = self._is_expired_or_dead(existing, now)
                    if not stale:
                        same_holder = existing.get("pid") == holder_pid and existing.get("owner") == owner_name
                        both_shared = bool(existing.get("shared")) and shared
                        if not same_holder and not both_shared:
                            return {
                                "acquired": False,
                                "conflict": existing,
                                "gpu_uuid": gpu_uuid,
                            }

            record = {
                "gpu_uuid": gpu_uuid,
                "mode": mode,
                "shared": shared,
                "owner": owner_name,
                "pid": holder_pid,
                "note": note,
                "acquired_at_utc": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
                "expires_at_epoch": now + max(1, int(ttl_seconds)),
                "expires_at_utc": datetime.fromtimestamp(now + max(1, int(ttl_seconds)), tz=timezone.utc).isoformat(),
            }
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            tmp_path.replace(path)
            return {"acquired": True, "lease": record}

    def release(self, gpu_uuid: str, pid: int | None = None, force: bool = False) -> dict:
        path = self._lease_path(gpu_uuid)
        with self._locked():
            if not path.exists():
                return {"released": False, "reason": "not_found", "gpu_uuid": gpu_uuid}
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                path.unlink(missing_ok=True)
                return {"released": True, "reason": "corrupt_removed", "gpu_uuid": gpu_uuid}
            if not force and pid is not None and existing.get("pid") != pid:
                return {
                    "released": False,
                    "reason": "pid_mismatch",
                    "gpu_uuid": gpu_uuid,
                    "holder_pid": existing.get("pid"),
                }
            path.unlink(missing_ok=True)
            return {"released": True, "gpu_uuid": gpu_uuid, "previous": existing}
