"""Cooperative flock-backed GPU lease registry with multi-holder shared support and PID reaping."""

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
LEASE_FILE_PREFIX = "lease_"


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
        return self.lease_dir / f"{LEASE_FILE_PREFIX}{_sanitize_uuid(gpu_uuid)}.json"

    def _is_expired_or_dead(self, holder: dict, now: float) -> tuple[bool, str | None]:
        expires_at = holder.get("expires_at_epoch")
        if isinstance(expires_at, (int, float)) and now >= expires_at:
            return True, "expired"
        pid = holder.get("pid")
        if isinstance(pid, int) and not _pid_is_alive(pid):
            return True, "pid_dead"
        return False, None

    def _load_holders(self, path: Path) -> list[dict] | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if isinstance(data.get("holders"), list):
            return [h for h in data["holders"] if isinstance(h, dict)]
        # Backward-compat with single-record lease files
        if "gpu_uuid" in data and "pid" in data:
            return [data]
        return None

    def _save_holders(self, path: Path, gpu_uuid: str, holders: list[dict]) -> None:
        if not holders:
            path.unlink(missing_ok=True)
            return
        payload = {"schema_version": 2, "gpu_uuid": gpu_uuid, "holders": holders}
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(path)

    def list_leases(self, reap: bool = True) -> dict:
        now = time.time()
        active: list[dict] = []
        reaped: list[dict] = []
        if not self.lease_dir.exists():
            return {"active": active, "reaped": reaped, "lease_dir": str(self.lease_dir)}
        with self._locked():
            for path in sorted(self.lease_dir.glob(f"{LEASE_FILE_PREFIX}*.json")):
                holders = self._load_holders(path)
                if holders is None:
                    continue
                live_holders: list[dict] = []
                gpu_uuid = ""
                changed = False
                for h in holders:
                    gpu_uuid = gpu_uuid or str(h.get("gpu_uuid") or "")
                    stale, reason = self._is_expired_or_dead(h, now)
                    if stale:
                        changed = True
                        reaped.append({"gpu_uuid": h.get("gpu_uuid"), "reason": reason, "owner": h.get("owner"), "pid": h.get("pid")})
                    else:
                        live_holders.append(h)
                        active.append(h)
                if reap and changed:
                    self._save_holders(path, gpu_uuid, live_holders)
        return {"active": active, "reaped": reaped, "lease_dir": str(self.lease_dir)}

    def active_by_gpu(self, reap: bool = True) -> dict[str, list[dict]]:
        by_gpu: dict[str, list[dict]] = {}
        for item in self.list_leases(reap=reap)["active"]:
            by_gpu.setdefault(item["gpu_uuid"], []).append(item)
        return by_gpu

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
            existing_holders = self._load_holders(path) or [] if path.exists() else []
            live_holders: list[dict] = []
            for h in existing_holders:
                stale, _ = self._is_expired_or_dead(h, now)
                if not stale:
                    live_holders.append(h)

            other_holders = [
                h for h in live_holders if not (h.get("pid") == holder_pid and h.get("owner") == owner_name)
            ]
            for other in other_holders:
                both_shared = bool(other.get("shared")) and shared
                if not both_shared:
                    return {
                        "acquired": False,
                        "conflict": other,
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
            updated_holders = [*other_holders, record]
            self._save_holders(path, gpu_uuid, updated_holders)
            return {"acquired": True, "lease": record, "active_holder_count": len(updated_holders)}

    def release(self, gpu_uuid: str, pid: int | None = None, force: bool = False) -> dict:
        path = self._lease_path(gpu_uuid)
        with self._locked():
            if not path.exists():
                return {"released": False, "reason": "not_found", "gpu_uuid": gpu_uuid}
            holders = self._load_holders(path)
            if holders is None:
                return {"released": False, "reason": "unrecognized_file", "gpu_uuid": gpu_uuid}
            if force or pid is None:
                path.unlink(missing_ok=True)
                return {"released": True, "gpu_uuid": gpu_uuid, "previous": holders[0] if len(holders) == 1 else holders}

            kept = [h for h in holders if h.get("pid") != pid]
            removed = [h for h in holders if h.get("pid") == pid]
            if not removed:
                return {
                    "released": False,
                    "reason": "pid_mismatch",
                    "gpu_uuid": gpu_uuid,
                    "holder_pids": [h.get("pid") for h in holders],
                }
            self._save_holders(path, gpu_uuid, kept)
            return {
                "released": True,
                "gpu_uuid": gpu_uuid,
                "previous": removed[0] if len(removed) == 1 else removed,
                "remaining_holders": len(kept),
            }
