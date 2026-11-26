"""Policy-aware GPU selection (timing vs accuracy) and timing attestation builder."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable


def _matches_any_substring(text: str | None, patterns: Iterable[str]) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return any(p.lower() in lowered for p in patterns if p)


def _normalize_leases_for_gpu(active_leases: dict | None, uuid: str) -> list[dict]:
    if not active_leases:
        return []
    val = active_leases.get(uuid)
    if val is None:
        return []
    if isinstance(val, list):
        return [x for x in val if isinstance(x, dict)]
    if isinstance(val, dict):
        return [val]
    return []


def evaluate_gpu_for_timing(
    gpu: dict,
    *,
    allow_small_mib: int = 650,
    max_sm_util: int = 5,
    max_idle_mib: int = 1024,
    excluded_uuids: set[str] | None = None,
    active_leases: dict | None = None,
    protected_process_patterns: tuple[str, ...] = (),
    allow_shared: bool = True,
    process_query_ok: bool = True,
) -> dict:
    """Assess whether a single GPU is clean enough for wall-clock timing runs."""
    uuid = gpu["uuid"]
    reasons: list[str] = []
    warnings: list[str] = []

    if excluded_uuids and uuid in excluded_uuids:
        reasons.append("excluded_by_policy")

    if not process_query_ok:
        reasons.append("process_telemetry_unavailable")

    for lease in _normalize_leases_for_gpu(active_leases, uuid):
        reasons.append(f"leased_by:{lease.get('owner')}(pid={lease.get('pid')},mode={lease.get('mode')})")

    sm_util = gpu.get("utilization_gpu_pct")
    if sm_util is None:
        reasons.append("sm_util_unavailable")
    elif sm_util > max_sm_util:
        reasons.append(f"sm_util_above_threshold:{sm_util}%>{max_sm_util}%")

    processes = gpu.get("processes") or []
    small_residents: list[dict] = []
    accounted_mib = 0
    for proc in processes:
        mem = int(proc.get("used_memory_mib") or 0)
        accounted_mib += mem
        name = proc.get("process_name") or ""
        cmdline = proc.get("cmdline") or ""
        if protected_process_patterns and (
            _matches_any_substring(name, protected_process_patterns)
            or _matches_any_substring(cmdline, protected_process_patterns)
        ):
            reasons.append(f"protected_resident_process:{name}(pid={proc.get('pid')})")
            continue
        if mem > allow_small_mib:
            reasons.append(f"active_process:{name}(pid={proc.get('pid')},{mem}MiB>{allow_small_mib}MiB)")
        else:
            small_residents.append(
                {
                    "pid": proc.get("pid"),
                    "username": proc.get("username"),
                    "process_name": name,
                    "used_memory_mib": mem,
                }
            )

    if small_residents and not allow_shared:
        reasons.append("small_resident_present_and_sharing_disabled")

    used_mib = int(gpu.get("memory_used_mib") or 0)
    unexplained_mib = max(0, used_mib - accounted_mib)
    if unexplained_mib > max_idle_mib:
        reasons.append(
            f"unattributed_vram_in_use:{unexplained_mib}MiB>{max_idle_mib}MiB"
        )

    if small_residents and not reasons:
        warnings.append("allowlisted_small_resident_present_record_sm_share")

    return {
        "gpu_index": gpu["index"],
        "gpu_uuid": uuid,
        "gpu_name": gpu["name"],
        "eligible": len(reasons) == 0,
        "clean": len(reasons) == 0,
        "shared_gpu": len(processes) > 0,
        "memory_used_mib": used_mib,
        "memory_free_mib": gpu["memory_free_mib"],
        "utilization_gpu_pct": sm_util,
        "small_residents": small_residents,
        "reasons": reasons,
        "warnings": warnings,
    }


def evaluate_gpu_for_accuracy(
    gpu: dict,
    *,
    min_free_mib: int = 16000,
    excluded_uuids: set[str] | None = None,
    active_leases: dict | None = None,
    protected_process_patterns: tuple[str, ...] = (),
    allow_shared: bool = True,
) -> dict:
    """Assess whether a GPU can host an accuracy/evaluation or training run."""
    uuid = gpu["uuid"]
    reasons: list[str] = []
    warnings: list[str] = []

    if excluded_uuids and uuid in excluded_uuids:
        reasons.append("excluded_by_policy")

    gpu_leases = _normalize_leases_for_gpu(active_leases, uuid)
    for lease in gpu_leases:
        if not lease.get("shared"):
            reasons.append(f"exclusively_leased_by:{lease.get('owner')}(pid={lease.get('pid')})")

    free_mib = int(gpu.get("memory_free_mib") or 0)
    if free_mib < min_free_mib:
        reasons.append(f"insufficient_free_vram:{free_mib}MiB<{min_free_mib}MiB")

    processes = gpu.get("processes") or []
    for proc in processes:
        name = proc.get("process_name") or ""
        cmdline = proc.get("cmdline") or ""
        if protected_process_patterns and (
            _matches_any_substring(name, protected_process_patterns)
            or _matches_any_substring(cmdline, protected_process_patterns)
        ):
            reasons.append(f"protected_resident_process:{name}(pid={proc.get('pid')})")

    is_shared = len(processes) > 0 or len(gpu_leases) > 0
    if is_shared and not allow_shared:
        reasons.append("gpu_has_running_processes_or_leases_and_sharing_disabled")
    elif is_shared and not reasons:
        warnings.append("shared_gpu_true")

    return {
        "gpu_index": gpu["index"],
        "gpu_uuid": uuid,
        "gpu_name": gpu["name"],
        "eligible": len(reasons) == 0,
        "shared_gpu": is_shared,
        "memory_used_mib": gpu["memory_used_mib"],
        "memory_free_mib": free_mib,
        "utilization_gpu_pct": gpu.get("utilization_gpu_pct"),
        "process_count": len(processes),
        "reasons": reasons,
        "warnings": warnings,
    }


def select_gpu(
    snapshot: dict,
    *,
    mode: str = "timing",
    min_free_mib: int = 16000,
    allow_small_mib: int = 650,
    max_sm_util: int = 5,
    max_idle_mib: int = 1024,
    excluded_uuids: set[str] | None = None,
    active_leases: dict | None = None,
    protected_process_patterns: tuple[str, ...] = (),
    allow_shared: bool = True,
    target_uuid: str | None = None,
) -> dict:
    """Select the best GPU UUID under timing or accuracy mode (optionally constrained to target_uuid)."""
    if not snapshot.get("ok"):
        return {
            "selected": None,
            "mode": mode,
            "ok": False,
            "error": snapshot.get("error", "gpu snapshot unavailable"),
            "candidates": [],
        }

    process_query_ok = bool(snapshot.get("process_query_ok", True))
    gpus = snapshot.get("gpus", [])
    if target_uuid is not None:
        gpus = [g for g in gpus if g["uuid"] == target_uuid]

    candidates: list[dict] = []
    for gpu in gpus:
        if mode == "timing":
            ev = evaluate_gpu_for_timing(
                gpu,
                allow_small_mib=allow_small_mib,
                max_sm_util=max_sm_util,
                max_idle_mib=max_idle_mib,
                excluded_uuids=excluded_uuids,
                active_leases=active_leases,
                protected_process_patterns=protected_process_patterns,
                allow_shared=allow_shared,
                process_query_ok=process_query_ok,
            )
            if ev["eligible"] and ev["memory_free_mib"] < min_free_mib:
                ev["eligible"] = False
                ev["clean"] = False
                ev["reasons"].append(f"insufficient_free_vram:{ev['memory_free_mib']}MiB<{min_free_mib}MiB")
        elif mode == "accuracy":
            ev = evaluate_gpu_for_accuracy(
                gpu,
                min_free_mib=min_free_mib,
                excluded_uuids=excluded_uuids,
                active_leases=active_leases,
                protected_process_patterns=protected_process_patterns,
                allow_shared=allow_shared,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode!r} (expected 'timing' or 'accuracy')")
        candidates.append(ev)

    eligible = [c for c in candidates if c["eligible"]]
    eligible.sort(
        key=lambda c: (
            1 if c["shared_gpu"] else 0,
            c["utilization_gpu_pct"] if c["utilization_gpu_pct"] is not None else 999,
            -c["memory_free_mib"],
            c["gpu_index"],
        )
    )

    chosen = eligible[0] if eligible else None
    return {
        "ok": chosen is not None,
        "mode": mode,
        "selected": chosen,
        "cuda_visible_devices": chosen["gpu_uuid"] if chosen else None,
        "candidates": candidates,
        "timestamp_utc": snapshot.get("timestamp_utc") or datetime.now(timezone.utc).isoformat(),
    }


def build_attestation(
    *,
    gpu_uuid: str,
    mode: str,
    pre_snapshot: dict,
    post_snapshot: dict | None = None,
    allow_small_mib: int = 650,
    max_sm_util: int = 5,
    max_idle_mib: int = 1024,
    command: list[str] | None = None,
    exit_code: int | None = None,
    elapsed_seconds: float | None = None,
    disk_pre: dict | None = None,
    disk_post: dict | None = None,
    own_pids: set[int] | None = None,
) -> dict:
    """Create a machine-verifiable timing/environment attestation record."""
    pre_gpu = next((g for g in pre_snapshot.get("gpus", []) if g["uuid"] == gpu_uuid), None)
    post_gpu = (
        next((g for g in post_snapshot.get("gpus", []) if g["uuid"] == gpu_uuid), None)
        if post_snapshot is not None
        else None
    )

    pre_proc_ok = bool(pre_snapshot.get("process_query_ok", True))
    post_proc_ok = bool(post_snapshot.get("process_query_ok", True)) if post_snapshot is not None else True

    reasons: list[str] = []
    if pre_gpu is None:
        reasons.append(f"gpu_not_found_pre:{gpu_uuid}")
        pre_eval = None
    else:
        pre_eval = evaluate_gpu_for_timing(
            pre_gpu,
            allow_small_mib=allow_small_mib,
            max_sm_util=max_sm_util,
            max_idle_mib=max_idle_mib,
            process_query_ok=pre_proc_ok,
        )
        if mode == "timing" and not pre_eval["clean"]:
            reasons.extend([f"pre:{r}" for r in pre_eval["reasons"]])

    post_eval = None
    if post_snapshot is not None:
        if post_gpu is None:
            reasons.append(f"gpu_not_found_post:{gpu_uuid}")
        else:
            filtered_gpu = dict(post_gpu)
            if own_pids:
                filtered_gpu["processes"] = [
                    p for p in post_gpu.get("processes", []) if p.get("pid") not in own_pids
                ]
            post_eval = evaluate_gpu_for_timing(
                filtered_gpu,
                allow_small_mib=allow_small_mib,
                max_sm_util=max_sm_util,
                max_idle_mib=max_idle_mib,
                process_query_ok=post_proc_ok,
            )
            if mode == "timing" and not post_eval["clean"]:
                reasons.extend([f"post:{r}" for r in post_eval["reasons"]])

    clean = len(reasons) == 0 and pre_gpu is not None
    shared_gpu = bool(
        (pre_eval and pre_eval.get("shared_gpu"))
        or (post_eval and post_eval.get("shared_gpu"))
    )
    valid_for_timing = (mode == "timing") and clean

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": pre_snapshot.get("hostname"),
        "mode": mode,
        "gpu_uuid": gpu_uuid,
        "clean": clean,
        "valid_for_timing_claims": valid_for_timing,
        "interference_detected": not clean,
        "shared_gpu": shared_gpu,
        "reasons": reasons,
        "command": command,
        "exit_code": exit_code,
        "elapsed_seconds": round(elapsed_seconds, 4) if elapsed_seconds is not None else None,
        "thresholds": {
            "allow_small_mib": allow_small_mib,
            "max_sm_util": max_sm_util,
            "max_idle_mib": max_idle_mib,
        },
        "pre_gpu": pre_gpu,
        "post_gpu": post_gpu,
        "disk_pre": disk_pre,
        "disk_post": disk_post,
    }
