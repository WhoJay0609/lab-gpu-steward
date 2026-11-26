"""Command-line interface for lab-gpu-steward."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from . import __version__
from .disk_gc import check_disk, plan_and_run_gc
from .gpu import query_gpus
from .install_helpers import format_integration_text, generate_integration_snippets
from .lease import LeaseStore
from .mcp_server import serve_stdio
from .policy import build_attestation, select_gpu
from .vllm import DEFAULT_LADDER, launch_with_ladder, parse_ladder


def _emit(payload: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _print_status_human(snap: dict) -> None:
    if not snap.get("ok"):
        print(f"ERROR: {snap.get('error')}", file=sys.stderr)
        return
    print(f"Host: {snap.get('hostname')} | Timestamp: {snap.get('timestamp_utc')}")
    for g in snap.get("gpus", []):
        procs = g.get("processes", [])
        proc_desc = ", ".join(
            f"{p.get('username') or '?'}:{Path(p['process_name']).name}({p['used_memory_mib']}MiB,pid={p['pid']})"
            for p in procs
        ) or "idle"
        print(
            f"  GPU {g['index']} [{g['uuid']}] {g['name']} | "
            f"used={g['memory_used_mib']}/{g['memory_total_mib']} MiB "
            f"(free={g['memory_free_mib']} MiB) | SM={g['utilization_gpu_pct']}% | {proc_desc}"
        )
    active_leases = (snap.get("leases") or {}).get("active") or []
    if active_leases:
        print("Active leases:")
        for l in active_leases:
            print(f"  - {l['gpu_uuid']} owner={l['owner']} pid={l['pid']} mode={l['mode']} note={l.get('note','')}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lab-gpu-steward",
        description="Shared multi-GPU timing attestation, vLLM memory-ladder launcher, and evidence-safe artifact GC.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--lease-dir", default=None, help="Override cooperative lease directory.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show live GPU inventory by UUID and active leases.")
    p_status.add_argument("--json", action="store_true", dest="as_json")

    p_select = sub.add_parser("select", help="Select the best GPU UUID for timing or accuracy mode.")
    p_select.add_argument("--mode", choices=["timing", "accuracy"], default="timing")
    p_select.add_argument("--min-free-mib", type=int, default=16000)
    p_select.add_argument("--allow-small-mib", type=int, default=650)
    p_select.add_argument("--max-sm-util", type=int, default=5)
    p_select.add_argument("--max-idle-mib", type=int, default=1024)
    p_select.add_argument("--exclude-uuid", action="append", default=[])
    p_select.add_argument("--protect-process", action="append", default=[])
    p_select.add_argument("--no-shared", action="store_true")
    p_select.add_argument("--json", action="store_true", dest="as_json")

    p_lease = sub.add_parser("lease", help="Acquire a cooperative GPU lease.")
    p_lease.add_argument("--gpu-uuid", required=True)
    p_lease.add_argument("--mode", choices=["timing", "accuracy"], default="timing")
    p_lease.add_argument("--ttl", type=int, default=3600)
    p_lease.add_argument("--pid", type=int, default=None)
    p_lease.add_argument("--note", default="")
    p_lease.add_argument("--shared", action="store_true")
    p_lease.add_argument("--json", action="store_true", dest="as_json")

    p_release = sub.add_parser("release", help="Release a cooperative GPU lease.")
    p_release.add_argument("--gpu-uuid", required=True)
    p_release.add_argument("--pid", type=int, default=None)
    p_release.add_argument("--force", action="store_true")
    p_release.add_argument("--json", action="store_true", dest="as_json")

    p_leases = sub.add_parser("leases", help="List active cooperative GPU leases and reap dead PIDs.")
    p_leases.add_argument("--json", action="store_true", dest="as_json")

    p_attest = sub.add_parser("attest", help="Generate a point-in-time timing/environment attestation JSON.")
    p_attest.add_argument("--gpu-uuid", required=True)
    p_attest.add_argument("--mode", choices=["timing", "accuracy"], default="timing")
    p_attest.add_argument("--allow-small-mib", type=int, default=650)
    p_attest.add_argument("--max-sm-util", type=int, default=5)
    p_attest.add_argument("--disk-path", default=None)
    p_attest.add_argument("--out", default=None, help="Optional output file path for attestation JSON.")
    p_attest.add_argument("--json", action="store_true", dest="as_json")

    p_run = sub.add_parser("run", help="Run a command pinned to a selected/given GPU UUID with lease, disk gate, and pre/post attestation.")
    p_run.add_argument("--mode", choices=["timing", "accuracy"], default="timing")
    p_run.add_argument("--gpu-uuid", default=None)
    p_run.add_argument("--min-free-mib", type=int, default=16000)
    p_run.add_argument("--allow-small-mib", type=int, default=650)
    p_run.add_argument("--max-sm-util", type=int, default=5)
    p_run.add_argument("--exclude-uuid", action="append", default=[])
    p_run.add_argument("--protect-process", action="append", default=[])
    p_run.add_argument("--disk-path", default=".")
    p_run.add_argument("--min-disk-gb", type=float, default=10.0)
    p_run.add_argument("--attestation-out", default=None)
    p_run.add_argument("--ttl", type=int, default=14400)
    p_run.add_argument("--note", default="")
    p_run.add_argument("--json", action="store_true", dest="as_json")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute after --")

    p_vllm = sub.add_parser("vllm-launch", help="Plan or launch vLLM down a memory-utilization ladder.")
    p_vllm.add_argument("--gpu-uuid", default=None)
    p_vllm.add_argument("--ladder", default=",".join(str(x) for x in DEFAULT_LADDER))
    p_vllm.add_argument("--min-free-mib", type=int, default=16000)
    p_vllm.add_argument("--health-url", default=None)
    p_vllm.add_argument("--startup-timeout", type=float, default=120.0)
    p_vllm.add_argument("--execute", action="store_true", help="Actually execute (default is dry-run).")
    p_vllm.add_argument("--json", action="store_true", dest="as_json")
    p_vllm.add_argument("cmd", nargs=argparse.REMAINDER, help="vLLM command after --")

    p_disk = sub.add_parser("disk", help="Check free disk space against a GiB threshold.")
    p_disk.add_argument("--path", default=".")
    p_disk.add_argument("--min-free-gb", type=float, default=10.0)
    p_disk.add_argument("--json", action="store_true", dest="as_json")

    p_gc = sub.add_parser("gc", help="Evidence-safe artifact garbage collection (dry-run by default).")
    p_gc.add_argument("--root", required=True)
    p_gc.add_argument("--apply", action="store_true", help="Apply deletions/compressions (default is dry-run).")
    p_gc.add_argument("--no-compress", action="store_true")
    p_gc.add_argument("--compress-min-mib", type=float, default=5.0)
    p_gc.add_argument("--extra-pattern", action="append", default=[])
    p_gc.add_argument("--ledger", default=None, help="Append Markdown cleanup record to this path.")
    p_gc.add_argument("--min-disk-gb", type=float, default=10.0)
    p_gc.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("mcp", help="Run pure-stdlib MCP stdio server for Codex and Antigravity.")

    p_inst = sub.add_parser("install-config", help="Print Codex and Antigravity MCP + Skill integration snippets.")
    p_inst.add_argument("--command", dest="launcher_command", default="lab-gpu-steward")
    p_inst.add_argument("--json", action="store_true", dest="as_json")

    return parser


def _strip_leading_dashdash(cmd: list[str]) -> list[str]:
    if cmd and cmd[0] == "--":
        return cmd[1:]
    return cmd


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    lease_dir = Path(args.lease_dir) if args.lease_dir else None

    if args.command == "mcp":
        return serve_stdio(default_lease_dir=lease_dir)

    if args.command == "install-config":
        snippets = generate_integration_snippets(command=args.launcher_command)
        if args.as_json:
            _emit(snippets, True)
        else:
            print(format_integration_text(snippets))
        return 0

    if args.command == "disk":
        res = check_disk(args.path, min_free_gb=args.min_free_gb)
        _emit(res, args.as_json)
        return 0 if res.get("ok") else 2

    if args.command == "gc":
        res = plan_and_run_gc(
            args.root,
            apply=args.apply,
            compress=not args.no_compress,
            compress_min_mib=args.compress_min_mib,
            extra_delete_patterns=tuple(args.extra_pattern),
            ledger_path=args.ledger,
            min_disk_gb=args.min_disk_gb,
        )
        _emit(res, args.as_json)
        return 0 if res.get("ok") else 1

    store = LeaseStore(lease_dir)

    if args.command == "status":
        snap = query_gpus()
        snap["leases"] = store.list_leases()
        if args.as_json:
            _emit(snap, True)
        else:
            _print_status_human(snap)
        return 0 if snap.get("ok") else 1

    if args.command == "select":
        snap = query_gpus()
        leases = store.active_by_gpu()
        res = select_gpu(
            snap,
            mode=args.mode,
            min_free_mib=args.min_free_mib,
            allow_small_mib=args.allow_small_mib,
            max_sm_util=args.max_sm_util,
            max_idle_mib=args.max_idle_mib,
            excluded_uuids=set(args.exclude_uuid),
            active_leases=leases,
            protected_process_patterns=tuple(args.protect_process),
            allow_shared=not args.no_shared,
        )
        _emit(res, args.as_json)
        return 0 if res.get("ok") else 2

    if args.command == "lease":
        res = store.acquire(
            gpu_uuid=args.gpu_uuid,
            mode=args.mode,
            pid=args.pid,
            ttl_seconds=args.ttl,
            note=args.note,
            shared=args.shared,
        )
        _emit(res, args.as_json)
        return 0 if res.get("acquired") else 2

    if args.command == "release":
        res = store.release(gpu_uuid=args.gpu_uuid, pid=args.pid, force=args.force)
        _emit(res, args.as_json)
        return 0 if res.get("released") else 1

    if args.command == "leases":
        res = store.list_leases()
        _emit(res, args.as_json)
        return 0

    if args.command == "attest":
        snap = query_gpus()
        disk_pre = check_disk(args.disk_path) if args.disk_path else None
        att = build_attestation(
            gpu_uuid=args.gpu_uuid,
            mode=args.mode,
            pre_snapshot=snap,
            allow_small_mib=args.allow_small_mib,
            max_sm_util=args.max_sm_util,
            disk_pre=disk_pre,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(att, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _emit(att, args.as_json)
        return 0 if att.get("clean") else 2

    if args.command == "vllm-launch":
        cmd = _strip_leading_dashdash(args.cmd)
        if not cmd:
            parser.error("Provide the vLLM command after `--`, e.g. `-- python3 -m vllm.entrypoints.openai.api_server ...`")
        snap = query_gpus()
        leases = store.active_by_gpu()
        sel = select_gpu(
            snap,
            mode="accuracy",
            min_free_mib=args.min_free_mib,
            active_leases=leases,
            target_uuid=args.gpu_uuid,
        )
        if not sel.get("ok"):
            _emit({"ok": False, "status": "no_eligible_gpu", "selection": sel}, args.as_json)
            return 2
        gpu_uuid = sel["cuda_visible_devices"]
        gpu = next((g for g in snap.get("gpus", []) if g["uuid"] == gpu_uuid), None)
        ladder = parse_ladder(args.ladder)
        res = launch_with_ladder(
            gpu_uuid=gpu_uuid,
            base_cmd=cmd,
            ladder=ladder,
            health_url=args.health_url,
            startup_timeout=args.startup_timeout,
            dry_run=not args.execute,
            gpu_free_mib=gpu["memory_free_mib"] if gpu else None,
            gpu_total_mib=gpu["memory_total_mib"] if gpu else None,
        )
        _emit(res, args.as_json)
        return 0 if res.get("ok") else 2

    if args.command == "run":
        cmd = _strip_leading_dashdash(args.cmd)
        if not cmd:
            parser.error("Provide a command to run after `--`.")
        disk_pre = check_disk(args.disk_path, min_free_gb=args.min_disk_gb)
        if not disk_pre["ok"]:
            _emit({"ok": False, "error": "disk_gate_failed", "disk_pre": disk_pre}, args.as_json)
            return 2
        pre_snap = query_gpus()
        leases = store.active_by_gpu()
        sel = select_gpu(
            pre_snap,
            mode=args.mode,
            min_free_mib=args.min_free_mib,
            allow_small_mib=args.allow_small_mib,
            max_sm_util=args.max_sm_util,
            excluded_uuids=set(args.exclude_uuid),
            active_leases=leases,
            protected_process_patterns=tuple(args.protect_process),
            target_uuid=args.gpu_uuid,
        )
        if not sel.get("ok"):
            _emit({"ok": False, "error": "no_eligible_gpu", "selection": sel}, args.as_json)
            return 2
        gpu_uuid = sel["cuda_visible_devices"]

        lease_res = store.acquire(
            gpu_uuid=gpu_uuid,
            mode=args.mode,
            ttl_seconds=args.ttl,
            note=args.note or " ".join(cmd[:3]),
            shared=(args.mode == "accuracy"),
        )
        if not lease_res.get("acquired"):
            _emit({"ok": False, "error": "lease_conflict", "lease": lease_res}, args.as_json)
            return 2

        t0 = time.monotonic()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        try:
            child_stdout = sys.stderr if args.as_json else None
            proc = subprocess.run(cmd, env=env, stdout=child_stdout, check=False)
            rc = proc.returncode
        finally:
            elapsed = time.monotonic() - t0
            post_snap = query_gpus()
            disk_post = check_disk(args.disk_path, min_free_gb=args.min_disk_gb)
            store.release(gpu_uuid=gpu_uuid, pid=os.getpid())

        att = build_attestation(
            gpu_uuid=gpu_uuid,
            mode=args.mode,
            pre_snapshot=pre_snap,
            post_snapshot=post_snap,
            allow_small_mib=args.allow_small_mib,
            max_sm_util=args.max_sm_util,
            command=cmd,
            exit_code=rc,
            elapsed_seconds=elapsed,
            disk_pre=disk_pre,
            disk_post=disk_post,
        )
        if args.attestation_out:
            out_path = Path(args.attestation_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(att, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.as_json:
            _emit(att, True)
        return rc

    return 1
