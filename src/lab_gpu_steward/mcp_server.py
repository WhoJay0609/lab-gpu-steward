"""Pure-stdlib MCP stdio JSON-RPC 2.0 server for lab-gpu-steward.

Supports both newline-delimited JSON-RPC (standard modern MCP stdio) and
LSP-style Content-Length framing so both Codex and Antigravity clients work.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__
from .disk_gc import check_disk, plan_and_run_gc
from .gpu import query_gpus
from .lease import LeaseStore
from .policy import build_attestation, select_gpu
from .vllm import DEFAULT_LADDER, build_ladder_plan, parse_ladder


PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "gpu_status",
        "description": "Query live NVIDIA GPU inventory by UUID (memory, SM util, active compute processes, PID owners) and active cooperative leases.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lease_dir": {"type": "string", "description": "Optional custom lease directory."},
            },
        },
    },
    {
        "name": "gpu_select",
        "description": "Select the best GPU UUID for either strict wall-clock 'timing' or 'accuracy' mode while respecting resident processes and cooperative leases.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["timing", "accuracy"], "default": "timing"},
                "min_free_mib": {"type": "integer", "default": 16000},
                "allow_small_mib": {"type": "integer", "default": 650},
                "max_sm_util": {"type": "integer", "default": 5},
                "exclude_uuids": {"type": "array", "items": {"type": "string"}},
                "protect_processes": {"type": "array", "items": {"type": "string"}},
                "allow_shared": {"type": "boolean", "default": True},
                "lease_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "gpu_attest",
        "description": "Generate a machine-verifiable timing/environment attestation snapshot for a target GPU UUID.",
        "inputSchema": {
            "type": "object",
            "required": ["gpu_uuid"],
            "properties": {
                "gpu_uuid": {"type": "string"},
                "mode": {"type": "string", "enum": ["timing", "accuracy"], "default": "timing"},
                "allow_small_mib": {"type": "integer", "default": 650},
                "max_sm_util": {"type": "integer", "default": 5},
                "disk_path": {"type": "string"},
            },
        },
    },
    {
        "name": "gpu_leases",
        "description": "List active cooperative GPU leases and reap dead-PID or expired entries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lease_dir": {"type": "string"},
            },
        },
    },
    {
        "name": "disk_check",
        "description": "Check free disk capacity for an artifact/data mount against a minimum GiB gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
                "min_free_gb": {"type": "number", "default": 10.0},
            },
        },
    },
    {
        "name": "vllm_ladder_plan",
        "description": "Build a safe vLLM memory-utilization step-down launch plan (e.g., 0.98->0.97->0.96->0.95) for a GPU UUID without executing anything.",
        "inputSchema": {
            "type": "object",
            "required": ["gpu_uuid", "command"],
            "properties": {
                "gpu_uuid": {"type": "string"},
                "command": {"type": "array", "items": {"type": "string"}},
                "ladder": {"type": "string", "default": "0.98,0.97,0.96,0.95"},
            },
        },
    },
    {
        "name": "artifact_gc_plan",
        "description": "Dry-run evidence-safe garbage collection plan for a run directory (identifies protected evidence, compressible jsonl/logs, and regenerable caches without deleting anything).",
        "inputSchema": {
            "type": "object",
            "required": ["root"],
            "properties": {
                "root": {"type": "string"},
                "compress_min_mib": {"type": "number", "default": 5.0},
                "min_disk_gb": {"type": "number", "default": 10.0},
            },
        },
    },
]


def _dispatch_tool(
    name: str,
    args: dict[str, Any],
    default_lease_dir: Path | None = None,
) -> dict[str, Any]:
    lease_dir = Path(args["lease_dir"]) if args.get("lease_dir") else default_lease_dir
    store = LeaseStore(lease_dir)

    if name == "gpu_status":
        snap = query_gpus()
        snap["leases"] = store.list_leases()
        return snap

    if name == "gpu_select":
        allow_shared = args.get("allow_shared", True)
        if not isinstance(allow_shared, bool):
            raise ValueError("allow_shared must be a boolean")
        snap = query_gpus()
        leases = store.active_by_gpu()
        return select_gpu(
            snap,
            mode=str(args.get("mode", "timing")),
            min_free_mib=int(args.get("min_free_mib", 16000)),
            allow_small_mib=int(args.get("allow_small_mib", 650)),
            max_sm_util=int(args.get("max_sm_util", 5)),
            excluded_uuids=set(args.get("exclude_uuids") or []),
            active_leases=leases,
            protected_process_patterns=tuple(args.get("protect_processes") or []),
            allow_shared=allow_shared,
        )

    if name == "gpu_attest":
        snap = query_gpus()
        disk_pre = check_disk(args["disk_path"]) if args.get("disk_path") else None
        return build_attestation(
            gpu_uuid=str(args["gpu_uuid"]),
            mode=str(args.get("mode", "timing")),
            pre_snapshot=snap,
            allow_small_mib=int(args.get("allow_small_mib", 650)),
            max_sm_util=int(args.get("max_sm_util", 5)),
            disk_pre=disk_pre,
        )

    if name == "gpu_leases":
        return store.list_leases()

    if name == "disk_check":
        return check_disk(str(args.get("path", ".")), min_free_gb=float(args.get("min_free_gb", 10.0)))

    if name == "vllm_ladder_plan":
        snap = query_gpus()
        gpu_uuid = str(args["gpu_uuid"])
        gpu = next((g for g in snap.get("gpus", []) if g["uuid"] == gpu_uuid), None)
        ladder = parse_ladder(str(args.get("ladder", ",".join(str(x) for x in DEFAULT_LADDER))))
        return build_ladder_plan(
            gpu_uuid=gpu_uuid,
            base_cmd=[str(x) for x in args["command"]],
            ladder=ladder,
            gpu_free_mib=gpu["memory_free_mib"] if gpu else None,
            gpu_total_mib=gpu["memory_total_mib"] if gpu else None,
        )

    if name == "artifact_gc_plan":
        return plan_and_run_gc(
            args["root"],
            apply=False,
            compress=True,
            compress_min_mib=float(args.get("compress_min_mib", 5.0)),
            min_disk_gb=float(args.get("min_disk_gb", 10.0)),
        )

    raise KeyError(f"Unknown tool: {name}")


def handle_rpc_request(
    msg: dict[str, Any],
    default_lease_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request object; return None for notifications."""
    method = msg.get("method")
    has_id = "id" in msg and msg.get("id") is not None
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if not has_id:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "lab-gpu-steward", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        try:
            payload = _dispatch_tool(str(tool_name), arguments, default_lease_dir=default_lease_dir)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), "lsp"
        return json.loads(stripped.decode("utf-8")), "jsonl"


def _write_message(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | None = None,
    default_lease_dir: Path | None = None,
) -> int:
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_message(in_stream)
        except json.JSONDecodeError as exc:
            _write_message(
                out_stream,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                "jsonl",
            )
            continue
        if msg is None:
            return 0
        if not isinstance(msg, dict):
            continue
        resp = handle_rpc_request(msg, default_lease_dir=default_lease_dir)
        if resp is not None:
            _write_message(out_stream, resp, framing)
