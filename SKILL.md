---
name: lab-gpu-steward
description: Shared multi-GPU server steward for AI agents and ML researchers. Use when checking GPU inventory by UUID, selecting a GPU for strict wall-clock timing vs shared accuracy runs, acquiring cooperative GPU leases, launching vLLM servers down a memory-utilization ladder, verifying disk gates, or running evidence-safe artifact garbage collection with a cleanup ledger.
---

# Lab GPU Steward

Use `lab-gpu-steward` (CLI or MCP server `lab-gpu-steward mcp`) whenever launching GPU jobs, vLLM servers, or cleaning experiment artifacts on a shared multi-GPU host.

## Core Rules

1. **Always pin by GPU UUID**, never rely on bare numeric indices across processes.
2. **Separate `timing` vs `accuracy` runs**:
   - Wall-clock latency/throughput runs MUST pass `lab-gpu-steward select --mode timing --json` (or `gpu_select` MCP tool) and save a `timing_attestation.json` via `attest` or `run --attestation-out ...`.
   - Accuracy/eval runs may use `--mode accuracy --min-free-mib <MiB>` (allowing `shared_gpu: true`) while excluding protected resident services (`--exclude-uuid`, `--protect-process`).
3. **Never force-kill other users' or resident processes.** Use `vllm-launch --ladder 0.98,0.97,0.96,0.95` and wait if `status == "wait_recommended"`.
4. **Always dry-run GC first.** Run `lab-gpu-steward gc --root <run_dir> --json` before passing `--apply --ledger <CLEANUP_YYYYMMDD.md>`. Protected evidence (`validation*.json`, `metrics*.json`, `timing_attestation*.json`, `failed.json`, `*.tex`, `*.pdf`) is never deleted.

## Quick Commands

```bash
# Inspect live GPUs by UUID, active PIDs/owners, and cooperative leases
lab-gpu-steward status --json

# Pick a GPU for strict timing vs shared accuracy
lab-gpu-steward select --mode timing --allow-small-mib 650 --max-sm-util 5 --json
lab-gpu-steward select --mode accuracy --min-free-mib 24000 --json

# Run a job with UUID pinning, cooperative lease, disk gate, and pre/post attestation
lab-gpu-steward run --mode timing --disk-path /data --min-disk-gb 20 \
  --attestation-out ./timing_attestation.json -- python3 bench.py

# Plan (or --execute) a vLLM utilization ladder launch
lab-gpu-steward vllm-launch --ladder 0.98,0.97,0.96,0.95 --json -- \
  python3 -m vllm.entrypoints.openai.api_server --model <model>

# Dry-run evidence-safe artifact cleanup, then apply with ledger
lab-gpu-steward gc --root /path/to/runs --json
lab-gpu-steward gc --root /path/to/runs --apply --ledger /path/to/CLEANUP.md --json
```

## MCP Tools (`lab-gpu-steward mcp`)

When connected as an MCP server in Codex or Antigravity, prefer the structured read-only/planning tools:
- `gpu_status`, `gpu_select`, `gpu_attest`, `gpu_leases`, `disk_check`, `vllm_ladder_plan`, `artifact_gc_plan`.
