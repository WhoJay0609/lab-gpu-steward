"""End-to-end stdio MCP handshake, CLI JSON, and SKILL.md validation tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class McpAndCliTests(unittest.TestCase):
    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        return env

    def test_mcp_stdio_jsonl_roundtrip(self):
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "disk_check", "arguments": {"path": ".", "min_free_gb": 0.01}},
            },
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "vllm_ladder_plan",
                    "arguments": {"gpu_uuid": "GPU-test-0", "command": ["vllm", "serve", "demo"]},
                },
            },
        ]
        stdin_data = "\n".join(json.dumps(r) for r in requests) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "lab_gpu_steward", "mcp"],
            input=stdin_data,
            capture_output=True,
            text=True,
            env=self._env(),
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in responses], [1, 2, 3, 4])
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "lab-gpu-steward")
        tool_names = {t["name"] for t in responses[1]["result"]["tools"]}
        self.assertIn("gpu_select", tool_names)
        self.assertIn("artifact_gc_plan", tool_names)
        disk_payload = json.loads(responses[2]["result"]["content"][0]["text"])
        self.assertTrue(disk_payload["ok"])
        vllm_payload = json.loads(responses[3]["result"]["content"][0]["text"])
        self.assertEqual(len(vllm_payload["steps"]), 4)

    def test_mcp_lsp_content_length_framing(self):
        req = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        framed = f"Content-Length: {len(req)}\r\n\r\n".encode("ascii") + req
        proc = subprocess.run(
            [sys.executable, "-m", "lab_gpu_steward", "mcp"],
            input=framed,
            capture_output=True,
            env=self._env(),
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="ignore"))
        self.assertTrue(proc.stdout.startswith(b"Content-Length:"))
        _, body = proc.stdout.split(b"\r\n\r\n", 1)
        self.assertEqual(json.loads(body.decode("utf-8"))["id"], 7)

    def test_cli_install_config_and_gc_dry_run(self):
        proc = subprocess.run(
            [sys.executable, "-m", "lab_gpu_steward", "install-config", "--json"],
            capture_output=True,
            text=True,
            env=self._env(),
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertIn("[mcp_servers.lab_gpu_steward]", data["codex_config_toml_snippet"])
        self.assertIn("lab-gpu-steward", data["agy_mcp_config_json"]["mcpServers"])

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "validation.json").write_text('{"pass": true}\n', encoding="utf-8")
            gc_proc = subprocess.run(
                [sys.executable, "-m", "lab_gpu_steward", "gc", "--root", td, "--json"],
                capture_output=True,
                text=True,
                env=self._env(),
                check=False,
            )
            self.assertEqual(gc_proc.returncode, 0, gc_proc.stderr)
            gc_data = json.loads(gc_proc.stdout)
            self.assertEqual(gc_data["protected_evidence_count"], 1)

    def test_skill_frontmatter(self):
        text = (REPO_ROOT / "SKILL.md").read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        fm = text.split("---\n", 2)[1]
        self.assertIn("name: lab-gpu-steward", fm)
        self.assertIn("description:", fm)


if __name__ == "__main__":
    unittest.main()
