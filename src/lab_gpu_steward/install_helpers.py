"""Integration snippet generators for Codex and Antigravity (AGY)."""

from __future__ import annotations

import json
from pathlib import Path


def generate_integration_snippets(command: str = "lab-gpu-steward", repo_path: str | None = None) -> dict:
    """Return copy-ready MCP and Skill integration configs for Codex and Antigravity."""
    repo_root = str(Path(repo_path).resolve()) if repo_path else str(Path(__file__).resolve().parents[2])
    codex_toml = (
        f"[mcp_servers.lab_gpu_steward]\n"
        f'command = "{command}"\n'
        f'args = ["mcp"]\n'
    )
    agy_mcp = {
        "mcpServers": {
            "lab-gpu-steward": {
                "command": command,
                "args": ["mcp"],
            }
        }
    }
    skill_commands = {
        "codex": (
            'skill_link="${CODEX_HOME:-$HOME/.codex}/skills/lab-gpu-steward"\n'
            'mkdir -p "$(dirname "$skill_link")"\n'
            f'ln -sfn -- "{repo_root}" "$skill_link"'
        ),
        "antigravity": (
            'skill_link="$HOME/.gemini/config/skills/lab-gpu-steward"\n'
            'mkdir -p "$(dirname "$skill_link")"\n'
            f'ln -sfn -- "{repo_root}" "$skill_link"'
        ),
    }
    return {
        "repo_root": repo_root,
        "codex_config_toml_snippet": codex_toml,
        "agy_mcp_config_json": agy_mcp,
        "skill_symlink_commands": skill_commands,
    }


def format_integration_text(snippets: dict) -> str:
    return (
        "# Codex (~/.codex/config.toml)\n"
        + snippets["codex_config_toml_snippet"]
        + "\n# Antigravity / AGY (~/.gemini/config/mcp_config.json)\n"
        + json.dumps(snippets["agy_mcp_config_json"], indent=2)
        + "\n\n# Skill symlinks (Linux/macOS)\n"
        + snippets["skill_symlink_commands"]["codex"]
        + "\n"
        + snippets["skill_symlink_commands"]["antigravity"]
        + "\n"
    )
