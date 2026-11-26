"""Disk space gate and evidence-safe experiment artifact garbage collector."""

from __future__ import annotations

import fnmatch
import gzip
import hashlib
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


PROTECTED_FILE_PATTERNS: tuple[str, ...] = (
    "validation*.json",
    "metrics*.json",
    "summary*.json",
    "timing_attestation*.json",
    "spec*.json",
    "config*.json",
    "manifest*.json",
    "failed.json",
    "REPORT*.md",
    "RESULTS*.md",
    "CLEANUP_*.md",
    "*.pdf",
    "*.tex",
    "*.bib",
)

REGENERABLE_DIR_NAMES: tuple[str, ...] = (
    "captures",
    "stage_cache",
    "stage_caches",
    "kv_cache",
    "teacher_logits",
    "__pycache__",
    ".pytest_cache",
)

REGENERABLE_FILE_PATTERNS: tuple[str, ...] = (
    "teacher_logits*",
    "stage_cache*",
    "*.tmp",
    "*.safetensors.tmp",
    "*.pt.tmp",
    "*.ckpt.tmp",
)

COMPRESSIBLE_SUFFIXES: tuple[str, ...] = (".jsonl", ".log", ".tsv", ".csv")


def check_disk(path: str | Path, min_free_gb: float = 10.0) -> dict:
    """Return free/used/total disk stats for a path and whether it clears min_free_gb."""
    target = Path(path).expanduser()
    probe = target if target.exists() else target.parent
    usage = shutil.disk_usage(probe)
    gib = 1024**3
    free_gb = usage.free / gib
    total_gb = usage.total / gib
    used_gb = usage.used / gib
    return {
        "path": str(target),
        "ok": free_gb >= min_free_gb,
        "min_free_gb": min_free_gb,
        "free_gb": round(free_gb, 2),
        "used_gb": round(used_gb, 2),
        "total_gb": round(total_gb, 2),
        "used_pct": round((used_gb / total_gb) * 100.0, 2) if total_gb else 0.0,
    }


def _matches_any(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def _dir_size(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                if not fpath.is_symlink():
                    total += fpath.stat().st_size
            except OSError:
                pass
    return total


def _contains_protected_file(dir_path: Path, protected_patterns: Iterable[str]) -> bool:
    for root, _, files in os.walk(dir_path):
        for fname in files:
            if _matches_any(fname, protected_patterns):
                return True
    return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def plan_and_run_gc(
    root: str | Path,
    *,
    apply: bool = False,
    compress: bool = True,
    compress_min_mib: float = 5.0,
    extra_delete_patterns: tuple[str, ...] = (),
    ledger_path: str | Path | None = None,
    min_disk_gb: float = 10.0,
) -> dict:
    """Classify and optionally compress/clean regenerable experiment artifacts safely."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists() or not root_path.is_dir():
        return {"ok": False, "error": f"Root directory does not exist: {root_path}"}

    disk_before = check_disk(root_path, min_free_gb=min_disk_gb)
    delete_file_patterns = REGENERABLE_FILE_PATTERNS + tuple(extra_delete_patterns)
    compress_threshold_bytes = int(compress_min_mib * 1024 * 1024)

    protected_files: list[str] = []
    delete_dirs: list[dict] = []
    delete_files: list[dict] = []
    compress_files: list[dict] = []
    skipped_dirs_with_evidence: list[str] = []

    for cur_root, dirs, files in os.walk(root_path, topdown=True):
        cur_path = Path(cur_root)
        # Never traverse into .git
        if ".git" in dirs:
            dirs.remove(".git")

        kept_dirs: list[str] = []
        for dname in sorted(dirs):
            dpath = cur_path / dname
            if dpath.is_symlink():
                continue
            if dname in REGENERABLE_DIR_NAMES:
                if _contains_protected_file(dpath, PROTECTED_FILE_PATTERNS):
                    skipped_dirs_with_evidence.append(str(dpath.relative_to(root_path)))
                    kept_dirs.append(dname)
                else:
                    delete_dirs.append(
                        {
                            "path": str(dpath.relative_to(root_path)),
                            "abs_path": str(dpath),
                            "bytes": _dir_size(dpath),
                            "reason": f"regenerable_dir:{dname}",
                        }
                    )
            else:
                kept_dirs.append(dname)
        dirs[:] = kept_dirs

        for fname in sorted(files):
            fpath = cur_path / fname
            if fpath.is_symlink():
                continue
            rel = str(fpath.relative_to(root_path))
            if _matches_any(fname, PROTECTED_FILE_PATTERNS):
                protected_files.append(rel)
                continue
            try:
                size = fpath.stat().st_size
            except OSError:
                continue

            if _matches_any(fname, delete_file_patterns):
                delete_files.append(
                    {
                        "path": rel,
                        "abs_path": str(fpath),
                        "bytes": size,
                        "reason": "regenerable_file_pattern",
                    }
                )
            elif compress and fpath.suffix.lower() in COMPRESSIBLE_SUFFIXES and size >= compress_threshold_bytes:
                gz_target = fpath.with_name(fpath.name + ".gz")
                if not gz_target.exists():
                    compress_files.append(
                        {
                            "path": rel,
                            "abs_path": str(fpath),
                            "bytes": size,
                            "target": str(gz_target.relative_to(root_path)),
                        }
                    )

    reclaimed_bytes = 0
    executed_deletes: list[dict] = []
    executed_compressions: list[dict] = []

    if apply:
        for item in delete_dirs:
            dpath = Path(item["abs_path"])
            if not dpath.exists():
                continue
            dir_reclaimed = 0
            for sub_root, sub_dirs, sub_files in os.walk(dpath, topdown=False):
                sub_path = Path(sub_root)
                if ".git" in sub_path.parts:
                    continue
                for sf in sub_files:
                    sfp = sub_path / sf
                    if _matches_any(sf, PROTECTED_FILE_PATTERNS):
                        continue
                    try:
                        sz = sfp.stat().st_size if not sfp.is_symlink() else 0
                        sfp.unlink()
                        dir_reclaimed += sz
                    except OSError:
                        continue
                try:
                    if not any(sub_path.iterdir()):
                        sub_path.rmdir()
                except OSError:
                    pass
            reclaimed_bytes += dir_reclaimed
            executed_deletes.append({"path": item["path"], "kind": "dir", "bytes": dir_reclaimed})

        for item in delete_files:
            fpath = Path(item["abs_path"])
            if fpath.exists():
                fpath.unlink()
                reclaimed_bytes += item["bytes"]
                executed_deletes.append({"path": item["path"], "kind": "file", "bytes": item["bytes"]})

        for item in compress_files:
            src = Path(item["abs_path"])
            dst = src.with_name(src.name + ".gz")
            tmp_dst = src.with_name(src.name + ".gz.tmp")
            if src.exists() and not dst.exists():
                orig_sha = _sha256_file(src)
                with src.open("rb") as f_in, gzip.open(tmp_dst, "wb", compresslevel=6) as f_out:
                    shutil.copyfileobj(f_in, f_out)
                tmp_dst.replace(dst)
                new_size = dst.stat().st_size
                src.unlink()
                saved = max(0, item["bytes"] - new_size)
                reclaimed_bytes += saved
                executed_compressions.append(
                    {
                        "path": item["path"],
                        "target": item["target"],
                        "original_bytes": item["bytes"],
                        "compressed_bytes": new_size,
                        "saved_bytes": saved,
                        "original_sha256": orig_sha,
                    }
                )

    disk_after = check_disk(root_path, min_free_gb=min_disk_gb)
    estimated_delete_bytes = sum(x["bytes"] for x in delete_dirs) + sum(x["bytes"] for x in delete_files)
    estimated_compress_input_bytes = sum(x["bytes"] for x in compress_files)

    result = {
        "ok": True,
        "mode": "apply" if apply else "dry_run",
        "root": str(root_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "disk_before": disk_before,
        "disk_after": disk_after,
        "protected_evidence_count": len(protected_files),
        "skipped_dirs_with_evidence": skipped_dirs_with_evidence,
        "planned_delete_dirs": [{k: v for k, v in x.items() if k != "abs_path"} for x in delete_dirs],
        "planned_delete_files": [{k: v for k, v in x.items() if k != "abs_path"} for x in delete_files],
        "planned_compress_files": [{k: v for k, v in x.items() if k != "abs_path"} for x in compress_files],
        "estimated_delete_bytes": estimated_delete_bytes,
        "estimated_compress_input_bytes": estimated_compress_input_bytes,
        "executed_deletes": executed_deletes,
        "executed_compressions": executed_compressions,
        "reclaimed_bytes": reclaimed_bytes,
    }

    if ledger_path is not None:
        lp = Path(ledger_path).expanduser()
        lp.parent.mkdir(parents=True, exist_ok=True)
        _append_cleanup_ledger(lp, result)
        result["ledger_path"] = str(lp)

    return result


def _fmt_mib(nbytes: int) -> str:
    return f"{nbytes / (1024 * 1024):.2f} MiB"


def _append_cleanup_ledger(ledger_path: Path, report: dict) -> None:
    lines = [
        f"## Cleanup Record ({report['timestamp_utc']}) — `{report['mode']}`",
        "",
        f"- **Root**: `{report['root']}`",
        f"- **Disk before**: {report['disk_before']['free_gb']} GiB free ({report['disk_before']['used_pct']}% used)",
        f"- **Disk after**: {report['disk_after']['free_gb']} GiB free ({report['disk_after']['used_pct']}% used)",
        f"- **Protected evidence files preserved**: {report['protected_evidence_count']}",
        f"- **Reclaimed**: {_fmt_mib(report['reclaimed_bytes'])}"
        if report["mode"] == "apply"
        else f"- **Estimated deletable**: {_fmt_mib(report['estimated_delete_bytes'])} | **Compressible input**: {_fmt_mib(report['estimated_compress_input_bytes'])}",
        "",
    ]
    if report["executed_deletes"]:
        lines.append("### Deleted regenerable artifacts")
        for item in report["executed_deletes"]:
            lines.append(f"- `{item['path']}` ({item['kind']}, {_fmt_mib(item['bytes'])})")
        lines.append("")
    if report["executed_compressions"]:
        lines.append("### Compressed text artifacts")
        for item in report["executed_compressions"]:
            lines.append(
                f"- `{item['path']}` -> `{item['target']}` "
                f"(saved {_fmt_mib(item['saved_bytes'])}, orig sha256 `{item['original_sha256'][:12]}`)"
            )
        lines.append("")

    prefix = "# Artifact Cleanup Ledger\n\n" if not ledger_path.exists() else "\n"
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(prefix + "\n".join(lines))
