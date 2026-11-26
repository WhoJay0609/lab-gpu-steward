"""Tests for evidence-safe artifact garbage collection and cleanup ledger."""

from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path

from lab_gpu_steward.disk_gc import check_disk, plan_and_run_gc


class DiskGcTests(unittest.TestCase):
    def test_check_disk(self):
        res = check_disk(".", min_free_gb=0.01)
        self.assertTrue(res["ok"])
        self.assertGreater(res["total_gb"], 0)

    def test_dry_run_and_apply_preserves_evidence_and_writes_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run_dir = root / "exp_01"
            run_dir.mkdir()

            # Protected evidence files
            (run_dir / "validation.json").write_text('{"pass": true}\n', encoding="utf-8")
            (run_dir / "metrics_summary.json").write_text('{"acc": 0.91}\n', encoding="utf-8")
            (run_dir / "timing_attestation.json").write_text('{"clean": true}\n', encoding="utf-8")
            (run_dir / "failed.json").write_text('{"err": "oom"}\n', encoding="utf-8")

            # Regenerable cache dir with NO evidence -> deletable
            cache_dir = run_dir / "stage_cache"
            cache_dir.mkdir()
            (cache_dir / "blob.bin").write_bytes(b"x" * 10000)

            # Cache dir that unexpectedly holds protected evidence -> must be skipped!
            tricky_dir = run_dir / "captures"
            tricky_dir.mkdir()
            (tricky_dir / "metrics.json").write_text("{}", encoding="utf-8")
            (tricky_dir / "teacher_logits_0.pt").write_bytes(b"y" * 8000)

            # Large compressible jsonl
            big_log = run_dir / "per_item.jsonl"
            big_log.write_text(('{"id": 1, "text": "' + "a" * 200 + '"}\n') * 500, encoding="utf-8")

            # 1. Dry-run changes nothing
            dry = plan_and_run_gc(root, apply=False, compress=True, compress_min_mib=0.01)
            self.assertTrue(dry["ok"])
            self.assertEqual(dry["mode"], "dry_run")
            self.assertEqual(dry["protected_evidence_count"], 5)
            self.assertEqual(len(dry["skipped_dirs_with_evidence"]), 1)
            self.assertTrue(cache_dir.exists())
            self.assertTrue(big_log.exists())

            # 2. Apply deletes caches, compresses jsonl, keeps all evidence, writes ledger
            ledger = root / "CLEANUP_20261126.md"
            applied = plan_and_run_gc(
                root,
                apply=True,
                compress=True,
                compress_min_mib=0.01,
                ledger_path=ledger,
            )
            self.assertTrue(applied["ok"])
            self.assertGreater(applied["reclaimed_bytes"], 0)
            self.assertFalse(cache_dir.exists())
            self.assertTrue((run_dir / "validation.json").exists())
            self.assertTrue((run_dir / "metrics_summary.json").exists())
            self.assertTrue((run_dir / "timing_attestation.json").exists())
            self.assertTrue((run_dir / "failed.json").exists())
            self.assertTrue((tricky_dir / "metrics.json").exists())
            self.assertFalse((tricky_dir / "teacher_logits_0.pt").exists())
            self.assertFalse(big_log.exists())
            gz_path = run_dir / "per_item.jsonl.gz"
            self.assertTrue(gz_path.exists())
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                self.assertIn('"id": 1', f.readline())
            self.assertTrue(ledger.exists())
            self.assertIn("Artifact Cleanup Ledger", ledger.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
