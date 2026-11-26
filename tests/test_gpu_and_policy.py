"""Tests for GPU CSV parsing, timing vs accuracy selection, and attestation."""

from __future__ import annotations

import unittest

from lab_gpu_steward.gpu import parse_compute_apps_csv, parse_gpu_csv, query_gpus
from lab_gpu_steward.policy import build_attestation, select_gpu


SAMPLE_GPU_CSV = """\
0, GPU-aaaa-0000, NVIDIA A800 80GB PCIe, 60000, 21920, 81920, 0
1, GPU-bbbb-1111, NVIDIA A800 80GB PCIe, 596, 81324, 81920, 0
2, GPU-cccc-2222, NVIDIA A800 80GB PCIe, 24000, 57920, 81920, 95
3, GPU-dddd-3333, NVIDIA A800 80GB PCIe, 4, 81916, 81920, 0
"""

SAMPLE_APPS_CSV = """\
GPU-aaaa-0000, 1001, /opt/vllm/server, 59000
GPU-bbbb-1111, 1002, /usr/bin/small-helper, 596
GPU-cccc-2222, 1003, /opt/train/python, 23800
"""


def _fake_runner(cmd):
    if "--query-gpu=" in " ".join(cmd):
        return 0, SAMPLE_GPU_CSV, ""
    if "--query-compute-apps=" in " ".join(cmd):
        return 0, SAMPLE_APPS_CSV, ""
    return 1, "", "unexpected cmd"


def _fake_pid_resolver(pid: int):
    mapping = {
        1001: ("otheruser", "vllm serve Qwen"),
        1002: ("otheruser", "small-helper"),
        1003: ("alice", "python train.py"),
    }
    return mapping.get(pid, (None, None))


class GpuAndPolicyTests(unittest.TestCase):
    def test_parse_csv_and_query(self):
        rows = parse_gpu_csv(SAMPLE_GPU_CSV)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[1]["uuid"], "GPU-bbbb-1111")
        apps = parse_compute_apps_csv(SAMPLE_APPS_CSV, pid_resolver=_fake_pid_resolver)
        self.assertEqual(len(apps), 3)
        self.assertEqual(apps[0].username, "otheruser")

        snap = query_gpus(runner=_fake_runner, pid_resolver=_fake_pid_resolver)
        self.assertTrue(snap["ok"])
        self.assertEqual(len(snap["gpus"]), 4)
        self.assertEqual(len(snap["gpus"][3]["processes"]), 0)

    def test_select_timing_prefers_completely_idle_then_small_resident(self):
        snap = query_gpus(runner=_fake_runner, pid_resolver=_fake_pid_resolver)
        sel = select_gpu(snap, mode="timing", allow_small_mib=650, max_sm_util=5)
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["cuda_visible_devices"], "GPU-dddd-3333")

        # Exclude GPU 3 -> falls back to GPU 1 with allowlisted 596 MiB resident process
        sel2 = select_gpu(
            snap,
            mode="timing",
            allow_small_mib=650,
            max_sm_util=5,
            excluded_uuids={"GPU-dddd-3333"},
        )
        self.assertTrue(sel2["ok"])
        self.assertEqual(sel2["cuda_visible_devices"], "GPU-bbbb-1111")
        self.assertTrue(sel2["selected"]["shared_gpu"])

        # Strict allow_small_mib=0 rejects GPU 1 too
        sel3 = select_gpu(
            snap,
            mode="timing",
            allow_small_mib=0,
            max_sm_util=5,
            excluded_uuids={"GPU-dddd-3333"},
        )
        self.assertFalse(sel3["ok"])
        self.assertIsNone(sel3["cuda_visible_devices"])

    def test_select_accuracy_allows_shared_and_protects_processes(self):
        snap = query_gpus(runner=_fake_runner, pid_resolver=_fake_pid_resolver)
        sel = select_gpu(
            snap,
            mode="accuracy",
            min_free_mib=50000,
            excluded_uuids={"GPU-dddd-3333", "GPU-bbbb-1111"},
            protected_process_patterns=("vllm",),
        )
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["cuda_visible_devices"], "GPU-cccc-2222")
        self.assertTrue(sel["selected"]["shared_gpu"])

    def test_attestation_detects_post_run_interference(self):
        snap = query_gpus(runner=_fake_runner, pid_resolver=_fake_pid_resolver)
        att_clean = build_attestation(
            gpu_uuid="GPU-dddd-3333",
            mode="timing",
            pre_snapshot=snap,
            post_snapshot=snap,
            elapsed_seconds=12.345,
            exit_code=0,
        )
        self.assertTrue(att_clean["clean"])
        self.assertEqual(att_clean["reasons"], [])

        # Simulate another job landing on GPU-dddd-3333 during run
        dirty_post = query_gpus(runner=_fake_runner, pid_resolver=_fake_pid_resolver)
        dirty_post["gpus"][3]["utilization_gpu_pct"] = 85
        dirty_post["gpus"][3]["processes"] = [
            {"gpu_uuid": "GPU-dddd-3333", "pid": 9999, "process_name": "rogue", "used_memory_mib": 12000}
        ]
        att_dirty = build_attestation(
            gpu_uuid="GPU-dddd-3333",
            mode="timing",
            pre_snapshot=snap,
            post_snapshot=dirty_post,
        )
        self.assertFalse(att_dirty["clean"])
        self.assertTrue(any(r.startswith("post:") for r in att_dirty["reasons"]))


if __name__ == "__main__":
    unittest.main()
