"""Tests for vLLM memory-utilization ladder planner and OOM step-down launcher."""

from __future__ import annotations

import unittest

from lab_gpu_steward.vllm import build_ladder_plan, format_vllm_command, launch_with_ladder, parse_ladder


class _FakeProc:
    def __init__(self, returncode: int, output: str, pid: int = 4242):
        self.returncode = returncode
        self._output = output
        self.pid = pid

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        return self._output, ""

    def terminate(self):
        pass

    def kill(self):
        pass


class VllmLadderTests(unittest.TestCase):
    def test_parse_and_format_command(self):
        ladder = parse_ladder("0.98, 0.97, 0.95")
        self.assertEqual(ladder, [0.98, 0.97, 0.95])
        cmd1 = format_vllm_command(["vllm", "serve", "m", "--gpu-memory-utilization", "{util}"], 0.97)
        self.assertEqual(cmd1[-1], "0.97")
        cmd2 = format_vllm_command(["vllm", "serve", "m"], 0.95)
        self.assertEqual(cmd2[-2:], ["--gpu-memory-utilization", "0.95"])
        cmd3 = format_vllm_command(["vllm", "serve", "m", "--gpu-memory-utilization", "0.98"], 0.95)
        self.assertEqual(cmd3[-2:], ["--gpu-memory-utilization", "0.95"])
        cmd4 = format_vllm_command(["vllm", "serve", "m", "--gpu-memory-utilization=0.98"], 0.95)
        self.assertEqual(cmd4[-1], "--gpu-memory-utilization=0.95")

    def test_dry_run_plan_estimates_fit(self):
        plan = build_ladder_plan(
            gpu_uuid="GPU-1234",
            base_cmd=["vllm", "serve", "Qwen"],
            ladder=[0.98, 0.95],
            gpu_free_mib=78000,
            gpu_total_mib=81920,
        )
        self.assertEqual(len(plan["steps"]), 2)
        self.assertEqual(plan["steps"][0]["env"]["CUDA_VISIBLE_DEVICES"], "GPU-1234")
        self.assertFalse(plan["steps"][0]["estimated_free_ratio_fits"])
        self.assertTrue(plan["steps"][1]["estimated_free_ratio_fits"])

    def test_oom_steps_down_until_success(self):
        calls = []

        def fake_popen(cmd, **kwargs):
            calls.append(cmd)
            if len(calls) < 3:
                return _FakeProc(1, "ValueError: Free memory on device is less than desired GPU memory utilization")
            return _FakeProc(0, "Server exited cleanly")

        res = launch_with_ladder(
            gpu_uuid="GPU-1234",
            base_cmd=["vllm", "serve", "Qwen"],
            ladder=[0.98, 0.97, 0.96, 0.95],
            dry_run=False,
            popen_fn=fake_popen,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["selected_util"], 0.96)
        self.assertEqual(len(res["attempts"]), 3)

    def test_exhausted_ladder_returns_wait_recommended(self):
        def always_oom(cmd, **kwargs):
            return _FakeProc(1, "torch.OutOfMemoryError: CUDA out of memory")

        res = launch_with_ladder(
            gpu_uuid="GPU-1234",
            base_cmd=["vllm", "serve", "Qwen"],
            ladder=[0.98, 0.95],
            dry_run=False,
            popen_fn=always_oom,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["status"], "wait_recommended")
        self.assertEqual(len(res["attempts"]), 2)


if __name__ == "__main__":
    unittest.main()
