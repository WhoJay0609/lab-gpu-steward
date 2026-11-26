"""Tests for cooperative flock-backed GPU leases."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from lab_gpu_steward.lease import LeaseStore


class LeaseStoreTests(unittest.TestCase):
    def test_acquire_conflict_and_release(self):
        with tempfile.TemporaryDirectory() as td:
            store = LeaseStore(Path(td))
            my_pid = os.getpid()

            res1 = store.acquire("GPU-1111", mode="timing", owner="agent-a", pid=my_pid, ttl_seconds=60)
            self.assertTrue(res1["acquired"])

            # Different owner/pid should conflict on exclusive timing lease
            res2 = store.acquire("GPU-1111", mode="timing", owner="agent-b", pid=my_pid + 1, ttl_seconds=60)
            self.assertFalse(res2["acquired"])
            self.assertEqual(res2["conflict"]["owner"], "agent-a")

            # Release with wrong pid fails unless forced
            bad_rel = store.release("GPU-1111", pid=my_pid + 1, force=False)
            self.assertFalse(bad_rel["released"])

            ok_rel = store.release("GPU-1111", pid=my_pid)
            self.assertTrue(ok_rel["released"])

    def test_dead_pid_is_reaped(self):
        with tempfile.TemporaryDirectory() as td:
            store = LeaseStore(Path(td))
            dead_pid = 999_999_999
            store.acquire("GPU-2222", mode="timing", owner="dead-agent", pid=dead_pid, ttl_seconds=600)
            listed = store.list_leases(reap=True)
            self.assertEqual(listed["active"], [])
            self.assertEqual(len(listed["reaped"]), 1)
            self.assertEqual(listed["reaped"][0]["reason"], "pid_dead")

    def test_shared_accuracy_leases_coexist(self):
        with tempfile.TemporaryDirectory() as td:
            store = LeaseStore(Path(td))
            my_pid = os.getpid()
            # Use parent PID (guaranteed alive) as second distinct holder
            other_pid = os.getppid()
            r1 = store.acquire("GPU-3333", mode="accuracy", owner="agent-a", pid=my_pid, shared=True)
            r2 = store.acquire("GPU-3333", mode="accuracy", owner="agent-b", pid=other_pid, shared=True)
            self.assertTrue(r1["acquired"])
            self.assertTrue(r2["acquired"])
            self.assertEqual(len(store.list_leases()["active"]), 2)

            # Releasing agent-b must keep agent-a active and still block exclusive timing
            store.release("GPU-3333", pid=other_pid)
            self.assertEqual(len(store.list_leases()["active"]), 1)
            r3 = store.acquire("GPU-3333", mode="timing", owner="agent-c", pid=other_pid, shared=False)
            self.assertFalse(r3["acquired"])


if __name__ == "__main__":
    unittest.main()
