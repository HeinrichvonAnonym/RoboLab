"""Measurements and read-only Zenoh recording, using isolated synthetic data."""
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from uuid import uuid4

import numpy as np
import zenoh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from franka_wave_monitor import analyze, pose_delta
from robo_lab.proto_gen.franka_pb2 import RobotObservation


def state(t, x=0, phase="inference", epoch=1):
    return dict(kind="arm", data=dict(monotonic_ns=str(t), control_epoch=str(epoch), control_state=phase,
        wave_hold_session="7", wave_load_verified=True, load_mass_kg=1.3,
        end_effector_mass_kg=0, load_com_m=[0, 0, .1], load_inertia_kg_m2=[.1, 0, 0, 0, .1, 0, 0, 0, .1],
        pose_flange=dict(pos=dict(x=x, y=0, z=0), rot=dict(w=1, x=0, y=0, z=0))))


class Measurements(unittest.TestCase):
    def test_base_frame_rotation_and_displacement(self):
        a, b = state(1)["data"], state(2, .001)["data"]
        a["pose_flange"]["rot"] = dict(w=0, x=1, y=0, z=0)
        # Rotate an already nonidentity flange about base Z.
        b["pose_flange"]["rot"] = dict(w=0, x=math.cos(.01), y=math.sin(.01), z=0)
        np.testing.assert_allclose(pose_delta(a, b), [.001, 0, 0, 0, 0, .02], atol=1e-12)

    def test_load_steps_hold_fault_and_no_automatic_pass(self):
        t = 2_000_000_000
        rows = [state(100_000_000, 0, "standby"), state(1_000_000_000, .0001, "standby"),
                state(t-10_000_000), state(t+900_000_000, .00098),
                dict(kind="dpose", data=dict(monotonic_ns=str(t), dx=.001)),
                dict(kind="command", data=dict(monotonic_ns=str(t), control_epoch="1")),
                dict(kind="payload", data=dict(monotonic_ns="1", hold_session="7", ready=True, dry_run=False,
                     mass_kg=1.3, flange_com_m=[0, 0, .1], inertia_kg_m2=[.1, 0, 0, 0, .1, 0, 0, 0, .1])),
                dict(kind="hand", data=dict(monotonic_ns=str(t), holding=True)),
                dict(kind="hand", data=dict(monotonic_ns=str(t+100_000_000), holding=False, detail="fault")),
                state(t+120_000_000, .0005, "standby", 2)]
        result = analyze(rows)
        self.assertEqual(result["commissioning_status"], "pending_on_site_review")
        self.assertTrue(result["load_readbacks"][0]["matches"])
        self.assertEqual(result["key_steps"][0]["measurement_status"], "interrupted_control_session")
        self.assertAlmostEqual(result["initial_hold"]["max_translation_from_start_mm"], .1)
        self.assertEqual(result["hand_fault_response"][0]["first_non_active_state_after_ms"], 20)
        result = analyze(rows[:-3])
        self.assertAlmostEqual(result["key_steps"][0]["measured_base_delta_m_rad"][0], .00098)
        self.assertTrue(result["key_steps"][0]["direction_agrees"][0])
        self.assertEqual(result["commissioning_status"], "pending_on_site_review")
        wrong = copy.deepcopy(rows[:-3])
        for row in wrong:
            if row["kind"] == "arm":
                row["data"]["load_mass_kg"] = .73
        self.assertFalse(analyze(wrong)["load_readbacks"][0]["matches"])

    def test_paused_keys_and_missing_measurements_never_pass(self):
        key = dict(kind="dpose", data=dict(monotonic_ns="1", dx=.001))
        self.assertEqual(analyze([key])["key_steps"][0]["measurement_status"], "no_joint_command")
        self.assertEqual(analyze([])["load_readbacks"], [])
        self.assertEqual(analyze([])["commissioning_status"], "pending_on_site_review")

    def test_real_recorder_flushes_protobuf_on_sigterm(self):
        with tempfile.TemporaryDirectory() as temporary, zenoh.open(zenoh.Config()) as bus:
            directory = Path(temporary)
            record, ready = directory / "session.jsonl", directory / "ready"
            prefix = "robolab/test/" + uuid4().hex
            process = subprocess.Popen([sys.executable, str(ROOT / "scripts/franka_wave_monitor.py"),
                                        "--output", str(record), "--ready-file", str(ready),
                                        "--topic-prefix", prefix], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic()+8
                while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                    time.sleep(.02)
                self.assertTrue(ready.exists())
                msg = RobotObservation(control_state="standby", control_epoch=7, monotonic_ns=time.monotonic_ns())
                while time.monotonic() < deadline:
                    bus.put(prefix + "/arm", msg.SerializeToString())
                    time.sleep(.04)
                    if '"kind": "arm"' in record.read_text():
                        break
                process.terminate()
                stdout, stderr = process.communicate(timeout=8)
                self.assertEqual(process.returncode, 0, stderr + stdout)
                rows = [json.loads(row) for row in record.read_text().splitlines()]
                self.assertEqual(rows[-1]["kind"], "end")
                self.assertGreater(rows[-1]["counts"]["arm"], 0)
                self.assertEqual(rows[-1]["dropped_samples"], 0)
                self.assertFalse(ready.exists())
                self.assertEqual(next(r for r in rows if r["kind"] == "arm")["data"]["control_epoch"], "7")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
