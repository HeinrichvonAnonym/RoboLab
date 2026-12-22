"""Wave retargeting and C++ dry-run integration; run with scripts/requirements-wave.txt."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import yaml
import zenoh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "src/plugins/python"))
from robo_lab.proto_gen.wave_pb2 import JointTarget
from wave_mapping import WaveOutput, hand_angles
from wave_preview import MotionGuide

CONFIG = ROOT / "config/plugins/wave_plugin_config.yaml"
HOST = ROOT / "build/apps/robo_lab_main"
PLUGIN = ROOT / "build/plugins/libwave_plugin.so"


def open_hand():
    points = np.zeros((21, 3))
    points[1:5] = [[0.02, .01, 0], [.04, .02, 0], [.06, .03, 0], [.08, .04, 0]]
    for base, x in zip((5, 9, 13, 17), (.03, 0, -.02, -.04)):
        points[base:base + 4] = [[x, .04 + n * .025, 0] for n in range(4)]
    return points


class MappingTests(unittest.TestCase):
    def test_independent_fingers_mirror_and_rotation(self):
        points = open_hand()
        flat = hand_angles(points, "right")
        points[7] = points[6] + [0, 0, .025]
        points[8] = points[7] + [0, -.025, 0]
        bent = hand_angles(points, "right")
        self.assertAlmostEqual(bent["Index PIP Flexion/Extension"], 90)
        self.assertAlmostEqual(bent["Middle PIP Flexion/Extension"], 0)
        mirrored = hand_angles(points * [-1, 1, 1], "left")
        rotated = hand_angles(points @ [[0, 0, 1], [1, 0, 0], [0, 1, 0]] + 2, "right")
        for key in bent:
            self.assertAlmostEqual(bent[key], mirrored[key], places=4)
            self.assertAlmostEqual(bent[key], rotated[key], places=4)
        spread = open_hand()
        spread[6:9, 0] += [.01, .02, .03]
        self.assertGreater(hand_angles(spread, "right")["Index MCP Abduction/Adduction"], 10)
        thumb = open_hand()
        thumb[2:5, 2] += [.01, .02, .03]
        self.assertGreater(hand_angles(thumb, "right")["Thumb CMC Abduction/Adduction"],
                           flat["Thumb CMC Abduction/Adduction"])

    def test_splay_about_closed_hand_reference_for_both_sides(self):
        config = yaml.safe_load(CONFIG.read_text())
        for side in ("right", "left"):
            for spread, curl in [(0, 0), (10, 0), (10, 75), (22, 0)]:
                with self.subTest(side=side, spread=spread, curl=curl):
                    points = open_hand()
                    names = []
                    for base, finger, outward in [(5, "Index", 1), (17, "Pinky", -1)]:
                        name = f"{finger} MCP Abduction/Adduction"
                        names.append(name)
                        angle = np.deg2rad(config["splay_reference_deg"][name] + outward * spread)
                        flex = np.deg2rad(curl)
                        segment = .025 * np.array([np.sin(angle), np.cos(angle) * np.cos(flex),
                                                    np.cos(angle) * np.sin(flex)])
                        points[base + 1:base + 4] = points[base] + np.arange(1, 4)[:, None] * segment
                    if side == "left":
                        points[:, 0] *= -1
                    with patch.dict(os.environ, ROBOLAB_WAVE_SIDE=side):
                        output = WaveOutput(Mock(), CONFIG)
                    hand = SimpleNamespace(handedness=side, score=1, world_landmarks=points)
                    output.publish(SimpleNamespace(hands=[hand], received_monotonic=time.monotonic()))
                    target = JointTarget.FromString(output.publisher.put.call_args.args[0])
                    self.assertTrue(target.tracking_valid)
                    # In the Wave model negative MCP-AA moves toward the thumb.
                    excursion = min(1.75 * spread, 20)
                    np.testing.assert_allclose(np.rad2deg([target.position_rad[n] for n in names]),
                                               [-excursion, excursion], atol=1e-4)

    def test_selected_side_invalid_and_one_message_per_frame(self):
        for side in ("left", "right"):
            with patch.dict(os.environ, ROBOLAB_WAVE_SIDE=side):
                output = WaveOutput(Mock(), CONFIG)
            hand = SimpleNamespace(handedness=side, score=0.99, world_landmarks=open_hand())
            other = SimpleNamespace(handedness="left" if side == "right" else "right", score=.99)
            low = SimpleNamespace(handedness=side, score=.4)
            bad = SimpleNamespace(handedness=side, score=.99, world_landmarks=np.zeros((21, 3)))
            for hands, expected in [([], False), ([other], False), ([low], False), ([bad], False),
                                    ([hand, hand], False), ([hand, other], True)]:
                output.publisher.reset_mock()
                output.publish(SimpleNamespace(hands=hands, received_monotonic=time.monotonic()))
                output.publisher.put.assert_called_once()
                msg = JointTarget.FromString(output.publisher.put.call_args.args[0])
                self.assertEqual((msg.side, msg.tracking_valid), (side, expected))
                self.assertEqual(len(msg.position_rad), 22 if expected else 0)


class GuideTests(unittest.TestCase):
    def test_fresh_frames_hand_side_and_controls(self):
        guide = MotionGuide("left", .75)
        clock = 0.0

        def frame(label, count=1):
            nonlocal clock
            for _ in range(count):
                clock += .1
                hands = [SimpleNamespace(handedness=label, score=.95)] if label else []
                result = SimpleNamespace(received_monotonic=clock, hands=hands, output_timeout=.3,
                                         output_status="Wave left: " + ("tracking" if label == "Left" else "waiting"))
                guide.update(result, clock)
            return result

        guide.key(ord(" "))
        frame("Right", 35)
        self.assertEqual(guide.index, 0)
        result = frame("Left", 16)
        guide.update(result, clock + 1)
        self.assertEqual((guide.elapsed,guide.state), (0, "stale"))
        frame("Left", 33)
        self.assertEqual(guide.index, 1)
        guide.key(ord(" "))
        frame("Left", 40)
        self.assertEqual(guide.index, 1)
        guide.key(ord("r"))
        self.assertEqual(guide.index, 0)
        for label in ["Left"] * 5 + [None, "Right", "Left"]:
            frame(label, 33)
        self.assertEqual(guide.index, len(guide.steps))
        self.assertFalse(guide.running)
        rendered = guide.draw(np.zeros((480, 640, 3), np.uint8))
        self.assertGreater(rendered.shape[0], 480)


@unittest.skipUnless(HOST.exists() and PLUGIN.exists(), "build wave_plugin and robo_lab_main")
class PluginTests(unittest.TestCase):
    def test_both_layouts_loss_and_reacquisition(self):
        for model, count in [("W01", 22), ("W02", 21)]:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                cfg = yaml.safe_load(CONFIG.read_text())
                prefix = f"robolab/test/{uuid4().hex}"
                cfg.update(dry_run=True, dry_run_model=model, side="right", topic_prefix=prefix)
                config_path = Path(tmp, "wave.yaml")
                config_path.write_text(yaml.safe_dump(cfg))
                bringup = Path(tmp, "bringup.yaml")
                bringup.write_text(f"plugins:\n  - name: wave_plugin\n    config: {config_path}\n    lib: {PLUGIN}\n")
                log = Path(tmp, "log")
                env = {k: v for k, v in os.environ.items() if not k.startswith("ROBOLAB_WAVE_")}
                with log.open("w") as out, zenoh.open(zenoh.Config()) as bus:
                    pub = bus.declare_publisher(prefix + "/right/joint_target")
                    process = subprocess.Popen([HOST, bringup], stdout=out, stderr=out, env=env)
                    try:
                        names = [joint[0] for joint in cfg["joints"]]
                        desired = dict.fromkeys(names, .3)
                        def send(valid=True, age=0, side="right", angles=None):
                            msg = JointTarget(side=side, tracking_valid=valid,
                                              frame_received_monotonic_ns=time.monotonic_ns() - age)
                            msg.position_rad.update(desired if angles is None else angles)
                            pub.put(msg.SerializeToString())
                            time.sleep(.055)

                        def writes():
                            return [np.fromstring(line.split("=[", 1)[1].rstrip("]"), sep=",")
                                    for line in log.read_text().splitlines() if "dry_run rad=[" in line]

                        limit = time.monotonic() + 8
                        while not writes() and time.monotonic() < limit and process.poll() is None:
                            send()
                        self.assertTrue(writes(), log.read_text())
                        for _ in range(4):
                            send()
                        previous = writes()[-1]
                        self.assertEqual(len(previous), count)
                        self.assertGreater(previous[0], .05)
                        for args in [dict(valid=False), dict(age=500_000_000), dict(side="left"),
                                     dict(angles={**desired, names[0]: float("nan")}),
                                     dict(angles={"unknown": 1})]:
                            n = len(writes())
                            send(**args)
                            send()
                            send()
                            self.assertEqual(len(writes()), n)
                            send()
                            self.assertEqual(len(writes()), n + 1)
                        n = len(writes())
                        time.sleep(.42)  # publisher silence
                        self.assertEqual(len(writes()), n)
                        for _ in range(2):
                            send(angles=dict.fromkeys(names, 0))
                        self.assertEqual(len(writes()), n)
                        before = writes()[-1]
                        send(angles=dict.fromkeys(names, 0))
                        self.assertLess(np.max(abs(writes()[-1] - before)), .01)
                        self.assertIn("tracking lost", log.read_text())
                    finally:
                        process.terminate()
                        process.wait(timeout=6)


if __name__ == "__main__":
    unittest.main()
