"""Hardware-free tests through the real plugin loader, Zenoh and a keyboard PTY.

Only arm observations and dry-run Wave sensor samples are simulated. No robot
SDK connection or control call is made by these tests.
"""
import fcntl
import json
import os
from pathlib import Path
import pty
import signal
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from uuid import uuid4

import numpy as np
import yaml
import zenoh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
from robo_lab.proto_gen import franka_pb2 as arm, wave_pb2 as wave
from generate_wave_payload_model import extract
from franka_wave_preflight import validate_mount, decode_wave_probe


class Pipeline:
    def __init__(self, bad_mount=False, bad_keyboard=False, controlling_terminal=True, console_capture=False):
        self.console_capture = console_capture
        self.tmp = tempfile.TemporaryDirectory(prefix="franka-wave-test-")
        self.directory = Path(self.tmp.name)
        self.prefix = "robolab/test/" + uuid4().hex
        self.lock = threading.Lock()
        self.messages = {}
        self.subscribers = []
        self.bus = zenoh.open(zenoh.Config())
        for suffix, message_type in [("command", arm.RobotCommand), ("pose", arm.RobotLinkTransforms),
                                     ("dpose", arm.CartesianDPoseCmd), ("hand", wave.HandState),
                                     ("payload", wave.ToolPayload), ("trigger", None)]:
            self.messages[suffix] = []
            def receive(sample, suffix=suffix, message_type=message_type):
                data = bytes(sample.payload)
                msg = message_type.FromString(data) if message_type else data
                with self.lock:
                    self.messages[suffix].append(msg)
            self.subscribers.append(self.bus.declare_subscriber(self.topic(suffix), receive))
        profile = yaml.safe_load((ROOT / "config/tools/wave_w01_right.yaml").read_text())
        profile["device"]["serial"] = "SIMULATED-W01"
        profile["dynamics_file"] = str(ROOT / "assets/wave_w01_right/dynamics.yaml")
        # Identity is a synthetic fixture only; production mount is not changed.
        profile["mount"] = dict(confirmed=not bad_mount, evidence="synthetic test fixture",
                                flange_T_model=np.eye(4).reshape(-1, order="F").tolist())
        profile_path = self.write("profile.yaml", profile)
        hand = dict(mode="hold_current", dry_run=True, payload_config=str(profile_path), topic_prefix=self.prefix,
                    state_topic=self.topic("hand"), payload_topic=self.topic("payload"),
                    timeout_ms=150, resume_frames=3, hold_error_rad=.0872664626,
                    dry_run_initial_position_rad=[0.] * 22, test_feedback_topic=self.topic("sensor"))
        cart = yaml.safe_load((ROOT / "config/cartesian_control/panda_flange.yaml").read_text())
        for key, suffix in [("state_topic", "state"), ("pose_topic", "pose"),
                            ("dpose_topic", "dpose"), ("cmd_topic", "command")]:
            cart[key] = self.topic(suffix)
        cart_path = self.write("kinematics.yaml", cart)
        keyboard = yaml.safe_load((ROOT / "config/plugins/franka_wave_keyboard.yaml").read_text())
        keyboard.update(cmd_topic=self.topic("dpose"), trigger_topic=self.topic("trigger"),
                        next_record_topic=self.topic("record"))
        if bad_keyboard:
            keyboard["linear_step"] = "invalid-number"
        configs = [("wave_plugin", self.write("wave.yaml", hand)),
                   ("cartesian_control_plugin", self.write("cart.yaml", dict(control_config=str(cart_path)))),
                   ("keyboard_plugin", self.write("keyboard.yaml", keyboard))]
        bringup = self.write("bringup.yaml", dict(plugins=[dict(name=name, config=str(path),
                           lib=str(ROOT / "build/plugins" / ("lib" + name + ".so"))) for name, path in configs]))
        self.master, self.slave = pty.openpty()
        self.before = termios.tcgetattr(self.slave)
        self.log_path = self.directory / "process.log"
        self.log = self.log_path.open("w")
        env = {k: v for k, v in os.environ.items() if not k.startswith("ROBOLAB_WAVE_")}
        env.pop("ROBO_LAB_ZENOH_MULTICAST_SCOUTING", None)
        def terminal():
            os.setsid()
            fcntl.ioctl(self.slave, termios.TIOCSCTTY, 0)
        command = ["stdbuf", "-oL", "-eL", str(ROOT / "build/apps/robo_lab_main"), str(bringup)]
        if console_capture:
            # Exercise the launcher's actual redirection with a real controlling
            # PTY and the hardware-free plugin bringup, including group SIGINT.
            redirect = next(line for line in (ROOT / "start_franka_wave.sh").read_text().splitlines()
                            if line.startswith("exec > >("))
            command = ["bash", "-c", 'python_bin=$1\nsession_base=$2\nshift 2\n' + redirect + '\nexec "$@"',
                       "logged-pipeline", sys.executable, str(self.directory / "session")] + command
        self.process = subprocess.Popen(command,
                                        cwd=ROOT, stdin=self.slave, stdout=self.log, stderr=self.log,
                                        env=env, preexec_fn=terminal if controlling_terminal else None)

    def topic(self, suffix):
        return self.prefix + "/" + suffix

    def write(self, name, data):
        path = self.directory / name
        path.write_text(yaml.safe_dump(data, sort_keys=False))
        return path

    def history(self, suffix):
        with self.lock:
            return list(self.messages[suffix])

    def put(self, suffix, msg):
        self.bus.put(self.topic(suffix), msg.SerializeToString())

    def sensor(self, q=None, stamp=None):
        self.put("sensor", wave.HandState(holding=True, position_rad=q or [0.] * 22,
                  monotonic_ns=time.monotonic_ns() if stamp is None else stamp))

    def observation(self, phase="standby", epoch=1, q=None, stamp=None):
        msg = arm.RobotObservation(control_state=phase, control_epoch=epoch,
                                  monotonic_ns=time.monotonic_ns() if stamp is None else stamp)
        for value in (q if q is not None else [-.24, -.38, .28, -2.2, .073, 2., .73]):
            msg.joints.add(position=value)
        self.put("state", msg)
        return msg

    def wait(self, condition, tick=None, timeout=8):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if tick:
                tick()
            if condition():
                return
            if self.process.poll() is not None:
                break
            time.sleep(.025)
        raise AssertionError("Timed out:\n" + self.log_path.read_text())

    def ready(self):
        source = self.directory / "session.console.log" if self.console_capture else self.log_path
        self.wait(lambda: source.exists() and "ready, listening" in source.read_text())

    def key(self, key):
        os.write(self.master, key)

    def shutdown(self, ctrl_c=False):
        if self.process.poll() is None:
            if ctrl_c:
                self.key(b"\x03")
            else:
                self.process.send_signal(signal.SIGTERM)
            self.process.wait(timeout=8)

    def close(self):
        try:
            self.shutdown()
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.log.close()
            for sub in self.subscribers:
                sub.undeclare()
            self.bus.close()
            if self.master is not None:
                os.close(self.master)
            os.close(self.slave)
            self.tmp.cleanup()


class SourceTests(unittest.TestCase):
    def test_console_retains_raw_logs_and_real_faults(self):
        noise = "\nControl sourceret:ret0, value:4\n[2026-12-22 23:33:05.972] [warning] [GET_STATUS] slow ok status=1 elapsed=62ms (HOL/IPC risk vs TcpClient timeout)\n"
        raw = noise * 40 + "\n".join([
            "franka: state=standby epoch=1",
            "keyboard_plugin: F2 -> trigger (published) on 'trigger'",
            "franka: state=inference epoch=2",
            "cartesian_input: accepted stamp=10 reason=target_generated delta=[0.001,0,0,0,0,0]",
            "cartesian_input: rejected stamp=11 reason=not_enabled delta=[0.001,0,0,0,0,0]",
            "[2026-12-22 23:33:06.000] [warning] [GET_STATUS] slow ok status=1 elapsed=700ms (HOL/IPC risk vs TcpClient timeout)",
            "[2026-12-22 23:33:07.000] [warning] [GET_STATUS] slow ok status=0 elapsed=62ms (HOL/IPC risk vs TcpClient timeout)",
            "[2026-12-22 23:33:08.000] [error] TcpClient timeout",
            "wave hold_current: Wave lost SDK control source",
            "franka: control stopped: hardware fault",
            "unrecognized warning must remain visible",
            "framework: stopping plugins...",
            "ERROR zenoh::api::admin: Unable to publish transport event: session closed",
            "ERROR zenoh::api::admin: Unable to publish transport event: session closed",
            "unknown shutdown error must remain visible",
        ]) + "\n"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "console.log"
            process = subprocess.run([sys.executable, str(ROOT / "scripts/franka_wave_console.py"),
                                      "--log", str(archive)], input=raw, text=True, capture_output=True, timeout=5)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(archive.read_text(), raw)
            display = process.stdout
            self.assertNotIn("Control sourceret", display)
            self.assertNotIn("status=1 elapsed=62ms", display)
            self.assertEqual(display.count("[SDK 提示]"), 1)
            self.assertEqual(display.count("重复的会话关闭日志已归档"), 1)
            self.assertIn("unknown shutdown error must remain visible", display)
            for visible in ["已暂停", "F2 已收到", "已启用", "目标已生成", "X +1 mm", "未执行",
                            "elapsed=700ms", "status=0", "TcpClient timeout", "Wave lost SDK control source",
                            "hardware fault", "unrecognized warning must remain visible"]:
                self.assertIn(visible, display)

    def test_probe_result_allows_vendor_shutdown_logs(self):
        self.assertEqual(decode_wave_probe('SDK started\nROBOLAB_WAVE_RESULT {"devices": []}\nSDK stopped\n'), {"devices": []})
        with self.assertRaises(ValueError):
            decode_wave_probe("no result")
    def test_generated_dynamics_matches_pinned_urdf(self):
        generated = extract(ROOT / "assets/wave_w01_right/model.urdf")
        stored = json.loads((ROOT / "assets/wave_w01_right/dynamics.yaml").read_text())
        self.assertEqual(generated, stored)
        self.assertEqual(len(generated["joint_names"]), 22)

    def test_unconfirmed_mount_is_blocked_and_rigid_transform_required(self):
        profile = yaml.safe_load((ROOT / "config/tools/wave_w01_right.yaml").read_text())
        validate_mount(profile)
        profile["mount"]["confirmed"] = False
        with self.assertRaises(ValueError):
            validate_mount(profile)
        profile["mount"] = dict(confirmed=True, evidence="test", flange_T_model=np.eye(4).flatten().tolist())
        validate_mount(profile)
        profile["mount"]["flange_T_model"][0] = -1
        with self.assertRaises(ValueError):
            validate_mount(profile)


class PluginTests(unittest.TestCase):
    def launch(self, **kwargs):
        p = Pipeline(**kwargs)
        self.addCleanup(p.close)
        return p

    def test_console_capture_survives_ctrl_c(self):
        p = self.launch(console_capture=True)
        p.ready()
        p.shutdown(ctrl_c=True)
        self.assertEqual(p.process.returncode, 0, p.log_path.read_text())
        captured = p.directory / "session.console.log"
        deadline = time.monotonic() + 1
        while "main: shutdown complete" not in captured.read_text() and time.monotonic() < deadline:
            time.sleep(.01)  # The console helper may flush after the main process exits.
        self.assertIn("main: shutdown complete", captured.read_text())
        self.assertEqual(termios.tcgetattr(p.slave), p.before)
        self.assertIn("[键盘] 已连接", p.log_path.read_text())

    def test_keyboard_pause_rebase_freshness_and_ctrl_c(self):
        p = self.launch()
        p.ready()
        p.wait(lambda: bool(p.history("pose")), tick=lambda: p.observation())
        # Paused keys must not accumulate. F2 uses the original keyboard mapping.
        p.key(b"wwwwwwwwww")
        time.sleep(.15)
        self.assertEqual(p.history("command"), [])
        self.assertIn("reason=not_enabled", p.log_path.read_text())
        p.key(b"\x1bOQ")
        p.wait(lambda: p.history("trigger") == [b"trigger"])
        q = [-.24, -.38, .28, -2.2, .073, 2., .73]
        def first_step(epoch, measured):
            n = len(p.history("pose"))
            p.wait(lambda: len(p.history("pose")) > n,
                   tick=lambda: p.observation("inference", epoch, measured))
            n = len(p.history("command"))
            p.key(b"w")
            p.wait(lambda: len(p.history("command")) > n)
            cmd = p.history("command")[-1]
            self.assertEqual(cmd.control_epoch, epoch)
            return np.array([j.position for j in cmd.joints])
        first = first_step(2, q)
        p.wait(lambda: "reason=target_generated" in p.log_path.read_text())
        self.assertLess(np.max(abs(first - q)), .01)
        p.observation("standby", 3, q)
        time.sleep(.05)
        p.key(b"wwwwwwwwww")
        time.sleep(.1)
        self.assertEqual(len(p.history("command")), 1)
        same = first_step(4, q)
        np.testing.assert_allclose(first, same, atol=1e-7)
        # A moved measured arm must seed the new target, including joint zero.
        moved = list(q)
        moved[0] += .2
        rebased = first_step(5, moved)
        self.assertLess(np.max(abs(rebased - moved)), .01)
        count = len(p.history("command"))
        last_delta = p.history("dpose")[-1]
        p.put("dpose", last_delta)  # replay in the same epoch
        p.put("dpose", arm.CartesianDPoseCmd(dx=float("nan"), monotonic_ns=time.monotonic_ns()))
        p.put("dpose", arm.CartesianDPoseCmd(dx=.1, monotonic_ns=time.monotonic_ns()))
        p.put("dpose", arm.CartesianDPoseCmd(dx=.001, monotonic_ns=time.monotonic_ns()-400_000_000))
        p.put("dpose", arm.CartesianDPoseCmd(dx=.001, monotonic_ns=time.monotonic_ns()+10_000_000_000))
        time.sleep(.12)
        self.assertEqual(len(p.history("command")), count)
        time.sleep(.32)
        p.key(b"w")
        time.sleep(.08)
        self.assertEqual(len(p.history("command")), count, "stale state must block keys")
        # Older active state must not undo a fresh paused observation.
        p.observation("standby", 6, moved)
        time.sleep(.04)
        p.observation("inference", 5, moved)
        p.key(b"w")
        time.sleep(.08)
        self.assertEqual(len(p.history("command")), count)
        p.shutdown(ctrl_c=True)
        self.assertEqual(p.process.returncode, 0, p.log_path.read_text())
        self.assertEqual(termios.tcgetattr(p.slave), p.before, "Ctrl-C restores terminal")

    def test_hold_ignores_teleop_and_recovers_with_new_payload(self):
        p = self.launch()
        p.ready()
        def holding():
            return p.history("hand") and p.history("hand")[-1].holding
        p.wait(holding, tick=p.sensor)
        first = p.history("hand")[-1]
        self.assertTrue(first.dry_run)
        self.assertEqual(list(first.held_position_rad), [0.] * 22)
        payload = p.history("payload")[-1]
        self.assertAlmostEqual(payload.mass_kg, 1.309765)
        self.assertTrue(payload.mount_confirmed)
        # The hold plugin deliberately has no subscription to JointTarget.
        target = wave.JointTarget(side="right", tracking_valid=True, frame_received_monotonic_ns=time.monotonic_ns())
        target.position_rad["Thumb CMC Flexion/Extension"] = 1
        for _ in range(8):
            p.bus.put(p.topic("right/joint_target"), target.SerializeToString())
            p.sensor()
            time.sleep(.025)
        self.assertEqual(list(p.history("hand")[-1].held_position_rad), [0.] * 22)
        self.assertEqual(p.history("hand")[-1].hold_session, first.hold_session)
        # Sensor silence -> holding false, then re-snapshot with a distinct epoch.
        p.wait(lambda: p.history("hand") and not p.history("hand")[-1].holding, timeout=3)
        flexed = [0.] * 22
        flexed[7] = .4
        p.wait(lambda: holding() and p.history("hand")[-1].hold_session != first.hold_session,
               tick=lambda: p.sensor(flexed))
        self.assertEqual(list(p.history("hand")[-1].held_position_rad), flexed)
        self.assertGreater(np.linalg.norm(np.array(p.history("payload")[-1].flange_com_m) - payload.flange_com_m), 1e-5)
        # Hold error with fresh packets revokes readiness as well as timeout.
        p.sensor([0.] * 22)
        p.wait(lambda: not p.history("hand")[-1].holding, tick=lambda: p.sensor([0.] * 22))
        p.shutdown()
        self.assertEqual(p.process.returncode, 0, p.log_path.read_text())

    def test_initialization_failure_cleans_up(self):
        for options in [dict(bad_mount=True), dict(bad_keyboard=True)]:
            p = self.launch(**options)
            self.assertEqual(p.process.wait(timeout=10), 1, p.log_path.read_text())
            self.assertEqual(termios.tcgetattr(p.slave), p.before)
            self.assertIn("initialize", p.log_path.read_text())

    def test_terminal_hangup_stops_entire_pipeline(self):
        p = self.launch(controlling_terminal=False)
        p.ready()
        # No controlling-terminal SIGHUP: poll(POLLHUP) must end the keyboard
        # worker, and the real framework must then stop the remaining plugins.
        os.close(p.master)
        p.master = None
        self.assertEqual(p.process.wait(timeout=8), 1, p.log_path.read_text())
        self.assertIn("a plugin exited", p.log_path.read_text())
        self.assertIn("all plugins stopped", p.log_path.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
