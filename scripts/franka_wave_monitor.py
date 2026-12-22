#!/usr/bin/env python3
"""Record bringup telemetry and calculate commissioning measurements; never publish commands."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from google.protobuf.json_format import MessageToDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from robo_lab.proto_gen import franka_pb2 as arm, wave_pb2 as wave

TOPICS = {
    "arm": ("franka/state", arm.RobotObservation),
    "hand": ("wave/right/state", wave.HandState),
    "payload": ("wave/right/tool_payload", wave.ToolPayload),
    "command": ("franka/command", arm.RobotCommand),
    "dpose": ("franka/cartesian_dpose", arm.CartesianDPoseCmd),
    "trigger": ("trigger", None),
    "state_machine": ("franka/state_machine", None),
}


def record(path, ready_file=None, topic_prefix=None):
    import zenoh
    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.set())
    pending = queue.Queue(maxsize=8192)
    dropped = 0
    counts = Counter()
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(kind="session", time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                    monotonic_ns=time.monotonic_ns(), kernel=os.uname().release,
                    commissioning_status="pending_on_site_review", topic_prefix=topic_prefix)
    for name, source in [("tool_profile", ROOT / "config/tools/wave_w01_right.yaml"),
                         ("preflight", ROOT / "build/franka_wave/preflight.json")]:
        if source.is_file():
            metadata[name] = yaml.safe_load(source.read_text())
    with path.open("x", buffering=1) as output, zenoh.open(zenoh.Config()) as bus:
        output.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        subscribers = []
        def save(item):
            output.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            counts[item["kind"]] += 1
        for kind, (topic, message_type) in TOPICS.items():
            def receive(sample, kind=kind, message_type=message_type):
                nonlocal dropped
                item = dict(kind=kind, received_monotonic_ns=time.monotonic_ns())
                try:
                    data = bytes(sample.payload)
                    item["data"] = (MessageToDict(message_type.FromString(data), preserving_proto_field_name=True,
                                                  including_default_value_fields=True)
                                    if message_type else data.decode("utf-8"))
                except Exception as error:
                    item["decode_error"] = str(error)
                try:
                    pending.put_nowait(item)
                except queue.Full:
                    dropped += 1
            subscribers.append(bus.declare_subscriber(topic_prefix + "/" + kind if topic_prefix else topic, receive))
        if ready_file:
            ready_file.write_text(str(path) + "\n")
        print("Telemetry recording: " + str(path), flush=True)
        try:
            while not stopping.is_set():
                try:
                    save(pending.get(timeout=.1))
                except queue.Empty:
                    pass
        finally:
            for subscriber in subscribers:
                subscriber.undeclare()
            while not pending.empty():
                save(pending.get_nowait())
            output.write(json.dumps(dict(kind="end", monotonic_ns=time.monotonic_ns(),
                                          counts=dict(counts), dropped_samples=dropped)) + "\n")
            output.flush()
            os.fsync(output.fileno())
            if ready_file:
                ready_file.unlink(missing_ok=True)
    print(f"Recorded {sum(counts.values())} messages; dropped={dropped}", flush=True)


def stamp(row):
    return int(row.get("data", {}).get("monotonic_ns", row.get("received_monotonic_ns", 0)))


def pose_delta(before, after):
    a, b = before["pose_flange"], after["pose_flange"]
    displacement = [b["pos"].get(axis, 0) - a["pos"].get(axis, 0) for axis in "xyz"]
    qa = np.array([a["rot"].get(axis, 0) for axis in ("w", "x", "y", "z")], dtype=float)
    qb = np.array([b["rot"].get(axis, 0) for axis in ("w", "x", "y", "z")], dtype=float)
    if not np.isfinite(qa).all() or not np.isfinite(qb).all() or min(np.linalg.norm(qa), np.linalg.norm(qb)) < .5:
        raise ValueError("Invalid measured flange quaternion")
    qa /= np.linalg.norm(qa)
    qb /= np.linalg.norm(qb)
    # q_after * conjugate(q_before): rotation vector expressed in robot base.
    scalar = qb[0]*qa[0] + np.dot(qb[1:], qa[1:])
    vector = -qb[0]*qa[1:] + qa[0]*qb[1:] - np.cross(qb[1:], qa[1:])
    if scalar < 0:
        scalar, vector = -scalar, -vector
    norm = np.linalg.norm(vector)
    rotation = vector * (2*math.atan2(norm, scalar)/norm if norm > 1e-12 else 2)
    result = np.r_[displacement, rotation]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite measured pose delta")
    return result.tolist()


def analyze(rows):
    def samples(kind):
        return sorted((r for r in rows if r.get("kind") == kind and isinstance(r.get("data"), dict)), key=stamp)
    states, hands, payloads, keys, commands = [samples(k) for k in ("arm", "hand", "payload", "dpose", "command")]
    counts = Counter(row.get("kind") for row in rows)
    result = dict(commissioning_status="pending_on_site_review", counts=dict(counts),
                  recorded_dry_run=any(r["data"].get("dry_run") for r in hands),
                  load_readbacks=[], key_steps=[], hand_fault_response=[], initial_hold=None)
    for row in rows:
        if row.get("kind") == "end":
            result["dropped_samples"] = row.get("dropped_samples", 0)
    seen = set()
    for row in states:
        state = row["data"]
        session = str(state.get("wave_hold_session", 0))
        if not state.get("wave_load_verified") or session in seen:
            continue
        candidates = [p["data"] for p in payloads if str(p["data"].get("hold_session")) == session and p["data"].get("ready")]
        if not candidates:
            continue
        expected = candidates[0]
        com, inertia = state.get("load_com_m", []), state.get("load_inertia_kg_m2", [])
        matches = (not expected.get("dry_run") and len(com) == 3 and len(inertia) == 9
                   and abs(state.get("load_mass_kg", 0)-expected["mass_kg"]) <= 1e-6
                   and np.allclose(com, expected["flange_com_m"], atol=1e-6, rtol=0)
                   and np.allclose(inertia, expected["inertia_kg_m2"], atol=1e-8, rtol=0)
                   and abs(state.get("end_effector_mass_kg", 0)) <= 1e-9)
        result["load_readbacks"].append(dict(hold_session=session, matches=bool(matches),
                 calculated=expected, readback_mass_kg=state.get("load_mass_kg"),
                 readback_com_m=com, readback_inertia_kg_m2=inertia))
        seen.add(session)
    keys = [k for k in keys if any(k["data"].get(name, 0) != 0 for name in ("dx", "dy", "dz", "droll", "dpitch", "dyaw"))]
    for index, key in enumerate(keys):
        t = stamp(key)
        expected = [key["data"].get(name, 0) for name in ("dx", "dy", "dz", "droll", "dpitch", "dyaw")]
        command = next((c["data"] for c in commands if stamp(c) == t), None)
        entry = dict(monotonic_ns=t, requested_base_delta_m_rad=expected,
                     command_seen=command is not None, measurement_status="insufficient_data")
        result["key_steps"].append(entry)
        if command is None:
            entry["measurement_status"] = "no_joint_command"
            continue
        if index+1 < len(keys) and stamp(keys[index+1])-t < 1_000_000_000:
            entry["measurement_status"] = "overlapping_keys"
            continue
        before = [s for s in states if 0 <= t-stamp(s) < 300_000_000]
        after = [s for s in states if 0 < stamp(s)-t <= 1_000_000_000]
        if not before or not after or stamp(after[-1])-t < 500_000_000:
            continue
        epoch = str(command.get("control_epoch"))
        if any(s["data"].get("control_state") != "inference" or str(s["data"].get("control_epoch")) != epoch for s in [before[-1]] + after):
            entry["measurement_status"] = "interrupted_control_session"
            continue
        try:
            delta = pose_delta(before[-1]["data"], after[-1]["data"])
            entry.update(measurement_status="measured_requires_review", measured_base_delta_m_rad=delta,
                         direction_agrees=[delta[i]*v > 0 if v else None for i, v in enumerate(expected)],
                         interval_s=(stamp(after[-1])-stamp(before[-1]))/1e9)
        except (KeyError, ValueError) as error:
            entry["measurement_status"] = "invalid_pose: " + str(error)
    initial = []
    for row in states:
        state = row["data"]
        if state.get("control_state") == "inference":
            break
        if state.get("control_state") == "standby" and state.get("wave_load_verified"):
            if initial and state.get("control_epoch") != initial[0]["data"].get("control_epoch"):
                break
            initial.append(row)
    if len(initial) > 1:
        try:
            deltas = [pose_delta(initial[0]["data"], row["data"]) for row in initial]
            result["initial_hold"] = dict(duration_s=(stamp(initial[-1])-stamp(initial[0]))/1e9,
                max_translation_from_start_mm=max(np.linalg.norm(d[:3])*1000 for d in deltas),
                max_rotation_from_start_rad=max(np.linalg.norm(d[3:]) for d in deltas),
                first_external_wrench=initial[0]["data"].get("force"),
                last_external_wrench=initial[-1]["data"].get("force"))
        except (ValueError, KeyError):
            pass
    if hands and states and hands[-1]["data"].get("holding") and stamp(states[-1])-stamp(hands[-1]) >= 300_000_000:
        hands.append(dict(kind="hand", data=dict(monotonic_ns=stamp(hands[-1])+300_000_000,
                                                holding=False, detail="feedback_timeout")))
    previous = None
    for row in hands:
        current = row["data"]
        if previous and previous["data"].get("holding"):
            expired = stamp(row)-stamp(previous) >= 300_000_000
            if not current.get("holding") or expired:
                fault_time = min(stamp(row), stamp(previous)+300_000_000)
                paused = next((s for s in states if stamp(s) >= fault_time and s["data"].get("control_state") != "inference"), None)
                result["hand_fault_response"].append(dict(fault_monotonic_ns=fault_time,
                    detail="feedback_gap" if expired else current.get("detail", "holding false"),
                    first_non_active_state_after_ms=(stamp(paused)-fault_time)/1e6 if paused else None))
        previous = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--topic-prefix", help="Isolated telemetry topics for integration tests")
    parser.add_argument("--analyze", type=Path, help="Analyze an existing JSONL instead of recording")
    args = parser.parse_args()
    if args.analyze:
        rows = [json.loads(line) for line in args.analyze.read_text().splitlines() if line.strip()]
        result = analyze(rows)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        print("Measurements saved; on-site review is still required: " + str(args.output))
    else:
        record(args.output, args.ready_file, args.topic_prefix)


if __name__ == "__main__":
    main()
