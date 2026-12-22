#!/usr/bin/env python3
"""Collect startup requirements without changing robot settings or control sources."""
import argparse
from datetime import datetime
import ipaddress
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
from zoneinfo import ZoneInfo
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(argv, timeout=15):
    return subprocess.run(argv, text=True, capture_output=True, timeout=timeout, cwd=ROOT)


def validate_mount(profile):
    mount = profile.get("mount", {})
    values = mount.get("flange_T_model", [])
    if not mount.get("confirmed") or len(values) != 16 or not mount.get("evidence", "").strip():
        raise ValueError("Confirm the measured Panda-flange -> Wave-model transform and document mount.evidence in the tool profile")
    matrix = np.asarray(values, dtype=float).reshape((4, 4), order="F")
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            or abs(np.linalg.det(rotation)-1) > 1e-8):
        raise ValueError("Invalid mount.flange_T_model: expected a rigid column-major transform")


def decode_wave_probe(stdout):
    # The vendor SDK may print shutdown messages after our JSON result.
    marker = "ROBOLAB_WAVE_RESULT "
    rows = [line[len(marker):] for line in stdout.splitlines() if line.startswith(marker)]
    if len(rows) != 1:
        raise ValueError("Wave probe did not emit exactly one structured result")
    return json.loads(rows[0])


def preflight(require_tty=False):
    errors, warnings = [], []
    report = dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), motion_test="not_performed")
    host = yaml.safe_load((ROOT / "config/franka_wave_host.yaml").read_text())
    arm = yaml.safe_load((ROOT / "config/plugins/franka_wave_arm.yaml").read_text())
    profile = yaml.safe_load((ROOT / "config/tools/wave_w01_right.yaml").read_text())
    report["device"] = profile["device"]
    report["mount"] = profile.get("mount", {})
    report["model_revision"] = profile["model_revision"]
    report["kernel"] = os.uname().release
    realtime = Path("/sys/kernel/realtime")
    report["realtime_kernel"] = realtime.is_file() and realtime.read_text().strip() == "1"
    report["rtprio"] = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    if not report["realtime_kernel"]:
        errors.append("Boot the prepared PREEMPT_RT kernel (current: " + report["kernel"] + ")")
    if report["rtprio"] < 99:
        errors.append("Realtime priority limit must be >=99; log in again after system preparation")
    if require_tty and not sys.stdin.isatty():
        errors.append("Keyboard control requires a foreground interactive terminal")
    if os.getenv("ROBO_LAB_ZENOH_MULTICAST_SCOUTING") == "0":
        errors.append("This peer-session bringup requires Zenoh scouting; unset ROBO_LAB_ZENOH_MULTICAST_SCOUTING=0")
    try:
        validate_mount(profile)
    except (ValueError, TypeError) as error:
        errors.append(str(error))
    dynamics_path = (ROOT / "config/tools" / profile["dynamics_file"]).resolve()
    dynamics = json.loads(dynamics_path.read_text())
    if dynamics["revision"] != profile["model_revision"]:
        errors.append("Wave dynamics revision differs from the tool profile")
    report["model_mass_kg"] = sum(link["mass"] for link in dynamics["links"])
    network_ready = {}
    for label, peer, interface, source in (
        ("franka", arm["robot_ip"], host["franka_interface"], host["franka_host_ip"]),
        ("wave", profile["device"]["ip"], host["wave_interface"], str(ipaddress.ip_interface(host["wave_host_cidr"]).ip)),
    ):
        network_ready[label] = False
        try:
            route = json.loads(run(["ip", "-j", "route", "get", peer]).stdout)[0]
            report[label + "_route"] = route
            direct = route.get("dev") == interface and route.get("prefsrc") == source and not route.get("gateway")
            if not direct:
                errors.append(f"{label}: expected a direct {interface} route from {source} to {peer}")
            carrier = (Path("/sys/class/net") / interface / "carrier").read_text().strip() == "1"
            report[label + "_carrier"] = carrier
            if not carrier:
                errors.append(f"{label}: {interface} has no Ethernet carrier; connect/power the device on site")
                continue
            network_ready[label] = direct
            speed = (Path("/sys/class/net") / interface / "speed").read_text().strip()
            report[label + "_link_mbps"] = int(speed)
            if int(speed) < 1000:
                warnings.append(f"{label}: link negotiated {speed} Mbps, expected gigabit")
        except Exception as error:
            errors.append(f"{label} network check failed: {error}")
    for name in ("franka_plugin", "wave_plugin", "cartesian_control_plugin", "keyboard_plugin"):
        library = ROOT / "build/plugins" / ("lib" + name + ".so")
        result = run(["ldd", str(library)]) if library.is_file() else None
        if result is None or result.returncode or "not found" in result.stdout:
            errors.append(f"Missing plugin/dependency: {library}; run scripts/build_franka_wave.sh")
    try:
        if not network_ready["franka"]:
            raise RuntimeError("Skipped: dedicated robot network is unavailable")
        result = run([str(ROOT / "build/apps/franka_wave_check"), arm["robot_ip"], "config/cartesian_control/panda_flange.yaml"])
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        report["franka"] = yaml.safe_load(result.stdout)
        state = report["franka"]
        if not state["empty_end_effector"]:
            errors.append(f"Desk end effector is not empty: m_ee={state['m_ee']} kg, I_ee={state['I_ee']} kg*m^2; both mass and inertia must be zero for this Wave payload profile")
        if state["flange_fk_max_error"] > 1e-6 or state["flange_jacobian_max_error"] > 1e-6:
            errors.append("Configured Panda flange kinematics disagree with the robot model")
        if state["robot_mode"] != 1:
            errors.append(f"Panda is not idle (mode={state['robot_mode']}; 5=user-stopped); release/resolve it on site before launch")
    except Exception as error:
        errors.append("Read-only Franka check: " + str(error))
    try:
        if not network_ready["wave"]:
            raise RuntimeError("Skipped: dedicated hand network is unavailable")
        result = run([sys.executable, str(ROOT / "scripts/wave_probe.py"), "--serial", profile["device"]["serial"], "--read-state"], timeout=20)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout[-1500:])
        report["wave"] = decode_wave_probe(result.stdout)
        device = next(d for d in report["wave"]["devices"] if d["sn"] == profile["device"]["serial"])
        if device["ip"] != profile["device"]["ip"] or device["hand_side"] != 1 or not device["sn"].startswith(("WAVE01", "W01")):
            errors.append("Wave identity/address differs from the W01 right-hand profile")
        fault = device["status"]["fault_code"]
        if fault == 0x0902:
            warnings.append("Wave reports 0x0902: Ethernet link is not 1000 Mbps")
        elif fault == 0x0501:
            errors.append("Wave device warning 0x0501: joint angle limit exceeded; holding control remains blocked")
        elif fault:
            errors.append(f"Wave device fault: {fault:#06x}")
        sample = report["wave"]["feedback"]
        age = sample["collected_monotonic_ns"] - sample["host_monotonic_ns"]
        if not sample["host_monotonic_ns"] or not 0 <= age < 300_000_000:
            errors.append("Wave feedback is stale or lacks a monotonic receive timestamp")
        q = sample["position_rad"]
        if len(q) != 22:
            errors.append("Wave feedback must contain 22 measured joints")
        else:
            for name, v, (lo, hi) in zip(dynamics["joint_names"], q, dynamics["limits"]):
                if not math.isfinite(v) or not lo-1e-4 <= v <= hi+1e-4:
                    errors.append(f"Wave {name}={v:.6f} rad outside model [{lo}, {hi}]; verify posture/calibration on site (no automatic clamping)")
    except Exception as error:
        errors.append("Read-only Wave check: " + str(error))
    report.update(errors=errors, warnings=warnings, ready=not errors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-tty", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "build/franka_wave/preflight.json")
    args = parser.parse_args()
    report = preflight(args.require_tty)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for message in report["warnings"]:
        print("WARN: " + message)
    for message in report["errors"]:
        print("BLOCKED: " + message)
    print("Preflight: " + ("READY" if report["ready"] else "BLOCKED") + "; report=" + str(args.output))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
