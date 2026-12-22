#!/usr/bin/env python3
"""Check installed RT boot artifacts or the running operator session; no robot I/O."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import resource
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def command(argv):
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=15)
        return dict(code=result.returncode, stdout=result.stdout.strip(), stderr=result.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(code=-1, stdout="", stderr=str(error))


def check(kernel, running):
    errors = []
    report = dict(time=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                  mode="running" if running else "installed", target_kernel=kernel,
                  running_kernel=os.uname().release, robot_control_started=False)
    config_path = Path("/boot") / ("config-" + kernel)
    config = config_path.read_text() if config_path.is_file() else ""
    if "CONFIG_PREEMPT_RT=y" not in config:
        errors.append("Target kernel does not have CONFIG_PREEMPT_RT=y")
    for prefix in ("vmlinuz-", "initrd.img-"):
        if not (Path("/boot") / (prefix + kernel)).is_file():
            errors.append("Missing /boot/" + prefix + kernel)
    if not (Path("/lib/modules") / kernel / "build/Makefile").is_file():
        errors.append("Matching kernel headers are missing")
    report["dkms"] = command(["dkms", "status", "-k", kernel])
    if report["dkms"]["code"] or "nvidia/" not in report["dkms"]["stdout"] or ": installed" not in report["dkms"]["stdout"]:
        errors.append("NVIDIA DKMS is not installed for the target kernel")
    modules = {"nvidia", "nvidia_drm", "e1000e", "cdc_ncm", "rt2800usb"}
    interfaces = {}
    for interface in ("eno1", "enxb89de507d2f8", "wlx70f11c26ae69"):
        path = Path("/sys/class/net") / interface
        driver = path / "device/driver/module"
        module = driver.resolve().name if driver.exists() else None
        if module:
            modules.add(module)
        interfaces[interface] = dict(present=path.exists(), module=module,
                                     operstate=(path / "operstate").read_text().strip() if path.exists() else None)
        if running and not path.exists():
            errors.append("Expected network interface missing: " + interface)
    report["interfaces"] = interfaces
    report["modules"] = {}
    for name in sorted(modules):
        info = command(["modinfo", "-k", kernel, "-F", "vermagic", name])
        dependencies = command(["modprobe", "--dry-run", "--show-depends", "--set-version", kernel, name])
        report["modules"][name] = dict(vermagic=info["stdout"], dependencies_ok=dependencies["code"] == 0)
        if info["code"] or not info["stdout"].startswith(kernel + " ") or "preempt_rt" not in info["stdout"] or dependencies["code"]:
            errors.append("Missing/incompatible target kernel module: " + name)
    report["nvidia_smi"] = command(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"])
    if report["nvidia_smi"]["code"]:
        errors.append("NVIDIA GPU query failed in the running kernel")
    rt = Path("/sys/kernel/realtime")
    report["running_preempt_rt"] = rt.is_file() and rt.read_text().strip() == "1"
    report["rtprio"] = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    memlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    report["memlock"] = "unlimited" if memlock == resource.RLIM_INFINITY else memlock
    if running:
        if os.geteuid() == 0:
            errors.append("Run --running as the operator, without sudo, to verify login permissions")
        if report["running_kernel"] != kernel or not report["running_preempt_rt"]:
            errors.append("The selected PREEMPT_RT kernel is not running yet")
        if report["rtprio"] < 99 or memlock != resource.RLIM_INFINITY:
            errors.append("Log out and back in: operator requires rtprio=99 and unlimited memlock")
        report["fifo99"] = command(["chrt", "-f", "99", "/usr/bin/true"])
        if report["fifo99"]["code"]:
            errors.append("The operator cannot start a SCHED_FIFO priority 99 process")
    report["errors"] = errors
    report["passed"] = not errors
    report["runtime_verified"] = running and not errors
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="5.15.0-1032-realtime")
    parser.add_argument("--running", action="store_true", help="Also require an RT boot and fresh operator login")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check(args.kernel, args.running)
    output = args.output or ROOT / "build/franka_wave" / ("realtime-running.json" if args.running else "realtime-installed.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("Target: " + report["target_kernel"] + "; running: " + report["running_kernel"])
    for error in report["errors"]:
        print("BLOCKED: " + error)
    print(("PASS" if report["passed"] else "BLOCKED") + ": " + report["mode"] + "; report=" + str(output))
    if not args.running:
        print("Runtime driver compatibility and scheduling still require an RT boot and --running check.")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
