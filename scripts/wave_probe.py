#!/usr/bin/env python3
"""Read-only Wave discovery/state collection, or passive Ethernet heartbeat capture."""
import argparse
import ctypes
import json
import socket
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sdk():
    path = ROOT / "third_party/sharpa-wave-sdk"
    ctypes.CDLL(str(path / "lib/libsharpa-wave-sdk.so"), mode=ctypes.RTLD_GLOBAL)
    sys.path.insert(0, str(path / "python"))
    import sharpa
    return sharpa


def heartbeat_source(packet):
    """Return source IPv4 only for Ethernet IPv4 UDP Wave discovery packets."""
    if len(packet) < 42:
        return None
    ether_type = struct.unpack_from("!H", packet, 12)[0]
    offset = 14
    if ether_type == 0x8100:
        if len(packet) < 46:
            return None
        ether_type = struct.unpack_from("!H", packet, 16)[0]
        offset = 18
    if ether_type != 0x0800 or packet[offset] >> 4 != 4 or packet[offset + 9] != 17:
        return None
    ihl = (packet[offset] & 15) * 4
    if ihl < 20 or len(packet) < offset + ihl + 8:
        return None
    if struct.unpack_from("!H", packet, offset + ihl + 2)[0] != 54321:
        return None
    return socket.inet_ntoa(packet[offset + 12:offset + 16])


def sniff(interface, seconds):
    addresses = set()
    with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(3)) as raw:
        raw.bind((interface, 0))
        raw.settimeout(0.5)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                address = heartbeat_source(raw.recv(65536))
                if address:
                    addresses.add(address)
            except socket.timeout:
                pass
    return {"interface": interface, "heartbeat_source_ips": sorted(addresses)}


def discover(seconds=4.0, serial=None, read_state=False):
    sharpa = sdk()
    manager = sharpa.SharpaWaveManager.get_instance()
    time.sleep(seconds)
    devices = [json.loads(d.to_json_string()) for d in manager.get_all_devices()]
    result = {"devices": devices}
    if read_state:
        matches = [d for d in devices if d["sn"] == serial]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one device with serial {serial}, discovered {len(matches)}")
        config = sharpa.SharpaWaveConfig()
        config.disable_tactile = True
        config.disable_sync_time = True
        hand = manager.connect(serial, config)
        try:
            time.sleep(0.15)
            state = hand.get_states()
            error, angles = hand.get_joint_position_rad()
            if error.code:
                raise RuntimeError(error.message)
            result["feedback"] = dict(
                serial=serial, position_rad=list(angles),
                host_monotonic_ns=state.time.host_recv_mono_us * 1000,
                collected_monotonic_ns=time.monotonic_ns(),
                sequence=state.sequence,
                control_source=json.loads(hand.get_device_info_json())["control_source"],
            )
        finally:
            manager.disconnect(serial)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=4)
    parser.add_argument("--serial")
    parser.add_argument("--read-state", action="store_true")
    parser.add_argument("--sniff-interface", help="Passive capture, requires sudo/CAP_NET_RAW; does not change addresses")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seconds <= 0 or (args.read_state and not args.serial):
        parser.error("Positive --seconds and an explicit --serial for --read-state are required")
    result = sniff(args.sniff_interface, args.seconds) if args.sniff_interface else discover(args.seconds, args.serial, args.read_state)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("ROBOLAB_WAVE_RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"Wave read-only probe failed: {error}", file=sys.stderr)
        raise SystemExit(1)
