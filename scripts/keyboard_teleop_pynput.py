#!/usr/bin/env python3
"""Publish franka.CartesianDPoseCmd on Zenoh from the keyboard using pynput.

Aligns with the C++ keyboard_plugin: same default YAML
(`config/plugins/keyboard_plugin_config.yaml`), same topic/steps/direction tags
(`keys_mapping`, optional `sequence_mapping` arrow aliases).

Unlike stdin-based plugin, this listens globally (OS permitting) so keys work
while another window has focus.

Requires:
  pip install -r scripts/requirements.txt

From repo root:

  python3 scripts/keyboard_teleop_pynput.py
  python3 scripts/keyboard_teleop_pynput.py -c config/plugins/keyboard_plugin_config.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_DIRECTION_ALIASES = {
    "arrow_up": "up",
    "arrow_down": "down",
    "arrow_left": "left",
    "arrow_right": "right",
    "arrow_up_ss3": "up",
    "arrow_down_ss3": "down",
    "arrow_right_ss3": "right",
    "arrow_left_ss3": "left",
}

_DIR_FIELDS: Dict[str, Tuple[str, float]] = {
    "x_positive": ("dx", 1.0),
    "x_negative": ("dx", -1.0),
    "y_positive": ("dy", 1.0),
    "y_negative": ("dy", -1.0),
    "z_positive": ("dz", 1.0),
    "z_negative": ("dz", -1.0),
    "roll_positive": ("droll", 1.0),
    "roll_negative": ("droll", -1.0),
    "pitch_positive": ("dpitch", 1.0),
    "pitch_negative": ("dpitch", -1.0),
    "yaw_positive": ("dyaw", 1.0),
    "yaw_negative": ("dyaw", -1.0),
}


def _ensure_franka_pb2(repo_root: Path) -> None:
    gen = repo_root / "scripts" / "gen"
    pb2 = gen / "franka_pb2.py"
    proto = repo_root / "proto" / "franka.proto"
    if pb2.is_file():
        return
    gen.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["protoc", "-I", str(repo_root / "proto"), f"--python_out={gen}", str(proto)],
            check=True,
        )
    except FileNotFoundError:
        print(
            "protoc not found. Install protobuf-compiler or run: bash scripts/regen_proto_py.sh",
            file=sys.stderr,
        )
        raise SystemExit(1)
    except subprocess.CalledProcessError:
        print("protoc failed; try: bash scripts/regen_proto_py.sh", file=sys.stderr)
        raise SystemExit(1)


def _load_keyboard_config(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError:
        print("Missing PyYAML: pip install pyyaml", file=sys.stderr)
        raise SystemExit(1)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parse_maps(
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, str], Dict[str, str], str, float, float]:
    cmd_topic = str(cfg.get("cmd_topic", "franka/cartesian_dpose"))
    linear_step = float(cfg.get("linear_step", 0.005))
    angular_step = float(cfg.get("angular_step", 0.02))

    char_to_dir: Dict[str, str] = {}
    raw_keys = cfg.get("keys_mapping") or {}
    if not isinstance(raw_keys, dict):
        raise ValueError("keys_mapping must be a mapping")
    for k_s, dir_s in raw_keys.items():
        k_str = str(k_s)
        dir_str = str(dir_s).strip()
        if not k_str:
            continue
        ch = k_str[0]
        if dir_str not in _DIR_FIELDS:
            raise ValueError(f"unknown direction {dir_str!r} for keys_mapping key {k_str!r}")
        char_to_dir[ch] = dir_str

    alias_to_dir: Dict[str, str] = {}
    seq = cfg.get("sequence_mapping")
    if seq:
        if not isinstance(seq, dict):
            raise ValueError("sequence_mapping must be a mapping")
        for k_s, dir_s in seq.items():
            name = str(k_s).strip()
            dir_str = str(dir_s).strip()
            if name not in _DIRECTION_ALIASES:
                print(
                    f"keyboard_teleop_pynput: skipping sequence_mapping key {name!r} "
                    f"(only arrow aliases arrow_up/down/left/right and _ss3 are supported here)",
                    file=sys.stderr,
                )
                continue
            if dir_str not in _DIR_FIELDS:
                raise ValueError(f"unknown direction {dir_str!r} for sequence {name!r}")
            alias_key = _DIRECTION_ALIASES[name]
            alias_to_dir[alias_key] = dir_str

    return char_to_dir, alias_to_dir, cmd_topic, linear_step, angular_step


def _build_message(direction: str, linear_step: float, angular_step: float, franka_pb2: Any) -> bytes:
    field, sign = _DIR_FIELDS[direction]
    ls = linear_step
    as_ = angular_step
    scale = ls if field in ("dx", "dy", "dz") else as_
    msg = franka_pb2.CartesianDPoseCmd()
    val = sign * scale
    if field == "dx":
        msg.dx = val
    elif field == "dy":
        msg.dy = val
    elif field == "dz":
        msg.dz = val
    elif field == "droll":
        msg.droll = val
    elif field == "dpitch":
        msg.dpitch = val
    elif field == "dyaw":
        msg.dyaw = val
    return msg.SerializeToString()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="YAML path (default: <repo>/config/plugins/keyboard_plugin_config.yaml)",
    )
    parser.add_argument(
        "--connect",
        "-e",
        action="append",
        default=None,
        metavar="ENDPOINT",
        help="Zenoh connect endpoint (repeatable), e.g. tcp/127.0.0.1:7447",
    )
    parser.add_argument(
        "--suppress",
        action="store_true",
        help="pynput suppress=True (keys may not reach other apps; default off)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = args.config or repo_root / "config" / "plugins" / "keyboard_plugin_config.yaml"
    if not cfg_path.is_file():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        return 1

    _ensure_franka_pb2(repo_root)
    sys.path.insert(0, str(repo_root / "scripts" / "gen"))

    try:
        import franka_pb2
    except ImportError as exc:
        print(
            "Could not import franka_pb2 after generation.\n"
            f"  {exc}\n"
            "  Upgrade the Python protobuf package: pip install -U 'protobuf>=5.29' "
            "(see scripts/requirements.txt).",
            file=sys.stderr,
        )
        return 1

    try:
        import zenoh
    except ImportError:
        print("Missing dependency: pip install eclipse-zenoh", file=sys.stderr)
        return 1

    try:
        from pynput import keyboard
    except ImportError:
        print("Missing dependency: pip install pynput", file=sys.stderr)
        return 1

    try:
        cfg = _load_keyboard_config(cfg_path.resolve())
        char_to_dir, alias_to_dir, cmd_topic, linear_step, angular_step = _parse_maps(cfg)
    except (ValueError, OSError) as ex:
        print(f"config error: {ex}", file=sys.stderr)
        return 1

    if not char_to_dir:
        print("keys_mapping produced no character bindings", file=sys.stderr)
        return 1

    key_to_dir: Dict[Any, str] = {}
    for alias, direction in alias_to_dir.items():
        k_attr = getattr(keyboard.Key, alias, None)
        if k_attr is None:
            continue
        key_to_dir[k_attr] = direction

    conf = zenoh.Config()
    if args.connect:
        eps = json.dumps(list(args.connect))
        conf.insert_json5("connect/endpoints", eps)

    def publish_dir(direction: str, label: str) -> None:
        payload = _build_message(direction, linear_step, angular_step, franka_pb2)
        pub.put(payload)
        print(f"keyboard_teleop_pynput: {label} -> {direction} ({len(payload)} bytes) on {cmd_topic!r}")

    try:
        session = zenoh.open(conf)
    except Exception as ex:
        print(f"zenoh open failed: {ex}", file=sys.stderr)
        return 1

    pub = session.declare_publisher(cmd_topic)

    zero = franka_pb2.CartesianDPoseCmd()
    pub.put(zero.SerializeToString())
    print(
        f"keyboard_teleop_pynput: warmup + listening (topic={cmd_topic!r}, "
        f"linear_step={linear_step}, angular_step={angular_step}, "
        f"chars={len(char_to_dir)}, arrows={len(key_to_dir)}); Ctrl-C to exit"
    )

    def on_press(key: Any) -> None:
        direction: Optional[str] = None
        label: str = ""
        if hasattr(key, "char") and key.char is not None:
            ch = key.char
            direction = char_to_dir.get(ch)
            if direction:
                label = repr(ch)
        if direction is None and key in key_to_dir:
            direction = key_to_dir[key]
            label = str(key)
        if direction:
            publish_dir(direction, label)

    listener = keyboard.Listener(on_press=on_press, suppress=args.suppress)
    listener.start()
    try:
        listener.join()
    except KeyboardInterrupt:
        print("\nkeyboard_teleop_pynput: stopping")
    finally:
        listener.stop()
        try:
            session.close()
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
