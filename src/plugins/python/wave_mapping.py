"""Map MediaPipe's hand-local geometry to named Sharpa Wave position targets."""
import math
import os

import numpy as np
import yaml


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("degenerate hand landmarks")
    return vector / length


def bend(first, second):
    return math.degrees(math.acos(np.clip(unit(first) @ unit(second), -1, 1)))


def hand_angles(points, side):
    p = np.asarray(points, dtype=float)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError("expected 21 finite world landmarks")
    along = unit(p[9] - p[0])
    across = unit(p[5] - p[17] - along * ((p[5] - p[17]) @ along))
    # Anatomical palm normal for the unmirrored camera coordinates. Reflection
    # changes the cross-product sign; flexion toward the palm stays positive.
    palm = unit(np.cross(across, along)) * (1 if side == "right" else -1)
    angles = {}
    for finger, base in zip(("Index", "Middle", "Ring", "Pinky"), (5, 9, 13, 17)):
        proximal, middle, distal = np.diff(p[base:base + 4], axis=0)
        direction = unit(proximal)
        angles[f"{finger} MCP Flexion/Extension"] = math.degrees(
            math.atan2(direction @ palm, np.hypot(direction @ along, direction @ across)))
        # Lateral component of the proximal phalanx. Unlike its planar
        # heading this stays well-defined when the finger curls toward the palm.
        angles[f"{finger} MCP Abduction/Adduction"] = math.degrees(
            math.asin(np.clip(direction @ across, -1, 1)))
        angles[f"{finger} PIP Flexion/Extension"] = bend(proximal, middle)
        angles[f"{finger} DIP Flexion/Extension"] = bend(middle, distal)
    metacarpal, proximal, distal = np.diff(p[1:5], axis=0)
    thumb = unit(metacarpal)
    # Sweep from the radial axis toward the fingers; lift out of the palm plane.
    angles["Thumb CMC Flexion/Extension"] = math.degrees(math.atan2(thumb @ along, thumb @ across))
    angles["Thumb CMC Abduction/Adduction"] = math.degrees(math.asin(np.clip(thumb @ palm, -1, 1)))
    angles["Thumb MCP Flexion/Extension"] = bend(metacarpal, proximal)
    angles["Thumb DIP Flexion/Extension"] = bend(proximal, distal)
    angles["Thumb MCP Abduction/Adduction"] = angles["Pinky CMC Flexion/Extension"] = 0.0
    return angles


class WaveOutput:
    def __init__(self, session, path):
        from robo_lab.proto_gen.wave_pb2 import JointTarget

        config = yaml.safe_load(path.read_text())
        self.message = JointTarget
        self.side = os.environ.get("ROBOLAB_WAVE_SIDE", config["side"])
        self.swap = config["swap_handedness"]
        self.min_score = float(config["min_handedness_score"])
        self.alpha = float(config["smoothing_alpha"])
        self.timeout = float(config["timeout_ms"]) / 1000
        if (self.side not in ("left", "right") or type(self.swap) is not bool
                or not 0 < self.alpha <= 1 or not 0 <= self.min_score <= 1):
            raise ValueError("Invalid Wave tracking configuration")
        self.joints = config["joints"]
        for name, low, high, neutral, gain in self.joints:
            if not low <= neutral <= high or not np.isfinite([low, high, neutral, gain]).all():
                raise ValueError(f"Invalid mapping for {name}")
        self.splay_reference = config.get("splay_reference_deg", {})
        splay_names = {row[0] for row in self.joints if row[0].endswith("Abduction/Adduction")}
        if (not isinstance(self.splay_reference, dict)
                or not self.splay_reference.keys() <= splay_names
                or not all(isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= 90
                           for v in self.splay_reference.values())):
            raise ValueError("Invalid splay_reference_deg")
        prefix = config.get("topic_prefix", "wave")
        self.publisher = session.declare_publisher(f"{prefix}/{self.side}/joint_target")
        self.previous = {}
        self.last_time = 0.0

    def corrected_side(self, label):
        side = label.lower()
        if self.swap:
            return {"left": "right", "right": "left"}.get(side, "")
        return side

    def publish(self, result):
        target = self.message(side=self.side,
                              frame_received_monotonic_ns=round(result.received_monotonic * 1e9))
        candidates = [h for h in result.hands if self.corrected_side(h.handedness) == self.side]
        angles = None
        if len(candidates) == 1 and candidates[0].score >= self.min_score:
            try:
                angles = hand_angles(candidates[0].world_landmarks, self.side)
            except ValueError:
                pass
        if angles is None or result.received_monotonic - self.last_time >= self.timeout:
            self.previous.clear()
        if angles is not None:
            for name, low, high, neutral, gain in self.joints:
                displacement = angles[name] - self.splay_reference.get(name, 0.0)
                new = math.radians(np.clip(neutral + gain * displacement, low, high))
                old = self.previous.get(name, new)
                self.previous[name] = old + self.alpha * (new - old)
            target.position_rad.update(self.previous)
            target.tracking_valid = True
        self.last_time = result.received_monotonic
        self.publisher.put(target.SerializeToString())
        return f"Wave {self.side}: {'tracking' if target.tracking_valid else 'waiting'}"
