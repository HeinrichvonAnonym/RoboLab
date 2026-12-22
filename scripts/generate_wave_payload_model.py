#!/usr/bin/env python3
"""Extract the pinned official URDF's dynamics into JSON (also valid YAML).

No mesh/ROS runtime is needed. URDF joint axes, origins and inertial rotations
are retained verbatim. The explicit SDK-to-URDF mapping is part of the artifact.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

REVISION = "8007f8aba499373bf6cae0e5c2d8fd10148cae36"
JOINTS = ["right_thumb_" + s for s in ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP")]
for finger in ("index", "middle", "ring", "pinky"):
    if finger == "pinky":
        JOINTS.append("right_pinky_CMC")
    JOINTS.extend(f"right_{finger}_{s}" for s in ("MCP_FE", "MCP_AA", "PIP", "DIP"))


def xyz(node, name="xyz"):
    return [float(v) for v in (node.get(name, "0 0 0") if node is not None else "0 0 0").split()]


def extract(path):
    root = ET.parse(path).getroot()
    links = {n.get("name"): n for n in root.findall("link")}
    edges = {n.find("child").get("link"): n for n in root.findall("joint")}
    roots = set(links) - set(edges)
    if roots != {"right_hand_flange"}:
        raise ValueError(f"Unexpected roots: {roots}")
    actuated = {n.get("name") for n in edges.values() if n.get("type") != "fixed"}
    if actuated != set(JOINTS):
        raise ValueError("URDF no longer matches the 22-joint SDK mapping")
    rows = []
    indices = {}
    limits = [None] * 22
    while len(indices) < len(links):
        before = len(indices)
        for name, link in links.items():
            if name in indices:
                continue
            edge = edges.get(name)
            parent = edge.find("parent").get("link") if edge is not None else None
            if parent is not None and parent not in indices:
                continue
            origin = edge.find("origin") if edge is not None else None
            inertial = link.find("inertial")
            inertial_origin = inertial.find("origin") if inertial is not None else None
            inertia = inertial.find("inertia") if inertial is not None else None
            row = dict(name=name, parent=indices.get(parent, -1), joint_index=-1,
                       xyz=xyz(origin), rpy=xyz(origin, "rpy"), axis=[0, 0, 1],
                       mass=float(inertial.find("mass").get("value")) if inertial is not None else 0,
                       com=xyz(inertial_origin), inertial_rpy=xyz(inertial_origin, "rpy"),
                       inertia=[float(inertia.get(k)) if inertia is not None else 0
                                for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")])
            if edge is not None and edge.get("type") != "fixed":
                if edge.get("type") != "revolute":
                    raise ValueError("Unsupported joint type")
                i = JOINTS.index(edge.get("name"))
                row.update(joint_index=i, axis=xyz(edge.find("axis")))
                limits[i] = [float(edge.find("limit").get(k)) for k in ("lower", "upper")]
            indices[name] = len(rows)
            rows.append(row)
        if before == len(indices):
            raise ValueError("Disconnected or cyclic URDF")
    return dict(revision=REVISION, joint_names=JOINTS, limits=limits, links=rows)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "assets/wave_w01_right"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=root / "model.urdf")
    parser.add_argument("--output", type=Path, default=root / "dynamics.yaml")
    args = parser.parse_args()
    args.output.write_text(json.dumps(extract(args.urdf), indent=2) + "\n")
