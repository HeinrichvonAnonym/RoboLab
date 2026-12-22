# W01 right-hand payload dynamics

Source: [Sharpa official model](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/blob/8007f8aba499373bf6cae0e5c2d8fd10148cae36/wave_01/right_sharpa_wave/right_sharpa_wave_with_flange.urdf), revision `8007f8aba499373bf6cae0e5c2d8fd10148cae36`.

`model.urdf`, `LICENSE.txt`, and `NOTICE.txt` are unmodified upstream files.
`dynamics.yaml` is a generated, mesh-free derivative of that URDF; it includes
the explicit 22-joint SDK ordering (SDK Thumb DIP maps to URDF `right_thumb_IP`).
The SDK and URDF use radians. Link mass sum is **1.309765 kg**, including the
model's flange and wrist. The installed hand must match this assembly.

Regenerate from the repository root:

```sh
python3 scripts/generate_wave_payload_model.py
```

The C++ model rotates each inertial tensor into the flange axes, transforms
the link COMs, and applies the parallel-axis theorem about the aggregate COM.
Hand posture is sampled once per holding session. Reconnecting creates a new
session and recomputes the payload before Franka can resume.

The URDF root is `right_hand_flange`; it is **not implicitly Panda frame F**.
The installed transformation must be supplied and confirmed in the tool profile.
Official flange drawings alone do not label the Panda-to-model coordinate axes.
Do not enable hardware with an assumed identity transformation.
