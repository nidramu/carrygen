"""Robot tamamen sabitken kutu kuvveti m*g olmali (eklemler kaldirilir)."""

import math

import mujoco
import torch

from carrygen.payload import box_inertia, g1_with_box_spec

for pitch_deg in (0.0, 20.0, 35.0):
  for mass in (2.5, 7.5, 14.0):
    spec = g1_with_box_spec()
    for j in list(spec.joints):
      spec.delete(j)
    for a in list(spec.actuators):
      spec.delete(a)
    for s in list(spec.sensors):
      if s.name != "payload_force":
        spec.delete(s)
    for k in list(spec.keys):
      spec.delete(k)
    half = math.radians(pitch_deg) / 2
    spec.body("pelvis").quat = (math.cos(half), 0.0, math.sin(half), 0.0)
    m = spec.compile()
    bid = m.body("payload").id
    m.body_mass[bid] = mass
    m.body_inertia[bid] = box_inertia(torch.tensor([mass]))[0].numpy()
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)
    mujoco.mj_forward(m, d)
    fx, fy, fz = d.sensordata[:3]
    ratio = math.hypot(fx, fy) / fz
    print(
      f"egim={pitch_deg:4.0f} m={mass:5.1f} mg={mass * 9.81:6.1f} "
      f"|F|={math.sqrt(fx * fx + fy * fy + fz * fz):6.1f} fz={fz:6.1f} ft/fn={ratio:.3f}"
    )
