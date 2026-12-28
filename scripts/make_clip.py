"""Politika video klibi: robotu izleyen kamerayla MP4 uretir.

Kullanim (GPU ortami, scripts/ yoldan cikarmak icin -I):
  MUJOCO_GL=egl python -I scripts/make_clip.py MODEL.pt Strateji --mass 5 \
      --cmd 0.6 0 0 --sec 8 --title "Wide, 5 kg" --out results/klip/x.mp4
Basarisizlik (devrilme / kutu dusurme) olursa klip o ankinde durur, son kare
kirmizi etiketle 1.5 sn tutulur.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from carrygen import carrygen_env_cfg, payload

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("strategy")
p.add_argument("--mass", type=float, default=None)
p.add_argument("--com", type=float, nargs=2, default=[0.0, 0.0])
p.add_argument("--cmd", type=float, nargs=3, default=[0.6, 0.0, 0.0])
p.add_argument("--sec", type=float, default=8.0)
p.add_argument("--push", action="store_true")
p.add_argument("--mu", type=float, default=None)
p.add_argument("--title", default="")
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda")
p.add_argument("--width", type=int, default=1920)
p.add_argument("--height", type=int, default=1080)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--azimuth", type=float, default=135.0)
a = p.parse_args()
dev = a.device


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def fixed_payload(env, env_ids, asset_cfg) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  v = torch.tensor([a.mass, a.com[0], a.com[1]], device=env.device).repeat(len(env_ids), 1)
  payload.set_payload(env, env_ids, v, asset_cfg)


cfg = carrygen_env_cfg(a.strategy, actor_lin_vel=True)
cfg.scene.num_envs = 1
if not a.push:
  cfg.events.pop("push_robot")
if a.mass is not None:
  ev = cfg.events["payload"]
  ev.func = fixed_payload
  ev.params = {"asset_cfg": ev.params["asset_cfg"]}
tw = cfg.commands["twist"]
tw.rel_heading_envs = 0.0
tw.rel_standing_envs = 0.0
tw.rel_forward_envs = 0.0
tw.resampling_time_range = (1e6, 1e6)

torch.manual_seed(a.seed)
base = ManagerBasedRlEnv(cfg, device=dev)
if a.mu is not None:
  mm0 = base.sim.mj_model
  feet = [
    i for i in range(mm0.ngeom)
    if "foot" in (mujoco.mj_id2name(mm0, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
    and "collision" in (mujoco.mj_id2name(mm0, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
  ]
  base.sim.model.geom_friction[:, feet, 0] = a.mu
env = RslRlVecEnvWrapper(base)
task = f"CarryGen-{a.strategy}LV"
runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device=dev)
runner.load(a.ckpt, map_location=dev)
policy = runner.get_inference_policy(device=dev)
term = base.command_manager.get_term("twist")
tm = base.termination_manager

mjm = base.sim.mj_model
mjm.vis.global_.offwidth = max(a.width, 640)
mjm.vis.global_.offheight = max(a.height, 480)
mjd = mujoco.MjData(mjm)
rend = mujoco.Renderer(mjm, a.height, a.width)
opt = mujoco.MjvOption()
for g in range(6):
  opt.geomgroup[g] = 1
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = 3.6
cam.elevation = -12
cam.azimuth = a.azimuth
try:
  font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 50)
  small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
except OSError:
  font = small = ImageFont.load_default()


def frame(label=None, color=(0, 140, 80)):
  mjd.qpos[:] = base.sim.data.qpos[0].cpu().numpy()
  mjd.qvel[:] = base.sim.data.qvel[0].cpu().numpy()
  mujoco.mj_forward(mjm, mjd)
  cam.lookat[:] = [mjd.qpos[0], mjd.qpos[1], 0.75]
  rend.update_scene(mjd, cam, opt)
  img = Image.fromarray(rend.render())
  dr = ImageDraw.Draw(img)
  dr.rectangle([0, 0, a.width, 84], fill=(255, 255, 255))
  dr.text((24, 12), a.title, fill=(20, 20, 20), font=font)
  if label:
    dr.rectangle([0, a.height - 90, a.width, a.height], fill=color)
    dr.text((24, a.height - 74), label, fill=(255, 255, 255), font=font)
  return np.asarray(img)


Path(a.out).parent.mkdir(parents=True, exist_ok=True)
writer = imageio.get_writer(a.out, fps=25, codec="libx264", quality=8, macro_block_size=1)
steps = int(a.sec / 0.02)
status = None
with torch.inference_mode():
  env.reset()
  obs = env.get_observations()
  for t in range(steps):
    term.vel_command_b[:] = torch.tensor(a.cmd, device=dev)
    obs, _, done, _ = env.step(policy(obs))
    if t % 2 == 0:
      writer.append_data(frame())
    if bool(tm.terminated[0]):
      status = "PAYLOAD DROPPED" if bool(tm.get_term("load_dropped")[0]) else "ROBOT FELL"
      break
last = frame(status or "SUCCESS: walked without falling or dropping", (190, 30, 30) if status else (0, 140, 80))
for _ in range(38):
  writer.append_data(last)
writer.close()
print("yazildi:", a.out, "durum:", status or "basarili")
