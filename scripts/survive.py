"""Agirlik dosyasi icin: itmeli / itmesiz ayakta kalma suresi ve yuk kirilimi.
Kullanim: python scripts/survive.py MODEL.pt [Gorev=WideLV] [Strateji=Wide] [lin_vel=1]"""
import sys
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from carrygen import carrygen_env_cfg

ckpt = sys.argv[1]
task = sys.argv[2] if len(sys.argv) > 2 else "WideLV"
strategy = sys.argv[3] if len(sys.argv) > 3 else "Wide"
lin_vel = (sys.argv[4] if len(sys.argv) > 4 else "1") == "1"

for push in (True, False):
  torch.manual_seed(0)
  cfg = carrygen_env_cfg(strategy, actor_lin_vel=lin_vel)
  cfg.scene.num_envs = 64
  if not push:
    cfg.events.pop("push_robot")
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"))
  runner = load_runner_cls(f"CarryGen-{task}")(
    env, asdict(load_rl_cfg(f"CarryGen-{task}")), device="cpu"
  )
  runner.load(ckpt, map_location="cpu")
  policy = runner.get_inference_policy(device="cpu")
  obs = env.get_observations()
  alive = torch.ones(64, dtype=torch.bool)
  length = torch.zeros(64)
  mass = env.unwrapped.payload_state[:, 0].clone()
  with torch.inference_mode():
    for _ in range(500):
      obs, _, done, _ = env.step(policy(obs))
      length += alive.float()
      alive &= ~done.bool()
      if not alive.any():
        break
  print(f"itme={push}: ortalama {length.mean()*0.02:.1f} sn, 10 sn ayakta {alive.float().mean()*100:.0f}%")
  for m in (0.0, 2.5, 5.0, 7.5, 10.0):
    k = mass == m
    if k.any():
      print(f"   m={m:4.1f} kg  n={int(k.sum()):2d}  {length[k].mean()*0.02:.1f} sn")
  env.close()
