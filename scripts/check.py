"""Hizli dogrulama: kutu kutlesi, kuvvet algilayicisi, gozlem boyutlari."""

import torch
from mjlab.envs import ManagerBasedRlEnv

from carrygen import carrygen_env_cfg
from carrygen.payload import MU_GRIP, payload_force

cfg = carrygen_env_cfg("Wide", play=True)
cfg.scene.num_envs = 8
env = ManagerBasedRlEnv(cfg, device="cpu")
obs, _ = env.reset()
print("gozlem:", {k: tuple(v.shape) for k, v in obs.items()})
zero = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
for t in range(40):
  obs, rew, term, trunc, _ = env.step(zero)
  if t in (1, 5, 20, 39):
    f = payload_force(env)
    print(f"adim {t}")
    for i in range(4):
      m = env.payload_state[i, 0].item()
      print(f"  m={m:5.1f} mg={m*9.81:6.1f}  F={[round(x,1) for x in f[i].tolist()]}  term={bool(term[i])}")
