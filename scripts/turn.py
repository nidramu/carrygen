"""Donus/hiz testi: komut verilen hiz ile gercek hizi karsilastirir (itmesiz).

Kullanim (scripts/ klasorunu yoldan cikarmak icin -I zorunlu):
  python -I scripts/turn.py MODEL.pt Strateji [--mass 5] [--device cuda]
Strateji yalnizca ag/gorev adi icin (ornek: Wide). --mass verilirse her
ortamda kutle sabittir (0 = kutu yok); verilmezse stratejinin kendi dagilimi.

Yon takibi (heading), durma ve yalniz-ileri modlari kapatilir: aksi halde
ortamlarin ~%30'u verilen donus komutunu ezer ve olcum sulanir.
"""

import argparse
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from carrygen import carrygen_env_cfg, payload

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("strategy")
p.add_argument("--mass", type=float, default=None)
p.add_argument("--device", default="cpu")
p.add_argument("--envs", type=int, default=32)
p.add_argument("--steps", type=int, default=400)
p.add_argument("--short", action="store_true", help="3 komut (hizli)")
a = p.parse_args()
dev = a.device
task = f"CarryGen-{a.strategy}LV"


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def fixed_payload(env, env_ids, asset_cfg) -> None:
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  v = torch.tensor([a.mass, 0.0, 0.0], device=env.device).repeat(len(env_ids), 1)
  payload.set_payload(env, env_ids, v, asset_cfg)


cfg = carrygen_env_cfg(a.strategy, actor_lin_vel=True)
cfg.scene.num_envs = a.envs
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

env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=dev))
runner = load_runner_cls(task)(env, asdict(load_rl_cfg(task)), device=dev)
runner.load(a.ckpt, map_location=dev)
policy = runner.get_inference_policy(device=dev)
u = env.unwrapped
term = u.command_manager.get_term("twist")
robot = u.scene["robot"]
cmds = [(0.6, 0, 0.5), (0, 0, 0.5), (0, 0, 1.0)]
if not a.short:
  cmds = [(0.6, 0, 0.5), (0.6, 0, -0.5), (0, 0, 0.5), (0, 0, -0.5), (0, 0, 1.0)]
label = "karisik" if a.mass is None else f"{a.mass:g}kg"
for cmd in cmds:
  term.vel_command_b[:] = torch.tensor(cmd, device=dev)
  with torch.inference_mode():
    env.reset()
    obs = env.get_observations()
    alive = torch.ones(a.envs, dtype=torch.bool, device=dev)
    vs = []
    for t in range(a.steps):
      term.vel_command_b[:] = torch.tensor(cmd, device=dev)
      obs, _, done, _ = env.step(policy(obs))
      if t >= 150:
        vs.append(
          torch.cat(
            [robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]],
            1,
          )
        )
      alive &= ~done.bool()
  v = torch.stack(vs).mean(0)
  print(
    f"[{label}] komut vx,vy,wz={cmd}: gercek vx={v[:, 0].mean():.2f} "
    f"wz={v[:, 2].mean():.2f}  hayatta {alive.float().mean() * 100:.0f}%",
    flush=True,
  )
