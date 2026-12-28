"""Nihai degerlendirme: kutle ve agirlik merkezi taramasi (egitim araligi disi dahil).

Kullanim (scripts/ klasorunu yoldan cikarmak icin -I zorunlu):
  python -I scripts/eval.py MODEL.pt --out sonuc.csv [--push] [--vx 0.5] [--reps 8]

Her kosul (kutle, cx, cy) icin `reps` ortam calisir; komut sabit tutulur
(ileri `vx`, yanal ve donus 0). Raporlanan olcutler:
  hayatta   : 10 sn boyunca hicbir sonlanma olmayan ortam orani
  yuk_dusme : ilk sonlanma nedeni load_dropped olan oran
  dusme     : ilk sonlanma nedeni fell_over (veya baska) olan oran
  vx        : hayatta kaldigi surece (ilk 3 sn haric) ortalama gercek ileri hiz;
              ortamlarin <%50'si hayattaysa bos birakilir (anlamsiz olurdu)
Bos kutle (0 kg) icin yuk_dusme tanim geregi 0'dir (kontrol kutle > 0 ister).
"""

import argparse
import csv
from dataclasses import asdict

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

from carrygen import carrygen_env_cfg, payload

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("--task", default="WideLV")  # yalnizca aginin mimarisi icin
p.add_argument("--out", default="")
p.add_argument("--push", action="store_true")
p.add_argument("--vx", type=float, default=0.5)
p.add_argument("--reps", type=int, default=8)
p.add_argument("--steps", type=int, default=500)  # 500 adim = 10 sn
p.add_argument("--masses", default="0,2.5,5,7.5,10,12,14")
p.add_argument("--com", default="-0.12,-0.08,0,0.08,0.12")  # 5 kg'da taranir
p.add_argument("--com-mass", type=float, default=5.0)
p.add_argument("--device", default="cpu")
p.add_argument("--mu", type=float, default=None)  # AS3: tum ayak temaslarinin surtunmesi
a = p.parse_args()
dev = a.device

masses = [float(x) for x in a.masses.split(",")]
coms = [float(x) for x in a.com.split(",") if x.strip()]
conds = [("kutle", m, 0.0, 0.0) for m in masses]
conds += [("cx", a.com_mass, c, 0.0) for c in coms if c != 0.0]
conds += [("cy", a.com_mass, 0.0, c) for c in coms if c != 0.0]
n = len(conds) * a.reps
values = torch.tensor(
  [[m, cx, cy] for _, m, cx, cy in conds], device=dev
).repeat_interleave(a.reps, dim=0)


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def fixed_payload(env, env_ids, asset_cfg) -> None:
  """sample_payload yerine: her ortama sabit (kutle, cx, cy) atar."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  payload.set_payload(env, env_ids, env.eval_values[env_ids], asset_cfg)


torch.manual_seed(0)
cfg = carrygen_env_cfg("Wide", actor_lin_vel=True)
cfg.scene.num_envs = n
cfg.events["payload"].func = fixed_payload
cfg.events["payload"].params = {"asset_cfg": cfg.events["payload"].params["asset_cfg"]}
if not a.push:
  cfg.events.pop("push_robot")
# Yon takibi/durma/yalniz-ileri modlari komutu ezmesin.
tw = cfg.commands["twist"]
tw.rel_heading_envs = 0.0
tw.rel_standing_envs = 0.0
tw.rel_forward_envs = 0.0
tw.resampling_time_range = (1e6, 1e6)
base = ManagerBasedRlEnv(cfg, device=dev)
base.eval_values = values
if a.mu is not None:
  # Ayak geometrilerinin onceligi zeminden yuksek: temas surtunmesi ayagin degeri.
  import mujoco
  mm = base.sim.mj_model
  feet = [
    i for i in range(mm.ngeom)
    if "foot" in (mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
    and "collision" in (mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, i) or "")
  ]
  base.sim.model.geom_friction[:, feet, 0] = a.mu
  print(f"AS3: {len(feet)} ayak geometrisinde surtunme = {a.mu}", flush=True)
env = RslRlVecEnvWrapper(base)
runner = load_runner_cls(f"CarryGen-{a.task}")(
  env, asdict(load_rl_cfg(f"CarryGen-{a.task}")), device=dev
)
runner.load(a.ckpt, map_location=dev)
policy = runner.get_inference_policy(device=dev)

term = base.command_manager.get_term("twist")
robot = base.scene["robot"]
tm = base.termination_manager
cmd = torch.tensor([a.vx, 0.0, 0.0], device=dev)

with torch.inference_mode():
  env.reset()
  obs = env.get_observations()
  assert torch.allclose(base.payload_state, values), "yuk atanamadi"
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  drop = torch.zeros(n, dtype=torch.bool, device=dev)
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  vsum = torch.zeros(n, device=dev)
  vcnt = torch.zeros(n, device=dev)
  for t in range(a.steps):
    term.vel_command_b[:] = cmd
    term.is_standing_env[:] = False
    obs, _, done, _ = env.step(policy(obs))
    done = tm.terminated.bool().clone()  # sure dolmasi (time_out) basarisizlik degil
    new = alive & done
    ld = tm.get_term("load_dropped").bool()
    drop |= new & ld
    fell |= new & ~ld
    alive &= ~done
    if t >= 150:
      vsum += robot.data.root_link_lin_vel_b[:, 0] * alive
      vcnt += alive.float()

alive, drop, fell, vsum, vcnt = (x.cpu() for x in (alive, drop, fell, vsum, vcnt))
rows = []
for i, (grp, m, cx, cy) in enumerate(conds):
  s = slice(i * a.reps, (i + 1) * a.reps)
  c = vcnt[s].sum()
  rows.append(
    {
      "grup": grp,
      "kutle_kg": m,
      "cx_m": cx,
      "cy_m": cy,
      "n": a.reps,
      "hayatta_%": round(100 * alive[s].float().mean().item(), 1),
      "yuk_dusme_%": round(100 * drop[s].float().mean().item(), 1),
      "dusme_%": round(100 * fell[s].float().mean().item(), 1),
      # Hiz yalnizca ortamlarin en az yarisi 10 sn hayatta kaldiysa raporlanir.
      "vx": round((vsum[s].sum() / c).item(), 3)
      if c > 0 and alive[s].float().mean() >= 0.5
      else "",
    }
  )
print(f"push={a.push} vx_komut={a.vx} adim={a.steps}")
print(f"{'grup':6} {'kg':>5} {'cx':>6} {'cy':>6}  hayatta  yuk_dus  dusme    vx")
for r in rows:
  print(
    f"{r['grup']:6} {r['kutle_kg']:5.1f} {r['cx_m']:6.2f} {r['cy_m']:6.2f}  "
    f"{r['hayatta_%']:6.1f}%  {r['yuk_dusme_%']:6.1f}%  {r['dusme_%']:5.1f}%  {r['vx']}"
  )
if a.out:
  with open(a.out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  print("yazildi:", a.out)
