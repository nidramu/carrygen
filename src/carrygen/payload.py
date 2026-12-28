"""Tasima kutusu: model, yuk ornekleme, gozlem, surtunme konisi denetimi."""

from __future__ import annotations

import mujoco
import torch

from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

BOX_SIZE = (0.30, 0.25, 0.20)  # m
BOX_POS = (0.25, 0.0, 0.15)  # torso_link cercevesinde kutu merkezi
EMPTY_MASS = 1e-6  # yuksuz kosul (MuJoCo sifir atalet istemiyor)
MU_GRIP = 0.6
VIOLATION_STEPS = 5


def box_inertia(mass: torch.Tensor) -> torch.Tensor:
  """Homojen kutu atalet momentleri, (N,) -> (N, 3)."""
  x, y, z = BOX_SIZE
  k = mass.new_tensor([y * y + z * z, x * x + z * z, x * x + y * y]) / 12.0
  return mass[:, None] * k


def g1_with_box_spec() -> mujoco.MjSpec:
  spec = get_g1_robot_cfg().spec_fn()
  body = spec.body("torso_link").add_body(name="payload", pos=BOX_POS)
  body.explicitinertial = True
  body.mass = EMPTY_MASS
  body.ipos = (0.0, 0.0, 0.0)
  body.inertia = tuple(box_inertia(torch.tensor([EMPTY_MASS]))[0].tolist())
  body.add_geom(
    name="payload_visual",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=tuple(s / 2 for s in BOX_SIZE),
    rgba=(0.8, 0.55, 0.25, 1.0),
    contype=0,
    conaffinity=0,
    mass=0.0,
    group=2,
  )
  body.add_site(name="payload_site")
  spec.add_sensor(
    name="payload_force",
    type=mujoco.mjtSensor.mjSENS_FORCE,
    objtype=mujoco.mjtObj.mjOBJ_SITE,
    objname="payload_site",
  )
  return spec


def _state(env) -> torch.Tensor:
  """(num_envs, 3): kutle, cx, cy."""
  if not hasattr(env, "payload_state"):
    env.payload_state = torch.zeros(env.num_envs, 3, device=env.device)
  return env.payload_state


def set_payload(env, env_ids: torch.Tensor, values: torch.Tensor, asset_cfg) -> None:
  """values: (len(env_ids), 3) = kutle [kg], cx [m], cy [m]."""
  asset = env.scene[asset_cfg.name]
  body = asset.indexing.body_ids[asset_cfg.body_ids]
  mass = values[:, 0].clamp(min=EMPTY_MASS)
  model = env.sim.model
  ids = env_ids[:, None]
  model.body_mass[ids, body] = mass[:, None]
  ipos = torch.zeros(len(env_ids), 1, 3, device=env.device)
  ipos[:, 0, :2] = values[:, 1:]
  model.body_ipos[ids, body] = ipos
  model.body_inertia[ids, body] = box_inertia(mass)[:, None, :]
  _state(env)[env_ids] = values


@requires_model_fields(
  "body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const
)
def sample_payload(env, env_ids, masses, offsets, asset_cfg: SceneEntityCfg) -> None:
  """Her bolum basinda kutle ve agirlik merkezini ayrik kumelerden secer."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)

  def pick(choices):
    c = torch.tensor(choices, dtype=torch.float, device=env.device)
    return c[torch.randint(len(c), (n,), device=env.device)]

  values = torch.stack([pick(masses), pick(offsets), pick(offsets)], dim=1)
  set_payload(env, env_ids, values, asset_cfg)


def payload_params(env) -> torch.Tensor:
  """Ayricalikli gozlem: kutle ve agirlik merkezi kaymasi (1 + 3)."""
  s = _state(env)
  return torch.cat([s, torch.zeros_like(s[:, :1])], dim=1)


def payload_force(env) -> torch.Tensor:
  return env.scene["robot"].data.data.sensordata[:, _force_slice(env)]


def _force_slice(env):
  if not hasattr(env, "payload_force_slice"):
    m = env.sim.mj_model
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "robot/payload_force")
    a = int(m.sensor_adr[i])
    env.payload_force_slice = slice(a, a + 3)
  return env.payload_force_slice


def foot_friction(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  geom = asset.indexing.geom_ids[asset_cfg.geom_ids][0]
  return env.sim.model.geom_friction[:, geom, 0:1].expand(env.num_envs, 1)


class load_dropped:
  """Surtunme konisi kosulu ardisik VIOLATION_STEPS adim bozulursa True."""

  def __init__(self, cfg, env):
    self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def reset(self, env_ids=None):
    self.count[env_ids if env_ids is not None else slice(None)] = 0

  def __call__(self, env, sign: float = 1.0) -> torch.Tensor:
    f = sign * payload_force(env)
    fn, ft = f[:, 2], torch.linalg.norm(f[:, :2], dim=1)
    violated = ((fn <= 0) | (ft > MU_GRIP * fn)) & (_state(env)[:, 0] > 0)
    self.count = torch.where(violated, self.count + 1, 0)
    return self.count >= VIOLATION_STEPS


def drop_penalty(env) -> torch.Tensor:
  return env.termination_manager.terminated.float()  # dusme veya yuk dusurme
