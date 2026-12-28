"""mjlab G1 duz zemin hiz takibi gorevinden CarryGen ortami."""

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg

from . import payload

# strateji -> (kutle kumesi [kg], agirlik merkezi kumesi [m])
STRATEGIES = {
  "None": ([0.0], [0.0]),
  "Fixed": ([5.0], [0.0]),
  "Narrow": ([3.0, 5.0, 7.0], [-0.03, 0.0, 0.03]),
  "Wide": ([0.0, 2.5, 5.0, 7.5, 10.0], [-0.08, -0.04, 0.0, 0.04, 0.08]),
}
DROP_PENALTY_WEIGHT = -200.0  # odul dt ile carpilir: olay basina -4


def carrygen_env_cfg(
  strategy: str,
  play: bool = False,
  actor_lin_vel: bool = False,
  drop_weight: float = DROP_PENALTY_WEIGHT,
  yaw_std: float | None = None,
  yaw_range: float | None = None,
):
  """actor_lin_vel=True: deney varyanti, aktor govde dogrusal hizini da gorur."""
  masses, offsets = STRATEGIES[strategy]
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.scene.entities["robot"].spec_fn = payload.g1_with_box_spec

  box = SceneEntityCfg("robot", body_names=("payload",))
  cfg.events["payload"] = EventTermCfg(
    func=payload.sample_payload,
    mode="reset",
    params={"masses": masses, "offsets": offsets, "asset_cfg": box},
  )

  # Aktor yalnizca propriyoseptif; govde dogrusal hizi sadece kritikte kalir.
  if not actor_lin_vel:
    del cfg.observations["actor"].terms["base_lin_vel"]
  critic = cfg.observations["critic"].terms
  critic["payload"] = ObservationTermCfg(func=payload.payload_params)
  critic["friction"] = ObservationTermCfg(
    func=payload.foot_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=("left_foot1_collision",))
    },
  )
  critic["box_force"] = ObservationTermCfg(func=payload.payload_force, scale=0.01)

  cfg.terminations["load_dropped"] = TerminationTermCfg(func=payload.load_dropped)
  cfg.rewards["load_dropped"] = RewardTermCfg(
    func=payload.drop_penalty, weight=drop_weight
  )

  # Hiz mufredati kapali, komut araliklari sabit.
  cfg.curriculum.pop("command_vel", None)
  cfg.commands["twist"].ranges.lin_vel_x = (-1.0, 1.0)
  cfg.commands["twist"].ranges.lin_vel_y = (-0.5, 0.5)
  cfg.commands["twist"].ranges.ang_vel_z = (-0.5, 0.5)

  # Donus pilotu (varsayilan: degisiklik yok). yaw_std: donus takip odulunun
  # std'si (varsayilan 0.707); yaw_range: donus komutu araligi +-rad/s.
  if yaw_std is not None:
    cfg.rewards["track_angular_velocity"].params["std"] = yaw_std
  if yaw_range is not None:
    cfg.commands["twist"].ranges.ang_vel_z = (-yaw_range, yaw_range)
  return cfg
