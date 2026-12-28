from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfg import DROP_PENALTY_WEIGHT, STRATEGIES, carrygen_env_cfg

# (gorev adi, strateji, aktor govde hizini gorur mu, basarisizlik cezasi agirligi)
_TASKS = (
  [(n, n, False, DROP_PENALTY_WEIGHT) for n in STRATEGIES]
  # Nihai tasarim: aktor govde dogrusal hizini da gorur ("LV").
  + [(f"{n}LV", n, True, DROP_PENALTY_WEIGHT) for n in STRATEGIES]
  + [("WideLowPen", "Wide", False, -50.0)]
)
# Donus pilotu: V1 = donus odulu std 0.25, V2 = donus komutu +-1.0, V3 = ikisi.
_YAW = {"YawA": (0.25, None), "YawB": (None, 1.0), "YawC": (0.25, 1.0)}
_TASKS += [
  (f"{n}LV{v}", n, True, DROP_PENALTY_WEIGHT, ys, yr)
  for n in STRATEGIES
  for v, (ys, yr) in _YAW.items()
]
for _t in _TASKS:
  _name, _strategy, _lv, _w, *_y = _t
  _ys, _yr = _y if _y else (None, None)
  _rl = unitree_g1_ppo_runner_cfg()
  _rl.experiment_name = f"carrygen_{_name.lower()}"
  _rl.max_iterations = 3000
  _rl.logger = "tensorboard"
  register_mjlab_task(
    task_id=f"CarryGen-{_name}",
    env_cfg=carrygen_env_cfg(
      _strategy, actor_lin_vel=_lv, drop_weight=_w, yaw_std=_ys, yaw_range=_yr
    ),
    play_env_cfg=carrygen_env_cfg(
      _strategy, play=True, actor_lin_vel=_lv, drop_weight=_w, yaw_std=_ys, yaw_range=_yr
    ),
    rl_cfg=_rl,
    runner_cls=VelocityOnPolicyRunner,
  )
