"""Komut hizi ile gercek hizi karsilastirir (itmesiz, 32 ortam).
Kullanim: python -I scripts/speed.py MODEL.pt   (-I: scripts/ klasorunu yoldan cikarir)"""
import sys, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from carrygen import carrygen_env_cfg
ckpt = sys.argv[1]
cfg = carrygen_env_cfg("Wide", actor_lin_vel=True)
cfg.scene.num_envs = 32
cfg.events.pop("push_robot")
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"))
runner = load_runner_cls("CarryGen-WideLV")(env, asdict(load_rl_cfg("CarryGen-WideLV")), device="cpu")
runner.load(ckpt, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
u = env.unwrapped
term = u.command_manager.get_term("twist")
robot = u.scene["robot"]
def setcmd():
  term.vel_command_b[:] = torch.tensor(CMD)
  term.is_standing_env[:] = False
for CMD in [(0.5,0,0),(1.0,0,0),(-0.5,0,0),(0,0.3,0),(0,0,0.5),(0,0,-0.5)]:
  with torch.inference_mode():
    env.reset(); obs = env.get_observations()
  alive = torch.ones(32, dtype=torch.bool); vs=[]
  with torch.inference_mode():
    for t in range(400):
      setcmd()
      obs, _, done, _ = env.step(policy(obs))
      if t>=150:
        vs.append(torch.cat([robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]], 1))
      alive &= ~done.bool()
  v = torch.stack(vs).mean(0)
  print(f"komut vx,vy,wz={CMD}: gercek vx={v[:,0].mean():.2f} vy={v[:,1].mean():.2f} wz={v[:,2].mean():.2f}  (std vx {v[:,0].std():.2f}) hayatta {alive.float().mean()*100:.0f}%", flush=True)
