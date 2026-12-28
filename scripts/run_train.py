"""Bir stratejiyi egitir; yarida kaldiysa son agirliktan devam eder."""

import argparse
import re
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("strategy")  # kayitli CarryGen gorev adi (ornek: WideLV, WideLVYawA)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--log-root", default="logs/rsl_rl")
p.add_argument("--cpu", action="store_true")
a = p.parse_args()

exp = Path(a.log_root) / f"carrygen_{a.strategy.lower()}"
found = [
  (int(re.fullmatch(r"model_(\d+)\.pt", f.name)[1]), f.parent.name, f.name)
  for f in exp.glob(f"*_seed{a.seed}/model_*.pt")
]
cmd = [
  "train", f"CarryGen-{a.strategy}",
  "--env.scene.num-envs", str(a.envs),
  "--agent.seed", str(a.seed),
  "--agent.run-name", f"seed{a.seed}",
  "--log-root", a.log_root,
]
done = 0
if found:
  done, run, ckpt = max(found)
  cmd += ["--agent.resume", "True", "--agent.load-run", run,
          "--agent.load-checkpoint", ckpt]
# Son kayit model_{iters-1}.pt olur.
if done >= a.iters - 1:
  raise SystemExit(f"{a.strategy} seed{a.seed} zaten tamam ({done}).")
cmd += ["--agent.max-iterations", str(a.iters - done)]
if a.cpu:
  cmd += ["--gpu-ids", "None"]
print(" ".join(cmd), flush=True)
raise SystemExit(subprocess.call(cmd))
