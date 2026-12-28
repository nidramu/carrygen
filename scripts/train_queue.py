"""Egitim kuyrugu: stratejileri ve tohumlari sirayla egitir, koparsa kaldigi yerden surdurur.

Ornek: python scripts/train_queue.py --log-root /content/drive/MyDrive/carrygen_logs_exp
Durum dosyasi: <log-root>/queue_status.json  (anlik ilerleme)
Tum cikti dosyaya yazilir; ekrana yalnizca kisa durum satirlari basilir.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LIN_MAX, LIN_STAND = 2.0, 0.79  # mukemmel takip / hareketsiz robot (saniyede)

p = argparse.ArgumentParser()
p.add_argument("--log-root", required=True)
p.add_argument("--iters", type=int, default=3000)
p.add_argument("--envs", type=int, default=4096)
p.add_argument("--seeds", default="1,2,3")
p.add_argument("--strategies", default="Wide,None,Fixed,Narrow")
p.add_argument("--suffix", default="LV")
p.add_argument("--cpu", action="store_true")
p.add_argument("--retries", type=int, default=2)
p.add_argument("--print-every", type=int, default=25)
p.add_argument("--worker", type=int, default=-1)  # >=0: paralel isci (train_parallel.py baslatir)
a = p.parse_args()

root = Path(a.log_root)
root.mkdir(parents=True, exist_ok=True)
# Ayni klasorde birden fazla kuyruk calisirsa durum dosyalari carpismasin.
if a.worker >= 0:
  _sname = f"queue_status_{a.suffix}_w{a.worker}.json"
elif a.suffix != "LV":
  _sname = f"queue_status_{a.suffix}.json"
else:
  _sname = "queue_status.json"
status_path = root / _sname
here = Path(__file__).parent
jobs = [(s, int(sd)) for sd in a.seeds.split(",") for s in a.strategies.split(",")]


def latest_ckpt(task: str, seed: int) -> int:
  exp = root / f"carrygen_{task.lower()}"
  best = -1
  for f in exp.glob(f"*_seed{seed}/model_*.pt"):
    m = re.fullmatch(r"model_(\d+)\.pt", f.name)
    if m:
      best = max(best, int(m[1]))
  return best


def claim(name: str) -> bool:
  """Paralel isciler ayni isi almasin diye atomik kilit dosyasi."""
  d = root / "claims"
  d.mkdir(exist_ok=True)
  try:
    os.close(os.open(d / name.replace("/", "_"), os.O_CREAT | os.O_EXCL))
    return True
  except FileExistsError:
    return False


def write_status(state: dict) -> None:
  state["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
  try:  # durum yazimi egitimi asla oldurmesin (Drive gecici hata verebilir)
    tmp = status_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False))
    tmp.replace(status_path)
  except OSError as e:
    print(f"[uyari] durum yazilamadi: {e}", flush=True)


def num(text: str, key: str):
  m = re.search(rf"{re.escape(key)}:\s*(-?[\d.]+)", text)
  return float(m[1]) if m else None


done_list = []
state = {"queue": [f"{s}{a.suffix}/seed{sd}" for s, sd in jobs], "done": done_list}
print(f"Kuyruk: {len(jobs)} is, {a.iters} iterasyon her biri", flush=True)

for strat, seed in jobs:
  task = f"{strat}{a.suffix}"
  name = f"{task}/seed{seed}"
  if latest_ckpt(task, seed) >= a.iters - 1:
    print(f"[atla] {name} zaten tamam", flush=True)
    done_list.append(name)
    continue
  if a.worker >= 0 and not claim(name):
    continue
  for attempt in range(a.retries + 1):
    cmd = [sys.executable, str(here / "run_train.py"), task, "--seed", str(seed),
           "--iters", str(a.iters), "--envs", str(a.envs), "--log-root", str(root)]
    if a.cpu:
      cmd.append("--cpu")
    log_file = root / f"queue_{task}_seed{seed}.log"
    print(f"[basla] {name} (deneme {attempt + 1})", flush=True)
    t0, last_print, it = time.time(), -1, None
    its_t = []
    buf = ""
    with open(log_file, "a") as log:
      proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
      for line in proc.stdout:
        log.write(line)
        buf += line
        if "Learning iteration" in line:
          it = int(re.search(r"iteration (\d+)/", line)[1])
        elif "Iteration time" in line and it is not None:
          ep, std, rew = (num(buf, k) for k in ("Mean episode length", "Mean action std", "Mean reward"))
          _t = num(buf, "Iteration time")
          if _t is not None:
            its_t.append(_t)
          lin = num(buf, "Episode_Reward/track_linear_velocity")
          prog = None
          if lin is not None and ep:
            prog = round((lin / (ep / 1000) - LIN_STAND) / (LIN_MAX - LIN_STAND), 2)
          state["current"] = {"is": name, "iterasyon": it, "bolum_uzunlugu": ep,
                              "action_std": std, "ortalama_odul": rew, "yuruyus_ilerlemesi": prog,
                              "gecen_dk": round((time.time() - t0) / 60, 1)}
          write_status(state)
          if it - last_print >= a.print_every:
            last_print = it
            spd = ""
            if its_t:
              spd = f" sn/it={sum(its_t) / len(its_t):.2f}"
            its_t.clear()
            print(f"  {name} it={it} uzunluk={ep} std={std} odul={rew} ilerleme={prog}{spd}", flush=True)
          buf = ""
    rc = proc.wait()
    if rc == 0:
      break
    print(f"[hata] {name} cikis kodu {rc}", flush=True)
    state.setdefault("hatalar", []).append(f"{name}: kod {rc}")
  else:
    print(f"[vazgec] {name} {a.retries + 1} denemede basarisiz", flush=True)
    write_status(state)
    continue
  done_list.append(name)
  state.pop("current", None)
  write_status(state)
  print(f"[bitti] {name}", flush=True)

print("Kuyruk tamamlandi.", flush=True)
write_status(state)
