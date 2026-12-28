"""Paralel egitim: ayni GPU'da N is ayni anda calisir (her is ayri surec).

Ornek: python scripts/train_parallel.py --workers 3 --log-root /content/drive/MyDrive/carrygen_logs_exp
Kalan secenekler train_queue.py'ye aynen aktarilir (--iters, --seeds, --strategies, --suffix ...).
Koparsa ayni komutu tekrar calistir: biten isler atlanir, yarim kalanlar son kayittan surer.
"""

import argparse
import shutil
import subprocess
import sys
import threading
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--workers", type=int, default=3)
p.add_argument("--log-root", required=True)
p.add_argument("--suffix", default="LV")
a, rest = p.parse_known_args()

# Onceki oturumdan kalan kilitleri temizle: yalnizca BU suffix'in kilitleri
# (ayni klasorde baska bir paralel kuyruk calisiyor olabilir).
for f in (Path(a.log_root) / "claims").glob(f"*{a.suffix}_seed*"):
  f.unlink(missing_ok=True)
here = Path(__file__).parent


def pump(k: int, proc: subprocess.Popen) -> None:
  for line in proc.stdout:
    print(f"[w{k}]{line.rstrip()}", flush=True)


procs = []
for k in range(a.workers):
  cmd = [sys.executable, str(here / "train_queue.py"), "--log-root", a.log_root,
         "--suffix", a.suffix, "--worker", str(k)] + rest
  procs.append(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
threads = [threading.Thread(target=pump, args=(k, q)) for k, q in enumerate(procs)]
for t in threads:
  t.start()
for t in threads:
  t.join()
codes = [q.wait() for q in procs]
print("Paralel kuyruk bitti, cikis kodlari:", codes, flush=True)
raise SystemExit(max(codes))
