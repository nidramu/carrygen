#!/bin/bash
# Pilot V-A ve V-C'yi arka planda baslatir (V-B baska yerde calisirken).
# Izlemek icin: tail -n 3 /content/pilot_A.log /content/pilot_C.log
cd "$(dirname "$0")/.." || exit 1
export MUJOCO_GL=egl
for v in A C; do
  nohup python scripts/train_queue.py \
    --log-root /content/drive/MyDrive/carrygen_logs_pilot \
    --iters 3700 --seeds 1 --strategies Wide --suffix LVYaw$v \
    --print-every 50 > /content/pilot_$v.log 2>&1 &
done
echo basladi
