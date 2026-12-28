#!/bin/bash
# Donus pilotlarinin (YawA, YawC) en son kaydini olcer. Colab Terminal'inde:
#   bash /content/carrygen/scripts/turn_pilots.sh
cd "$(dirname "$0")/.." || exit 1
for v in a c; do
  d=$(ls -d /content/drive/MyDrive/carrygen_logs_yaw/carrygen_widelvyaw$v/*_seed1 2>/dev/null | tail -1)
  ck=$(ls "$d"/model_*.pt 2>/dev/null | sort -t_ -k2 -n | tail -1)
  echo "== YAW-$v  kayit: $ck"
  [ -n "$ck" ] && python scripts/turn.py "$ck" Wide 2>&1 | grep komut
done
