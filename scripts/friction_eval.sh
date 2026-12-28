#!/bin/bash
# AS3 (basit surum): tum ayak temaslarinin surtunmesi mu. Cikti: results/zemin_<model>_mu<mu>_v<vx>.csv
cd "$(dirname "$0")/.." || exit 1
export PATH=$PATH
for f in models/model_*_s[0-9].pt; do
  n=$(basename "$f" .pt); n=${n#model_}
  strat=${n%_s*}
  task="$(tr '[:lower:]' '[:upper:]' <<< ${strat:0:1})${strat:1}LV"
  for mu in 1.0 0.6 0.3 0.15 0.1 0.05; do
    for cfg in "0.5 500" "1.0 990"; do
      set -- $cfg
      out="results/zemin_${n}_mu${mu}_v$1.csv"
      [ -s "$out" ] && continue
      python -I scripts/eval.py "$f" --task "$task" --device cuda --reps ${REPS:-100} \
        --masses 0,5,10 --com "" --mu $mu --vx $1 --steps $2 --out "$out" > "${out%.csv}.txt" 2>&1
    done
  done
  echo "bitti: $n"
done
echo ZEMIN_HEPSI_BITTI
