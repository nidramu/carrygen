#!/bin/bash
# Zor test: komut 1.0 m/s, 20 sn (1000 adim). Cikti: results/zor_<model>_{nopush,push}.csv
cd "$(dirname "$0")/.." || exit 1
export PATH=$PATH
mkdir -p results
for f in models/model_*_s[0-9].pt; do
  n=$(basename "$f" .pt); n=${n#model_}
  strat=${n%_s*}
  task="$(tr '[:lower:]' '[:upper:]' <<< ${strat:0:1})${strat:1}LV"
  for mode in nopush push; do
    flag=""; [ "$mode" = push ] && flag="--push"
    [ -s "results/zor_${n}_${mode}.csv" ] && continue
    python -I scripts/eval.py "$f" --task "$task" $flag --device cuda --reps ${REPS:-100} --vx 1.0 --steps 1000 --out "results/zor_${n}_${mode}.csv" > "results/zor_${n}_${mode}.txt" 2>&1
    echo "bitti: $n $mode"
  done
done
echo ZOR_HEPSI_BITTI
