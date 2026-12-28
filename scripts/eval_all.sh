#!/bin/bash
# Kullanim: bash scripts/eval_all.sh   (carrygen/ icinden)
# models/model_<strateji>_s<seed>.pt dosyalarinin hepsini degerlendirir.
cd "$(dirname "$0")/.." || exit 1
export PATH=$PATH
mkdir -p results
for f in models/model_*_s[0-9].pt; do
  n=$(basename "$f" .pt); n=${n#model_}
  strat=${n%_s*}
  task="$(tr '[:lower:]' '[:upper:]' <<< ${strat:0:1})${strat:1}LV"
  for mode in nopush push; do
    flag=""; [ "$mode" = push ] && flag="--push"
    [ -s "results/${n}_${mode}.csv" ] && continue
    python -I scripts/eval.py "$f" --task "$task" $flag --device cuda --reps ${REPS:-100} --out "results/${n}_${mode}.csv" > "results/${n}_${mode}.txt" 2>&1
    echo "bitti: $n $mode"
  done
done
echo HEPSI_BITTI
