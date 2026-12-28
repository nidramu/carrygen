#!/bin/bash
# Seed 3 modelleri (Narrow bitene kadar tablolara karismasin diye ayri klasore). 100 robot.
cd "$(dirname "$0")/.." || exit 1
export PATH=$PATH
OUT=results/seed3_bekleyen
for f in models/model_*_s3.pt; do
  n=$(basename "$f" .pt); n=${n#model_}
  strat=${n%_s*}
  task="$(tr '[:lower:]' '[:upper:]' <<< ${strat:0:1})${strat:1}LV"
  for mode in nopush push; do
    flag=""; [ "$mode" = push ] && flag="--push"
    [ -s "$OUT/${n}_${mode}.csv" ] || python -I scripts/eval.py "$f" --task "$task" $flag --device cuda --reps 100 --out "$OUT/${n}_${mode}.csv" > "$OUT/${n}_${mode}.txt" 2>&1
    [ -s "$OUT/zor_${n}_${mode}.csv" ] || python -I scripts/eval.py "$f" --task "$task" $flag --device cuda --reps 100 --vx 1.0 --steps 1000 --out "$OUT/zor_${n}_${mode}.csv" > "$OUT/zor_${n}_${mode}.txt" 2>&1
    echo "bitti: $n $mode"
  done
done
echo SEED3_BITTI
