#!/bin/bash
# Teshis: kutu kutlesine gore donus. Cikti: results/diag_<model>_<kutle>.txt
cd "$(dirname "$0")/.." || exit 1
export PATH=$PATH
run() {  # model strateji kutle
  python -I scripts/turn.py models/model_$1.pt $2 --mass $3 --device cuda \
    2>&1 | grep -E "^\[[0-9a-z.]+kg\]|Error|Traceback" > results/diag_$1_$3kg.txt
}
( run wide_s1 Wide 0; run wide_s1 Wide 5; run none_s1 None 0; run fixed_s1 Fixed 5 ) &
( run wide_s2 Wide 0; run wide_s2 Wide 5; run narrow_s1 Narrow 5 ) &
wait
echo TESHIS_BITTI > results/diag_done.txt
