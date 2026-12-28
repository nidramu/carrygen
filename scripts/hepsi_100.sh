#!/bin/bash
# Seed 1-2 (ve indirilmis tum modeller) icin 100 robotla: kolay, zor, surtunme.
cd "$(dirname "$0")/.." || exit 1
bash scripts/eval_all.sh
bash scripts/hard_eval.sh
bash scripts/friction_eval.sh
echo HEPSI_100_BITTI
