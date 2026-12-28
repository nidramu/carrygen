#!/bin/bash
# Video klipleri (1920x1080). Basliklardaki basari oranlari results/rapor verilerinden (zor/kolay test).
cd "$(dirname "$0")/.." || exit 1
export PATH=$PATH MUJOCO_GL=egl
D=models
c() { # ad model strateji kutle vx vy wz sn seed baslik
  python -I scripts/make_clip.py $D/model_$2_s1.pt $3 --mass $4 --cmd $5 $6 $7 --sec $8 --seed $9 --title "${10}" --out results/klip/$1.mp4 2>&1 | grep -E "yazildi|Error|Traceback"
}
c 01_none_5kg      none   None   5  0.6 0 0 8  0 "Trained without payload | 5 kg payload | success 0-4%"
c 02_fixed_5kg     fixed  Fixed  5  0.6 0 0 8  0 "Trained at 5 kg only | 5 kg payload | success 100%"
c 03_narrow_5kg    narrow Narrow 5  0.6 0 0 8  0 "Trained on 3-7 kg | 5 kg payload | success 100%"
c 04_wide_5kg      wide   Wide   5  0.6 0 0 8  0 "Trained on 0-10 kg | 5 kg payload | success 100%"
c 05_fixed_12kg    fixed  Fixed  12 1.0 0 0 10 0 "Trained at 5 kg only | 12 kg (unseen) | success 2%"
# Narrow 14 kg: basari orani %72 -> temsili (basarili) ornegi icin ilk basarili tohum
for sd in 0 1 2 3 4 5; do
  r=$(c 06_narrow_14kg narrow Narrow 14 1.0 0 0 12 $sd "Trained on 3-7 kg | 14 kg (unseen) | success 70%")
  echo "$r"; echo "$r" | grep -q "basarili" && break
done
c 07_wide_14kg     wide   Wide   14 1.0 0 0 12 0 "Trained on 0-10 kg | 14 kg (unseen) | success 100%"
c 08_turn_none     none   None   0  0 0 0.5 8  0 "Trained without payload | turn command 0.5 rad/s | achieved 0.35"
c 09_turn_wide     wide   Wide   5  0 0 0.5 8  0 "Trained on 0-10 kg | turn command 0.5 rad/s | achieved 0.02"
echo KLIPLER_BITTI
