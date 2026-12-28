"""CarryGen tanitim videosu (Ingilizce, <= 3 dk, 1080p, MP4).

Kullanim: python -I scripts/make_video.py [--voice en-US-AndrewNeural] [--only 3,5]
Girdi : results/klip/*.mp4, results/rapor/kutle_zor.png, results/gorsel/g1_*.png
Cikti : results/video/CarryGen_v1.mp4  (sahne dosyalari results/video/sahne/)
Sesi/ metni degistirmek icin asagidaki SAHNELER listesini duzenle; yalnizca
degisen sahnelerin sesi yeniden uretilir (--only 3,5 ile belirt, yoksa hepsi).
Not: edge-tts metni Microsoft servisine gonderir, bu yuzden anlatim metninde
kisisel bilgi (ad, soyad) YOKTUR; isimler yalnizca ekran kartinda yazar.
"""

import argparse
import json
import subprocess
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(".")
V = ROOT / "results" / "video"
SC = V / "sahne"
KART = V / "kartlar"
for d in (V, SC, KART):
  d.mkdir(parents=True, exist_ok=True)
W, H = 1920, 1080
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
KLIP = ROOT / "results" / "klip"

p = argparse.ArgumentParser()
p.add_argument("--voice", default="en-US-AndrewNeural")
p.add_argument("--rate", default="-4%")
p.add_argument("--only", default="")
a = p.parse_args()
only = {int(x) for x in a.only.split(",") if x}


def font(size, bold=False):
  return ImageFont.truetype(FONT_B if bold else FONT_R, size)


def card(name, title, lines=(), sub=None, imgs=(), bg=(255, 255, 255), wrap=44, fs=54):
  im = Image.new("RGB", (W, H), bg)
  d = ImageDraw.Draw(im)
  d.text((96, 70), title, fill=(20, 40, 80), font=font(76, True))
  d.rectangle([96, 170, 360, 178], fill=(0, 114, 178))
  y = 250
  for ln in lines:
    for k, part in enumerate(textwrap.wrap(ln, wrap)):
      d.text((120, y), ("•  " if k == 0 else "    ") + part, fill=(30, 30, 30), font=font(fs))
      y += int(fs * 1.25)
    y += int(fs * 0.55)
  if sub:
    d.text((96, H - 330), sub, fill=(90, 90, 90), font=font(38))
  for path, xy, size in imgs:
    g = Image.open(path).convert("RGB")
    g.thumbnail(size)
    im.paste(g, xy)
  out = KART / f"{name}.png"
  im.save(out)
  return out


def on_canvas(fig_path, out_name, top=90, height=800):
  """Grafigi 1080p beyaz tuvale ust bolgeye yerlestirir (altyazi icin alt bosluk birakir)."""
  g = Image.open(fig_path).convert("RGB")
  g.thumbnail((W - 80, height))
  c = Image.new("RGB", (W, H), (255, 255, 255))
  c.paste(g, ((W - g.width) // 2, top))
  out = KART / out_name
  c.save(out)
  return out


# ---------------- gorsel kartlar ----------------
k1 = card(
  "01_baslik", "CarryGen",
  lines=("Generalization of humanoid walking under varying payloads",),
  sub="Unitree G1 · reinforcement learning · MuJoCo simulation",
  wrap=34, fs=64,
)
k2 = card(
  "02_problem", "The problem",
  lines=("Boxes differ in weight", "The weight can sit off-center", "A policy knows only the loads it trained on"),
  imgs=[("results/gorsel/g1_yan.png", (1440, 150), (440, 700)), ("results/gorsel/g1_on.png", (1010, 150), (440, 700))],
  wrap=22, fs=52,
)
# strateji semasi (altyazi icin alt bosluk birakir)
fig, ax = plt.subplots(figsize=(16, 6.8), dpi=120)
rows = [
  ("No payload", [0], "#8c8c8c"),
  ("Fixed 5 kg", [5], "#d55e00"),
  ("Narrow 3-7 kg", [3, 5, 7], "#0072b2"),
  ("Wide 0-10 kg", [0, 2.5, 5, 7.5, 10], "#009e73"),
]
for i, (lab, ms, c) in enumerate(rows[::-1]):
  ax.scatter(ms, [i] * len(ms), s=520, color=c, zorder=3)
ax.set_yticks(range(4))
ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=28)
ax.axvspan(10.5, 14.6, color="0.90", zorder=0)
ax.text(12.55, 1.5, "unseen by every\nstrategy", ha="center", va="center", fontsize=24)
ax.set_xlim(-0.8, 14.6)
ax.set_ylim(-0.6, 3.6)
ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14])
ax.tick_params(axis="x", labelsize=24)
ax.set_xlabel("Payload mass in training (dots); tests cover 0-14 kg", fontsize=26)
ax.set_title("Four training strategies, same reward and network", fontsize=36, loc="left")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(KART / "03_metot_fig.png")
plt.close(fig)
on_canvas(KART / "03_metot_fig.png", "03_metot.png")
# sonuc grafigi (Ingilizce, results/rapor/kutle_zor.csv)
import csv
eng = {"none": ("No payload", "#8c8c8c"), "fixed": ("Fixed 5 kg", "#d55e00"),
       "narrow": ("Narrow 3-7 kg", "#0072b2"), "wide": ("Wide 0-10 kg", "#009e73")}
data = {}
for r in csv.DictReader(open("results/rapor/kutle_zor.csv")):
  if r["mod"] == "nopush":
    data.setdefault(r["strateji"], []).append((float(r["kutle_kg"]), float(r["hayatta_ort_%"]), float(r["hayatta_std_%"])))
fig, ax = plt.subplots(figsize=(16, 6.8), dpi=120)
for k in ("none", "fixed", "narrow", "wide"):
  pts = sorted(data[k])
  ax.errorbar([x[0] for x in pts], [x[1] for x in pts], yerr=[x[2] for x in pts], marker="o", ms=11, lw=4,
              capsize=5, color=eng[k][1], label=eng[k][0])
ax.set_xlabel("Payload mass (kg)", fontsize=26)
ax.set_ylabel("Robots still walking (%)", fontsize=26)
ax.tick_params(labelsize=22)
ax.set_ylim(-3, 105)
ax.grid(alpha=0.3)
ax.axvspan(10.5, 14.6, color="0.92", zorder=0)
ax.legend(fontsize=22, loc="center left")
ax.set_title("Unseen loads: 1.0 m/s for 20 s, mean of two seeds", fontsize=32, loc="left")
fig.tight_layout()
fig.savefig(KART / "07_fig.png")
plt.close(fig)
on_canvas(KART / "07_fig.png", "07_sonuc.png")
k8 = card(
  "08_sinir", "Limitations",
  lines=("Simulation only; the box is attached, not gripped", "Loaded policies walk forward and backward but barely turn", "3000 training iterations; two training seeds"),
)
k9 = card(
  "09_kapanis", "CarryGen",
  lines=("Kamil Berk Arı", "Advisor: Asst. Prof. Furkan Çakmak", "Yildiz Technical University · Computer Engineering · BLM3010"),
  sub="The loads seen in training set how far a walking policy generalizes.",
)

C = lambda n: str(KLIP / n)
SAHNELER = [
  dict(ad="01_baslik", vis=[("img", str(k1))],
       metin="CarryGen. How well can a walking humanoid robot handle loads it has never carried?"),
  dict(ad="02_problem", vis=[("img", str(k2))],
       metin="Factories move boxes of every weight, and a load can sit off center, which changes how the robot must balance. "
             "A walking policy learned in simulation only knows the loads it trained on. So what happens with a new one?"),
  dict(ad="03_metot", vis=[("img", str(KART / "03_metot.png"))],
       metin="We trained a Unitree G1 humanoid with reinforcement learning, using four strategies: no payload, a fixed five kilogram box, "
             "a narrow range of three to seven kilograms, and a wide range from zero to ten. Everything else was identical. "
             "Then we tested every policy on loads from zero to fourteen kilograms."),
  dict(ad="04_demo5", vis=[("clip", C("01_none_5kg.mp4"), 0, 6), ("clip", C("04_wide_5kg.mp4"), 0, 6)],
       metin="At five kilograms, the policy trained without a payload drops the box within seconds. "
             "The wide range policy carries it without trouble."),
  dict(ad="05_demo_unseen", vis=[("clip", C("05_fixed_12kg.mp4"), 0, 6), ("clip", C("07_wide_14kg.mp4"), 0, 7)],
       metin="Beyond the training range the differences grow. The fixed policy falls at twelve kilograms, "
             "while the wide range policy still walks at fourteen."),
  dict(ad="06_donus", vis=[("clip", C("08_turn_none.mp4"), 0, 6), ("clip", C("09_turn_wide.mp4"), 0, 6)],
       metin="We also found a side effect. The policy trained without a payload can turn in place. "
             "Policies trained with boxes barely turn at all."),
  dict(ad="07_sonuc", vis=[("img", str(KART / "07_sonuc.png"))],
       metin="Across two training seeds, the wide range strategy kept every robot upright up to fourteen kilograms. "
             "The narrow range held to twelve, the fixed one to ten, and the unloaded policy failed beyond about three."),
  dict(ad="08_sinir", vis=[("img", str(k8))],
       metin="These results come from simulation. The box is rigidly attached rather than gripped, "
             "and policies that carry a load cannot turn. Training lasted three thousand iterations, so longer training may change these findings."),
  dict(ad="09_kapanis", vis=[("img", str(k9))],
       metin="CarryGen shows that the range of loads seen in training sets how far a walking policy generalizes. Thank you for watching."),
]


def run(cmd):
  r = subprocess.run(cmd, capture_output=True, text=True)
  if r.returncode != 0:
    raise SystemExit(f"HATA: {' '.join(map(str, cmd))[:200]}\n{r.stderr[-1500:]}")
  return r.stdout


def split_sentences(t):
  parts, cur = [], ""
  for ch in t:
    cur += ch
    if ch in ".?!" and len(cur) > 25:
      parts.append(cur.strip())
      cur = ""
  if cur.strip():
    parts.append(cur.strip())
  return parts


def tts_parca(text, out):
  for deneme in range(6):
    r = subprocess.run(["edge-tts", "--voice", a.voice, f"--rate={a.rate}", "--text", text, "--write-media", str(out)], capture_output=True, text=True)
    if r.returncode == 0 and Path(out).exists() and Path(out).stat().st_size > 2000:
      return
    print(f"  ses parcasi deneme {deneme + 1} basarisiz, bekleniyor", flush=True)
    time.sleep(3 + 3 * deneme)
  raise SystemExit("Ses servisi yanit vermiyor: " + r.stderr[-300:])


def tts(text, mp3, limit=170):
  """Uzun metinleri cumle gruplarina bolup uretir (servis uzun metinde kopuyor)."""
  chunks, cur = [], ""
  for sent in split_sentences(text):
    if cur and len(cur) + len(sent) > limit:
      chunks.append(cur)
      cur = sent
    else:
      cur = (cur + " " + sent).strip()
  if cur:
    chunks.append(cur)
  if len(chunks) == 1:
    return tts_parca(chunks[0], mp3)
  parts = []
  for n, c in enumerate(chunks):
    pf = Path(str(mp3)[:-4] + f"_p{n}.mp3")
    tts_parca(c, pf)
    parts.append(pf)
  lst = Path(str(mp3)[:-4] + "_ses.txt")
  lst.write_text("".join(f"file '{x.name}'\n" for x in parts))
  run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:a", "libmp3lame", "-q:a", "3", str(mp3)])


def dur(path):
  return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]).strip())


def norm_segment(src, out, kind, start=0, length=None, hold=0.0):
  vf = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:white,fps=25,format=yuv420p"
  if kind == "img":
    run(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-t", f"{length}", "-i", src, "-vf", vf, "-an", "-c:v", "libx264", "-crf", "18", out])
  else:
    run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start}", "-t", f"{length}", "-i", src, "-vf", vf, "-an", "-c:v", "libx264", "-crf", "18", out])


meta = {}
for i, s in enumerate(SAHNELER, 1):
  mp3 = SC / f"{s['ad']}.mp3"
  if (not only or i in only) or not mp3.exists():
    tts(s["metin"], mp3)
  ad = dur(mp3)
  # gorsel parcalari
  segs = []
  vis_total = 0.0
  for j, v in enumerate(s["vis"]):
    out = SC / f"{s['ad']}_seg{j}.mp4"
    if v[0] == "img":
      L = max(ad + 0.8, 3.0)
      norm_segment(v[1], str(out), "img", length=L)
      vis_total += L
    else:
      L = min(v[3], dur(v[1]) - v[2])
      norm_segment(v[1], str(out), "clip", start=v[2], length=L)
      vis_total += L
    segs.append(out)
  lst = SC / f"{s['ad']}_list.txt"
  lst.write_text("".join(f"file '{x.name}'\n" for x in segs))
  vis = SC / f"{s['ad']}_vis.mp4"
  run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vis)])
  total = max(vis_total, ad + 0.8)
  # altyazi: cumle cumle, karakter orantili
  sents = []
  for sent in split_sentences(s["metin"]):
    if len(sent) <= 112:
      sents.append(sent)
      continue
    cur = ""
    for piece in sent.replace(", ", ",|").split("|"):
      if cur and len(cur) + len(piece) > 112:
        sents.append(cur.strip())
        cur = piece
      else:
        cur += " " + piece
    if cur.strip():
      sents.append(cur.strip())
  n_chars = sum(len(x) for x in sents)
  t0, dts = 0.15, []
  for x in sents:
    d_ = ad * len(x) / n_chars
    dts.append((x, t0, t0 + d_))
    t0 += d_
  is_clip = s["vis"][0][0] == "clip"
  y = H - (230 if is_clip else 150)
  filt = "[0:v]tpad=stop_mode=clone:stop_duration=30"
  for k, (x, ta, tb) in enumerate(dts):
    tf = SC / f"{s['ad']}_sub{k}.txt"
    tf.write_text(textwrap.fill(x, 58))
    filt += (
      f",drawtext=fontfile={FONT_B}:textfile={tf}:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.62:boxborderw=14:"
      f"x=(w-text_w)/2:y={y}-(text_h-48):enable='between(t,{ta:.2f},{tb:.2f})'"
    )
  filt += "[v];[1:a]apad[a]"
  out = SC / f"{s['ad']}.mp4"
  run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(vis), "-i", str(mp3), "-filter_complex", filt,
       "-map", "[v]", "-map", "[a]", "-t", f"{total:.2f}", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
       "-r", "25", "-c:a", "aac", "-ar", "44100", "-ac", "2", str(out)])
  meta[s["ad"]] = round(total, 1)
  print(f"sahne {i}: {s['ad']} {total:.1f} sn (ses {ad:.1f})", flush=True)

lst = SC / "tum_list.txt"
lst.write_text("".join(f"file '{s['ad']}.mp4'\n" for s in SAHNELER))
final = V / "CarryGen_v1.mp4"
run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(final)])
print("TOPLAM", round(dur(final), 1), "sn ->", final)
(V / "sahne_sureleri.json").write_text(json.dumps(meta, indent=1))
