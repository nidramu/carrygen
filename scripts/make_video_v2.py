"""CarryGen tanitim videosu (Ingilizce, <= 3 dk, 1080p, MP4).

Kullanim: python -I scripts/make_video_v2.py [--voice en-US-AndrewNeural] [--only 3,5]
Girdi : results/klip/*.mp4, results/rapor/kutle_zor.png, results/gorsel/g1_*.png
Cikti : results/video/CarryGen_v2.mp4 + CarryGen_v2.srt (sahne dosyalari results/video/sahne_v2/)
v2: gercek ses zamanlamali altyazi (edge-tts SentenceBoundary), SRT, loudnorm -16 LUFS, faststart.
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
SC = V / "sahne_v2"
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


def on_canvas(fig_path, out_name, top=40, height=770):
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
  wrap=26, fs=52,
)
# strateji semasi: egitim kutleleri + herkesin gormedigi gri bolge (altyazi icin alt bosluk birakir)
fig, ax = plt.subplots(figsize=(16, 7.0), dpi=120)
rows = [  # etiket, (alt, ust), egitim noktalari, renk, aciklama
  ("No payload", (0, 0), [0], "#8c8c8c", "trains only at 0 kg"),
  ("Fixed 5 kg", (5, 5), [5], "#d55e00", "trains only at 5 kg"),
  ("Narrow 3-7 kg", (3, 7), [3, 5, 7], "#0072b2", "trains on 3 to 7 kg"),
  ("Wide 0-10 kg", (0, 10), [0, 2.5, 5, 7.5, 10], "#009e73", "trains on 0 to 10 kg"),
]
ax.axvspan(10, 14.6, color="0.88", zorder=0)
ax.axvline(10, color="0.45", ls="--", lw=2, zorder=1)
ax.text(12.3, 1.5, "UNSEEN\nby every strategy\n(above 10 kg)", ha="center", va="center", fontsize=25, fontweight="bold", color="0.25")
for i, (lab, (lo, hi), ms, c, note) in enumerate(rows[::-1]):
  if hi > lo:
    ax.plot([lo, hi], [i, i], color=c, lw=22, alpha=0.28, solid_capstyle="round", zorder=2)
  ax.scatter(ms, [i] * len(ms), s=520, color=c, zorder=3)
  ax.text((lo + hi) / 2 if hi > lo else lo + 0.45, i + 0.36, note, ha="center" if hi > lo else "left", va="center", fontsize=21, color=c, fontweight="bold")
tests = [0, 2.5, 5, 7.5, 10, 12, 14]
ax.scatter(tests, [-0.55] * len(tests), marker="^", s=240, color="black", zorder=3, clip_on=False)
ax.text(-0.7, -0.55, "tested at:", ha="right", va="center", fontsize=21)
ax.set_yticks(range(4))
ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=28)
ax.set_xlim(-0.8, 14.6)
ax.set_ylim(-0.85, 3.65)
ax.set_xticks(tests)
ax.set_xticklabels(["0", "2.5", "5", "7.5", "10", "12", "14"])
ax.tick_params(axis="x", labelsize=24)
ax.set_xlabel("Payload mass (kg): dots = masses seen in training", fontsize=26)
ax.set_title("Four training strategies, same reward and network", fontsize=34, loc="left")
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
fig, ax = plt.subplots(figsize=(16, 7.0), dpi=120)
for k in ("none", "fixed", "narrow", "wide"):
  pts = sorted(data[k])
  ax.errorbar([x[0] for x in pts], [x[1] for x in pts], yerr=[x[2] for x in pts], marker="o", ms=11, lw=4,
              capsize=5, color=eng[k][1], label=eng[k][0])
ax.set_xlabel("Payload mass (kg)", fontsize=26)
ax.set_ylabel("Robots still walking (%)", fontsize=26)
ax.tick_params(labelsize=22)
ax.set_ylim(-3, 105)
ax.grid(alpha=0.3)
ax.axvspan(10, 14.6, color="0.92", zorder=0)
ax.text(12.3, 60, "unseen\nby all", ha="center", va="center", fontsize=22, color="0.35")
ax.legend(fontsize=22, loc="center", bbox_to_anchor=(0.5, 0.5))
ax.set_title("Robots still walking after 20 s at 1.0 m/s (mean of two seeds)", fontsize=32, loc="left")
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
  dict(ad="04_demo5", vis=[("clip", C("01_none_5kg.mp4"), 0, 6, (0, None)), ("clip", C("04_wide_5kg.mp4"), 0, 6)],
       metin="At five kilograms, the policy trained without a payload drops the box within seconds. "
             "The wide range policy carries it without trouble."),
  dict(ad="05_demo_unseen", vis=[("clip", C("05_fixed_12kg.mp4"), 0, 6, (1, "while")), ("clip", C("07_wide_14kg.mp4"), 0, 7)],
       metin="Beyond the training range the differences grow. The fixed policy falls at twelve kilograms, "
             "while the wide range policy still walks at fourteen."),
  dict(ad="05b_agirlik_merkezi", vis=[("clip", C("10_none_com.mp4"), 0, 6, (1, None)), ("clip", C("11_wide_com.mp4"), 0, 6)],
       metin="A load can also sit off center. Shifted twelve centimeters forward, a five kilogram box makes the unloaded policy drop it. "
             "The wide range policy keeps walking."),
  dict(ad="06_donus", vis=[("clip", C("08_turn_none.mp4"), 0, 6), ("clip", C("09_turn_wide.mp4"), 0, 6)],
       metin="We also found a side effect. The policy trained without a payload can turn in place. "
             "Policies trained with boxes barely turn at all."),
  dict(ad="07_sonuc", vis=[("img", str(KART / "07_sonuc.png"))],
       metin="Across two training seeds, the wide range strategy kept every robot upright up to fourteen kilograms. "
             "The narrow range held to twelve, the fixed one to ten, and the unloaded policy failed beyond roughly three kilograms."),
  dict(ad="08_sinir", vis=[("img", str(k8))],
       metin="These results come from simulation. The box is rigidly attached rather than gripped, "
             "and policies that carry a load barely turn. Training lasted three thousand iterations, so longer training may change these findings."),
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


def tts_parca(text, wav, vtt):
  """Bir metin parcasini uretir; wav + SentenceBoundary altyazisi (vtt). Servis kopuyorsa tekrar dener."""
  mp3 = Path(str(wav)[:-4] + ".mp3")
  r = None
  for deneme in range(6):
    r = subprocess.run(["edge-tts", "--voice", a.voice, f"--rate={a.rate}", "--text", text,
                        "--write-media", str(mp3), "--write-subtitles", str(vtt)], capture_output=True, text=True)
    if r.returncode == 0 and mp3.exists() and mp3.stat().st_size > 2000 and Path(vtt).exists():
      run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp3), "-ar", "44100", "-ac", "1", str(wav)])
      return
    print(f"  ses parcasi deneme {deneme + 1} basarisiz, bekleniyor", flush=True)
    time.sleep(3 + 3 * deneme)
  raise SystemExit("Ses servisi yanit vermiyor: " + (r.stderr[-300:] if r else ""))


def parse_vtt(path):
  cues = []
  for blk in Path(path).read_text().split("\n\n"):
    ls = [l for l in blk.strip().splitlines() if l.strip()]
    for k, l in enumerate(ls):
      if "-->" in l:
        t1, t2 = [x.strip() for x in l.split("-->")]
        f = lambda t: sum(float(v) * m for v, m in zip(t.replace(",", ".").split(":"), (3600, 60, 1)))
        cues.append([f(t1), f(t2), " ".join(ls[k + 1:])])
        break
  return cues


def dur(path):
  return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]).strip())


def tts(text, base, limit=170):
  """Metni cumle gruplarina bolup uretir (servis uzun metinde kopuyor). Donus: (wav, [(bas, bit, metin)])
  Zamanlar gercek sesten: her parcanin SentenceBoundary zamani + onceki parcalarin olculen suresi."""
  chunks, cur = [], ""
  for sent in split_sentences(text):
    if cur and len(cur) + len(sent) > limit:
      chunks.append(cur)
      cur = sent
    else:
      cur = (cur + " " + sent).strip()
  if cur:
    chunks.append(cur)
  wavs, cues, off = [], [], 0.0
  for n, c in enumerate(chunks):
    wf, vf = Path(f"{base}_p{n}.wav"), Path(f"{base}_p{n}.vtt")
    tts_parca(c, wf, vf)
    d = dur(wf)
    for t1, t2, tx in parse_vtt(vf):
      cues.append([off + t1, off + min(t2, d), tx])
    off += d
    wavs.append(wf)
  lst = Path(f"{base}_ses.txt")
  lst.write_text("".join(f"file '{x.name}'\n" for x in wavs))
  out = Path(f"{base}.wav")
  run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
  for k in range(len(cues) - 1):  # ust uste binmesin
    cues[k][1] = min(cues[k][1], cues[k + 1][0])
  return out, cues


def norm_segment(src, out, kind, start=0, length=None, hold=0.0):
  vf = (f"tpad=stop_mode=clone:stop_duration={hold:.2f}," if hold > 0 else "") + f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:white,fps=25,format=yuv420p"
  if kind == "img":
    run(["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-t", f"{length}", "-i", src, "-vf", vf, "-an", "-c:v", "libx264", "-crf", "18", out])
  else:
    run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start}", "-t", f"{length}", "-i", src, "-vf", vf, "-an", "-c:v", "libx264", "-crf", "18", out])


def srt_time(t):
  ms = int(round(t * 1000))
  return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


LEAD = 0.15  # sahne basinda ses gecikmesi (sn)
MAXC = 112   # altyazi satiri uzunlugu
meta, wavs_all, vids_all, srt, T0 = {}, [], [], [], 0.0
for i, s in enumerate(SAHNELER, 1):
  base = SC / s["ad"]
  cache = SC / f"{s['ad']}_cues.json"
  import hashlib
  h = hashlib.md5((s["metin"] + a.voice + a.rate).encode()).hexdigest()
  wav = Path(f"{base}.wav")
  if cache.exists() and wav.exists() and json.loads(cache.read_text())["h"] == h and not (only and i in only):
    cues = json.loads(cache.read_text())["cues"]
  else:
    wav, cues = tts(s["metin"], str(base))
    cache.write_text(json.dumps({"h": h, "cues": cues}))
  ad = dur(wav)
  total_min = ad + LEAD + 0.8
  segs, vis_total = [], 0.0
  for j, v in enumerate(s["vis"]):
    out = SC / f"{s['ad']}_seg{j}.mp4"
    if v[0] == "img":
      L = max(total_min, 3.0)
      norm_segment(v[1], str(out), "img", length=L)
    else:
      L = min(v[3], dur(v[1]) - v[2])
      hold = 0.0
      if len(v) > 4:  # sahne icinde klibi anlatimdaki bir ana kadar tut (son kare dondurulur)
        ci, ph = v[4]
        t1, t2, tx = cues[ci]
        until = LEAD + (t2 if ph is None else t1 + (t2 - t1) * tx.index(ph) / len(tx))
        hold = max(0.0, until - L)
        L = until
      norm_segment(v[1], str(out), "clip", start=v[2], length=L, hold=hold)
    vis_total += L
    segs.append(out)
  lst = SC / f"{s['ad']}_list.txt"
  lst.write_text("".join(f"file '{x.name}'\n" for x in segs))
  vis = SC / f"{s['ad']}_vis.mp4"
  run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vis)])
  total = max(vis_total, total_min)
  # altyazi satirlari: ses cumle zamanlari; uzun cumleler virgulden bolunur, sure karakter orantili
  dts = []
  for t1, t2, tx in cues:
    if len(tx) <= MAXC:
      dts.append((tx, t1, t2))
      continue
    pieces, cur = [], ""
    for piece in tx.replace(", ", ",|").split("|"):
      if cur and len(cur) + len(piece) > MAXC:
        pieces.append(cur.strip())
        cur = piece
      else:
        cur += " " + piece
    if cur.strip():
      pieces.append(cur.strip())
    n = sum(len(x) for x in pieces)
    t = t1
    for x in pieces:
      d_ = (t2 - t1) * len(x) / n
      dts.append((x, t, t + d_))
      t += d_
  is_clip = s["vis"][0][0] == "clip"
  ybot = H - (150 if is_clip else 70)  # altyazi kutusunun alt kenari: klipte alt durum cubugunun ustu
  filt = "[0:v]tpad=stop_mode=clone:stop_duration=30"
  for k, (x, ta, tb) in enumerate(dts):
    ta, tb = ta + LEAD, tb + LEAD
    tf = SC / f"{s['ad']}_sub{k}.txt"
    tf.write_text(textwrap.fill(x, 58))
    filt += (
      f",drawtext=fontfile={FONT_B}:textfile={tf}:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.62:boxborderw=14:"
      f"x=(w-text_w)/2:y={ybot}-text_h:enable='between(t,{ta:.2f},{tb:.2f})'"
    )
    srt.append((T0 + ta, T0 + tb, textwrap.fill(x, 58)))
  filt += "[v]"
  out = SC / f"{s['ad']}.mp4"
  run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(vis), "-filter_complex", filt, "-map", "[v]", "-t", f"{total:.2f}",
       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-r", "25", "-an", str(out)])
  aw = SC / f"{s['ad']}_scene.wav"
  run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), "-af", f"adelay={int(LEAD * 1000)}:all=1,apad", "-t", f"{total:.2f}",
       "-ar", "44100", "-ac", "2", str(aw)])
  vids_all.append(out)
  wavs_all.append(aw)
  meta[s["ad"]] = dict(start=round(T0, 2), dur=round(total, 2), cues=[(round(T0 + ta + LEAD, 2), round(T0 + tb + LEAD, 2), x) for x, ta, tb in dts])
  T0 += total
  print(f"sahne {i}: {s['ad']} {total:.1f} sn (ses {ad:.1f})", flush=True)

# srt
(V / "CarryGen_v2.srt").write_text("".join(f"{n}\n{srt_time(a_)} --> {srt_time(b_)}\n{t}\n\n" for n, (a_, b_, t) in enumerate(srt, 1)))
# birlestir: goruntu (copy) + ses (loudnorm iki gecis, -16 LUFS) + faststart
lst = SC / "tum_list.txt"
lst.write_text("".join(f"file '{x.name}'\n" for x in vids_all))
vall = SC / "tum_video.mp4"
run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(vall)])
lst2 = SC / "tum_ses_list.txt"
lst2.write_text("".join(f"file '{x.name}'\n" for x in wavs_all))
aall = SC / "tum_ses.wav"
run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst2), "-c", "copy", str(aall)])
LN = "I=-16:TP=-1.5:LRA=11"
r = subprocess.run(["ffmpeg", "-hide_banner", "-y", "-i", str(aall), "-af", f"loudnorm={LN}:print_format=json", "-f", "null", "-"], capture_output=True, text=True)
js = json.loads(r.stderr[r.stderr.rindex("{"):r.stderr.rindex("}") + 1])
af = (f"loudnorm={LN}:measured_I={js['input_i']}:measured_TP={js['input_tp']}:measured_LRA={js['input_lra']}:"
      f"measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true")
final = V / "CarryGen_v2.mp4"
run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(vall), "-i", str(aall), "-af", af, "-map", "0:v", "-map", "1:a",
     "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart", "-shortest", str(final)])
print("TOPLAM", round(dur(final), 1), "sn ->", final)
(V / "sahne_sureleri_v2.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
