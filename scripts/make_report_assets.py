"""Rapor icin tablo, grafik ve tek-kaynak sayi dosyasi uretir.

Kullanim: python -I scripts/make_report_assets.py
Girdi : results/*.csv (eval.py, hard_eval.sh, friction_eval.sh), results/diag_*.txt
Cikti : results/rapor/ (PNG, CSV, sayilar.json). Tum sayilar buradan alinmali.
"""

import csv
import glob
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5, "figure.titlesize": 9})

R = Path("results")
OUT = R / "rapor"
OUT.mkdir(exist_ok=True)
STRATS = ["none", "fixed", "narrow", "wide"]
LABEL = {"none": "Yüksüz", "fixed": "Sabit (5 kg)", "narrow": "Dar (3–7 kg)", "wide": "Geniş (0–10 kg)"}
COLOR = {"none": "#8c8c8c", "fixed": "#d55e00", "narrow": "#0072b2", "wide": "#009e73"}


def load(prefix, suffix_re):
  """{(strat, mode): {kosul: [(hayatta, yuk, dusme, vx), ...seed basina]}}"""
  d = defaultdict(lambda: defaultdict(list))
  for f in sorted(glob.glob(str(R / f"{prefix}*_s?_*.csv"))):
    name = Path(f).stem[len(prefix):]
    m = re.fullmatch(r"([a-z]+)_s(\d)_(nopush|push)", name)
    if not m:
      continue
    strat, seed, mode = m[1], int(m[2]), m[3]
    for r in csv.DictReader(open(f)):
      k = (r["grup"], float(r["kutle_kg"]), float(r["cx_m"]), float(r["cy_m"]))
      vx = float(r["vx"]) if r["vx"] != "" else None
      d[(strat, mode)][k].append(
        (float(r["hayatta_%"]), float(r["yuk_dusme_%"]), float(r["dusme_%"]), vx, seed)
      )
  return d


def _reps():
  for f in sorted(glob.glob(str(R / "*_s?_nopush.csv"))):
    for r in csv.DictReader(open(f)):
      return int(r["n"])
  return 0


REPS = _reps()


def _reps_f():
  for f in sorted(glob.glob(str(R / "zemin_*.csv"))):
    for r in csv.DictReader(open(f)):
      return int(r["n"])
  return REPS


REPS_F = _reps_f()
easy = load("", "")
hard = load("zor_", "")
facts = {"n_seed": {}, "kolay": {}, "zor": {}}


def mean_std(vals):
  return (st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0.0)


def mass_curve(data, strat, mode):
  keys = sorted(k for k in data[(strat, mode)] if k[0] == "kutle")
  xs = [k[1] for k in keys]
  ms = [mean_std([v[0] for v in data[(strat, mode)][k]]) for k in keys]
  return xs, ms


def crit_threshold(xs, ys):
  """Basari orani ilk kez %50 altina indigi iki nokta arasinda dogrusal ara deger."""
  for i in range(1, len(xs)):
    if ys[i] < 50 <= ys[i - 1]:
      return xs[i - 1] + (ys[i - 1] - 50) / (ys[i - 1] - ys[i]) * (xs[i] - xs[i - 1])
  return None if ys[-1] >= 50 else xs[0]


# ---------------- Kutle taramasi: tablo + grafik + kritik esik ----------------
for tag, data, title in (("kolay", easy, "Kolay test (0,5 m/s, 10 s)"), ("zor", hard, "Zor test (1,0 m/s, 20 s)")):
  fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True)
  rows = []
  for ax, mode in zip(axes, ("nopush", "push")):
    for s in STRATS:
      if (s, mode) not in data:
        continue
      xs, ms = mass_curve(data, s, mode)
      y = [m[0] for m in ms]
      e = [m[1] for m in ms]
      ax.errorbar(xs, y, yerr=e, marker="o", capsize=3, label=LABEL[s], color=COLOR[s])
      mstar = crit_threshold(xs, y)
      facts[tag].setdefault(f"m_kritik_{mode}", {})[s] = None if mstar is None else round(mstar, 2)
      for x, mm in zip(xs, ms):
        rows.append([tag, mode, s, x, round(mm[0], 1), round(mm[1], 1)])
    ax.axvspan(10.0, 14.5, color="0.93", zorder=0)
    ax.set_xlabel("Yük kütlesi (kg)")
    ax.set_title(("İtmesiz" if mode == "nopush" else "İtmeli"))
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
  axes[0].set_ylabel("Hayatta kalma (%)")
  axes[0].legend(fontsize=7.5, loc="center", bbox_to_anchor=(0.62, 0.45), framealpha=0.95)
  fig.suptitle(f"{title} (gri bölge: eğitimde görülen en büyük kütlenin üstü)", fontsize=8)
  fig.tight_layout()
  fig.savefig(OUT / f"kutle_{tag}.png", dpi=300)
  plt.close(fig)
  with open(OUT / f"kutle_{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test", "mod", "strateji", "kutle_kg", "hayatta_ort_%", "hayatta_std_%"])
    w.writerows(rows)

# ---------------- Agirlik merkezi tablosu (5 kg) ----------------
for tag, data in (("kolay", easy), ("zor", hard)):
  rows = []
  for mode in ("nopush", "push"):
    for s in STRATS:
      if (s, mode) not in data:
        continue
      for k, v in sorted(data[(s, mode)].items()):
        if k[0] in ("cx", "cy"):
          ax_ = k[0]
          off = k[2] if ax_ == "cx" else k[3]
          mu, sd = mean_std([x[0] for x in v])
          rows.append([mode, s, ax_, off, round(mu, 1), round(sd, 1)])
  with open(OUT / f"agirlik_merkezi_{tag}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mod", "strateji", "eksen", "kayma_m", "hayatta_ort_%", "hayatta_std_%"])
    w.writerows(rows)

# ---------------- Hiz takibi (yalnizca hayatta kalan kosullar) ----------------
rows = []
for tag, data in (("kolay", easy), ("zor", hard)):
  for s in STRATS:
    if (s, "nopush") not in data:
      continue
    for k, v in sorted(data[(s, "nopush")].items()):
      if k[0] != "kutle":
        continue
      vx = [x[3] for x in v if x[3] is not None]
      if vx and st.mean([x[0] for x in v]) >= 50:  # yalnizca >=%50 hayatta kalan kosullar
        rows.append([tag, s, k[1], round(st.mean(vx), 3), round(st.pstdev(vx) if len(vx) > 1 else 0, 3)])
with open(OUT / "hiz_takibi.csv", "w", newline="") as f:
  w = csv.writer(f)
  w.writerow(["test", "strateji", "kutle_kg", "vx_ort_m/s", "vx_std"])
  w.writerows(rows)

# ---------------- Donus teshisi (diag_*.txt) ----------------
turn = []
for f in sorted(glob.glob(str(R / "diag_*kg.txt"))):
  model = Path(f).stem[5:]
  for line in open(f):
    m = re.search(r"\[(\S+)\] komut vx,vy,wz=\(([^)]*)\): gercek vx=(\S+) wz=(\S+)", line)
    if m:
      cmd = [float(x) for x in m[2].split(",")]
      turn.append([model, m[1], cmd[0], cmd[2], float(m[3]), float(m[4])])
with open(OUT / "donus.csv", "w", newline="") as f:
  w = csv.writer(f)
  w.writerow(["model_kutle", "kutle", "komut_vx", "komut_wz", "gercek_vx", "gercek_wz"])
  w.writerows(turn)
facts["donus_satir_sayisi"] = len(turn)

# ---------------- AS3: surtunme ----------------
fr = defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(str(R / "zemin_*_mu*_v*.csv"))):
  m = re.fullmatch(r"zemin_([a-z]+)_s(\d)_mu([\d.]+)_v([\d.]+)", Path(f).stem)
  if not m:
    continue
  strat, seed, mu, vx = m[1], int(m[2]), float(m[3]), m[4]
  for r in csv.DictReader(open(f)):
    fr[(vx, strat, float(r["kutle_kg"]))][mu].append(float(r["hayatta_%"]))
frows = []
if fr:
  rows = []
  for vx in sorted({k[0] for k in fr}):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6), sharey=True)
    for ax, kg in zip(axes, (0.0, 5.0, 10.0)):
      for s in STRATS:
        key = (vx, s, kg)
        if key not in fr:
          continue
        mus = sorted(fr[key])
        mu_ = [st.mean(fr[key][u]) for u in mus]
        sd_ = [st.pstdev(fr[key][u]) if len(fr[key][u]) > 1 else 0 for u in mus]
        ax.errorbar(mus, mu_, yerr=sd_, marker="o", capsize=3, label=LABEL[s], color=COLOR[s])
        for u, a_, b_ in zip(mus, mu_, sd_):
          rows.append([vx, s, kg, u, round(a_, 1), round(b_, 1)])
      ax.set_xscale("log")
      ax.set_xticks([0.05, 0.15, 0.3, 0.6, 1.0])
      ax.set_xticklabels(["0,05", "0,15", "0,3", "0,6", "1"], fontsize=8)
      ax.minorticks_off()
      ax.set_xlabel("Ayak sürtünme katsayısı µ")
      ax.set_title(f"{kg:g} kg")
      ax.axvspan(0.05, 0.3, color="0.93", zorder=0)
      ax.grid(alpha=0.3)
      ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Hayatta kalma (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle(f"AS3: komut {vx.replace('.', ',')} m/s (gri bölge: eğitim aralığı 0,3–1,2 altı)", fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / f"surtunme_v{vx}.png", dpi=300)
    plt.close(fig)
  frows = rows
  with open(OUT / "surtunme.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["komut_vx", "strateji", "kutle_kg", "mu", "hayatta_ort_%", "hayatta_std_%"])
    w.writerows(rows)

# ---------------- seed sayilari ve tek-kaynak sayilar ----------------
for s in STRATS:
  seeds = sorted({v[4] for v in easy[(s, "nopush")].get(("kutle", 0.0, 0.0, 0.0), [])})
  facts["n_seed"][s] = seeds
facts["bolum_basina_robot"] = REPS

# ---------------- LaTeX tablo parcalari (rapora dogrudan \input) ----------------
# Gerekli paketler: booktabs, amsmath (\pm), babel/turkish. Ondalik ayraci: virgul.
TEX = OUT / "tex"
TEX.mkdir(exist_ok=True)
NAME = {"none": "Yüksüz", "fixed": "Sabit", "narrow": "Dar", "wide": "Geniş"}
NS = sorted({len(v) for v in facts["n_seed"].values()})
NTXT = f"$n={NS[0]}$ tohum" if len(NS) == 1 else f"$n={NS[0]}$--${NS[-1]}$ tohum (stratejiye göre değişir)"
facts["n_tohum_ozet"] = NS


def tr(x, nd=1):
  return f"{x:.{nd}f}".replace(".", ",")


def sgn(x):
  return "$" + f"{x:+.2f}".replace(".", "{,}") + "$"


def mu_s(m_, sd_, bold_sd=True):
  return f"{m_:.0f}" if sd_ < 0.5 else f"{m_:.0f}$\\pm${sd_:.0f}"


def fmt(v):
  m, sd = mean_std([x[0] for x in v])
  return mu_s(m, sd)


def table(name, label, caption, colspec, header, body, small=False):
  L = ["\\begin{table}[H]", "\\centering"]
  if small:
    L.append("\\small")
  L += [f"\\caption{{{caption}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{colspec}}}", "\\toprule", header + " \\\\", "\\midrule"]
  L += body
  L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
  (TEX / name).write_text("\n".join(L) + "\n")


TESTS = (("kolay", easy, "0,5 m/s, 10 s"), ("zor", hard, "1,0 m/s, 20 s"))
TADI = {"kolay": "Kolay", "zor": "Zor"}

# kutle tablolari
for tag, data, cond in TESTS:
  for mode, mad in (("nopush", "itmesiz"), ("push", "itmeli")):
    if ("wide", mode) not in data:
      continue
    masses = sorted({k[1] for k in data[("wide", mode)] if k[0] == "kutle"})
    body = []
    for mk in masses:
      cells = []
      for s in STRATS:
        v = data[(s, mode)].get(("kutle", mk, 0.0, 0.0)) if (s, mode) in data else None
        cells.append(fmt(v) if v else "--")
      body.append(f"{tr(mk) if mk % 1 else f'{mk:.0f}'} & " + " & ".join(cells) + " \\\\")
    nm = f"tablo_kutle_{tag}.tex" if mode == "nopush" else f"tablo_kutle_{tag}_itmeli.tex"
    lb = f"tab:kutle_{tag}" if mode == "nopush" else f"tab:kutle_{tag}_itmeli"
    table(nm, lb, f"{TADI[tag]} test ({cond}, {mad}): yük kütlesine göre hayatta kalma oranı (\\%, ortalama$\\pm$std; {NTXT}; her hücrede {REPS} robot).",
          "rcccc", "Kütle (kg) & " + " & ".join(NAME[s] for s in STRATS), body)


# kritik esik
def mfmt(v):
  return "$>14$" if v is None else tr(v)


body = []
for tag in ("kolay", "zor"):
  for mode, mad in (("nopush", "itmesiz"), ("push", "itmeli")):
    body.append(f"{TADI[tag]} ({mad}) & " + " & ".join(mfmt(facts[tag][f"m_kritik_{mode}"][s]) for s in STRATS) + " \\\\")
table("tablo_kritik_esik.tex", "tab:mkritik",
      f"Kritik yük eşiği $m^*$ (kg): hayatta kalma oranının \\%50 altına indiği kütle ({NTXT} ortalaması üzerinden doğrusal ara değerleme; $>14$: test edilen aralıkta hiç altına inmedi).",
      "lcccc", "Test & " + " & ".join(NAME[s] for s in STRATS), body)

# agirlik merkezi
OFFS = (-0.12, -0.08, 0.08, 0.12)
for tag, data, cond in TESTS:
  body = []
  for mode, mad in (("nopush", "İtmesiz"), ("push", "İtmeli")):
    if not any(m_ == mode for (_, m_) in data):
      continue
    body.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{mad}}}}} \\\\")
    for s in STRATS:
      if (s, mode) not in data:
        continue
      cells = []
      for ax_ in ("cx", "cy"):
        for o in OFFS:
          key = (ax_, 5.0, o if ax_ == "cx" else 0.0, o if ax_ == "cy" else 0.0)
          v = data[(s, mode)].get(key)
          cells.append(fmt(v) if v else "--")
      body.append(f"{NAME[s]} & " + " & ".join(cells) + " \\\\")
  hdr = "Strateji & " + " & ".join("$c_x" + sgn(o)[0:0] + "=" + sgn(o)[1:] for o in OFFS) + " & " + " & ".join("$c_y" + "=" + sgn(o)[1:] for o in OFFS)
  table(f"tablo_agirlik_merkezi_{tag}.tex", f"tab:agm_{tag}",
        f"{TADI[tag]} test ({cond}): 5 kg yükün ağırlık merkezi ofsetine ($c_x$ ileri, $c_y$ yanal; m) göre hayatta kalma oranı (\\%, ortalama$\\pm$std; {NTXT}; her hücrede {REPS} robot).",
        "lcccccccc", hdr, body, small=True)

# hiz takibi
body = []
for tag, data, cond in TESTS:
  masses = sorted({k[1] for k in data[("wide", "nopush")] if k[0] == "kutle"})
  body.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{TADI[tag]} test, komut {cond.split(',')[0]},{cond.split(',')[1].split(' ')[0]} m/s}}}} \\\\")
  for mk in masses:
    cells = []
    for s in STRATS:
      v = data[(s, "nopush")].get(("kutle", mk, 0.0, 0.0), [])
      vx = [x[3] for x in v if x[3] is not None]
      if v and vx and st.mean([x[0] for x in v]) >= 50:
        cells.append(f"{tr(st.mean(vx), 2)}" + ("" if len(vx) < 2 or st.pstdev(vx) < 0.005 else f"$\\pm${tr(st.pstdev(vx), 2)}"))
      else:
        cells.append("--")
    body.append(f"{tr(mk) if mk % 1 else f'{mk:.0f}'} & " + " & ".join(cells) + " \\\\")
table("tablo_hiz_takibi.tex", "tab:hiz",
      f"Hayatta kalan robotların ölçülen ortalama ileri hızı (m/s, ortalama$\\pm$std; {NTXT}); yalnızca hayatta kalma oranı en az \\%50 olan koşullar, diğerleri ``--''.",
      "rcccc", "Kütle (kg) & " + " & ".join(NAME[s] for s in STRATS), body)

# AS3 surtunme tablolari (kismi sonuclara dayanikli)
MUS = sorted({r[3] for r in frows}, reverse=True)
fsum = {"mu_degerleri": MUS, "eksik_hucre": 0, "toplam_hucre": 0, "n_tohum": {}}
for vx in sorted({k[0] for k in fr}):
  body = []
  for s in STRATS:
    for kg in (0.0, 5.0, 10.0):
      key = (vx, s, kg)
      if key not in fr:
        continue
      cells = []
      for u in MUS:
        fsum["toplam_hucre"] += 1
        if u in fr[key]:
          vals = fr[key][u]
          cells.append(mu_s(st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0))
          fsum["n_tohum"].setdefault(s, set()).add(len(vals))
        else:
          cells.append("--")
          fsum["eksik_hucre"] += 1
      body.append(f"{NAME[s]} & {kg:g} & " + " & ".join(cells) + " \\\\")
    body[-1] += " \\addlinespace" if s != STRATS[-1] else ""
  hdr = "Strateji & Kütle (kg) & " + " & ".join("$\\mu=" + tr(u, 2).replace(",", "{,}") + "$" for u in MUS)
  table(f"tablo_surtunme_v{vx}.tex", f"tab:surtunme_v{vx.replace('.', '')}",
        f"Tüm ayak-zemin teması sürtünme katsayısı $\\mu$ ayarlandığında hayatta kalma oranı (\\%, ortalama$\\pm$std; komut {vx.replace('.', ',')} m/s; {NTXT}; her hücrede {REPS_F} robot; ``--'': sonuç yok).",
        "llcccccc"[: 2 + len(MUS)], hdr, body, small=True)
fsum["n_tohum"] = {k: sorted(v) for k, v in fsum["n_tohum"].items()}
facts["surtunme"] = fsum

# donus tablosu (teshis)
rows = [r for r in turn if r[3] != 0.0]
body = [f"{m_.replace('_', ' ')} & {kg.replace('kg', '')} & {tr(cvx)} & {tr(cwz)} & {tr(rwz, 2)} & {tr(rvx, 2)} \\\\" for m_, kg, cvx, cwz, rvx, rwz in rows]
table("tablo_donus.tex", "tab:donus",
      "Dönüş teşhisi: komut edilen ve ölçülen dönüş hızı $\\omega_z$ (rad/s) ile ileri hız $v_x$ (m/s); tek tohumlu model, tek koşul başına bir ölçüm.",
      "llrrrr", "Model & Kütle (kg) & $v_x$ kom. & $\\omega_z$ kom. & $\\omega_z$ ölç. & $v_x$ ölç.", body, small=True)

# PD / eyleyici tablosu (koddan)
pd = [
  ("Dirsek, omuz (pitch/roll/yaw), bilek roll", 14.25, 0.91, 25),
  ("Kalça pitch/yaw, bel yaw", 40.18, 2.56, 88),
  ("Kalça roll, diz", 99.10, 6.31, 139),
  ("Bilek pitch/yaw", 16.78, 1.07, 5),
  ("Bel pitch/roll", 28.50, 1.81, 50),
  ("Ayak bileği pitch/roll", 28.50, 1.81, 50),
]
body = [f"{g} & {tr(kp, 2)} & {tr(kd, 2)} & {tq} \\\\" for g, kp, kd, tq in pd]
table("tablo_pd.tex", "tab:pd", "G1 eklem konum denetleyicisi (PD) parametreleri (mjlab varsayılanları).",
      "lrrr", "Eklem grubu & $K_p$ & $K_d$ & Tork sınırı (N·m)", body)

(OUT / "sayilar.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
print(json.dumps(facts, indent=1, ensure_ascii=False))
print("yazildi:", sorted(p.name for p in OUT.iterdir()))
print("tex parcalari:", sorted(p.name for p in TEX.iterdir()))
