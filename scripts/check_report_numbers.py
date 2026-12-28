"""Rapor .tex dosyasindaki birimli sayilari (% kg m/s rad/s s) sonuc dosyalariyla eslestirir.

Kullanim: python -I scripts/check_report_numbers.py rapor.tex   (carrygen/ dizininden)
Eslesmeyen sayilar "?" ile isaretlenir; bunlar elle dogrulanmalidir (ara deger, hesap, planlanan deger olabilir).
Referans: results/rapor/*.csv, results/*.csv, results/rapor/sayilar.json, results/rapor/tex/*.tex
"""
import csv
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NUM = r"\d+(?:(?:\{,\}|[.,])\d+)?"
UNITS = r"(?:\\?%|rad/s|m/s|kg|s)(?![A-Za-zçğıöşüÇĞİÖŞÜ])"
# "12 kg", "%50", "\%50", "0{,}5~m/s", "12\,kg"
PAT_POST = re.compile(rf"(?<![\w.])({NUM})\s*(?:~|\\,|\\;|\\ |\s)?\s*({UNITS})")
PAT_PRE = re.compile(rf"(?<!\w)\\?%\s*({NUM})")


def parse(tok):
  t = tok.replace("{,}", ".").replace(",", ".")
  dec = len(t.split(".")[1]) if "." in t else 0
  return float(t), dec



def _strip(line):
  out, i = [], 0
  while i < len(line):
    c = line[i]
    if c == "\\" and i + 1 < len(line):
      out.append(line[i:i + 2]); i += 2; continue
    if c == "%":
      break
    out.append(c); i += 1
  return "".join(out)


def references():
  vals = set()
  def add(x):
    try:
      vals.add(float(x))
    except ValueError:
      pass
  for f in glob.glob(str(ROOT / "results/rapor/*.csv")) + glob.glob(str(ROOT / "results/*.csv")):
    for row in csv.reader(open(f)):
      for c in row:
        add(c)
  def walk(o):
    if isinstance(o, dict):
      for v in o.values(): walk(v)
    elif isinstance(o, list):
      for v in o: walk(v)
    elif isinstance(o, (int, float)):
      vals.add(float(o))
  p = ROOT / "results/rapor/sayilar.json"
  if p.exists():
    walk(json.load(open(p)))
  for f in glob.glob(str(ROOT / "results/rapor/tex/*.tex")):
    for t in re.findall(NUM, open(f).read().replace("{,}", ".")):
      add(t.replace(",", "."))
  return vals


def matches(v, dec, refs):
  tol = 0.5 * 10 ** (-dec) + 1e-9
  return any(abs(v - r) <= tol for r in refs)


def main():
  if len(sys.argv) != 2:
    sys.exit(__doc__)
  src = Path(sys.argv[1]).read_text().splitlines()
  refs = references()
  found = []
  for n, raw in enumerate(src, 1):
    line = _strip(raw)
    if line.lstrip().startswith(("\\usepackage", "\\documentclass", "\\label", "\\ref", "\\input", "\\includegraphics")):
      continue
    spans = []
    for m in PAT_POST.finditer(line):
      v, d = parse(m[1]); found.append((n, m[0].strip(), v, d)); spans.append(m.span())
    for m in PAT_PRE.finditer(line):
      if any(a <= m.start() < b for a, b in spans):
        continue
      v, d = parse(m[1]); found.append((n, m[0].strip(), v, d))
  bad = [(n, t, v, d) for n, t, v, d in found if not matches(v, d, refs)]
  print(f"Dosya: {sys.argv[1]}")
  print(f"Birimli sayi: {len(found)}; eslesen: {len(found) - len(bad)}; eslesmeyen: {len(bad)}")
  print(f"Referans deger sayisi: {len(refs)}")
  print("\nSatir  Sayi  Durum")
  for n, t, v, d in found:
    ok = matches(v, d, refs)
    print(f"{n:5d}  {t:<16} {'tamam' if ok else '? ESLESMEDI'}")
  if bad:
    print("\nElle dogrulanmasi gerekenler (satir: ifade):")
    for n, t, *_ in bad:
      print(f"  {n}: {t}  -> {src[n-1].strip()[:90]}")


if __name__ == "__main__":
  main()
