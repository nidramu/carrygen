# CarryGen: Değişken Yükler Altında İnsansı Robot Yürüyüşünde Genelleme Analizi

**CarryGen: Generalization Analysis of Humanoid Locomotion under Varying Payloads**

Yıldız Teknik Üniversitesi, Bilgisayar Mühendisliği, BLM3010 Bilgisayar Projesi (Ara), Aralık 2026.
Öğrenci: Kamil Berk Arı (23011022). Danışman: Dr. Öğr. Üyesi Furkan Çakmak.

## Özet

Unitree G1 insansı robotunun gövdesine bağlı bir kutuyu taşırken yürümesini sağlayan PPO politikaları, mjlab / MuJoCo Warp
simülasyonunda dört farklı eğitim yük dağılımıyla eğitildi: **Yüksüz** (0 kg), **Sabit** (5 kg), **Dar** (3, 5, 7 kg) ve
**Geniş** (0, 2,5, 5, 7,5, 10 kg). Politikalar eğitimde görülmeyen yüklerde (12 ve 14 kg dahil), ağırlık merkezi kaymalarında,
itmelerde ve düşük zemin sürtünmesinde sınandı.

**English summary.** Four training strategies differing only in the payload distribution seen during PPO training are compared on a
Unitree G1 humanoid carrying a box (rigidly attached to the torso, no grasping). Policies are tested on 0–14 kg payloads,
center-of-mass shifts, pushes, and ground friction. Generalization to out-of-range payloads increases with the width of the training range.

## Ana bulgular (2 tohum, koşul başına 100 robot; sürtünmede 50)

| Zor test (1,0 m/s, 20 s), itmesiz, hayatta kalma % | Yüksüz | Sabit | Dar | Geniş |
|---|---|---|---|---|
| 10 kg | 0 | 95 | 100 | 100 |
| 12 kg | 0 | 2 | 100 | 100 |
| 14 kg | 0 | 0 | 70 | 100 |

Kritik yük eşiği m\* (hayatta kalma %50'nin altına indiğinde): Yüksüz 1,5–3,8 kg, Sabit 10,9–12,2 kg, Dar ve Geniş test aralığında (14 kg) bulunamadı.
Tüm tablolar ve grafikler: `results/rapor/`. Ham sonuç dosyaları: `results/ham.zip`.

## Depo yapısı

```
src/carrygen/      Görev ortamı: kutu modeli, yük örnekleme, yük düşürme denetimi (sürtünme konisi), strateji tanımları, görev kayıtları
scripts/           Eğitim ve değerlendirme betikleri (aşağıya bakın)
notebooks/         Colab defterleri (eğitim kuyruğu, paralel eğitim)
models/            Eğitilmiş ağırlıklar: model_<strateji>_s<tohum>.pt (tohum 1 ve 2)
results/rapor/     Rapor tabloları (LaTeX), grafikler (PNG), sayilar.json
results/ham.zip    Ham değerlendirme çıktıları (CSV) ve dönüş teşhisi (açıp results/ içine çıkarın)
rapor/             Raporun LaTeX kaynağı
docs/gorsel/       Robot ön/yan görünümü
```

## Kurulum

Python 3.12 ve CUDA'lı bir GPU önerilir (CPU'da da çalışır, yavaştır).

```bash
pip install -r requirements.txt
pip install -e .
```

Sürüm sabitleri önemlidir (torch 2.9.1, `tensordict<0.11`, mjlab 1.6.1).

## Eğitim

Görev adları: `CarryGen-NoneLV`, `-FixedLV`, `-NarrowLV`, `-WideLV` (aktör gövde doğrusal hızını da gözlemler). Tek eğitim:

```bash
python scripts/run_train.py WideLV --seed 1 --iters 3000 --envs 4096 --log-root logs
```

Dört strateji × üç tohum sırayla (kopunca kaldığı yerden devam eder):

```bash
python scripts/train_queue.py --log-root logs --iters 3000 --seeds 1,2,3 --strategies Wide,None,Fixed,Narrow
```

Colab'da çalıştırmak için `notebooks/` içindeki defterlere bakın (Drive'a `carrygen_v*.zip` yüklenmesini bekler).

## Değerlendirme

Ağırlıkları `models/` içine koyun (hazır gelir). Kütle ve ağırlık merkezi taraması:

```bash
python -I scripts/eval.py models/model_wide_s1.pt --task WideLV --device cuda --reps 100 --out sonuc.csv          # kolay test
python -I scripts/eval.py models/model_wide_s1.pt --task WideLV --device cuda --reps 100 --vx 1.0 --steps 1000 --push --out zor.csv  # zor test
bash scripts/eval_all.sh        # models/ içindeki tüm modeller, kolay test
bash scripts/hard_eval.sh       # zor test
bash scripts/friction_eval.sh   # zemin sürtünmesi taraması (AS3)
python -I scripts/turn.py models/model_none_s1.pt None --mass 0 --device cuda   # dönüş testi
unzip results/ham.zip -d results/ && python scripts/make_report_assets.py   # tablo ve grafikleri yeniden üretir (results/rapor/)
```

`-I` bayrağı betik klasörünü modül yolundan çıkarır (`train_queue.py` adı standart `queue` modülüyle çakışmasın diye).

## Sınırlılıklar

Yalnızca simülasyon; kutu robota rijit bağlı (kavrama yok); düz zemin; 3000 eğitim iterasyonu (mjlab varsayılanı 30000);
iki tohum; yükle eğitilen politikalar yerinde dönemiyor; sürtünme testi tüm ayak temasına uygulandı. Ayrıntılar raporda.

## Bağlantılar

- Rapor: (eklenecek)
- Video: (eklenecek)
- Poster: (eklenecek)

## Teşekkür

Simülasyon çatısı: [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp). Pekiştirmeli öğrenme: rsl-rl.
