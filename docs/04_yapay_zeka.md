# 4. İnsan tespiti (PersonNet)

## 4.1 Ağ

| Öğe | Değer |
|---|---|
| Giriş | 1 × 2 × 48 × 32 float (NCHW); DPU'da NHWC int8, fix_point 6 (x · 64) |
| Katmanlar | 4 × (Conv 3×3 bias'sız, BatchNorm, ReLU): 16, 32, 64, 64 kanal; ilk üçünden sonra MaxPool 2×2; Flatten 1536 → Linear 64 → ReLU → Linear 2 |
| Parametre | ~159 k |
| Çıkış | 2 logit [insan değil, insan]; ARM'da softmax → p(insan). DPU çıkışı int8, fix_point 2 (logit = int8 / 4) |
| Kod | `training/scripts/model.py`; torch'suz numpy eşdeğeri `training/scripts/npnet.py` |

int8 çıkış ayrık logit adımları nedeniyle ayrık p seviyeleri alır (örn. 0.6225, 0.7311, 0.7773). Eşik
seviyelerin arasına konmalı → 0.75.

## 4.2 Ön-görünüm resmi (`person_frontview.hpp` = `frontview.py`)

Nesne LiDAR'dan bakılınca, zemin üstünde duruyormuş gibi:
- 32 sütun × 48 satır, hücre 5 cm (1.6 m geniş, 2.4 m yüksek).
- Sütunlar LiDAR→nesne çizgisine dik, nesneye ortalı; satırlar zemin düzleminden yükseklik.
- Kanal 0: hücrede nokta varsa 1. Kanal 1: en yakın noktanın nesne merkezine göre derinliği / 0.5 m,
  −1…+1'e kırpılmış (boşsa 0).
- C++ ve Python sürümleri birebir aynıdır; ya ikisi birden değişir ya hiçbiri (`src/ai/frontview_test.cpp`).

Örnekler: `figures/graphs/15_onden_gorunum_ornekleri.png`.

## 4.3 Veri toplama ve etiketleme

1. **Sentetik veri** (`sim_dataset.py`, tarayıcının "dijital ikizi"): rastgele bir oda rastgele insanlar ve
   eşyalarla doldurulur, gerçek tarayıcı gibi taranır (ilk yan montaj: X2 yan yatık, ~1.44° örnek aralığı, servo
   pan, 4.5 cm ofset, menzil gürültüsü), sonra `lidar_scan3d.cpp`'deki adımlardan geçer (zemin kesme, yalnız
   noktaları atma, kümeleme, ≥ 25 nokta). Her küme etiketli bir ön-görünüm resmi olur →
   `syn_train.npz` (7420, 3000 sahne), `syn_val.npz` (1559, farklı tohumla 500 sahne). v0 yalnız bununla eğitildi.
2. **Gerçek kayıt**: `lidar_scan3d ... record=human` (kişi odadayken) ve `record=other` / boş oda kayıtları.
3. **Etiket = boş oda farkı**: `bos1` (boş oda) kaydında görülen nesneler "insan değil"; `insan1` kaydında boş
   odada olmayan yerde beliren nesne "insan". `rec_to_npz.py` bunu yapar ve npz yazar (X, y, src).
4. **Statik nesne kuralı**: TEST odasında bos1 ile insan1 arasında eşyalar yer değiştirmişti → 58 statik nesne
   yanlışlıkla insan etiketlendi. Kural: **10+ sweep boyunca aynı yerde duran nesne mobilyadır**.
   (`data/datasets/yeni_0.8m/test2.npz` ham etiketler, `test2_static.npy` maske, `new_test_*.npz` düzeltilmiş.)
5. **Zor negatifler**: sandalye, yanlış alarm veren kayıtlar (`yanlis1/2`), tepe montajındaki sandalyeler.

Veri setleri ve sayıları: `data/README.md`, grafik `figures/graphs/14_veri_setleri.png`.

## 4.4 Eğitim

Colab defterleri (`training/notebooks/`):

| Defter | Ne yaptı |
|---|---|
| lidar_insan_tespiti.ipynb | kodlar + sentetik veri üretimi + ilk eğitim → `person_cnn.pt` (v0) |
| ince_ayar.ipynb | gerçek veriyle ilk ince ayar (real1, real2, real_deneme; `--init`, lr 3e-4, 10 epoch, gerçek + 2× sentetik); real3 hiç görülmeyen 3. yer → `person_cnn_ft.pt` (ft1) |
| ince_ayar2.ipynb | sandalye ve mont yanlış alarmları (`hard_*`); Eğitim A dürüst ölçüm, Eğitim B kart modeli → `person_cnn_ft2.pt` |
| ince_ayar3.ipynb | tepe modu (LiDAR rafta ~1.6 m, yatay, servo eğiyor): yukarıdan boş sandalyeler insan sanılıyordu (3 m'de p 0.95–0.98) → `person_cnn_ft3.pt` = **Model 3** |
| ince_ayar4.ipynb | bugünkü kurulum (LiDAR ~0.8 m, PL filtreleri, nod −30:35), satır düşürme augmentasyonu; Eğitim A dürüst ayrım, Eğitim B → `person_cnn_ft4.pt` = **Model 4** |

Her defterde aynı düzen: kodlar ve veriler → biraz sentetik veri (eski bilgiyi unutmasın) → ÖNCE ölçümü →
Eğitim A (bir parça dışarıda, dürüst ölçüm) → Eğitim B (her şeyle, real3 hariç; karta giden model) → indir.
Colab ekran görüntüleri: `figures/screenshots/colab_egitim_*.png`.

Model 4 ft3'ten ince ayarla, eski verinin tamamı + bugünkü kurulum + biraz sentetik veriyle eğitildi.
Augmentasyon artık **bütün satırları düşürüyor** (seyrek tilt çizgilerine dayanıklılık).
**Dürüst kontrol (Eğitim A)**: kullanıcının insan1 yarısı ve bos1 eğitimden çıkarıldı:
insan 13/15 → 14/15, yanlış alarm 5/107 → 2/107; bos1: 16/164 → 4/164.

## 4.5 Quantize + compile (Vitis AI 2.5, PC'de docker)

`vitis/vitis_paket4.zip` → `quantize_compile.py`:
1. Float model, saklı olasılıklarla fark ~1e-6 olmalı.
2. Kalibrasyon: 800 örnek (Model 3'ün 600'ü + yeni kurulumdan 200) — `data/datasets/calib_800.npz`.
3. int8 doğruluğu test setlerinde.
4. `vai_c_xir` ile B1024 arch.json (fingerprint 0x101000056010402) için derleme. Tek DPU subgraph'ı: ağın
   tamamı DPU'da; yalnız çıkıştaki int8→float CPU'da (program kendisi yapıyor).

Kartta doğrulama: `person_test person_cnn.xmodel test_real3_X.bin test_real3_p.txt 0.75 p_dpu_model4_real3.txt`
(5. argüman p_dpu dosyasını yazar). PC int8 simülasyonu ile kart **bit bit aynı**.

Loglar: `data/results/quantize_compile_log_*.txt`, `data/results/p_dpu_*.txt`,
`data/results/board_results_b4096_2026-10-13.txt`.

## 4.6 Model sürümleri

| Model | Dosya | Eğitim verisi | Kullanım |
|---|---|---|---|
| v0 | models/pytorch/person_cnn_v0_synthetic.pt | yalnız sentetik | |
| ft1 | person_cnn_ft1.pt | + ilk gerçek kayıtlar (real1, real2, real_deneme) | ilk DPU modeli, B4096 (models/xmodel/person_cnn_ft1_b4096.xmodel, md5 557e437c…), Docker içinde |
| ft2 | person_cnn_ft2.pt | + zor negatifler (sandalye, mont) | |
| Model 3 | person_cnn_ft3_model3.pt | + tepe modu (1.6 m raf), yukarıdan sandalyeler | B4096 xmodel (md5 a8c341d4…, models/xmodel/), B1024'te yedek; CPU sunucusu ağırlıkları `models/npz/person_ft3.npz` |
| **Model 4** | person_cnn_ft4_model4.pt | + 0.8 m TEST odası, A/bos1, satır düşürme | **kartta kullanılan** |

Karar kuralı: Model 4, real3 int8 sonucu Model 3'ten kötü değilse yerini alacaktı (48/52, 4/182).
Sonuç 48/52, 2/182 → yerini aldı.

## 4.7 AI sunucusu ve protokol

| Öğe | Değer |
|---|---|
| Sunucu | `person_server_native <model.xmodel> <socket>`, VART runner, tek istemci |
| Socket | Unix socket `/home/ubuntu/lidar/ai/person.sock` (mode 0666) |
| İstek | uint32 MAGIC 0x54454E50 ("PNET"), uint32 count (≤ 256), count × 3072 float32 |
| Cevap | MAGIC, count, count × float32 p(insan) |
| İstemci | 1 s zaman aşımı; hatada 2 s'de bir yeniden bağlanır; tarama AI'yı beklemez |

Derleme: `g++ -std=c++17 -O2 person_server.cpp -o person_server_native -lvart-runner -lxir -pthread`.
CPU yedeği: `python3 person_server_cpu.py` (numpy, aynı socket ve protokol).
