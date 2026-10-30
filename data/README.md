# Veri

## recordings/ — ham kayıtlar

Her oturumda `bosN` = boş oda (yalnız eşyalar), `insanN` = odada insan var. `.ply` haritanın son hali (ascii PLY,
x y z r g b + yüzler), `.rec.txt` etiketli nesne kaydı.

| Klasör | İçerik |
|---|---|
| ilk_haritalar | ilk taramalar (room, room2, room3, test, front_v0, flat, front, live) — yan montaj |
| oturum1_raf_1.6m | bos1–3, insan1–3, deneme — real1/2/3 setlerinin kaynağı |
| yanlis_ve_sandalye | yanlış alarm veren kayıtlar (yanlis1, yanlis2), sandalye |
| tepe | LiDAR rafta 1.6 m: bos1, insan1 |
| ust_gorunum_testleri | top, top2, top3 haritaları |
| kayit_A | A odası bos1 (90° sağa döndürülmüş yön) |
| kayit_TEST_0.8m | TEST odası, LiDAR 0.8 m, PL filtreleri: bos1, insan1, bos2 — Model 4 eğitimi |
| kayit_CANLI | yeni odada canlı kayıt (bos yok → kesin etiket yok) |

### .rec.txt formatı

```
S <nesne_no> <etiket: 1 insan, 0 diğer, -1 bilinmiyor> <sweep> <unix_zaman> <mesafe m> <yön °> <tepe yüksekliği m> <zemin a b c> <nokta sayısı>
x y z        (nokta sayısı kadar satır, metre)
```

`training/scripts/rec_to_npz.py` bunları ön-görünüm resmine çevirir (boş oda farkı ile etiket).

## datasets/ — hazır npz setleri

Her npz: `X` (N × 2 × 48 × 32 float32), `y` (1 insan / 0 diğer), `src` (kaynak kayıt:nesne).

| Dosya | İnsan / diğer | Not |
|---|---|---|
| gercek/real1, real2, real_deneme | 43/161, 34/158, 17/37 | ilk gerçek eğitim verisi |
| gercek/real3 | 52/182 | **hiç eğitilmeyen test seti** (başka yer) |
| gercek/real_test | 2/21 | ilk küçük test |
| gercek/tepe1, tepe_insan_x4 | 22/930, 66/0 | tepe modu (1.6 m raf) |
| yeni_0.8m/new_test_insan1, new_test_bos1, new_test_bos2 | 39/236, 0/164, 0/255 | TEST odası, statik kural uygulanmış |
| yeni_0.8m/new_insan1_user, new_insan1_friend | 15/107, 24/129 | insan1'in iki kişiye göre ikiye bölünmesi (dürüst ayrım) |
| yeni_0.8m/new_a_bos1 | 0/152 | A odası boş |
| yeni_0.8m/test2.npz + test2_static.npy | 97/597 (ham) | statik kuraldan ÖNCEKİ etiketler + statik maske |
| yeni_0.8m/test_bos1 | 0/164 | ilk bos1 dönüşümü |
| yeni_0.8m/canli.npz | lab: 25 insan, 188 bilinmiyor | alanlar: X, lab, sw, static, p3, p4 (Model 3/4 olasılıkları), dist, top, n |
| zor_ornekler/hard_sandalye, hard_yanlis1_a/b, tepe_sandalye | 0/65, 0/172, 0/67, 0/306 | zor negatifler |
| sentetik/syn_train, syn_val, syn_small | 1829/5591, 373/1186, 183/598 | dijital ikizden; `info` alanı sahne bilgisi |
| calib_800.npz | – | Vitis AI kalibrasyon girişleri (Model 4) |

Python ile:
```python
import numpy as np
d = np.load('data/datasets/gercek/real3.npz'); X, y = d['X'], d['y']
```

## sweep_dumps/ — test koşuları

`dump=1` ile: her sweep'in haritası `t_sNN.ply` (burada `sweeps_sNN.zip` içinde), son harita `t.ply` ve nesne
logu `t.log.txt`:
```
sweep <n> time <unix> points <n> objects <n> ground <yükseklik|-> human <0|1> file <ply>
obj <takip_no> <renk> <mesafe m> <yön °> <cx cy cz> <yükseklik m> <genişlik_x genişlik_y m> <nokta> <p> <isabet/pencere>
```

## results/

| Dosya | İçerik |
|---|---|
| p_dpu_model3_real3_b1024.txt, p_dpu_model4_real3_b1024.txt | kartta: `index y p_float p_dpu` (234 satır) |
| test_real3_p_*.txt, test_tepe_p_model3.txt | quantize paketlerindeki `y p_float` referansları |
| quantize_compile_log_*.txt | Vitis AI quantize + compile çıktıları (v1 B4096, Model 3, Model 4 B1024) |
| board_results_b4096_2026-10-13.txt | ilk DPU (B4096) sonuç raporu |
| kollar_acik_testi_kol.log.txt | kollar açık testi nesne logu |
| real3_p_float_model3.npy | Model 3 float olasılıkları (real3) |

## logs/

Seri konsol çıktıları, açılış dmesg'leri, DPU çökmesi (cu_remove) dmesg'i, çökme sonrası journalctl, test6
terminal çıktısı. Çökme incelemesi: docs/07.
