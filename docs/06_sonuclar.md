# 6. Sonuçlar

Bütün sayılar repodaki verilerden yeniden üretilebilir: `python3 analysis/evaluate_models.py` (float) ve
`data/results/` (kart int8 sonuçları). CSV: `analysis/results/model_eval.csv`.

## 6.1 Kartta int8 sonuçları (eşik 0.75)

| Test seti | Model | İnsan bulunan | Yanlış alarm |
|---|---|---|---|
| real3: başka yer, eski montaj, hiç eğitilmedi (52 insan, 182 nesne) | Model 3 (int8) | 48/52 | 4/182 |
| | **Model 4 (int8, kart)** | **48/52** | **2/182** |
| TEST oda, 0.8 m, PL filtreleri (39 insan, 655 nesne) — Model 4 eğitiminde kullanıldı | Model 3 (float) | 29/39 | 41/655 |
| | Model 4 (int8, kart) | 37/39 | 4/655 |
| tepe (1.6 m raf, 22 insan, 1236 nesne) | Model 4 (int8) | 22/22 | 11/1236 |
| Dürüst parça: bir kişi + boş oda, eğitilmedi (Eğitim A) | Model 3 → Model 4 (float) | 13/15 → 14/15 | 16/164 → 4/164 (bos1) |

PC int8 simülasyonu ve kart aynı kararları verir (bit-identical). real3'te kalan hatalar: pencere kenarında
kesilen insanlar, başka nesneyle birleşen bir insan, ikiye bölünen bir insan
(`figures/analysis/model3_hatalar.png`).

Eski B4096 ölçümü (13 Ekim, ft1): DPU 0.149 ms/çıkarım, int8 ile float arasında 234 kararın 0'ı farklı,
en büyük fark 0.226 (kararsız orta değerlerde) — `data/results/board_results_b4096_2026-10-13.txt`.

## 6.2 Bütün model sürümleri (float, eşik 0.75)

| Model | real3 | TEST oda 0.8 m* | insan1 + bos1* | tepe1 | zor negatif (YA) | sentetik val |
|---|---|---|---|---|---|---|
| v0 (sentetik) | 41/52, 2/182 | 30/39, 34/655 | 12/15, 14/271 | 21/22, 147/930 | 61/610 | 313/373, 13/1186 |
| ft1 | 47/52, 4/182 | 32/39, 63/655 | 13/15, 31/271 | 22/22, 189/930 | 74/610 | 329/373, 32/1186 |
| ft2 | 46/52, 5/182 | 32/39, 32/655 | 13/15, 8/271 | 22/22, 157/930 | 33/610 | 333/373, 38/1186 |
| Model 3 (ft3) | 47/52, 2/182 | 29/39, 41/655 | 13/15, 21/271 | 22/22, 5/930 | 8/610 | 330/373, 35/1186 |
| **Model 4 (ft4)** | **48/52, 2/182** | 36/39, 3/655 | 15/15, 2/271 | 22/22, 6/930 | 12/610 | 331/373, 28/1186 |

Biçim: bulunan insan / insan, yanlış alarm / insan olmayan. `*` Model 4 bu setlerle de eğitildi (iyimser).
Yalnız **real3** bütün modeller için hiç görülmemiş settir; adil karşılaştırma odur. tepe1 ve zor negatifler
ft2/ft3/ft4 eğitimlerinde kullanıldı.

![](../figures/graphs/01_model_surumleri_karsilastirma.png)
![](../figures/graphs/02_model3_vs_model4_hata_sayilari.png)
![](../figures/graphs/03_esik_egrileri.png)
![](../figures/graphs/04_roc_egrileri.png)
![](../figures/graphs/05_olasilik_dagilimi.png)
![](../figures/graphs/06_dpu_int8_vs_float.png)

## 6.3 Zamanlama

| Aşama | Nerede | Süre |
|---|---|---|
| Filtre + geometri / tur | PL | 0.51 ms (95 ms'lik turun içinde) |
| Harita güncelleme | CPU | 80 – 200 ms |
| PersonNet / nesne | DPU B1024 | 0.174 ms |
| Tespit gecikmesi | – | ≤ 1 sweep (X2 ≈ 6–7 s, G6 step 1.2 ≈ 4.7 s) |

![](../figures/graphs/10_zamanlama.png)
![](../figures/graphs/11_pl_kaynaklari.png)

## 6.4 Test koşuları (data/sweep_dumps)

| Koşu | Sweep | Medyan sweep süresi | Medyan nokta / sweep | Medyan nesne | İnsanlı sweep |
|---|---|---|---|---|---|
| t_filt | 28 | 7 s | 6531 | 16 | 22 |
| t_kafa | 29 | 7 s | 6604 | 14 | 24 |
| t_l0 | 24 | 6 s | 6039 | 18 | 17 |
| t_l3 | 27 | 6 s | 6094 | 17 | 22 |
| t_seyrek | 44 | 7 s | 6400 | 3 | 36 |
| test1 | 7 | 6 s | 6594 | 10 | 2 |
| test2 | 14 | 6 s | 5775 | 20 | 10 |
| test4/bos | 18 | 6 s | 5894 | 20 | 5 |
| test7 | 22 | 6 s | 5754 | 17 | 15 |
| test8 | 20 | 6 s | 6621 | 19 | 13 |

(Logdaki zaman damgaları saniye çözünürlüklü.) Koşu adları klasör adlarıdır (`t_filt` filtre, `t_kafa` kafa birleştirme, `t_l0`/`t_l3`, `t_seyrek`, `test4/bos` boş oda);
her koşunun hangi seçeneklerle alındığını o günkü kod sürümüyle (`src/history/`) birlikte not etmek iyi olur.

![](../figures/graphs/12_test_kosulari_sweep.png)
![](../figures/graphs/13_kollar_acik_testi.png)
![](../figures/graphs/16_harita_test8.png)

## 6.5 PL eşdeğerliği

Kartta 288 tur + 810 sweep turu: PL çıktısı C++ referansıyla 0 uyuşmazlık, en fazla 0.7 µm fark.
