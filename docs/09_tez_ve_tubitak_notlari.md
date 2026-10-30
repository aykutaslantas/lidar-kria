# 9. Tez ve TÜBİTAK 2209-A için notlar

Bu dosya, repodaki malzemeyi tez bölümlerine ve 2209-A başvuru formunun başlıklarına eşler. Metinler taslaktır;
kendi cümlelerinle düzenlemen ve danışmanınla kontrol etmen gerekir. Başvuru formunun güncel başlıklarını ve
sayfa sınırlarını TÜBİTAK BİDEB sayfasından kontrol et.

## 9.1 Önerilen tez yapısı

| Bölüm | İçerik | Repodaki kaynak |
|---|---|---|
| 1 Giriş | problem: düşük maliyetli 3D insan algılama (güvenlik, akıllı bina, robotik); hedefler | README, docs/01 |
| 2 Literatür | 3D LiDAR, 2D LiDAR + servo ile 3D tarama, nokta bulutunda insan tespiti (kümeleme + sınıflandırma, PointNet/PointPillars), FPGA/DPU hızlandırma, int8 quantization | — (kaynak taraması yapılmalı) |
| 3 Sistem tasarımı | donanım, PS/PL iş bölümü, thread yapısı, AI sunucusu, protokol | docs/01, docs/03, `figures/photos/` |
| 4 Yöntem: geometrik işleme | tur filtreleri, sürekli hareket zamanlaması, kayan harita, zemin, kümeleme, kafa birleştirme, boyut filtresi, takip | docs/02 |
| 5 Yöntem: öğrenme | ön-görünüm temsili, sentetik veri (dijital ikiz), boş-oda-farkı ile otomatik etiket, statik nesne kuralı, ince ayar zinciri, quantize | docs/04 |
| 6 FPGA gerçeklemesi | lidar_filter HLS IP arayüzü, prm tablosu, DDR grid, eşdeğerlik testi, DPU B1024 entegrasyonu, kaynak kullanımı, karşılaşılan sorunlar (fingerprint, config-afi, zocl çökmesi) | docs/03, docs/07 |
| 7 Deneyler ve sonuçlar | doğruluk tabloları, eşik/ROC, int8 vs float, zamanlama, kollar açık, X2 vs G6 | docs/06, docs/05, `figures/graphs/` |
| 8 Sonuç ve gelecek | G6 verisiyle yeniden eğitim, çoklu kişi takibi, tam çözünürlük PL, daha hızlı sweep | docs/05 §5.3 |

## 9.2 Grafik / şekil listesi (tez için)

| Şekil | Dosya |
|---|---|
| Kurulum fotoğrafı | figures/photos/kurulum_dolap_ustu.png, kurulum_masa.png |
| Blok diyagram | docs/datasheet/NodScan_Technical_Datasheet.pdf (Şekil 1), docs/reference/blok_tasarim_lidar-b1024.pdf |
| Ekran görüntüsü | figures/analysis/ekran_yeni*.png, ai_screen_example.png |
| 3D harita | figures/graphs/16_harita_*.png, figures/analysis/yuzey_once_sonra.png |
| Ön-görünüm girişleri | figures/graphs/15_onden_gorunum_ornekleri.png |
| Model karşılaştırması | figures/graphs/01–05 |
| int8 vs float | figures/graphs/06 |
| X2 vs G6 | figures/graphs/07–09 |
| Zamanlama, PL kaynakları | figures/graphs/10–11 |
| Test koşuları, kollar açık | figures/graphs/12–13 |
| Veri setleri | figures/graphs/14 |

## 9.3 2209-A taslak metinleri

### Özet (taslak)

Bu projede, tek düzlem ölçen düşük maliyetli bir 2D LiDAR'ın bir servo motorla eğilmesiyle odanın 3D haritası
çıkarılmakta ve bu haritadaki insanlar AMD Kria KR260 kartı üzerinde gerçek zamanlı olarak tespit
edilmektedir. Her LiDAR turu FPGA'da (PL) gerçeklenen bir yüksek seviyeli sentez (HLS) IP'si ile 0.51 ms'de
filtrelenip 3D noktalara çevrilmekte; ARM işlemci zemin, nesne ve takip hesaplarını yapmakta; her nesne,
FPGA'daki DPU hızlandırıcısında çalışan 8 bit nicemlenmiş bir evrişimli sinir ağı (PersonNet, ~159 bin
parametre) ile 0.174 ms'de sınıflandırılmaktadır. Hiç eğitilmemiş bir ortamda 52 insanın 48'i bulunmuş,
182 insan olmayan nesnede 2 yanlış alarm oluşmuştur.

### Özgün değer (taslak maddeler)

- 3D LiDAR'a göre çok düşük maliyetle (2D LiDAR + servo) 3D insan tespiti.
- İşleme zincirinin donanım/yazılım ortak tasarımı: tur filtreleri PL'de (HLS), sınıflandırma DPU'da, harita
  PS'de; PL çıktısının C++ referansıyla bit düzeyine yakın (≤ 0.7 µm) eşdeğerliği.
- Etiketleme maliyetini düşüren yöntemler: tarayıcının dijital ikiziyle sentetik veri, boş-oda-farkı ile
  otomatik etiket, statik nesne kuralı.
- Kompakt ön-görünüm temsili (2×48×32) sayesinde FPGA'da çok küçük bir ağla yüksek doğruluk.
- Sensör değişimine (X2 → G6) model yeniden eğitilmeden uyum (tur inceltme ile aynı yoğunluk).

### Yöntem (taslak)

docs/02 ve docs/04'teki adımlar: (1) veri toplama ve etiketleme, (2) sentetik ön-eğitim + gerçek veriyle ince
ayar, (3) Vitis AI ile int8 nicemleme ve DPU için derleme, (4) filtrelerin HLS ile PL'ye taşınması ve
eşdeğerlik testi, (5) farklı ortam ve montaj yüksekliklerinde doğruluk/zamanlama ölçümü.

### Başarı ölçütleri (taslak)

- Hiç görülmemiş ortamda bulunan insan oranı ≥ %90, yanlış alarm ≤ %2 (şu an %92.3 ve %1.1).
- Tur başına PL işleme < 1 ms (şu an 0.51 ms), nesne başına çıkarım < 1 ms (0.174 ms).
- Tespit gecikmesi ≤ 1 sweep (G6 ile ~4.7 s); hedef: daha hızlı sweep ile ≤ 3 s.

### İş paketleri (taslak)

| İP | Ad | Çıktı |
|---|---|---|
| 1 | Donanım kurulumu ve 3D tarama | çalışan tarayıcı, kalibrasyon |
| 2 | Geometrik işleme (zemin, kümeleme, takip) | lidar_scan3d |
| 3 | Veri seti ve PersonNet eğitimi | etiketli veri, Model 1–4 |
| 4 | FPGA gerçeklemesi (HLS IP + DPU) | lidar-b1024 tasarımı |
| 5 | G6 sensörüne geçiş ve yeniden eğitim | Model 5, karşılaştırma |
| 6 | Deneyler, tez ve raporlama | tez, makale/bildiri |

### Riskler ve B planı

| Risk | B planı |
|---|---|
| DPU / sürücü kararsızlığı (yaşandı) | CPU yedek AI sunucusu (`person_server_cpu.py`), filtreler CPU'da (`pl=0`) |
| Yeni ortamda doğruluk düşüşü | birkaç dakikalık boş oda + insan kaydıyla ince ayar (otomatik etiket) |
| Sensör değişikliği | tur inceltme ile model korunur; gerekirse yeniden eğitim |

### Bütçe kalemleri (fikir)

LiDAR (G6), servo (Dynamixel XM430) + U2D2, KR260 kartı, güç kaynağı, 3D baskı montaj, monitör/kablolar.
Güncel fiyatları satıcılardan kontrol et.
