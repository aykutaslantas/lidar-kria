# 2. İşleme zinciri ve algoritmalar

Kaynak: `src/board_g6/lidar_scan3d.cpp` (G6) ve `src/board_x2/lidar_scan3d.cpp` (X2). Parametre adları koddaki
`constexpr` adlarıdır.

## 2.1 Tur başına (ana thread; PL'de veya CPU'da — aynı sonuç)

1. **Okuma ve sıralama.** X2: 220–290 örnekli turlar kabul (`MIN_SAMPLES`, `MAX_SAMPLES`), diğerleri atılır.
   G6: beklenen `18000 / hz` örneğin 0.75–1.3 katı (`RAW_LO`, `RAW_HI`), sonra **thin_turn** (bkz. 2.5).
   Her örneğe, ölçüldüğü zamandan servo açısı atanır (sürekli hareket, `lat=` ile zaman ofseti).
2. **Menzil kapısı.** 0.25 m ≤ r ≤ `MAX_R` (X2: 8 m, G6: 16 m).
3. **Kenar filtresi (mixed pixel).** İki yüzey arasında kalan örnek: komşular ≥ 0.30 m farklı
   (`EDGE_JUMP_M`) ve örnek ikisine de ≥ 0.05 m uzak → silinir.
   **Spike**: iki komşu birbiriyle %8 içinde uyuşuyor, örnek ≥ max(0.05 m, %10) sapmış → silinir.
   4°'den uzak komşular karşılaştırılmaz.
4. **İnce nesne kuralı** (`thin=1`, varsayılan açık): iki komşusunun da açıkça önünde olan tek örnek korunur
   (3–4 m'deki bacaklar tek örnek olabilir).
5. **Çizgi medyanı** (`line=3`, varsayılan): tur boyunca 3 (veya 5) komşunun medyanı; menzili 0.15 m'den
   farklı komşu başka yüzeydir, kullanılmaz. Filtre noktayı yalnız **kendi ışını boyunca** oynatır.
6. **Pencere.** Yalnız öndeki azimut penceresi (`fov`, düz montajda ≈ 140°, ölçülen −72° … +69°).
7. **Geometri.** (açı, menzil, servo açısı) → x (ileri), y (sol), z (yukarı); `tdir`, `level`, kol ofsetleri,
   `mirror` ile.
8. **Grid filtreleri** (varsayılan kapalı): 4 sweep'e kadar zaman ortalaması (`tavg=1`, nokta 0.10 m'den fazla
   değişirse sıfırlanır) ve komşu tilt çizgileriyle çapraz medyan (`cross=1`). PL'de DDR'daki
   256 tilt × 720 azimut hücreli grid üzerinde çalışır.

Bir turun noktaları haritanın bir dilimidir; bir sonraki sweep'te aynı tilt açısının dilimi onu değiştirir
(**kayan harita**).

## 2.2 Harita güncellemesi başına (worker thread, CPU, 80–200 ms)

| Adım | Yöntem | Ana parametreler |
|---|---|---|
| 3D aykırı nokta filtresi | uzaysal hash grid; noktanın ~2° yay içinde ≥ 2 komşusu olmalı | yarıçap 5–15 cm |
| **Zemin** | en alçak yoğun 2 cm yükseklik bandı (≥ 40 nokta) tohum, sonra en küçük kareler düzlem uydurma | eğim ≤ 15°, tolerans max(3 cm, mesafenin %1.5'i); `GROUND_MIN_DROP` 0 (LiDAR zemine yakınken de çalışsın diye), h ≥ 0 |
| Arka plan (isteğe bağlı) | boş oda 8 cm grid'de öğrenilir (tuş `b` / `bg=N`) | zeminin 0.15 m üstünde hiçbir şey yok |
| **Kümeleme** | hash grid üzerinde flood fill (bağlı bileşenler), zemin noktaları hariç | bağ mesafesi mesafenin %3'ü, ≥ 4 cm; dikeyde ×1.5; ≥ 25 nokta |
| Arka plan kuralları | merkez 5 m'den uzak, ya da 1.2 m altında 1.5 m'den geniş → arka plan | `TOP_OBJ_MAX_M`, `TOP_OBJ_MAX_EXT` |
| **Kafa birleştirme** | gövdenin hemen üstündeki küçük parça gövdeye eklenir | ≤ 80 nokta, ≤ 0.35 m boy, ≤ 0.20 m üstte/yanda |
| **Boyut filtresi** | insan veya sandalye boyutu, zeminde duran | tepe 0.45–2.2 m, en alt ≤ 1.0 m, genişlik 0.15–1.2 m, ≥ 40 nokta |
| Takip | her nesne bir önceki güncellemenin en yakın nesnesiyle eşlenir | ≤ 0.5 m |
| Mesh ve ekran | komşu dilimler üçgenlerle "fermuarlanır"; painter's algorithm | kenar ≤ max(5 cm, mesafenin %6'sı) |

### Kollar açık düzeltmesi (`SIZE_W_BAND`)

Kolları açık duran bir insan 1.44–1.77 m genişlikte ölçülüyordu ve 1.2 m genişlik sınırı onu siliyordu.
Çözüm: **genişlik yalnız zeminden `SIZE_W_BAND` = 1.2 m'nin altındaki noktalarla ölçülür** (bacaklar/gövde
altı). Aynı kural `find_objects` içindeki `g_obj_max_ext` kontrolüne de uygulandı. Sonuç: kollar açıkken
p ≈ 1.0 ile tespit (`data/results/kollar_acik_testi_kol.log.txt`, grafik `figures/graphs/13_kollar_acik_testi.png`).

## 2.3 Sweep başına (worker + AI sunucusu)

1. Sweep bittikten sonraki ilk harita güncellemesinde her nesne bir **ön-görünüm resmine** çevrilir
   (`person_frontview.hpp`, bkz. docs/04).
2. Bütün resimler tek istekle AI sunucusuna gider, her biri için p(insan) döner.
3. Bir nesne **son sweep'te p > 0.75** ise insandır (`PERSON_THRESHOLD 0.75`, `PERSON_WINDOW 1`,
   `PERSON_MIN_HITS 1`). Sonuç bir sonraki sweep'e kadar kalır.

Eşik 0.8'den 0.75'e indirildi: int8 çıktı ayrık seviyeler alır (0.6225, 0.7311, 0.7773 …); eşik iki seviye
arasına konmalı (`figures/graphs/06_dpu_int8_vs_float.png`).

## 2.4 Ekran

- 3D görünüm: canlı harita; onaylanmış insanlar renkli, gerisi soluk; beyaz = şu an ölçülen dilim.
- Sol üst küçük harita: tarayıcı üstte, 1 m menzil yayları, pencere kenarları, numaralı kırmızı insan noktaları.
- Sağ üst panel: HUMAN DETECTED / NO HUMAN, en yakın 3 insan (no, mesafe, yön, p), tilt, sweep no ve süresi,
  LiDAR hızı, "filters: PL, x ms", model, AI durumu. G6 sürümünde arayüz yeniden tasarlandı (slate/coral).
- Ekran eskizi: `figures/photos/ekran_tasarimi_eskiz.png`; örnekler `figures/analysis/ekran_yeni*.png`.

## 2.5 G6 için tur inceltme (`thin_turn`)

G6 saniyede 18000 örnek verir: 12 Hz'de ~1500, 6.7 Hz'de ~2700 örnek/tur. PL IP'si en fazla
`LF_MAX_N = 512` örnek alır ve PersonNet X2 yoğunluğunda eğitildi. Bu yüzden:

1. Pencere dışındaki örnekler **önce** atılır (180° pencere, 12 Hz: ~750 örnek kalır).
2. Kalan örnekler k'lı ardışık gruplara bölünür, `k = ceil(m / THIN_TARGET)`, `THIN_TARGET = 400`.
3. Her grup, **yankısı olan örnekler arasında medyan menzilli örnek** olur (kendi açısıyla — iki yüzeyin
   karışımı asla değil); hiç yankı yoksa ortadaki örnek (menzil 0).
4. Sarmalanan pencerenin iki ucu asla birleştirilmez.

Sonuç: ~375 örnek/tur, ~0.48° aralık (X2: ~1.1–1.4°). Not (inceleme): 2 elemanlı grupta `echo[size/2]` uzak
olanı seçer; `echo[(size-1)/2]` yakını seçerdi — öneri olarak not edildi, değiştirilmedi.

## 2.6 Eğitim kaydı (`record=human|other`)

`record=human` modunda her sweep'te bulunan nesneler etiketiyle `<ad>.rec.txt`'ye yazılır: `S` satırı
(nesne no, etiket, sweep, zaman, mesafe, yön, tepe yüksekliği, zemin düzlemi, nokta sayısı) ve ardından
nesnenin x y z noktaları. Etiketleme ve npz'ye çevirme: docs/04 ve `training/scripts/rec_to_npz.py`.
