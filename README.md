# NodScan — Kria KR260 üzerinde eğilen 2D LiDAR ile 3D insan tespiti

**NodScan**, yatay tek bir düzlem ölçen ucuz bir 2D LiDAR'ı (önce **YDLIDAR X2**, şimdi **YDLIDAR G6**) bir
Dynamixel servo ile yukarı-aşağı "sallayarak" (nod) odanın 3D haritasını çıkaran ve bu haritadaki insanları
**AMD Kria KR260** kartının FPGA (PL) tarafında çalışan bir CNN (PersonNet, DPU üzerinde int8) ile tespit eden
gömülü bir sistemdir.

- Her LiDAR turu **PL'de** (HLS IP `lidar_filter`) filtrelenir ve 3D noktaya çevrilir: **0.51 ms / tur**.
- ARM çekirdekleri (PS) kayan 3D haritayı tutar; zemini, nesneleri, takibi ve mesh'i hesaplar (80–200 ms).
- Her sweep sonunda her nesne 2×48×32'lik bir "ön-görünüm" resmine çevrilir ve **DPU B1024** üzerinde
  PersonNet'e verilir: **0.174 ms / nesne**.
- Sonuç DisplayPort monitörde canlı gösterilir ve terminale yazılır.

Bu repo, bitirme projesi, tez ve TÜBİTAK 2209-A başvurusu için projenin **bütün** kod, veri, model, log,
ölçüm ve görsellerini bir arada tutar.

![Sistem](figures/analysis/ekran_yeni4.png)

## Öne çıkan sonuçlar

| Ölçüt | Değer |
|---|---|
| Kart | AMD Kria KR260 (K26 SOM, Zynq UltraScale+ MPSoC) |
| PL tasarımı | `lidar-b1024`: DPUCZDX8G B1024 (IP v4.1) + `lidar_filter` HLS IP, kendi platformu `kr260_lidar` |
| PL kaynakları | LUT %47 · FF %31 · BRAM %75 · DSP %22 · WNS +0.003 ns |
| PL filtre süresi | 0.51 ms / tur (95 ms'lik turun %0.5'i) |
| DPU çıkarım | 0.174 ms / nesne (B1024), 0.149 ms (eski B4096) |
| Model 4, real3 (hiç eğitilmemiş yer), int8 kartta | **48/52 insan**, **2/182 yanlış alarm** (eşik 0.75) |
| Model 4, TEST oda 0.8 m, int8 kartta | 37/39 insan, 4/655 yanlış alarm (bu set eğitimde de kullanıldı) |
| PL ↔ C++ referans eşdeğerliği | 288 tur + 810 sweep turu: 0 uyuşmazlık, en fazla 0.7 µm fark |

![Model sürümleri](figures/graphs/01_model_surumleri_karsilastirma.png)

## Repo yapısı

```
src/
  board_g6/        ŞU ANKİ sürüm (YDLIDAR G6): lidar_scan3d.cpp, start_pl.sh, lidar_pl.hpp, lidar_filter.h, ...
  board_x2/        X2 ile çalışan son sürüm (G6'dan hemen önce, kollar-açık düzeltmesi dahil)
  ai/              AI sunucusu (VART, DPU), CPU yedek sunucusu (numpy), person_test, protokol
  history/         lidar_scan3d.cpp'nin bütün ara sürümleri (eskiden yeniye, bkz. docs/07)
  tools/           yardımcı programlar (face_cam vb.)
training/
  notebooks/       Colab eğitim defterleri (lidar_insan_tespiti, ince_ayar 1..4)
  scripts/         rec_to_npz.py, frontview.py, model.py, sim_dataset.py, train.py, quantize_compile.py,
                   npnet.py + ptload.py (torch olmadan .pt çalıştırma)
models/
  pytorch/         v0 (sentetik), ft1, ft2, ft3 (Model 3), ft4 (Model 4)  — .pt
  xmodel/          B4096 için derlenmiş eski xmodel'ler
  npz/             CPU sunucusu için Model 3 ağırlıkları
vitis/             Vitis AI paketleri (quantize + compile girişleri), ai_entegrasyon paketi
data/
  recordings/      ham etiketli kayıtlar (.rec.txt) + haritalar (.ply), oturum oturum
  datasets/        eğitim/test için hazır npz setleri (X: N×2×48×32, y)
  sweep_dumps/     test koşuları: her sweep'in haritası (zip) + nesne logu
  results/         kart sonuçları (p_dpu), quantize logları, kollar-açık testi
  logs/            seri konsol, dmesg, journalctl (çökme incelemesi)
analysis/          evaluate_models.py, make_figures.py, results/*.csv
figures/
  graphs/          bu repodaki verilerden üretilen grafikler
  analysis/        geliştirme sırasında yapılan analiz görselleri, ekran tasarımları
  screenshots/     terminal / Colab / Kria ekran görüntüleri
  photos/          kurulum fotoğrafları, ekran eskizi
docs/              ayrıntılı dokümantasyon (aşağıda), datasheet'ler (PDF + HTML), referans dokümanlar
```

## Dokümantasyon

| Dosya | İçerik |
|---|---|
| [docs/01_sistem_mimarisi.md](docs/01_sistem_mimarisi.md) | Donanım, bağlantılar, PS/PL iş bölümü, veri akışı |
| [docs/02_algoritmalar.md](docs/02_algoritmalar.md) | Tur başına filtreler, harita, zemin, kümeleme, boyut filtresi, takip, oylama |
| [docs/03_pl_tasarimi.md](docs/03_pl_tasarimi.md) | lidar-b1024, lidar_filter arayüzü, prm tablosu, DPU ayarları, XRT |
| [docs/04_yapay_zeka.md](docs/04_yapay_zeka.md) | PersonNet, ön-görünüm resmi, veri toplama, etiketleme, eğitim, quantize, model sürümleri |
| [docs/05_x2_vs_g6.md](docs/05_x2_vs_g6.md) | İki LiDAR'ın karşılaştırması ve G6 için yapılan kod değişiklikleri |
| [docs/06_sonuclar.md](docs/06_sonuclar.md) | Bütün sayısal sonuçlar, tablolar ve grafikler |
| [docs/07_proje_gecmisi.md](docs/07_proje_gecmisi.md) | Kronoloji: ilk tarama → AI → Docker çökmesi → native DPU → PL → G6 |
| [docs/08_kurulum_ve_calistirma.md](docs/08_kurulum_ve_calistirma.md) | Kartta derleme, başlatma, komut satırı, tuşlar, kalibrasyon |
| [docs/09_tez_ve_tubitak_notlari.md](docs/09_tez_ve_tubitak_notlari.md) | Tez bölüm önerisi, TÜBİTAK 2209 için özgün değer / yöntem / iş paketi metinleri |
| [data/README.md](data/README.md) | Her veri dosyasının ne olduğu, formatı ve nasıl okunacağı |
| [docs/datasheet/](docs/datasheet/) | NodScan datasheet (4 sayfa) ve teknik datasheet (12 sayfa) |

## Hızlı başlangıç (kartta, G6 ile)

```bash
cd ~/lidar
g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d \
    $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) \
    -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp \
    -I/usr/include/xrt -lxrt_coreutil -luuid -pthread
sudo ~/lidar/start_pl.sh          # kontroller + PL yükleme + AI sunucusu + tarama (G6 kalibrasyonu ile)
sudo ~/lidar/start_pl.sh check    # yalnız kontroller
```

Ayrıntı: [docs/08_kurulum_ve_calistirma.md](docs/08_kurulum_ve_calistirma.md).

## Grafikleri yeniden üretmek

```bash
python3 analysis/evaluate_models.py   # 5 model × 6 veri seti, float (torch gerekmez, ~1 dk)
python3 analysis/make_figures.py      # figures/graphs/*.png
```

## Repoda olmayanlar

- **HLS kaynağı `lidar_filter.cpp` ve Vivado/Vitis projesi** (`kr260_lidar` platformu, `lidar-b1024` build'i):
  takım arkadaşında. Arayüz başlığı `lidar_filter.h` ve host tarafı `lidar_pl.hpp` burada. Eklenmesi önerilir.
- **B1024 için derlenmiş xmodel'ler** (`person_cnn_ft4` → md5 `d09c2464e6a46369fd9a94fa1657d4f1`) ve
  `/lib/firmware/xilinx/lidar-b1024/` dosyaları (.bit.bin, .dtbo, .xclbin): kartta.
- G6 ile kaydedilmiş etiketli veri henüz yok; Model 4 G6 verisiyle henüz ölçülmedi.

## Takım

Aykut İsmet Aslantaş ve takım arkadaşı — AMD Kria / empa electronics desteğiyle.
