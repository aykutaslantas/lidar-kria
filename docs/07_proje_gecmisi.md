# 7. Proje geçmişi (kronoloji)

Tarihler dosya zaman damgalarından ve loglardan. Kod sürümleri `src/history/` altında.

| Tarih (2026) | Adım | Dosyalar |
|---|---|---|
| 12 Ekim | İlk servo testi (Python), salınım; Dynamixel sürücüsü (C++); ilk 3D tarama, yan montaj (X2 yan yatık, servo pan) | `src/history/early/motor_test.py`, `salinim.py`, `servo_dynamixel_v0.cpp`, `lidar_scan3d_v0_first.cpp`, `data/recordings/ilk_haritalar/room*.ply` |
| 12–13 Ekim | Ön-görünüm resmi, sentetik veri (dijital ikiz), PersonNet v0; gerçek kayıt modu (`record=`), ilk gerçek veri (real1/2/3) | `training/notebooks/lidar_insan_tespiti.ipynb`, `ince_ayar.ipynb` |
| 13 Ekim | İlk DPU: KV260 benchmark B4096 uygulaması, Vitis AI 2.5 Docker; ft1 xmodel kartta 0.149 ms | `data/results/board_results_b4096_2026-10-13.txt`, `docs/reference/KV260_DPU_B4096_Setup_Guide.txt` |
| 14 Ekim | Sandalye/mont yanlış alarmları → ft2; sürekli tarama, harita | `lidar_scan3d-1.cpp`, `ince_ayar2.ipynb` |
| 14 Ekim | **Çökme incelemesi**: sistem ~8. sweep'te donuyor ("lost person_server"). journalctl/dmesg: zocl `kds_alloc_command`, `cu_remove … bad state`, "OF: memory leak". Sebep: AI sunucusu çalışırken DPU uygulamasının kaldırılıp yüklenmesi | `data/logs/journalctl_crash_*.txt`, `dmesg_dpu_crash_cu_remove.txt` |
| 16 Ekim | Tepe modu (LiDAR rafta 1.6 m, düz, servo eğiyor) → ft3 = Model 3; zemin, yüzey (mesh), kafa birleştirme | `lidar_scan3d_kart.cpp`, `-2.cpp`, `tepe/`, `ince_ayar3.ipynb` |
| 16–19 Ekim | Docker kaldırıldı → **native VART**; filtreler önce CPU'da, sonra **PL'ye** (lidar_filter HLS); arkadaşın kendi PL tasarımı **lidar-b1024** (DPU B1024 + lidar_filter, kendi platformu); seri konsol logları | `lidar_scan3d_kart2..4.cpp`, `before_pl.cpp`, `data/logs/seri_konsol_*.log` |
| 19 Ekim | Ekran yeniden tasarımı, oylama, tek sweep kararı, eşik 0.8 → 0.75 | `lidar_scan3d_oylama.cpp`, `_esik08.cpp`, `_tek_sweep.cpp` |
| 19–20 Ekim | LiDAR yere/0.5 m/0.8 m'ye indirildi: zemin tespiti düzeltmesi (`GROUND_MIN_DROP` 0, h ≥ 0) | `lidar_scan3d_zemin.cpp` |
| 20 Ekim | TEST odası kaydı (0.8 m, bos1/insan1/bos2), statik nesne kuralı; **kollar açık** sorunu → `SIZE_W_BAND` 1.2 m; Model 4 (ft4) eğitimi, B1024'e quantize/compile, kartta doğrulama → Model 4 yayında | `kayit/TEST`, `kol.log.txt`, `ince_ayar4.ipynb`, `vitis_paket4.zip`, `p_dpu_model4_real3_b1024.txt` |
| 21 Ekim | Canlı kayıt (CANLI), datasheet'ler (4 ve 12 sayfa), AMD Day flyer | `kayit/CANLI`, `docs/datasheet/` |
| 27 Ekim | **YDLIDAR G6** takıldı; 512000 baud, `thin_turn`, 3D baskı montaj, kalibrasyon (`tdir=-1 mirror=0 fwd=207.5 level=7.75`), ayna hatası düzeltmesi, yeni arayüz | `src/board_g6/` |

## 7.1 Çökme incelemesinden çıkan kural

Belirti: ~8. sweep'te "[ai] lost person_server", birkaç dakika sonra kart tamamen donuyor.
Loglarda: `cu_drv CU.3.auto: xrt_cu_intr_thread: CU[0] thread end, bad state 0`, `cu_remove`,
`OF: ERROR: memory leak, expected refcount 1 instead of 2`.
Çözüm yolu: (1) Docker kaldırıldı, VART native; (2) PL tasarımı kendi platformuyla yeniden kuruldu (lidar-b1024);
(3) `start_pl.sh`: **önce bütün AI sunucularını durdur, sonra unload/load**. Kural datasheet'e de yazıldı.

## 7.2 Sürüm dosyaları (src/history)

| Dosya | Not |
|---|---|
| early/lidar_scan3d_v0_first.cpp, v0b, v0c | ilk taramalar (12–13 Ekim) |
| lidar_scan3d-1.cpp | 14 Ekim |
| lidar_scan3d_before_ai.cpp | AI entegrasyonundan önce |
| lidar_scan3d_harita.cpp, _esik08.cpp | harita, eşik 0.8 |
| lidar_scan3d_kart.cpp, -2.cpp | 16 Ekim, tepe modu |
| lidar_scan3d_before_filters.cpp, _new.cpp, _kart2.cpp | filtrelerden önce/sonra |
| lidar_scan3d_birlesik.cpp, _kafa.cpp | birleşik sürüm, kafa birleştirme |
| lidar_scan3d_kart3.cpp, _oylama.cpp | oylama |
| lidar_scan3d_kart4.cpp, _dpu_seyrek.cpp, _tek_sweep.cpp, _size1m.cpp | DPU seyrek çağrı, tek sweep kararı, boyut |
| lidar_scan3d_zemin.cpp, _pc_last.cpp | zemin düzeltmesi |
| lidar_scan3d_before_pl.cpp | PL'ye geçmeden önce |
| lidar_scan3d_before_g6.cpp (= src/board_x2) | X2'nin son hali, kollar-açık düzeltmesi |
