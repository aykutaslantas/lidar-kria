# 3. PL tasarımı: lidar-b1024

## 3.1 Platform ve bloklar

Kendi minimal KR260 platformu **`kr260_lidar`**: PS, saatler, axi_intc ve HP/HPC portları; PL pini yok.
Vitis 2025.2 ile derlendi; Kria uygulaması olarak yüklenir: `xmutil loadapp lidar-b1024`.

| Blok | Adres | Saat | Kontrol / veri portları |
|---|---|---|---|
| axi_intc_0 | 0x8000_0000 | 100 MHz | HPM0_LPD; çıkış pl_ps_irq0 → GIC SPI 89 |
| DPUCZDX8G_1 (B1024, IP v4.1) | 0xA000_0000 | 300 / 600 MHz | HPM0_FPD; GP0→HPC1, HP0→HP1, HP2→HP3 |
| lidar_filter_1 (HLS) | 0xA001_0000 | 300 MHz | HPM0_FPD; gmem0→HP0, gmem1→HP2 |
| clk_wiz_0, proc_sys_reset ×3 | – | 100 → 300, 600 | her saat için bir reset |

| Kaynak | Kullanılan | Oran |
|---|---|---|
| LUT | 54 624 | %47 |
| Flip-flop | 71 575 | %31 |
| BRAM | 107.5 | %75 |
| DSP | 273 | %22 |
| Timing (WNS) | +0.003 ns | karşılandı |

Grafik: `figures/graphs/11_pl_kaynaklari.png`. Blok tasarım PDF'i: `docs/reference/blok_tasarim_lidar-b1024.pdf`.

## 3.2 Kaldırılmaması gereken iki ayar

1. **Fingerprint**: DPU IP v4.1 fingerprint'in yüksek register'ını (0x1F4) 0 bırakır; bu yüzden her DPU
   programı ortamında `DPUCZDX8G:DPUCZDX8G_1.fingerprint=72339070457545730` ile çalışmalı
   (`start_pl.sh` bunu yapar). xmodel tarafı: B1024 arch fingerprint `0x101000056010402`.
2. **config-afi `<14 0xa00>`**: overlay HPM0/HPM1 FPD'yi 128 bit yapar; 0x0 ile DPU kilitlenir.

Ayrıca: **AI sunucusu çalışırken asla `xmutil unloadapp/loadapp` yapılmaz.** Çalışan sunucunun altından DPU
kaldırılırsa zocl sürücüsü bozulur ve kart birkaç dakika sonra donar (bkz. docs/07, `data/logs/`).

## 3.3 lidar_filter arayüzü (dondurulmuş)

LiDAR turu başına bir çalışma. Arayüz sabittir: yeni filtreler yalnız yeni `prm` indeksi, `ctrl` biti veya
`mode` değeri ekler. Host tarafı `src/board_g6/lidar_pl.hpp` (XRT native API); host, yüklü tasarımın
lidar-b1024 olduğunu xclbin id ile kontrol eder ve kendisi asla tasarım yüklemez. Ortak başlık:
`src/board_g6/lidar_filter.h`.

| Argüman | Tip | İçerik |
|---|---|---|
| in | buffer, gmem0 | n × {açı (rad), menzil (m), servo açısı (°)}, açıya göre sıralı; n ≤ 512 |
| out | buffer, gmem1 | count[0] × {x, y, z, sıra (°)} |
| count | buffer, gmem1 | {tutulan, gürültü diye silinen, pencere dışı, kernel sürümü (2)} |
| prm | buffer, gmem0 | 64 float, her çalışmadan önce yazılır |
| state | buffer, gmem1 | DDR'da grid: 256 tilt × 720 azimut × {menzil, n, sweep} |
| n | skaler | bu turdaki örnek sayısı |
| ctrl | skaler | bit 0 edge, 1 thin, 2 line3, 3 line5, 4 flat mount, 5 mirror, 6 time average, 7 cross median |
| mode | skaler | 0 = tur işle, 1 = grid'i temizle (başta, step veya montaj değişince) |

| # | prm | Kullanılan | Anlam |
|---|---|---|---|
| 0–1 | P_MIN_R, P_MAX_R | 0.25, 8 (G6: 16) m | menzil kapısı |
| 2–3 | P_EDGE_JUMP, P_EDGE_GAP_DEG | 0.30 m, 4° | kenar filtresi |
| 4 | P_SAME_M | 0.15 m | çizgi medyanı: başka yüzey |
| 5–11 | P_FOV, P_FWD, P_LEVEL, P_TDIR, P_ARM_X/Y/Z | komut satırından | düz montaj geometrisi |
| 12–16 | P_UP_DEG … P_FRONT | −91.75°, 60°, … | yan montaj geometrisi (mode=top'ta kullanılmaz) |
| 17–20 | P_EDGE_MARGIN, P_SMOOTH_REL, P_SPIKE_MIN, P_SPIKE_REL | 0.05, 0.08, 0.05, 0.10 | mixed pixel ve spike kuralları |
| 21–22 | P_GOAL, P_SWEEP | tur başına | bu turun tilt bin'i ve sweep no |
| 23–25 | P_TILT_MIN, P_TILT_BIN, P_AZ_BIN | −90°, step, 1° | grid düzeni |
| 26–28 | P_TAVG_SAME, P_TAVG_MAX_N, P_CROSS_SAME | 0.10 m, 4, 0.15 m | grid filtreleri |
| 29–63 | – | – | gelecekteki filtreler için boş |

**Eşdeğerlik testi**: kartta 288 tur + 810 sweep turu, C++ referansıyla 0 uyuşmazlık, en fazla 0.7 µm fark.
**Süre**: 0.51 ms / tur (XRT çağrısı dahil). `pl=0` veya `p` tuşu ile aynı filtreler CPU'da çalışır.

G6 ile: `thin_turn` sayesinde her tur ≤ 400 örnek → `LF_MAX_N = 512`'ye sığar; IP değişmedi
(`static_assert(THIN_TARGET <= LF_MAX_N)`).

## 3.4 Kartta dosyalar

| Yol | İçerik |
|---|---|
| /lib/firmware/xilinx/lidar-b1024/ | .bit.bin, .dtbo, .xclbin, shell.json |
| /etc/vart.conf (yedek vart.conf.b4096) | VART'ı lidar-b1024 xclbin'ine yönlendirir |
| ~/lidar/ai/person_b1024/person_cnn.xmodel | Model 4, B1024 (md5 d09c2464e6a46369fd9a94fa1657d4f1) |
| person_cnn_ft3_b1024.xmodel | Model 3, yedek |

## 3.5 Kavramlar (sunum / tez için kısa sözlük)

- **xmutil / dfx-mgr**: Kria uygulamalarını (bitstream + device tree overlay + xclbin) yükleyip kaldırır.
- **fpga_manager / PCAP**: Linux'un bitstream'i PL'ye yazdığı yol; **CRAM** PL'nin konfigürasyon belleği.
- **Overlay (.dtbo)**: PL'deki IP'leri Linux'a tanıtan device tree parçası.
- **XRT / zocl**: Xilinx runtime; zocl kernel sürücüsü buffer (BO) ayırır, CU (compute unit) çalıştırır.
- **CMA**: DPU/IP'nin kullandığı fiziksel ardışık bellek.
- **VART**: Vitis AI runtime; xmodel'i DPU'da çalıştıran kütüphane.
- **BRAM**: PL içindeki blok RAM (DPU'nun yerel tamponları; %75 kullanım).
