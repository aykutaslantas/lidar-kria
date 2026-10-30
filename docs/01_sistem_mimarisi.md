# 1. Sistem mimarisi

## 1.1 Fikir

Bir 2D LiDAR her turda yalnız **bir yatay dilim** ölçer. LiDAR'ı bir servo kolunun üstüne düz yatırıp kolu
yukarı-aşağı eğerek (nod / tilt) dilimleri farklı açılarda alırız; bir tam eğme hareketi (**sweep**) boyunca
toplanan dilimler odanın 3D haritasını verir. Bu, pahalı bir 3D LiDAR yerine ~100 $'lık bir 2D LiDAR ve bir
servo ile 3D algılama demektir. Bedeli: harita her ~5–7 s'de bir yenilenir (bir sweep).

## 1.2 Donanım

| Parça | Bağlantı | Linux aygıtı / ayar |
|---|---|---|
| AMD Kria KR260 (K26 SOM, Zynq UltraScale+ MPSoC: 4× Cortex-A53 + PL) | 12 V | Ubuntu 22.04, kernel 5.15.0-1080-xilinx-zynqmp |
| YDLIDAR X2 (ilk sensör) | USB (CP2102) | 115200 baud, tek yönlü, ~250 örnek/tur, 10.5 tur/s |
| YDLIDAR G6 (YDG6SP5V, şimdiki sensör) | USB (CP2102) | 512000 baud, çift yönlü, 18000 örnek/s, 5–12 tur/s |
| Dynamixel XM430 servo | U2D2 (FTDI) USB, servoya ayrı 12 V | ID 0, 57600 baud, protokol 2.0 |
| Monitör | DisplayPort | DRM, 640 × 480 (masaüstü kapatılır) |
| PC (isteğe bağlı) | Ethernet (SSH/scp) veya KR260 USB-UART seri konsol 115200 | |

LiDAR kolda **düz** durur ("flat mount", `mode=top`); servo tarama düzlemini eğer. Program aygıtları
`/dev/serial/by-id/...` ile açtığı için USB takma sırası önemli değildir. PL hiçbir pin kullanmaz.

Kurulum fotoğrafları: `figures/photos/kurulum_dolap_ustu.png`, `figures/photos/kurulum_masa.png`.

## 1.3 PS / PL iş bölümü

```
             ┌──────────────────────────── KR260 ─────────────────────────────┐
 LiDAR ──USB─┤ PS (ARM A53, Linux)                     PL (FPGA, lidar-b1024)   │
 Servo ──USB─┤  ana thread: tur oku, servo açısı ata ──► lidar_filter (HLS)      │
             │        ▲  sonuç: x,y,z noktaları  ◄──────  filtre + geometri    │
             │  worker thread: harita, zemin, kümeleme,                        │
             │        takip, mesh, çizim                                       │
             │  her sweep: nesne → 2×48×32 resim ──socket──► person_server ──► DPU B1024 (PersonNet int8)
             │        ◄──────────────── p(insan) ──────────────────────────────│
 Monitör ◄DP─┤  DRM çizimi                                                     │
             └─────────────────────────────────────────────────────────────────┘
```

- **Kontrol yolu**: CPU, IP register'larını **HPM0_FPD** üzerinden yazar; IP'ler "done" bilgisini
  **axi_intc** → GIC SPI 89 ile verir.
- **Veri yolu**: `lidar_filter` ve DPU ortak DDR'ı **HP/HPC** portlarından doğrudan okur/yazar. HP portları
  cache-coherent olmadığı için host her çağrıdan önce/sonra `bo.sync` yapar.
- **Yazılım yığını**: XRT 2.13 / zocl, Vitis AI runtime (VART) 2.5 native (Docker yok), OpenCV 4,
  YDLIDAR SDK, DynamixelSDK.

## 1.4 Programlar

| Program | Görev |
|---|---|
| `lidar_scan3d` (C++) | Ana program: LiDAR + servo + PL filtre + harita + nesneler + çizim + AI istemcisi |
| `person_server_native` (C++, VART) | Unix socket'ten resimleri alır, DPU'da PersonNet çalıştırır, p döner |
| `person_server_cpu.py` (numpy) | Aynı protokolle CPU yedek sunucusu (DPU yokken) |
| `start_pl.sh` | Açılıştan sonra: kontroller → AI sunucularını durdur → `xmutil loadapp lidar-b1024` → vart.conf → AI sunucusu → masaüstünü kapat → tarama |

## 1.5 Thread yapısı ve zamanlama

- **Ana thread**: her LiDAR turunu alır, sıralar, her örneğe ölçüldüğü andaki servo açısını verir (sürekli
  hareket), turu PL'ye gönderir (0.51 ms), dilimi haritaya koyar, servoyu sürer. Hiç tur kaçırmaz.
- **Worker thread** (başka çekirdek): 3D gürültü filtresi, zemin, kümeleme, boyut filtresi, takip, mesh, çizim
  (80–200 ms, harita büyüklüğüne bağlı).
- **AI**: sweep bitince tüm nesneler tek istekte gönderilir; istemci 1 s zaman aşımıyla bekler, hata olursa
  2 s'de bir yeniden bağlanır; tarama hiçbir zaman AI'yı beklemez.

Zamanlama grafiği: `figures/graphs/10_zamanlama.png`.
