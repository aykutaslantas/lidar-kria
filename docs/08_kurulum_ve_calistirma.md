# 8. Kurulum ve çalıştırma

## 8.1 Kartta yazılım sürümleri

| Bileşen | Sürüm |
|---|---|
| OS | Ubuntu 22.04, kernel 5.15.0-1080-xilinx-zynqmp (kernel paketleri `apt-mark hold`) |
| XRT / zocl | 2.13.479 |
| Vitis AI runtime | vitis-ai-runtime / vitis-ai-library 2.5 (native, ppa:xilinx-apps) |
| PL araçları | Vitis 2025.2, Vitis HLS; DPUCZDX8G IP v4.1 (Vitis AI 3.0 TRD) |
| Model araçları | PyTorch (Colab) → Vitis AI 2.5 docker (quantizer + vai_c_xir), PC'de |
| Kütüphaneler | YDLIDAR SDK, DynamixelSDK (dxl_sbc_cpp), OpenCV 4, XRT native API |

## 8.2 Dosyaları karta koymak

`src/board_g6/` içindekiler → `~/lidar/`; `src/ai/person_server.cpp` → `~/lidar/ai/`.
Windows'tan scp: her kaynak dosya ayrı tırnakla yazılmalı ve hedef verilmeli (`... ubuntu@<ip>:~/lidar/`).

## 8.3 Derleme

```bash
cd ~/lidar
g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d \
    $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) \
    -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp \
    -I/usr/include/xrt -lxrt_coreutil -luuid -pthread
# servo yoksa: servo_dynamixel.cpp yerine servo_stub.cpp

cd ~/lidar/ai
g++ -std=c++17 -O2 person_server.cpp -o person_server_native -lvart-runner -lxir -pthread
```

## 8.4 Çalıştırma

1. LiDAR, U2D2 ve monitörü bağla; servo 12 V'u aç; kartı aç; 1–2 dk bekle.
2. SSH (`ssh ubuntu@<kart-ip>`) veya seri konsol 115200 (önce `sudo dmesg -n 1`).
3. `sudo ~/lidar/start_pl.sh` — 8 adım: dosya kontrolleri → AI sunucularını durdur → `xmutil unloadapp` +
   `xmutil loadapp lidar-b1024` → `/etc/vart.conf` → `person_server_native` (fingerprint ortam değişkeniyle),
   "person_server ready" bekle → `xmutil desktop_disable` → tarama (`SCAN_OPTS`).
   - `sudo ~/lidar/start_pl.sh check` yalnız kontrol eder.
   - `sudo ~/lidar/start_pl.sh drm ...` kendi seçeneklerinle başlatır.
4. Durdurma: `q` (servo eve döner). Kapatma: `sudo poweroff`.

X2 ile (eski): `sudo ./lidar_scan3d drm mode=top h=0.8 nod=-30:45 tdir=1 level=6 mirror=1 pl=1`
(`src/board_x2/start_pl.sh`). **G6'ya X2 bayrakları verilmez** — G6 kalibrasyonu `start_pl.sh`'te.

Haritayı kaydetmek: `.ply` adı ver (`sudo ./lidar_scan3d t/oda.ply drm ...`); her sweep'i kaydetmek `dump=1`.
Eğitim kaydı: `record=human` / `record=other`.

## 8.5 Komut satırı seçenekleri

| Seçenek | Varsayılan | Etki |
|---|---|---|
| drm / window | – | monitörde (DRM) / masaüstü penceresinde |
| mode=top | – | düz montaj, insan tespiti modu |
| h=M | 2.2 | LiDAR yüksekliği (m); yalnız nod= verilmezse tilt aralığını hesaplamak için |
| nod=LO:HI | otomatik | tilt aralığı (°; 0 = yatay, + = yukarı) |
| near= far= | 1 / 4 | insanların tam görünmesi gereken mesafeler (otomatik tilt) |
| fov=DEG | 180 | azimut penceresi |
| fwd= level= tdir= mirror= | 180 / 0 / 1 / 0 | kalibrasyon |
| step=DEG | 0.9 | tur başına tilt adımı |
| hz=5..12 | 7 | (G6) tarama hızı |
| pl=0\|1 | 1 | filtreler PL'de / CPU'da |
| line=3\|5\|0, cross=1, tavg=1 | 3 / 0 / 0 | çizgi medyanı, çapraz medyan, zaman ortalaması |
| thin=0\|1, size=0\|1 | 1 / 1 | ince nesne kuralı, boyut filtresi |
| bg=N, ground=0 | 0 / açık | boş odayı ilk N sweep'te öğren; zemin tespitini kapat |
| record=human\|other, dump=1 | – | eğitim kaydı, her sweep'i kaydet |
| ai=0 \| ai=YOL | açık | AI kapalı / başka socket |
| lat=MS hold=0 verbose=1 | – | servo zaman ofseti / sonda servoyu bırak / tur başına satır |

## 8.6 Tuşlar

`q` çık · `s` dur/başla (durunca kaydeder) · `p` PL↔CPU · `1..5` filtreler · `b` boş odayı yeniden öğren ·
`m` mesh/nokta · `c` renk modu · `a d i k + - t f space` görünüm · `z x` adım · `[ ]` servo zaman ofseti ·
`v` tur başına satır.

## 8.7 Montaj ve kalibrasyon

| LiDAR yüksekliği | Komut | Not |
|---|---|---|
| 0.8 m (önerilen, Model 4 burada eğitildi) | h=0.8 nod=-30:45 | 1.8 m kişinin kafası ~1 m'den itibaren tam |
| 0.86 m (G6, 3D baskı montaj) | h=0.86 nod=-30:35 | start_pl.sh |
| 0.5 m | h=0.5 nod=-10:28 … -15:35 | canlı kontrol |
| zemin (~5–10 cm) | h=0.1 nod=-15:50 | bu yükseklik için eğitilmedi |
| 1.6 m raf | h=1.6 nod=-52:11 | eski kurulum (Model 3) |

Kural: üst sınır, en kısa çalışma mesafesi d'de kafayı görmeli: üst ≥ atan((1.8 m − yükseklik) / d).
Alt sınır zemini göstermeli (zemin tespiti için).

| Seçenek | Nasıl bulunur |
|---|---|
| tdir=±1 | zemin tarayıcının üstünde çıkıyorsa / "ground not found" → diğer işaret |
| level=DEG | terminal zemin eğimini gösterir: ~0 olana kadar level'a ekle |
| mirror=0\|1 | tarayıcının soluna dur: sağda görünüyorsan mirror'ı değiştir |
| fwd=DEG | ~1 m önüne kutu koy, açılışta "nearest echo" açısını oku |
| lat=MS | zemin/duvar iki kat görünüyorsa `[ ]` ile tek kata indir |

## 8.8 Terminal mesajları

| Mesaj | Anlam |
|---|---|
| PL filter: lidar_filter IP ready | PL filtre kullanılıyor |
| PL filter: lidar-b1024 is not the loaded design … CPU filters | önce start_pl.sh (tarama yine çalışır) |
| [ai] connected to person_server | AI bağlantısı var |
| [ai] lost person_server … trying again every 2 s | AI sunucusu durdu / 1 s içinde cevap vermedi |
| HUMAN DETECTED: object N at D m, B deg, p P | sweep sonunda insan onaylandı |
| sweep done in T s, … turns missed … | sweep başına zamanlama |
