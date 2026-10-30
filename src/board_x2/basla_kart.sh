#!/bin/bash
# basla.sh - kart açılınca her şeyi DOĞRU SIRAYLA ayağa kaldırır:  sudo ~/lidar/basla.sh
# Sıra önemli: person_server DPU'yu tutarken unloadapp/loadapp yapılırsa zocl sürücüsü çekirdek belleğini
# bozuyor ve kart birkaç dakika sonra çöküyor (2026-10-19, seri konsol log'u). Bu yüzden önce sunucu kapanır.
# 2026-10-19 eklenenler: sunucu kapanmazsa (takılı kalmışsa) DPU'ya dokunmadan durur; lidar_scan3d.cpp
# değiştiyse önce derler; dump için t/ klasörünü açar.
set -u
[ "$(id -u)" -eq 0 ] || { echo "sudo ile çalıştır: sudo ~/lidar/basla.sh"; exit 1; }
L=/home/ubuntu/lidar

echo "1/6 eski person_server kapatılıyor"
docker rm -f person_server >/dev/null 2>&1
if docker ps -a --format '{{.Names}}' | grep -qx person_server; then
    # takılı kalmış bir sunucu DPU'yu hâlâ tutuyor: şimdi unloadapp yapmak tam olarak çökme durumu
    echo "person_server kapatılamadı (takılı kalmış). DPU'ya dokunmadım. Önce: sudo reboot"
    exit 1
fi

echo "2/6 DPU yükleniyor"
xmutil unloadapp >/dev/null 2>&1
# xmutil hata verse bile çıkış kodu 0 olabiliyor ("load Error: -1"): çıktıya ve listapps'e bakılır
out=$(xmutil loadapp kv260-benchmark-b4096 2>&1); echo "$out"
if echo "$out" | grep -qi error || ! xmutil listapps 2>/dev/null | grep -E '^\s*kv260-benchmark-b4096\s' | grep -qE '\s0\s*$'; then
    echo "DPU yüklenemedi. Bak: sudo xmutil listapps ; sudo dmesg | tail -30"
    echo "Genelde çözüm: sudo reboot, sonra tekrar sudo ~/lidar/basla.sh"
    exit 1
fi

echo "3/6 person_server başlatılıyor"
$L/ai/person_server_start.sh || { echo "person_server başlatılamadı"; exit 1; }
for i in $(seq 1 20); do
    docker logs person_server 2>&1 | grep -q "person_server ready" && break
    sleep 1
done
docker logs person_server 2>&1 | grep -q "person_server ready" || { echo "person_server hazır değil:"; docker logs person_server; exit 1; }

echo "4/6 masaüstü kapatılıyor (drm için)"
xmutil desktop_disable >/dev/null 2>&1

echo "5/6 sürücü kontrolü"
if dmesg | grep -q _kds_fini_client; then
    echo "UYARI: DPU sürücüsü bozuldu (_kds_fini_client). Taramaya başlamadan kartı yeniden başlat: sudo reboot"
    exit 1
fi

echo "6/6 lidar_scan3d kontrolü"
sudo -u ubuntu mkdir -p $L/t                 # dump=1 her süpürmeyi buraya yazar
if [ ! -x $L/lidar_scan3d ] || [ $L/lidar_scan3d.cpp -nt $L/lidar_scan3d ]; then
    echo "    lidar_scan3d.cpp değişmiş: derleniyor (~1 dk)"
    ( cd $L && sudo -u ubuntu g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d \
        $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp -pthread ) \
        || { echo "derleme başarısız: yukarıdaki hatalara bak"; exit 1; }
fi

echo "HAZIR. Tarama: cd ~/lidar && sudo ./lidar_scan3d t/t.ply drm mode=top h=1.6 nod=-52:11 tdir=1 level=6 dump=1"
echo "      (dump=1 her süpürmede t/ içine ~0.4 MB yazar; testler bitince dump=1'i kaldır ya da t/'yi temizle)"
