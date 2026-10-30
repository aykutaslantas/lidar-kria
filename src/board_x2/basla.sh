#!/bin/bash
# basla.sh - kart açılınca her şeyi DOĞRU SIRAYLA ayağa kaldırır:  sudo ~/lidar/basla.sh
# Sıra önemli: person_server DPU'yu tutarken unloadapp/loadapp yapılırsa zocl sürücüsü çekirdek belleğini
# bozuyor ve kart birkaç dakika sonra çöküyor (2026-10-19, seri konsol log'u). Bu yüzden önce sunucu kapanır.
set -u
[ "$(id -u)" -eq 0 ] || { echo "sudo ile çalıştır: sudo ~/lidar/basla.sh"; exit 1; }

echo "1/5 eski person_server kapatılıyor"
docker rm -f person_server >/dev/null 2>&1

echo "2/5 DPU yükleniyor"
xmutil unloadapp >/dev/null 2>&1
xmutil loadapp kv260-benchmark-b4096 || { echo "loadapp başarısız"; exit 1; }

echo "3/5 person_server başlatılıyor"
/home/ubuntu/lidar/ai/person_server_start.sh >/dev/null || { echo "person_server başlatılamadı"; exit 1; }
for i in $(seq 1 20); do
    docker logs person_server 2>&1 | grep -q "person_server ready" && break
    sleep 1
done
docker logs person_server 2>&1 | grep -q "person_server ready" || { echo "person_server hazır değil:"; docker logs person_server; exit 1; }

echo "4/5 masaüstü kapatılıyor (drm için)"
xmutil desktop_disable >/dev/null 2>&1

echo "5/5 sürücü kontrolü"
if dmesg | grep -q _kds_fini_client; then
    echo "UYARI: DPU sürücüsü bozuldu (_kds_fini_client). Taramaya başlamadan kartı yeniden başlat: sudo reboot"
    exit 1
fi
echo "HAZIR. Tarama: cd ~/lidar && sudo ./lidar_scan3d t/t.ply drm mode=top h=1.6 nod=-52:11 tdir=1 level=6 dump=1"
