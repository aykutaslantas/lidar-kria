#!/bin/bash
# start_pl.sh - after every boot: our own design lidar-b1024 (DPU B1024 + lidar_filter IP) and the AI server on the
# DPU, natively (no Docker). Run:  sudo ~/lidar/start_pl.sh   then start lidar_scan3d (the line it prints at the end).
# Order matters: every AI server is stopped BEFORE the FPGA is unloaded / loaded (unloading the DPU under a running
# server corrupts the zocl driver and the board crashes later).
set -u
[ "$(id -u)" -eq 0 ] || { echo "run with sudo: sudo ~/lidar/start_pl.sh"; exit 1; }
L=/home/ubuntu/lidar
APP=lidar-b1024
FP="DPUCZDX8G:DPUCZDX8G_1.fingerprint=72339070457545730"   # DPU IP v4.1 leaves the fingerprint's high half empty
MODEL=""
for m in $L/ai/person_b1024/person_cnn.xmodel $L/ai/person_b1024/person_cnn_b1024/person_cnn.xmodel; do
    [ -f "$m" ] && MODEL=$m && break
done
[ -n "$MODEL" ] || { echo "no B1024 model (person_cnn.xmodel) in $L/ai/person_b1024"; exit 1; }

echo "1/5 stopping the old AI servers"
pkill -f person_server_native; pkill -f person_server_cpu.py; docker rm -f person_server >/dev/null 2>&1
sleep 1
if pgrep -f "person_server_native|person_server_cpu" >/dev/null; then
    echo "an AI server could not be stopped (stuck): DPU not touched. First: sudo reboot"; exit 1
fi

echo "2/5 loading $APP"
xmutil unloadapp >/dev/null 2>&1
out=$(xmutil loadapp $APP 2>&1); echo "$out"
if echo "$out" | grep -qi error || ! xmutil listapps 2>/dev/null | grep -E "^\s*$APP\s" | grep -qE '\s0,?\s*$'; then
    echo "$APP did not load. Look: sudo xmutil listapps ; sudo dmesg | tail -30"; exit 1
fi

echo "3/5 /etc/vart.conf -> $APP"
echo "firmware: /lib/firmware/xilinx/$APP/$APP.xclbin" > /etc/vart.conf

echo "4/5 AI server on the DPU B1024 ($MODEL)"
cd $L/ai
nohup env "$FP" ./person_server_native "$MODEL" /home/ubuntu/lidar/ai/person.sock > $L/ai/dpu.log 2>&1 &
for i in $(seq 1 20); do grep -q "person_server ready" $L/ai/dpu.log && break; sleep 1; done
grep -q "person_server ready" $L/ai/dpu.log || { echo "AI server not ready:"; cat $L/ai/dpu.log; exit 1; }
grep "model" $L/ai/dpu.log | head -1

echo "5/5 desktop off (for drm)"
xmutil desktop_disable >/dev/null 2>&1

echo "READY. Log of the AI server: ~/lidar/ai/dpu.log   Scan:"
echo "  cd ~/lidar && sudo ./lidar_scan3d t/t.ply drm mode=top h=1.6 nod=-52:11 tdir=1 level=6 mirror=1"
