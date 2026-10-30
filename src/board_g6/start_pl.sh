#!/bin/bash
# start_pl.sh - after every boot: checks everything, then starts the whole system and the scan:
#   our own design lidar-b1024 (DPU B1024 + lidar_filter IP), the AI server on the DPU (natively, no Docker) and
#   lidar_scan3d on the monitor.
# Run:  sudo ~/lidar/start_pl.sh                 checks, starts, scans with the default options (SCAN_OPTS below)
#       sudo ~/lidar/start_pl.sh drm ...        the same, but lidar_scan3d gets YOUR options instead
#       sudo ~/lidar/start_pl.sh check            only the checks (nothing is stopped, loaded or started)
# Order matters: every AI server is stopped BEFORE the FPGA is unloaded / loaded (unloading the DPU under a running
# server corrupts the zocl driver and the board crashes later).
set -u
[ "$(id -u)" -eq 0 ] || { echo "run with sudo: sudo ~/lidar/start_pl.sh"; exit 1; }
L=/home/ubuntu/lidar
APP=lidar-b1024
FW=/lib/firmware/xilinx/$APP
FP="DPUCZDX8G:DPUCZDX8G_1.fingerprint=72339070457545730"   # DPU IP v4.1 leaves the fingerprint's high half empty
LIDAR=/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0
# 2026-10-27 G6 on the 3D-printed mount, fitted from a calibration capture (the floor flat to 9 mm, 0.86 m below):
# the G6 sits flipped compared with the X2 (tdir=-1 mirror=0), straight ahead is lidar angle 207.5, 12 turns a second
# step=1.2: 4.7 s per sweep instead of 5.9 at 0.9 (a 12 Hz G6 turn has a sample every ~1.1 deg anyway)
SCAN_OPTS="drm mode=top h=0.86 nod=-30:35 fwd=207.5 tdir=-1 level=7.75 mirror=0 hz=12 step=1.2"

ERR=0
ok()   { echo "    ok    $*"; }
bad()  { echo "    FAIL  $*"; ERR=1; }
warn() { echo "    WARN  $*"; }

# ---------------------------------------------------------------- checks (nothing is changed here)
echo "1/8 checking files"
MODEL=""
for m in $L/ai/person_b1024/person_cnn.xmodel $L/ai/person_b1024/person_cnn_b1024/person_cnn.xmodel; do
    [ -f "$m" ] && MODEL=$m && break
done
[ -n "$MODEL" ] && ok "AI model $MODEL" || bad "no B1024 model (person_cnn.xmodel) in $L/ai/person_b1024"
[ -x $L/ai/person_server_native ] && ok "AI server program" || bad "$L/ai/person_server_native missing"
for f in $APP.bit.bin $APP.dtbo $APP.xclbin shell.json; do
    [ -f $FW/$f ] && ok "$FW/$f" || bad "$FW/$f missing"
done
for f in lidar_scan3d.cpp servo_dynamixel.cpp servo.hpp lidar_pl.hpp lidar_filter.h person_frontview.hpp person_protocol.hpp; do
    [ -f $L/$f ] || bad "$L/$f missing"
done
[ $ERR -eq 0 ] && ok "lidar_scan3d sources"

echo "2/8 checking devices"
[ -e $LIDAR ] && ok "lidar (CP2102) -> $(readlink -f $LIDAR)" || bad "lidar not found: is its USB cable plugged in?"
U2D2=$(ls /dev/serial/by-id/ 2>/dev/null | grep -i ftdi | head -1)
[ -n "$U2D2" ] && ok "servo adapter U2D2 (FTDI) -> $(readlink -f /dev/serial/by-id/$U2D2)" \
               || bad "U2D2 not found: is its USB cable plugged in and the servo power on?"
if grep -qx connected /sys/class/drm/card*-*/status 2>/dev/null; then ok "monitor connected"
else warn "no monitor found (the scan still runs and saves the .ply, but you see nothing)"; fi

echo "3/8 checking the drivers"
if dmesg | grep -qE "_kds_fini_client|kds_alloc_command"; then
    bad "the DPU driver (zocl) crashed earlier in this boot: sudo reboot first"
else ok "zocl driver healthy"; fi

if [ $ERR -ne 0 ]; then echo "STOPPED: fix the FAIL lines above, then run again."; exit 1; fi
if [ "${1:-}" = "check" ]; then echo "all checks passed (check only: nothing started)"; exit 0; fi

# ---------------------------------------------------------------- start
echo "4/8 stopping the old AI servers"
pkill -f person_server_native; pkill -f person_server_cpu.py; docker rm -f person_server >/dev/null 2>&1
pkill -x lidar_scan3d
sleep 1
if pgrep -f "person_server_native|person_server_cpu" >/dev/null; then
    echo "an AI server could not be stopped (stuck): DPU not touched. First: sudo reboot"; exit 1
fi
ok "no AI server running"

echo "5/8 loading $APP into the FPGA"
xmutil unloadapp >/dev/null 2>&1
out=$(xmutil loadapp $APP 2>&1)
if echo "$out" | grep -qi error || ! xmutil listapps 2>/dev/null | grep -E "^\s*$APP\s" | grep -qE '\s0,?\s*$'; then
    echo "$out"; echo "$APP did not load. Look: sudo xmutil listapps ; sudo dmesg | tail -30"; exit 1
fi
ok "$APP active"
echo "firmware: $FW/$APP.xclbin" > /etc/vart.conf
ok "/etc/vart.conf -> $APP"

echo "6/8 AI server on the DPU B1024"
cd $L/ai
nohup env "$FP" ./person_server_native "$MODEL" $L/ai/person.sock > $L/ai/dpu.log 2>&1 &
for i in $(seq 1 20); do grep -q "person_server ready" $L/ai/dpu.log && break; sleep 1; done
grep -q "person_server ready" $L/ai/dpu.log || { echo "AI server not ready:"; cat $L/ai/dpu.log; exit 1; }
ok "AI server ready (log: ~/lidar/ai/dpu.log)"

echo "7/8 lidar_scan3d"
sudo -u ubuntu mkdir -p $L/t
cd $L
if [ ! -x lidar_scan3d ] || [ -n "$(find lidar_scan3d.cpp lidar_pl.hpp lidar_filter.h servo_dynamixel.cpp -newer lidar_scan3d 2>/dev/null)" ]; then
    echo "    sources changed: building (~1 min)"
    sudo -u ubuntu g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d \
        $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp \
        -I/usr/include/xrt -lxrt_coreutil -luuid -pthread \
        || { echo "build failed: look at the errors above"; exit 1; }
fi
ok "lidar_scan3d up to date"
xmutil desktop_disable >/dev/null 2>&1
ok "desktop off (the monitor is free for the scan)"

echo "8/8 starting the scan (q = quit; the AI server keeps running)"
[ $# -gt 0 ] && SCAN_OPTS="$*"
echo "    ./lidar_scan3d $SCAN_OPTS"
echo "    look for:  PL filter: lidar_filter IP ready"
exec ./lidar_scan3d $SCAN_OPTS
