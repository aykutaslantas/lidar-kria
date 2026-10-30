#!/bin/bash
# person_server_start.sh - starts person_server in the lidar-ai container, in the background, on the board.
# Once after every reboot, before or after lidar_scan3d (it keeps trying to connect):
#   sudo xmutil unloadapp; sudo xmutil loadapp kv260-benchmark-b4096
#   ~/lidar/ai/person_server_start.sh
# person_server must have been built once inside the container (see README_ai.txt); the binary stays in ~/lidar/ai.
sudo docker rm -f person_server >/dev/null 2>&1          # an old one still running
sudo docker run --rm -d --name person_server --privileged --net=host \
  -v /dev:/dev -v /sys:/sys -v /run:/run \
  -v /lib/firmware/xilinx:/lib/firmware/xilinx -v /etc/vart.conf:/etc/vart.conf \
  -v /home/ubuntu/lidar:/lidar -w /lidar/ai \
  -v /home/ubuntu/lidar/ai/models:/usr/share/vitis_ai_library/models \
  lidar-ai ./person_server && \
echo "person_server started.  log: sudo docker logs -f person_server   stop: sudo docker stop person_server"
