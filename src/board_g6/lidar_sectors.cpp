// lidar_sectors.cpp - find the blind zone: splits each lidar turn into 12 sectors of 30 degrees and shows,
// per sector, the nearest distance and how many samples had no echo. The sectors that look at the stand /
// board show very short distances or many "no echo" samples.
// Build: g++ -O2 lidar_sectors.cpp -o lidar_sectors $(pkg-config --cflags --libs YDLIDAR_SDK)
// Run:   sudo ./lidar_sectors        (Ctrl+C to stop)
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <string>
#include "CYdLidar.h"

constexpr int SECTORS = 12;                 // 360 / 12 = 30 degrees each

int main()
{
    CYdLidar laser;
    std::string port = "/dev/ttyUSB0";
    laser.setlidaropt(LidarPropSerialPort, port.c_str(), port.size());
    int baud = 115200;
    laser.setlidaropt(LidarPropSerialBaudrate, &baud, sizeof(int));
    int type = TYPE_TRIANGLE;
    laser.setlidaropt(LidarPropLidarType, &type, sizeof(int));
    int dev = YDLIDAR_TYPE_SERIAL;
    laser.setlidaropt(LidarPropDeviceType, &dev, sizeof(int));
    int sample_rate = 3;
    laser.setlidaropt(LidarPropSampleRate, &sample_rate, sizeof(int));
    bool one_way = true;
    laser.setlidaropt(LidarPropSingleChannel, &one_way, sizeof(bool));
    bool no = false;
    laser.setlidaropt(LidarPropIntenstiy, &no, sizeof(bool));
    laser.setlidaropt(LidarPropFixedResolution, &no, sizeof(bool));
    float max_angle = 180.0f, min_angle = -180.0f;
    laser.setlidaropt(LidarPropMaxAngle, &max_angle, sizeof(float));
    laser.setlidaropt(LidarPropMinAngle, &min_angle, sizeof(float));
    float max_range = 8.0f, min_range = 0.0f;   // 0: keep even the closest echoes (the stand is very close)
    laser.setlidaropt(LidarPropMaxRange, &max_range, sizeof(float));
    laser.setlidaropt(LidarPropMinRange, &min_range, sizeof(float));
    float freq = 7.0f;
    laser.setlidaropt(LidarPropScanFrequency, &freq, sizeof(float));
    if (!laser.initialize() || !laser.turnOn()) {
        std::printf("lidar start failed: %s\n", laser.DescribeError());
        return 1;
    }

    LaserScan scan;
    int turn = 0;
    while (ydlidar::os_isOk()) {
        if (!laser.doProcessSimple(scan)) continue;
        if (++turn % 7) continue;               // print about once per second

        float nearest[SECTORS];
        int total[SECTORS] = {}, no_echo[SECTORS] = {};
        for (float& n : nearest) n = 99.0f;
        for (const LaserPoint& p : scan.points) {
            const float deg = p.angle * 180.0f / (float)M_PI;           // -180 .. +180
            const int s = std::min(SECTORS - 1, std::max(0, (int)((deg + 180.0f) / 30.0f)));
            total[s]++;
            if (p.range <= 0) no_echo[s]++;
            else if (p.range < nearest[s]) nearest[s] = p.range;
        }

        std::printf("\033[H\033[2J");           // clear the terminal, cursor to the top
        std::printf("turn %d   (%zu samples)\n\n  sector (deg)      nearest   no echo\n", turn, scan.points.size());
        for (int s = 0; s < SECTORS; s++) {
            const int a = -180 + 30 * s;
            if (nearest[s] < 90.0f)
                std::printf("  %+4d .. %+4d    %5.2f m   %3d / %3d\n", a, a + 30, nearest[s], no_echo[s], total[s]);
            else
                std::printf("  %+4d .. %+4d       --     %3d / %3d\n", a, a + 30, no_echo[s], total[s]);
        }
        std::fflush(stdout);
    }
    laser.turnOff();
    laser.disconnecting();
    return 0;
}
