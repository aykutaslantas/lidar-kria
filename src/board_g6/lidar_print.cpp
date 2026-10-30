// lidar_print.cpp - YDLIDAR X2 with the YDLidar SDK: prints the distance straight ahead and the
// nearest obstacle for every turn.
// Build: g++ -O2 lidar_print.cpp -o lidar_print $(pkg-config --cflags --libs YDLIDAR_SDK)
// Run:   sudo ./lidar_print
#include <cmath>
#include <cstdio>
#include <string>
#include "CYdLidar.h"

int main()
{
    CYdLidar laser;

    // ---- settings for the X2 (the same answers we gave tri_test)
    std::string port = "/dev/ttyUSB0";
    laser.setlidaropt(LidarPropSerialPort, port.c_str(), port.size());
    int baud = 115200;
    laser.setlidaropt(LidarPropSerialBaudrate, &baud, sizeof(int));
    int type = TYPE_TRIANGLE;                       // triangulation lidar
    laser.setlidaropt(LidarPropLidarType, &type, sizeof(int));
    int dev = YDLIDAR_TYPE_SERIAL;                  // connected through a serial port
    laser.setlidaropt(LidarPropDeviceType, &dev, sizeof(int));
    int sample_rate = 3;                            // 3 K measurements per second
    laser.setlidaropt(LidarPropSampleRate, &sample_rate, sizeof(int));
    bool one_way = true;                            // the X2 only sends, never answers
    laser.setlidaropt(LidarPropSingleChannel, &one_way, sizeof(bool));
    bool no = false;
    laser.setlidaropt(LidarPropIntenstiy, &no, sizeof(bool));        // (spelled like this in the SDK)
    laser.setlidaropt(LidarPropFixedResolution, &no, sizeof(bool));  // keep the real points
    float max_angle = 180.0f, min_angle = -180.0f;
    laser.setlidaropt(LidarPropMaxAngle, &max_angle, sizeof(float));
    laser.setlidaropt(LidarPropMinAngle, &min_angle, sizeof(float));
    float max_range = 8.0f, min_range = 0.1f;       // metres (X2: 0.1 .. 8 m)
    laser.setlidaropt(LidarPropMaxRange, &max_range, sizeof(float));
    laser.setlidaropt(LidarPropMinRange, &min_range, sizeof(float));
    float freq = 7.0f;                              // turns per second (the X2's normal speed)
    laser.setlidaropt(LidarPropScanFrequency, &freq, sizeof(float));

    if (!laser.initialize() || !laser.turnOn()) {
        std::printf("lidar start failed: %s\n", laser.DescribeError());
        return 1;
    }

    // ---- one LaserScan = one full turn: a list of points, each with an angle and a distance
    LaserScan scan;
    while (ydlidar::os_isOk()) {                    // os_isOk() turns false after Ctrl+C
        if (!laser.doProcessSimple(scan)) continue;

        float front = 0, near = 1e9f, near_angle = 0;
        float front_err = 1e9f;
        int valid = 0;
        for (const LaserPoint& p : scan.points) {
            if (p.range <= 0) continue;             // 0 = no echo (nothing in range)
            valid++;
            const float deg = p.angle * 180.0f / (float)M_PI;   // the SDK gives radians
            if (std::fabs(deg) < front_err) { front_err = std::fabs(deg); front = p.range; }
            if (p.range < near) { near = p.range; near_angle = deg; }
        }
        std::printf("points %3zu (valid %3d)   ahead %.2f m   nearest %.2f m at %+6.1f deg   %.1f Hz\n",
                    scan.points.size(), valid, front, near, near_angle, scan.scanFreq);
    }
    laser.turnOff();
    laser.disconnecting();
    return 0;
}
