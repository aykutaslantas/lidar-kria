// lidar_radar.cpp - YDLIDAR X2 as a radar screen: every measured point as a dot seen from above,
// distance rings, the nearest obstacle highlighted, in the green tactical HUD style.
// Build: g++ -O2 lidar_radar.cpp -o lidar_radar $(pkg-config --cflags --libs YDLIDAR_SDK opencv4)
// Run:   sudo ./lidar_radar          (window on the desktop; needs DISPLAY / XAUTHORITY: use sudo -E)
//        sudo ./lidar_radar drm      (full screen without the desktop: sudo xmutil desktop_disable first)
// Keys (desktop: click the window; drm: type in this terminal):
//   + / - = range (1, 2, 4, 8 m), m = mirror left/right, t = trails on/off, q = quit
#include <algorithm>
#include <cmath>
#include <csignal>
#include <ctime>
#include <iostream>
#include <memory>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/ocl.hpp>
#include "CYdLidar.h"

// ---------------- look (the same colours as the KCF tracker's HUD, BGR order) ----------------
static const cv::Scalar GREEN(178, 255, 124);   // #7CFFB2
static const cv::Scalar DIM(70, 110, 50);       // dark green: rings, axes
static const cv::Scalar AMBER(71, 181, 255);    // #FFB547: the nearest point / warning
static const cv::Scalar RED(78, 90, 255);       // #FF5A4E
constexpr int W = 640, H = 480;                 // picture size (DRM: the monitor is set to 640 x 480)
constexpr int CX = W / 2, CY = H / 2 + 10;      // where the lidar is drawn
constexpr int R_PX = 200;                       // radius of the outer ring, in pixels
constexpr float WARN_M = 0.5f;                  // nearest point closer than this: warning

static void text(cv::Mat& f, const std::string& s, cv::Point p, double scale, const cv::Scalar& c)
{
    cv::putText(f, s, p, cv::FONT_HERSHEY_DUPLEX, scale, {0, 0, 0}, 3, cv::LINE_AA);   // dark outline
    cv::putText(f, s, p, cv::FONT_HERSHEY_DUPLEX, scale, c, 1, cv::LINE_AA);
}

static std::string clock_now()
{
    const std::time_t t = std::time(nullptr);
    char buf[16];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&t));
    return buf;
}

// ---------------- keys from the terminal (DRM mode has no window) ----------------
struct TerminalKeys {
    termios saved{};
    bool active = false;
    TerminalKeys() {
        if (!isatty(STDIN_FILENO) || tcgetattr(STDIN_FILENO, &saved) != 0) return;
        termios raw = saved;
        raw.c_lflag &= ~(ICANON | ECHO);         // no Enter needed, no echo
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;                     // read() returns at once
        active = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
    }
    ~TerminalKeys() { if (active) tcsetattr(STDIN_FILENO, TCSANOW, &saved); }
    int get() {
        unsigned char c;
        return (active && read(STDIN_FILENO, &c, 1) == 1) ? c : -1;
    }
};

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

int main(int argc, char** argv)
{
    const bool drm = (argc > 1 && std::string(argv[1]) == "drm");
    cv::ocl::setUseOpenCL(false);               // XRT's OpenCL library crashes when OpenCV probes it
    std::signal(SIGINT, on_sigint);

    // ---------------- lidar: the same settings as lidar_print ----------------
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
    float max_range = 8.0f, min_range = 0.1f;
    laser.setlidaropt(LidarPropMaxRange, &max_range, sizeof(float));
    laser.setlidaropt(LidarPropMinRange, &min_range, sizeof(float));
    float freq = 7.0f;
    laser.setlidaropt(LidarPropScanFrequency, &freq, sizeof(float));
    if (!laser.initialize() || !laser.turnOn()) {
        std::cerr << "lidar start failed: " << laser.DescribeError() << "\n";
        return 1;
    }

    // ---------------- output: window, or straight to the monitor (DRM) ----------------
    cv::VideoWriter screen;
    std::unique_ptr<TerminalKeys> keys;
    if (drm) {
        // the same pipeline as the KCF tracker: graphics plane 40, connector 43 (DP-1), mode 640x480
        screen.open("appsrc ! videoconvert ! video/x-raw,format=BGRA ! "
                    "kmssink driver-name=xlnx plane-id=40 connector-id=43 force-modesetting=true sync=false",
                    cv::CAP_GSTREAMER, 0, 10.0, cv::Size(W, H), true);
        if (!screen.isOpened()) {
            std::cerr << "cannot open the kmssink pipeline (desktop still running? sudo xmutil desktop_disable)\n";
            return 1;
        }
        keys = std::make_unique<TerminalKeys>();
        std::cout << "DRM mode. Keys in this terminal: + / - range, m mirror, t trails, q quit\n";
    }

    const float ranges[] = {1.0f, 2.0f, 4.0f, 8.0f};
    int range_i = 2;                            // start at 4 m
    bool mirror = false;                        // key m: flip left / right
    bool trails = true;                         // key t: older points fade out instead of vanishing
    cv::Mat dots = cv::Mat::zeros(H, W, CV_8UC3);   // the points layer (fades when trails are on)
    cv::Mat view;
    LaserScan scan;

    while (!g_stop && ydlidar::os_isOk()) {
        if (!laser.doProcessSimple(scan)) continue;     // waits for one full turn
        const float range_m = ranges[range_i];
        const float px_per_m = R_PX / range_m;

        // ---- points: angle 0 = ahead (up on the screen), positive angles to the left
        if (trails) dots *= 0.55;               // fade the old turns
        else dots.setTo(0);
        float near = 1e9f, near_deg = 0;
        cv::Point near_px(-1, -1);
        int valid = 0;
        for (const LaserPoint& p : scan.points) {
            if (p.range <= 0) continue;         // no echo
            valid++;
            const float a = mirror ? -p.angle : p.angle;
            const cv::Point px(cvRound(CX - std::sin(a) * p.range * px_per_m),
                               cvRound(CY - std::cos(a) * p.range * px_per_m));
            if (p.range <= range_m) cv::circle(dots, px, 2, GREEN, cv::FILLED, cv::LINE_AA);
            if (p.range < near) {
                near = p.range;
                near_deg = a * 180.0f / (float)M_PI;
                near_px = px;
            }
        }

        // ---- background: rings, axes, the lidar itself
        view = cv::Mat::zeros(H, W, CV_8UC3);
        for (int k = 1; k <= 4; k++) {
            const int r = R_PX * k / 4;
            cv::circle(view, {CX, CY}, r, DIM, 1, cv::LINE_AA);
            text(view, cv::format("%.1f m", range_m * k / 4), {CX + 4, CY - r - 4}, 0.4, DIM);
        }
        cv::line(view, {CX - R_PX - 10, CY}, {CX + R_PX + 10, CY}, DIM, 1, cv::LINE_AA);
        cv::line(view, {CX, CY - R_PX - 10}, {CX, CY + R_PX + 10}, DIM, 1, cv::LINE_AA);
        cv::arrowedLine(view, {CX, CY}, {CX, CY - 28}, GREEN, 2, cv::LINE_AA, 0, 0.35);   // "ahead"
        cv::circle(view, {CX, CY}, 5, GREEN, cv::FILLED, cv::LINE_AA);
        view = cv::max(view, dots);             // the points on top of the background

        // ---- nearest point
        const bool warn = near < WARN_M;
        if (near_px.x >= 0 && near <= range_m) {
            cv::circle(view, near_px, 9, warn ? AMBER : GREEN, 2, cv::LINE_AA);
            cv::line(view, {CX, CY}, near_px, warn ? AMBER : DIM, 1, cv::LINE_AA);
        }

        // ---- HUD text
        cv::circle(view, {26, 26}, 5, RED, cv::FILLED, cv::LINE_AA);
        text(view, "LIDAR X2", {38, 32}, 0.55, GREEN);
        const std::string clk = clock_now();
        int base = 0;
        const cv::Size ts = cv::getTextSize(clk, cv::FONT_HERSHEY_DUPLEX, 0.7, 1, &base);
        text(view, clk, {W - 20 - ts.width, 34}, 0.7, GREEN);
        text(view, cv::format("NEAREST %.2f m  %+.0f deg", near < 1e8f ? near : 0.0f, near_deg),
             {20, H - 44}, 0.55, warn ? AMBER : GREEN);
        text(view, cv::format("PTS %d   %.1f Hz   RANGE %.0f m%s", valid, scan.scanFreq, range_m,
                              mirror ? "   MIRROR" : ""), {20, H - 18}, 0.5, GREEN);
        if (warn) text(view, "OBSTACLE", {W - 150, H - 18}, 0.7, AMBER);

        // ---- show it, read a key
        int key;
        if (drm) {
            screen.write(view);
            key = keys->get();
        } else {
            cv::imshow("LIDAR X2 radar", view);
            key = cv::waitKey(1);
        }
        if (key == 'q' || key == 27) break;
        if (key == '+' || key == '=') range_i = std::max(range_i - 1, 0);   // zoom in: smaller range
        if (key == '-') range_i = std::min(range_i + 1, 3);
        if (key == 'm') mirror = !mirror;
        if (key == 't') trails = !trails;
    }
    laser.turnOff();
    laser.disconnecting();
    return 0;
}
