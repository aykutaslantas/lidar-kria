// lidar_scan3d.cpp - 3D room scan: the lidar (mounted on its side) measures one vertical slice per turn,
// the servo pans the slice from 0 to 180 degrees, one step per good lidar turn. Saves a point cloud (.ply)
// and can show the cloud LIVE while it grows: on the HDMI monitor (drm) or in a desktop window (window).
// Build (with the real Dynamixel):
//   g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp
// Build (with the pretend servo):
//   g++ -O2 lidar_scan3d.cpp servo_stub.cpp -o lidar_scan3d $(pkg-config --cflags --libs YDLIDAR_SDK opencv4)
// Run:   sudo ./lidar_scan3d room.ply              no picture, only the file
//        sudo ./lidar_scan3d room.ply drm          live on the monitor (first: sudo xmutil desktop_disable)
//        sudo -E ./lidar_scan3d room.ply window    live in a desktop window
// Options (any order, after the file name):
//        step=2     degrees per servo step (default 5; bigger = faster, fewer slices)
//        skip=0     lidar turns thrown away after each move (default 1; 0 = faster, slightly smeared slices)
//   e.g. sudo ./lidar_scan3d room.ply drm step=2 skip=0
// Keys (drm: in this terminal, window: click the window first):
//   s stop / start scanning (stopping also saves the map; the picture stays), q quit (works without a picture too)
//   z / x step smaller / larger (1 2 3 5 10 15 30 deg)
//   a / d rotate, i / k tilt, + / - zoom, t top view, f front view, space spin on/off
// It sweeps 0 -> 180 -> 0 -> ... until q or Ctrl+C, then saves the latest map (newest slice at every angle).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <memory>
#include <string>
#include <vector>
#include <termios.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/ocl.hpp>
#include "CYdLidar.h"
#include "servo.hpp"

// ---- mounting, measured with lidar_sectors (2026-10-12)
constexpr float UP_DEG    = -105.0f;    // lidar angle that points straight up (hand test: -150 .. -60)
constexpr float BLIND_DEG = 60.0f;      // cut this much around straight down (+75 deg): the stand and the board
constexpr float MIN_R     = 0.25f;      // closer points are the bracket / servo itself, not the room
constexpr float MAX_R     = 8.0f;       // X2 limit
constexpr bool  MIRROR    = false;      // set true if the saved room comes out as a mirror image

// ---- sweep (step and skip can be changed on the command line: step=2 skip=0)
constexpr float PAN_START = 0.0f, PAN_END = 180.0f;
constexpr float DEFAULT_STEP = 5.0f;    // degrees per servo step: 37 slices per sweep
constexpr int   DEFAULT_SKIP = 1;       // turns thrown away after each move (0 = faster, but smeared slices)

// ---- a good turn has about 250 samples at about 7 Hz; others are broken (checksum errors, partial turns)
constexpr int   MIN_SAMPLES = 220, MAX_SAMPLES = 290;

// ---- lidar port by its fixed name: /dev/ttyUSBx numbers change when adapters are re-plugged
static const char* LIDAR_PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0";

// ---- live view
constexpr int   W = 640, H = 480;       // DRM: the monitor is set to 640 x 480 (same as the KCF tracker)
constexpr float Z_LO = -1.0f, Z_HI = 2.0f;   // height colour scale: blue at Z_LO, green, amber at Z_HI

struct P3 { float x, y, z; };

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

static void save_ply(const char* path, const std::vector<P3>& pts)
{
    FILE* f = std::fopen(path, "w");
    if (!f) { std::printf("cannot write %s\n", path); return; }
    std::fprintf(f, "ply\nformat ascii 1.0\nelement vertex %zu\n"
                    "property float x\nproperty float y\nproperty float z\nend_header\n", pts.size());
    for (const P3& p : pts) std::fprintf(f, "%.3f %.3f %.3f\n", p.x, p.y, p.z);
    std::fclose(f);
    std::printf("saved %zu points to %s\n", pts.size(), path);
}

// ======================= live view =======================
// colours (BGR), the same as the KCF tracker's HUD
static const cv::Vec3b C_LOW(143, 107, 47), C_MID(178, 255, 124), C_HIGH(71, 181, 255);
static const cv::Scalar GREEN(178, 255, 124), DIM(70, 110, 50), AMBER(71, 181, 255);

struct Camera {
    float yaw = -0.6f, pitch = 0.55f, zoom = 1.0f;   // pitch 0 = from the side, pi/2 = from above
    bool spin = true;
    // world (x, y, z up) -> screen pixel. Rotate around the vertical axis (yaw), then tilt (pitch).
    cv::Point to_px(float x, float y, float z) const {
        const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
        const float x1 = x * cy - y * sy, y1 = x * sy + y * cy;
        const float up = z * cp - y1 * sp;
        const float scale = H / 9.0f * zoom;          // zoom 1: about 9 m fits the screen height
        return {cvRound(W / 2 + x1 * scale), cvRound(H / 2 - up * scale)};
    }
};

static void text(cv::Mat& f, const std::string& s, cv::Point p, double scale, const cv::Scalar& c)
{
    cv::putText(f, s, p, cv::FONT_HERSHEY_DUPLEX, scale, {0, 0, 0}, 3, cv::LINE_AA);   // dark outline
    cv::putText(f, s, p, cv::FONT_HERSHEY_DUPLEX, scale, c, 1, cv::LINE_AA);
}

static cv::Vec3b height_colour(float z)
{
    float t = (z - Z_LO) / (Z_HI - Z_LO);
    t = std::min(1.0f, std::max(0.0f, t));
    const cv::Vec3b& a = t < 0.5f ? C_LOW : C_MID;
    const cv::Vec3b& b = t < 0.5f ? C_MID : C_HIGH;
    const float u = t < 0.5f ? t * 2 : t * 2 - 1;
    return {(uchar)(a[0] + (b[0] - a[0]) * u), (uchar)(a[1] + (b[1] - a[1]) * u), (uchar)(a[2] + (b[2] - a[2]) * u)};
}

static void dot(cv::Mat& img, cv::Point p, const cv::Vec3b& c)    // 2 x 2 pixels
{
    if (p.x < 0 || p.y < 0 || p.x >= W - 1 || p.y >= H - 1) return;
    img.at<cv::Vec3b>(p.y, p.x) = c;     img.at<cv::Vec3b>(p.y, p.x + 1) = c;
    img.at<cv::Vec3b>(p.y + 1, p.x) = c; img.at<cv::Vec3b>(p.y + 1, p.x + 1) = c;
}

// cloud[newest ..] is the slice just measured: drawn in amber on top
static void render(cv::Mat& img, const std::vector<P3>& cloud, size_t newest, const Camera& cam,
                   const std::string& line1, const std::string& line2)
{
    img.setTo(cv::Scalar(10, 16, 11));
    for (int r = 1; r <= 6; r++) {                    // range rings on the lidar's horizontal plane, every 1 m
        std::vector<cv::Point> ring;
        for (int a = 0; a <= 48; a++) {
            const float t = a / 48.0f * 2 * (float)M_PI;
            ring.push_back(cam.to_px(r * std::cos(t), r * std::sin(t), 0));
        }
        cv::polylines(img, ring, false, DIM, 1, cv::LINE_AA);
    }
    for (size_t i = 0; i < newest && i < cloud.size(); i++)
        dot(img, cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z), height_colour(cloud[i].z));
    const cv::Vec3b amber(71, 181, 255);
    for (size_t i = newest; i < cloud.size(); i++) dot(img, cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z), amber);

    const cv::Point o = cam.to_px(0, 0, 0);           // the lidar
    cv::drawMarker(img, o, AMBER, cv::MARKER_CROSS, 14, 2, cv::LINE_AA);

    char clk[16];
    const std::time_t t = std::time(nullptr);
    std::strftime(clk, sizeof(clk), "%H:%M:%S", std::localtime(&t));
    text(img, "ROOM SCAN 3D", {20, 32}, 0.6, GREEN);
    text(img, clk, {W - 120, 32}, 0.6, GREEN);
    text(img, line1, {20, H - 44}, 0.5, GREEN);
    text(img, line2, {20, H - 18}, 0.5, DIM);
}

// keys from the terminal (DRM mode has no window)
struct TerminalKeys {
    termios saved{};
    bool active = false;
    TerminalKeys() {
        if (!isatty(STDIN_FILENO) || tcgetattr(STDIN_FILENO, &saved) != 0) return;
        termios raw = saved;
        raw.c_lflag &= ~(ICANON | ECHO);
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        active = tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0;
    }
    ~TerminalKeys() { if (active) tcsetattr(STDIN_FILENO, TCSANOW, &saved); }
    int get() {
        unsigned char c;
        return (active && read(STDIN_FILENO, &c, 1) == 1) ? c : -1;
    }
};

struct Screen {
    enum Mode { NONE, DRM, WINDOW } mode = NONE;
    cv::VideoWriter drm;
    std::unique_ptr<TerminalKeys> keys;
    Camera cam;
    cv::Mat img = cv::Mat(H, W, CV_8UC3);

    bool open(Mode m) {
        mode = m;
        if (m == DRM) {
            // the same pipeline as the KCF tracker: graphics plane 40, connector 43 (DP-1), mode 640x480
            drm.open("appsrc ! videoconvert ! video/x-raw,format=BGRA ! "
                     "kmssink driver-name=xlnx plane-id=40 connector-id=43 force-modesetting=true sync=false",
                     cv::CAP_GSTREAMER, 0, 10.0, cv::Size(W, H), true);
            if (!drm.isOpened()) {
                std::printf("cannot open the monitor (desktop still running? sudo xmutil desktop_disable)\n");
                return false;
            }
        }
        keys = std::make_unique<TerminalKeys>();   // terminal keys work in every mode, even without a picture
        return true;
    }
    // draws one frame (if there is a screen), handles the view keys, returns the key (-1 = none)
    int show(const std::vector<P3>& cloud, size_t newest, const std::string& l1, const std::string& l2) {
        int key = -1;
        if (mode == NONE) {
            key = keys->get();
        } else {
            if (cam.spin) cam.yaw += 0.03f;
            render(img, cloud, newest, cam, l1, l2);
            if (mode == DRM) {
                drm.write(img);
                key = keys->get();
            } else {
                cv::imshow("ROOM SCAN 3D", img);
                key = cv::waitKey(1);
                if (key < 0) key = keys->get();
            }
        }
        switch (key) {
            case 'a': cam.yaw -= 0.15f; break;
            case 'd': cam.yaw += 0.15f; break;
            case 'i': cam.pitch = std::min(1.57f, cam.pitch + 0.1f); break;
            case 'k': cam.pitch = std::max(-1.57f, cam.pitch - 0.1f); break;
            case '+': case '=': cam.zoom = std::min(6.0f, cam.zoom * 1.2f); break;
            case '-': cam.zoom = std::max(0.3f, cam.zoom / 1.2f); break;
            case 't': cam.pitch = 1.57f; cam.spin = false; break;
            case 'f': cam.pitch = 0.0f; cam.spin = false; break;
            case ' ': cam.spin = !cam.spin; break;
        }
        return key;
    }
};

// step sizes for the z / x keys
static const float STEPS[] = {1, 2, 3, 5, 10, 15, 30};
constexpr int N_STEPS = sizeof(STEPS) / sizeof(STEPS[0]);

// one measured slice: the pan angle it was taken at and its 3D points
struct Slice { float pan_deg; int sweep; std::vector<P3> pts; };

int main(int argc, char** argv)
{
    const char* out = "room.ply";
    std::string mode;
    float step = DEFAULT_STEP;
    int skip_turns = DEFAULT_SKIP;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "drm" || a == "window") mode = a;
        else if (a.rfind("step=", 0) == 0) step = std::atof(a.c_str() + 5);
        else if (a.rfind("skip=", 0) == 0) skip_turns = std::atoi(a.c_str() + 5);
        else if (a.size() > 4 && a.compare(a.size() - 4, 4, ".ply") == 0) out = argv[i];
        else { std::printf("unknown option '%s' (use: file.ply drm|window step=N skip=N)\n", argv[i]); return 1; }
    }
    if (!(step >= 0.1f && step <= 90.0f)) { std::printf("step must be 0.1 .. 90 degrees\n"); return 1; }
    if (skip_turns < 0 || skip_turns > 5) { std::printf("skip must be 0 .. 5\n"); return 1; }
    cv::ocl::setUseOpenCL(false);               // XRT's OpenCL library crashes when OpenCV probes it
    std::signal(SIGINT, on_sigint);

    Screen screen;
    if (!screen.open(mode == "drm" ? Screen::DRM : mode == "window" ? Screen::WINDOW : Screen::NONE)) return 1;

    // ---------------- lidar: the same settings as lidar_print ----------------
    CYdLidar laser;
    std::string port = LIDAR_PORT;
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
    float max_angle = 180.0f, min_angle = -180.0f;    // full turn: the blind zone is cut below, in our code
    laser.setlidaropt(LidarPropMaxAngle, &max_angle, sizeof(float));
    laser.setlidaropt(LidarPropMinAngle, &min_angle, sizeof(float));
    float max_range = MAX_R, min_range = MIN_R;
    laser.setlidaropt(LidarPropMaxRange, &max_range, sizeof(float));
    laser.setlidaropt(LidarPropMinRange, &min_range, sizeof(float));
    float freq = 7.0f;
    laser.setlidaropt(LidarPropScanFrequency, &freq, sizeof(float));
    if (!laser.initialize() || !laser.turnOn()) {
        std::printf("lidar start failed: %s\n", laser.DescribeError());
        return 1;
    }
    if (!servo_init()) {
        std::printf("servo start failed\n");
        laser.turnOff();
        laser.disconnecting();
        return 1;
    }

    std::vector<Slice> slices;                  // the live map: newest slice per pan angle
    std::vector<P3> cloud;                      // all slices joined, for drawing and saving
    LaserScan scan;
    int step_i = 0;                             // the STEPS[] entry closest to the starting step (for z / x)
    for (int i = 0; i < N_STEPS; i++)
        if (std::fabs(STEPS[i] - step) < std::fabs(STEPS[step_i] - step)) step_i = i;
    float goal = PAN_START;
    int dir = +1, sweeps = 0, bad = 0;
    bool quit = false, stopped = false;
    float last_pan = PAN_START;
    std::printf("step %.1f deg, skip %d turn(s) after each move. Sweeps back and forth until q or Ctrl+C.\n"
                "keys: s stop/start scanning, z / x step smaller / larger, q quit%s\n", step, skip_turns,
                screen.mode != Screen::NONE ? ", a/d rotate, i/k tilt, +/- zoom, t top, f front, space spin" : "");
    auto t_sweep = std::chrono::steady_clock::now(), t_stopped = t_sweep;
    double last_sweep_s = 0;

    // keys that control the scan (the view keys are handled inside screen.show)
    auto scan_key = [&](int key) {
        if (key == 'q') quit = true;
        if (key == 's') {
            stopped = !stopped;
            if (stopped) {                          // stop: the servo holds still, the map stays on screen
                t_stopped = std::chrono::steady_clock::now();
                std::printf("\nscanning STOPPED (s: start again, q: quit)\n");
                save_ply(out, cloud);
            } else {                                // start again where it stopped; the pause is not sweep time
                t_sweep += std::chrono::steady_clock::now() - t_stopped;
                std::printf("scanning STARTED again\n");
            }
        }
        if (key == 'z' || key == 'x') {
            step_i = std::max(0, std::min(N_STEPS - 1, step_i + (key == 'x' ? 1 : -1)));
            step = STEPS[step_i];
            std::printf("\nstep is now %.0f deg\n", step);
        }
    };

    while (!g_stop && !quit) {
        // 0. stopped: only show the map and read keys, about 15 frames per second
        if (stopped) {
            scan_key(screen.show(cloud, cloud.size(),
                cv::format("STOPPED   pan %.1f deg   step %.0f deg   %zu points", last_pan, step, cloud.size()),
                "s: start scanning   q: quit   z/x step   a/d i/k +/- view"));
            usleep(66000);
            continue;
        }

        // 1. move the servo, wait until it has stopped
        if (!servo_move_to(goal)) { std::printf("\nservo move failed\n"); break; }
        float pan_deg = servo_angle();                  // the real angle, read back from the servo
        if (std::isnan(pan_deg)) pan_deg = goal;        // read failed (NaN): use the commanded angle
        const float pan = pan_deg * (float)M_PI / 180.0f;
        last_pan = pan_deg;

        // 2. throw away the turn that was running while the servo moved, keep the next GOOD one
        //    (the first turn after the move started before the servo stopped: part of it is smeared)
        int skip = skip_turns;
        bool got = false;
        while (!g_stop && ydlidar::os_isOk()) {
            if (!laser.doProcessSimple(scan)) continue;
            if (skip > 0) { skip--; continue; }
            const int n = (int)scan.points.size();
            if (n < MIN_SAMPLES || n > MAX_SAMPLES) { bad++; continue; }   // broken turn: wait for the next
            got = true;
            break;
        }
        if (!got) break;

        // 3. this turn = one vertical slice at pan angle "pan" -> 3D points
        Slice s{pan_deg, sweeps, {}};
        for (const LaserPoint& p : scan.points) {
            if (p.range < MIN_R || p.range > MAX_R) continue;          // no echo, or the device itself
            float e = p.angle * 180.0f / (float)M_PI - UP_DEG;          // degrees away from "up"
            while (e > 180.0f) e -= 360.0f;
            while (e <= -180.0f) e += 360.0f;                           // now -180 .. +180, 0 = up
            if (std::fabs(e) > 180.0f - BLIND_DEG / 2) continue;        // within 30 deg of "down": the stand
            if (MIRROR) e = -e;
            const float er = e * (float)M_PI / 180.0f;
            const float side = p.range * std::sin(er);                  // sideways, inside the slice
            s.pts.push_back({side * std::cos(pan), side * std::sin(pan), p.range * std::cos(er)});
        }

        // 4. the new slice REPLACES the old ones near the same angle (closer than half a step),
        //    so the map follows changes in the room instead of piling up old points.
        //    Slices older than one full sweep go too (left over when the step was changed).
        slices.erase(std::remove_if(slices.begin(), slices.end(), [&](const Slice& o) {
                         return std::fabs(o.pan_deg - pan_deg) < step * 0.5f || o.sweep < sweeps - 1; }),
                     slices.end());
        slices.push_back(std::move(s));
        cloud.clear();
        for (const Slice& o : slices) cloud.insert(cloud.end(), o.pts.begin(), o.pts.end());
        const size_t newest = cloud.size() - slices.back().pts.size();

        std::printf("\rsweep %d %s   pan %6.1f deg   step %4.1f   slices %3zu   points %6zu   last sweep %4.1f s   bad %d   ",
                    sweeps + 1, dir > 0 ? "->" : "<-", pan_deg, step, slices.size(), cloud.size(), last_sweep_s, bad);
        std::fflush(stdout);

        // 5. live picture + keys
        const int key = screen.show(cloud, newest,
            cv::format("SWEEP %d %s   pan %.1f deg   step %.0f deg", sweeps + 1, dir > 0 ? ">>" : "<<", pan_deg, step),
            cv::format("points %zu   last sweep %.1f s   s stop   z/x step   q quit", cloud.size(), last_sweep_s));
        scan_key(key);

        // 6. next angle: keep going in this direction; at 0 or 180 turn around (one sweep finished)
        if ((dir > 0 && goal >= PAN_END) || (dir < 0 && goal <= PAN_START)) {
            dir = -dir;
            sweeps++;
            const auto now = std::chrono::steady_clock::now();
            last_sweep_s = std::chrono::duration<double>(now - t_sweep).count();
            t_sweep = now;
        }
        goal = std::max(PAN_START, std::min(PAN_END, goal + dir * step));   // e.g. 175 + 7 -> 180
    }
    std::printf("\n%d sweeps done\n", sweeps);

    servo_move_to(PAN_START);
    servo_close();
    laser.turnOff();
    laser.disconnecting();
    save_ply(out, cloud);                       // the latest map: the newest slice at every angle
    return 0;
}
