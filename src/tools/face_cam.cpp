// face_cam.cpp - live face detection on the DPU B4096: USB webcam -> DenseBox (Vitis AI Library FaceDetect) ->
// boxes drawn in the tactical-HUD style -> straight to the HDMI monitor (DRM/kmssink, no desktop needed).
//
// Build + run INSIDE the lidar-ai container (models mounted at /usr/share/vitis_ai_library/models):
//   g++ -std=c++17 -O2 face_cam.cpp -o face_cam -I/usr/include/opencv4 -lvitis_ai_library-facedetect
//       -lvitis_ai_library-dpu_task -lvitis_ai_library-model_config -lvitis_ai_library-math -lvart-util -lxir
//       -pthread -lopencv_core -lopencv_imgproc -lopencv_videoio -lopencv_imgcodecs     (all on one line)
//   ./face_cam [model] [drm|none] [camera] [width height]    default: densebox_640_360 drm 0 1280 720
//      width height: a camera mode from "v4l2-ctl -d /dev/video0 --list-formats-ext" (MJPG)
//      model: densebox_640_360 (more accurate) or densebox_320_320 (faster)
//      drm  : picture on the monitor (on the board first: sudo xmutil desktop_disable); none: only the terminal
// Keys: q (or Ctrl+C) quits. Every second the terminal prints fps, DPU time and the number of faces.
#include <chrono>
#include <csignal>
#include <cstdio>
#include <ctime>
#include <string>
#include <termios.h>
#include <unistd.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include <vitis/ai/facedetect.hpp>

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

// HUD colours (BGR), the same as the KCF tracker and the lidar view
static const cv::Scalar GREEN(178, 255, 124), AMBER(71, 181, 255), DIM(70, 110, 50);

static void text(cv::Mat& f, const std::string& s, cv::Point p, double scale, const cv::Scalar& c)
{
    cv::putText(f, s, p, cv::FONT_HERSHEY_DUPLEX, scale, {0, 0, 0}, 3, cv::LINE_AA);
    cv::putText(f, s, p, cv::FONT_HERSHEY_DUPLEX, scale, c, 1, cv::LINE_AA);
}

// corner brackets around a box (like the tracker's target box)
static void brackets(cv::Mat& f, const cv::Rect& r, const cv::Scalar& c)
{
    const int l = std::max(8, std::min(r.width, r.height) / 4);
    const cv::Point a = r.tl(), b = r.br();
    for (int sx : {0, 1})
        for (int sy : {0, 1}) {
            const cv::Point p(sx ? b.x : a.x, sy ? b.y : a.y);
            cv::line(f, p, p + cv::Point(sx ? -l : l, 0), c, 2, cv::LINE_AA);
            cv::line(f, p, p + cv::Point(0, sy ? -l : l), c, 2, cv::LINE_AA);
        }
}

struct TerminalKeys {                        // single key presses from the terminal (no Enter)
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
    int get() { unsigned char c; return (active && read(STDIN_FILENO, &c, 1) == 1) ? c : -1; }
};

int main(int argc, char** argv)
{
    const std::string model = argc > 1 ? argv[1] : "densebox_640_360";
    const bool drm = !(argc > 2 && std::string(argv[2]) == "none");
    const int cam_id = argc > 3 ? std::atoi(argv[3]) : 0;
    const int cam_w = argc > 5 ? std::atoi(argv[4]) : 1280, cam_h = argc > 5 ? std::atoi(argv[5]) : 720;
    std::signal(SIGINT, on_sigint);

    auto net = vitis::ai::FaceDetect::create(model, true);    // true: the library resizes + normalises the image
    if (!net) { std::printf("cannot load model %s\n", model.c_str()); return 1; }
    std::printf("model %s, network input %d x %d\n", model.c_str(), net->getInputWidth(), net->getInputHeight());

    cv::VideoCapture cap(cam_id, cv::CAP_V4L2);
    if (!cap.isOpened()) { std::printf("cannot open camera %d (/dev/video%d)\n", cam_id, cam_id); return 1; }
    // MJPG (compressed): USB webcams deliver it at full frame rate; raw YUYV is often much slower
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, cam_w);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, cam_h);
    cap.set(cv::CAP_PROP_FPS, 30);
    const int fcc = (int)cap.get(cv::CAP_PROP_FOURCC);
    std::printf("camera /dev/video%d: %dx%d, format %c%c%c%c, asked for %.0f fps\n", cam_id,
                (int)cap.get(cv::CAP_PROP_FRAME_WIDTH), (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT),
                fcc & 255, (fcc >> 8) & 255, (fcc >> 16) & 255, (fcc >> 24) & 255, cap.get(cv::CAP_PROP_FPS));

    cv::VideoWriter screen;
    if (drm) {
        // the same pipeline as the KCF tracker: graphics plane 40, connector 43 (DP-1), mode 640x480
        screen.open("appsrc ! videoconvert ! video/x-raw,format=BGRA ! "
                    "kmssink driver-name=xlnx plane-id=40 connector-id=43 force-modesetting=true sync=false",
                    cv::CAP_GSTREAMER, 0, 30.0, cv::Size(640, 480), true);
        if (!screen.isOpened()) {
            std::printf("cannot open the monitor (on the board: sudo xmutil desktop_disable), or run with 'none'\n");
            return 1;
        }
    }
    TerminalKeys keys;

    using clk = std::chrono::steady_clock;
    auto t_report = clk::now();
    int frames = 0;
    double dpu_ms_sum = 0, dpu_ms = 0, fps = 0;
    cv::Mat cam, frame(480, 640, CV_8UC3);
    while (!g_stop && keys.get() != 'q') {
        if (!cap.read(cam) || cam.empty()) continue;

        const auto t0 = clk::now();
        const auto res = net->run(cam);                            // pre-processing + DPU + post-processing

        // the screen picture: the camera picture scaled to 640 wide, in the middle of 640x480 (black bars)
        frame.setTo(cv::Scalar(0, 0, 0));
        const int h = std::min(480, cvRound(640.0 * cam.rows / cam.cols));
        cv::Mat area = frame(cv::Rect(0, (480 - h) / 2, 640, h));
        cv::resize(cam, area, area.size());
        const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        dpu_ms_sum += ms;

        // results: boxes in 0..1 of the image, with a score
        for (const auto& r : res.rects) {                          // 0..1 of the camera picture -> screen
            const cv::Rect box(cvRound(r.x * area.cols), cvRound(r.y * area.rows) + (480 - h) / 2,
                               cvRound(r.width * area.cols), cvRound(r.height * area.rows));
            const cv::Scalar c = r.score > 0.9 ? GREEN : AMBER;
            brackets(frame, box, c);
            text(frame, cv::format("FACE %.2f", r.score), box.tl() + cv::Point(0, -6), 0.45, c);
        }

        // HUD
        char clk_s[16];
        const std::time_t t = std::time(nullptr);
        std::strftime(clk_s, sizeof(clk_s), "%H:%M:%S", std::localtime(&t));
        cv::circle(frame, {22, 22}, 5, {78, 90, 255}, cv::FILLED, cv::LINE_AA);
        text(frame, "FACE DETECT  DPU B4096", {34, 28}, 0.55, GREEN);
        text(frame, clk_s, {640 - 110, 28}, 0.55, GREEN);
        text(frame, cv::format("%.1f FPS   DPU %.1f ms   FACES %zu   %s", fps, dpu_ms, res.rects.size(), model.c_str()),
             {16, 480 - 16}, 0.5, GREEN);

        if (drm) screen.write(frame);
        frames++;
        const double since = std::chrono::duration<double>(clk::now() - t_report).count();
        static auto t_snap = clk::now();
        if (std::chrono::duration<double>(clk::now() - t_snap).count() >= 2.0) {   // a look at what the camera sees
            cv::imwrite("snap.jpg", frame);
            t_snap = clk::now();
        }
        if (since >= 1.0) {
            fps = frames / since;
            dpu_ms = dpu_ms_sum / frames;
            std::printf("\r%.1f fps   detection %.1f ms per frame   faces %zu   ", fps, dpu_ms, res.rects.size());
            std::fflush(stdout);
            frames = 0;
            dpu_ms_sum = 0;
            t_report = clk::now();
        }
    }
    std::printf("\n");
    return 0;
}
