// lidar_scan3d.cpp - 3D scan of a window straight ahead: the lidar (mounted on its side) measures one vertical
// slice per turn and keeps only the part in front (default 60 deg tall); the servo pans the slice across the
// window (default 60 deg wide, -30 .. +30 around the servo's home position), one step per good lidar turn.
// Saves a point cloud (.ply) and shows it LIVE: on the HDMI monitor (drm) or in a desktop window (window).
// Needs the servo code with pan -90 .. +90 and 0 = home (servo_dynamixel.cpp of 2026-10-12).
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
//        pan=60     window width, left-right, degrees (the servo sweeps -30 .. +30 around home)
//        tilt=60    window height, up-down, degrees (-30 .. +30 around horizontal)
//        front=-1   which side of the slice is "ahead": +1 (default) or -1 (if the scan shows what is behind)
//        inter=0    interleaving off (default on for steps of 1 deg and more; below 1 deg it is always off,
//                   because half of such a step is within the servo's own error of ~0.25 deg.
//                   On: every 2nd sweep is shifted by half a step, the map keeps the
//                   last two sweeps -> twice the left-right detail at the same sweep speed)
//   e.g. sudo ./lidar_scan3d room.ply drm pan=60 tilt=60 step=2
// Keys (drm: in this terminal, window: click the window first):
//   s stop / start scanning (stopping also saves the map; the picture stays), q quit (works without a picture too)
//   z / x step smaller / larger (1 2 3 5 10 15 30 deg)
//   a / d rotate, i / k tilt, + / - zoom, t top view, f front view, space spin on/off
//   c colours: objects (default: every object its own colour, background by distance) -> distance -> height
//   m model (default: the points joined into shaded triangles, a mesh) / dots
// It sweeps -30 -> +30 -> -30 -> ... until q or Ctrl+C, goes home, saves the latest map (newest slice per angle).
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
#include <cstdint>
#include <unordered_map>
#include <termios.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/ocl.hpp>
#include "CYdLidar.h"
#include "servo.hpp"

// ---- mounting
// UP_DEG was -105 (hand test with lidar_sectors: -150 .. -60). Fitted from room.ply of 2026-10-12:
// with -91.75 the floor and ceiling come out flat (spread 2.2 cm / 1.3 cm instead of ~7 cm) and the
// walls vertical; with -105 the whole room was tilted ~13 deg. Re-check with calib_up.py after re-mounting.
constexpr float UP_DEG    = -91.75f;    // lidar angle that points straight up
constexpr float BLIND_DEG = 60.0f;      // cut this much around straight down (UP_DEG + 180): the stand and the board
constexpr float MIN_R     = 0.25f;      // closer points are the bracket / servo itself, not the room
constexpr float MAX_R     = 8.0f;       // X2 limit
constexpr bool  MIRROR    = false;      // set true if the saved room comes out as a mirror image
constexpr int   DEFAULT_FRONT = +1;     // +1: "ahead" is the slice side with angles UP_DEG+0 .. UP_DEG+180
                                        // (it contains the lidar's own 0 deg direction), -1: the other side

// ---- window and sweep (can be changed on the command line: pan=60 tilt=60 step=5 skip=1)
constexpr float DEFAULT_PAN_W  = 60.0f; // window width: the servo sweeps -30 .. +30 around home (pan 0)
constexpr float DEFAULT_TILT_H = 60.0f; // window height: keep -30 .. +30 around horizontal in each slice
constexpr float DEFAULT_STEP = 0.5f;    // degrees per servo step: 121 slices per 60 deg sweep
constexpr float INTER_MIN_STEP = 1.0f;  // interleaving only for steps of at least this (half = 0.5 deg)
constexpr int   DEFAULT_SKIP = 1;       // turns thrown away after each move (0 = faster, but smeared slices)

// ---- a good turn has about 250 samples at about 7 Hz; others are broken (checksum errors, partial turns)
constexpr int   MIN_SAMPLES = 220, MAX_SAMPLES = 290;

// ---- noise filter inside one slice (compares each sample with its two neighbours in the same turn)
//  "mixed pixel": a sample between two different surfaces (an edge), e.g. 1.2 m between 0.8 m and 2.5 m
//  "spike":       a lone sample far off a smooth surface its two neighbours agree on
constexpr bool  EDGE_FILTER   = true;
constexpr float EDGE_JUMP_M   = 0.30f;  // neighbours this far apart = an edge
constexpr float EDGE_GAP_DEG  = 4.0f;   // neighbours further apart in angle are not compared

// ---- lidar port by its fixed name: /dev/ttyUSBx numbers change when adapters are re-plugged
static const char* LIDAR_PORT = "/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0";

// ---- live view
constexpr int   W = 640, H = 480;       // DRM: the monitor is set to 640 x 480 (same as the KCF tracker)
constexpr float Z_LO = -1.0f, Z_HI = 2.0f;   // height colour scale: blue at Z_LO, green, amber at Z_HI
constexpr float CLOSE_M = 1.5f;              // distance colours: closer than this = one colour (amber)
constexpr float FAR_M   = 4.0f;              //   then green at CLOSE_M -> blue at FAR_M and beyond

// ---- objects: points that touch each other form one object (a cluster), each object gets its own colour
constexpr float OBJ_MAX_M    = 2.5f;         // clusters whose centre is further away are background (wall, floor)
constexpr int   OBJ_MIN_PTS  = 25;           // smaller clusters are not objects
constexpr float OBJ_LINK_ARC = 0.03f;        // two points touch if closer than 3% of their distance (~1.7 deg) ...
constexpr float OBJ_LINK_MIN = 0.04f;        // ... but at least 4 cm
constexpr float OBJ_KEEP_M   = 0.5f;         // an object keeps its colour if it moved less than this since the last update

// ---- 3D outlier filter over the whole map: a point needs OUT_MIN_NEIGH other points within its radius.
// The radius grows with distance (points are further apart far away): about 2 deg of arc, 5 .. 15 cm.
constexpr bool  OUTLIER_FILTER = true;
constexpr float OUT_CELL       = 0.15f;      // grid cell = the largest radius
constexpr int   OUT_MIN_NEIGH  = 2;

struct P3 { float x, y, z; };
struct Tri { int a, b, c; };                 // a triangle of the mesh: three point indices

// ---- mesh: neighbouring points (in the same slice and in the next slice) are joined into triangles, but only
// if every side is shorter than max(MESH_MIN_EDGE, distance * MESH_EDGE_ARC), so the jump from a person to
// the wall behind stays open. MESH_EDGE_ARC grows with big steps (see build_mesh).
constexpr float MESH_MIN_EDGE = 0.05f;
constexpr float MESH_EDGE_ARC = 0.06f;       // ~3.4 deg of arc: 6 cm at 1 m

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

// rgb (optional, one per point, OpenCV BGR order) is saved as the point colours,
// tris (optional) as the faces of a mesh: the file then opens as a 3D model (MeshLab, CloudCompare, Blender)
static void save_ply(const char* path, const std::vector<P3>& pts, const std::vector<cv::Vec3b>* rgb = nullptr,
                     const std::vector<Tri>* tris = nullptr)
{
    FILE* f = std::fopen(path, "w");
    if (!f) { std::printf("cannot write %s\n", path); return; }
    const bool col = rgb && rgb->size() == pts.size();
    const size_t nf = tris ? tris->size() : 0;
    std::fprintf(f, "ply\nformat ascii 1.0\nelement vertex %zu\n"
                    "property float x\nproperty float y\nproperty float z\n%s", pts.size(),
                 col ? "property uchar red\nproperty uchar green\nproperty uchar blue\n" : "");
    if (nf) std::fprintf(f, "element face %zu\nproperty list uchar int vertex_indices\n", nf);
    std::fprintf(f, "end_header\n");
    for (size_t i = 0; i < pts.size(); i++) {
        if (col) std::fprintf(f, "%.3f %.3f %.3f %d %d %d\n", pts[i].x, pts[i].y, pts[i].z,
                              (*rgb)[i][2], (*rgb)[i][1], (*rgb)[i][0]);
        else     std::fprintf(f, "%.3f %.3f %.3f\n", pts[i].x, pts[i].y, pts[i].z);
    }
    for (size_t t = 0; t < nf; t++) std::fprintf(f, "3 %d %d %d\n", (*tris)[t].a, (*tris)[t].b, (*tris)[t].c);
    std::fclose(f);
    std::printf("saved %zu points and %zu triangles to %s\n", pts.size(), nf, path);
}

// ======================= live view =======================
// colours (BGR), the same as the KCF tracker's HUD
static const cv::Vec3b C_LOW(143, 107, 47), C_MID(178, 255, 124), C_HIGH(71, 181, 255);
static const cv::Scalar GREEN(178, 255, 124), DIM(70, 110, 50), AMBER(71, 181, 255);

struct Camera {
    float yaw = -0.6f, pitch = 0.55f, zoom = 1.0f;   // pitch 0 = from the side, pi/2 = from above
    float tx = 0, ty = 0, tz = 0;                     // the point the view turns around (centre of the screen)
    bool spin = true;
    int colour_mode = 0;                              // key c: 0 objects, 1 distance, 2 height
    bool mesh = true;                                 // key m: triangles / dots
    // how far a point is towards the viewer (bigger = closer), and the direction towards the viewer
    float depth(const P3& p) const {
        const float sy = std::sin(yaw), cy = std::cos(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
        return ((p.x - tx) * sy + (p.y - ty) * cy) * cp + (p.z - tz) * sp;
    }
    P3 to_viewer() const {
        const float cp = std::cos(pitch);
        return {std::sin(yaw) * cp, std::cos(yaw) * cp, std::sin(pitch)};
    }
    // world (x, y, z up) -> screen pixel. Rotate around the vertical axis (yaw), then tilt (pitch).
    cv::Point to_px(float x, float y, float z) const {
        x -= tx; y -= ty; z -= tz;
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

// distance colours: everything closer than CLOSE_M is one solid amber (a person, a chair: one colour),
// further away green -> blue
static cv::Vec3b distance_colour(const P3& p)
{
    const float r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
    if (r < CLOSE_M) return C_HIGH;
    const float t = std::min(1.0f, (r - CLOSE_M) / (FAR_M - CLOSE_M));
    return {(uchar)(C_MID[0] + (C_LOW[0] - C_MID[0]) * t), (uchar)(C_MID[1] + (C_LOW[1] - C_MID[1]) * t),
            (uchar)(C_MID[2] + (C_LOW[2] - C_MID[2]) * t)};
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

// object colours (BGR): bright and far from the green/blue background
static const cv::Vec3b PALETTE[] = {{71, 181, 255}, {255, 110, 230}, {60, 230, 250}, {80, 80, 255},
                                    {255, 200, 60}, {170, 120, 255}, {40, 130, 255}, {200, 255, 255}};
constexpr int N_PALETTE = sizeof(PALETTE) / sizeof(PALETTE[0]);

struct Obj {
    float cx, cy, cz;       // centre (m)
    float dist, bearing;    // horizontal distance (m) and angle (deg, 0 = straight ahead)
    int n;                  // number of points
    int colour;             // index into PALETTE, kept from update to update
};

// Groups the points into clusters: two points belong together if they are closer than
// max(OBJ_LINK_MIN, OBJ_LINK_ARC * distance), and never less than 1.5 x the gap between two slices
// (slice_gap_deg: the step, or half of it when interleaving), so a big step does not cut objects into slices. Clusters with OBJ_MIN_PTS points or more whose centre is
// nearer than OBJ_MAX_M become objects. Returns, per point, the object index (-1 = background).
// Colours: each new object takes the colour of the nearest object of the last update (if it is within
// OBJ_KEEP_M and not taken yet), so a person keeps one colour while moving; otherwise a free colour.
static std::vector<int> find_objects(const std::vector<P3>& pts, const std::vector<Obj>& prev,
                                     std::vector<Obj>& objs, int front, float slice_gap_deg)
{
    auto cell = [](float v) { return (int)std::floor(v / OUT_CELL); };     // OUT_CELL >= the largest link
    const float arc = std::max(OBJ_LINK_ARC, 1.5f * slice_gap_deg * (float)M_PI / 180.0f);
    auto key = [](int x, int y, int z) {
        return ((int64_t)(x + 4096) << 26) | ((int64_t)(y + 4096) << 13) | (int64_t)(z + 4096);
    };
    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(pts.size());
    for (int i = 0; i < (int)pts.size(); i++) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);

    std::vector<int> cluster(pts.size(), -1);
    std::vector<std::vector<int>> members;
    for (int seed = 0; seed < (int)pts.size(); seed++) {
        if (cluster[seed] >= 0) continue;
        const int id = (int)members.size();
        members.emplace_back();
        std::vector<int> todo{seed};
        cluster[seed] = id;
        while (!todo.empty()) {                       // flood fill: everything that touches, directly or not
            const int i = todo.back();
            todo.pop_back();
            members[id].push_back(i);
            const P3& p = pts[i];
            const float r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            const float link = std::min(OUT_CELL, std::max(OBJ_LINK_MIN, arc * r)), link2 = link * link;
            const int cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dz = -1; dz <= 1; dz++) {
                        const auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                        if (it == grid.end()) continue;
                        for (int j : it->second) {
                            if (cluster[j] >= 0) continue;
                            const float ex = pts[j].x - p.x, ey = pts[j].y - p.y, ez = pts[j].z - p.z;
                            if (ex * ex + ey * ey + ez * ez < link2) { cluster[j] = id; todo.push_back(j); }
                        }
                    }
        }
    }

    // clusters -> objects (biggest first, so the big ones get first pick of the old colours)
    std::vector<int> order(members.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return members[a].size() > members[b].size(); });
    std::vector<int> label(pts.size(), -1);
    std::vector<char> prev_taken(prev.size(), 0), colour_used(N_PALETTE, 0);
    objs.clear();
    for (int k : order) {
        const std::vector<int>& m = members[k];
        if ((int)m.size() < OBJ_MIN_PTS) break;
        Obj o{0, 0, 0, 0, 0, (int)m.size(), -1};
        for (int i : m) { o.cx += pts[i].x; o.cy += pts[i].y; o.cz += pts[i].z; }
        o.cx /= m.size(); o.cy /= m.size(); o.cz /= m.size();
        o.dist = std::hypot(o.cx, o.cy);
        if (o.dist > OBJ_MAX_M) continue;                              // background
        o.bearing = std::atan2(o.cy, o.cx * front) * 180.0f / (float)M_PI;
        int best = -1;
        float best_d = OBJ_KEEP_M;
        for (size_t q = 0; q < prev.size(); q++) {
            if (prev_taken[q] || colour_used[prev[q].colour]) continue;
            const float d = std::sqrt((prev[q].cx - o.cx) * (prev[q].cx - o.cx) + (prev[q].cy - o.cy) * (prev[q].cy - o.cy) +
                                      (prev[q].cz - o.cz) * (prev[q].cz - o.cz));
            if (d < best_d) { best_d = d; best = (int)q; }
        }
        if (best >= 0) { prev_taken[best] = 1; o.colour = prev[best].colour; }
        else for (int c = 0; c < N_PALETTE; c++) if (!colour_used[c]) { o.colour = c; break; }
        if (o.colour < 0) o.colour = (int)objs.size() % N_PALETTE;     // more objects than colours
        colour_used[o.colour] = 1;
        for (int i : m) label[i] = (int)objs.size();
        objs.push_back(o);
    }
    return label;
}

// the colour of point i in "objects" mode: its object's colour, or the background dimmed by distance
static cv::Vec3b object_colour(const std::vector<P3>& pts, size_t i, const std::vector<int>& label,
                               const std::vector<Obj>& objs)
{
    if (i < label.size() && label[i] >= 0) return PALETTE[objs[label[i]].colour];
    const cv::Vec3b c = distance_colour(pts[i]);
    return {(uchar)(c[0] / 2), (uchar)(c[1] / 2), (uchar)(c[2] / 2)};
}

static void dot(cv::Mat& img, cv::Point p, const cv::Vec3b& c)    // 2 x 2 pixels
{
    if (p.x < 0 || p.y < 0 || p.x >= W - 1 || p.y >= H - 1) return;
    img.at<cv::Vec3b>(p.y, p.x) = c;     img.at<cv::Vec3b>(p.y, p.x + 1) = c;
    img.at<cv::Vec3b>(p.y + 1, p.x) = c; img.at<cv::Vec3b>(p.y + 1, p.x + 1) = c;
}

// cloud[newest ..] is the slice just measured: drawn in amber on top
static void render(cv::Mat& img, const std::vector<P3>& cloud, size_t newest, const Camera& cam,
                   const std::vector<int>& label, const std::vector<Obj>& objs, const std::vector<Tri>& tris,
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
    auto colour_of = [&](size_t i) {
        return cam.colour_mode == 0 ? object_colour(cloud, i, label, objs)
             : cam.colour_mode == 1 ? distance_colour(cloud[i]) : height_colour(cloud[i].z);
    };
    if (cam.mesh && !tris.empty()) {
        // painter's algorithm: draw the triangles from far to near, so near ones cover far ones.
        // Shading: a triangle facing the viewer is bright, one seen edge-on is dark (that shows the shape).
        std::vector<cv::Point> px(cloud.size());
        std::vector<float> dep(cloud.size());
        for (size_t i = 0; i < cloud.size(); i++) { px[i] = cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z); dep[i] = cam.depth(cloud[i]); }
        std::vector<std::pair<float, int>> order(tris.size());
        for (size_t t = 0; t < tris.size(); t++) order[t] = {dep[tris[t].a] + dep[tris[t].b] + dep[tris[t].c], (int)t};
        std::sort(order.begin(), order.end());
        const P3 v = cam.to_viewer();
        for (const auto& o : order) {
            const Tri& t = tris[o.second];
            const P3 &A = cloud[t.a], &B = cloud[t.b], &C = cloud[t.c];
            const float ux = B.x - A.x, uy = B.y - A.y, uz = B.z - A.z, wx = C.x - A.x, wy = C.y - A.y, wz = C.z - A.z;
            const float nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;   // normal
            const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len < 1e-9f) continue;
            const float lit = 0.3f + 0.7f * std::fabs(nx * v.x + ny * v.y + nz * v.z) / len;
            const cv::Vec3b c = colour_of(t.a);
            const cv::Point tri[3] = {px[t.a], px[t.b], px[t.c]};
            cv::fillConvexPoly(img, tri, 3, cv::Scalar(c[0] * lit, c[1] * lit, c[2] * lit), cv::LINE_8);
        }
    } else {
        for (size_t i = 0; i < newest && i < cloud.size(); i++)
            dot(img, cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z), colour_of(i));
    }
    const cv::Vec3b white(255, 255, 255);             // the slice just measured
    for (size_t i = newest; i < cloud.size(); i++) dot(img, cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z), white);
    static const char* legend[] = {"colour = object, dim = background   (c: distance)",
                                   "amber < 1.5 m, green -> blue to 4 m   (c: height)",
                                   "colour = height   (c: objects)"};
    text(img, std::string(legend[cam.colour_mode]) + (cam.mesh ? "   m: dots" : "   m: model"), {20, 56}, 0.45, DIM);

    if (cam.colour_mode == 0) {                       // object numbers on the picture + a list on the right
        for (size_t k = 0; k < objs.size(); k++) {
            const cv::Vec3b& c = PALETTE[objs[k].colour];
            const cv::Scalar col(c[0], c[1], c[2]);
            const cv::Point at = cam.to_px(objs[k].cx, objs[k].cy, objs[k].cz);
            text(img, std::to_string(k + 1), at + cv::Point(6, -6), 0.6, col);
            if (k < 8) text(img, cv::format("%zu  %.2f m  %+.0f deg", k + 1, objs[k].dist, objs[k].bearing),
                            {W - 190, 86 + 22 * (int)k}, 0.5, col);
        }
        if (objs.empty()) text(img, "no objects", {W - 190, 86}, 0.5, DIM);
    }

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
    std::vector<int> labels;                          // per point: object index or -1 (filled by main)
    std::vector<Obj> objs;
    std::vector<Tri> tris;                            // the mesh (filled by main)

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
            render(img, cloud, newest, cam, labels, objs, tris, l1, l2);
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
            case 'c': cam.colour_mode = (cam.colour_mode + 1) % 3; break;
            case 'm': cam.mesh = !cam.mesh; break;
        }
        return key;
    }
};

// step sizes for the z / x keys
static const float STEPS[] = {0.5f, 1, 2, 3, 5, 10, 15, 30};
constexpr int N_STEPS = sizeof(STEPS) / sizeof(STEPS[0]);

// one measured slice: the commanded pan angle (its slot in the map), the angle read back from the servo
// (used for the geometry), the sweep it belongs to and its 3D points
struct Slice { float goal_deg; float pan_deg; int sweep; std::vector<P3> pts; std::vector<float> elev; };
// (elev: the elevation of each point in degrees, the points sorted from bottom to top: the mesh needs that order)

// true = drop sample i of a turn sorted by angle (see EDGE_FILTER)
// 3D outlier filter (see OUTLIER_FILTER). Points sit in a grid of OUT_CELL cubes; each point looks for
// neighbours in its own and the 26 surrounding cubes. "newest" (index of the newest slice) is updated.
static std::vector<P3> remove_outliers(const std::vector<P3>& in, size_t& newest, long& removed,
                                       std::vector<int>& in_to_out)   // in_to_out[i]: index in the result, -1 = removed
{
    auto cell = [](float v) { return (int)std::floor(v / OUT_CELL); };
    auto key = [](int x, int y, int z) {
        return ((int64_t)(x + 4096) << 26) | ((int64_t)(y + 4096) << 13) | (int64_t)(z + 4096);
    };
    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(in.size());
    for (int i = 0; i < (int)in.size(); i++) grid[key(cell(in[i].x), cell(in[i].y), cell(in[i].z))].push_back(i);

    std::vector<P3> out;
    out.reserve(in.size());
    size_t kept_before_newest = 0;
    removed = 0;
    in_to_out.assign(in.size(), -1);
    for (int i = 0; i < (int)in.size(); i++) {
        const P3& p = in[i];
        const float r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        const float rad = std::min(OUT_CELL, std::max(0.05f, r * 0.035f)), rad2 = rad * rad;
        const int cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
        int found = 0;
        for (int dx = -1; dx <= 1 && found < OUT_MIN_NEIGH; dx++)
            for (int dy = -1; dy <= 1 && found < OUT_MIN_NEIGH; dy++)
                for (int dz = -1; dz <= 1 && found < OUT_MIN_NEIGH; dz++) {
                    const auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                    if (it == grid.end()) continue;
                    for (int j : it->second) {
                        if (j == i) continue;
                        const float ex = in[j].x - p.x, ey = in[j].y - p.y, ez = in[j].z - p.z;
                        if (ex * ex + ey * ey + ez * ez < rad2 && ++found >= OUT_MIN_NEIGH) break;
                    }
                }
        if (found >= OUT_MIN_NEIGH) {
            if ((size_t)i < newest) kept_before_newest++;
            in_to_out[i] = (int)out.size();
            out.push_back(p);
        } else {
            removed++;
        }
    }
    newest = kept_before_newest;
    return out;
}

// The mesh. Slices sorted by pan angle; each pair of neighbouring slices is "zipped" together: walk up both
// slices at once (both sorted bottom -> top), always stepping on the side whose next point is lower, and make a
// triangle from the two current points and that next point. A triangle is kept only if all three points survived
// the noise filter and all its sides are short (see MESH_*). start[k]: where slice k begins in the raw cloud.
static std::vector<Tri> build_mesh(const std::vector<Slice>& slices, const std::vector<size_t>& start,
                                   const std::vector<int>& raw_to_out, const std::vector<P3>& cloud, float slice_gap_deg)
{
    std::vector<int> order(slices.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return slices[a].goal_deg < slices[b].goal_deg; });
    const float arc = std::max(MESH_EDGE_ARC, 1.8f * slice_gap_deg * (float)M_PI / 180.0f);
    auto close = [&](int a, int b, float lim) {
        const float dx = cloud[a].x - cloud[b].x, dy = cloud[a].y - cloud[b].y, dz = cloud[a].z - cloud[b].z;
        return dx * dx + dy * dy + dz * dz < lim * lim;
    };
    std::vector<Tri> tris;
    for (size_t q = 0; q + 1 < order.size(); q++) {
        const Slice& A = slices[order[q]];
        const Slice& B = slices[order[q + 1]];
        if (B.goal_deg - A.goal_deg > slice_gap_deg * 1.6f + 0.05f) continue;   // a gap in the sweep: leave it open
        const size_t sa = start[order[q]], sb = start[order[q + 1]], na = A.pts.size(), nb = B.pts.size();
        if (na < 2 || nb < 2) continue;
        size_t i = 0, j = 0;
        while (i + 1 < na || j + 1 < nb) {
            const bool step_a = j + 1 >= nb || (i + 1 < na && A.elev[i + 1] < B.elev[j + 1]);
            const int a = raw_to_out[sa + i], b = raw_to_out[sb + j];
            const int c = step_a ? raw_to_out[sa + i + 1] : raw_to_out[sb + j + 1];
            if (step_a) i++; else j++;
            if (a < 0 || b < 0 || c < 0) continue;                             // a point the noise filter removed
            const P3& p = cloud[a];
            const float lim = std::max(MESH_MIN_EDGE, arc * std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z));
            if (close(a, b, lim) && close(b, c, lim) && close(a, c, lim)) tris.push_back({a, b, c});
        }
    }
    return tris;
}

static bool is_noise(const std::vector<LaserPoint>& v, size_t i)
{
    if (i == 0 || i + 1 >= v.size()) return false;
    const LaserPoint &p = v[i - 1], &c = v[i], &n = v[i + 1];
    if (p.range < MIN_R || n.range < MIN_R || p.range > MAX_R || n.range > MAX_R) return false;
    if ((n.angle - p.angle) * 180.0f / (float)M_PI > EDGE_GAP_DEG) return false;
    const float lo = std::min(p.range, n.range), hi = std::max(p.range, n.range);
    if (hi - lo > EDGE_JUMP_M)                                    // an edge: c must sit on one of the two sides
        return c.range > lo + 0.05f && c.range < hi - 0.05f;
    const float mid = 0.5f * (p.range + n.range), off = std::fabs(c.range - mid);
    return hi - lo < 0.08f * hi && off > std::max(0.05f, 0.10f * c.range);   // smooth surface, lone spike
}

int main(int argc, char** argv)
{
    const char* out = "room.ply";
    std::string mode;
    float step = DEFAULT_STEP;
    int skip_turns = DEFAULT_SKIP;
    float pan_w = DEFAULT_PAN_W, tilt_h = DEFAULT_TILT_H;
    int front = DEFAULT_FRONT;
    bool interleave = true;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "drm" || a == "window") mode = a;
        else if (a.rfind("step=", 0) == 0) step = std::atof(a.c_str() + 5);
        else if (a.rfind("skip=", 0) == 0) skip_turns = std::atoi(a.c_str() + 5);
        else if (a.rfind("inter=", 0) == 0) interleave = std::atoi(a.c_str() + 6) != 0;
        else if (a.rfind("pan=", 0) == 0) pan_w = std::atof(a.c_str() + 4);
        else if (a.rfind("tilt=", 0) == 0) tilt_h = std::atof(a.c_str() + 5);
        else if (a.rfind("front=", 0) == 0) front = std::atoi(a.c_str() + 6) < 0 ? -1 : +1;
        else if (a.size() > 4 && a.compare(a.size() - 4, 4, ".ply") == 0) out = argv[i];
        else { std::printf("unknown option '%s' (use: file.ply drm|window step=N skip=N pan=N tilt=N front=+1|-1 inter=0|1)\n",
                           argv[i]); return 1; }
    }
    if (!(pan_w >= 0.0f && pan_w <= 180.0f)) { std::printf("pan must be 0 .. 180 degrees\n"); return 1; }
    if (!(tilt_h >= 1.0f && tilt_h <= 120.0f)) { std::printf("tilt must be 1 .. 120 degrees\n"); return 1; }
    const float pan_lo = -pan_w / 2, pan_hi = pan_w / 2;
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
    std::printf("window %.0f deg wide (pan %+.0f .. %+.0f) x %.0f deg tall, front=%+d, up=%.2f\n",
                pan_w, pan_lo, pan_hi, tilt_h, front, UP_DEG);
    // view from behind and a bit above the scanner, looking ahead at a point 1.5 m in front (a/d i/k +/- move it)
    screen.cam.yaw = -front * (float)M_PI / 2 + 0.35f;
    screen.cam.pitch = 0.2f;
    screen.cam.zoom = 3.5f;
    screen.cam.tx = front * 1.5f;
    screen.cam.spin = false;

    std::vector<Slice> slices;                  // the live map: newest slice per pan angle
    std::vector<P3> cloud;                      // all slices joined, for drawing and saving
    LaserScan scan;
    int step_i = 0;                             // the STEPS[] entry closest to the starting step (for z / x)
    for (int i = 0; i < N_STEPS; i++)
        if (std::fabs(STEPS[i] - step) < std::fabs(STEPS[step_i] - step)) step_i = i;
    float goal = pan_lo;
    int dir = +1, sweeps = 0, bad = 0;
    long filtered = 0;                          // samples dropped by EDGE_FILTER
    long outliers = 0;                          // points dropped by OUTLIER_FILTER (in the current map)
    float offset = 0.0f;                        // 0 or step/2: where this sweep's grid of angles starts
    bool quit = false, stopped = false;
    float last_pan = pan_lo;
    std::printf("step %.1f deg, skip %d turn(s) after each move. Sweeps back and forth until q or Ctrl+C.\n"
                "keys: s stop/start scanning, z / x step smaller / larger, q quit%s\n", step, skip_turns,
                screen.mode != Screen::NONE ? ", a/d rotate, i/k tilt, +/- zoom, t top, f front, space spin" : "");
    auto t_sweep = std::chrono::steady_clock::now(), t_stopped = t_sweep;
    double last_sweep_s = 0;

    // save the map with the object colours (background dimmed by distance)
    auto save_coloured = [&]() {
        std::vector<cv::Vec3b> rgb(cloud.size());
        for (size_t i = 0; i < cloud.size(); i++) rgb[i] = object_colour(cloud, i, screen.labels, screen.objs);
        save_ply(out, cloud, &rgb, &screen.tris);
    };

    // keys that control the scan (the view keys are handled inside screen.show)
    auto scan_key = [&](int key) {
        if (key == 'q') quit = true;
        if (key == 's') {
            stopped = !stopped;
            if (stopped) {                          // stop: the servo holds still, the map stays on screen
                t_stopped = std::chrono::steady_clock::now();
                std::printf("\nscanning STOPPED (s: start again, q: quit)\n");
                save_coloured();
            } else {                                // start again where it stopped; the pause is not sweep time
                t_sweep += std::chrono::steady_clock::now() - t_stopped;
                std::printf("scanning STARTED again\n");
            }
        }
        if (key == 'z' || key == 'x') {
            step_i = std::max(0, std::min(N_STEPS - 1, step_i + (key == 'x' ? 1 : -1)));
            step = STEPS[step_i];
            std::printf("\nstep is now %g deg%s\n", step, interleave && step < INTER_MIN_STEP ? " (interleaving off below 1 deg)" : "");
        }
    };

    while (!g_stop && !quit) {
        // 0. stopped: only show the map and read keys, about 15 frames per second
        if (stopped) {
            scan_key(screen.show(cloud, cloud.size(),
                cv::format("STOPPED   pan %.1f deg   step %g deg   %zu points", last_pan, step, cloud.size()),
                "s: start scanning   q: quit   z/x step   a/d i/k +/- view"));
            usleep(66000);
            continue;
        }

        // 1. move the servo, wait until it has stopped
        if (!servo_move_to(goal)) { std::printf("\nservo move failed\n"); break; }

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

        // the real angle, read back from the servo AFTER the turn: the servo counts a move as done when it is
        // within 0.5 deg, so with 0.5 deg steps it can report "done" before it has moved; by now it has settled
        float pan_deg = servo_angle();
        if (std::isnan(pan_deg)) pan_deg = goal;        // read failed (NaN): use the commanded angle
        const float pan = pan_deg * (float)M_PI / 180.0f;
        last_pan = pan_deg;

        // 3. this turn = one vertical slice at pan angle "pan" -> 3D points, only the window ahead
        Slice s{goal, pan_deg, sweeps, {}, {}};
        std::vector<std::pair<float, P3>> found;                       // (elevation, point), sorted below
        std::vector<LaserPoint> turn(scan.points.begin(), scan.points.end());
        std::sort(turn.begin(), turn.end(), [](const LaserPoint& a, const LaserPoint& b) { return a.angle < b.angle; });
        for (size_t i = 0; i < turn.size(); i++) {
            const LaserPoint& p = turn[i];
            if (p.range < MIN_R || p.range > MAX_R) continue;          // no echo, or the device itself
            if (EDGE_FILTER && is_noise(turn, i)) { filtered++; continue; }
            float e = p.angle * 180.0f / (float)M_PI - UP_DEG;          // degrees away from "up"
            while (e > 180.0f) e -= 360.0f;
            while (e <= -180.0f) e += 360.0f;                           // now -180 .. +180, 0 = up
            if (std::fabs(e) > 180.0f - BLIND_DEG / 2) continue;        // within 30 deg of "down": the stand
            if (e * front <= 0) continue;                               // the side behind the scanner
            if (std::fabs(std::fabs(e) - 90.0f) > tilt_h / 2) continue; // above / below the window (+-90 = horizontal)
            if (MIRROR) e = -e;
            const float er = e * (float)M_PI / 180.0f;
            const float side = p.range * std::sin(er);                  // sideways, inside the slice
            found.push_back({90.0f - std::fabs(e), {side * std::cos(pan), side * std::sin(pan), p.range * std::cos(er)}});
        }
        std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& f : found) { s.elev.push_back(f.first); s.pts.push_back(f.second); }

        // 4. the new slice REPLACES the old ones near the same angle (closer than half a step),
        //    so the map follows changes in the room instead of piling up old points.
        //    Compared on the COMMANDED angle: the read-back angle wanders a few tenths of a degree, and
        //    with 1 deg steps that left two slices (one per sweep) side by side at many angles.
        //    Slices older than one full sweep go too (left over when the step was changed).
        //    Interleaving: the previous sweep's slices sit half a step away, so only slices within a
        //    quarter step are "the same angle"; the map then holds the last two sweeps side by side.
        slices.erase(std::remove_if(slices.begin(), slices.end(), [&](const Slice& o) {
                         return std::fabs(o.goal_deg - goal) < step * 0.25f || o.sweep < sweeps - 1; }),
                     slices.end());
        slices.push_back(std::move(s));
        std::vector<P3> raw;
        std::vector<size_t> start;                                     // where each slice begins in raw
        for (const Slice& o : slices) { start.push_back(raw.size()); raw.insert(raw.end(), o.pts.begin(), o.pts.end()); }
        size_t newest = raw.size() - slices.back().pts.size();
        std::vector<int> raw_to_out;
        if (OUTLIER_FILTER) {
            cloud = remove_outliers(raw, newest, outliers, raw_to_out);
        } else {
            cloud = raw;
            raw_to_out.resize(raw.size());
            for (size_t i = 0; i < raw.size(); i++) raw_to_out[i] = (int)i;
        }
        {
            const float gap = interleave && step >= INTER_MIN_STEP ? step * 0.5f : step;   // between two slices
            const std::vector<Obj> prev = screen.objs;
            screen.labels = find_objects(cloud, prev, screen.objs, front, gap);
            screen.tris = build_mesh(slices, start, raw_to_out, cloud, gap);
        }

        std::printf("\rsweep %d %s   pan %6.1f deg   step %4.1f   slices %3zu   points %6zu   last sweep %4.1f s   bad %d   noise: edge %ld 3D %ld   objects %zu   triangles %zu   ",
                    sweeps + 1, dir > 0 ? "->" : "<-", pan_deg, step, slices.size(), cloud.size(), last_sweep_s, bad,
                    filtered, outliers, screen.objs.size(), screen.tris.size());
        std::fflush(stdout);

        // 5. live picture + keys
        const int key = screen.show(cloud, newest,
            cv::format("SWEEP %d %s   pan %.1f deg   step %g deg", sweeps + 1, dir > 0 ? ">>" : "<<", pan_deg, step),
            cv::format("points %zu   last sweep %.1f s   s stop   z/x step   q quit", cloud.size(), last_sweep_s));
        scan_key(key);

        // 6. next angle: keep going in this direction; at the window edges turn around (one sweep finished)
        //    Interleaving: every 2nd sweep uses the angles half a step further (e.g. 1 deg steps:
        //    -30, -29 .. 30, then 29.5, 28.5 .. -29.5, then -30 ..), so two sweeps fill each other's gaps.
        float next = goal + dir * step;
        if (next > pan_hi + 1e-3f || next < pan_lo - 1e-3f) {     // past the window edge: this sweep is done
            dir = -dir;
            sweeps++;
            const auto now = std::chrono::steady_clock::now();
            last_sweep_s = std::chrono::duration<double>(now - t_sweep).count();
            t_sweep = now;
            offset = (interleave && step >= INTER_MIN_STEP && sweeps % 2) ? step * 0.5f : 0.0f;
            const int last = (int)std::floor((pan_hi - pan_lo - offset) / step + 1e-3f);   // grid: lo + offset + k*step
            next = dir > 0 ? pan_lo + offset : pan_lo + offset + last * step;
        }
        goal = std::max(pan_lo, std::min(pan_hi, next));
    }
    std::printf("\n%d sweeps done\n", sweeps);

    servo_move_to(0.0f);                        // home
    servo_close();
    laser.turnOff();
    laser.disconnecting();
    save_coloured();                            // the latest map: the newest slice at every angle
    return 0;
}