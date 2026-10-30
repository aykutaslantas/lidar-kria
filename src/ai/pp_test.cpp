// pp_test.cpp - runs AMD's PointPillars (trained on KITTI car-lidar data) on the DPU B4096, on one of OUR scans
// (a .ply saved by lidar_scan3d), and prints the 3D boxes it finds.
//
// Build + run INSIDE the lidar-ai container (models mounted at /usr/share/vitis_ai_library/models):
//   g++ -std=c++17 -O2 pp_test.cpp -o pp_test -I/usr/include/opencv4 -lvitis_ai_library-pointpillars
//       -lvitis_ai_library-dpu_task -lvitis_ai_library-xnnpp -lvitis_ai_library-model_config
//       -lvitis_ai_library-math -lvart-util -lxir -pthread -ljson-c -lglog -lopencv_core     (all on one line)
//   ./pp_test /lidar/front.ply [floor_z] [intensity]
//      floor_z    height of OUR floor in the scan, m (lidar_scan3d prints "ground ... at 1.00 m" -> -1.00)
//      intensity  the X2 measures no intensity; KITTI points have 0..1. We give every point this value (default 0.3)
//
// What changes between our scan and KITTI:
//   - KITTI's lidar sits 1.73 m above the road, ours ~1 m above the floor: the whole scan is moved down so OUR floor
//     lands at KITTI's -1.73 m (otherwise a person would look like a 1 m-tall thing floating in the air).
//   - Axes: KITTI x forward, y left, z up. Ours: x forward (front=+1), z up. y might be mirrored; for upright people
//     that does not matter.
//   - The model only looks at x >= 0 (in front), up to about 70 m away; our points are all within a few metres.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <vitis/ai/pointpillars.hpp>

constexpr float KITTI_LIDAR_H = 1.73f;      // KITTI's lidar height above the road (m)

int main(int argc, char** argv)
{
    if (argc < 2) { std::printf("usage: %s scan.ply [floor_z=-1.0] [intensity=0.3]\n", argv[0]); return 1; }
    const float floor_z = argc > 2 ? std::atof(argv[2]) : -1.0f;
    const float intensity = argc > 3 ? std::atof(argv[3]) : 0.3f;
    const float dz = -KITTI_LIDAR_H - floor_z;      // added to every z: our floor -> -1.73

    // ---- read the .ply (ASCII, as lidar_scan3d writes it: x y z [r g b], then faces we ignore)
    std::ifstream f(argv[1]);
    if (!f) { std::printf("cannot open %s\n", argv[1]); return 1; }
    std::string line;
    size_t nv = 0;
    int nprop = 0;
    bool in_vertex = false;
    while (std::getline(f, line) && line != "end_header") {
        std::istringstream s(line);
        std::string w, kind;
        s >> w;
        if (w == "element") { s >> kind; in_vertex = kind == "vertex"; if (in_vertex) s >> nv; }
        else if (w == "property" && in_vertex) nprop++;
    }
    vitis::ai::V1F cloud;                          // x, y, z, intensity per point (KITTI layout)
    cloud.reserve(nv * 4);
    float zmin = 1e9f, zmax = -1e9f, xmax = 0;
    for (size_t i = 0; i < nv && std::getline(f, line); i++) {
        std::istringstream s(line);
        float x, y, z;
        if (!(s >> x >> y >> z)) continue;
        z += dz;
        cloud.insert(cloud.end(), {x, y, z, intensity});
        zmin = std::min(zmin, z); zmax = std::max(zmax, z); xmax = std::max(xmax, x);
    }
    std::printf("%s: %zu points (%d properties each), moved %+.2f m in z: z %.2f .. %.2f, x up to %.2f m\n",
                argv[1], cloud.size() / 4, nprop, dz, zmin, zmax, xmax);

    // ---- the network: part 0 = PointNet per pillar, part 1 = RPN (2D CNN on the top-down pillar picture)
    auto net = vitis::ai::PointPillars::create("pointpillars_kitti_12000_0_pt", "pointpillars_kitti_12000_1_pt");
    auto res = net->run(cloud);                    // first run (warm-up: buffers, caches)
    const int N = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N; i++) res = net->run(cloud);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / N;
    std::printf("PointPillars on the DPU: %.1f ms per scan (pre-processing + 2 DPU parts + post-processing)\n", ms);

    // ---- the boxes: label, score, centre (back in OUR frame), size, heading
    const auto& r = res.ppresult;
    std::printf("%zu detections\n", r.final_box_preds.size());
    static const char* NAMES[] = {"Car", "Cyclist", "Pedestrian"};   // class_names in the model's officialcfg
    std::printf("class        score   x      y      z_bottom  size(3 numbers, m)     yaw    distance\n");
    for (size_t i = 0; i < r.final_box_preds.size(); i++) {
        const auto& b = r.final_box_preds[i];
        const int l = r.label_preds[i];
        std::printf("%-10s   %.2f  %+5.2f  %+5.2f   %+5.2f    %4.2f %4.2f %4.2f   %+5.1f   %.2f m\n",
                    l >= 0 && l < 3 ? NAMES[l] : "?",
                    r.final_scores[i], b[0], b[1], b[2] - dz, b[3], b[4], b[5], b[6] * 180.0f / (float)M_PI,
                    std::hypot(b[0], b[1]));
    }
    return 0;
}
