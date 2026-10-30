// servo_test.cpp - stand-alone test of servo_dynamixel.cpp (no lidar needed).
// Build: g++ -O2 servo_test.cpp servo_dynamixel.cpp -o servo_test -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp
// Run:   sudo ./servo_test

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "servo.hpp"

static double g_max_ms = 0.0, g_sum_ms = 0.0, g_max_err = 0.0;
static int g_moves = 0;

static void move(float goal, bool print = true)
{
    const auto t0 = std::chrono::steady_clock::now();
    if (!servo_move_to(goal)) {
        std::fprintf(stderr, "FAILED: servo_move_to(%.1f)\n", goal);
        servo_close();
        std::exit(1);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const float now = servo_angle();
    if (std::isnan(now)) {
        std::fprintf(stderr, "FAILED: servo_angle()\n");
        servo_close();
        std::exit(1);
    }
    const double err = std::fabs(now - goal);
    if (ms > g_max_ms) g_max_ms = ms;
    if (err > g_max_err) g_max_err = err;
    g_sum_ms += ms;
    ++g_moves;
    if (print) std::printf("goal %6.1f   angle %7.2f   err %5.2f   took %6.1f ms\n", goal, now, err, ms);
}

int main()
{
    if (!servo_init()) {
        std::fprintf(stderr, "FAILED: servo_init()\n");
        return 1;
    }

    std::printf("--- big moves: 0, -90, 90, 0 ---\n");
    const float big[] = {0.0f, -90.0f, 90.0f, 0.0f};
    for (float g : big) move(g);

    g_max_ms = g_sum_ms = g_max_err = 0.0;
    g_moves = 0;
    std::printf("--- 1 degree steps -90 -> 90 ---\n");
    move(-90.0f, false);
    for (int d = -89; d <= 90; ++d) move((float)d);

    std::printf("--- 1 deg steps: %d moves, average %.1f ms, slowest %.1f ms, largest error %.2f deg ---\n",
                g_moves, g_sum_ms / g_moves, g_max_ms, g_max_err);

    std::printf("--- back to 0 ---\n");
    move(0.0f);

    servo_close();
    std::printf("OK\n");
    return 0;
}
