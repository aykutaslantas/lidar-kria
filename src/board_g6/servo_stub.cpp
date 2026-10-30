// servo_stub.cpp - a pretend servo: remembers the angle and waits a little, like a real move would.
// Lets lidar_scan3d run without the real servo. Replace this file with the Dynamixel version later.
// servo_sweep_to is pretended too: the angle moves with the clock at the asked speed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include "servo.hpp"

using clk = std::chrono::steady_clock;
static float g_angle = 0.0f;                 // where it is (or where a sweep started)
static float g_target = 0.0f, g_speed = 0.0f;
static clk::time_point g_sweep_start;
static bool g_sweeping = false;

bool servo_init()
{
    std::printf("[servo stub] no real servo: the angle is only pretended\n");
    return true;
}

float servo_angle()
{
    if (!g_sweeping) return g_angle;
    const float t = std::chrono::duration<float>(clk::now() - g_sweep_start).count();
    const float d = g_target - g_angle, travel = std::min(std::fabs(d), g_speed * t);
    return g_angle + (d >= 0 ? travel : -travel);
}

bool servo_move_to(float deg)
{
    const float from = servo_angle();
    g_sweeping = false;
    std::this_thread::sleep_for(std::chrono::milliseconds(20 + (int)(std::fabs(deg - from) * 5)));   // ~5 ms per degree
    g_angle = deg;
    return true;
}

bool servo_sweep_to(float deg, float speed_dps)
{
    g_angle = servo_angle();
    g_target = deg;
    g_speed = speed_dps;
    g_sweep_start = clk::now();
    g_sweeping = true;
    return true;
}

void servo_close() {}
