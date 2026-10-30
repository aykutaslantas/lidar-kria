// servo_dynamixel.cpp - servo.hpp implemented for a DYNAMIXEL XM430-W210-T (Protocol 2.0) via U2D2.
//
// Pan angle -90 .. +90 deg is mapped to encoder 1024 .. 3072; pan 0 = raw 2048 = the home position, in the
// middle, so the whole range stays away from the 0/4095 encoder wrap.
// (Changed 2026-10-12: was 0 .. 180 with pan 0 at one end; the scanner now looks at a window around home.)
// servo_init() also writes Min/Max Position Limit = 1024/3072 into the servo, so even a bug cannot
// drive it outside the -90 .. +90 deg range.
//
// Build (see README / chat for SDK install):
//   g++ -O2 servo_test.cpp servo_dynamixel.cpp -o servo_test -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp

#include "servo.hpp"
#include "dynamixel_sdk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <string>
#include <thread>
#include <vector>

// ============================ SETTINGS ============================

// Fixed path of the U2D2, from:  ls -l /dev/serial/by-id/
// "auto" = use the one FTDI adapter found in /dev/serial/by-id/ (the U2D2 is FTDI; the lidar's
// CP2102 is Silicon Labs and is never chosen). Prefer pasting the real path here once you know it.
static const char*   SERVO_PORT = "auto";
static const int     SERVO_BAUD = 57600;
static const uint8_t SERVO_ID   = 0;

// Raw encoder position of pan 0 deg, read with Homing Offset = 0
// (DYNAMIXEL Wizard shows 180.0 deg <=> raw 2048). This is the platform's rest position.
static const int PAN0_RAW = 2048;
// +1: pan angle grows with increasing encoder position, -1: the other way.
static const int PAN_DIR = +1;

// Motion profile (velocity-based). Tuned for 1 deg steps every 0.15-0.3 s, no overshoot.
static const int PROFILE_VELOCITY     = 100;  // x0.229 rpm  (~23 rpm, ~137 deg/s for long moves)
static const int PROFILE_ACCELERATION = 50;   // x214.577 rev/min^2 (1 deg step ~60 ms)

static const float SETTLE_TOL_DEG  = 0.5f;    // "arrived" when within this of the goal and not moving
static const int   MOVE_TIMEOUT_MS = 3000;
static const int   COMM_RETRIES    = 3;       // retries for a lost status packet

// =================================================================

// Control table (XM430, Protocol 2.0)
static const uint16_t ADDR_OPERATING_MODE  = 11;   // 1 byte, EEPROM
static const uint16_t ADDR_HOMING_OFFSET   = 20;   // 4 bytes, EEPROM
static const uint16_t ADDR_MAX_POS_LIMIT   = 48;   // 4 bytes, EEPROM
static const uint16_t ADDR_MIN_POS_LIMIT   = 52;   // 4 bytes, EEPROM
static const uint16_t ADDR_TORQUE_ENABLE   = 64;   // 1 byte
static const uint16_t ADDR_HW_ERROR        = 70;   // 1 byte
static const uint16_t ADDR_PROFILE_ACC     = 108;  // 4 bytes
static const uint16_t ADDR_PROFILE_VEL     = 112;  // 4 bytes
static const uint16_t ADDR_GOAL_POSITION   = 116;  // 4 bytes
static const uint16_t ADDR_MOVING          = 122;  // 1 byte  (block read 122..135)
static const uint16_t ADDR_PRESENT_POS     = 132;  // 4 bytes
static const uint8_t  MODE_POSITION        = 3;

static const int   RANGE_MIN    = 1024;
static const int   RANGE_MAX    = 3072;
static const int   PAN0_READ    = (RANGE_MIN + RANGE_MAX) / 2;            // pan 0 (home) as the servo reports it
static const int   HOMING       = PAN0_READ - PAN0_RAW;
static const float UNITS_PER_DEG = 4096.0f / 360.0f;

static_assert(PAN_DIR == 1 || PAN_DIR == -1, "PAN_DIR must be +1 or -1");
static_assert(PAN0_RAW >= 0 && PAN0_RAW <= 4095, "PAN0_RAW must be 0..4095");

static dynamixel::PortHandler*   g_port  = nullptr;
static dynamixel::PacketHandler* g_pkt   = nullptr;
static bool                      g_ready = false;
static int                       g_profile_vel = -1;   // the Profile Velocity now in the servo (-1 = unknown)

// ---------------------------------------------------------------- helpers

static int32_t le32(const uint8_t* p)
{
    return (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
}

// Runs one SDK call with retries. 'call' returns the comm result and fills 'err'.
template <typename F>
static bool xfer(const char* what, F call)
{
    for (int attempt = 0; attempt < COMM_RETRIES; ++attempt) {
        uint8_t err = 0;
        int res = call(&err);
        if (res == COMM_SUCCESS) {
            if (err != 0)
                std::fprintf(stderr, "[servo] %s: servo reports %s\n", what, g_pkt->getRxPacketError(err));
            return true;
        }
        if (attempt == COMM_RETRIES - 1)
            std::fprintf(stderr, "[servo] %s failed: %s\n", what, g_pkt->getTxRxResult(res));
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    return false;
}

static bool write1(uint16_t addr, uint8_t v, const char* what)
{
    return xfer(what, [&](uint8_t* e) { return g_pkt->write1ByteTxRx(g_port, SERVO_ID, addr, v, e); });
}

static bool write4(uint16_t addr, int32_t v, const char* what)
{
    return xfer(what, [&](uint8_t* e) { return g_pkt->write4ByteTxRx(g_port, SERVO_ID, addr, (uint32_t)v, e); });
}

static bool read1(uint16_t addr, uint8_t* v, const char* what)
{
    return xfer(what, [&](uint8_t* e) { return g_pkt->read1ByteTxRx(g_port, SERVO_ID, addr, v, e); });
}

static bool read4(uint16_t addr, int32_t* v, const char* what)
{
    uint32_t u = 0;
    bool ok = xfer(what, [&](uint8_t* e) { return g_pkt->read4ByteTxRx(g_port, SERVO_ID, addr, &u, e); });
    *v = (int32_t)u;
    return ok;
}

static float units_to_deg(int32_t pos) { return (float)((pos - PAN0_READ) * PAN_DIR) / UNITS_PER_DEG; }

static int32_t deg_to_units(float deg) { return PAN0_READ + PAN_DIR * (int32_t)std::lround(deg * UNITS_PER_DEG); }

// Picks the serial port: the fixed SERVO_PORT, or with "auto" the single FTDI device in by-id.
static std::string find_port()
{
    if (std::strcmp(SERVO_PORT, "auto") != 0) {
        if (std::strstr(SERVO_PORT, "CP210") || std::strstr(SERVO_PORT, "Silicon_Labs")) {
            std::fprintf(stderr, "[servo] SERVO_PORT points to the lidar's CP2102 adapter; refusing to open it\n");
            return "";
        }
        return SERVO_PORT;
    }
    const char* dir = "/dev/serial/by-id";
    std::vector<std::string> found;
    if (DIR* d = opendir(dir)) {
        while (dirent* e = readdir(d)) {
            if (std::strstr(e->d_name, "FTDI")) found.push_back(std::string(dir) + "/" + e->d_name);
        }
        closedir(d);
    }
    if (found.size() == 1) return found[0];
    if (found.empty())
        std::fprintf(stderr, "[servo] no FTDI (U2D2) adapter in %s; is the U2D2 plugged in? "
                             "(check: ls -l %s)\n", dir, dir);
    else
        std::fprintf(stderr, "[servo] %zu FTDI adapters in %s; put the U2D2's path in SERVO_PORT\n",
                     found.size(), dir);
    return "";
}

// ---------------------------------------------------------------- servo.hpp

bool servo_init()
{
    g_ready = false;
    const std::string path = find_port();
    if (path.empty()) return false;

    g_port = dynamixel::PortHandler::getPortHandler(path.c_str());
    g_pkt  = dynamixel::PacketHandler::getPacketHandler(2.0);
    if (!g_port->openPort()) {
        std::fprintf(stderr, "[servo] cannot open %s (permission? try sudo or the dialout group)\n", path.c_str());
        return false;
    }
    if (!g_port->setBaudRate(SERVO_BAUD)) {
        std::fprintf(stderr, "[servo] cannot set baud rate %d on %s\n", SERVO_BAUD, path.c_str());
        g_port->closePort();
        return false;
    }

    uint16_t model = 0;
    if (!xfer("ping", [&](uint8_t* e) { return g_pkt->ping(g_port, SERVO_ID, &model, e); })) {
        std::fprintf(stderr, "[servo] no answer from ID %d at %d baud: is the 12 V supply on?\n", SERVO_ID, SERVO_BAUD);
        g_port->closePort();
        return false;
    }

    uint8_t hw = 0, mode = 0;
    int32_t homing = 0, min_lim = 0, max_lim = 0;
    bool ok = read1(ADDR_HW_ERROR, &hw, "read Hardware Error Status")
           && read1(ADDR_OPERATING_MODE, &mode, "read Operating Mode")
           && read4(ADDR_HOMING_OFFSET, &homing, "read Homing Offset")
           && read4(ADDR_MIN_POS_LIMIT, &min_lim, "read Min Position Limit")
           && read4(ADDR_MAX_POS_LIMIT, &max_lim, "read Max Position Limit");
    if (!ok) { g_port->closePort(); return false; }
    if (hw != 0) {
        std::fprintf(stderr, "[servo] servo has a hardware error (0x%02X); reboot it from DYNAMIXEL Wizard\n", hw);
        g_port->closePort();
        return false;
    }

    // EEPROM settings: only written if different (EEPROM needs torque off; the pan axis is vertical,
    // so the platform does not move when torque drops for a moment).
    if (mode != MODE_POSITION || homing != HOMING || min_lim != RANGE_MIN || max_lim != RANGE_MAX) {
        ok = write1(ADDR_TORQUE_ENABLE, 0, "torque off")
          && write1(ADDR_OPERATING_MODE, MODE_POSITION, "write Operating Mode")
          && write4(ADDR_HOMING_OFFSET, HOMING, "write Homing Offset")
          && write4(ADDR_MIN_POS_LIMIT, RANGE_MIN, "write Min Position Limit")
          && write4(ADDR_MAX_POS_LIMIT, RANGE_MAX, "write Max Position Limit");
        if (!ok) { g_port->closePort(); return false; }
    }

    ok = write4(ADDR_PROFILE_ACC, PROFILE_ACCELERATION, "write Profile Acceleration")
      && write4(ADDR_PROFILE_VEL, PROFILE_VELOCITY, "write Profile Velocity");
    g_profile_vel = PROFILE_VELOCITY;
    if (!ok) { g_port->closePort(); return false; }

    // Where is the platform now? It must be inside the pan range, otherwise the constants are wrong
    // or the platform was turned by hand; refuse to move in that case.
    int32_t pos = 0;
    if (!read4(ADDR_PRESENT_POS, &pos, "read Present Position")) { g_port->closePort(); return false; }
    const int margin = (int)(5 * UNITS_PER_DEG);
    if (pos < RANGE_MIN - margin || pos > RANGE_MAX + margin) {
        write1(ADDR_TORQUE_ENABLE, 0, "torque off");   // so the platform can be turned by hand
        std::fprintf(stderr, "[servo] platform is at %.1f deg, outside -90..+90: check PAN0_RAW/PAN_DIR, or turn the "
                             "platform by hand back to pan 0 (torque is off)\n", units_to_deg(pos));
        g_port->closePort();
        return false;
    }

    // Hold where we are (no jump when torque comes on); servo_move_to() does the moving.
    const int32_t hold = pos < RANGE_MIN ? RANGE_MIN : (pos > RANGE_MAX ? RANGE_MAX : pos);
    ok = write4(ADDR_GOAL_POSITION, hold, "write Goal Position")
      && write1(ADDR_TORQUE_ENABLE, 1, "torque on");
    if (!ok) { g_port->closePort(); return false; }

    g_ready = true;
    return true;
}

bool servo_move_to(float deg)
{
    if (!g_ready) { std::fprintf(stderr, "[servo] servo_move_to() before a successful servo_init()\n"); return false; }
    if (std::isnan(deg)) { std::fprintf(stderr, "[servo] servo_move_to(NaN)\n"); return false; }
    if (deg < -90.0f) deg = -90.0f;
    if (deg > 90.0f)  deg = 90.0f;

    // a sweep (servo_sweep_to) may have left a slow Profile Velocity: back to the normal one
    if (g_profile_vel != PROFILE_VELOCITY) {
        if (!write4(ADDR_PROFILE_VEL, PROFILE_VELOCITY, "write Profile Velocity")) return false;
        g_profile_vel = PROFILE_VELOCITY;
    }
    const int32_t goal = deg_to_units(deg);
    if (!write4(ADDR_GOAL_POSITION, goal, "write Goal Position")) return false;

    const int32_t tol = (int32_t)(SETTLE_TOL_DEG * UNITS_PER_DEG);   // 5 units = 0.44 deg
    const auto t_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(MOVE_TIMEOUT_MS);
    int32_t pos = 0;
    while (std::chrono::steady_clock::now() < t_end) {
        // One read for Moving (122) .. Present Position (132..135): 14 bytes, a single transaction.
        uint8_t buf[14];
        if (xfer("read status", [&](uint8_t* e) { return g_pkt->readTxRx(g_port, SERVO_ID, ADDR_MOVING, 14, buf, e); })) {
            const uint8_t moving = buf[0];
            pos = le32(&buf[ADDR_PRESENT_POS - ADDR_MOVING]);
            if (moving == 0 && std::abs(pos - goal) <= tol) return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    std::fprintf(stderr, "[servo] move to %.1f deg timed out after %d ms (at %.1f deg); blocked or no power?\n",
                 deg, MOVE_TIMEOUT_MS, units_to_deg(pos));
    return false;
}

// Continuous scanning: set the speed (Profile Velocity, unit 0.229 rpm = 1.374 deg/s) and the goal, and return
// without waiting; the lidar program reads servo_angle() once per lidar turn while the servo keeps moving.
bool servo_sweep_to(float deg, float speed_dps)
{
    if (!g_ready) { std::fprintf(stderr, "[servo] servo_sweep_to() before a successful servo_init()\n"); return false; }
    if (std::isnan(deg) || !(speed_dps > 0.0f)) { std::fprintf(stderr, "[servo] servo_sweep_to(%f, %f)\n", deg, speed_dps); return false; }
    if (deg < -90.0f) deg = -90.0f;
    if (deg > 90.0f)  deg = 90.0f;
    const int vel = std::max(1, (int)std::lround(speed_dps / 1.374f));
    if (vel != g_profile_vel) {
        if (!write4(ADDR_PROFILE_VEL, vel, "write Profile Velocity")) return false;
        g_profile_vel = vel;
    }
    return write4(ADDR_GOAL_POSITION, deg_to_units(deg), "write Goal Position");
}

float servo_angle()
{
    if (!g_ready) { std::fprintf(stderr, "[servo] servo_angle() before a successful servo_init()\n"); return NAN; }
    int32_t pos = 0;
    if (!read4(ADDR_PRESENT_POS, &pos, "read Present Position")) return NAN;
    return units_to_deg(pos);
}

void servo_close()
{
    if (g_port) {
        if (g_ready) write1(ADDR_TORQUE_ENABLE, 0, "torque off");
        g_port->closePort();
    }
    g_ready = false;
}
