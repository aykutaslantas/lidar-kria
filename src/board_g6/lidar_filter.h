// lidar_filter.h - shared by the PL kernel (lidar_filter.cpp), its testbench and the host (lidar_scan3d).
// The kernel's INTERFACE IS FROZEN: in, out, count, prm, state, n, ctrl, mode. New filters only add prm indices,
// ctrl bits or mode values, so the link configuration (the "block design") never changes again.
#pragma once
#include <cstdint>

constexpr int LF_MAX_N  = 512;   // samples per lidar turn (the X2 gives ~250; MAX_SAMPLES in lidar_scan3d is 290)
constexpr int LF_IN_W   = 3;     // in:  per sample {angle (rad), range (m), servo angle (deg)}, sorted by angle
constexpr int LF_OUT_W  = 4;     // out: per kept sample {x, y, z, order (deg)}: order = azimuth (flat) / elevation (side)
constexpr int LF_NPRM   = 64;    // prm: 64 floats, written by the host before every run (settings without a rebuild)
constexpr int LF_NCOUNT = 4;     // count: {kept, removed as noise, outside the window, kernel version}
constexpr int LF_STATE_FLOATS = 1 << 20;   // state: DDR scratch for later filters (line history, voxel grid), 4 MB
constexpr uint32_t LF_VERSION = 2;          // v1: range gate, edge/spike + thin, line median, window, geometry
                                            // v2: + time average and cross-line median on a grid in state
// The grid (v2) in state: one cell per (tilt bin, azimuth bin), 3 floats {range (m), sweeps averaged, sweep number}.
// Tilt bin = round((goal - P_TILT_MIN) / P_TILT_BIN), azimuth bin = floor((lidar angle + 180) / P_AZ_BIN).
constexpr int LF_GRID_NT = 256;             // tilt bins at most (e.g. 0.9 deg steps over 230 deg)
constexpr int LF_GRID_NA = 720;             // azimuth bins at most (0.5 deg bins over 360 deg)
constexpr int LF_CELL_W  = 3;
static_assert(LF_GRID_NT * LF_GRID_NA * LF_CELL_W <= LF_STATE_FLOATS, "the grid must fit in state");

// prm[] indices. 29 .. 62 are free for later filters; prm[63] is not used.
enum LfPrm {
    P_MIN_R = 0,      // 0.25 m   closer = the bracket / servo
    P_MAX_R,          // 8 m      the X2's limit
    P_EDGE_JUMP,      // 0.30 m   neighbours this far apart = an edge
    P_EDGE_GAP_DEG,   // 4 deg    neighbours further apart in angle are not compared
    P_SAME_M,         // 0.15 m   line median: a neighbour further than this = another surface
    P_FOV,            // flat: window width (deg)
    P_FWD,            // flat: the lidar angle that points ahead (deg)
    P_LEVEL,          // flat: the servo angle at which the plane is level (deg)
    P_TDIR,           // flat: +1 / -1, which way the servo tilts up
    P_ARM_X,          // flat: lidar centre ahead of the tilt axis (m)
    P_ARM_Y,          // flat: ... to the left (m)
    P_ARM_Z,          // flat: ... above (m)
    P_UP_DEG,         // side: the lidar angle that points straight up (deg)
    P_BLIND_DEG,      // side: blind zone around straight down (deg)
    P_TILT_H,         // side: window height (deg)
    P_OFFSET_M,       // side: scan plane offset from the pan axis (m)
    P_FRONT,          // side: +1 / -1, which half of the slice is ahead
    P_EDGE_MARGIN,    // 0.05 m   mixed pixel: at least this far from both surfaces
    P_SMOOTH_REL,     // 0.08     spike rule: neighbours agree within this fraction
    P_SPIKE_MIN,      // 0.05 m   spike rule: at least this far off ...
    P_SPIKE_REL,      // 0.10     ... or this fraction of the distance
    P_COUNT_V1,       // = 21: the parameters v1 reads (this slot itself is not used)
    P_GOAL = 21,      // v2: this turn's servo goal angle (deg): its tilt bin (written by the host every run)
    P_SWEEP,          // v2: this turn's sweep number (written every run)
    P_TILT_MIN,       // v2: the servo angle of tilt bin 0 (deg), e.g. -90
    P_TILT_BIN,       // v2: tilt bin size (deg) = the servo step, e.g. 0.9
    P_AZ_BIN,         // v2: azimuth bin size (deg), 0.5 .. 2, e.g. 1
    P_TAVG_SAME,      // v2: 0.10 m  time average: a bigger change = something moved: start again
    P_TAVG_MAX_N,     // v2: 4       time average over at most this many sweeps
    P_CROSS_SAME,     // v2: 0.15 m  cross median: a neighbour further than this = another surface
};

// ctrl bits (switched live, e.g. by the keys)
enum LfCtrl : uint32_t {
    C_EDGE   = 1u << 0,   // edge filter (mixed pixels, spikes)
    C_THIN   = 1u << 1,   // filter 4: keep a sample well in front of both neighbours (legs)
    C_LINE3  = 1u << 2,   // filter 1: median of 3 along the turn
    C_LINE5  = 1u << 3,   // filter 1: median of 5 (wins over C_LINE3)
    C_FLAT   = 1u << 4,   // flat mount (else side mount)
    C_MIRROR = 1u << 5,   // swap left / right
    C_TAVG   = 1u << 6,   // filter 3 (v2): time average on the grid
    C_CROSS  = 1u << 7,   // filter 2 (v2): cross-line median on the grid
};

// mode: 0 = process one turn. 1 = clear the grid (once at the start, or when the step or the mount changes).
// Other values are reserved for later filters (e.g. a voxel-grid update).
enum LfMode : uint32_t { M_TURN = 0, M_CLEAR = 1 };
