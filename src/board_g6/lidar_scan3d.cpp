// lidar_scan3d.cpp - 3D scan of a window straight ahead: the lidar (mounted on its side) measures one vertical
// slice per turn and keeps only the part in front (default 180 deg tall: from straight up to straight down, minus
// the stand's blind zone at the bottom); the servo pans the slice across the
// window (default 90 deg wide, -45 .. +45 around the servo's home position), one step per good lidar turn.
// Saves a point cloud (.ply) and shows it LIVE: on the HDMI monitor (drm) or in a desktop window (window).
// Needs the servo code with pan -90 .. +90 and 0 = home (servo_dynamixel.cpp of 2026-10-12).
// PERSON DETECTION (2026-10-13): every object of every map update is turned into a small "front view" picture
// (person_frontview.hpp, the same as training) and sent to person_server, which runs the PersonNet CNN on the DPU
// inside the lidar-ai container (person_protocol.hpp: a Unix socket in ~/lidar/ai). Objects with p > 0.7 are marked
// "PERSON 0.93" and "HUMAN DETECTED" when an object was a person in at least PERSON_MIN_HITS of the last
// PERSON_WINDOW sweeps (2026-10-19: the objects go to the DPU once per sweep, at its end, one vote each). Without
// person_server the scanner works as before (the screen says "AI: off") and keeps trying to connect.
// Build (with the real Dynamixel; person_frontview.hpp + person_protocol.hpp in the same folder):
//   g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp -I/usr/include/xrt -lxrt_coreutil -luuid -pthread
//   (2026-10-20: + lidar_pl.hpp and lidar_filter.h in the same folder, and XRT for the PL filter)
// Build (with the pretend servo):
//   g++ -O2 lidar_scan3d.cpp servo_stub.cpp -o lidar_scan3d $(pkg-config --cflags --libs YDLIDAR_SDK opencv4)
// Run:   sudo ./lidar_scan3d drm                   live on the monitor, NOTHING saved (2026-10-20: the map is saved
//                                                  only if a .ply name is given, as below)
//        sudo ./lidar_scan3d room.ply              no picture, only the file
//        sudo ./lidar_scan3d room.ply drm          live on the monitor (first: sudo xmutil desktop_disable)
//        sudo -E ./lidar_scan3d room.ply window    live in a desktop window
// Options (any order, after the file name):
//        step=2     degrees per servo step (default 0.9, about the sample spacing of a thinned G6 turn, ~0.93 deg, so the
//                   picture is equally sharp left-right and up-down; bigger = faster, fewer slices)
//        skip=0     lidar turns thrown away after each move (default 1; 0 = faster, slightly smeared slices)
//        pan=90     window width, left-right, degrees (default 90: the servo sweeps -45 .. +45 around home)
//        tilt=180   window height, up-down, degrees (default 180 = straight up .. straight down; the lowest
//                   30 deg are the stand and are always cut, BLIND_DEG). tilt=60: -30 .. +30 around horizontal
//        front=-1   which side of the slice is "ahead": +1 (default) or -1 (if the scan shows what is behind)
//        inter=0    interleaving off (default on for steps of 1 deg and more; below 1 deg it is always off,
//                   because half of such a step is within the servo's own error of ~0.25 deg.
//                   On: every 2nd sweep is shifted by half a step, the map keeps the
//                   last two sweeps -> twice the left-right detail at the same sweep speed)
//        ground=0   do not look for the ground (default on: the floor gets its own dim colour, is never part of
//                   an object, and objects show their height above it, "h 1.62")
//        cont=0     stepped scanning: stop at every angle (default 1 = CONTINUOUS: the servo turns slowly
//                   without stopping, step degrees per lidar turn, so every turn is a slice: about 2x faster.
//                   Each sample gets its own pan angle from the time it was measured. avg=N needs cont=0)
//        avg=4      PRECISE MODE: stay at each angle for 4 lidar turns and keep, per direction, the median
//                   distance of the 4 (default 1 = off). Random range noise drops about 2x with avg=4, and a
//                   stray sample seen in only one turn is gone. Each sweep takes about (skip+avg)/(skip+1)
//                   times longer. For things that stand still: a moving person comes out blurred.
//        record=human  RECORD MODE (training data for the person detector): after every full sweep, the points of
//        record=other  the objects are added to a file next to the .ply (room.ply -> room.rec.txt; an existing
//                   file is added to, never overwritten). record=other: NOBODY in the window, every object is saved
//                   as "not a person"; with person detection on, also every view it scores above REC_LIVE_P, at once
//                   (sweep -1 in the file): exactly the mistakes to learn from. record=human: ONE person in the window, nearer to the scanner than every
//                   other person-sized object (top 0.5 .. 2.3 m above the ground, at most 1.5 m across); that
//                   nearest one is saved as "person" (marked PERSON (rec) on the screen), the others as
//                   "unknown" (not used: they may be pieces of the person). Python (rec_to_npz.py) turns the file
//                   into training pictures. The first sweep is not saved (it may start in the middle).
//        ai=0       no person detection (default: on, through /home/ubuntu/lidar/ai/person.sock); ai=/other/path.sock
//   e.g. sudo ./lidar_scan3d room.ply drm pan=60 tilt=60 step=2
// FLAT MOUNT (2026-10-14, "nodding lidar"): mount=flat
//        The lidar lies FLAT (its scan plane horizontal, as the X2 is made to turn) and the servo tilts the plane
//        up and down. Every lidar turn is then a whole horizontal slice, so the WIDTH costs no time; only the
//        height does (a 90 deg nod at 0.9 deg per turn: ~100 turns, ~9.5 s per sweep, for 180 deg wide).
//        nod=-45:45  the servo's tilt range in degrees, 0 = level, + = up (default -45:45)
//        fov=180     how wide the window ahead is, degrees, 20 .. 300 (the bracket is behind / beside)
//        Calibration, without rebuilding (see the FLAT_* constants):
//        fwd=180     the lidar angle (deg) that points straight ahead (default 180). At the start the program prints the
//                    angle of the nearest echo: put a box straight ahead of the scanner at ~1 m and read it off
//        level=0     the servo angle (deg) at which the scan plane is level (the terminal line shows "floor
//                    tilt": add that number to level= until it says ~0)
//        tdir=-1     the servo turns the other way (the floor comes out above the scanner / "ground not found")
//        mirror=1    left and right are swapped (you stand on the left, it draws you on the right)
//   e.g. sudo ./lidar_scan3d flat.ply drm mount=flat nod=-30:30   (a faster sweep: ~6.4 s)
// TOP MODE (2026-10-16): mode=top h=2.2   the flat mount high up (h = metres above the floor), looking down. Sets the
//        tilt range so that people near= .. far= metres away (default 1 .. 4) are seen whole, feet to head
//        (h=2.2: about -66 .. -3 deg; h=1.5 near=1.5: about -45 .. +18 deg; nod= overrides it), objects count up to TOP_OBJ_MAX_M away, the small map shows TOP_MAP_RANGE_M. The flat mount's
//        calibration options (fwd= level= tdir= mirror=) work the same. hold=0: release the servo at the end
//        (default for the flat mount: keep holding, so the lidar on its arm does not drop).
//        Clusters wider than 1.5 m are background (walls, desks). Key b (or bg=2 at the start): the next 2 sweeps
//        learn the EMPTY ROOM (keep it empty until the screen stops saying LEARNING); walls, furniture and the
//        ceiling are then left out of the objects altogether. The tilt never goes above +15 deg.
//   e.g. sudo ./lidar_scan3d top.ply drm mode=top h=2.2
//        dump=1 (tests, any mode): after every sweep the map is saved as top_s01.ply, top_s02.ply ... and every
//        object (identity, distance, height, size, p, hits) is added to top.log.txt
// SMOOTHING FILTERS (2026-10-16), switched LIVE with keys (the bottom status line shows them). Filter 1 is ON (line=3)
// at the start, the others are off:
//        line=3|5|0  key 1: median of 3 / 5 neighbouring samples ALONG one lidar turn (less noise inside a line);
//                  line=0 turns it off. Default 3: the best looking one in the first test on the board
//        cross=1   key 2: median ACROSS the neighbouring lines / slices at the same angle (no stripes on walls)
//        tavg=1    key 3: average each point over up to 4 sweeps (a still room gets smooth; a change of more than
//                  10 cm, e.g. a person moving, starts again at once)
//        lat=MS    keys [ ]: servo angle timing offset in ms (5 ms per key). Flat mount: if a wall or the floor comes
//                  out twice (up sweep and down sweep apart), change it until the two layers become one
//        thin=1    key 4 (default ON): keep a single sample that is well in front of both neighbours (a leg at
//                  3-4 m is often only one sample wide; the old spike rule deleted it). thin=0: the old behaviour
//        size=1    key 5 (default ON): objects only if person / chair sized and standing on the floor: top 0.45 .. 2.2 m
//                  above the floor, lowest point under 1.0 m, 0.15 .. 1.2 m wide, 40+ points (SIZE_*). The rest
//                  (wall pieces, boxes, things on tables, table legs) is drawn as background and not sent to the AI
//        verbose=1 key v: the status line for EVERY lidar turn in the terminal (default off: the terminal only shows
//                  one line per sweep and events like HUMAN DETECTED; the monitor shows everything anyway)
//        pl=1      key p (default 1): the per-turn filters (edge, thin, line median, window, x y z and, on a grid, time
//                  average + cross median) run in the PL, in the lidar_filter IP of the lidar-b1024 app (lidar_pl.hpp).
//                  Only if lidar-b1024 is the loaded design; otherwise, or with pl=0, the CPU filters as before.
//                  The keys 1 2 3 4 work the same in both (2 and 3 work on a grid in the PL: slightly different)
//        None of them mixes two different surfaces: neighbours more than 15 cm apart in distance are left out.
//        The person detector was trained on UNFILTERED scans: check its results before keeping a filter on.
// Keys (drm: in this terminal, window: click the window first):
//   v terminal status line per lidar turn on / off, 1 2 3 4 5 filters (see above), [ ] (or , .) servo timing offset -5 / +5 ms
//   s stop / start scanning (stopping also saves the map; the picture stays), q quit (works without a picture too)
//   z / x step smaller / larger (0.5 0.9 1 2 3 5 10 15 30 deg)
//   a / d rotate, i / k tilt, + / - zoom, t top view, f front view, space spin on/off
//   Screen (2026-10-27 redesign): dark slate, the room in greys, people in coral, the live scan line in cyan.
//   Top left: PERSON DETECTED / NO ONE IN VIEW, under it the map (scanner at the bottom, ahead = up, a ring every
//   metre, people as numbered coral dots). Top right: the people nearest first (distance, bearing left / right,
//   height, p). Bottom: tilt gauge, sweep, lidar Hz, filters, AI. In the 3D view every person has its number and
//   distance above the head. (Before 2026-10-27 the 3D view and the map were drawn MIRRORED, see Camera::to_px.)
//   c colours: objects (default: every object its own colour, background by distance) -> distance -> height
//   m model (default: the points joined into shaded triangles, a mesh) / dots
// It sweeps -45 -> +45 -> -45 -> ... until q or Ctrl+C, goes home, saves the latest map (newest slice per angle).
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
#include <atomic>
#include <deque>
#include <mutex>
#include <thread>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <termios.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/ocl.hpp>
#include "CYdLidar.h"
#include <sys/socket.h>
#include <sys/un.h>
#include "servo.hpp"
#include "person_frontview.hpp"
#include "person_protocol.hpp"
#include "lidar_pl.hpp"

// ---- mounting
// UP_DEG was -105 (hand test with lidar_sectors: -150 .. -60). Fitted from room.ply of 2026-10-12:
// with -91.75 the floor and ceiling come out flat (spread 2.2 cm / 1.3 cm instead of ~7 cm) and the
// walls vertical; with -105 the whole room was tilted ~13 deg. Re-check with calib_up.py after re-mounting.
constexpr float UP_DEG    = -91.75f;    // lidar angle that points straight up
constexpr float BLIND_DEG = 60.0f;      // cut this much around straight down (UP_DEG + 180): the stand and the board
constexpr float MIN_R     = 0.25f;      // closer points are the bracket / servo itself, not the room
constexpr float MAX_R     = 16.0f;      // G6 at 18 K samples a second (was 8: the X2's limit)
constexpr bool  MIRROR    = false;      // set true if the saved room comes out as a mirror image
constexpr int   DEFAULT_FRONT = +1;     // +1: "ahead" is the slice side with angles UP_DEG+0 .. UP_DEG+180
                                        // (it contains the lidar's own 0 deg direction), -1: the other side
// The lidar's scan plane does not pass through the servo axis: it is OFFSET_M to the side (along the
// horizontal direction perpendicular to the slice, positive = towards increasing pan). Fitted from room3.ply
// of 2026-10-12 (180 deg room scan): with -0.045 the walls come out sharpest (spread 4.0 -> 3.1 cm and
// 1.8 -> 1.1 cm). It matters most close by: at 0.7 m, 4.5 cm is about 3.7 deg of pan.
// Re-fit after re-mounting the lidar on the bracket.
constexpr float OFFSET_M  = -0.045f;

// ---- FLAT mount (mount=flat, see the top): the lidar lies flat, the servo tilts its scan plane up and down.
// World frame as before: the origin on the servo's (tilt) axis, x ahead, y left, z up.
constexpr float FLAT_FWD_DEG   = 180.0f; // lidar angle that points straight ahead      (fwd= overrides)
                                         // 2026-10-14 first test on the board: with 0 the map showed what is behind
constexpr float FLAT_LEVEL_DEG = 0.0f;   // servo angle at which the scan plane is level (level= overrides)
constexpr int   FLAT_TDIR      = +1;     // +1: a bigger servo angle tilts the plane UP (tdir=-1 if not)
constexpr bool  FLAT_MIRROR    = false;  // true: left and right swapped                  (mirror=1)
constexpr float FLAT_NOD_LO = -45.0f, FLAT_NOD_HI = 45.0f;   // tilt range, degrees from level (nod=lo:hi)
constexpr float FLAT_FOV_DEG   = 180.0f; // window width ahead (fov=)
// Where the lidar's centre sits relative to the tilt axis, measured in the LEVEL position, metres:
// ahead (x), to the left (y), above (z). Measure with a ruler after mounting; a few cm hardly matter at 1-3 m,
// but ARM_X / ARM_Z make the plane move forward / up a little as it tilts.
constexpr float FLAT_ARM_X = 0.0f, FLAT_ARM_Y = 0.0f, FLAT_ARM_Z = 0.0f;
// Objects: up-down, points may be FLAT_LINK_ZSCALE times further apart than sideways and still join (each row of a
// person is one lidar turn here; without it the head and the lower legs came out as separate pieces)
constexpr float FLAT_LINK_ZSCALE = 1.5f;   // 2.0 joined a person to clutter on the floor (real scan)

// ---- TOP mode (mode=top h=2.2): the flat mount, high up, looking down. The tilt range is worked out from the height
// so that a person is seen whole from TOP_NEAR_M to TOP_FAR_M away (feet at the near end, head at the far end).
constexpr float TOP_DEFAULT_H  = 2.2f;   // lidar height above the floor, metres (h=)
constexpr float TOP_NEAR_M     = 1.0f;   // nearest person (horizontal distance) seen whole (near=)
constexpr float TOP_FAR_M      = 4.0f;   // furthest person seen whole (far=)
constexpr float TOP_HEAD_M     = 2.0f;   // the top of a tall person
constexpr float TOP_MAX_DOWN   = 80.0f;  // never tilt further down than this (the stand below)
constexpr float TOP_OBJ_MAX_M  = 5.0f;   // objects up to this far (horizontal) are objects, not background
constexpr float TOP_MAP_RANGE_M = 5.0f;  // the small map shows this far
constexpr float TOP_MAX_UP     = 15.0f;  // never tilt further up than this. +5 cut the heads (lidar at 1.45 m, person
                                         // at 1.5 m needs +12); walls and ceiling are background (bg=) anyway
// BACKGROUND (bg=N, default 2 in mode=top): the first N full sweeps are learnt as the empty room (walls, furniture,
// shelves, ceiling); from then on points within BG_CELL of it take no part in the objects, like the ground. So a
// person in front of a wall or next to a desk is an object of its own. Key b: learn the background again.
constexpr int   TOP_BG_SWEEPS  = 2;      // sweeps learnt when key b is pressed (or bg=N: at the start)
constexpr float TOP_OBJ_MAX_EXT = 1.5f;  // mode=top: clusters wider than this are background (walls, desks)
constexpr float BG_FLOOR_M     = 0.15f;  // nothing this close above the floor is learnt as background
constexpr float BG_CELL        = 0.08f;  // grid of the background (m); a point is background if its cell or a
                                         // neighbouring cell was occupied in the empty room (~8 .. 16 cm)

// ---- precise mode (avg=N on the command line): N turns at each angle, the median distance per direction
constexpr int   DEFAULT_AVG = 1;        // 1 = off: one turn per angle, as before
constexpr float AVG_BIN_DEG = 0.8f;     // samples of the N turns within this much lidar angle are "the same
                                        // direction" (a thinned G6 turn has a sample about every 0.93 deg)

// ---- window and sweep (can be changed on the command line: pan=60 tilt=60 step=5 skip=1)
constexpr float DEFAULT_PAN_W  = 90.0f; // window width: the servo sweeps -45 .. +45 around home (pan 0)
constexpr float DEFAULT_TILT_H = 180.0f; // window height: the whole front half of each slice, up .. down
constexpr float DEFAULT_STEP = 0.9f;    // degrees per servo step: 101 slices per 90 deg sweep
constexpr float INTER_MIN_STEP = 1.0f;  // interleaving only for steps of at least this (half = 0.5 deg)
constexpr int   DEFAULT_SKIP = 1;       // stepped mode: 1 = only turns that started after the servo stopped
                                        // (0 = faster, but smeared slices)
constexpr bool  DEFAULT_CONT = true;    // continuous scanning (see cont= above)
// The heavy part (noise filter, ground, objects, mesh, drawing: 80 .. 200 ms for the whole map) runs in a second
// THREAD on another CPU core, so the main loop only takes lidar turns and drives the servo and never misses a turn.

// ---- lidar: YDLIDAR G6 (2026-10-27, was the X2: 115200 baud, one-way, ~250 samples per turn; that version is
// lidar_scan3d_before_g6.cpp). The G6 talks both ways at 512000 baud and takes 18 K samples a second whatever its
// speed (hz=5 .. 12, default 7): ~2700 per turn at 6.7 Hz, ~1500 at 12 Hz (scan.scanFreq stays 0 for the G6: the
// period comes from scan.config.scan_time). A turn far off 18000 / hz samples is broken (checksum errors, partial).
constexpr int   LIDAR_BAUD = 512000;
constexpr int   LIDAR_SAMPLE_K = 18;
constexpr float DEFAULT_HZ = 7.0f, MIN_HZ = 5.0f, MAX_HZ = 12.0f;
constexpr float RAW_LO = 0.75f, RAW_HI = 1.3f;   // a good turn: this times 18000 / hz samples
// Each turn is thinned to at most THIN_TARGET samples (groups of samples in a row -> the median distance of those
// with an echo): ~385 per turn at 7 Hz, ~375 at 12 Hz, one about every 0.95 deg, like the X2. So the lidar_filter IP
// (at most LF_MAX_N = 512 per turn), step 0.9, AVG_BIN_DEG and the person detector (trained on X2 scans) all stay
// as they were, and the noise drops.
constexpr int   THIN_TARGET = 400;
static_assert(THIN_TARGET <= LF_MAX_N, "a thinned G6 turn must fit the lidar_filter IP");
static float g_lidar_hz = DEFAULT_HZ;        // hz= : the lidar speed asked for (set by main)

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
static float g_obj_max_m = OBJ_MAX_M;        // the one in use (mode=top: TOP_OBJ_MAX_M, set by main)
static float g_obj_max_ext = 0.0f;           // > 0: clusters wider than this (m, left-right or front-back) are
                                             // background: walls, desks, shelves (mode=top: TOP_OBJ_MAX_EXT)
static float g_link_zscale = 1.0f;           // flat mount: FLAT_LINK_ZSCALE
static bool  g_only_people = false;          // mode=top: draw only confirmed people in colour, the rest dim
constexpr int   OBJ_MIN_PTS  = 25;           // smaller clusters are not objects
constexpr float OBJ_LINK_ARC = 0.03f;        // two points touch if closer than 3% of their distance (~1.7 deg) ...
constexpr float OBJ_LINK_MIN = 0.04f;        // ... but at least 4 cm
constexpr float OBJ_KEEP_M   = 0.5f;         // an object keeps its colour if it moved less than this since the last update

// ---- person detection (PersonNet on the DPU through person_server, see the top)
constexpr float  PERSON_THRESHOLD = 0.75f;   // p above this = person. Model 3 B1024 int8 (2026-10-20): 48/52 people,
                                             // 4/182 false alarms (0.8: 47/52, 4/182; int8 levels 0.731 / 0.777).
                                             // Before: 0.8 for model 2 (person_cnn_ft2, 2026-10-14, with the
                                             // chair / coat false alarms), on real scans of a place not used in
                                             // training: 46/52 people found, 2/182 false alarms
constexpr int    PERSON_WINDOW    = 1;       // the last this many SWEEPS (one vote each, at the end of the sweep) ...
constexpr int    PERSON_MIN_HITS  = 1;       // ... of which at least this many with p > PERSON_THRESHOLD: a person.
                                             // 1 of 1 (2026-10-19): decided as soon as a sweep ends (was 2 of 3)
                                             // (until 2026-10-19: 8 of the last 10 map updates, every update to the
                                             // DPU, ~100-200 DPU jobs a second; the KR260 kernel 5.15.0-1080 + zocl
                                             // corrupted kernel memory within minutes at that rate, see the serial log)
                                             // Live test 2026-10-14: people ~1.0 in every update; a chair (also with
                                             // a coat on it, or turned sideways) jumped above 0.7 only now and then
constexpr float  REC_LIVE_P       = 0.5f;    // record=other: also save every view the AI scores above this, at once
constexpr double REC_LIVE_GAP_S   = 0.3;     //   (not only at the end of a sweep), at most one per object per 0.3 s
constexpr double PERSON_RETRY_S   = 2.0;     // no person_server: try to connect again after this long
constexpr int    PERSON_TIMEOUT_MS = 1000;   // a reply that takes longer: person_server is stuck, drop the connection

// ---- 3D outlier filter over the whole map: a point needs OUT_MIN_NEIGH other points within its radius.
// The radius grows with distance (points are further apart far away): about 2 deg of arc, 5 .. 15 cm.
constexpr bool  OUTLIER_FILTER = true;

// ---- ground: the lowest big level surface below the lidar. Its points are drawn in their own dim colour and
// are never part of an object, so a person no longer melts into the floor; objects report their height above it.
// Found fresh at every update (seed: the lowest well-filled height band, then a least-squares plane that may tilt
// up to GROUND_MAX_TILT, e.g. a rover on a slope). If one update finds none, the last plane is kept.
constexpr bool  GROUND_DETECT   = true;        // ground=0 on the command line turns it off
constexpr float GROUND_MIN_DROP = 0.0f;        // 0: the lidar may sit on the floor (was 0.20; lowest band + 40 pts + 15 deg tilt pick the floor)
constexpr int   GROUND_MIN_PTS  = 40;          // fewer points on a level = not the ground (a table edge, noise)
constexpr float GROUND_TOL      = 0.03f;       // a point is ground within max(GROUND_TOL, GROUND_TOL_REL * distance)
constexpr float GROUND_TOL_REL  = 0.015f;      //   of the plane (the X2 gets noisier far away)
constexpr float GROUND_MAX_TILT = 15.0f;       // degrees; a steeper plane is a ramp or a wall, not the ground
constexpr float OUT_CELL       = 0.15f;      // grid cell = the largest radius
constexpr int   OUT_MIN_NEIGH  = 2;

// ---- smoothing filters (keys 1 2 3, see the top). A filter only moves a point along its own ray (its distance).
constexpr float SMOOTH_SAME_M  = 0.15f;  // line / cross: a neighbour further than this in distance = another surface
constexpr float CROSS_ELEV_DEG = 1.2f;   // cross: the neighbour line's sample must be this close in angle (~1 sample)
constexpr float TAVG_SAME_M    = 0.10f;  // tavg: a change bigger than this = something moved: that point starts again
constexpr float TAVG_ELEV_DEG  = 0.8f;   // tavg: the old sample must be this close in angle
constexpr int   TAVG_MAX_N     = 4;      // tavg: average over at most this many sweeps
constexpr float TAVG_SAME_3D_M = 0.04f;  // tavg: and the two points this close in 3D (the old line is not at exactly
                                         // the same tilt: on a slanted floor or table its sample lies elsewhere)
constexpr float LAT_STEP_MS    = 5.0f;   // keys [ ]: timing offset step
// ---- FILTER 5 (key 5, size=1, default on): an object is kept only if it has the size of a person or a chair and
// stands on the floor; everything else (wall pieces, boxes on the floor, things on tables, table legs) is background
constexpr int   SIZE_MIN_PTS   = 40;     // fewer points: too little to be a person or a chair
constexpr float SIZE_TOP_MIN   = 0.45f;  // top above the floor (m): at least a chair seat ...
constexpr float SIZE_TOP_MAX   = 2.20f;  // ... at most a tall person
constexpr float SIZE_LOW_MAX   = 1.00f;  // lowest point at most this high: it stands on the floor. 1.0, not 0.5
                                         // (2026-10-19): black trousers give no echo, a person behind a desk shows no
                                         // legs; such people start ~0.8-0.9 m above the floor and were never classified
constexpr float SIZE_W_MIN     = 0.15f;  // widest left-right / front-back extent (m): thinner = a table leg, a pole
constexpr float SIZE_W_MAX     = 1.20f;  // wider = a desk, a wall piece (a person next to a chair can be ~1.1 m)
constexpr float SIZE_W_BAND    = 1.20f;  // widths (SIZE_W_MAX, TOP_OBJ_MAX_EXT) count only points below this height above
                                         // the ground: spread arms (shoulder height) do not make a person "too wide";
                                         // desks, wall pieces and shelves are wide below it too (2026-10-20)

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
// colours (2026-10-27 redesign; written as web hex 0xRRGGBB, stored BGR): a calm dark slate ground, the room in cool
// greys (lighter = nearer), ONE accent for the live scan line (cyan) and ONE for people (coral), so a person is the
// first thing the eye finds. Panels are translucent cards with a thin border, text without outlines.
static cv::Scalar bgr(int hex) { return cv::Scalar(hex & 255, (hex >> 8) & 255, (hex >> 16) & 255); }
static cv::Vec3b vbgr(int hex) { return cv::Vec3b(hex & 255, (hex >> 8) & 255, (hex >> 16) & 255); }
static const cv::Scalar UI_BG = bgr(0x0E1116), UI_PANEL = bgr(0x161B22), UI_LINE = bgr(0x2A313C),
                        UI_GRID = bgr(0x1E2631), UI_TEXT = bgr(0xE6EDF3), UI_TEXT2 = bgr(0x8B949E),
                        UI_MUTED = bgr(0x59636E), UI_ACCENT = bgr(0x58C4DC), UI_PERSON = bgr(0xFF7A59),
                        UI_OK = bgr(0x3FB950), UI_REC = bgr(0xF85149);
static const cv::Vec3b C_NEAR = vbgr(0xB4C4D6), C_FAR = vbgr(0x323C49);         // the room, by distance
static const cv::Vec3b H_LOW = vbgr(0x2B5F8A), H_MID = vbgr(0x58C4DC), H_HIGH = vbgr(0xEDE6B9);   // by height
static const cv::Vec3b C_PERSON = vbgr(0xFF7A59), C_LIVE = vbgr(0x58C4DC);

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
    // (2026-10-27: x1 had the other sign, which drew the room MIRRORED: screen right x up pointed away from the
    // viewer. Now right x up = towards the viewer (to_viewer), so left is left.)
    cv::Point to_px(float x, float y, float z) const {
        x -= tx; y -= ty; z -= tz;
        const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
        const float x1 = y * sy - x * cy, y1 = x * sy + y * cy;
        const float up = z * cp - y1 * sp;
        const float scale = H / 9.0f * zoom;          // zoom 1: about 9 m fits the screen height
        return {cvRound(W / 2 + x1 * scale), cvRound(H / 2 - up * scale)};
    }
};

constexpr int UI_FONT = cv::FONT_HERSHEY_SIMPLEX;
// text on a card (no outline needed there)
static void text(cv::Mat& f, const std::string& s, cv::Point p, double scale, const cv::Scalar& c, int thick = 1)
{
    cv::putText(f, s, p, UI_FONT, scale, c, thick, cv::LINE_AA);
}
// text over the 3D view: a soft dark shadow keeps it readable on bright points
static void text_over(cv::Mat& f, const std::string& s, cv::Point p, double scale, const cv::Scalar& c, int thick = 1)
{
    cv::putText(f, s, p + cv::Point(1, 1), UI_FONT, scale, UI_BG, thick + 2, cv::LINE_AA);
    cv::putText(f, s, p, UI_FONT, scale, c, thick, cv::LINE_AA);
}
static int text_w(const std::string& s, double scale, int thick = 1)
{
    int base = 0;
    return cv::getTextSize(s, UI_FONT, scale, thick, &base).width;
}
// the Hershey fonts have no degree sign: a small ring after the number, returns the x after it
static int degree_mark(cv::Mat& f, cv::Point after, double scale, const cv::Scalar& c)
{
    const int r = std::max(2, (int)std::lround(scale * 5));
    cv::circle(f, {after.x + r + 1, after.y - (int)std::lround(scale * 22)}, r, c, 1, cv::LINE_AA);
    return after.x + 2 * r + 4;
}

static cv::Vec3b mix(const cv::Vec3b& a, const cv::Vec3b& b, float t)
{
    t = std::min(1.0f, std::max(0.0f, t));
    return {(uchar)(a[0] + (b[0] - a[0]) * t), (uchar)(a[1] + (b[1] - a[1]) * t), (uchar)(a[2] + (b[2] - a[2]) * t)};
}

// distance colours: near = light grey-blue, far = dark slate (a person close by stands out by brightness alone)
static cv::Vec3b distance_colour(const P3& p)
{
    const float r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
    return mix(C_NEAR, C_FAR, (r - CLOSE_M) / (FAR_M + 2.0f - CLOSE_M));
}

static cv::Vec3b height_colour(float z)
{
    const float t = (z - Z_LO) / (Z_HI - Z_LO);
    return t < 0.5f ? mix(H_LOW, H_MID, t * 2) : mix(H_MID, H_HIGH, t * 2 - 1);
}

// object colours: muted, related tones (one family, none of them the people's coral)
static const cv::Vec3b PALETTE[] = {vbgr(0x7AA2F7), vbgr(0x9ECE6A), vbgr(0xE0AF68), vbgr(0xBB9AF7),
                                    vbgr(0x7DCFFF), vbgr(0x73DACA), vbgr(0xC0CAF5), vbgr(0xB4F9F8)};
constexpr int N_PALETTE = sizeof(PALETTE) / sizeof(PALETTE[0]);

struct Obj {
    float cx, cy, cz;       // centre (m)
    float dist, bearing;    // horizontal distance (m) and angle (deg, 0 = straight ahead)
    int n;                  // number of points
    int colour;             // index into PALETTE, kept from update to update
    float height;           // top of the object above the ground (m); NAN when there is no ground
    float person = NAN;     // probability that it is a person (PersonNet on the DPU); NAN = not classified
    int person_hits = 0;    // in how many of the last PERSON_WINDOW updates it was a person (p > PERSON_THRESHOLD)
    bool is_person() const { return person_hits >= PERSON_MIN_HITS; }   // the confirmed decision
    int track = -1;         // identity from update to update (never reused; the colour is only for drawing and can
                            // repeat when there are more objects than colours)
};

// the ground plane z = a*x + b*y + c (lidar at the origin, z up)
struct Ground {
    bool ok = false;
    float a = 0, b = 0, c = 0;
    int n = 0;                                    // points on it (this update)
    float above(const P3& p) const { return p.z - (a * p.x + b * p.y + c); }   // height above the plane (m)
};

static float ground_tol(const P3& p)
{
    return std::max(GROUND_TOL, GROUND_TOL_REL * std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z));
}

// Least-squares plane z = a x + b y + c through the points idx (3x3 normal equations, Cramer's rule).
static bool fit_plane(const std::vector<P3>& pts, const std::vector<int>& idx, float& a, float& b, float& c)
{
    double sxx = 0, sxy = 0, syy = 0, sx = 0, sy = 0, sxz = 0, syz = 0, sz = 0;
    const double n = (double)idx.size();
    for (int i : idx) {
        const P3& p = pts[i];
        sxx += p.x * p.x; sxy += p.x * p.y; syy += p.y * p.y; sx += p.x; sy += p.y;
        sxz += p.x * p.z; syz += p.y * p.z; sz += p.z;
    }
    const double det = sxx * (syy * n - sy * sy) - sxy * (sxy * n - sy * sx) + sx * (sxy * sy - syy * sx);
    if (std::fabs(det) < 1e-6 * n * n * n) return false;   // the points (nearly) on a line: no tilt from them
    a = (float)((sxz * (syy * n - sy * sy) - sxy * (syz * n - sy * sz) + sx * (syz * sy - syy * sz)) / det);
    b = (float)((sxx * (syz * n - sy * sz) - sxz * (sxy * n - sy * sx) + sx * (sxy * sz - syz * sx)) / det);
    c = (float)((sxx * (syy * sz - syz * sy) - sxy * (sxy * sz - syz * sx) + sxz * (sxy * sy - syy * sx)) / det);
    return true;
}

// Finds the ground (see GROUND_*) and marks its points in is_ground. prev: the plane of the last update,
// used when no new one is found (e.g. the floor is out of view for a moment).
static Ground find_ground(const std::vector<P3>& pts, const Ground& prev, std::vector<char>& is_ground)
{
    is_ground.assign(pts.size(), 0);
    Ground g;
    // 1. seed: the LOWEST 2 cm height band that, with its neighbours (+-6 cm), holds GROUND_MIN_PTS points.
    //    Lowest, not biggest: below the lidar a table top can hold more points than the floor further away.
    constexpr float BIN = 0.02f;
    constexpr int HALF = 3;
    std::map<int, int> hist;
    for (const P3& p : pts) if (p.z < -GROUND_MIN_DROP) hist[(int)std::floor(p.z / BIN)]++;
    int seed_bin = 0;
    bool seeded = false;
    for (const auto& kv : hist) {                  // ascending height
        int sum = 0;
        for (int k = kv.first - HALF; k <= kv.first + HALF; k++) { auto it = hist.find(k); if (it != hist.end()) sum += it->second; }
        if (sum >= GROUND_MIN_PTS) { seed_bin = kv.first + HALF; seeded = true; break; }   // centre of the window
    }
    if (seeded) {
        // the fullest band near the seed is the level itself
        int best = -1;
        for (int k = seed_bin - HALF; k <= seed_bin + HALF; k++) { auto it = hist.find(k); if (it != hist.end() && it->second > best) { best = it->second; seed_bin = k; } }
        g.a = 0; g.b = 0; g.c = (seed_bin + 0.5f) * BIN;
        // 2. refine: take the points near the current plane, fit a plane through them, repeat with a narrower
        //    band. Starting wide and narrowing slowly lets a tilted floor (rover on a slope) be taken in step by
        //    step: a level band through a tilted floor first holds only a strip of it.
        float band = 0.12f;
        for (int it = 0; it < 8; it++) {
            std::vector<int> near;
            for (int i = 0; i < (int)pts.size(); i++)
                if (std::fabs(g.above(pts[i])) < std::max(band, ground_tol(pts[i]))) near.push_back(i);
            if ((int)near.size() < GROUND_MIN_PTS) break;
            float a = 0, b = 0, c = 0;
            const bool fitted = fit_plane(pts, near, a, b, c);
            if (fitted && std::atan(std::hypot(a, b)) * 180.0f / (float)M_PI <= GROUND_MAX_TILT) {
                g.a = a; g.b = b; g.c = c;
            } else {                               // no usable tilt: a level plane through the points
                double s = 0;
                for (int i : near) s += pts[i].z;
                g.a = 0; g.b = 0; g.c = (float)(s / near.size());
            }
            band = band > 0.035f ? band * 0.75f : 0.0f;   // ... down to the normal tolerance only
        }
        g.ok = g.c < -GROUND_MIN_DROP * 0.5f;
    }
    if (!g.ok && prev.ok) { g = prev; }            // nothing new: keep the last plane
    if (!g.ok) return g;
    g.n = 0;
    for (size_t i = 0; i < pts.size(); i++)
        if (std::fabs(g.above(pts[i])) < ground_tol(pts[i])) { is_ground[i] = 1; g.n++; }
    if (g.n < GROUND_MIN_PTS / 2) { g.ok = false; is_ground.assign(pts.size(), 0); }
    return g;
}

// Groups the points into clusters: two points belong together if they are closer than
// max(OBJ_LINK_MIN, OBJ_LINK_ARC * distance), and never less than 1.5 x the gap between two slices
// (slice_gap_deg: the step, or half of it when interleaving), so a big step does not cut objects into slices. Clusters with OBJ_MIN_PTS points or more whose centre is
// nearer than OBJ_MAX_M become objects. Returns, per point, the object index (-1 = background, -2 = ground).
// Ground points (is_ground) take no part: so a person standing on the floor is not joined to it.
// Colours: each new object takes the colour of the nearest object of the last update (if it is within
// OBJ_KEEP_M and not taken yet), so a person keeps one colour while moving; otherwise a free colour.
static std::vector<int> find_objects(const std::vector<P3>& pts, const std::vector<Obj>& prev,
                                     std::vector<Obj>& objs, int front, float slice_gap_deg,
                                     const std::vector<char>& is_ground, const Ground& ground)
{
    auto cell = [](float v) { return (int)std::floor(v / OUT_CELL); };     // OUT_CELL >= the largest link
    const float arc = std::max(OBJ_LINK_ARC, 1.5f * slice_gap_deg * (float)M_PI / 180.0f);
    auto key = [](int x, int y, int z) {
        return ((int64_t)(x + 4096) << 26) | ((int64_t)(y + 4096) << 13) | (int64_t)(z + 4096);
    };
    auto on_ground = [&](int i) { return i < (int)is_ground.size() && is_ground[i]; };
    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(pts.size());
    for (int i = 0; i < (int)pts.size(); i++)
        if (!on_ground(i)) grid[key(cell(pts[i].x), cell(pts[i].y), cell(pts[i].z))].push_back(i);

    std::vector<int> cluster(pts.size(), -1);
    std::vector<std::vector<int>> members;
    for (int seed = 0; seed < (int)pts.size(); seed++) {
        if (cluster[seed] >= 0 || on_ground(seed)) continue;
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
            const float link_z = std::min(OUT_CELL, link * g_link_zscale), kz = (link * link) / (link_z * link_z);
            const int cx = cell(p.x), cy = cell(p.y), cz = cell(p.z);
            for (int dx = -1; dx <= 1; dx++)
                for (int dy = -1; dy <= 1; dy++)
                    for (int dz = -1; dz <= 1; dz++) {
                        const auto it = grid.find(key(cx + dx, cy + dy, cz + dz));
                        if (it == grid.end()) continue;
                        for (int j : it->second) {
                            if (cluster[j] >= 0) continue;
                            const float ex = pts[j].x - p.x, ey = pts[j].y - p.y, ez = pts[j].z - p.z;
                            if (ex * ex + ey * ey + ez * ez * kz < link2) { cluster[j] = id; todo.push_back(j); }
                        }
                    }
        }
    }

    // flat mount: a head that came out as its own small piece (a gap at the neck: dark hair reflects little) is
    // put back on the body right below it: piece at most HEAD_MAX_PTS points and HEAD_SPAN_M tall, its bottom at
    // most HEAD_GAP_M above the body's top, at most HEAD_XY_M sideways from the body's top part
    if (g_link_zscale > 1.0f) {
        constexpr int HEAD_MAX_PTS = 80;
        constexpr float HEAD_SPAN_M = 0.35f, HEAD_GAP_M = 0.20f, HEAD_XY_M = 0.20f;
        struct Box { float x = 0, y = 0, z0 = 1e9f, z1 = -1e9f; };
        std::vector<Box> bx(members.size());
        for (size_t k = 0; k < members.size(); k++) {
            for (int i : members[k]) { bx[k].z0 = std::min(bx[k].z0, pts[i].z); bx[k].z1 = std::max(bx[k].z1, pts[i].z); }
            int n = 0;                                                 // x, y: the middle of the top 30 cm
            for (int i : members[k])
                if (pts[i].z > bx[k].z1 - 0.30f) { bx[k].x += pts[i].x; bx[k].y += pts[i].y; n++; }
            bx[k].x /= n; bx[k].y /= n;
        }
        for (size_t h = 0; h < members.size(); h++) {
            if ((int)members[h].size() > HEAD_MAX_PTS || bx[h].z1 - bx[h].z0 > HEAD_SPAN_M) continue;
            int body = -1;
            float best = HEAD_XY_M;
            for (size_t b = 0; b < members.size(); b++) {
                if (b == h || (int)members[b].size() <= HEAD_MAX_PTS) continue;
                const float gap = bx[h].z0 - bx[b].z1;
                const float d = std::hypot(bx[h].x - bx[b].x, bx[h].y - bx[b].y);
                if (gap > -0.05f && gap < HEAD_GAP_M && d < best) { best = d; body = (int)b; }
            }
            if (body < 0) continue;
            members[body].insert(members[body].end(), members[h].begin(), members[h].end());
            members[h].clear();
        }
    }

    // clusters -> objects (biggest first, so the big ones get first pick of the old colours)
    std::vector<int> order(members.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return members[a].size() > members[b].size(); });
    std::vector<int> label(pts.size(), -1);
    for (int i = 0; i < (int)pts.size(); i++) if (on_ground(i)) label[i] = is_ground[i] == 1 ? -2 : -1;   // 2 = background
    std::vector<char> prev_taken(prev.size(), 0), colour_used(N_PALETTE, 0);
    objs.clear();
    for (int k : order) {
        const std::vector<int>& m = members[k];
        if ((int)m.size() < OBJ_MIN_PTS) break;
        Obj o{0, 0, 0, 0, 0, (int)m.size(), -1, NAN};
        std::vector<float> h;                                          // heights above the ground
        for (int i : m) {
            o.cx += pts[i].x; o.cy += pts[i].y; o.cz += pts[i].z;
            if (ground.ok) h.push_back(ground.above(pts[i]));
        }
        if (!h.empty()) {                                              // the top, ignoring the highest 2 % (noise)
            const size_t q = std::min(h.size() - 1, (size_t)(h.size() * 0.98f));
            std::nth_element(h.begin(), h.begin() + q, h.end());
            o.height = h[q];
        }
        o.cx /= m.size(); o.cy /= m.size(); o.cz /= m.size();
        o.dist = std::hypot(o.cx, o.cy);
        if (o.dist > g_obj_max_m) continue;                            // background
        if (g_obj_max_ext > 0) {                                       // too wide for a person: a wall, a desk
            float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
            for (int i : m) {
                if (ground.ok && ground.above(pts[i]) >= SIZE_W_BAND) continue;   // spread arms do not count
                x0 = std::min(x0, pts[i].x); x1 = std::max(x1, pts[i].x); y0 = std::min(y0, pts[i].y); y1 = std::max(y1, pts[i].y);
            }
            if (x1 >= x0 && (x1 - x0 > g_obj_max_ext || y1 - y0 > g_obj_max_ext)) continue;
        }
        o.bearing = std::atan2(o.cy, o.cx * front) * 180.0f / (float)M_PI;
        int best = -1;
        float best_d = OBJ_KEEP_M;
        for (size_t q = 0; q < prev.size(); q++) {
            if (prev_taken[q]) continue;
            const float d = std::sqrt((prev[q].cx - o.cx) * (prev[q].cx - o.cx) + (prev[q].cy - o.cy) * (prev[q].cy - o.cy) +
                                      (prev[q].cz - o.cz) * (prev[q].cz - o.cz));
            if (d < best_d) { best_d = d; best = (int)q; }
        }
        static int next_track = 0;                                     // identities are never reused
        if (best >= 0) { prev_taken[best] = 1; o.colour = prev[best].colour; o.track = prev[best].track; }
        else {
            o.track = next_track++;
            for (int c = 0; c < N_PALETTE; c++) if (!colour_used[c]) { o.colour = c; break; }
        }
        if (o.colour < 0 || o.colour >= N_PALETTE) o.colour = o.track % N_PALETTE;   // more objects than colours
        colour_used[o.colour] = 1;
        for (int i : m) label[i] = (int)objs.size();
        objs.push_back(o);
    }
    return label;
}

// the ground in its own colour: a dark slate, under the room's greys and the bright objects
static const cv::Vec3b GROUND_COLOUR = vbgr(0x283240);

// the colour of point i in "objects" mode: people coral, other objects their muted colour (mode=top: only people
// get a colour), the ground its own, the rest of the room grey by distance
static cv::Vec3b object_colour(const std::vector<P3>& pts, size_t i, const std::vector<int>& label,
                               const std::vector<Obj>& objs)
{
    if (i < label.size() && label[i] >= 0) {
        const Obj& o = objs[label[i]];
        if (o.is_person()) return C_PERSON;
        if (!g_only_people) return PALETTE[o.colour];
    }
    if (i < label.size() && label[i] == -2) return GROUND_COLOUR;
    return distance_colour(pts[i]);
}

static void dot(cv::Mat& img, cv::Point p, const cv::Vec3b& c)    // 2 x 2 pixels
{
    if (p.x < 0 || p.y < 0 || p.x >= W - 1 || p.y >= H - 1) return;
    img.at<cv::Vec3b>(p.y, p.x) = c;     img.at<cv::Vec3b>(p.y, p.x + 1) = c;
    img.at<cv::Vec3b>(p.y + 1, p.x) = c; img.at<cv::Vec3b>(p.y + 1, p.x + 1) = c;
}

// A card: a translucent rounded rectangle with a thin border (border = UI_LINE, or a colour to highlight it)
constexpr int UI_M = 12;                                            // the margin around everything (pixels)
static void card(cv::Mat& img, cv::Rect r, const cv::Scalar& border = UI_LINE, double alpha = 0.86)
{
    r &= cv::Rect(0, 0, img.cols, img.rows);
    if (r.width < 8 || r.height < 8) return;
    const int rad = 6;
    cv::Mat roi = img(r), mask(r.size(), CV_8U, cv::Scalar(0)), blend;
    cv::rectangle(mask, cv::Rect(rad, 0, r.width - 2 * rad, r.height), 255, cv::FILLED);
    cv::rectangle(mask, cv::Rect(0, rad, r.width, r.height - 2 * rad), 255, cv::FILLED);
    for (const cv::Point& c : {cv::Point(rad, rad), cv::Point(r.width - rad - 1, rad), cv::Point(rad, r.height - rad - 1),
                              cv::Point(r.width - rad - 1, r.height - rad - 1)})
        cv::circle(mask, c, rad, 255, cv::FILLED, cv::LINE_AA);
    cv::addWeighted(cv::Mat(r.size(), img.type(), UI_PANEL), alpha, roi, 1 - alpha, 0, blend);
    blend.copyTo(roi, mask);
    const int x0 = r.x, y0 = r.y, x1 = r.x + r.width - 1, y1 = r.y + r.height - 1;
    cv::line(img, {x0 + rad, y0}, {x1 - rad, y0}, border, 1, cv::LINE_AA);
    cv::line(img, {x0 + rad, y1}, {x1 - rad, y1}, border, 1, cv::LINE_AA);
    cv::line(img, {x0, y0 + rad}, {x0, y1 - rad}, border, 1, cv::LINE_AA);
    cv::line(img, {x1, y0 + rad}, {x1, y1 - rad}, border, 1, cv::LINE_AA);
    cv::ellipse(img, {x0 + rad, y0 + rad}, {rad, rad}, 180, 0, 90, border, 1, cv::LINE_AA);
    cv::ellipse(img, {x1 - rad, y0 + rad}, {rad, rad}, 270, 0, 90, border, 1, cv::LINE_AA);
    cv::ellipse(img, {x1 - rad, y1 - rad}, {rad, rad}, 0, 0, 90, border, 1, cv::LINE_AA);
    cv::ellipse(img, {x0 + rad, y1 - rad}, {rad, rad}, 90, 0, 90, border, 1, cv::LINE_AA);
}

// a small upper-case label (the card titles and the status bar's field names)
static void label_text(cv::Mat& img, const std::string& s, cv::Point p) { text(img, s, p, 0.33, UI_MUTED); }

// The small 2D map under the status pill: the scanner at the bottom, ahead = up, left = left (as you stand
// behind it); a ring every metre up to the map's range, the window as a faint wedge, other objects as grey dots,
// people as numbered coral dots (the same numbers as the people card and the 3D view).
constexpr int   MAP_W = 196, MAP_H = 150;
constexpr float MAP_RANGE_M = 3.0f;                                 // the map shows this far
static float g_map_range_m = MAP_RANGE_M;                           // the one in use (mode=top: further)
static float g_pan_half_deg = 45.0f;                                // half the window width (set by main)

// the confirmed people, nearest first: the card lists them and the map and the 3D view number them in this order
static std::vector<int> people_by_distance(const std::vector<Obj>& objs)
{
    std::vector<int> idx;
    for (int k = 0; k < (int)objs.size(); k++)
        if (objs[k].is_person()) idx.push_back(k);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return objs[a].dist < objs[b].dist; });
    return idx;
}
static void person_badge(cv::Mat& img, cv::Point at, int number, int r = 7)   // a numbered coral disc
{
    cv::circle(img, at, r + 2, UI_BG, cv::FILLED, cv::LINE_AA);
    cv::circle(img, at, r, UI_PERSON, cv::FILLED, cv::LINE_AA);
    const std::string s = std::to_string(number);
    const double sc = r >= 8 ? 0.42 : 0.36;
    text(img, s, at + cv::Point(-text_w(s, sc) / 2, (int)std::lround(sc * 12)), sc, UI_BG, 1);
}

static void draw_map(cv::Mat& img, cv::Rect box, const std::vector<Obj>& objs)
{
    card(img, box);
    label_text(img, "MAP", {box.x + 10, box.y + 16});
    const std::string rng = cv::format("%.0f m", g_map_range_m);
    label_text(img, rng, {box.x + box.width - 10 - text_w(rng, 0.33), box.y + 16});
    const cv::Point o(box.x + box.width / 2, box.y + box.height - 14);   // the scanner
    const float sc = (box.height - 40) / g_map_range_m;                   // pixels per metre
    auto to_map = [&](float x, float y) { return cv::Point(o.x - (int)std::lround(y * sc), o.y - (int)std::lround(x * sc)); };
    cv::Mat clip = img(box);
    const cv::Point oc = o - box.tl();
    // the window: a faint cyan wedge
    const float half = std::min(179.0f, g_pan_half_deg);
    std::vector<cv::Point> wedge{oc};
    for (float a = -half; a <= half + 0.01f; a += 4.0f) {
        const float t = a * (float)M_PI / 180.0f;
        wedge.push_back(to_map(g_map_range_m * std::cos(t), g_map_range_m * std::sin(t)) - box.tl());
    }
    cv::Mat tint = clip.clone();
    cv::fillPoly(tint, std::vector<std::vector<cv::Point>>{wedge}, UI_ACCENT, cv::LINE_AA);
    cv::addWeighted(tint, 0.06, clip, 0.94, 0, clip);
    cv::line(clip, oc, wedge[1], UI_LINE, 1, cv::LINE_AA);
    cv::line(clip, oc, wedge.back(), UI_LINE, 1, cv::LINE_AA);
    for (int r = 1; r <= (int)g_map_range_m; r++) {                     // a ring every metre, its number under its end
        cv::ellipse(clip, oc, {(int)(r * sc), (int)(r * sc)}, 0, 180, 360, UI_LINE, 1, cv::LINE_AA);
        const std::string s = std::to_string(r);
        const int lx = o.x + (int)(r * sc) - text_w(s, 0.3) / 2;
        if (lx + text_w(s, 0.3) < box.x + box.width - 6) text(img, s, {lx, o.y + 11}, 0.3, UI_MUTED);
    }
    cv::line(img, {box.x + 8, o.y}, {box.x + box.width - 8, o.y}, UI_LINE, 1, cv::LINE_AA);   // the baseline
    for (const Obj& ob : objs)                                           // other objects: small grey dots
        if (!ob.is_person() && ob.dist <= g_map_range_m) {
            const cv::Point p = to_map(ob.cx, ob.cy);
            if (box.contains(p)) cv::circle(img, p, 2, UI_TEXT2, cv::FILLED, cv::LINE_AA);
        }
    cv::circle(img, o, 4, UI_ACCENT, cv::FILLED, cv::LINE_AA);           // the scanner
    const std::vector<int> people = people_by_distance(objs);
    for (size_t n = 0; n < people.size(); n++) {
        const Obj& ob = objs[people[n]];
        if (ob.dist <= g_map_range_m) person_badge(img, to_map(ob.cx, ob.cy), (int)n + 1, 6);
    }
}

// the pill at the top left: PERSON DETECTED (coral) / NO ONE IN VIEW (green dot, quiet)
static void draw_status_pill(cv::Mat& img, cv::Point at, int n_people)
{
    const bool human = n_people > 0;
    const std::string s = !human ? "NO ONE IN VIEW" : n_people == 1 ? "PERSON DETECTED" : cv::format("%d PEOPLE DETECTED", n_people);
    const double sc = 0.45;
    const cv::Rect r(at.x, at.y, text_w(s, sc, human ? 2 : 1) + 36, 28);
    card(img, r, human ? UI_PERSON : UI_LINE, human ? 0.92 : 0.86);
    cv::circle(img, {r.x + 15, r.y + 14}, 4, human ? UI_PERSON : UI_OK, cv::FILLED, cv::LINE_AA);
    text(img, s, {r.x + 26, r.y + 19}, sc, human ? UI_TEXT : UI_TEXT2, human ? 2 : 1);
}

// The people card at the top right: nearest first, numbered as on the map; distance big, then the bearing
// (left / right of straight ahead) and the detector's probability
constexpr int PEOPLE_W = 196;
static void draw_people(cv::Mat& img, const std::vector<Obj>& objs)
{
    const std::vector<int> people = people_by_distance(objs);
    const int rows = std::min<int>(4, (int)people.size());
    const int h = 30 + (rows ? rows * 38 + (people.size() > 4 ? 16 : 0) : 26) + 6;
    const cv::Rect box(W - UI_M - PEOPLE_W, UI_M, PEOPLE_W, h);
    card(img, box);
    label_text(img, "PEOPLE", {box.x + 10, box.y + 18});
    const std::string count = std::to_string(people.size());
    text(img, count, {box.x + box.width - 10 - text_w(count, 0.45), box.y + 19}, 0.45, people.empty() ? UI_MUTED : UI_PERSON);
    cv::line(img, {box.x + 10, box.y + 28}, {box.x + box.width - 10, box.y + 28}, UI_LINE, 1);
    if (people.empty()) {
        text(img, "nobody in the window", {box.x + 10, box.y + 48}, 0.38, UI_MUTED);
        return;
    }
    int y = box.y + 30;
    for (int n = 0; n < rows; n++) {
        const Obj& o = objs[people[n]];
        person_badge(img, {box.x + 20, y + 19}, n + 1, 8);
        const std::string d = cv::format("%.1f m", o.dist);
        text(img, d, {box.x + 38, y + 18}, 0.55, UI_TEXT, 1);
        const int bx = box.x + 38;
        const std::string b = cv::format("%.0f", std::fabs(o.bearing));
        text(img, b, {bx, y + 33}, 0.36, UI_TEXT2);
        const int x2 = degree_mark(img, {bx + text_w(b, 0.36), y + 33}, 0.36, UI_TEXT2) + 3;
        const std::string side = std::fabs(o.bearing) < 3 ? "ahead" : o.bearing > 0 ? "left" : "right";
        text(img, side, {x2, y + 33}, 0.36, UI_TEXT2);
        if (!std::isnan(o.person)) {
            const std::string p = cv::format("%.0f%%", o.person * 100);
            text(img, p, {box.x + box.width - 10 - text_w(p, 0.38), y + 33}, 0.38, UI_TEXT2);
        }
        if (!std::isnan(o.height)) {
            const std::string hh = cv::format("%.2f m tall", o.height);
            text(img, hh, {box.x + box.width - 10 - text_w(hh, 0.36), y + 18}, 0.36, UI_MUTED);
        }
        y += 38;
    }
    if (people.size() > 4) text(img, cv::format("+%zu more", people.size() - 4), {box.x + 38, y + 10}, 0.36, UI_MUTED);
}

// What the status bar shows (filled by the main loop, copied to the worker thread with the map)
struct Hud {
    bool stopped = false;
    const char* axis = "TILT";        // TILT (flat mount) / PAN (side mount)
    float angle = 0, lo = -45, hi = 45;   // the scan direction now and the window's ends (deg, as the user sees them)
    int dir = +1;                     // +1 = towards hi
    int sweep = 0;
    float last_sweep_s = 0, hz = 0;
    std::string filters;              // "PL 0.42 ms" / "CPU"
    size_t points = 0;
};

// one field of the status bar: a small label and a value under it; returns the x after it
static int bar_field(cv::Mat& img, int x, int y, const std::string& label, const std::string& value,
                     const cv::Scalar& c = UI_TEXT)
{
    label_text(img, label, {x, y + 13});
    text(img, value, {x, y + 30}, 0.42, c);
    return x + std::max(text_w(label, 0.33), text_w(value, 0.42));
}

// The status bar at the bottom: the scan direction on a gauge between the window's ends, the sweep with its
// progress, the lidar speed, the filters and the person detector
constexpr int BAR_H = 40;
static void draw_bar(cv::Mat& img, const Hud& hud, const std::string& ai_line)
{
    const cv::Rect box(UI_M, H - UI_M - BAR_H, W - 2 * UI_M, BAR_H);
    card(img, box);
    const int y = box.y + 2;
    int x = box.x + 12;
    // the gauge: a track from lo to hi, the scan direction as a cyan mark, an arrow the way it moves
    label_text(img, hud.axis, {x, y + 13});
    const std::string v = cv::format("%+.1f", hud.angle);
    text(img, v, {x, y + 30}, 0.42, UI_TEXT);
    degree_mark(img, {x + text_w(v, 0.42), y + 30}, 0.42, UI_TEXT);
    const int gx = x + 72, gw = 96, gy = y + 25;
    cv::line(img, {gx, gy}, {gx + gw, gy}, UI_LINE, 2, cv::LINE_AA);
    if (hud.hi > hud.lo) {
        const float t = std::min(1.0f, std::max(0.0f, (hud.angle - hud.lo) / (hud.hi - hud.lo)));
        const int mx = gx + (int)std::lround(t * gw);
        cv::line(img, {gx, gy}, {mx, gy}, hud.stopped ? UI_MUTED : UI_ACCENT, 2, cv::LINE_AA);
        cv::circle(img, {mx, gy}, 4, hud.stopped ? UI_MUTED : UI_ACCENT, cv::FILLED, cv::LINE_AA);
        if (!hud.stopped) {
            const int ax = mx + hud.dir * 9;
            const cv::Point tri[3] = {{ax + hud.dir * 4, gy}, {ax - hud.dir * 2, gy - 4}, {ax - hud.dir * 2, gy + 4}};
            cv::fillConvexPoly(img, tri, 3, UI_ACCENT, cv::LINE_AA);
        }
        text(img, cv::format("%+.0f", hud.lo), {gx, y + 13}, 0.3, UI_MUTED);
        const std::string hs = cv::format("%+.0f", hud.hi);
        text(img, hs, {gx + gw - text_w(hs, 0.3), y + 13}, 0.3, UI_MUTED);
    }
    x = gx + gw + 22;
    if (hud.stopped) {
        x = bar_field(img, x, y, "SCAN", "paused  (s resume)", UI_TEXT2) + 22;
        x = bar_field(img, x, y, "POINTS", std::to_string(hud.points)) + 22;
    } else {
        x = bar_field(img, x, y, "SWEEP", hud.sweep > 0 ? cv::format("#%d  %.1f s", hud.sweep, hud.last_sweep_s) : "-") + 22;
        x = bar_field(img, x, y, "LIDAR", cv::format("%.1f Hz", hud.hz)) + 22;
        x = bar_field(img, x, y, "FILTERS", hud.filters.empty() ? "-" : hud.filters) + 22;
    }
    std::string ai = ai_line.rfind("AI: ", 0) == 0 ? ai_line.substr(4) : ai_line;
    const bool ai_on = !ai.empty() && ai.rfind("off", 0) != 0 && ai.rfind("waiting", 0) != 0;
    const int room = box.x + box.width - 12 - x;
    while (!ai.empty() && text_w(ai, 0.42) > room) ai.pop_back();
    bar_field(img, x, y, "AI", ai.empty() ? "off" : ai, ai_on ? UI_TEXT : UI_TEXT2);
}

// cloud[newest ..] is the slice just measured: drawn as the cyan scan line on top
// mark: record=human, the object that is saved as "person" (-1 = none). line2: the record mode's line ("" = none).
// ai_line: the person detection's status (the status bar's AI field)
static void render(cv::Mat& img, const std::vector<P3>& cloud, size_t newest, const Camera& cam,
                   const std::vector<int>& label, const std::vector<Obj>& objs, const std::vector<Tri>& tris,
                   const Ground& ground, const Hud& hud, const std::string& line2, int mark = -1,
                   const std::string& ai_line = "")
{
    img.setTo(UI_BG);
    // range rings every metre, on the floor when it is known (else on the lidar's level plane), and faint spokes
    auto floor_z = [&](float x, float y) { return ground.ok ? ground.a * x + ground.b * y + ground.c : 0.0f; };
    for (int r = 1; r <= 6; r++) {
        std::vector<cv::Point> ring;
        for (int a = 0; a <= 72; a++) {
            const float t = a / 72.0f * 2 * (float)M_PI, x = r * std::cos(t), y = r * std::sin(t);
            ring.push_back(cam.to_px(x, y, floor_z(x, y)));
        }
        cv::polylines(img, ring, false, UI_GRID, 1, cv::LINE_AA);
    }
    for (int a = -60; a <= 60; a += 30) {
        const float t = a * (float)M_PI / 180.0f, x = 6 * std::cos(t), y = 6 * std::sin(t);
        cv::line(img, cam.to_px(0, 0, floor_z(0, 0)), cam.to_px(x, y, floor_z(x, y)), UI_GRID, 1, cv::LINE_AA);
    }
    auto colour_of = [&](size_t i) {
        if (cam.colour_mode == 1 && i < label.size() && label[i] == -2) return GROUND_COLOUR;   // ground stays apart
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
            const float lit = 0.35f + 0.65f * std::fabs(nx * v.x + ny * v.y + nz * v.z) / len;
            const cv::Vec3b c = colour_of(t.a);
            const cv::Point tri[3] = {px[t.a], px[t.b], px[t.c]};
            cv::fillConvexPoly(img, tri, 3, cv::Scalar(c[0] * lit, c[1] * lit, c[2] * lit), cv::LINE_8);
        }
    } else {
        for (size_t i = 0; i < newest && i < cloud.size(); i++)
            dot(img, cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z), colour_of(i));
    }
    for (size_t i = newest; i < cloud.size(); i++)    // the slice just measured: the cyan scan line
        dot(img, cam.to_px(cloud[i].x, cloud[i].y, cloud[i].z), C_LIVE);

    const cv::Point o = cam.to_px(0, 0, 0);           // the lidar: a cyan dot in a ring
    cv::circle(img, o, 7, UI_ACCENT, 1, cv::LINE_AA);
    cv::circle(img, o, 3, UI_ACCENT, cv::FILLED, cv::LINE_AA);

    // people in the 3D view: the number above the head (the same as on the map and the card) and the distance
    const std::vector<int> people = people_by_distance(objs);
    for (size_t n = 0; n < people.size(); n++) {
        const Obj& ob = objs[people[n]];
        const float top = ground.ok && !std::isnan(ob.height) ? floor_z(ob.cx, ob.cy) + ob.height : ob.cz + 0.5f;
        const cv::Point foot = cam.to_px(ob.cx, ob.cy, top), at = foot + cv::Point(0, -16);
        cv::line(img, foot, at + cv::Point(0, 8), UI_PERSON, 1, cv::LINE_AA);
        person_badge(img, at, (int)n + 1, 8);
        text_over(img, cv::format("%.1f m", ob.dist), at + cv::Point(13, 5), 0.42, UI_TEXT);
    }
    if (mark >= 0 && mark < (int)objs.size()) {        // record=human: the one being saved
        const Obj& ob = objs[mark];
        text_over(img, "REC", cam.to_px(ob.cx, ob.cy, ob.cz + 0.6f) + cv::Point(-14, 0), 0.42, UI_REC, 1);
    }

    const int top_y = UI_M;
    draw_status_pill(img, {UI_M, top_y}, (int)people.size());
    draw_map(img, cv::Rect(UI_M, top_y + 28 + 8, MAP_W, MAP_H), objs);
    draw_people(img, objs);
    draw_bar(img, hud, ai_line);
    if (!line2.empty()) {                              // record mode: a red REC pill above the status bar
        const double sc = 0.4;
        const cv::Rect r(UI_M, H - UI_M - BAR_H - 8 - 26, text_w(line2, sc) + 34, 26);
        card(img, r, UI_REC);
        cv::circle(img, {r.x + 14, r.y + 13}, 4, UI_REC, cv::FILLED, cv::LINE_AA);
        text(img, line2, {r.x + 24, r.y + 18}, sc, UI_TEXT);
    }
}

// The connection to person_server (in the lidar-ai container, next to the DPU). Used by the worker thread only.
// classify() sends the pictures of all objects of one map update and gets one probability each. If person_server
// is not there (not started yet, restarted, crashed), classify() returns false at once and tries again after
// PERSON_RETRY_S, so the scanner never waits for it.
class PersonClient {
   public:
    explicit PersonClient(std::string path) : path_(std::move(path)) {}
    ~PersonClient() { drop(); }
    bool connected() const { return fd_ >= 0; }
    const std::string& path() const { return path_; }

    bool classify(const std::vector<float>& pics, int n, std::vector<float>& p) {
        p.assign(n, NAN);
        if (fd_ < 0 && !try_connect()) return false;
        n = std::min<int>(n, (int)person_protocol::MAX_COUNT);
        const uint32_t head[2] = {person_protocol::MAGIC, (uint32_t)n};
        uint32_t reply[2] = {0, 0};
        const bool ok = person_protocol::send_all(fd_, head, sizeof(head)) &&
                        (n == 0 || person_protocol::send_all(fd_, pics.data(), (size_t)n * frontview::SIZE * sizeof(float))) &&
                        person_protocol::recv_all(fd_, reply, sizeof(reply)) && reply[0] == person_protocol::MAGIC &&
                        reply[1] == (uint32_t)n && (n == 0 || person_protocol::recv_all(fd_, p.data(), (size_t)n * sizeof(float)));
        if (!ok) {
            std::printf("\n[ai] lost person_server (%s): trying again every %.0f s\n", path_.c_str(), PERSON_RETRY_S);
            p.assign(p.size(), NAN);
            drop();
        }
        return ok;
    }

   private:
    bool try_connect() {
        const auto now = std::chrono::steady_clock::now();
        if (tried_ && std::chrono::duration<double>(now - last_try_).count() < PERSON_RETRY_S) return false;
        tried_ = true;
        last_try_ = now;
        const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path_.c_str());
        if (fd < 0 || connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
            if (fd >= 0) close(fd);
            return false;
        }
        timeval tv{PERSON_TIMEOUT_MS / 1000, (PERSON_TIMEOUT_MS % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        fd_ = fd;
        std::printf("\n[ai] connected to person_server (%s)\n", path_.c_str());
        return true;
    }
    void drop() {
        if (fd_ >= 0) close(fd_);
        fd_ = -1;
    }
    std::string path_;
    int fd_ = -1;
    bool tried_ = false;
    std::chrono::steady_clock::time_point last_try_{};
};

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
    Ground ground;                                    // the ground plane (filled by main)
    int mark = -1;                                    // record=human: the object marked "PERSON (rec)"
    bool human = false;                               // HUMAN DETECTED (an object is a confirmed person)
    std::string ai_line;                              // the person detection's status, drawn under the legend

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
    int show(const std::vector<P3>& cloud, size_t newest, const Hud& hud, const std::string& l2) {
        int key = -1;
        if (mode == NONE) {
            key = keys->get();
        } else {
            if (cam.spin) cam.yaw += 0.03f;
            render(img, cloud, newest, cam, labels, objs, tris, ground, hud, l2, mark, ai_line);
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
static const float STEPS[] = {0.5f, 0.9f, 1, 2, 3, 5, 10, 15, 30};
constexpr int N_STEPS = sizeof(STEPS) / sizeof(STEPS[0]);

// one measured slice: the commanded pan angle (its slot in the map), the angle read back from the servo
// (used for the geometry), the sweep it belongs to and its 3D points
struct Slice { float goal_deg; float pan_deg; int sweep; std::vector<P3> pts; std::vector<float> elev;
               std::vector<unsigned char> cnt; };   // cnt (tavg): over how many sweeps each point is averaged
// (elev: the elevation of each point in degrees, the points sorted from bottom to top: the mesh needs that order)

// ---- smoothing filters (keys 1 2 3). Distances are measured from the origin (the servo axis); a filter moves a
// point along its own ray. (Flat mount: exact while FLAT_ARM_* = 0. Side mount: the 4.5 cm offset makes it
// very slightly approximate, far below the lidar's noise.)
static inline float ray_len(const P3& p) { return std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z); }
static inline P3 at_range(const P3& p, float r)
{
    const float k = r / std::max(1e-6f, ray_len(p));
    return {p.x * k, p.y * k, p.z * k};
}
// the sample of slice o nearest to angle e (o.elev is sorted), or -1 if none is within max_d degrees
static int nearest_elev(const Slice& o, float e, float max_d)
{
    if (o.elev.empty()) return -1;
    const int i = (int)(std::lower_bound(o.elev.begin(), o.elev.end(), e) - o.elev.begin());
    int best = -1;
    float bd = max_d;
    for (int k = i - 1; k <= i; k++)
        if (k >= 0 && k < (int)o.elev.size() && std::fabs(o.elev[k] - e) <= bd) { bd = std::fabs(o.elev[k] - e); best = k; }
    return best;
}
// FILTER 1 (key 1, line=3|5): the median of the distances of 3 or 5 neighbouring samples ALONG one turn (sorted by
// angle). Samples of another surface (more than SMOOTH_SAME_M away) or across a gap take no part, so an edge stays.
static std::vector<float> line_median(const std::vector<LaserPoint>& v, int width)
{
    std::vector<float> out(v.size());
    const int h = width / 2;
    float buf[8];
    for (size_t i = 0; i < v.size(); i++) {
        out[i] = v[i].range;
        if (h <= 0 || v[i].range < MIN_R || v[i].range > MAX_R) continue;
        int n = 0;
        for (int d = -h; d <= h; d++) {
            const long j = (long)i + d;
            if (j < 0 || j >= (long)v.size()) continue;
            const LaserPoint& q = v[j];
            if (q.range < MIN_R || q.range > MAX_R) continue;
            if (std::fabs(q.angle - v[i].angle) * 180.0f / (float)M_PI > EDGE_GAP_DEG) continue;
            if (std::fabs(q.range - v[i].range) > SMOOTH_SAME_M) continue;
            buf[n++] = q.range;
        }
        std::nth_element(buf, buf + n / 2, buf + n);
        out[i] = n % 2 ? buf[n / 2] : 0.5f * (buf[n / 2] + *std::max_element(buf, buf + n / 2));
    }
    return out;
}
// FILTER 2 (key 2, cross=1): the median ACROSS lines: each point with the samples at the same angle in the two
// neighbouring slices (flat mount: the lines above and below; side mount: the slices left and right).
static void cross_median(std::vector<Slice>& sl, float gap_deg)
{
    std::vector<int> order(sl.size());
    for (size_t k = 0; k < order.size(); k++) order[k] = (int)k;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return sl[a].goal_deg < sl[b].goal_deg; });
    std::vector<std::vector<P3>> res(sl.size());
    for (size_t q = 0; q < order.size(); q++) {
        const Slice& s = sl[order[q]];
        res[order[q]] = s.pts;
        const Slice* nb[2] = {nullptr, nullptr};
        if (q > 0 && s.goal_deg - sl[order[q - 1]].goal_deg <= gap_deg * 1.6f + 0.05f) nb[0] = &sl[order[q - 1]];
        if (q + 1 < order.size() && sl[order[q + 1]].goal_deg - s.goal_deg <= gap_deg * 1.6f + 0.05f) nb[1] = &sl[order[q + 1]];
        if (!nb[0] && !nb[1]) continue;                               // a gap in the sweep: nothing to compare with
        for (size_t j = 0; j < s.pts.size() && j < s.elev.size(); j++) {
            const float r = ray_len(s.pts[j]);
            float v[3] = {r, 0, 0};
            int n = 1;
            for (const Slice* o : nb) {
                if (!o) continue;
                const int k = nearest_elev(*o, s.elev[j], CROSS_ELEV_DEG);
                if (k < 0) continue;
                const float ro = ray_len(o->pts[k]);
                if (std::fabs(ro - r) <= SMOOTH_SAME_M) v[n++] = ro;
            }
            if (n == 1) continue;
            std::sort(v, v + n);
            res[order[q]][j] = at_range(s.pts[j], n == 3 ? v[1] : 0.5f * (v[0] + v[1]));
        }
    }
    for (size_t k = 0; k < sl.size(); k++) sl[k].pts.swap(res[k]);
}
// FILTER 3 (key 3, tavg=1): the new slice s is averaged with the slice it replaces (old, the same angle one sweep
// ago), point by point, over up to TAVG_MAX_N sweeps. A point that moved more than TAVG_SAME_M starts again.
static void time_average(Slice& s, const Slice* old)
{
    s.cnt.assign(s.pts.size(), 1);
    if (!old || old->cnt.size() != old->pts.size()) return;
    for (size_t j = 0; j < s.pts.size() && j < s.elev.size(); j++) {
        const int k = nearest_elev(*old, s.elev[j], TAVG_ELEV_DEG);
        if (k < 0) continue;
        const float r = ray_len(s.pts[j]), ro = ray_len(old->pts[k]);
        if (std::fabs(ro - r) > TAVG_SAME_M) continue;
        const P3 &a = s.pts[j], &b = old->pts[k];
        if ((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z) > TAVG_SAME_3D_M * TAVG_SAME_3D_M) continue;
        const int n = std::min<int>(old->cnt[k], TAVG_MAX_N - 1);
        s.pts[j] = at_range(s.pts[j], (r + n * ro) / (n + 1));
        s.cnt[j] = (unsigned char)(n + 1);
    }
}

// FILTER 5: keeps only the objects of person / chair size that stand on the floor (see SIZE_*); the others become
// background (label -1). Needs the ground.
static void keep_person_chair_sized(const std::vector<P3>& pts, std::vector<int>& label, std::vector<Obj>& objs,
                                    const Ground& g)
{
    const size_t n = objs.size();
    std::vector<float> lo(n, 1e9f), x0(n, 1e9f), x1(n, -1e9f), y0(n, 1e9f), y1(n, -1e9f);
    for (size_t i = 0; i < label.size() && i < pts.size(); i++) {
        const int k = label[i];
        if (k < 0 || k >= (int)n) continue;
        lo[k] = std::min(lo[k], g.above(pts[i]));
        if (g.ok && g.above(pts[i]) >= SIZE_W_BAND) continue;         // spread arms do not count for the width
        x0[k] = std::min(x0[k], pts[i].x); x1[k] = std::max(x1[k], pts[i].x);
        y0[k] = std::min(y0[k], pts[i].y); y1[k] = std::max(y1[k], pts[i].y);
    }
    std::vector<int> remap(n, -1);
    std::vector<Obj> kept;
    for (size_t k = 0; k < n; k++) {
        const Obj& o = objs[k];
        const float w = std::max(x1[k] - x0[k], y1[k] - y0[k]);
        if (o.n >= SIZE_MIN_PTS && !std::isnan(o.height) && o.height >= SIZE_TOP_MIN && o.height <= SIZE_TOP_MAX &&
            lo[k] <= SIZE_LOW_MAX && w >= SIZE_W_MIN && w <= SIZE_W_MAX) {
            remap[k] = (int)kept.size();
            kept.push_back(o);
        }
    }
    for (size_t i = 0; i < label.size(); i++)
        if (label[i] >= 0 && label[i] < (int)n) label[i] = remap[label[i]];
    objs.swap(kept);
}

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

// The flat mount only uses the window ahead (fov): the samples outside it are dropped BEFORE thinning, so the
// THIN_TARGET samples all land in the window (180 deg at 12 Hz: ~750 -> ~375, one every 0.48 deg instead of 1.1).
static bool  g_win_on = false;               // set by main (flat mount)
static float g_win_fwd_deg = 0, g_win_half_deg = 180;

// One G6 turn -> at most THIN_TARGET samples (of the window, see g_win_on). Each group of k samples in a row becomes
// the sample with the median distance among those with an echo (its own angle, so it is a real measurement, never a
// mix of two surfaces); a group with no echo at all becomes its middle sample (range 0). The time order stays.
// start_angle: the angle of the turn's FIRST raw sample (its time is the start of the turn; continuous mode times
// every sample from its angle). false = a broken turn (too few or too many samples for g_lidar_hz).
static bool thin_turn(const std::vector<LaserPoint>& raw, std::vector<LaserPoint>& out, float* start_angle = nullptr)
{
    const int n = (int)raw.size();
    const float expect = LIDAR_SAMPLE_K * 1000.0f / g_lidar_hz;
    if (n < RAW_LO * expect || n > RAW_HI * expect) return false;
    if (start_angle) *start_angle = raw[0].angle;
    std::vector<int> keep;                                  // the samples in the window, in time order
    keep.reserve(n);
    for (int i = 0; i < n; i++) {
        float az = raw[i].angle * 180.0f / (float)M_PI - g_win_fwd_deg;
        while (az > 180.0f) az -= 360.0f;
        while (az <= -180.0f) az += 360.0f;
        if (!g_win_on || std::fabs(az) <= g_win_half_deg) keep.push_back(i);
    }
    const int m = (int)keep.size();
    const int k = std::max(1, (m + THIN_TARGET - 1) / THIN_TARGET);
    out.clear();
    out.reserve(m / k + 1);
    std::vector<const LaserPoint*> echo;
    for (int g = 0; g < m;) {
        int e = std::min(m, g + k);
        for (int j = g + 1; j < e; j++)                     // never join the two ends of a window that wraps
            if (keep[j] != keep[j - 1] + 1) { e = j; break; }
        echo.clear();
        for (int j = g; j < e; j++)
            if (raw[keep[j]].range > 0) echo.push_back(&raw[keep[j]]);
        if (echo.empty()) {
            out.push_back(raw[keep[(g + e) / 2]]);
        } else {
            std::nth_element(echo.begin(), echo.begin() + echo.size() / 2, echo.end(),
                             [](const LaserPoint* a, const LaserPoint* b) { return a->range < b->range; });
            out.push_back(*echo[echo.size() / 2]);
        }
        g = e;
    }
    return true;
}

// keep_thin (key 4, thin=1, default on): a sample more than EDGE_JUMP_M IN FRONT of both neighbours is a thin
// object (a leg, a chair leg, a pole: at 3-4 m only one sample of a turn wide), not a spike: it is kept, and the 3D
// outlier filter decides (a real leg has points in the lines above and below, a lone noise sample has none)
static bool is_noise(const std::vector<LaserPoint>& v, size_t i, bool keep_thin = false)
{
    if (i == 0 || i + 1 >= v.size()) return false;
    const LaserPoint &p = v[i - 1], &c = v[i], &n = v[i + 1];
    if (p.range < MIN_R || n.range < MIN_R || p.range > MAX_R || n.range > MAX_R) return false;
    if ((n.angle - p.angle) * 180.0f / (float)M_PI > EDGE_GAP_DEG) return false;
    const float lo = std::min(p.range, n.range), hi = std::max(p.range, n.range);
    if (hi - lo > EDGE_JUMP_M)                                    // an edge: c must sit on one of the two sides
        return c.range > lo + 0.05f && c.range < hi - 0.05f;
    const float mid = 0.5f * (p.range + n.range), off = std::fabs(c.range - mid);
    if (keep_thin && c.range < lo - EDGE_JUMP_M) return false;            // a thin object in front: keep
    return hi - lo < 0.08f * hi && off > std::max(0.05f, 0.10f * c.range);   // smooth surface, lone spike
}

// Precise mode: several turns taken at the same pan angle -> one turn, sorted by angle.
// The valid samples are grouped by lidar angle in AVG_BIN_DEG bins; each bin becomes one sample with the
// MEDIAN distance (a reflection or an edge sample in one turn does not pull it, unlike a mean) at the mean
// angle. A bin needs samples from at least half of the turns, so something seen only once is dropped.
// One turn in: returned sorted, unchanged.
static std::vector<LaserPoint> merge_turns(const std::vector<std::vector<LaserPoint>>& turns)
{
    std::vector<LaserPoint> out;
    if (turns.size() == 1) {
        out = turns[0];
        std::sort(out.begin(), out.end(), [](const LaserPoint& a, const LaserPoint& b) { return a.angle < b.angle; });
        return out;
    }
    std::map<int, std::vector<LaserPoint>> bins;                       // ordered by angle
    for (const auto& t : turns)
        for (const LaserPoint& p : t) {
            if (p.range < MIN_R || p.range > MAX_R) continue;          // no echo
            bins[(int)std::floor(p.angle * 180.0f / (float)M_PI / AVG_BIN_DEG)].push_back(p);
        }
    const size_t need = (turns.size() + 1) / 2;
    for (auto& kv : bins) {
        std::vector<LaserPoint>& v = kv.second;
        if (v.size() < need) continue;
        std::sort(v.begin(), v.end(), [](const LaserPoint& a, const LaserPoint& b) { return a.range < b.range; });
        const size_t m = v.size() / 2;
        const float range = v.size() % 2 ? v[m].range : 0.5f * (v[m - 1].range + v[m].range);
        float angle = 0;
        for (const LaserPoint& p : v) angle += p.angle;
        LaserPoint q{};
        q.angle = angle / v.size();
        q.range = range;
        out.push_back(q);
    }
    return out;
}

int main(int argc, char** argv)
{
    const char* out = "room.ply";
    bool save_on = false;                       // the map is saved (at the end / key s) only if a .ply name is given
    std::string mode;
    float step = DEFAULT_STEP;
    int skip_turns = DEFAULT_SKIP;
    float pan_w = DEFAULT_PAN_W, tilt_h = DEFAULT_TILT_H;
    int front = DEFAULT_FRONT;
    int avg = DEFAULT_AVG;
    bool cont_opt = DEFAULT_CONT;
    bool interleave = true;
    bool ground_on = GROUND_DETECT;
    int record = -1;                            // record mode: -1 off, 1 = human, 0 = other
    std::string ai_path = person_protocol::BOARD_PATH;   // person detection: person_server's socket ("" = off)
    bool flat = false;                          // mount=flat: lidar flat, the servo tilts (see the top)
    float nod_lo = FLAT_NOD_LO, nod_hi = FLAT_NOD_HI, fov = FLAT_FOV_DEG;
    float fwd_deg = FLAT_FWD_DEG, level_deg = FLAT_LEVEL_DEG;
    int tdir = FLAT_TDIR;
    bool fmirror = FLAT_MIRROR;
    bool top = false, nod_given = false;          // mode=top; nod= given on the command line
    float top_h = TOP_DEFAULT_H, top_near = TOP_NEAR_M, top_far = TOP_FAR_M;
    bool hold = true;                           // flat mount: keep the servo holding at the end (hold=0: let go)
    bool dump = false;                          // dump=1: after every sweep save the map and the objects (tests)
    int bg_sweeps = 0;                          // background learning at the start: sweeps (0 = off; key b: any time)
    int opt_line = 3;                           // smoothing filters at the start (keys 1 2 3 [ ] change them live);
                                                // filter 1 (line=3) is on by default: the best one in the 2026-10-16 test
    bool opt_cross = false, opt_tavg = false;
    bool opt_thin = true;                       // key 4: keep thin objects (legs) that the spike rule would delete
    bool opt_pl = true;                         // key p: the filters in the PL (lidar_filter IP), if it is loaded
    bool opt_size = true;                       // key 5: only person / chair sized objects on the floor
    bool opt_verbose = false;                   // key v: the status line for every lidar turn in the terminal
    float opt_lat = 0.0f;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "drm" || a == "window") mode = a;
        else if (a == "mount=flat") flat = true;
        else if (a == "mode=top") { top = true; flat = true; }
        else if (a.rfind("h=", 0) == 0) top_h = std::atof(a.c_str() + 2);
        else if (a.rfind("near=", 0) == 0) top_near = std::atof(a.c_str() + 5);
        else if (a.rfind("far=", 0) == 0) top_far = std::atof(a.c_str() + 4);
        else if (a.rfind("hold=", 0) == 0) hold = std::atoi(a.c_str() + 5) != 0;
        else if (a.rfind("dump=", 0) == 0) dump = std::atoi(a.c_str() + 5) != 0;
        else if (a.rfind("bg=", 0) == 0) bg_sweeps = std::max(0, std::atoi(a.c_str() + 3));
        else if (a == "mount=side") flat = false;
        else if (a.rfind("line=", 0) == 0) { opt_line = std::atoi(a.c_str() + 5); if (opt_line != 3 && opt_line != 5) opt_line = 0; }
        else if (a.rfind("cross=", 0) == 0) opt_cross = std::atoi(a.c_str() + 6) != 0;
        else if (a.rfind("tavg=", 0) == 0) opt_tavg = std::atoi(a.c_str() + 5) != 0;
        else if (a.rfind("thin=", 0) == 0) opt_thin = std::atoi(a.c_str() + 5) != 0;
        else if (a.rfind("pl=", 0) == 0) opt_pl = std::atoi(a.c_str() + 3) != 0;
        else if (a.rfind("size=", 0) == 0) opt_size = std::atoi(a.c_str() + 5) != 0;
        else if (a.rfind("verbose=", 0) == 0) opt_verbose = std::atoi(a.c_str() + 8) != 0;
        else if (a.rfind("lat=", 0) == 0) opt_lat = std::atof(a.c_str() + 4);
        else if (a.rfind("hz=", 0) == 0) g_lidar_hz = std::atof(a.c_str() + 3);
        else if (a.rfind("nod=", 0) == 0) {
            if (std::sscanf(a.c_str() + 4, "%f:%f", &nod_lo, &nod_hi) != 2) { std::printf("nod= wants lo:hi, e.g. nod=-30:30\n"); return 1; }
            nod_given = true;
        }
        else if (a.rfind("fov=", 0) == 0) fov = std::atof(a.c_str() + 4);
        else if (a.rfind("fwd=", 0) == 0) fwd_deg = std::atof(a.c_str() + 4);
        else if (a.rfind("level=", 0) == 0) level_deg = std::atof(a.c_str() + 6);
        else if (a.rfind("tdir=", 0) == 0) tdir = std::atoi(a.c_str() + 5) < 0 ? -1 : +1;
        else if (a.rfind("mirror=", 0) == 0) fmirror = std::atoi(a.c_str() + 7) != 0;
        else if (a.rfind("step=", 0) == 0) step = std::atof(a.c_str() + 5);
        else if (a.rfind("skip=", 0) == 0) skip_turns = std::atoi(a.c_str() + 5);
        else if (a.rfind("inter=", 0) == 0) interleave = std::atoi(a.c_str() + 6) != 0;
        else if (a.rfind("pan=", 0) == 0) pan_w = std::atof(a.c_str() + 4);
        else if (a.rfind("tilt=", 0) == 0) tilt_h = std::atof(a.c_str() + 5);
        else if (a.rfind("front=", 0) == 0) front = std::atoi(a.c_str() + 6) < 0 ? -1 : +1;
        else if (a.rfind("avg=", 0) == 0) avg = std::atoi(a.c_str() + 4);
        else if (a.rfind("cont=", 0) == 0) cont_opt = std::atoi(a.c_str() + 5) != 0;
        else if (a.rfind("ground=", 0) == 0) ground_on = std::atoi(a.c_str() + 7) != 0;
        else if (a == "record=human") record = 1;
        else if (a == "record=other") record = 0;
        else if (a.rfind("ai=", 0) == 0) ai_path = a.substr(3) == "0" ? "" : a.substr(3);
        else if (a.size() > 4 && a.compare(a.size() - 4, 4, ".ply") == 0) out = argv[i], save_on = true;
        else { std::printf("unknown option '%s' (use: file.ply drm|window step=N skip=N pan=N tilt=N front=+1|-1 inter=0|1 cont=0|1 avg=N ground=0|1 record=human|other ai=0|path\n"
                           "  flat mount: mount=flat nod=LO:HI fov=N fwd=DEG level=DEG tdir=+1|-1 mirror=0|1\n"
                           "  high up, looking down: mode=top h=METRES (+ the flat mount options)\n"
                           "  filters: line=0|3|5 cross=0|1 tavg=0|1 thin=0|1 size=0|1 lat=MS verbose=0|1)\n"
                           "  lidar: hz=5..12 (turns per second, default 7)\n",
                           argv[i]); return 1; }
    }
    if (!(g_lidar_hz >= MIN_HZ && g_lidar_hz <= MAX_HZ)) { std::printf("hz must be %.0f .. %.0f\n", MIN_HZ, MAX_HZ); return 1; }
    if (top) {
        if (!(top_h >= 0.0f && top_h <= 8.0f)) { std::printf("h must be 0 .. 8 metres\n"); return 1; }
        if (!(top_near >= 0.3f && top_far > top_near && top_far <= 8.0f)) { std::printf("need 0.3 <= near < far <= 8 m\n"); return 1; }
        if (!nod_given) {                       // every person near .. far away seen from the feet to the head
            const float k = 180.0f / (float)M_PI;
            nod_lo = -std::min(TOP_MAX_DOWN, std::atan(top_h / top_near) * k);   // feet of the nearest one
            // the head: above the lidar (h < TOP_HEAD_M) the nearest person needs the steepest look UP; below
            // it the furthest one needs the least steep look down
            nod_hi = std::min(TOP_MAX_UP, std::atan((TOP_HEAD_M - top_h) / (top_h < TOP_HEAD_M ? top_near : top_far)) * k);
        }
        g_obj_max_m = TOP_OBJ_MAX_M;
        g_obj_max_ext = TOP_OBJ_MAX_EXT;
        g_only_people = true;
        g_map_range_m = TOP_MAP_RANGE_M;
        std::printf("TOP MODE: lidar %.2f m above the floor, people %.1f .. %.1f m away: tilt %+.0f .. %+.0f deg%s\n",
                    top_h, top_near, top_far, nod_lo, nod_hi, nod_given ? " (nod= given)" : "");
    }
    if (flat) {
        g_link_zscale = FLAT_LINK_ZSCALE;
        if (nod_lo > nod_hi) std::swap(nod_lo, nod_hi);
        if (!(nod_hi - nod_lo >= 1.0f)) { std::printf("nod: the range must be at least 1 degree\n"); return 1; }
        if (!(fov >= 20.0f && fov <= 300.0f)) { std::printf("fov must be 20 .. 300 degrees\n"); return 1; }
        front = +1;                             // the window is ahead (x > 0) by definition
    }
    if (record >= 0 && !ground_on) { std::printf("record= needs the ground (the pictures are heights above it): drop ground=0\n"); return 1; }
    // record mode: the file next to the .ply (room.ply -> room.rec.txt), added to, never overwritten
    std::string rec_path = out;
    if (rec_path.size() > 4) rec_path = rec_path.substr(0, rec_path.size() - 4);
    rec_path += ".rec.txt";
    FILE* rec_file = nullptr;
    if (record >= 0) {
        rec_file = std::fopen(rec_path.c_str(), "a");
        if (!rec_file) { std::printf("cannot open %s\n", rec_path.c_str()); return 1; }
        std::printf("RECORD MODE: %s -> %s\n", record ? "human (one person, nearer than everything else)"
                                                      : "other (nobody in the window)", rec_path.c_str());
    }
    if (avg < 1 || avg > 15) { std::printf("avg must be 1 .. 15 turns\n"); return 1; }
    const bool cont = cont_opt && avg == 1;     // precise mode needs the servo standing still
    if (cont_opt && avg > 1) std::printf("avg=%d: stepped scanning (the servo stops at every angle)\n", avg);
    if (!(pan_w >= 0.0f && pan_w <= 180.0f)) { std::printf("pan must be 0 .. 180 degrees\n"); return 1; }
    if (!(tilt_h >= 1.0f && tilt_h <= 180.0f)) { std::printf("tilt must be 1 .. 180 degrees\n"); return 1; }
    // the servo's range. Side mount: pan -pan_w/2 .. +pan_w/2. Flat mount: the tilt range nod_lo .. nod_hi
    // turned into servo angles (level_deg = level, tdir = which way is up).
    float pan_lo = -pan_w / 2, pan_hi = pan_w / 2;
    if (flat) {
        pan_lo = level_deg + tdir * (tdir > 0 ? nod_lo : nod_hi);
        pan_hi = level_deg + tdir * (tdir > 0 ? nod_hi : nod_lo);
        if (pan_lo < -90.0f || pan_hi > 90.0f) { std::printf("nod + level: the servo can only go -90 .. +90 deg\n"); return 1; }
    }
    const float home_deg = flat ? level_deg : 0.0f;   // where the servo goes at the end
    const char* axis_name = flat ? "tilt" : "pan";    // for the status lines
    g_pan_half_deg = flat ? fov / 2 : pan_w / 2;      // the small map draws the window's edges
    g_win_on = flat;                                  // flat: thin only the window (+ 2 deg for the edge filter)
    g_win_fwd_deg = fwd_deg;
    g_win_half_deg = fov / 2 + 2.0f;
    if (!(step >= 0.1f && step <= 90.0f)) { std::printf("step must be 0.1 .. 90 degrees\n"); return 1; }
    if (skip_turns < 0 || skip_turns > 5) { std::printf("skip must be 0 .. 5\n"); return 1; }
    cv::ocl::setUseOpenCL(false);               // XRT's OpenCL library crashes when OpenCV probes it
    std::signal(SIGINT, on_sigint);

    Screen screen;
    if (!screen.open(mode == "drm" ? Screen::DRM : mode == "window" ? Screen::WINDOW : Screen::NONE)) return 1;

    // ---------------- lidar: the G6 (see LIDAR_BAUD) ----------------
    CYdLidar laser;
    std::string port = LIDAR_PORT;
    laser.setlidaropt(LidarPropSerialPort, port.c_str(), port.size());
    int baud = LIDAR_BAUD;
    laser.setlidaropt(LidarPropSerialBaudrate, &baud, sizeof(int));
    int type = TYPE_TRIANGLE;
    laser.setlidaropt(LidarPropLidarType, &type, sizeof(int));
    int dev = YDLIDAR_TYPE_SERIAL;
    laser.setlidaropt(LidarPropDeviceType, &dev, sizeof(int));
    int sample_rate = LIDAR_SAMPLE_K;
    laser.setlidaropt(LidarPropSampleRate, &sample_rate, sizeof(int));
    bool one_way = false;                             // the G6 answers (health, model, sample rate)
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
    float freq = g_lidar_hz;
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
    if (flat)
        std::printf("FLAT MOUNT: window %.0f deg wide x %.0f deg tall (tilt %+.0f .. %+.0f = servo %+.1f .. %+.1f), "
                    "fwd=%.1f level=%.1f tdir=%+d mirror=%d, arm %.3f %.3f %.3f m%s\n",
                    fov, nod_hi - nod_lo, nod_lo, nod_hi, pan_lo, pan_hi, fwd_deg, level_deg, tdir, (int)fmirror,
                    FLAT_ARM_X, FLAT_ARM_Y, FLAT_ARM_Z,
                    avg > 1 ? cv::format(", PRECISE: median of %d turns per angle", avg).c_str() : "");
    else
    std::printf("window %.0f deg wide (pan %+.0f .. %+.0f) x %.0f deg tall, front=%+d, up=%.2f, offset=%.3f m%s\n",
                pan_w, pan_lo, pan_hi, tilt_h, front, UP_DEG, OFFSET_M,
                avg > 1 ? cv::format(", PRECISE: median of %d turns per angle", avg).c_str() : "");
    // view from behind and a bit above the scanner, looking ahead at a point 1.5 m in front (a/d i/k +/- move it)
    screen.cam.yaw = -front * (float)M_PI / 2 + 0.35f;
    screen.cam.pitch = 0.2f;
    screen.cam.zoom = flat ? 2.2f : tilt_h > 90.0f ? 2.2f : 3.5f;   // a tall / wide window needs more room
    screen.cam.tx = front * 1.5f;
    screen.cam.spin = false;
    if (top) {                                  // high up: look at the floor area 2.5 m ahead, a bit more from above
        screen.cam.tx = 2.5f;
        screen.cam.tz = -top_h + 1.0f;
        screen.cam.pitch = 0.45f;
        screen.cam.zoom = 1.4f;
    }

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
    // where the time of one slice goes (averaged over the current sweep): servo move, waiting for lidar turns,
    // calculation + drawing. Shown in the terminal and on the monitor, to see what to speed up.
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    double sum_move = 0, sum_lidar = 0, sum_calc = 0, lidar_hz = 0;
    int n_timed = 0;
    bool probed = false;                        // the turn-order check below is printed once

    // ---- continuous scanning (cont): the servo never stops, every lidar turn is one slice
    bool sweeping = false;                      // a servo_sweep_to is running
    double period_s = 1.0 / g_lidar_hz;         // one lidar turn in seconds (G6: from scan.config.scan_time)
    clk::time_point tick{};                     // when the last turn was complete (turns complete at regular ticks)
    bool have_tick = false;
    long lost = 0;                              // turns the program was too busy to take (this sweep)
    std::deque<std::pair<clk::time_point, float>> readings;   // (time, servo angle): one reading per turn
    // the servo angle at time t: a straight line through the two readings around t (or the last two)
    auto pan_at = [&](clk::time_point t) -> float {
        if (readings.empty()) return goal;
        if (readings.size() == 1) return readings[0].second;
        size_t j = 1;
        while (j + 1 < readings.size() && readings[j].first < t) j++;
        const auto& a = readings[j - 1];
        const auto& b = readings[j];
        const double span = std::chrono::duration<double>(b.first - a.first).count();
        if (span <= 0) return b.second;
        const double u = std::chrono::duration<double>(t - a.first).count() / span;
        return (float)(a.second + (b.second - a.second) * u);
    };
    // record mode: the main thread asks the worker to save the objects after a full sweep (the sweep number)
    std::atomic<int> rec_pending{-1};
    std::atomic<int> rec_saved{0}, rec_people{0};       // objects saved so far (this run), of them "person"
    std::atomic<float> rec_near{NAN};                   // record=human: distance of the nearest object (m)
    // one sweep is done: turn around, print where the time went
    std::atomic<int> sweeps_done{0};            // the same as sweeps, for the worker thread
    auto finish_sweep = [&]() {
        dir = -dir;
        sweeps++;
        sweeps_done = sweeps;
        if (rec_file && sweeps >= 2) rec_pending = sweeps;   // the first sweep may have started in the middle
        const auto now = std::chrono::steady_clock::now();
        last_sweep_s = std::chrono::duration<double>(now - t_sweep).count();
        t_sweep = now;
        std::printf("\nsweep done in %.1f s, %d slices%s: per slice %.0f ms = servo move %.0f + waiting for the lidar %.0f + "
                    "building the slice %.0f   (lidar %.1f Hz = %.0f ms per turn)\n",
                    last_sweep_s, n_timed, cont ? cv::format(", %ld turns missed", lost).c_str() : "",
                    (sum_move + sum_lidar + sum_calc) / std::max(1, n_timed), sum_move / std::max(1, n_timed),
                    sum_lidar / std::max(1, n_timed), sum_calc / std::max(1, n_timed), lidar_hz,
                    lidar_hz > 0 ? 1000.0 / lidar_hz : 0.0);
        sum_move = sum_lidar = sum_calc = 0;
        n_timed = 0;
        lost = 0;
    };

    // save the map with the object colours (background dimmed by distance). Worker thread only (or after it ended).
    auto save_coloured_to = [&](const char* path) {
        std::vector<cv::Vec3b> rgb(cloud.size());
        for (size_t i = 0; i < cloud.size(); i++) rgb[i] = object_colour(cloud, i, screen.labels, screen.objs);
        save_ply(path, cloud, &rgb, &screen.tris);
    };
    auto save_coloured = [&]() { if (save_on) save_coloured_to(out); };

    // dump=1 (tests): after every finished sweep the map as <name>_sNN.ply and its objects in <name>.log.txt
    std::string dump_base = out;
    if (dump_base.size() > 4) dump_base = dump_base.substr(0, dump_base.size() - 4);
    FILE* dump_log = nullptr;
    if (dump) {
        dump_log = std::fopen((dump_base + ".log.txt").c_str(), "a");
        if (!dump_log) { std::printf("cannot open %s.log.txt\n", dump_base.c_str()); return 1; }
        std::fprintf(dump_log, "# run %ld: one block per sweep. obj: track colour dist(m) bearing(deg) cx cy cz height(m) "
                               "width_x width_y (m) points p hits/%d\n", (long)std::time(nullptr), PERSON_WINDOW);
        std::printf("DUMP: every sweep -> %s_sNN.ply + %s.log.txt\n", dump_base.c_str(), dump_base.c_str());
    }
    int dumped = 0;                             // the last sweep that was dumped (worker thread)
    auto dump_sweep = [&](int sw) {
        const std::string path = cv::format("%s_s%02d.ply", dump_base.c_str(), sw);
        save_coloured_to(path.c_str());
        const size_t n = screen.objs.size();
        std::vector<float> x0(n, 1e9f), x1(n, -1e9f), y0(n, 1e9f), y1(n, -1e9f);
        for (size_t i = 0; i < screen.labels.size() && i < cloud.size(); i++) {
            const int k = screen.labels[i];
            if (k < 0 || k >= (int)n) continue;
            x0[k] = std::min(x0[k], cloud[i].x); x1[k] = std::max(x1[k], cloud[i].x);
            y0[k] = std::min(y0[k], cloud[i].y); y1[k] = std::max(y1[k], cloud[i].y);
        }
        std::fprintf(dump_log, "sweep %d time %ld points %zu objects %zu ground %s human %d file %s\n", sw,
                     (long)std::time(nullptr), cloud.size(), n,
                     screen.ground.ok ? cv::format("%.3f", -screen.ground.c).c_str() : "-", (int)screen.human, path.c_str());
        for (size_t k = 0; k < n; k++) {
            const Obj& o = screen.objs[k];
            std::fprintf(dump_log, "obj %d %d %.2f %+.0f %.2f %.2f %.2f %.2f %.2f %.2f %d %.3f %d\n", o.track, o.colour,
                         o.dist, o.bearing, o.cx, o.cy, o.cz, std::isnan(o.height) ? -1.0f : o.height,
                         x1[k] - x0[k], y1[k] - y0[k], o.n, std::isnan(o.person) ? -1.0f : o.person, o.person_hits);
        }
        std::fflush(dump_log);
    };

    // ---- the two threads. MAIN: lidar turns, servo, building slices, keys that control the scan.
    // WORKER: the heavy part for the whole map (update_map), drawing, reading keys. They share only what is below,
    // always under the lock "mtx": the main thread puts new slices in; the worker takes a copy and works on that.
    std::mutex mtx;
    bool map_changed = false;                   // a new slice since the worker's last copy
    float shared_gap = step;                    // the gap between two slices (for objects and mesh)
    Hud hud;                                    // the monitor's status bar
    hud.axis = flat ? "TILT" : "PAN";
    hud.lo = flat ? nod_lo : pan_lo;            // the window's ends as the user sees them (flat: tilt, + = up)
    hud.hi = flat ? nod_hi : pan_hi;
    auto shown_deg = [&](float servo_deg) { return flat ? (servo_deg - level_deg) * tdir : servo_deg; };
    std::string line2;                          // record mode: the REC line on the monitor
    size_t res_points = 0, res_tris = 0, res_objs = 0;   // results, for the terminal line
    std::string res_ground = "-";
    int res_people = 0;                         // objects with p > PERSON_THRESHOLD in the latest update
    bool res_human = false;                     // HUMAN DETECTED in the latest update
    std::atomic<int> pending_key{-1};           // a scan key (q s z x) read by the worker, for the main thread
    // smoothing filters: keys 1 2 3 [ ] in the worker, used by both threads (single values: atomics, no lock)
    std::atomic<int> f_line{opt_line};
    std::atomic<bool> f_cross{opt_cross}, f_tavg{opt_tavg}, f_thin{opt_thin}, f_size{opt_size}, f_verbose{opt_verbose};
    std::atomic<float> f_lat{opt_lat};
    PlFilter pl;                                // the lidar_filter IP (opened once; pl.ok = usable)
    if (opt_pl) pl.open();
    std::atomic<bool> f_pl{opt_pl && pl.ok};    // key p: PL / CPU filters
    bool pl_clear = true;                       // main thread: clear the IP's grid before the next turn
    std::vector<float> pl_in, pl_out;           // main thread: one turn in / out
    auto filter_text = [&]() {
        return cv::format("filters: 1 line %s 2 cross %s 3 time %s 4 thin %s 5 size %s  , . %+.0f ms",
                          f_line > 0 ? cv::format("%d", f_line.load()).c_str() : "off", f_cross ? "ON" : "off",
                          f_tavg ? "ON" : "off", f_thin ? "ON" : "off", f_size ? "ON" : "off", f_lat.load());
    };
    std::atomic<bool> worker_stop{false}, save_request{false};

    // the heavy part: map -> noise filter, ground, objects, mesh (fills cloud, screen.*); returns where the newest
    // slice starts in cloud
    // background (bg=N): cells of the empty room; worker thread only
    std::unordered_set<int64_t> bg_cells;
    bool bg_ready = false;
    int bg_target = bg_sweeps > 0 ? bg_sweeps + 1 : 0;   // learn when this many sweeps are done (the 1st is partial)
    auto bg_key = [](const P3& p, int dx, int dy, int dz) {
        const int x = (int)std::floor(p.x / BG_CELL) + dx, y = (int)std::floor(p.y / BG_CELL) + dy,
                  z = (int)std::floor(p.z / BG_CELL) + dz;
        return ((int64_t)(x + 100000) << 40) | ((int64_t)(y + 100000) << 20) | (int64_t)(z + 100000);
    };
    std::vector<Obj> all_objs;                  // the objects of the last update before the size filter (worker only)
    std::vector<char> last_mask;                // ground (1) / background (2) per point of the latest cloud
    auto update_map = [&](const std::vector<Slice>& snap_in, float gap) -> size_t {
        std::vector<Slice> smoothed;                                   // FILTER 2 works on its own copy
        const bool cpu_cross = f_cross && !(f_pl && pl.ok);           // in PL mode the IP does it per turn
        if (cpu_cross) { smoothed = snap_in; cross_median(smoothed, gap); }
        const std::vector<Slice>& snap = cpu_cross ? smoothed : snap_in;
        std::vector<P3> raw;
        std::vector<size_t> start;                                     // where each slice begins in raw
        for (const Slice& o : snap) { start.push_back(raw.size()); raw.insert(raw.end(), o.pts.begin(), o.pts.end()); }
        size_t newest = snap.empty() ? 0 : raw.size() - snap.back().pts.size();
        std::vector<int> raw_to_out;
        if (OUTLIER_FILTER) {
            cloud = remove_outliers(raw, newest, outliers, raw_to_out);
        } else {
            cloud = raw;
            raw_to_out.resize(raw.size());
            for (size_t i = 0; i < raw.size(); i++) raw_to_out[i] = (int)i;
        }
        const std::vector<Obj> prev = all_objs;                        // identities: from before the size filter
        std::vector<char> is_ground;
        if (ground_on) screen.ground = find_ground(cloud, screen.ground, is_ground);
        if (bg_ready) {                                                // the empty room takes no part either
            if (is_ground.size() != cloud.size()) is_ground.assign(cloud.size(), 0);
            for (size_t i = 0; i < cloud.size(); i++) {
                if (is_ground[i]) continue;
                bool hit = false;
                for (int dx = -1; dx <= 1 && !hit; dx++)
                    for (int dy = -1; dy <= 1 && !hit; dy++)
                        for (int dz = -1; dz <= 1 && !hit; dz++) hit = bg_cells.count(bg_key(cloud[i], dx, dy, dz)) > 0;
                if (hit) is_ground[i] = 2;
            }
        }
        last_mask = is_ground;
        screen.labels = find_objects(cloud, prev, screen.objs, front, gap, is_ground, screen.ground);
        all_objs = screen.objs;   // a person the size filter drops for one update (lower rings not swept yet) keeps its identity
        if (f_size && screen.ground.ok) keep_person_chair_sized(cloud, screen.labels, screen.objs, screen.ground);
        screen.tris = build_mesh(snap, start, raw_to_out, cloud, gap);
        return newest;
    };

    // record mode, worker thread only: the nearest object that could be a person (record=human: the person):
    // top 0.5 .. 2.3 m above the ground and at most 1.5 m across, so a piece of wall or a long table nearby is
    // not taken instead ...
    auto nearest_obj = [&]() -> int {
        const size_t n = screen.objs.size();
        std::vector<float> lo_x(n, 1e9f), hi_x(n, -1e9f), lo_y(n, 1e9f), hi_y(n, -1e9f);
        for (size_t i = 0; i < screen.labels.size() && i < cloud.size(); i++) {
            const int k = screen.labels[i];
            if (k < 0 || k >= (int)n) continue;
            lo_x[k] = std::min(lo_x[k], cloud[i].x); hi_x[k] = std::max(hi_x[k], cloud[i].x);
            lo_y[k] = std::min(lo_y[k], cloud[i].y); hi_y[k] = std::max(hi_y[k], cloud[i].y);
        }
        int k = -1;
        for (size_t q = 0; q < n; q++) {
            const Obj& o = screen.objs[q];
            if (std::isnan(o.height) || o.height < 0.5f || o.height > 2.3f) continue;
            if (std::hypot(hi_x[q] - lo_x[q], hi_y[q] - lo_y[q]) > 1.5f) continue;
            if (k < 0 || o.dist < screen.objs[k].dist) k = (int)q;
        }
        return k;
    };
    // ... and saving every object of the current map. One block per object:
    //   S <sample> <label> <sweep> <unix time> <dist> <bearing> <height> <ground a> <ground b> <ground c> <n points>
    //   then n lines "x y z" (metres, lidar at the origin, x ahead, y left, z up: the same frame as the .ply)
    //   label: 1 = person, 0 = not a person, -1 = unknown (record=human: the other objects)
    long rec_sample = 0;                        // sample numbers go on from the ones already in the file
    if (rec_file) {
        if (FILE* f = std::fopen(rec_path.c_str(), "r")) {
            char buf[256];
            while (std::fgets(buf, sizeof(buf), f)) if (buf[0] == 'S' && buf[1] == ' ') rec_sample++;
            std::fclose(f);
        }
        if (rec_sample) std::printf("%s already holds %ld objects: adding to it\n", rec_path.c_str(), rec_sample);
    }
    // one object block (format above). xyz: its points x y z ...
    auto write_block = [&](const Obj& o, int label, int sweep, const std::vector<float>& xyz) {
        std::fprintf(rec_file, "S %ld %d %d %ld %.3f %.1f %.3f %.6f %.6f %.6f %zu\n", rec_sample++, label, sweep,
                     (long)std::time(nullptr), o.dist, o.bearing, std::isnan(o.height) ? -1.0f : o.height,
                     screen.ground.a, screen.ground.b, screen.ground.c, xyz.size() / 3);
        for (size_t i = 0; i + 2 < xyz.size(); i += 3) std::fprintf(rec_file, "%.4f %.4f %.4f\n", xyz[i], xyz[i + 1], xyz[i + 2]);
    };
    auto record_objects = [&](int sweep) {
        if (!screen.ground.ok) { std::printf("\n[rec] sweep %d: no ground found, nothing saved\n", sweep); return; }
        const int person = record == 1 ? nearest_obj() : -1;
        if (record == 1 && person < 0) { std::printf("\n[rec] sweep %d: no person-sized object, nothing saved\n", sweep); return; }
        std::vector<std::vector<float>> xyz(screen.objs.size());
        for (size_t i = 0; i < screen.labels.size() && i < cloud.size(); i++)
            if (screen.labels[i] >= 0) {
                auto& v = xyz[screen.labels[i]];
                v.push_back(cloud[i].x); v.push_back(cloud[i].y); v.push_back(cloud[i].z);
            }
        int people = 0;
        for (size_t k = 0; k < screen.objs.size(); k++) {
            const int label = record == 0 ? 0 : (int)k == person ? 1 : -1;
            write_block(screen.objs[k], label, sweep, xyz[k]);
            if (label == 1) people++;
        }
        std::fflush(rec_file);                                         // safe against Ctrl+C / a pulled plug
        rec_saved += (int)screen.objs.size();
        rec_people += people;
        std::printf("\n[rec] sweep %d: %zu objects saved%s (total %d, people %d) -> %s\n", sweep, screen.objs.size(),
                    person >= 0 ? cv::format(", person = object %d at %.2f m", person + 1, screen.objs[person].dist).c_str() : "",
                    rec_saved.load(), rec_people.load(), rec_path.c_str());
    };

    // person detection, worker thread only: the picture of every object -> person_server -> p per object.
    // An object's identity from update to update is Obj::track (find_objects keeps it; 2026-10-16: was the colour,
    // which repeats when there are more objects than colours): per identity, the last PERSON_WINDOW decisions are
    // kept as bits (1 = p > PERSON_THRESHOLD in that update).
    std::unique_ptr<PersonClient> ai;
    if (!ground_on) ai_path.clear();                    // the pictures are heights above the ground: none without it
    if (!ai_path.empty()) ai = std::make_unique<PersonClient>(ai_path);
    int voted_sweep = 0;                                // the last sweep whose objects went to the DPU
    bool ai_ok = false;                                 // that call worked
    std::unordered_map<int, float> p_by_track;          // p of each identity at that call
    std::unordered_map<int, uint32_t> hist_by_track;    // per object identity (Obj::track), not per colour: with more
                                                        // objects than colours two objects shared one history
    std::unordered_map<int, std::chrono::steady_clock::time_point> live_saved;   // record=other: last live save
    std::vector<float> ai_pics, ai_p;
    bool was_human = false;
    double ai_ms = 0;
    auto classify_objects = [&]() {
        if (!ai) return;
        const size_t n = screen.objs.size();
        std::vector<std::vector<float>> xyz(n);                        // the points of each object
        for (size_t i = 0; i < screen.labels.size() && i < cloud.size(); i++) {
            const int k = screen.labels[i];
            if (k < 0 || k >= (int)n) continue;
            xyz[k].push_back(cloud[i].x); xyz[k].push_back(cloud[i].y); xyz[k].push_back(cloud[i].z);
        }
        // the DPU sees the objects once per sweep: the first update after a sweep ended (the objects are then
        // seen whole). In between, every object keeps the p of its identity from that vote.
        const bool vote = sweeps_done > voted_sweep;
        bool ok = ai_ok;
        if (vote) {
            voted_sweep = sweeps_done;
            ai_pics.resize(n * frontview::SIZE);
            for (size_t k = 0; k < n; k++)
                frontview::make(xyz[k].data(), xyz[k].size() / 3, screen.ground.a, screen.ground.b, screen.ground.c,
                                ai_pics.data() + k * frontview::SIZE);
            const auto t0 = std::chrono::steady_clock::now();
            ok = ai_ok = screen.ground.ok && ai->classify(ai_pics, (int)n, ai_p);
            ai_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            p_by_track.clear();
            for (size_t k = 0; k < n; k++) p_by_track[screen.objs[k].track] = ok && k < ai_p.size() ? ai_p[k] : NAN;
        }
        std::unordered_map<int, uint32_t> next_hist;                // at a vote: identities not seen now are dropped
        const uint32_t mask = (1u << PERSON_WINDOW) - 1;
        int best = -1, live = 0;
        const auto now = std::chrono::steady_clock::now();
        for (size_t k = 0; k < n; k++) {
            Obj& o = screen.objs[k];
            const auto pt = p_by_track.find(o.track);
            o.person = pt != p_by_track.end() ? pt->second : NAN;
            const bool hit = !std::isnan(o.person) && o.person > PERSON_THRESHOLD;
            const auto old = hist_by_track.find(o.track);
            const uint32_t was = old != hist_by_track.end() ? old->second : 0u;
            const uint32_t h = vote ? ((was << 1) | (hit ? 1u : 0u)) & mask : was;
            next_hist[o.track] = h;
            o.person_hits = __builtin_popcount(h);
            if (o.is_person() && (best < 0 || o.person > screen.objs[best].person)) best = (int)k;
            // record=other: nobody is in the window, so every high score is a mistake worth learning from
            if (vote && rec_file && record == 0 && !std::isnan(o.person) && o.person > REC_LIVE_P &&
                (!live_saved.count(o.track) || std::chrono::duration<double>(now - live_saved[o.track]).count() >= REC_LIVE_GAP_S)) {
                write_block(o, 0, -1, xyz[k]);                         // sweep -1 = a live view, not a sweep end
                live_saved[o.track] = now;
                live++;
            }
        }
        if (live) {
            std::fflush(rec_file);
            rec_saved += live;
            std::printf("\n[rec] %d wrong view%s (p > %.1f) saved at once\n", live, live == 1 ? "" : "s", REC_LIVE_P);
        }
        if (vote) hist_by_track.swap(next_hist);
        screen.human = best >= 0;
        if (screen.human && !was_human)
            std::printf("\nHUMAN DETECTED: object %d at %.2f m, %+.0f deg, p %.2f\n", best + 1, screen.objs[best].dist,
                        screen.objs[best].bearing, screen.objs[best].person);
        if (!screen.human && was_human) std::printf("\nno human any more\n");
        was_human = screen.human;
        screen.ai_line = !ok ? (screen.ground.ok ? "AI: off (no person_server)" : "AI: waiting for the ground")
                             : cv::format("AI: CPU, %zu obj, %.0f ms", n, ai_ms);
    };
    if (!ai) screen.ai_line = "AI: off";

    std::thread worker([&]() {
        std::vector<Slice> snap;
        size_t newest = 0;
        while (!worker_stop) {
            bool changed;
            float gap;
            std::string l2;
            Hud h;
            {
                std::lock_guard<std::mutex> lock(mtx);
                changed = map_changed;
                map_changed = false;
                if (changed) snap = slices;
                gap = shared_gap;
                h = hud;
                l2 = line2;
            }
            if (changed && !snap.empty()) {
                newest = update_map(snap, gap);
                if (bg_sweeps > 0 && !bg_ready && sweeps_done >= bg_target) {   // the empty room: learn it now
                    bg_cells.clear();
                    for (size_t i = 0; i < cloud.size(); i++) {
                        if (i < last_mask.size() && last_mask[i]) continue;    // the ground itself
                        // just above the floor: left to the ground detection, else a person's feet would
                        // touch "background" cells (floor noise) and lose their lowest points
                        if (screen.ground.ok && screen.ground.above(cloud[i]) < BG_FLOOR_M) continue;
                        bg_cells.insert(bg_key(cloud[i], 0, 0, 0));
                    }
                    bg_ready = true;
                    std::printf("\nBACKGROUND learnt: %zu cells of %.0f cm from %zu points (key b: learn again)\n",
                                bg_cells.size(), BG_CELL * 100, cloud.size());
                    if (!ai) screen.ai_line = "AI: off";
                }
                if (bg_sweeps > 0 && !bg_ready) {                     // still learning: no person detection yet
                    for (Obj& o : screen.objs) { o.person = NAN; o.person_hits = 0; }
                    screen.human = false;
                    const int left = std::max(1, bg_target - sweeps_done.load());
                    screen.ai_line = cv::format("AI: learning room, %d sweep%s", left, left == 1 ? "" : "s");
                } else {
                    classify_objects();
                }
                if (dump_log && sweeps_done > dumped) { dumped = sweeps_done; dump_sweep(dumped); }
                if (rec_file) {
                    const int k = nearest_obj();
                    screen.mark = record == 1 ? k : -1;
                    rec_near = k >= 0 ? screen.objs[k].dist : NAN;
                    const int sw = rec_pending.exchange(-1);
                    if (sw >= 0) record_objects(sw);
                }
                const std::string g = !ground_on ? "off"
                    : !screen.ground.ok ? "not found"
                    // flat mount: also the floor's tilt ahead / sideways (deg): add the first to level= (calibration)
                    : flat ? cv::format("%d pts at %.2f m, floor tilt %+.1f / %+.1f deg", screen.ground.n, -screen.ground.c,
                                        tdir * std::atan(screen.ground.a) * 180.0 / M_PI, std::atan(screen.ground.b) * 180.0 / M_PI)
                    : cv::format("%d pts at %.2f m", screen.ground.n, -screen.ground.c);
                std::lock_guard<std::mutex> lock(mtx);
                res_points = cloud.size();
                res_tris = screen.tris.size();
                res_objs = screen.objs.size();
                res_ground = g;
                res_people = 0;
                for (const Obj& o : screen.objs) res_people += o.is_person();
                res_human = screen.human;
            }
            const int key = screen.show(cloud, newest, h, l2);          // draws (if there is a screen) + view keys
            if (key == 'q' || key == 's' || key == 'z' || key == 'x') pending_key = key;
            // , . work like [ ] (on a Turkish keyboard [ ] need AltGr)
            const int fk = key == ',' ? '[' : key == '.' ? ']' : key;
            if (fk == '1' || fk == '2' || fk == '3' || fk == '4' || fk == '5' || fk == '[' || fk == ']') {   // filters
                if (fk == '4') f_thin = !f_thin;
                if (fk == '5') f_size = !f_size;
                if (fk == '1') f_line = f_line == 0 ? 3 : f_line == 3 ? 5 : 0;
                if (fk == '2') f_cross = !f_cross;
                if (fk == '3') f_tavg = !f_tavg;
                if (fk == '[') f_lat = f_lat.load() - LAT_STEP_MS;
                if (fk == ']') f_lat = f_lat.load() + LAT_STEP_MS;
                std::printf("\n%s\n", filter_text().c_str());
            }
            if (key == 'p') {                                         // filters: PL (lidar_filter IP) / CPU
                if (!pl.ok) std::printf("\nPL filter not available: the CPU filters stay on\n");
                else { f_pl = !f_pl; std::printf("\nfilters now on the %s\n", f_pl ? "PL" : "CPU"); }
            }
            if (key == 'v') {                                         // terminal: the line per lidar turn on / off
                f_verbose = !f_verbose;
                std::printf("\nterminal status line per lidar turn: %s\n", f_verbose ? "ON (v: off)" : "off (v: on)");
            }
            if (key == 'b') {                                         // learn the empty room (again)
                if (bg_sweeps <= 0) bg_sweeps = TOP_BG_SWEEPS;
                bg_ready = false;
                bg_target = sweeps_done + 2;                           // a whole sweep after this one
                std::printf("\nlearning the background: keep the area empty for 2 sweeps\n");
            }
            if (save_request.exchange(false)) save_coloured();
            if (!changed) usleep(30000);                               // nothing new: about 30 frames per second
        }
    });

    // keys that control the scan (the view keys are handled inside screen.show)
    auto scan_key = [&](int key) {
        if (key == 'q') quit = true;
        if (key == 's') {
            stopped = !stopped;
            if (stopped) {                          // stop: the servo holds still, the map stays on screen
                t_stopped = std::chrono::steady_clock::now();
                if (cont) {                         // stop the sweep where it is
                    const float a = servo_angle();
                    servo_move_to(std::isnan(a) ? goal : a);
                    sweeping = false;
                    have_tick = false;
                    readings.clear();
                }
                std::printf("\nscanning STOPPED (s: start again, q: quit)\n");
                save_request = true;                // the worker saves its current map
            } else {                                // start again where it stopped; the pause is not sweep time
                t_sweep += std::chrono::steady_clock::now() - t_stopped;
                std::printf("scanning STARTED again\n");
            }
        }
        if (key == 'z' || key == 'x') {
            step_i = std::max(0, std::min(N_STEPS - 1, step_i + (key == 'x' ? 1 : -1)));
            step = STEPS[step_i];
            sweeping = false;                       // continuous: start again with the new speed
            pl_clear = true;                        // the PL filter's tilt grid has a new bin size
            std::printf("\nstep is now %g deg%s\n", step, interleave && step < INTER_MIN_STEP ? " (interleaving off below 1 deg)" : "");
        }
    };

    while (!g_stop && !quit) {
        // 0. stopped: only show the map and read keys, about 15 frames per second
        if (stopped) {
            {
                std::lock_guard<std::mutex> lock(mtx);
                hud.stopped = true;
                hud.angle = shown_deg(last_pan);
                hud.points = res_points;
                line2 = "";
            }
            scan_key(pending_key.exchange(-1));
            usleep(30000);
            continue;
        }

        // 1 + 2. the next lidar turn and the servo angle for it
        const auto t_move0 = clk::now();
        auto t_move1 = t_move0;
        std::vector<std::vector<LaserPoint>> turns;
        std::vector<float> sample_pan;              // continuous: the pan angle of each sample of turns[0] (deg)
        float turn_a0 = 0;                          // continuous: the angle (rad) of turns[0]'s first raw sample
        float pan_deg = goal;
        if (cont) {
            // CONTINUOUS: the servo turns slowly without stopping, "step" degrees per lidar turn
            if (!sweeping) {
                if (!servo_sweep_to(dir > 0 ? pan_hi : pan_lo, step / (float)period_s)) {
                    std::printf("\nservo sweep failed\n");
                    break;
                }
                sweeping = true;
            }
            while (!g_stop && ydlidar::os_isOk()) {
                const auto t_req = clk::now();
                if (!laser.doProcessSimple(scan)) continue;
                const auto t_got = clk::now();
                if (scan.scanFreq > 1.0f) period_s = 1.0 / scan.scanFreq;
                else if (scan.config.scan_time > 0.05f && scan.config.scan_time < 0.5f)
                    period_s = scan.config.scan_time;  // the G6: scanFreq stays 0, scan_time is ~0.150 s
                // When was this turn complete? Turns complete at regular ticks, one per period. If we had to wait
                // for it, it was complete just now; if it was ready at once (we were busy), at the last tick.
                const double since = have_tick ? std::chrono::duration<double>(t_got - tick).count() : 0.0;
                if (have_tick) lost += std::max(0L, std::lround(since / period_s) - 1);
                if (!have_tick || ms(t_req, t_got) > 8.0) tick = t_got;
                else tick += std::chrono::duration_cast<clk::duration>(
                    std::chrono::duration<double>(std::max(1.0, std::floor(since / period_s)) * period_s));
                have_tick = true;
                // one servo reading per turn, with the time it was taken
                const auto r0 = clk::now();
                const float a = servo_angle();
                const auto r1 = clk::now();
                if (!std::isnan(a)) {
                    readings.push_back({r0 + (r1 - r0) / 2, a});
                    if (readings.size() > 12) readings.pop_front();
                    if ((dir > 0 && a >= pan_hi - 0.25f) || (dir < 0 && a <= pan_lo + 0.25f)) {   // at a window edge
                        finish_sweep();
                        sweeping = false;           // the next loop starts the sweep back
                    }
                }
                if (readings.size() < 2) continue;  // the first turn after a start: one reading is not a line yet
                std::vector<LaserPoint> thin;
                if (!thin_turn(scan.points, thin, &turn_a0)) { bad++; continue; }   // broken turn: wait for the next
                turns.push_back(std::move(thin));
                break;
            }
            if (turns.empty()) break;
            // the SDK hands the samples over in time order, the angle growing at a steady rate from turn_a0 (see "turn
            // order check"): a sample at angle a was measured (a - turn_a0) / 360 deg of a period after the start ->
            // its own pan angle. (From the angle, not the index: the samples outside the window are gone.)
            const std::vector<LaserPoint>& t0 = turns[0];
            const auto P = std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(period_s));
            const auto t_start = tick - P;
            // lat (keys [ ]): a timing offset between the servo readings and the lidar samples
            const auto L = std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(f_lat.load()));
            sample_pan.resize(t0.size());
            for (size_t i = 0; i < t0.size(); i++) {
                float f = (t0[i].angle - turn_a0) / (2.0f * (float)M_PI);
                f -= std::floor(f);                         // 0 .. 1 of the turn
                sample_pan[i] = pan_at(t_start + L + std::chrono::duration_cast<clk::duration>(P * (double)f));
            }
            // the slice's place in the map: about the middle of the window (side mount: the window ahead is at the
            // start of a turn; flat mount: the window is half or more of the turn, so take the middle of the turn)
            pan_deg = pan_at(t_start + L + (flat ? P / 2 : P / 12));
            goal = pan_deg;
        } else {
            // STEPPED: move, wait until the servo has stopped, then take turns that STARTED after that
            // (precise mode, avg > 1: that many good turns at this angle)
            if (!servo_move_to(goal)) { std::printf("\nservo move failed\n"); break; }
            t_move1 = clk::now();
            while (!g_stop && ydlidar::os_isOk() && (int)turns.size() < avg) {
                const auto t_req = clk::now();
                if (!laser.doProcessSimple(scan)) continue;
                const auto t_got = clk::now();
                if (scan.scanFreq > 1.0f) period_s = 1.0 / scan.scanFreq;
                else if (scan.config.scan_time > 0.05f && scan.config.scan_time < 0.5f)
                    period_s = scan.config.scan_time;  // the G6: scanFreq stays 0, scan_time is ~0.150 s
                // a turn that was ready at once, or that was complete less than one period after the servo
                // stopped, started while the servo still moved (skip=0 takes it anyway: faster, slightly smeared)
                if (skip_turns > 0 && (ms(t_req, t_got) < 8.0 || ms(t_move1, t_got) < period_s * 1000.0 + 3.0)) continue;
                std::vector<LaserPoint> thin;
                if (!thin_turn(scan.points, thin)) { bad++; continue; }      // broken turn: wait for the next
                turns.push_back(std::move(thin));
            }
            if ((int)turns.size() < avg) break;
            // the real angle, read back from the servo AFTER the turns (with small steps the servo can report
            // "arrived" before it has moved; by now it has settled)
            const float a = servo_angle();
            pan_deg = std::isnan(a) ? goal : a;     // read failed (NaN): use the commanded angle
        }
        const auto t_lidar1 = clk::now();
        lidar_hz = 1.0 / period_s;
        if (!probed) {
            // In which order does the SDK hand over the samples of a turn? If scan.points is in TIME order, the
            // first and last angles show where a turn starts and in which direction the lidar turns. That
            // decides how the next speed-up (one lidar turn per slice) can be timed.
            const std::vector<LaserPoint>& t = turns[0];
            const float k = 180.0f / (float)M_PI;
            std::printf("\nturn order check: %zu samples, %.1f Hz, angles as handed over: %+.1f %+.1f %+.1f ... %+.1f %+.1f %+.1f\n",
                        t.size(), scan.scanFreq, t[0].angle * k, t[1].angle * k, t[2].angle * k,
                        t[t.size() - 3].angle * k, t[t.size() - 2].angle * k, t.back().angle * k);
            if (flat) {                             // calibration help for fwd=: the nearest echo's lidar angle
                const LaserPoint* near = nullptr;
                for (const LaserPoint& p : t)
                    if (p.range >= MIN_R && p.range <= MAX_R && (!near || p.range < near->range)) near = &p;
                if (near)
                    std::printf("flat mount: nearest echo at lidar angle %+.1f deg, %.2f m (a box straight ahead as the "
                                "nearest thing: use fwd=%.0f)\n", near->angle * k, near->range, near->angle * k);
            }
            probed = true;
        }

        last_pan = pan_deg;

        // 3. this turn = one vertical slice at pan angle "pan" -> 3D points, only the window ahead
        Slice s{goal, pan_deg, sweeps, {}, {}};
        std::vector<std::pair<float, P3>> found;                       // (elevation, point), sorted below
        std::vector<LaserPoint> turn;                                   // sorted by angle
        std::vector<float> turn_pan;                                    // the pan angle of each sample (deg)
        if (cont) {                                                     // sort, keeping each sample's own pan angle
            std::vector<size_t> idx(turns[0].size());
            for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
            std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return turns[0][a].angle < turns[0][b].angle; });
            for (size_t i : idx) { turn.push_back(turns[0][i]); turn_pan.push_back(sample_pan[i]); }
        } else {
            turn = merge_turns(turns);                                  // one turn, or the median of avg turns
            turn_pan.assign(turn.size(), pan_deg);
        }
        const int lw = f_line;                                          // FILTER 1: smoothed distances
        bool done_pl = false;                                           // PL: the lidar_filter IP did this turn
        if (f_pl && pl.ok && turn.size() <= (size_t)LF_MAX_N) {
            pl_in.resize(LF_IN_W * turn.size());
            for (size_t i = 0; i < turn.size(); i++) {
                pl_in[LF_IN_W * i] = turn[i].angle;
                pl_in[LF_IN_W * i + 1] = turn[i].range;
                pl_in[LF_IN_W * i + 2] = turn_pan[i];
            }
            float prm[LF_NPRM] = {0};                                   // the same settings as the CPU filters
            prm[P_MIN_R] = MIN_R; prm[P_MAX_R] = MAX_R; prm[P_EDGE_JUMP] = EDGE_JUMP_M;
            prm[P_EDGE_GAP_DEG] = EDGE_GAP_DEG; prm[P_SAME_M] = SMOOTH_SAME_M;
            prm[P_FOV] = fov; prm[P_FWD] = fwd_deg; prm[P_LEVEL] = level_deg; prm[P_TDIR] = (float)tdir;
            prm[P_ARM_X] = FLAT_ARM_X; prm[P_ARM_Y] = FLAT_ARM_Y; prm[P_ARM_Z] = FLAT_ARM_Z;
            prm[P_UP_DEG] = UP_DEG; prm[P_BLIND_DEG] = BLIND_DEG; prm[P_TILT_H] = tilt_h; prm[P_OFFSET_M] = OFFSET_M;
            prm[P_FRONT] = (float)front;
            prm[P_EDGE_MARGIN] = 0.05f; prm[P_SMOOTH_REL] = 0.08f; prm[P_SPIKE_MIN] = 0.05f; prm[P_SPIKE_REL] = 0.10f;
            prm[P_GOAL] = goal; prm[P_SWEEP] = (float)sweeps; prm[P_TILT_MIN] = -90.0f; prm[P_TILT_BIN] = step;
            prm[P_AZ_BIN] = 1.0f; prm[P_TAVG_SAME] = TAVG_SAME_M; prm[P_TAVG_MAX_N] = (float)TAVG_MAX_N;
            prm[P_CROSS_SAME] = SMOOTH_SAME_M;
            const unsigned ctrl = (EDGE_FILTER ? C_EDGE : 0u) | (f_thin ? C_THIN : 0u) | (lw == 3 ? C_LINE3 : 0u) |
                                  (lw == 5 ? C_LINE5 : 0u) | (flat ? C_FLAT : 0u) |
                                  ((flat ? fmirror : MIRROR) ? C_MIRROR : 0u) | (f_tavg ? C_TAVG : 0u) |
                                  (f_cross ? C_CROSS : 0u);
            int cnt[LF_NCOUNT] = {0};
            if (pl_clear && pl.run(pl_in.data(), 0, prm, 0, M_CLEAR, pl_out, cnt)) pl_clear = false;
            if (!pl_clear && pl.run(pl_in.data(), (int)turn.size(), prm, ctrl, M_TURN, pl_out, cnt)) {
                for (int k = 0; k < cnt[0]; k++)
                    found.push_back({pl_out[LF_OUT_W * k + 3], {pl_out[LF_OUT_W * k], pl_out[LF_OUT_W * k + 1],
                                                                 pl_out[LF_OUT_W * k + 2]}});
                filtered += cnt[1];
                done_pl = true;
            }
        }
        const std::vector<float> line_r = !done_pl && lw > 1 ? line_median(turn, lw) : std::vector<float>();
        for (size_t i = 0; !done_pl && i < turn.size(); i++) {
            const LaserPoint& p = turn[i];
            if (p.range < MIN_R || p.range > MAX_R) continue;          // no echo, or the device itself
            if (EDGE_FILTER && is_noise(turn, i, f_thin)) { filtered++; continue; }
            const float R = line_r.empty() ? p.range : line_r[i];       // the distance used below
            if (flat) {
                // FLAT mount: the sample's direction inside the (level) scan plane = azimuth, 0 = ahead, + = left;
                // then the whole plane is tilted by the servo around the y axis (left-right), + = up
                float az = p.angle * 180.0f / (float)M_PI - fwd_deg;
                while (az > 180.0f) az -= 360.0f;
                while (az <= -180.0f) az += 360.0f;
                if (fmirror) az = -az;
                if (std::fabs(az) > fov / 2) continue;                  // outside the window (behind, the bracket)
                const float ar = az * (float)M_PI / 180.0f;
                const float t = (turn_pan[i] - level_deg) * tdir * (float)M_PI / 180.0f;
                const float lx = R * std::cos(ar) + FLAT_ARM_X, ly = R * std::sin(ar) + FLAT_ARM_Y,
                            lz = FLAT_ARM_Z;                            // in the level plane, from the tilt axis
                const float ct = std::cos(t), st = std::sin(t);
                found.push_back({az, {lx * ct - lz * st, ly, lx * st + lz * ct}});   // sorted by azimuth (mesh)
                continue;
            }
            float e = p.angle * 180.0f / (float)M_PI - UP_DEG;          // degrees away from "up"
            while (e > 180.0f) e -= 360.0f;
            while (e <= -180.0f) e += 360.0f;                           // now -180 .. +180, 0 = up
            if (std::fabs(e) > 180.0f - BLIND_DEG / 2) continue;        // within 30 deg of "down": the stand
            if (e * front <= 0) continue;                               // the side behind the scanner
            if (std::fabs(std::fabs(e) - 90.0f) > tilt_h / 2) continue; // above / below the window (+-90 = horizontal)
            if (MIRROR) e = -e;
            const float er = e * (float)M_PI / 180.0f;
            const float side = R * std::sin(er);                        // sideways, inside the slice
            const float pr = turn_pan[i] * (float)M_PI / 180.0f;
            const float ox = -OFFSET_M * std::sin(pr), oy = OFFSET_M * std::cos(pr);   // the scan plane's offset
            found.push_back({90.0f - std::fabs(e), {side * std::cos(pr) + ox, side * std::sin(pr) + oy, R * std::cos(er)}});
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
        //    The worker thread does the rest (noise filter, ground, objects, mesh, drawing) on its own copy.
        size_t n_slices, n_points, n_tris, n_objs;
        int n_people = 0;
        bool human_now = false;
        std::string ground_s;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (f_tavg && !done_pl) {                                   // FILTER 3: with the slice it replaces
                const Slice* old = nullptr;
                float bd = step * (cont ? 0.5f : 0.25f);
                for (const Slice& o : slices)
                    if (o.sweep >= sweeps - 1 && std::fabs(o.goal_deg - goal) < bd) { bd = std::fabs(o.goal_deg - goal); old = &o; }
                time_average(s, old);
            }
            slices.erase(std::remove_if(slices.begin(), slices.end(), [&](const Slice& o) {
                             return std::fabs(o.goal_deg - goal) < step * (cont ? 0.5f : 0.25f) || o.sweep < sweeps - 1; }),
                         slices.end());
            slices.push_back(std::move(s));
            map_changed = true;
            shared_gap = !cont && interleave && step >= INTER_MIN_STEP ? step * 0.5f : step;   // between two slices
            hud.stopped = false;                                            // the status bar
            hud.angle = shown_deg(pan_deg);
            hud.dir = flat ? dir * tdir : dir;
            hud.sweep = sweeps + 1;
            hud.last_sweep_s = last_sweep_s;
            hud.hz = lidar_hz;
            hud.filters = done_pl ? cv::format("PL %.2f ms", pl.last_ms) : "CPU";
            if (rec_file) {
                const float nd = rec_near;
                line2 = record == 1
                    ? cv::format("REC HUMAN   saved %d people (%d objects)   nearest %s", rec_people.load(), rec_saved.load(),
                                 std::isnan(nd) ? "-" : cv::format("%.2f m", nd).c_str())
                    : cv::format("REC OTHER (nobody in front!)   saved %d objects", rec_saved.load());
            } else {
                line2 = "";                                             // no bottom line outside record mode
            }
            n_slices = slices.size();
            n_points = res_points;
            n_tris = res_tris;
            n_objs = res_objs;
            ground_s = res_ground;
            n_people = res_people;
            human_now = res_human;
        }
        const auto t_calc1 = clk::now();
        if (f_verbose) {                        // the line for every lidar turn: only with key v / verbose=1
            std::printf("\rsweep %d %s   %s %6.1f deg   step %4.1f   slices %3zu   points %6zu   last sweep %4.1f s   bad %d   noise: edge %ld   ground %s   objects %zu   triangles %zu   people %d%s   ",
                        sweeps + 1, dir > 0 ? "->" : "<-", axis_name, pan_deg, step, n_slices, n_points, last_sweep_s, bad,
                        filtered, ground_s.c_str(), n_objs, n_tris, n_people, human_now ? " HUMAN" : "");
            std::fflush(stdout);
        }

        // 5. keys (read by the worker, which also draws)
        scan_key(pending_key.exchange(-1));
        sum_move += ms(t_move0, t_move1);
        sum_lidar += ms(t_move1, t_lidar1);
        sum_calc += ms(t_lidar1, t_calc1);
        n_timed++;

        // 6. next angle: keep going in this direction; at the window edges turn around (one sweep finished)
        //    Interleaving: every 2nd sweep uses the angles half a step further (e.g. 1 deg steps:
        //    -30, -29 .. 30, then 29.5, 28.5 .. -29.5, then -30 ..), so two sweeps fill each other's gaps.
        //    (continuous scanning turns around in step 1 + 2, when the servo reaches a window edge)
        if (!cont) {
            float next = goal + dir * step;
            if (next > pan_hi + 1e-3f || next < pan_lo - 1e-3f) {     // past the window edge: this sweep is done
                finish_sweep();
                offset = (interleave && step >= INTER_MIN_STEP && sweeps % 2) ? step * 0.5f : 0.0f;
                const int last = (int)std::floor((pan_hi - pan_lo - offset) / step + 1e-3f);   // grid: lo + offset + k*step
                next = dir > 0 ? pan_lo + offset : pan_lo + offset + last * step;
                if (std::fabs(next - goal) < 1e-3f) next += dir * step;   // no interleaving: the end angle was just measured
            }
            goal = std::max(pan_lo, std::min(pan_hi, next));
        }
    }
    std::printf("\n%d sweeps done\n", sweeps);

    worker_stop = true;
    worker.join();
    servo_move_to(home_deg);                    // home (flat mount: level)
    if (flat && hold)                           // flat mount: the lidar hangs on an arm, with the torque off it drops;
        std::printf("servo keeps holding the lidar level (hold=0 lets it go; power off releases it)\n");
    else                                        // leaving without servo_close() keeps the torque on
        servo_close();
    laser.turnOff();
    laser.disconnecting();
    update_map(slices, shared_gap);             // the latest map (all slices, also the last ones) ...
    save_coloured();                            // ... with the newest slice at every angle
    if (dump_log) std::fclose(dump_log);
    if (rec_file) {                             // (an unfinished last sweep is not saved)
        std::fclose(rec_file);
        std::printf("record file %s: %d objects added this run, %d of them people\n", rec_path.c_str(),
                    rec_saved.load(), rec_people.load());
    }
    return 0;
}
