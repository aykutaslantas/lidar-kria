PERSON DETECTION LIVE IN THE SCANNER - ANSWER TO PROMPT.txt (2026-10-13)

Thank you for the board results: bit-identical to the Vitis AI int8 simulation, 48/52 people, 5/182 false
alarms, 0.149 ms per inference. The model, its weights, the input definition and the 0.7 threshold are unchanged.

======================================================================
0. FILES
======================================================================
  lidar_scan3d.cpp          the scanner, NEWER version (with record=human / record=other) + person detection
  person_frontview.hpp      1. the C++ front view (= frontview.py, bit for bit)
  person_protocol.hpp       the socket protocol, used by both programs
  person_server.cpp         2. PersonDetector (VART) + a small server around it, runs in the container
  person_server_start.sh    starts person_server in the container, in the background
  frontview_test.cpp        1. test: C++ front view against Python's pictures
  fv_test.bin               test data: 491 real objects (points + the picture frontview.py made of them)
  make_frontview_test.py    makes fv_test.bin from .rec.txt files (needs frontview.py, rec_to_npz.py)
  ai_screen_example.png     what the HDMI view shows (rendered with the real drawing code)

======================================================================
1. FRONT VIEW IN C++  (person_frontview.hpp)
======================================================================
  frontview::make(xyz, n, a, b, c, out)   xyz = n points x y z (float), ground z = a*x + b*y + c,
                                          out = 2*48*32 floats, NCHW, exactly as training.
Bit for bit with numpy needs three things, all in the header: double everywhere; numpy's PAIRWISE summation
for mean() (a plain loop rounds differently) and numpy's median; no FMA contraction (GCC on aarch64 would fuse
a*x + b*y into one instruction with a different rounding; the functions are marked fp-contract=off).
Do not build it with -ffast-math (it breaks the infinity test for empty cells).

Test (on the board, outside the container, no libraries needed):
  g++ -O2 frontview_test.cpp -o frontview_test && ./frontview_test fv_test.bin
  expected: "491 objects, 1508352 values compared: 0 differ (0 objects) -> IDENTICAL"
On an x86 PC it is IDENTICAL (also with FMA forced on). Please run it on the ARM too: sin/cos/atan2 come from
the C library there; a 1-ulp difference could in theory move a point lying exactly on a cell border.

======================================================================
2. PersonDetector  (in person_server.cpp)
======================================================================
The tensor handling of your verified person_test.cpp, wrapped in a class: load once, then
classify(pictures, n, p). One thread at a time (person_server is single-threaded).

======================================================================
3 + 4. PROCESS LAYOUT: WE RECOMMEND (b), and the code is written for (b)
======================================================================
lidar_scan3d stays on the board; person_server runs in the container; they talk over a Unix socket in the
shared folder: ~/lidar/ai/person.sock on the board = /lidar/ai/person.sock in the container.

Why (b) and not (a):
  - Everything on the board that is hard to move already works there: the YDLidar SDK, the DynamixelSDK, OpenCV
    with GStreamer and the HDMI output (kmssink), which is the one open problem INSIDE the container. (a) means
    rebuilding three SDKs in the smartcam image and solving kmssink first; (b) needs neither.
  - The scanner does not depend on the AI: if person_server is not running (not started yet, restarted,
    crashed), lidar_scan3d scans and draws as before, shows "AI: off", and reconnects by itself every 2 s.
    Tested here: started before the server, server killed and restarted while scanning.
  - The cost is tiny: one request per map update with all objects (12 KB each), one reply (4 bytes each).
    A Unix socket moves that in well under a millisecond; the DPU needs 0.15 ms per object.
  - Later (a) is still possible: frontview, PersonDetector and the protocol do not change.

Protocol (person_protocol.hpp): request = uint32 0x54454E50 "PNET", uint32 count, count * 3072 float32
(NCHW pictures); reply = uint32 magic, uint32 count, count float32 p(person). Little-endian, max 256 objects.

What lidar_scan3d does now, in the WORKER THREAD after every map update (update_map -> find_objects):
  - the points of every object -> frontview::make (with the current ground plane) -> one request -> p per object
  - Obj.person = p; "PERSON 0.93" and a red circle next to every object with p > 0.7 (in every colour mode)
  - Obj.person_run = updates in a row with p > 0.7. Identity = the object's colour (find_objects keeps it).
    HUMAN DETECTED (red band on the HDMI view, one line in the terminal when it starts / ends) when any object
    has person_run >= PERSON_CONFIRM = 2
  - status line under the legend: "AI: DPU, 5 objects in 0.6 ms, 1 person" / "AI: off (no person_server)"
  - the terminal line gets "people N" and "HUMAN"
  - option ai=0 turns it off, ai=/path/x.sock uses another socket. Without the ground there are no pictures.
New constants at the top: PERSON_THRESHOLD 0.7, PERSON_CONFIRM 2, PERSON_RETRY_S 2, PERSON_TIMEOUT_MS 1000.

A note on PERSON_CONFIRM = 2: the map is updated about 10 times a second, but most of an object's points stay
the same between two updates (a sweep takes ~9 s), so "2 updates in a row" filters single odd updates, not a
wrong object that stays in the map. A stronger filter would be "a person in two different sweeps" (slower
alarm, ~10 s). We kept what PROMPT.txt asked; the constant is easy to change.

======================================================================
BUILD AND RUN
======================================================================
Board (ubuntu@kria:~/lidar$), files: lidar_scan3d.cpp person_frontview.hpp person_protocol.hpp in ~/lidar,
person_server.cpp person_protocol.hpp person_server_start.sh in ~/lidar/ai:

  1. scanner (on the board, outside the container; -pthread as before):
     g++ -O2 lidar_scan3d.cpp servo_dynamixel.cpp -o lidar_scan3d $(pkg-config --cflags --libs YDLIDAR_SDK opencv4) -I/usr/local/include/dynamixel_sdk -ldxl_sbc_cpp -pthread

  2. person_server, ONCE, inside the container (the guide's docker run, prompt root@kria:/lidar/ai#):
     g++ -std=c++17 -O2 person_server.cpp -o person_server -lvart-runner -lxir -pthread
     ./person_server        (test: it must print "person_server ready on /lidar/ai/person.sock"; Ctrl+C)
     exit

  3. every time (board):
     sudo xmutil unloadapp; sudo xmutil loadapp kv260-benchmark-b4096
     chmod +x ~/lidar/ai/person_server_start.sh; ~/lidar/ai/person_server_start.sh
     sudo xmutil desktop_disable            (for drm)
     sudo ./lidar_scan3d live.ply drm
     (person_server log: sudo docker logs -f person_server; stop: sudo docker stop person_server)

Expected: the terminal prints "[ai] connected to person_server", the screen "AI: DPU, ...". Stand in front of
the scanner: after your part of the window has been swept, "PERSON 0.9x" appears next to you and HUMAN DETECTED.

======================================================================
TESTED HERE (x86, no DPU)
======================================================================
  - frontview_test: IDENTICAL on 491 real objects (25 .. 5579 points each)
  - person_server.cpp compiles against stand-in VART/XIR headers with the same interface (-Wall -Wextra clean);
    it has NOT run on a real DPU yet: please run step 2 and report its first lines
  - lidar_scan3d + a simulated lidar (a room with boxes and one box-built "person") + a stand-in server with the
    float model in numpy: "HUMAN DETECTED: object 3 at 1.61 m, -17 deg, p 0.74", p 0.99+ in the following
    updates, the boxes 0.00; server started late, killed and restarted while scanning: reconnects
  - ai_screen_example.png drawn by the real render() code
