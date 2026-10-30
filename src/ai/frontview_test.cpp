// frontview_test.cpp - checks that person_frontview.hpp makes exactly the same pictures as frontview.py.
//   python make_frontview_test.py insan3.rec.txt bos3.rec.txt --out fv_test.bin     (anywhere with numpy)
//   g++ -O2 frontview_test.cpp -o frontview_test && ./frontview_test fv_test.bin       (on the board, or anywhere)
// Every float of every picture is compared bit for bit; the first differences are printed.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "person_frontview.hpp"

int main(int argc, char** argv)
{
    if (argc < 2) { std::printf("usage: %s fv_test.bin\n", argv[0]); return 1; }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::printf("cannot open %s\n", argv[1]); return 1; }
    int32_t count = 0;
    if (std::fread(&count, 4, 1, f) != 1) return 1;
    long cells = 0, bad_cells = 0, bad_objs = 0;
    std::vector<float> got(frontview::SIZE), want(frontview::SIZE);
    for (int k = 0; k < count; k++) {
        double g[3];
        int32_t n = 0;
        if (std::fread(g, 8, 3, f) != 3 || std::fread(&n, 4, 1, f) != 1) { std::printf("file ends early\n"); return 1; }
        std::vector<float> xyz((size_t)n * 3);
        if (std::fread(xyz.data(), 4, xyz.size(), f) != xyz.size() ||
            std::fread(want.data(), 4, want.size(), f) != want.size()) { std::printf("file ends early\n"); return 1; }
        frontview::make(xyz.data(), (size_t)n, g[0], g[1], g[2], got.data());
        int bad = 0;
        for (int i = 0; i < frontview::SIZE; i++)
            if (std::memcmp(&got[i], &want[i], 4) != 0) {
                if (bad_cells + bad < 10)
                    std::printf("object %d (%d points): channel %d row %d col %d: C++ %.9g, Python %.9g\n", k, n,
                                i / (48 * 32), i / 32 % 48, i % 32, got[i], want[i]);
                bad++;
            }
        cells += frontview::SIZE;
        bad_cells += bad;
        bad_objs += bad > 0;
    }
    std::fclose(f);
    std::printf("%d objects, %ld values compared: %ld differ (%ld objects)  -> %s\n", count, cells, bad_cells, bad_objs,
                bad_cells == 0 ? "IDENTICAL" : "DIFFERENT");
    return bad_cells != 0;
}
