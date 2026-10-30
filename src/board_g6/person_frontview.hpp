// person_frontview.hpp - turns ONE object (its points + the ground plane) into the 2 x 48 x 32 "front view" picture
// that PersonNet looks at. It is the C++ copy of frontview.py (the training side) and must give the SAME picture,
// bit for bit, on the same points: frontview_test.cpp checks that.
//
// The picture is the object seen from the scanner, standing on the ground, 5 cm per cell:
//   h   = z - (a*x + b*y + c)                height above the ground plane z = a*x + b*y + c
//   th  = atan2(mean(y), mean(x))            direction from the lidar to the object
//   u   = -sin(th)*x + cos(th)*y             sideways
//   d   =  cos(th)*x + sin(th)*y             away from the lidar
//   col = floor((u - median(u)) / 0.05 + 16)      0 .. 31, row = floor(h / 0.05)   0 .. 47 (row 0 = the ground)
//   dep = clip((d - median(d)) / 0.5, -1, +1)
//   channel 0 = 1 where a cell has at least one point, channel 1 = the smallest dep in that cell (0 where empty)
// Output layout: NCHW float32, as in PyTorch: out[(ch * 48 + row) * 32 + col].
//
// Why so careful: numpy computes in double and adds up a mean with PAIRWISE summation (not a plain loop), and the
// compiler on the ARM would otherwise fuse a*x + b*y into one FMA instruction (different rounding). Either one can
// move a point that lies exactly on a cell border into the next cell. So: double everywhere, numpy's pairwise sum,
// numpy's median, and no FMA contraction in this file.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#if defined(__GNUC__) && !defined(__clang__)
#define FV_NO_FMA __attribute__((optimize("fp-contract=off")))
#else
#define FV_NO_FMA
#endif

namespace frontview {

constexpr int    W = 32, H = 48, C = 2;     // the picture: 32 columns (1.6 m), 48 rows (2.4 m), 2 channels
constexpr double CELL_M = 0.05;             // 5 cm per cell
constexpr double DEPTH_M = 0.5;             // depth scale: +-0.5 m -> +-1
constexpr int    SIZE = C * H * W;          // floats per picture

// numpy's pairwise summation of v[lo .. lo+n) (numpy/_core/src/umath/loops_utils.h.src, PW_BLOCKSIZE 128)
FV_NO_FMA inline double pairwise_sum(const double* v, size_t n)
{
    if (n < 8) {
        double r = 0.0;
        for (size_t i = 0; i < n; i++) r += v[i];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = v[j];
        size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += v[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += v[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(v, n2) + pairwise_sum(v + n2, n - n2);
}

FV_NO_FMA inline double mean(const std::vector<double>& v)        // np.mean: (0 + pairwise sum) / n
{
    return (0.0 + pairwise_sum(v.data(), v.size())) / (double)v.size();
}

FV_NO_FMA inline double median(std::vector<double> v)              // np.median: the middle one, or the mean of two
{
    const size_t n = v.size(), k = n / 2;
    std::nth_element(v.begin(), v.begin() + k, v.end());
    const double hi = v[k];
    if (n % 2) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + k);
    return (0.0 + (lo + hi)) / 2.0;
}

// xyz: n points as x0 y0 z0 x1 y1 z1 ... (metres, scanner frame: x ahead, y left, z up, lidar at the origin)
// a, b, c: the ground plane z = a*x + b*y + c.   out: SIZE floats (NCHW), overwritten.
FV_NO_FMA inline void make(const float* xyz, size_t n, double a, double b, double c, float* out)
{
    std::fill(out, out + SIZE, 0.0f);
    if (n == 0) return;
    std::vector<double> x(n), y(n), z(n), u(n), d(n);
    for (size_t i = 0; i < n; i++) { x[i] = xyz[3 * i]; y[i] = xyz[3 * i + 1]; z[i] = xyz[3 * i + 2]; }
    const double th = std::atan2(mean(y), mean(x));
    const double s = std::sin(th), co = std::cos(th), ms = -s;
    for (size_t i = 0; i < n; i++) {
        u[i] = ms * x[i] + co * y[i];
        d[i] = co * x[i] + s * y[i];
    }
    const double mu = median(u), md = median(d);
    float* occ = out;                                   // channel 0
    float* near = out + H * W;                          // channel 1: smallest dep, +inf until a point arrives
    std::fill(near, near + H * W, std::numeric_limits<float>::infinity());
    for (size_t i = 0; i < n; i++) {
        const double h = z[i] - ((a * x[i] + b * y[i]) + c);
        const double colf = std::floor((u[i] - mu) / CELL_M + W / 2.0);
        const double rowf = std::floor(h / CELL_M);
        if (!(colf >= 0 && colf < W && rowf >= 0 && rowf < H)) continue;
        const int col = (int)colf, row = (int)rowf;
        const float dep = (float)std::min(1.0, std::max(-1.0, (d[i] - md) / DEPTH_M));
        float& cell = near[row * W + col];
        if (dep < cell) cell = dep;
    }
    for (int k = 0; k < H * W; k++) {
        if (std::isinf(near[k])) near[k] = 0.0f;
        else occ[k] = 1.0f;
    }
}

}  // namespace frontview
