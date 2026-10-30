// lidar_pl.hpp - the lidar_filter IP in the PL (app lidar-b1024), used by lidar_scan3d through XRT (pl=1).
// One run per lidar turn: the turn in, the filtered x y z points out (see lidar_filter.h for the settings).
// Safety: the IP is used ONLY if the design already in the FPGA is ours (its xclbin id matches lidar-b1024.xclbin).
// It never loads a DIFFERENT design: loading another design while the AI server holds the DPU can crash the zocl
// driver. It registers our xclbin only after checking that it is the one already loaded (then zocl does nothing). If the IP is not there or a run fails, ok becomes false and lidar_scan3d uses its CPU filters.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <vector>
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include "lidar_filter.h"

constexpr const char* LIDAR_PL_XCLBIN = "/lib/firmware/xilinx/lidar-b1024/lidar-b1024.xclbin";

struct PlFilter {
    bool ok = false;
    double last_ms = 0;                         // the last run, including the XRT call
    xrt::device dev;
    xrt::kernel k;
    xrt::bo in, out, cnt, prm, st;

    bool open(const char* xclbin = LIDAR_PL_XCLBIN)
    {
        try {
            unsigned char want[16] = {0};       // the design id stored in the xclbin file (axlf header, byte 416)
            std::ifstream f(xclbin, std::ios::binary);
            if (!f || !f.seekg(416).read(reinterpret_cast<char*>(want), 16)) {
                std::printf("PL filter: cannot read %s: the CPU filters are used\n", xclbin);
                return ok = false;
            }
            dev = xrt::device(0);
            const xrt::uuid loaded = dev.get_xclbin_uuid();
            if (std::memcmp(loaded.get(), want, 16) != 0) {
                std::printf("PL filter: lidar-b1024 is not the loaded design (%s): the CPU filters are used\n",
                            loaded.to_string().c_str());
                return ok = false;
            }
            // XRT only opens kernels of an xclbin this program has registered. The ids are equal (checked above), so
            // zocl just answers "already loaded": the FPGA is not touched.
            const xrt::uuid id = dev.load_xclbin(xclbin);
            k = xrt::kernel(dev, id, "lidar_filter");
            in = xrt::bo(dev, sizeof(float) * LF_IN_W * LF_MAX_N, k.group_id(0));
            out = xrt::bo(dev, sizeof(float) * LF_OUT_W * LF_MAX_N, k.group_id(1));
            cnt = xrt::bo(dev, sizeof(int) * LF_NCOUNT, k.group_id(2));
            prm = xrt::bo(dev, sizeof(float) * LF_NPRM, k.group_id(3));
            st = xrt::bo(dev, sizeof(float) * LF_GRID_NT * LF_GRID_NA * LF_CELL_W, k.group_id(4));
            ok = true;
            std::printf("PL filter: lidar_filter IP ready (design %s)\n", loaded.to_string().c_str());
        } catch (const std::exception& e) {
            std::printf("PL filter not available (%s): the CPU filters are used\n", e.what());
            ok = false;
        }
        return ok;
    }

    // one run: n samples {angle, range, servo angle} -> out (count[0] x {x, y, z, order}); false = failed
    bool run(const float* in_, int n, const float* prm_, unsigned ctrl, unsigned mode, std::vector<float>& out_,
             int* count)
    {
        if (!ok) return false;
        try {
            if (n > LF_MAX_N) n = LF_MAX_N;
            if (n > 0) {
                in.write(in_, sizeof(float) * LF_IN_W * n, 0);
                in.sync(XCL_BO_SYNC_BO_TO_DEVICE, sizeof(float) * LF_IN_W * n, 0);
            }
            prm.write(prm_);
            prm.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            const auto t0 = std::chrono::steady_clock::now();
            auto r = k(in, out, cnt, prm, st, n, ctrl, mode);
            r.wait();
            last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cnt.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            cnt.read(count);
            if (count[0] < 0 || count[0] > LF_MAX_N) count[0] = 0;
            out_.resize(LF_OUT_W * count[0]);
            if (count[0] > 0) {
                out.sync(XCL_BO_SYNC_BO_FROM_DEVICE, sizeof(float) * LF_OUT_W * count[0], 0);
                out.read(out_.data(), sizeof(float) * LF_OUT_W * count[0], 0);
            }
            return true;
        } catch (const std::exception& e) {
            std::printf("\nPL filter error (%s): the CPU filters from now on\n", e.what());
            ok = false;
            return false;
        }
    }
};
