// person_test.cpp - runs PersonNet (person / not-person, one object picture per inference) on the DPU B4096 with
// VART, on the 234 real test inputs, and compares every probability with the float model's p_float.
//
// Build + run INSIDE the lidar-ai container (headers: libgoogle-glog-dev, see the guide's pitfalls):
//   g++ -std=c++17 -O2 person_test.cpp -o person_test -lvart-runner -lxir -pthread
//   ./person_test /usr/share/vitis_ai_library/models/person_cnn/person_cnn.xmodel test_real3_X.bin test_real3_p.txt
//
// Inputs:  test_real3_X.bin  234 x 2 x 48 x 32 float32, NCHW (as in PyTorch), made from test_real3.npz
//          test_real3_p.txt  234 lines "y p_float"   (y: 1 person / 0 not)
// Per inference: NCHW float -> NHWC (the DPU's layout) -> int8 = clamp(round(v * 2^fix_point), -128, 127)
//                -> DPU -> logits = int8 * 2^-fix_point -> softmax -> p = probability of index 1 (person)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <vart/runner.hpp>
#include <vart/tensor_buffer.hpp>
#include <xir/graph/graph.hpp>
#include <xir/tensor/tensor.hpp>

constexpr int C = 2, H = 48, W = 32;          // PersonNet input (PyTorch N,C,H,W)
static float THRESHOLD = 0.7f;              // 4th argument (model 1: 0.7, model 2: 0.8)

// A tensor buffer in ordinary memory (VART copies it to / from the DPU). Same idea as the CpuFlatTensorBuffer
// of AMD's VART examples.
class HostBuffer : public vart::TensorBuffer {
   public:
    explicit HostBuffer(std::unique_ptr<xir::Tensor> t)
        : vart::TensorBuffer(t.get()), tensor_(std::move(t)), mem_(tensor_->get_data_size()) {}
    std::pair<std::uint64_t, std::size_t> data(const std::vector<std::int32_t> idx = {}) override {
        size_t off = 0;
        if (!idx.empty()) {                     // byte offset of element idx (row-major)
            const auto shape = tensor_->get_shape();
            size_t stride = 1;
            for (int i = (int)shape.size() - 1; i >= 0; i--) {
                off += (size_t)idx[i] * stride;
                stride *= shape[i];
            }
        }
        return {reinterpret_cast<std::uint64_t>(mem_.data() + off), mem_.size() - off};
    }
    int8_t* ptr() { return reinterpret_cast<int8_t*>(mem_.data()); }

   private:
    std::unique_ptr<xir::Tensor> tensor_;
    std::vector<char> mem_;
};

int main(int argc, char** argv)
{
    if (argc < 4) { std::printf("usage: %s model.xmodel test_X.bin test_p.txt [threshold]\n", argv[0]); return 1; }
    if (argc > 4) THRESHOLD = std::atof(argv[4]);

    // ---- the model: find its DPU subgraph(s)
    auto graph = xir::Graph::deserialize(argv[1]);
    const auto subs = graph->get_root_subgraph()->children_topological_sort();
    std::vector<const xir::Subgraph*> dpu;
    for (auto* s : subs) {
        const std::string dev = s->has_attr("device") ? s->get_attr<std::string>("device") : "?";
        std::printf("subgraph %-40s device %s\n", s->get_name().c_str(), dev.c_str());
        if (dev == "DPU") dpu.push_back(s);
    }
    std::printf("%zu subgraphs, %zu on the DPU\n", subs.size(), dpu.size());
    if (dpu.size() != 1) { std::printf("expected exactly one DPU subgraph\n"); return 1; }

    auto runner = vart::Runner::create_runner(dpu[0], "run");
    const xir::Tensor* in_t = runner->get_input_tensors()[0];
    const xir::Tensor* out_t = runner->get_output_tensors()[0];
    const int in_fix = in_t->get_attr<int>("fix_point"), out_fix = out_t->get_attr<int>("fix_point");
    const auto in_shape = in_t->get_shape(), out_shape = out_t->get_shape();
    std::printf("input  %s shape [%d %d %d %d] fix_point %d\n", in_t->get_name().c_str(), in_shape[0], in_shape[1],
                in_shape[2], in_shape[3], in_fix);
    std::printf("output %s %zu dims, last %d, fix_point %d\n", out_t->get_name().c_str(), out_shape.size(),
                out_shape.back(), out_fix);
    if (in_shape.size() != 4 || in_shape[1] != H || in_shape[2] != W || in_shape[3] != C || out_shape.back() != 2) {
        std::printf("unexpected tensor shapes (want NHWC [b %d %d %d] -> [b 2])\n", H, W, C);
        return 1;
    }
    const int batch = in_shape[0];
    HostBuffer in_buf(xir::Tensor::create(in_t->get_name(), in_shape, in_t->get_data_type()));
    HostBuffer out_buf(xir::Tensor::create(out_t->get_name(), out_shape, out_t->get_data_type()));

    // ---- the test data
    std::ifstream fx(argv[2], std::ios::binary);
    std::vector<float> X;
    {
        fx.seekg(0, std::ios::end);
        const size_t bytes = fx.tellg();
        fx.seekg(0);
        X.resize(bytes / sizeof(float));
        fx.read(reinterpret_cast<char*>(X.data()), bytes);
    }
    const int N = (int)(X.size() / (C * H * W));
    std::vector<int> y(N);
    std::vector<float> p_float(N);
    {
        std::ifstream fp(argv[3]);
        for (int i = 0; i < N; i++) fp >> y[i] >> p_float[i];
    }
    std::printf("%d test inputs, batch %d\n", N, batch);

    // ---- run them all (one DPU call per "batch" inputs; the rest of a last partial batch stays zero)
    const float in_scale = std::ldexp(1.0f, in_fix), out_scale = std::ldexp(1.0f, -out_fix);
    std::vector<float> p_dpu(N);
    double dpu_ms = 0;
    int calls = 0;
    for (int i0 = 0; i0 < N; i0 += batch) {
        int8_t* in = in_buf.ptr();
        std::fill(in, in + (size_t)batch * H * W * C, 0);
        for (int b = 0; b < batch && i0 + b < N; b++) {
            const float* x = &X[(size_t)(i0 + b) * C * H * W];
            int8_t* q = in + (size_t)b * H * W * C;
            for (int c = 0; c < C; c++)                 // NCHW -> NHWC, float -> int8
                for (int h = 0; h < H; h++)
                    for (int w = 0; w < W; w++) {
                        const float v = std::round(x[(c * H + h) * W + w] * in_scale);
                        q[(h * W + w) * C + c] = (int8_t)std::max(-128.0f, std::min(127.0f, v));
                    }
        }
        const auto t0 = std::chrono::steady_clock::now();
        auto job = runner->execute_async({&in_buf}, {&out_buf});
        runner->wait((int)job.first, -1);
        dpu_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        calls++;
        const int8_t* o = out_buf.ptr();
        for (int b = 0; b < batch && i0 + b < N; b++) {
            const float l0 = o[b * 2] * out_scale, l1 = o[b * 2 + 1] * out_scale;
            const float m = std::max(l0, l1), e0 = std::exp(l0 - m), e1 = std::exp(l1 - m);
            p_dpu[i0 + b] = e1 / (e0 + e1);
        }
    }

    // ---- compare with the float model
    double max_d = 0, sum_d = 0;
    int differ = 0, tp = 0, fp = 0, people = 0;
    for (int i = 0; i < N; i++) {
        const double d = std::fabs(p_dpu[i] - p_float[i]);
        max_d = std::max(max_d, d);
        sum_d += d;
        differ += (p_dpu[i] > THRESHOLD) != (p_float[i] > THRESHOLD);
        people += y[i];
        tp += p_dpu[i] > THRESHOLD && y[i] == 1;
        fp += p_dpu[i] > THRESHOLD && y[i] == 0;
    }
    std::printf("first 5:  p_dpu / p_float:");
    for (int i = 0; i < std::min(5, N); i++) std::printf("  %.3f/%.3f", p_dpu[i], p_float[i]);
    std::printf("\nDPU vs float: max |difference| %.3f, mean %.4f, decisions that differ %d/%d\n", max_d, sum_d / N,
                differ, N);
    std::printf("DPU: threshold %.1f: people found %d/%d, false alarms %d/%d\n", THRESHOLD, tp, people, fp, N - people);
    std::printf("DPU time: %.3f ms per call (%d calls, batch %d) = %.3f ms per inference\n", dpu_ms / calls, calls,
                batch, dpu_ms / N);
    return 0;
}
