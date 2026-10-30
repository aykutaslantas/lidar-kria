// person_server.cpp - runs PersonNet on the DPU (B4096) for lidar_scan3d. Lives INSIDE the lidar-ai container (the
// only place with the Vitis AI 2.5 runtime); lidar_scan3d runs on the board and sends it the pictures of the objects
// of each map update through a Unix socket in the shared folder (person_protocol.hpp). Replies one probability of
// "person" per picture.
//
// Build + run inside the container (after xmutil loadapp kv260-benchmark-b4096 on the board, see the guide):
//   g++ -std=c++17 -O2 person_server.cpp -o person_server -lvart-runner -lxir -pthread
//   ./person_server                         model /usr/share/vitis_ai_library/models/person_cnn/person_cnn.xmodel,
//                                           socket /lidar/ai/person.sock
//   ./person_server model.xmodel /lidar/ai/person.sock      (both can be given)
// Leave it running; start lidar_scan3d on the board (any order: lidar_scan3d keeps trying to connect).
// Ctrl+C stops it and removes the socket file.
//
// PersonDetector is the DPU part (the same tensor handling as the verified person_test.cpp): NCHW float picture ->
// NHWC int8 = clamp(round(v * 2^fix_point)) -> DPU -> logits = int8 * 2^-fix_point -> softmax -> p(person).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vart/runner.hpp>
#include <vart/tensor_buffer.hpp>
#include <xir/graph/graph.hpp>
#include <xir/tensor/tensor.hpp>
#include "person_protocol.hpp"

constexpr int C = 2, H = 48, W = 32, PIC = C * H * W;     // PersonNet input (PyTorch N,C,H,W) = frontview::SIZE
static const char* DEFAULT_MODEL = "/usr/share/vitis_ai_library/models/person_cnn/person_cnn.xmodel";

// A tensor buffer in ordinary memory (VART copies it to / from the DPU); the same as in person_test.cpp.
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

// Loads person_cnn.xmodel once; classify() gives the probability of "person" for pictures. One thread at a time.
class PersonDetector {
   public:
    explicit PersonDetector(const std::string& xmodel) {
        graph_ = xir::Graph::deserialize(xmodel);
        const xir::Subgraph* dpu = nullptr;
        int n_dpu = 0;
        for (auto* s : graph_->get_root_subgraph()->children_topological_sort())
            if (s->has_attr("device") && s->get_attr<std::string>("device") == "DPU") { dpu = s; n_dpu++; }
        if (n_dpu != 1) throw std::runtime_error("expected exactly one DPU subgraph in " + xmodel);
        runner_ = vart::Runner::create_runner(dpu, "run");
        const xir::Tensor* in_t = runner_->get_input_tensors()[0];
        const xir::Tensor* out_t = runner_->get_output_tensors()[0];
        const auto in_shape = in_t->get_shape(), out_shape = out_t->get_shape();
        if (in_shape.size() != 4 || in_shape[1] != H || in_shape[2] != W || in_shape[3] != C || out_shape.back() != 2)
            throw std::runtime_error("unexpected tensor shapes (want NHWC [b 48 32 2] -> [b 2])");
        batch_ = in_shape[0];
        in_scale_ = std::ldexp(1.0f, in_t->get_attr<int>("fix_point"));
        out_scale_ = std::ldexp(1.0f, -out_t->get_attr<int>("fix_point"));
        in_ = std::make_unique<HostBuffer>(xir::Tensor::create(in_t->get_name(), in_shape, in_t->get_data_type()));
        out_ = std::make_unique<HostBuffer>(xir::Tensor::create(out_t->get_name(), out_shape, out_t->get_data_type()));
        std::printf("model %s: batch %d, input fix_point %d, output fix_point %d\n", xmodel.c_str(), batch_,
                    in_t->get_attr<int>("fix_point"), out_t->get_attr<int>("fix_point"));
    }

    // pics: n pictures of PIC floats (NCHW) -> p: n probabilities. Returns the DPU time in ms.
    double classify(const float* pics, int n, float* p) {
        double ms = 0;
        for (int i0 = 0; i0 < n; i0 += batch_) {
            int8_t* in = in_->ptr();
            std::fill(in, in + (size_t)batch_ * PIC, 0);
            for (int b = 0; b < batch_ && i0 + b < n; b++) {
                const float* x = pics + (size_t)(i0 + b) * PIC;
                int8_t* q = in + (size_t)b * PIC;
                for (int c = 0; c < C; c++)                 // NCHW -> NHWC, float -> int8
                    for (int h = 0; h < H; h++)
                        for (int w = 0; w < W; w++) {
                            const float v = std::round(x[(c * H + h) * W + w] * in_scale_);
                            q[(h * W + w) * C + c] = (int8_t)std::max(-128.0f, std::min(127.0f, v));
                        }
            }
            const auto t0 = std::chrono::steady_clock::now();
            auto job = runner_->execute_async({in_.get()}, {out_.get()});
            runner_->wait((int)job.first, -1);
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            const int8_t* o = out_->ptr();
            for (int b = 0; b < batch_ && i0 + b < n; b++) {
                const float l0 = o[b * 2] * out_scale_, l1 = o[b * 2 + 1] * out_scale_;
                const float m = std::max(l0, l1), e0 = std::exp(l0 - m), e1 = std::exp(l1 - m);
                p[i0 + b] = e1 / (e0 + e1);
            }
        }
        return ms;
    }

   private:
    std::unique_ptr<xir::Graph> graph_;
    std::unique_ptr<vart::Runner> runner_;
    std::unique_ptr<HostBuffer> in_, out_;
    int batch_ = 1;
    float in_scale_ = 1, out_scale_ = 1;
};

static volatile std::sig_atomic_t g_stop = 0;
static void on_signal(int) { g_stop = 1; }

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // line by line, also in "docker logs" (no terminal there)
    const std::string model = argc > 1 ? argv[1] : DEFAULT_MODEL;
    const std::string path = argc > 2 ? argv[2] : person_protocol::CONTAINER_PATH;
    std::unique_ptr<PersonDetector> det;
    try {
        det = std::make_unique<PersonDetector>(model);
    } catch (const std::exception& e) {
        std::printf("cannot load the model: %s\n", e.what());
        return 1;
    }
    struct sigaction sa {};
    sa.sa_handler = on_signal;                  // no SA_RESTART: accept() / recv() return, so Ctrl+C really stops
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    // the socket file in the shared folder. Removed first (left over from a crash), readable and writable by all,
    // so lidar_scan3d on the board can connect whatever user it runs as.
    const int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) { std::printf("socket path too long\n"); return 1; }
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path.c_str());
    unlink(path.c_str());
    if (srv < 0 || bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 2) != 0) {
        std::printf("cannot open the socket %s\n", path.c_str());
        return 1;
    }
    chmod(path.c_str(), 0666);
    std::printf("person_server ready on %s (Ctrl+C to stop)\n", path.c_str());

    std::vector<float> pics, probs;
    while (!g_stop) {
        const int fd = accept(srv, nullptr, nullptr);       // one client at a time: lidar_scan3d
        if (fd < 0) continue;
        std::printf("lidar_scan3d connected\n");
        long requests = 0, pictures = 0;
        double dpu_ms = 0;
        auto t_report = std::chrono::steady_clock::now();
        while (!g_stop) {
            uint32_t head[2];
            if (!person_protocol::recv_all(fd, head, sizeof(head))) break;
            if (head[0] != person_protocol::MAGIC || head[1] > person_protocol::MAX_COUNT) {
                std::printf("bad request (magic %08x, count %u): closing\n", head[0], head[1]);
                break;
            }
            const int n = (int)head[1];
            pics.resize((size_t)n * PIC);
            probs.assign(n, 0.0f);
            if (n > 0 && !person_protocol::recv_all(fd, pics.data(), pics.size() * sizeof(float))) break;
            if (n > 0) dpu_ms += det->classify(pics.data(), n, probs.data());
            const uint32_t reply[2] = {person_protocol::MAGIC, (uint32_t)n};
            if (!person_protocol::send_all(fd, reply, sizeof(reply)) ||
                (n > 0 && !person_protocol::send_all(fd, probs.data(), probs.size() * sizeof(float))))
                break;
            requests++;
            pictures += n;
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - t_report).count() >= 5.0) {     // a line every 5 s
                std::printf("%ld updates, %ld objects classified, DPU %.3f ms per object\n", requests, pictures,
                            pictures ? dpu_ms / pictures : 0.0);
                std::fflush(stdout);
                t_report = now;
            }
        }
        close(fd);
        std::printf("lidar_scan3d disconnected (%ld updates, %ld objects)\n", requests, pictures);
    }
    close(srv);
    unlink(path.c_str());
    return 0;
}
