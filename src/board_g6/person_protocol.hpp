// person_protocol.hpp - how lidar_scan3d (on the board) and person_server (in the lidar-ai container, next to the
// DPU) talk. One Unix socket in the shared folder ~/lidar/ai (= /lidar/ai in the container), so nothing goes over
// the network and both sides see the same file.
//
//   request : uint32 MAGIC, uint32 count, then count pictures of frontview::SIZE float32 (NCHW, person_frontview.hpp)
//   reply   : uint32 MAGIC, uint32 count, then count float32 = probability of "person" for each picture (0 .. 1)
// All little-endian (both sides are the same ARM). One request per map update carries all objects of that update.
#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

namespace person_protocol {

constexpr uint32_t MAGIC = 0x54454E50;              // "PNET"
constexpr uint32_t MAX_COUNT = 256;                 // more objects than this in one map: the rest are not classified
constexpr const char* BOARD_PATH = "/home/ubuntu/lidar/ai/person.sock";   // as lidar_scan3d sees it
constexpr const char* CONTAINER_PATH = "/lidar/ai/person.sock";           // as person_server sees it (same file)

// write / read exactly n bytes (sockets may move less per call); false = the other side is gone or timed out
inline bool send_all(int fd, const void* p, size_t n)
{
    const char* c = static_cast<const char*>(p);
    while (n > 0) {
        const ssize_t k = ::send(fd, c, n, MSG_NOSIGNAL);       // MSG_NOSIGNAL: no SIGPIPE if the peer is gone
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        c += k;
        n -= (size_t)k;
    }
    return true;
}

inline bool recv_all(int fd, void* p, size_t n)
{
    char* c = static_cast<char*>(p);
    while (n > 0) {
        const ssize_t k = ::recv(fd, c, n, 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return false;
        c += k;
        n -= (size_t)k;
    }
    return true;
}

}  // namespace person_protocol
