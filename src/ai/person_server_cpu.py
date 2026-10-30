#!/usr/bin/env python3
# person_server_cpu.py - person_server WITHOUT the DPU and WITHOUT Docker: PersonNet (ft3, float) in numpy on the
# board's ARM CPU. Same socket and same protocol as person_server.cpp (person_protocol.hpp), so lidar_scan3d does
# not change. Run on the board (no xmutil loadapp, no docker needed):
#   python3 ~/lidar/ai/person_server_cpu.py &
# Needs ~/lidar/ai/person_ft3.npz next to it. Ctrl+C / kill stops it.
import os, socket, struct, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'person_ft3.npz')
PATH = sys.argv[2] if len(sys.argv) > 2 else '/home/ubuntu/lidar/ai/person.sock'
MAGIC, MAX_COUNT, PIC = 0x54454E50, 256, 2 * 48 * 32

sd = {k: v.astype(np.float32) for k, v in np.load(WEIGHTS).items()}


def conv_bn_relu(x, c, b):                    # 3x3 conv, pad 1, no bias + BatchNorm (eval) + ReLU
    w = sd['features.%d.weight' % c]
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.stack([xp[:, :, i:i + H, j:j + W] for i in range(3) for j in range(3)], 2)   # N,C,9,H,W
    y = np.tensordot(cols, w.reshape(w.shape[0], C, 9), axes=([1, 2], [1, 2]))            # N,H,W,O
    p = 'features.%d.' % b
    scale = sd[p + 'weight'] / np.sqrt(sd[p + 'running_var'] + 1e-5)
    y = (y - sd[p + 'running_mean']) * scale + sd[p + 'bias']
    return np.maximum(y, 0).transpose(0, 3, 1, 2)


def prob(X):                                  # X (n,2,48,32) float32 -> p(person) (n,)
    x = X
    for i, (c, b) in enumerate([(0, 1), (4, 5), (8, 9), (12, 13)]):
        x = conv_bn_relu(x, c, b)
        if i < 3:
            N, C, H, W = x.shape
            x = x.reshape(N, C, H // 2, 2, W // 2, 2).max((3, 5))
    x = x.reshape(len(x), -1)
    x = np.maximum(x @ sd['classifier.1.weight'].T + sd['classifier.1.bias'], 0)
    z = x @ sd['classifier.3.weight'].T + sd['classifier.3.bias']
    e = np.exp(z - z.max(1, keepdims=True))
    return (e[:, 1] / e.sum(1)).astype(np.float32)


def rx(c, n):
    b = bytearray()
    while len(b) < n:
        k = c.recv(n - len(b))
        if not k:
            raise EOFError
        b += k
    return bytes(b)


if __name__ == '__main__':
    try:
        os.unlink(PATH)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(PATH)
    os.chmod(PATH, 0o666)
    srv.listen(2)
    print('person_server ready on %s (CPU, %s)' % (PATH, os.path.basename(WEIGHTS)), flush=True)
    try:
        while True:
            c, _ = srv.accept()
            print('lidar_scan3d connected', flush=True)
            req = pics = 0
            ms = 0.0
            try:
                while True:
                    magic, n = struct.unpack('<II', rx(c, 8))
                    if magic != MAGIC or n > MAX_COUNT:
                        print('bad request (magic %08x, count %d): closing' % (magic, n), flush=True)
                        break
                    p = np.zeros(0, np.float32)
                    if n:
                        X = np.frombuffer(rx(c, n * PIC * 4), np.float32).reshape(n, 2, 48, 32)
                        t0 = time.time()
                        p = prob(X)
                        ms += (time.time() - t0) * 1000
                    c.sendall(struct.pack('<II', MAGIC, n) + p.tobytes())
                    req += 1
                    pics += n
                    if req % 10 == 0:
                        print('%d requests, %d objects, CPU %.1f ms per object' % (req, pics, ms / max(pics, 1)),
                              flush=True)
            except (EOFError, ConnectionError):
                pass
            c.close()
            print('lidar_scan3d disconnected (%d requests, %d objects)' % (req, pics), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        try:
            os.unlink(PATH)
        except FileNotFoundError:
            pass
