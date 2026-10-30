"""
quantize_compile.py (model 4, person_cnn_ft4.pt, 2026-10-20) - PersonNet (lidar person / not-person classifier) -> int8 -> .xmodel for OUR DPU.

Run inside the Vitis AI 2.5 docker (xilinx/vitis-ai-cpu:2.5), in this folder:
    conda activate vitis-ai-pytorch
    python quantize_compile.py

It does, in order:
  1. float model check on test_real3.npz, test_test2.npz and test_tepe.npz (must match the probabilities stored in the files)
  2. quant_mode="calib": 800 samples from calib.npz (600 old + 200 from today's setup) -> quantize_result/ (quant config)
  3. quant_mode="test":  int8 accuracy on test_real3.npz, test_test2.npz and test_tepe.npz, then export_xmodel -> quantize_result/PersonNet_int.xmodel
  4. vai_c_xir with arch.json {"fingerprint":"0x101000056010402"} (B1024) -> compiled/person_cnn.xmodel
  5. xdputil xmodel compiled/person_cnn.xmodel -l   (if xdputil exists in this docker)
"""
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F

from model import PersonNet

THRESHOLD = 0.75
DEV = torch.device("cpu")


def load_model():
    m = PersonNet()
    m.load_state_dict(torch.load("person_cnn_ft4.pt", map_location="cpu"))
    return m.eval()


def run(model, X, bs):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(F.softmax(model(torch.from_numpy(X[i:i + bs])), 1)[:, 1].numpy())
    return np.concatenate(out)


def report(name, p, y):
    tp = int(((p > THRESHOLD) & (y == 1)).sum()); fp = int(((p > THRESHOLD) & (y == 0)).sum())
    print(f"{name}: threshold {THRESHOLD}: people found {tp}/{int(y.sum())}, false alarms {fp}/{int((y == 0).sum())}")


def main():
    from pytorch_nndct.apis import torch_quantizer

    calib = np.load("calib.npz")["X"].astype(np.float32)
    tests = []
    for f in ("test_real3.npz", "test_test2.npz", "test_tepe.npz"):
        t = np.load(f)
        tests.append((f, t["X"].astype(np.float32), t["y"], t["p_float"]))
    dummy = torch.zeros(1, 2, 48, 32)

    # 1. float model
    p_float = {}
    for f, Xt, yt, pt in tests:
        p_float[f] = run(load_model(), Xt, 64)
        print(f"[1] {f}: float model, max difference to the stored probabilities: {np.abs(p_float[f] - pt).max():.2e}")
        report("    float", p_float[f], yt)

    # 2. calibration
    q = torch_quantizer("calib", load_model(), (dummy,), output_dir="quantize_result", device=DEV)
    run(q.quant_model, calib, 32)
    q.export_quant_config()
    print("[2] calibration done")

    # 3. int8 test + export (export needs batch size 1)
    q = torch_quantizer("test", load_model(), (dummy,), output_dir="quantize_result", device=DEV)
    for f, Xt, yt, pt in tests:
        p_int8 = run(q.quant_model, Xt, 1)
        report(f"[3] {f}: int8 ", p_int8, yt)
        print(f"    int8 vs float: mean |difference| {np.abs(p_int8 - p_float[f]).mean():.3f}, "
              f"decisions that differ {int(((p_int8 > THRESHOLD) != (p_float[f] > THRESHOLD)).sum())}/{len(yt)}")
    q.export_xmodel(output_dir="quantize_result", deploy_check=False)
    xm = os.path.join("quantize_result", "PersonNet_int.xmodel")
    if not os.path.exists(xm):
        sys.exit(f"{xm} was not written: look at the messages above")

    # 4. compile for our DPU
    subprocess.run(["vai_c_xir", "-x", xm, "-a", "arch.json", "-o", "compiled", "-n", "person_cnn"], check=True)
    print("[4] compiled/person_cnn.xmodel")

    # 5. check
    try:
        subprocess.run(["xdputil", "xmodel", "compiled/person_cnn.xmodel", "-l"], check=False)
    except FileNotFoundError:
        print("[5] xdputil not in this docker: run 'xdputil xmodel person_cnn.xmodel -l' in the board container")


if __name__ == "__main__":
    main()
