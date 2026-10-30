"""
train.py - trains PersonNet on the front-view pictures.

  python train.py --train synthetic_train.npz --val synthetic_val.npz [--real real_test.npz] [--epochs 25]
  fine-tuning on real data (files joined with commas; no --val: the LAST epoch is kept, nothing is picked by
  looking at the test set):
  python train.py --init person_cnn.pt --train real1.npz,real2.npz --mix synth_mix.npz --lr 3e-4 --epochs 10 \
                  --real real3.npz --out person_cnn_ft

Saves the model as <out>.pt (state_dict) and <out>.onnx: with --val the best by F1 on it, else the last epoch.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PersonNet


def load(paths):
    """one .npz, or several joined with commas"""
    X, y = [], []
    for path in paths.split(","):
        d = np.load(path.strip())
        X.append(d["X"].astype(np.float32)); y.append(d["y"].astype(np.int64))
    return torch.from_numpy(np.concatenate(X)), torch.from_numpy(np.concatenate(y))


def augment(x):
    """what the scanner varies: mirror image, a little sideways shift, missing points (a sparser scan)"""
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    shift = int(torch.randint(-2, 3, (1,)))
    x = torch.roll(x, shifts=shift, dims=3)
    keep = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) > 0.15).float()
    return x * keep                                         # drops 15 % of the cells (both channels)


@torch.no_grad()
def evaluate(model, X, y, dev, bs=512):
    model.eval()
    p = torch.cat([F.softmax(model(X[i:i + bs].to(dev)), 1)[:, 1].cpu() for i in range(0, len(X), bs)])
    pred = (p > 0.5).long()
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    acc = (tp + tn) / max(1, len(y)); rec = tp / max(1, tp + fn); prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return dict(acc=acc, recall=rec, precision=prec, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", default=None, help="pick the best epoch on this; without it the last epoch is kept")
    ap.add_argument("--real", default=None, help="real clusters, only to report how it does on the real thing")
    ap.add_argument("--mix", default=None, help="fine-tuning: also some of these (synthetic) samples")
    ap.add_argument("--init", default=None, help="start from these weights (fine-tuning)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", default="person_cnn")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    Xtr, ytr = load(a.train)
    if a.mix:                                               # keep some synthetic data so nothing is forgotten
        Xm, ym = load(a.mix)
        k = torch.randperm(len(ym))[: 2 * len(ytr)]
        Xtr, ytr = torch.cat([Xtr, Xm[k]]), torch.cat([ytr, ym[k]])
    Xva, yva = load(a.val) if a.val else (None, None)
    print(f"device {dev}; train {len(ytr)} ({int(ytr.sum())} people)"
          + (f", validation {len(yva)} ({int(yva.sum())} people)" if a.val else ", no validation set: the last epoch is kept"))

    model = PersonNet().to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    n_pos = int(ytr.sum()); n_neg = len(ytr) - n_pos
    weight = torch.tensor([1.0, n_neg / max(1, n_pos)], device=dev)   # people are fewer: count them more
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    best = -1.0
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(ytr))
        total = 0.0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            x, y = augment(Xtr[idx].to(dev)), ytr[idx].to(dev)
            loss = F.cross_entropy(model(x), y, weight=weight)
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss) * len(idx)
        sched.step()
        if a.val:
            m, _ = evaluate(model, Xva, yva, dev)
            mark = ""
            if m["f1"] > best:
                best = m["f1"]
                torch.save(model.state_dict(), a.out + ".pt")
                mark = "  <- best, saved"
            print(f"epoch {ep + 1:2d}/{a.epochs}  loss {total / len(perm):.3f}  val acc {m['acc']:.3f}  "
                  f"person recall {m['recall']:.3f}  precision {m['precision']:.3f}  ({time.time() - t0:.1f} s){mark}")
        else:
            m, _ = evaluate(model, Xtr, ytr, dev)
            torch.save(model.state_dict(), a.out + ".pt")
            print(f"epoch {ep + 1:2d}/{a.epochs}  loss {total / len(perm):.3f}  train acc {m['acc']:.3f}  "
                  f"person recall {m['recall']:.3f}  ({time.time() - t0:.1f} s)")

    model.load_state_dict(torch.load(a.out + ".pt", map_location=dev))
    if a.val:
        m, _ = evaluate(model, Xva, yva, dev)
        print(f"\nBEST on validation: acc {m['acc']:.3f}, person recall {m['recall']:.3f}, precision {m['precision']:.3f}"
              f"   (people found {m['tp']}, missed {m['fn']}; things called people {m['fp']}, right {m['tn']})")
    if a.real:
        for path in a.real.split(","):
            Xr, yr = load(path)
            mr, pr = evaluate(model, Xr, yr, dev)
            print(f"REAL {path}: acc {mr['acc']:.3f}  (people found {mr['tp']}, missed {mr['fn']}; "
                  f"things called people {mr['fp']}, right {mr['tn']})")
    model.eval().cpu()
    try:                                                    # ONNX is only a convenience; the .pt is what Vitis AI needs
        torch.onnx.export(model, torch.zeros(1, 2, 48, 32), a.out + ".onnx", input_names=["frontview"],
                          output_names=["logits"], opset_version=13, dynamo=False)
        print(f"saved {a.out}.pt and {a.out}.onnx")
    except Exception as e:
        print(f"saved {a.out}.pt (ONNX export skipped: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
