"""Evaluate every PersonNet version (float, numpy - no torch needed) on every dataset.
Writes analysis/results/model_eval.csv and analysis/results/p_<model>_<set>.npy.
Run from the repo root:  python3 analysis/evaluate_models.py
"""
import sys, os, csv, numpy as np
sys.path.insert(0, 'training/scripts')
from npnet import Net

MODELS = {
    'v0_sentetik': 'models/pytorch/person_cnn_v0_synthetic.pt',
    'ft1':         'models/pytorch/person_cnn_ft1.pt',
    'ft2':         'models/pytorch/person_cnn_ft2.pt',
    'model3_ft3':  'models/pytorch/person_cnn_ft3_model3.pt',
    'model4_ft4':  'models/pytorch/person_cnn_ft4_model4.pt',
}
D = 'data/datasets/'
SETS = {   # name: list of npz files (concatenated)
    'real3 (eski montaj, hic egitilmedi)':     [D+'gercek/real3.npz'],
    'TEST oda 0.8 m (ft4 egitiminde var)':     [D+'yeni_0.8m/new_test_insan1.npz', D+'yeni_0.8m/new_test_bos1.npz', D+'yeni_0.8m/new_test_bos2.npz'],
    'insan1 (kullanici) + bos1':               [D+'yeni_0.8m/new_insan1_user.npz', D+'yeni_0.8m/new_test_bos1.npz'],
    'tepe1 (1.6 m raf)':                       [D+'gercek/tepe1.npz'],
    'zor negatifler (sandalye, yanlis)':       [D+'zor_ornekler/hard_sandalye.npz', D+'zor_ornekler/hard_yanlis1_a.npz', D+'zor_ornekler/hard_yanlis1_b.npz', D+'zor_ornekler/tepe_sandalye.npz'],
    'sentetik val':                            [D+'sentetik/syn_val.npz'],
}
TH = 0.75
os.makedirs('analysis/results', exist_ok=True)

def load(files):
    X, y = [], []
    for f in files:
        d = np.load(f); X.append(d['X']); y.append(d['y'])
    return np.concatenate(X), np.concatenate(y)

rows = []
data = {s: load(f) for s, f in SETS.items()}
for m, path in MODELS.items():
    net = Net(path)
    for s, (X, y) in data.items():
        p = np.concatenate([net.prob(X[i:i+256]) for i in range(0, len(X), 256)])
        np.save(f'analysis/results/p_{m}_{list(SETS).index(s)}.npy', p)
        tp = int(((p > TH) & (y == 1)).sum()); fp = int(((p > TH) & (y == 0)).sum())
        P, N = int((y == 1).sum()), int((y == 0).sum())
        rows.append(dict(model=m, set=s, people=P, objects=N, found=tp, false_alarms=fp,
                         recall=round(tp / P, 4) if P else '', fa_rate=round(fp / N, 4) if N else ''))
        print(f'{m:12s} {s:40s} people {tp}/{P}  false alarms {fp}/{N}')
with open('analysis/results/model_eval.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
