"""Draws every graph in figures/graphs/ from the data in this repository.
Run from the repo root after analysis/evaluate_models.py:
    python3 analysis/make_figures.py
Only numpy + matplotlib are needed.
"""
import os, re, csv, glob, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figures/graphs'
os.makedirs(OUT, exist_ok=True)

# reference categorical palette (fixed order), text and grid tokens
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
    'axes.titlesize': 12, 'font.size': 10, 'legend.frameon': False, 'lines.linewidth': 2,
    'axes.axisbelow': True, 'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
})

def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png'); plt.close(fig); print('wrote', name)

TH = 0.75
SETS = ['real3 (eski montaj, hic egitilmedi)', 'TEST oda 0.8 m (ft4 egitiminde var)',
        'insan1 (kullanici) + bos1', 'tepe1 (1.6 m raf)', 'zor negatifler (sandalye, yanlis)', 'sentetik val']
MODELS = ['v0_sentetik', 'ft1', 'ft2', 'model3_ft3', 'model4_ft4']
MLAB = {'v0_sentetik': 'v0 (sentetik)', 'ft1': 'ft1', 'ft2': 'ft2', 'model3_ft3': 'Model 3', 'model4_ft4': 'Model 4'}

def labels(si):
    D = 'data/datasets/'
    files = {0: [D+'gercek/real3.npz'],
             1: [D+'yeni_0.8m/new_test_insan1.npz', D+'yeni_0.8m/new_test_bos1.npz', D+'yeni_0.8m/new_test_bos2.npz'],
             2: [D+'yeni_0.8m/new_insan1_user.npz', D+'yeni_0.8m/new_test_bos1.npz'],
             3: [D+'gercek/tepe1.npz'],
             4: [D+'zor_ornekler/hard_sandalye.npz', D+'zor_ornekler/hard_yanlis1_a.npz', D+'zor_ornekler/hard_yanlis1_b.npz', D+'zor_ornekler/tepe_sandalye.npz'],
             5: [D+'sentetik/syn_val.npz']}[si]
    return np.concatenate([np.load(f)['y'] for f in files])

P = {(m, s): np.load(f'analysis/results/p_{m}_{s}.npy') for m in MODELS for s in range(6)}
Y = {s: labels(s) for s in range(6)}

# 1 ---- model versions: people found and false alarms on the key sets -------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
key = [0, 1, 2, 3]
short = ['real3\n(hiç eğitilmedi)', 'TEST oda 0.8 m\n(ft4 eğitiminde)', 'insan1 + bos1\n(0.8 m)', 'tepe1\n(1.6 m raf)']
w = 0.16
for k, m in enumerate(MODELS):
    rec = [100 * ((P[m, s] > TH) & (Y[s] == 1)).sum() / (Y[s] == 1).sum() for s in key]
    fa = [100 * ((P[m, s] > TH) & (Y[s] == 0)).sum() / (Y[s] == 0).sum() for s in key]
    x = np.arange(len(key)) + (k - 2) * (w + 0.01)
    axs[0].bar(x, rec, w, color=C[k], label=MLAB[m])
    axs[1].bar(x, fa, w, color=C[k], label=MLAB[m])
for ax, t, yl in ((axs[0], 'Bulunan insan oranı (yüksek = iyi)', '%'), (axs[1], 'Yanlış alarm oranı (düşük = iyi)', '%')):
    ax.set_xticks(np.arange(len(key))); ax.set_xticklabels(short); ax.set_title(t, loc='left'); ax.set_ylabel(yl)
    ax.grid(axis='x', visible=False)
axs[0].set_ylim(50, 102); axs[0].legend(ncol=5, loc='lower left', bbox_to_anchor=(0, -0.32))
fig.suptitle(f'PersonNet sürümleri, float, eşik p > {TH}', x=0.01, y=1.03, ha='left', fontweight='bold')
save(fig, '01_model_surumleri_karsilastirma')

# 2 ---- Model 3 vs Model 4: counts table as a chart -------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
names = ['real3', 'TEST oda', 'insan1+bos1', 'tepe1', 'zor negatif']
for k, m in enumerate(['model3_ft3', 'model4_ft4']):
    miss = [int(((P[m, s] <= TH) & (Y[s] == 1)).sum()) for s in range(5)]
    fa = [int(((P[m, s] > TH) & (Y[s] == 0)).sum()) for s in range(5)]
    x = np.arange(5) + (k - 0.5) * 0.36
    b1 = axs[0].bar(x, miss, 0.34, color=C[k], label=MLAB[m])
    b2 = axs[1].bar(x, fa, 0.34, color=C[k], label=MLAB[m])
    axs[0].bar_label(b1, padding=2, color=INK2, fontsize=9); axs[1].bar_label(b2, padding=2, color=INK2, fontsize=9)
for ax, t in ((axs[0], 'Kaçırılan insan sayısı'), (axs[1], 'Yanlış alarm sayısı')):
    ax.set_xticks(range(5)); ax.set_xticklabels(names); ax.set_title(t, loc='left'); ax.grid(axis='x', visible=False)
axs[0].legend()
fig.suptitle('Model 3 → Model 4 (float, eşik 0.75)', x=0.01, y=1.03, ha='left', fontweight='bold')
save(fig, '02_model3_vs_model4_hata_sayilari')

# 3 ---- threshold curves ------------------------------------------------------------------
ths = np.linspace(0.05, 0.99, 95)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, s, title in ((axs[0], 0, 'real3 (eski montaj, hiç eğitilmedi)'), (axs[1], 1, 'TEST oda 0.8 m')):
    for k, m in enumerate(['model3_ft3', 'model4_ft4']):
        y, p = Y[s], P[m, s]
        rec = [100 * ((p > t) & (y == 1)).sum() / (y == 1).sum() for t in ths]
        fa = [100 * ((p > t) & (y == 0)).sum() / (y == 0).sum() for t in ths]
        ax.plot(ths, rec, color=C[k], label=f'{MLAB[m]}: bulunan insan')
        ax.plot(ths, fa, color=C[k], ls='--', label=f'{MLAB[m]}: yanlış alarm')
    ax.axvline(TH, color=INK2, lw=1, ls=':'); ax.text(TH + 0.01, 50, 'kullanılan eşik 0.75', color=INK2, fontsize=9)
    ax.set_title(title, loc='left'); ax.set_xlabel('eşik (p)')
axs[0].set_ylabel('%'); axs[1].legend(loc='center left')
save(fig, '03_esik_egrileri')

# 4 ---- ROC curves ------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, s, title in ((axs[0], 0, 'real3'), (axs[1], 1, 'TEST oda 0.8 m')):
    for k, m in enumerate(MODELS):
        y, p = Y[s], P[m, s]
        t = np.r_[1.01, np.sort(np.unique(p))[::-1], -0.01]
        tpr = [((p > x) & (y == 1)).sum() / (y == 1).sum() for x in t]
        fpr = [((p > x) & (y == 0)).sum() / (y == 0).sum() for x in t]
        auc = np.trapezoid(tpr, fpr)
        ax.plot(fpr, tpr, color=C[k], lw=1.8, label=f'{MLAB[m]}  AUC {auc:.3f}')
    ax.set_xlim(-0.01, 0.4); ax.set_ylim(0.5, 1.01); ax.set_title(f'ROC – {title}', loc='left')
    ax.set_xlabel('yanlış alarm oranı (FPR)'); ax.set_ylabel('bulunan insan oranı (TPR)'); ax.legend(loc='lower right', fontsize=9)
save(fig, '04_roc_egrileri')

# 5 ---- p distributions persons vs others --------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
bins = np.linspace(0, 1, 26)
for ax, m in zip(axs, ['model3_ft3', 'model4_ft4']):
    p = np.concatenate([P[m, s] for s in (0, 1)]); y = np.concatenate([Y[s] for s in (0, 1)])
    ax.hist(p[y == 0], bins, color=C[1], alpha=0.85, label='insan değil', edgecolor=SURF, linewidth=1)
    ax.hist(p[y == 1], bins, color=C[0], alpha=0.85, label='insan', edgecolor=SURF, linewidth=1)
    ax.axvline(TH, color=INK2, lw=1, ls=':'); ax.set_yscale('log'); ax.set_title(f'{MLAB[m]} – p(insan) dağılımı (real3 + TEST)', loc='left')
    ax.set_xlabel('p(insan)'); ax.grid(axis='x', visible=False)
axs[0].set_ylabel('nesne sayısı (log)'); axs[0].legend()
save(fig, '05_olasilik_dagilimi')

# 6 ---- int8 (DPU) vs float -------------------------------------------------------------
def load_pdpu(f):
    a = np.loadtxt(f); return a[:, 1].astype(int), a[:, 2], a[:, 3]   # idx y p_float p_dpu
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for k, (f, lab) in enumerate((('data/results/p_dpu_model3_real3_b1024.txt', 'Model 3'),
                              ('data/results/p_dpu_model4_real3_b1024.txt', 'Model 4'))):
    y, pf, pd = load_pdpu(f)
    axs[0].scatter(pf[y == 0], pd[y == 0], s=16, color=C[k], marker='o', alpha=0.6, edgecolor=SURF, linewidth=0.6, label=f'{lab}: insan değil')
    axs[0].scatter(pf[y == 1], pd[y == 1], s=26, color=C[k], marker='^', edgecolor=SURF, linewidth=0.6, label=f'{lab}: insan')
    hi = pd[pd > 0.5]
    lv, cnt = np.unique(np.round(hi, 4), return_counts=True)
    axs[1].scatter(lv, cnt + (k - 0.5) * 0.15, s=30, color=C[k], marker='o^'[k], label=f'{lab}: p>0.5 bölgesinde {len(lv)} farklı değer')
axs[0].plot([0, 1], [0, 1], color=INK2, lw=1, ls=':')
axs[0].axhline(TH, color=INK2, lw=0.8, ls='--'); axs[0].axvline(TH, color=INK2, lw=0.8, ls='--')
axs[0].set_xlabel('p float (PC, PyTorch)'); axs[0].set_ylabel('p int8 (kartta, DPU B1024)')
axs[0].set_title('DPU int8 çıktısı vs float (real3, 234 nesne)', loc='left'); axs[0].legend(fontsize=8)
axs[1].set_xlim(0.5, 1.01); axs[1].set_xlabel('p int8 değeri (yalnız > 0.5)'); axs[1].set_ylabel('kaç nesne bu değeri aldı')
axs[1].set_title('int8 çıktı ayrık seviyelerde (0.6225, 0.7311, 0.7773 …)', loc='left'); axs[1].legend(fontsize=9)
for v in (0.6225, 0.7311, 0.7773): axs[1].axvline(v, color=GRID, lw=1, zorder=0)
axs[1].axvline(TH, color=INK2, ls=':', lw=1)
save(fig, '06_dpu_int8_vs_float')

# 7 ---- X2 vs G6: specs -----------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
lab = ['YDLIDAR X2', 'YDLIDAR G6']
for ax, vals, t, unit, fmt in (
        (axs[0], [3000, 18000], 'Ölçüm hızı (örnek/s, datasheet)', 'örnek/s', '{:,.0f}'),
        (axs[1], [8, 25], 'Menzil (datasheet)', 'm', '{:.0f} m'),
        (axs[2], [8, 16], 'Kodda kullanılan MAX_R', 'm', '{:.0f} m')):
    b = ax.bar(lab, vals, 0.5, color=[C[0], C[1]]); ax.set_title(t, loc='left'); ax.set_ylabel(unit)
    ax.bar_label(b, labels=[fmt.format(v) for v in vals], padding=2, color=INK2); ax.grid(axis='x', visible=False)
fig.suptitle('X2 → G6 sensör karşılaştırması', x=0.01, y=1.03, ha='left', fontweight='bold')
save(fig, '07_x2_vs_g6_ozellikler')

# 8 ---- angular step and point spacing vs distance -----------------------------------------
d = np.linspace(0.25, 8, 200)
cases = [('X2, ölçülen (≈250 örnek/tur, 10.5 Hz → ~1.44°)', 360 / 250, C[0], '-'),
         ('X2, datasheet (7 Hz → 0.84°)', 0.84, C[0], '--'),
         ('G6 ham, 12 Hz (18000/12 → 0.24°)', 360 * 12 / 18000, C[1], '-'),
         ('G6 inceltilmiş (≤400 örnek, 180° pencere → ~0.48°)', 0.48, C[2], '-'),
         ('G6 ham, 5 Hz (0.10°)', 360 * 5 / 18000, C[1], ':')]
fig, ax = plt.subplots(figsize=(9, 4.6))
for name, deg, col, ls in cases:
    ax.plot(d, 100 * d * np.radians(deg), color=col, ls=ls, label=name)
ax.axhspan(15, 20, color=GRID, alpha=0.6, zorder=0); ax.text(0.4, 16.2, 'bacak genişliği ~15–20 cm', color=INK2, fontsize=9)
ax.set_xlabel('mesafe (m)'); ax.set_ylabel('iki nokta arası (cm)'); ax.set_ylim(0, 22)
ax.set_title('Yatay nokta aralığı – mesafeye göre', loc='left'); ax.legend(fontsize=9, loc='center left', bbox_to_anchor=(1.01, 0.5))
save(fig, '08_acisal_cozunurluk_mesafe')

# 9 ---- samples per turn vs scan speed (G6) ------------------------------------------------
hz = np.arange(5, 12.5, 0.5)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hz, 18000 / hz, color=C[1], label='G6: örnek / tur (18000 / hz)')
ax.plot(hz, np.minimum(400, 18000 / hz * 180 / 360), color=C[2], label='PL\'ye giden (180° pencere, ≤ THIN_TARGET 400)')
ax.axhline(512, color=INK2, ls=':', lw=1); ax.text(5.1, 530, 'lidar_filter IP sınırı LF_MAX_N = 512', color=INK2, fontsize=9)
ax.axhline(250, color=C[0], ls='--', lw=1.5, label='X2: ~250 örnek / tur')
ax.set_xlabel('tarama hızı hz= (tur/s)'); ax.set_ylabel('örnek'); ax.set_yscale('log')
ax.set_title('G6: tur başına örnek ve inceltme (thin_turn)', loc='left'); ax.legend(fontsize=9)
save(fig, '09_g6_ornek_sayisi_inceltme')

# 10 ---- timing --------------------------------------------------------------------------
items = [('PersonNet / nesne (DPU B1024)', 0.174), ('PersonNet / nesne (DPU B4096, eski)', 0.149),
         ('PL filtre + geometri / tur', 0.51), ('Bir lidar turu (X2, 10.5 Hz)', 95),
         ('Harita güncelleme (CPU) min', 80), ('Harita güncelleme (CPU) max', 200), ('Bir tilt sweep (X2)', 7000)]
fig, ax = plt.subplots(figsize=(9, 3.8))
b = ax.barh([i[0] for i in items][::-1], [i[1] for i in items][::-1], 0.55,
            color=[C[0], C[0], C[2], C[3], C[1], C[1], C[6]][::-1])
ax.set_xscale('log'); ax.set_xlabel('süre (ms, log ölçek)'); ax.grid(axis='y', visible=False)
ax.bar_label(b, labels=[f'{v:g} ms' for v in [i[1] for i in items][::-1]], padding=3, color=INK2, fontsize=9)
ax.set_title('Zamanlama: PL ve DPU, işlem zinciri içinde çok küçük', loc='left')
save(fig, '10_zamanlama')

# 11 ---- PL resources -----------------------------------------------------------------------
res = [('LUT', 54624, 47), ('Flip-flop', 71575, 31), ('BRAM', 107.5, 75), ('DSP', 273, 22)]
fig, ax = plt.subplots(figsize=(8, 3))
ax.barh([r[0] for r in res][::-1], [100] * 4, 0.5, color=GRID)
b = ax.barh([r[0] for r in res][::-1], [r[2] for r in res][::-1], 0.5, color=C[0])
ax.bar_label(b, labels=[f'{r[2]} %  ({r[1]:,})' for r in res][::-1], padding=4, color=INK2)
ax.set_xlim(0, 115); ax.set_xlabel('% (K26 SOM)'); ax.grid(axis='y', visible=False)
ax.set_title('lidar-b1024 PL kaynak kullanımı (DPU B1024 + lidar_filter), WNS +0.003 ns', loc='left')
save(fig, '11_pl_kaynaklari')

# 12 ---- sweep logs: duration and points per sweep for every test run -----------------------
def parse_log(f):
    t, pts, obj, hum = [], [], [], []
    for line in open(f):
        m = re.match(r'sweep (\d+) time (\d+) points (\d+) objects (\d+) ground \S+ human (\d+)', line)
        if m: t.append(int(m[2])); pts.append(int(m[3])); obj.append(int(m[4])); hum.append(int(m[5]))
    return np.array(t), np.array(pts), np.array(obj), np.array(hum)
runs = sorted(glob.glob('data/sweep_dumps/*/*.log.txt'))
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4))
summary = []
for k, f in enumerate(runs):
    t, pts, obj, hum = parse_log(f)
    if len(t) < 3: continue
    name = f.split('/')[2] + ('' if f.endswith('/t.log.txt') else '/' + os.path.basename(f).split('.')[0])
    dt = np.diff(t)
    summary.append((name, len(t), np.median(dt), np.median(pts[1:]), np.median(obj[1:]), int((hum > 0).sum())))
names = [s[0] for s in summary]
b = axs[0].bar(names, [s[2] for s in summary], 0.6, color=C[0]); axs[0].bar_label(b, fmt='%.0f s', padding=2, color=INK2, fontsize=8)
axs[0].set_title('Sweep süresi (medyan)', loc='left'); axs[0].set_ylabel('s')
b = axs[1].bar(names, [s[3] for s in summary], 0.6, color=C[2]); axs[1].bar_label(b, fmt='%.0f', padding=2, color=INK2, fontsize=8)
axs[1].set_title('Sweep başına 3D nokta (medyan)', loc='left')
for ax in axs: ax.tick_params(axis='x', rotation=35); ax.grid(axis='x', visible=False)
fig.suptitle('Kayıtlı test koşuları (data/sweep_dumps)', x=0.01, y=1.03, ha='left', fontweight='bold')
save(fig, '12_test_kosulari_sweep')
with open('analysis/results/sweep_runs_summary.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['run', 'sweeps', 'median_sweep_s', 'median_points', 'median_objects', 'sweeps_with_human'])
    for s in summary: w.writerow([s[0], s[1], round(s[2], 1), int(s[3]), int(s[4]), s[5]])

# 13 ---- arms-open test (kol.log): width and p of the person over the sweeps ------------------
def objects(f):
    out = []; sw = 0
    for line in open(f):
        if line.startswith('sweep'): sw = int(line.split()[1])
        elif line.startswith('obj'):
            q = line.split(); out.append((sw, float(q[3]), float(q[8]), max(float(q[9]), float(q[10])), int(q[11]), float(q[12])))
    return np.array(out)
o = objects('data/results/kollar_acik_testi_kol.log.txt')
o = o[o[:, 5] >= 0]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
hum = o[:, 5] > TH
axs[0].scatter(o[~hum, 3], o[~hum, 2], s=18, color=C[1], alpha=0.7, label='diğer nesneler')
axs[0].scatter(o[hum, 3], o[hum, 2], s=40, color=C[0], marker='^', label=f'insan (p > {TH})')
axs[0].axvline(1.2, color=INK2, ls=':', lw=1); axs[0].text(1.22, 1.3, 'eski genişlik sınırı 1.2 m\n(kollar açıkken insanı eliyordu)', color=INK2, fontsize=8)
axs[0].set_xlabel('genişlik (m, en büyük yatay boyut)'); axs[0].set_ylabel('yükseklik (m)')
axs[0].set_title('Kollar açık testi: nesne boyutları', loc='left'); axs[0].legend(fontsize=9)
axs[1].scatter(o[:, 0], o[:, 5], s=18, c=np.where(hum, C[0], C[1]))
axs[1].axhline(TH, color=INK2, ls=':', lw=1); axs[1].set_xlabel('sweep'); axs[1].set_ylabel('p(insan)')
axs[1].set_title('Kollar açık testi: sweep başına p', loc='left')
save(fig, '13_kollar_acik_testi')

# 14 ---- training data composition ------------------------------------------------------------
comp = []
for f in sorted(glob.glob('data/datasets/*/*.npz')):
    d = np.load(f); y = d['y'] if 'y' in d.files else (d['lab'] == 1).astype(int)
    comp.append((f.split('/')[2] + '/' + os.path.basename(f)[:-4], int((y == 1).sum()), int((y == 0).sum())))
comp = [c for c in comp if 'syn_' not in c[0] and 'canli' not in c[0] and not c[0].endswith('/test2')]
fig, ax = plt.subplots(figsize=(10, 6))
nm = [c[0] for c in comp][::-1]
ax.barh(nm, [c[1] for c in comp][::-1], 0.6, color=C[0], label='insan')
ax.barh(nm, [c[2] for c in comp][::-1], 0.6, left=[c[1] for c in comp][::-1], color=C[1], label='insan değil', edgecolor=SURF, linewidth=2)
for i, c in enumerate(comp[::-1]): ax.text(c[1] + c[2] + 8, i, f'{c[1]} / {c[2]}', va='center', color=INK2, fontsize=8)
ax.set_xlabel('ön-görünüm resmi (2×48×32)'); ax.grid(axis='y', visible=False); ax.legend(loc='lower right')
ax.set_title('Gerçek veri setleri (sentetik hariç: syn_train 7420, syn_val 1559)', loc='left')
save(fig, '14_veri_setleri')

# 15 ---- sample front-view pictures -------------------------------------------------------------
d = np.load('data/datasets/gercek/real3.npz'); X, y = d['X'], d['y']
p4 = P['model4_ft4', 0]
pick = list(np.where(y == 1)[0][:6]) + list(np.where(y == 0)[0][::30][:6])
fig, axs = plt.subplots(2, 12, figsize=(14, 4.2))
for j, i in enumerate(pick):
    axs[0, j].imshow(X[i, 0][::-1], cmap='Greys', vmin=0, vmax=1, aspect='equal')
    axs[1, j].imshow(np.where(X[i, 0] > 0, X[i, 1], np.nan)[::-1], cmap='RdBu', vmin=-1, vmax=1, aspect='equal')
    axs[0, j].set_title(('insan' if y[i] else 'diğer') + f'\np={p4[i]:.2f}', fontsize=8, fontweight='normal')
    for a in axs[:, j]: a.set_xticks([]); a.set_yticks([]); a.grid(False)
axs[0, 0].set_ylabel('kanal 0\ndoluluk', fontsize=8); axs[1, 0].set_ylabel('kanal 1\nderinlik', fontsize=8)
fig.suptitle('PersonNet girişi: ön-görünüm resmi (32 sütun × 48 satır, 5 cm hücre) – real3 örnekleri, Model 4 p', x=0.01, y=1.03, ha='left', fontweight='bold')
save(fig, '15_onden_gorunum_ornekleri')

# 16 ---- 3D map renders from sweep dumps -------------------------------------------------------
def read_ply(f):
    with open(f) as fh:
        n = 0
        for line in fh:
            if line.startswith('element vertex'): n = int(line.split()[2])
            if line.startswith('end_header'): break
        a = np.loadtxt(fh, max_rows=n, usecols=(0, 1, 2, 3, 4, 5))
    return a
for run in ('test8', 't_filt'):
    a = read_ply(f'data/sweep_dumps/{run}/t.ply')
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    col = a[:, 3:6] / 255.0
    axs[0].scatter(a[:, 1], a[:, 0], s=0.6, c=col); axs[0].set_aspect('equal'); axs[0].invert_xaxis()
    axs[0].set_xlabel('y (m, sol +)'); axs[0].set_ylabel('x (m, ileri)'); axs[0].set_title('Üstten görünüm', loc='left')
    axs[1].scatter(a[:, 0], a[:, 2], s=0.6, c=col); axs[1].set_aspect('equal')
    axs[1].set_xlabel('x (m, ileri)'); axs[1].set_ylabel('z (m, yukarı)'); axs[1].set_title('Yandan görünüm', loc='left')
    fig.suptitle(f'3D harita – {run}/t.ply ({len(a):,} nokta, renk = nesne)', x=0.01, y=1.03, ha='left', fontweight='bold')
    save(fig, f'16_harita_{run}')
