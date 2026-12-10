import json, os, re

ROOT = r'D:\UTE\NCKH_2'

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip('\n').splitlines(True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip('\n').splitlines(True)}

DISCONNECT_CELLS = [
    md("## Tự động ngắt GPU khi chạy xong (tiết kiệm đơn vị Colab Pro)\n\nĐặt `AUTO_DISCONNECT = True` khi treo máy chạy qua đêm. Code sẽ chờ đồng bộ Google Drive xong rồi mới ngắt GPU."),
    code("""AUTO_DISCONNECT = False  # đổi thành True khi chạy qua đêm / không ngồi canh

if AUTO_DISCONNECT:
    import time
    from google.colab import drive, runtime
    print('Đang đồng bộ Google Drive trước khi ngắt GPU...')
    time.sleep(15)
    drive.flush_and_unmount()
    time.sleep(5)
    runtime.unassign()"""),
]

SETUP = code("""import os, sys
REPO = '/content/NCKH'
if not os.path.exists(REPO):
    !git clone https://github.com/Duyy1103/NCKH.git {REPO}
else:
    !git -C {REPO} pull
sys.path.insert(0, REPO)
import importlib, common.dcpa_lib as L
importlib.reload(L)
!nvidia-smi -L
print('Thiết bị:', L.DEV)
assert L.DEV == 'cuda', "Chưa bật GPU: Runtime -> Change runtime type -> GPU\"""")

def save(path, cells):
    cells = list(cells) + DISCONNECT_CELLS
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    full = os.path.join(ROOT, path); os.makedirs(os.path.dirname(full), exist_ok=True)
    json.dump(nb, open(full, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for c in cells:
        if c['cell_type'] == 'code':
            s = ''.join(l if not l.lstrip().startswith(('!', '%')) else re.sub(r'\S.*', 'pass', l, count=1) for l in c['source'])
            compile(s, path, 'exec')
    print('OK', path)

# =============================================================================
# 06a — BCP chuẩn (CVPR'23) vs DCPA-Ours + BCP ở 10% nhãn (15.000 iter)
# =============================================================================
save('06_bcp_dcpa/06a_bcp_vs_dcpa_bcp_10pct.ipynb', [
    md("""# Bước 6a — BCP (CVPR 2023) vs DCPA-Ours + BCP (10% nhãn, 15.000 iter)

Kiểm chứng trực tiếp việc kết hợp **Bidirectional Copy-Paste (BCP, CVPR 2023)** với khung **DCPA-Ours** trên cùng backbone `ResNet34` và cùng file chia `split_seed1337.json`:
1. **`final_bcp_resnet34_lab10_seed1337`** — BCP chuẩn CVPR'23 (tiền huấn luyện Copy-Paste 1.500 iter + tự huấn luyện cắt dán **2 chiều Inward + Outward**, trọng số cứng $\\alpha=0.5$ cho vùng nhãn giả, `Dice + 0.5*BCE`, tắt `L_con`).
2. **`final_ours_bcp_lab10_seed1337`** — **`DCPA-Ours + BCP`**: tiền huấn luyện 1.500 iter + cắt dán **2 chiều** của BCP, nâng cấp bằng **trọng số bất định mềm đa nhánh $w_U = \\exp(-\\beta|p_1^T - p_2^T|)$**, **Weak–Strong**, **Decoder bất đối xứng (M3)** và **nhất quán 2 decoder ($L_{con}$)**."""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (`train`, `val`)"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('train', 'val'))"""),
    md("## Bước C. Nạp bộ siêu tham số Optuna của `Ours`"),
    code("""import json
pj = f"{OUT_ROOT}/optuna/best_params.json"
if os.path.exists(pj):
    BEST = json.load(open(pj))['params']; print('Nạp từ Drive:', BEST)
else:
    BEST = dict(lr=0.00022905874726492846, w_max=0.3568664894944872, beta=36.29735792664081,
                T=0.3054587166039511, cutmix_prob=0.7040693945555786)
    print('Dùng bộ tham số Optuna đã chốt:', BEST)"""),
    md("## Bước D. Huấn luyện `BCP + ResNet34` và `DCPA-Ours + BCP` (10% nhãn, 15.000 iter, có auto-resume)"),
    code("""RUN_LIST = [
    ('bcp_resnet34', 'final_bcp_resnet34', dict(lr=2e-4)),
    ('ours_bcp',     'final_ours_bcp',     BEST),
]

for preset, tag, kw in RUN_LIST:
    cfg = L.make_cfg(preset, labeled_ratio=0.10, iters=15000, pretrain_iters=1500, rampup_iters=4000,
                     eval_every=500, save_every=500, **kw)
    run_dir = f"{OUT_ROOT}/{L.run_name(tag, cfg)}"
    print('\\n' + '=' * 70 + f"\\n{run_dir}\\n" + '=' * 70)
    data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
    L.train(cfg, data, run_dir, resume=True)"""),
    md("## Bước E. So sánh nhanh `val Dice` ở 10% nhãn với `DCPA-Ours` (1 chiều) và các mốc trước"),
    code("""L.summarize_runs(OUT_ROOT, 'final_*_lab10_seed1337')"""),
])

# =============================================================================
# 06b — Chạy đủ 5%, 10%, 20% + Đánh giá toàn diện (ISIC Test, PH2, Wilcoxon, AUROC, Cost)
# =============================================================================
save('06_bcp_dcpa/06b_dcpa_bcp_5_10_20_and_eval.ipynb', [
    md("""# Bước 6b — Chạy đủ 5%, 10%, 20% cho BCP & DCPA-Ours+BCP + Đánh giá toàn diện (ISIC Test & PH2)

- Tự bỏ qua mức 10% đã hoàn thành ở `06a`, chỉ chạy tiếp **5%** và **20%** cho `bcp_resnet34` và `ours_bcp`.
- Chấm điểm đầy đủ trên **ISIC Test (1.000 ảnh)** và **PH2 (200 ảnh)**:
  1. **6 metric:** `Dice, IoU, Sensitivity, Specificity, HD95, ASD`
  2. **Kiểm định Wilcoxon ghép cặp** (`Ours+BCP` vs `DCPA-Ours`, `BCP thuần`, `DCPA+ResNet34`, `Supervised`)
  3. **AUROC phát hiện pixel sai & đường cong loại 0/5/10/15%** + **tốc độ/VRAM** (Đa decoder 1 lượt vs MC-Dropout 8 lượt) cho mô hình tốt nhất."""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (`train`, `val`)"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('train', 'val'))

import json
pj = f"{OUT_ROOT}/optuna/best_params.json"
BEST = json.load(open(pj))['params'] if os.path.exists(pj) else dict(
    lr=0.00022905874726492846, w_max=0.3568664894944872, beta=36.29735792664081,
    T=0.3054587166039511, cutmix_prob=0.7040693945555786)"""),
    md("## Bước C. Chạy nốt 5% và 20% (10% đã xong ở `06a` sẽ tự bỏ qua)"),
    code("""RATIOS = [0.05, 0.10, 0.20]
MODELS_TO_RUN = [
    ('bcp_resnet34', 'final_bcp_resnet34', dict(lr=2e-4)),
    ('ours_bcp',     'final_ours_bcp',     BEST),
]

for preset, tag, kw in MODELS_TO_RUN:
    for ratio in RATIOS:
        cfg = L.make_cfg(preset, labeled_ratio=ratio, iters=15000, pretrain_iters=1500, rampup_iters=4000,
                         eval_every=500, save_every=500, **kw)
        run_dir = f"{OUT_ROOT}/{L.run_name(tag, cfg)}"
        print('\\n' + '=' * 70 + f"\\n{run_dir}\\n" + '=' * 70)
        data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
        L.train(cfg, data, run_dir, resume=True)"""),
    md("## Bước D. Đánh giá 6 metric + Kiểm định Wilcoxon trên **ISIC Test (1.000)** và **PH2 (200)**"),
    code("""import pandas as pd
from scipy.stats import wilcoxon

DATA_DIR = L.copy_local(ROOT, subs=('test',))
sets = {'ISIC2018-test': L.build_eval_set(f'{DATA_DIR}/test', img=256, name='ISIC test')}
PH2_SRC, PH2_DIR = '/content/drive/MyDrive/NCKH/datasets/ph2', '/content/ph2_local'
if os.path.exists(PH2_SRC):
    import shutil; shutil.copytree(PH2_SRC, PH2_DIR, dirs_exist_ok=True)
    sets['PH2'] = L.build_eval_set(PH2_DIR, img=256, name='PH2')

COMPARE = [
    ('Supervised ResNet34',  'final_supervised',    [5, 10, 20, 100]),
    ('DCPA gốc (U-Net)',     'dcpa',                [5, 10, 20]),
    ('DCPA + ResNet34',      'final_dcpa_resnet34', [5, 10, 20]),
    ('BCP + ResNet34',       'final_bcp_resnet34',  [5, 10, 20]),
    ('DCPA-Ours (1-way)',    'final_ours',          [5, 10, 20]),
    ('DCPA-Ours + BCP (2w)', 'final_ours_bcp',      [5, 10, 20]),
]

OUT_06 = f"{OUT_ROOT}/step06_bcp_dcpa"
os.makedirs(OUT_06, exist_ok=True)

per_img, rows, models = {}, [], {}
for name, tag, pcts in COMPARE:
    for p in pcts:
        ck = f"{OUT_ROOT}/{tag}_lab{p}_seed1337/best.pth"
        if not os.path.exists(ck): print('Thiếu:', ck); continue
        m, _ = L.load_model_from_ckpt(ck, cfg=L.make_cfg('dcpa_goc'))
        models[(name, p)] = m
        for sname, ds in sets.items():
            d = L.evaluate_detailed(m, ds, post=True)
            per_img[(name, p, sname)] = d
            rows.append(dict(Model=name, Labeled=f'{p}%', Set=sname,
                             Dice=d.Dice.mean(), IoU=d.IoU.mean(), Sens=d.Sens.mean(),
                             Spec=d.Spec.mean(), HD95=d.HD95.mean(), ASD=d.ASD.mean()))

df_res = pd.DataFrame(rows)
df_res.to_csv(f"{OUT_06}/results_all_models.csv", index=False)
display(df_res.round(2))

# Wilcoxon ghép cặp: DCPA-Ours+BCP vs các mốc khác
w_rows = []
for sname in sets:
    for p in [5, 10, 20]:
        k_new = ('DCPA-Ours + BCP (2w)', p, sname)
        if k_new not in per_img: continue
        d_new = per_img[k_new].Dice.values
        for base in ['DCPA-Ours (1-way)', 'BCP + ResNet34', 'DCPA + ResNet34', 'Supervised ResNet34']:
            if (base, p, sname) not in per_img: continue
            d_b = per_img[(base, p, sname)].Dice.values
            _, pval = wilcoxon(d_new, d_b)
            w_rows.append(dict(Set=sname, Labeled=f'{p}%', Compare=f'Ours+BCP vs {base}',
                               Delta_Dice=float((d_new - d_b).mean()), p_value=float(pval),
                               Sig=('p<0.001' if pval < 1e-3 else ('p<0.05' if pval < 0.05 else 'ns'))))
df_w = pd.DataFrame(w_rows)
df_w.to_csv(f"{OUT_06}/wilcoxon_bcp.csv", index=False)
display(df_w)"""),
    md("## Bước E. Kiểm chứng bản đồ bất định (AUROC, loại 0/5/10/15%) & Chi phí suy luận cho `DCPA-Ours + BCP` (10% nhãn)"),
    code("""import matplotlib.pyplot as plt

m_best = models.get(('DCPA-Ours + BCP (2w)', 10)) or models.get(('DCPA-Ours (1-way)', 10))
for sname, ds in sets.items():
    print(f"\\n=== Bản đồ bất định — {sname} ===")
    u_sum, rej_df = L.evaluate_uncertainty_suite(m_best, ds, mc_T=8, drop_fracs=(0.0, 0.05, 0.10, 0.15), bs=8)
    u_sum.to_csv(f"{OUT_06}/uncertainty_auroc_{sname}.csv", index=False)
    rej_df.to_csv(f"{OUT_06}/rejection_curve_{sname}.csv")
    display(u_sum.round(2))

bm = L.benchmark_inference(m_best, img=256, mc_T=8, n_warmup=10, n_runs=50, amp=True)
bm.to_csv(f"{OUT_06}/inference_cost.csv", index=False)
display(bm)"""),
])

# =============================================================================
# 06c — Chạy thêm 2 seed (42, 2027) cho DCPA-Ours + BCP (5%, 10%, 20%)
# =============================================================================
save('06_bcp_dcpa/06c_dcpa_bcp_multiseed_42_2027.ipynb', [
    md("""# Bước 6c — Chạy thêm 2 seed (`42`, `2027`) cho `DCPA-Ours + BCP` (5%, 10%, 20%)

Hoàn thiện bộ **3 seed (`1337`, `42`, `2027`)** cho **`DCPA-Ours + BCP`** để báo cáo `mean ± std` trên ISIC Test & PH2 (so sánh trực tiếp với bảng 3 seed của `DCPA-Ours` ở `05f`)."""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (`train`, `val`)"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('train', 'val'))

import json
pj = f"{OUT_ROOT}/optuna/best_params.json"
BEST = json.load(open(pj))['params'] if os.path.exists(pj) else dict(
    lr=0.00022905874726492846, w_max=0.3568664894944872, beta=36.29735792664081,
    T=0.3054587166039511, cutmix_prob=0.7040693945555786)"""),
    md("## Bước C. Chạy 6 run (`seed=42, 2027` × `5%, 10%, 20%`) — có thể tách 2 tab `[42]` và `[2027]` chạy song song"),
    code("""SEEDS  = [42, 2027]
RATIOS = [0.05, 0.10, 0.20]

for seed in SEEDS:
    for ratio in RATIOS:
        cfg = L.make_cfg('ours_bcp', seed=seed, labeled_ratio=ratio, iters=15000, pretrain_iters=1500,
                         rampup_iters=4000, eval_every=500, save_every=500, **BEST)
        run_dir = f"{OUT_ROOT}/{L.run_name('final_ours_bcp', cfg)}"
        print('\\n' + '=' * 70 + f"\\n{run_dir}\\n" + '=' * 70)
        data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
        L.train(cfg, data, run_dir, resume=True)"""),
    md("## Bước D. Tổng hợp `mean ± std` qua cả 3 seed trên Validation và Test/PH2"),
    code("""import pandas as pd

df = L.summarize_runs(OUT_ROOT, 'final_ours_bcp_lab*')
display(df)

RUN_TEST_EVAL = False  # bật True sau khi đã xong cả 3 seed (1337, 42, 2027)
if RUN_TEST_EVAL:
    DATA_DIR = L.copy_local(ROOT, subs=('test',))
    sets = {'ISIC2018-test': L.build_eval_set(f'{DATA_DIR}/test', img=256, name='ISIC test')}
    PH2_SRC, PH2_DIR = '/content/drive/MyDrive/NCKH/datasets/ph2', '/content/ph2_local'
    if os.path.exists(PH2_SRC):
        import shutil; shutil.copytree(PH2_SRC, PH2_DIR, dirs_exist_ok=True)
        sets['PH2'] = L.build_eval_set(PH2_DIR, img=256, name='PH2')

    raw = []
    for pct in [5, 10, 20]:
        for seed in [1337, 42, 2027]:
            ck = f"{OUT_ROOT}/final_ours_bcp_lab{pct}_seed{seed}/best.pth"
            if not os.path.exists(ck): print('Thiếu:', ck); continue
            m, _ = L.load_model_from_ckpt(ck)
            for sname, ds in sets.items():
                d = L.evaluate_detailed(m, ds, post=True)
                raw.append(dict(Set=sname, Labeled=f'{pct}%', Seed=seed,
                                Dice=d.Dice.mean(), IoU=d.IoU.mean(), Sens=d.Sens.mean(),
                                Spec=d.Spec.mean(), HD95=d.HD95.mean(), ASD=d.ASD.mean()))
    df_raw = pd.DataFrame(raw)
    os.makedirs(f"{OUT_ROOT}/step06_bcp_dcpa", exist_ok=True)
    df_raw.to_csv(f"{OUT_ROOT}/step06_bcp_dcpa/ours_bcp_3seeds_raw.csv", index=False)
    agg = []
    for (sname, lab), g in df_raw.groupby(['Set', 'Labeled'], sort=False):
        row = dict(Set=sname, Labeled=lab, n_seeds=len(g))
        for col in ['Dice', 'IoU', 'Sens', 'Spec', 'HD95', 'ASD']:
            sd = g[col].std(ddof=1) if len(g) > 1 else 0.0
            row[col] = f"{g[col].mean():.2f} ± {sd:.2f}"
        agg.append(row)
    df_agg = pd.DataFrame(agg)
    df_agg.to_csv(f"{OUT_ROOT}/step06_bcp_dcpa/ours_bcp_3seeds_mean_std.csv", index=False)
    display(df_agg)"""),
])
