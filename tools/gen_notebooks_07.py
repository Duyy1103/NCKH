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
# 07a — BCP (CVPR'23) vs DCPA-Ours + BCP ở 10% nhãn (15.000 iter)
# =============================================================================
save('07_bcp_extension/07a_bcp_vs_ours_bcp_10pct.ipynb', [
    md("""# Bước 7a — Mở rộng với BCP (CVPR 2023): BCP thuần vs DCPA-Ours + BCP (10% nhãn)

Tích hợp cơ chế **Bidirectional Copy-Paste (BCP, CVPR 2023)** vào cùng hệ sinh thái `ResNet34` & `split_seed1337.json` trên ISIC 2018:
1. **`final_bcp_resnet34_lab10_seed1337`** — BCP chuẩn CVPR'23 (tiền huấn luyện Copy-Paste 1.500 iter + tự huấn luyện cắt dán **2 chiều Inward + Outward**, trọng số cứng $\\alpha=0.5$ cho vùng nhãn giả, `Dice + 0.5*BCE`).
2. **`final_ours_bcp_lab10_seed1337`** — **`DCPA-Ours + BCP`**: giữ nguyên tiền huấn luyện & cắt dán 2 chiều của BCP, nhưng thay $\\alpha$ cứng bằng **trọng số bất định mềm đa nhánh $w_U = \\exp(-\\beta|p_1^T - p_2^T|)$**, thêm **Weak–Strong** + **Decoder bất đối xứng (M3)** + **nhất quán hai decoder ($L_{con}$)**.

**Lợi thế tính toán:** thay 2 lượt CutMix 1 chiều thành `1 chiều Outward + 1 chiều Inward` → **không tốn thêm VRAM hay thời gian** so với `05c`!"""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (`train`, `val`)"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('train', 'val'))"""),
    md("## Bước C. Nạp bộ tham số Optuna của `Ours`"),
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
# 07b — Hoàn thiện 5% & 20% cho BCP + Ours_BCP và Đánh giá Test & PH2
# =============================================================================
save('07_bcp_extension/07b_ours_bcp_5_10_20_and_eval.ipynb', [
    md("""# Bước 7b — Chạy đủ 5%, 10%, 20% cho BCP & DCPA-Ours+BCP + Đánh giá ISIC Test & PH2

- Tự bỏ qua mức 10% đã hoàn thành ở `07a`, chỉ chạy tiếp **5%** và **20%** cho `bcp_resnet34` và `ours_bcp`.
- Cuối file tự chấm **6 metric (`Dice, IoU, Sens, Spec, HD95, ASD`) + kiểm định Wilcoxon** trên **ISIC Test (1.000 ảnh)** và **PH2 (200 ảnh)**, đặt cạnh `Supervised`, `DCPA + ResNet34`, và `DCPA-Ours` (1 chiều)."""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (`train`, `val`)"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('train', 'val'))

import json
pj = f"{OUT_ROOT}/optuna/best_params.json"
BEST = json.load(open(pj))['params'] if os.path.exists(pj) else dict(
    lr=0.00022905874726492846, w_max=0.3568664894944872, beta=36.29735792664081,
    T=0.3054587166039511, cutmix_prob=0.7040693945555786)"""),
    md("## Bước C. Chạy nốt 5% và 20% (10% đã xong ở `07a` sẽ tự bỏ qua)"),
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
    md("## Bước D. Đánh giá cuối cùng trên **ISIC Test (1.000)** và **PH2 (200)** + Wilcoxon (Ours+BCP vs DCPA-Ours & BCP)"),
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
    ('DCPA + ResNet34',      'final_dcpa_resnet34', [5, 10, 20]),
    ('BCP + ResNet34',       'final_bcp_resnet34',  [5, 10, 20]),
    ('DCPA-Ours (1-way)',    'final_ours',          [5, 10, 20]),
    ('DCPA-Ours + BCP (2w)', 'final_ours_bcp',      [5, 10, 20]),
]

per_img, rows = {}, []
for name, tag, pcts in COMPARE:
    for p in pcts:
        ck = f"{OUT_ROOT}/{tag}_lab{p}_seed1337/best.pth"
        if not os.path.exists(ck): print('Thiếu:', ck); continue
        m, _ = L.load_model_from_ckpt(ck)
        for sname, ds in sets.items():
            d = L.evaluate_detailed(m, ds, post=True)
            per_img[(name, p, sname)] = d
            rows.append(dict(Model=name, Labeled=f'{p}%', Set=sname,
                             Dice=d.Dice.mean(), IoU=d.IoU.mean(), Sens=d.Sens.mean(),
                             Spec=d.Spec.mean(), HD95=d.HD95.mean(), ASD=d.ASD.mean()))

df_res = pd.DataFrame(rows)
os.makedirs(f"{OUT_ROOT}/step07_bcp", exist_ok=True)
df_res.to_csv(f"{OUT_ROOT}/step07_bcp/results_bcp_compare.csv", index=False)
display(df_res.round(2))

# Wilcoxon: DCPA-Ours+BCP vs DCPA-Ours và vs BCP thuần
w_rows = []
for sname in sets:
    for p in [5, 10, 20]:
        k_new = ('DCPA-Ours + BCP (2w)', p, sname)
        if k_new not in per_img: continue
        d_new = per_img[k_new].Dice.values
        for base in ['DCPA-Ours (1-way)', 'BCP + ResNet34', 'DCPA + ResNet34']:
            if (base, p, sname) not in per_img: continue
            d_b = per_img[(base, p, sname)].Dice.values
            _, pval = wilcoxon(d_new, d_b)
            w_rows.append(dict(Set=sname, Labeled=f'{p}%', Compare=f'Ours+BCP vs {base}',
                               Delta_Dice=float((d_new - d_b).mean()), p_value=float(pval),
                               Sig=('p<0.001' if pval < 1e-3 else ('p<0.05' if pval < 0.05 else 'ns'))))
df_w = pd.DataFrame(w_rows)
df_w.to_csv(f"{OUT_ROOT}/step07_bcp/wilcoxon_bcp.csv", index=False)
display(df_w)"""),
])
