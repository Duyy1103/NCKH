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
# 06a — Đánh giá bản đồ bất định, chi phí & thống kê (KHÔNG cần train lại)
# =============================================================================
save('06_uncertainty_study/06a_uncertainty_eval_and_cost.ipynb', [
    md("""# Bước 6a — Kiểm chứng độ tin cậy bản đồ bất định, chi phí tính toán & kiểm định thống kê (RQ2 & RQ3)

**Không cần train lại** — dùng trực tiếp các `best.pth` đã hoàn tất ở Bước 5.

**Các nội dung bám sát thuyết minh `BM01`:**
1. Đủ **6 metric**: `Dice`, `IoU`, `Sensitivity`, `Specificity`, `HD95`, `ASD` trên **ISIC 2018 Test (1.000 ảnh)** và **PH2 (200 ảnh)**.
2. **Kiểm định Wilcoxon ghép cặp** (`p-value`) trên Dice từng ảnh giữa `Ours` và từng baseline.
3. **So sánh 4 bản đồ bất định trên cùng mô hình `Ours` (10% nhãn):** `Dual-L1`, `Dual-JSD (KL đối xứng)`, `Entropy`, và `MC-Dropout (T=8)` theo:
   - **AUROC / AUPRC phát hiện pixel sai** (`pred != gt`)
   - **Đường cong loại pixel bất định** (`0%, 5%, 10%, 15%` + `Random` + `Oracle`)
4. **So sánh chi phí tính toán:** tốc độ (`ms/ảnh`, `FPS`) và đỉnh `VRAM GPU (MB)` giữa **Đa decoder 1 lượt** và **MC-Dropout (8 lượt)**.
5. **Trực quan hoá định tính + Heatmap bất định** trên 3 ca tốt nhất và 3 ca lỗi nặng nhất (lông dày, bọt gel, biên mờ)."""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive, chép `test` và `PH2` về ổ cục bộ"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('test',))
PH2_SRC = '/content/drive/MyDrive/NCKH/datasets/ph2'      # <- sửa nếu để chỗ khác
PH2_DIR = '/content/ph2_local'
if os.path.exists(PH2_SRC):
    import shutil; shutil.copytree(PH2_SRC, PH2_DIR, dirs_exist_ok=True)
else:
    print('Chưa thấy PH2 tại', PH2_SRC, '-> chỉ chạy trên ISIC Test')

OUT_06 = f"{OUT_ROOT}/step06_uncertainty"
os.makedirs(OUT_06, exist_ok=True)

sets = {'ISIC2018-test': L.build_eval_set(f'{DATA_DIR}/test', img=256, name='ISIC test')}
if os.path.exists(PH2_DIR):
    sets['PH2'] = L.build_eval_set(PH2_DIR, img=256, name='PH2')"""),
    md("## Bước C. Đánh giá 6 metric (Dice, IoU, Sens, Spec, HD95, ASD) + Kiểm định Wilcoxon ghép cặp"),
    code("""import pandas as pd, numpy as np
from scipy.stats import wilcoxon

RUNS = [
    ('Supervised ResNet34-UNet', 'final_supervised',    [5, 10, 20, 100]),
    ('DCPA gốc (U-Net)',         'dcpa',                [5, 10, 20]),
    ('DCPA + ResNet34',          'final_dcpa_resnet34', [5, 10, 20]),
    ('Ours (Optuna)',            'final_ours',          [5, 10, 20]),
]

per_img, sum_rows, models = {}, [], {}
for name, tag, pcts in RUNS:
    for p in pcts:
        ck = f"{OUT_ROOT}/{tag}_lab{p}_seed1337/best.pth"
        if not os.path.exists(ck):
            print('Thiếu:', ck); continue
        m, _ = L.load_model_from_ckpt(ck, cfg=L.make_cfg('dcpa_goc'))
        models[(name, p)] = m
        for sname, ds in sets.items():
            df_i = L.evaluate_detailed(m, ds, post=True)
            per_img[(name, p, sname)] = df_i
            row = dict(Model=name, Labeled=f'{p}%', Set=sname,
                       Dice=df_i.Dice.mean(), IoU=df_i.IoU.mean(),
                       Sens=df_i.Sens.mean(), Spec=df_i.Spec.mean(),
                       HD95=df_i.HD95.mean(), ASD=df_i.ASD.mean())
            sum_rows.append(row)
            print(f"{name:26s} {p:3d}% {sname:13s} | Dice {row['Dice']:.2f} IoU {row['IoU']:.2f} Sens {row['Sens']:.2f} Spec {row['Spec']:.2f} HD95 {row['HD95']:.2f}")

df_sum = pd.DataFrame(sum_rows)
df_sum.to_csv(f"{OUT_06}/metrics_6_full.csv", index=False)
display(df_sum.round(2))

# Kiểm định Wilcoxon ghép cặp: Ours vs từng baseline cùng tỷ lệ nhãn
w_rows = []
for sname in sets:
    for p in [5, 10, 20]:
        if ('Ours (Optuna)', p, sname) not in per_img: continue
        d_ours = per_img[('Ours (Optuna)', p, sname)].Dice.values
        for base in ['Supervised ResNet34-UNet', 'DCPA gốc (U-Net)', 'DCPA + ResNet34']:
            if (base, p, sname) not in per_img: continue
            d_base = per_img[(base, p, sname)].Dice.values
            stat, pval = wilcoxon(d_ours, d_base)
            w_rows.append(dict(Set=sname, Labeled=f'{p}%', Comparison=f'Ours vs {base}',
                               Delta_Dice=float((d_ours - d_base).mean()), p_value=float(pval),
                               Significant=('p<0.001' if pval < 1e-3 else ('p<0.05' if pval < 0.05 else 'ns'))))
df_w = pd.DataFrame(w_rows)
df_w.to_csv(f"{OUT_06}/wilcoxon_tests.csv", index=False)
print("\\n--- Kiểm định Wilcoxon ghép cặp (Dice từng ảnh) ---")
display(df_w)"""),
    md("## Bước D. Kiểm chứng bản đồ bất định (AUROC / AUPRC phát hiện pixel sai & Đường cong loại 0%, 5%, 10%, 15%)\nChạy trên `Ours (Optuna)` mức **10% nhãn** (đổi `TARGET_PCT` nếu muốn xem mức 5% hoặc 20%)."),
    code("""import matplotlib.pyplot as plt

TARGET_PCT = 10
m_ours = models[('Ours (Optuna)', TARGET_PCT)]

for sname, ds in sets.items():
    print(f"\\n================ {sname} (Ours {TARGET_PCT}%) ================")
    u_sum, rej_df = L.evaluate_uncertainty_suite(m_ours, ds, mc_T=8, drop_fracs=(0.0, 0.05, 0.10, 0.15), bs=8)
    u_sum.to_csv(f"{OUT_06}/uncertainty_auroc_{sname}.csv", index=False)
    rej_df.to_csv(f"{OUT_06}/rejection_curve_{sname}.csv")
    display(u_sum.round(2))
    display(rej_df.round(2))

    # Vẽ đường cong Sparsification / Rejection
    plt.figure(figsize=(7, 4.5))
    x_vals = [0, 5, 10, 15]
    styles = {'Dual-L1': '-o', 'Dual-JSD': '-s', 'Entropy': '-^', 'MC-Dropout(T=8)': '-d', 'Random': '--x', 'Oracle': ':k'}
    for name in rej_df.index:
        plt.plot(x_vals, rej_df.loc[name].values, styles.get(name, '-'), label=name, linewidth=2)
    plt.xlabel('Tỷ lệ pixel bất định cao nhất bị loại bỏ (%)')
    plt.ylabel('Dice trên phần pixel còn lại (%)')
    plt.title(f'Đường cong loại pixel bất định — {sname} (Ours {TARGET_PCT}%)')
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(f"{OUT_06}/rejection_curve_{sname}.png", dpi=150); plt.show()"""),
    md("## Bước E. So sánh chi phí tính toán: Đa decoder 1 lượt vs MC-Dropout 8 lượt (RQ2)"),
    code("""bm = L.benchmark_inference(m_ours, img=256, mc_T=8, n_warmup=10, n_runs=50, amp=True)
bm.to_csv(f"{OUT_06}/inference_cost.csv", index=False)
display(bm)"""),
    md("## Bước F. Heatmap độ bất định & phân tích ca tốt nhất / ca lỗi nặng nhất"),
    code("""import torch

def plot_cases(model, ds, df_i, sname, n_cases=3):
    order = np.argsort(df_i.Dice.values)
    worst = order[:n_cases]; best = order[-n_cases:][::-1]
    picks = [('Ca lỗi nặng', idx) for idx in worst] + [('Ca tốt', idx) for idx in best]
    fig, ax = plt.subplots(len(picks), 6, figsize=(16, 2.7 * len(picks)))
    titles = ['Ảnh gốc', 'Ground Truth', 'Dự đoán (Ours)', 'Lỗi (Đỏ:FP, Xanh:FN)', 'Heatmap Dual-L1', 'Heatmap MC-Drop(8)']
    for r, (lbl, idx) in enumerate(picks):
        x, y = ds[int(idx)]
        xb = x[None].to(L.DEV)
        with torch.no_grad():
            a, b = model(xb)
            p1, p2 = torch.sigmoid(a), torch.sigmoid(b)
            pm = 0.5 * (p1 + p2)
            u_l1 = (p1 - p2).abs()[0, 0].cpu().numpy()
            _, u_mc = L.mc_dropout_predict(model, xb, T=8, amp=True)
            u_mc = u_mc[0, 0].cpu().numpy()
        pr = (pm[0, 0].cpu().numpy() > 0.5); gt = (y[0].numpy() > 0.5)
        img = (x * L.STD + L.MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
        err_rgb = np.zeros((*gt.shape, 3))
        err_rgb[pr & ~gt] = [1, 0.2, 0.2]    # FP: đỏ
        err_rgb[~pr & gt] = [0.2, 0.6, 1]    # FN: xanh dương
        err_rgb[pr & gt]  = [0.85, 0.85, 0.85]
        ax[r, 0].imshow(img); ax[r, 0].set_ylabel(f"{lbl}\\n#{idx} D={df_i.Dice.iloc[idx]:.1f}", fontsize=9)
        ax[r, 1].imshow(gt, cmap='gray'); ax[r, 2].imshow(pr, cmap='gray')
        ax[r, 3].imshow(err_rgb)
        ax[r, 4].imshow(u_l1, cmap='inferno'); ax[r, 5].imshow(u_mc, cmap='inferno')
        if r == 0:
            for c, t in enumerate(titles): ax[0, c].set_title(t, fontsize=10)
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    plt.tight_layout(); plt.savefig(f"{OUT_06}/uncertainty_heatmaps_{sname}.png", dpi=140); plt.show()

for sname, ds in sets.items():
    plot_cases(m_ours, ds, per_img[('Ours (Optuna)', TARGET_PCT, sname)], sname, n_cases=3)"""),
])

# =============================================================================
# 06b — So sánh 4 công thức bất định trong lúc huấn luyện (10% nhãn, 15k iter)
# =============================================================================
save('06_uncertainty_study/06b_uncertainty_ablation_train.ipynb', [
    md("""# Bước 6b — So sánh các cơ chế lọc bất định trong huấn luyện (10% nhãn, 15.000 iter)

Trả lời trực tiếp **Khoảng trống #1** (*Lọc ngưỡng cứng vs Trọng số mềm*) và **Nội dung 3** (*KL đối xứng vs L1 vs Kết hợp Entropy*) trong thuyết minh `BM01`.

**4 biến thể so sánh trên cùng bộ siêu tham số Optuna của `Ours` (10% nhãn, 15.000 iter):**
- **U0 — Ngưỡng cứng (`unc_mode='hard'`, Exp 9):** loại cứng top 10% pixel bất định cao nhất ($w \in \{0, 1\}$).
- **U1 — `Dual-L1` mềm (`unc_mode='l1'`):** dùng lại kết quả `final_ours_lab10_seed1337` từ `05c` (**không chạy lại**).
- **U2 — `SymKL / JSD` mềm (`unc_mode='jsd'`, Nội dung 3):** $u = D_{JS}(p_1, p_2)$, hiệu chỉnh $\beta_{jsd} = 120$ cho tương xứng thang đo nhỏ hơn của JSD.
- **U3 — `Disagreement + Entropy` (`unc_mode='comb'`):** $u = 0.5|p_1-p_2| + 0.5 H(\bar{p})/\ln 2$, hiệu chỉnh $\beta_{comb} = 10$ do entropy chuẩn hoá có thang đo lớn hơn L1."""),
    md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (`train`, `val`)"),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('train', 'val'))"""),
    md("## Bước C. Nạp siêu tham số Optuna từ Bước 4"),
    code("""import json
pj = f"{OUT_ROOT}/optuna/best_params.json"
if os.path.exists(pj):
    BEST = json.load(open(pj))['params']; print('Nạp từ Drive:', BEST)
else:
    BEST = dict(lr=0.00022905874726492846, w_max=0.3568664894944872, beta=36.29735792664081,
                T=0.3054587166039511, cutmix_prob=0.7040693945555786)
    print('Dùng bộ tham số Optuna đã chốt:', BEST)"""),
    md("## Bước D. Huấn luyện 3 biến thể (`U0: hard`, `U2: jsd`, `U3: comb`)\nMỗi biến thể tự lưu vào thư mục riêng và tự **chạy tiếp (`resume=True`)** nếu bị ngắt."),
    code("""VARIANTS = [
    ('u06_hard', dict(unc_mode='hard', unc_drop_frac=0.10)),
    ('u06_jsd',  dict(unc_mode='jsd',  beta=120.0)),
    ('u06_comb', dict(unc_mode='comb', beta=10.0)),
]

for tag, extra in VARIANTS:
    kw = dict(BEST); kw.update(extra)
    cfg = L.make_cfg('ours', labeled_ratio=0.10, iters=15000, rampup_iters=4000, eval_every=500, save_every=500, **kw)
    run_dir = f"{OUT_ROOT}/{L.run_name(tag, cfg)}"
    print('\\n' + '=' * 70 + f"\\n{run_dir} | unc_mode={cfg['unc_mode']} beta={cfg['beta']}\\n" + '=' * 70)
    data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
    L.train(cfg, data, run_dir, resume=True)"""),
    md("## Bước E. So sánh tổng hợp `U0`, `U1 (Ours L1)`, `U2 (JSD)`, `U3 (L1+Entropy)` trên `val` và `ISIC Test` + `PH2`"),
    code("""import pandas as pd

print("--- Best Validation Dice ---")
display(L.summarize_runs(OUT_ROOT, 'u06_*'))

# Chép tập test & PH2 để đánh giá cuối cùng cho cả 4 cơ chế bất định
DATA_DIR = L.copy_local(ROOT, subs=('test',))
sets = {'ISIC2018-test': L.build_eval_set(f'{DATA_DIR}/test', img=256, name='ISIC test')}
PH2_SRC, PH2_DIR = '/content/drive/MyDrive/NCKH/datasets/ph2', '/content/ph2_local'
if os.path.exists(PH2_SRC):
    import shutil; shutil.copytree(PH2_SRC, PH2_DIR, dirs_exist_ok=True)
    sets['PH2'] = L.build_eval_set(PH2_DIR, img=256, name='PH2')

COMPARE = [
    ('U0: Hard threshold (top 10%)', 'u06_hard'),
    ('U1: Soft Dual-L1 (Ours)',      'final_ours'),
    ('U2: Soft Dual-JSD (SymKL)',    'u06_jsd'),
    ('U3: Soft L1 + Entropy',        'u06_comb'),
]
rows = []
for name, tag in COMPARE:
    ck = f"{OUT_ROOT}/{tag}_lab10_seed1337/best.pth"
    if not os.path.exists(ck): print('Thiếu:', ck); continue
    m, _ = L.load_model_from_ckpt(ck)
    for sname, ds in sets.items():
        df_i = L.evaluate_detailed(m, ds, post=True)
        u_sum, _ = L.evaluate_uncertainty_suite(m, ds, mc_T=8, drop_fracs=(0.0, 0.10), bs=8)
        auroc_l1 = float(u_sum.loc[u_sum.Method == 'Dual-L1', 'AUROC'].iloc[0])
        auroc_jsd = float(u_sum.loc[u_sum.Method == 'Dual-JSD', 'AUROC'].iloc[0])
        rows.append(dict(Variant=name, Set=sname, Dice=df_i.Dice.mean(), IoU=df_i.IoU.mean(),
                         Sens=df_i.Sens.mean(), Spec=df_i.Spec.mean(), HD95=df_i.HD95.mean(),
                         ASD=df_i.ASD.mean(), AUROC_L1=auroc_l1, AUROC_JSD=auroc_jsd))

df_cmp = pd.DataFrame(rows)
os.makedirs(f"{OUT_ROOT}/step06_uncertainty", exist_ok=True)
df_cmp.to_csv(f"{OUT_ROOT}/step06_uncertainty/compare_u0_u3.csv", index=False)
display(df_cmp.round(2))"""),
])
