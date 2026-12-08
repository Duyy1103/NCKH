import json, os, re

ROOT = r'D:\UTE\NCKH_2'

def md(t):  return {"cell_type": "markdown", "metadata": {}, "source": t.strip('\n').splitlines(True)}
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

def save(path, cells):
    cells = list(cells) + DISCONNECT_CELLS
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    full = os.path.join(ROOT, path); os.makedirs(os.path.dirname(full), exist_ok=True)
    json.dump(nb, open(full, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    # kiểm tra cú pháp (bỏ dòng ! và %)
    for c in cells:
        if c['cell_type'] == 'code':
            s = ''.join(l if not l.lstrip().startswith(('!', '%')) else re.sub(r'\S.*', 'pass', l, count=1) for l in c['source'])
            compile(s, path, 'exec')
    print('OK', path)

# ---------------------------------------------------------------- cell dùng chung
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

def drive_cell(subs):
    return code(f"""ROOT, OUT_ROOT = L.setup_drive()          # ROOT: dữ liệu | OUT_ROOT: nơi lưu kết quả
DATA_DIR = L.copy_local(ROOT, subs={subs})   # chép về ổ cục bộ cho nhanh (lần đầu mất vài phút)""")

PLOT = code("""import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv(f"{RUN_DIR}/log.csv").drop_duplicates('iter', keep='last').sort_values('iter')
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
df.plot(x='iter', y=['loss', 'sup', 'unsup'], ax=ax[0], title='Loss')
df.plot(x='iter', y=['val_dice', 'val_iou'], ax=ax[1], title='Validation (%)')
df.plot(x='iter', y=['u_mean', 'u_p95'], ax=ax[2], title='|p1 - p2| của Teacher (độ bất định)')
plt.tight_layout(); plt.savefig(f"{RUN_DIR}/curves.png", dpi=120); plt.show()
df.tail()""")

def header(title, goal, step, inp, out, cost, note=''):
    return md(f"""# {title}
**Vị trí trong kế hoạch:** {step}

**Mục tiêu:** {goal}

| | |
|---|---|
| Đầu vào | {inp} |
| Đầu ra (lưu vào `OUT_ROOT`) | {out} |
| Thời gian ước tính | {cost} |
| Tập dùng để quyết định | **chỉ `val`** (không đụng `test`/PH2 ở bước này) |

{note}

**Trước khi chạy:** Runtime → Change runtime type → **GPU** (khuyên dùng L4). Chạy lần lượt từng cell. Nếu Colab bị ngắt, mở lại và chạy lại toàn bộ: code tự **chạy tiếp từ `last.pth`**.""")

def single_run_nb(path, title, goal, step, preset, tag, ratio, iters, rampup, extra_kw='', cost='', note='', inp=None, tail=None):
    cells = [
        header(title, goal, step, inp or "Dữ liệu `train/` + `val/` ISIC 2018 trên Drive",
               f"`{tag}_lab{int(ratio*100)}_seed1337/` gồm `best.pth`, `last.pth`, `log.csv`, `cfg.json`, `curves.png`", cost, note),
        md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
        md("## Bước B. Kết nối Drive và chép dữ liệu về ổ cục bộ\nChỉ chép `train/` và `val/`. Tập `test` sẽ không được mở ở bước này."),
        drive_cell("('train', 'val')"),
        md(f"""## Bước C. Cấu hình thí nghiệm
- `PRESET = '{preset}'` — các cờ phương pháp được bật theo preset (xem `PRESETS` trong `common/dcpa_lib.py`).
- `iters` và `rampup_iters` được tách riêng: `λ(t)` đạt `w_max` ở iter `rampup_iters` rồi giữ nguyên.
- Sửa các tham số trong `OVERRIDES` nếu muốn thử giá trị khác."""),
        code(f"""PRESET, TAG = '{preset}', '{tag}'
OVERRIDES = dict(labeled_ratio={ratio}, iters={iters}, rampup_iters={rampup}, eval_every=500, save_every=500{extra_kw})
cfg = L.make_cfg(PRESET, **OVERRIDES)
RUN_DIR = f"{{OUT_ROOT}}/{{L.run_name(TAG, cfg)}}"
print(RUN_DIR); print(cfg)"""),
        md("## Bước D. Nạp dữ liệu và huấn luyện\nIn log mỗi 500 iter: `loss`, `sup`, `unsup`, `con`, `lam` (λ hiện tại), `|u|` (độ bất định trung bình/phân vị 95), `val Dice/IoU`, `best`."),
        code("""data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
res = L.train(cfg, data, RUN_DIR, resume=True)
print('Best val Dice:', res['best'])"""),
        md("## Bước E. Đường cong huấn luyện"), PLOT,
    ]
    if tail: cells += tail
    save(path, cells)

# =============================================================================
# 02 — backbone ResNet34
# =============================================================================
single_run_nb('02_resnet34_baseline/02a_supervised_resnet34_10pct.ipynb',
    'Bước 2a — Supervised ResNet34-UNet (10% nhãn)',
    'Mốc đối chứng thuần giám sát, dùng cùng backbone ResNet34 (pre-trained ImageNet) với các mô hình bán giám sát.',
    'Bước 2 / 5', 'supervised', 'final_supervised', 0.10, 15000, 4000,
    cost='~1.5–2 giờ trên L4 (nhanh hơn DCPA vì không dùng ảnh chưa nhãn)',
    note='Run này **dùng lại ở Bước 5** (cùng tên `final_supervised_lab10_seed1337`), không phải chạy lại.')

single_run_nb('02_resnet34_baseline/02b_dcpa_resnet34_10pct.ipynb',
    'Bước 2b — DCPA + ResNet34 (10% nhãn, chưa cải tiến)',
    'Giữ nguyên cơ chế DCPA gốc (Mean Teacher + Mixup + nhãn giả + nhất quán 2 decoder) nhưng thay backbone bằng ResNet34 pre-trained. Đây là baseline công bằng cho các cải tiến.',
    'Bước 2 / 5', 'dcpa_resnet34', 'final_dcpa_resnet34', 0.10, 15000, 4000,
    cost='~3–4 giờ trên L4',
    note='Dùng `AdamW`, `lr=2e-4` cho decoder, encoder = `0.3×` (tránh phá trọng số pre-trained). Run này **dùng lại ở Bước 5**.')

# =============================================================================
# 03 — Ablation sơ bộ (5k iter)
# =============================================================================
ABL_NOTE = "Cả 4 notebook Bước 3 dùng **cùng** `iters=5000`, `rampup_iters=1500`, 10% nhãn, siêu tham số mặc định để so sánh công bằng. Sau khi chốt mảnh nào có ích thì Bước 5 chạy lại đủ iter chính thức."

single_run_nb('03_ablation/03a_baseline_dcpa_resnet34_5k.ipynb',
    'Bước 3a — Mốc ablation: DCPA + ResNet34 (5k iter)',
    'Mốc xuất phát của bảng ablation (chưa có mảnh cải tiến nào).',
    'Bước 3 / 5', 'dcpa_resnet34', 'abl5k_base', 0.10, 5000, 1500, cost='~1 giờ trên L4', note=ABL_NOTE)

single_run_nb('03_ablation/03b_m1_weakstrong_cutmix.ipynb',
    'Bước 3b — Mảnh 1: Weak–Strong + CutMix có trộn nhãn',
    'Thay Mixup (không trộn nhãn, gây "bóng ma") bằng: Teacher dự đoán trên view yếu, Student học trên view mạnh (đổi sáng/tương phản/bão hoà, blur) có dán một hộp từ ảnh có nhãn, **nhãn trong hộp = mask thật**.',
    'Bước 3 / 5', 'm1', 'abl5k_m1', 0.10, 5000, 1500, cost='~1 giờ trên L4', note=ABL_NOTE,
    tail=[md("## Bước F. So sánh với mốc 3a"),
          code("L.summarize_runs(OUT_ROOT, 'abl5k_*')")])

single_run_nb('03_ablation/03c_m1m2_uncertainty.ipynb',
    'Bước 3c — Mảnh 2: lọc độ bất định đa nhánh (M1 + M2)',
    'Nhân bản đồ trọng số `w = exp(-β·|p1−p2|)` (tính từ **Teacher**) vào Weighted Dice của `L_unsup`. Trong hộp CutMix lấy từ ảnh có nhãn, `w = 1`.',
    'Bước 3 / 5', 'm1m2', 'abl5k_m1m2', 0.10, 5000, 1500, cost='~1 giờ trên L4', note=ABL_NOTE + """

**Quan trọng — chọn dải β cho Optuna:** cell cuối in phân vị 95 của `|p1−p2|`. Nếu giá trị này nhỏ (khoảng 0.05–0.25) thì `β=1` gần như không lọc gì (`exp(-0.1)≈0.9`) → nên dò β rộng hơn (vd 2–12).""",
    tail=[md("## Bước F. Gợi ý dải β cho Bước 4 (Optuna)\nChọn β sao cho pixel bất định ở phân vị 95 có trọng số khoảng 0.3: `β ≈ -ln(0.3)/u_p95`."),
          code("""import numpy as np
d2 = df.dropna(subset=['u_p95'])
u95 = d2.u_p95.iloc[len(d2)//2:].mean()          # nửa sau của quá trình train
print(f"|p1-p2| trung bình {d2.u_mean.iloc[len(d2)//2:].mean():.4f} | phân vị 95 {u95:.4f}")
b = -np.log(0.3) / max(u95, 1e-3)
print(f"β gợi ý ≈ {b:.1f} -> dải dò Optuna đề xuất: [{max(1.0, b/3):.1f}, {b*2:.1f}]")
L.summarize_runs(OUT_ROOT, 'abl5k_*')""")])

single_run_nb('03_ablation/03d_m1m2m3_ours.ipynb',
    'Bước 3d — Mảnh 3: decoder bất đối xứng (M1 + M2 + M3 = Ours mặc định)',
    'Decoder 2 = Bilinear + **Attention Gate** + **Feature Dropout** (độc lập với decoder 1), tạo khác biệt rõ giữa 2 nhánh. Chốt **N=2 decoder** (bài báo đã cho thấy N=3 không tốt hơn).',
    'Bước 3 / 5', 'ours', 'abl5k_ours', 0.10, 5000, 1500, cost='~1 giờ trên L4', note=ABL_NOTE,
    tail=[md("## Bước F. Bảng ablation sơ bộ (cộng dồn)\nGiữ mảnh nào làm `val Dice` tăng; bỏ mảnh không có ích rồi cập nhật `PRESETS['ours']` trong `common/dcpa_lib.py` trước khi sang Bước 4."),
          code("""t = L.summarize_runs(OUT_ROOT, 'abl5k_*')
names = {'abl5k_base': 'Baseline: DCPA + ResNet34', 'abl5k_m1': '+ M1 (Weak–Strong + CutMix)',
         'abl5k_m1m2': '+ M1 + M2 (lọc bất định)', 'abl5k_ours': '+ M1 + M2 + M3 (Ours mặc định)'}
t['variant'] = t.run.str.replace('_lab10_seed1337', '').map(names)
t[['variant', 'best_val_dice', 'val_iou', 'best_iter']]""")])

# =============================================================================
# 04 — Optuna
# =============================================================================
save('04_optuna/04_optuna_tuning_ours.ipynb', [
    header('Bước 4 — Tối ưu siêu tham số bằng Optuna cho mô hình đề xuất (Ours)',
           'Tìm 5 siêu tham số nhạy nhất (`lr`, `w_max`, `beta`, `T`, `cutmix_prob`) trên **tập val, 10% nhãn**, bằng TPE + MedianPruner.',
           'Bước 4 / 5', 'Kiến trúc `ours` đã chốt ở Bước 3 + dải β từ notebook 03c',
           '`optuna/ours_10pct.db` (lịch sử trial, chạy tiếp được), `optuna/best_params.json`, biểu đồ tầm quan trọng tham số',
           '~15–20 trial × (≤4000 iter) ≈ 2–3 giờ trên L4 (nhiều trial bị cắt sớm)',
           """**Điểm cần lưu ý (đã xử lý trong code):**
- `rampup_iters = 1500` cố định cho mọi trial ngắn → `λ(t)` thực sự tăng lên trong 4000 iter (nếu gắn với `iters` chính thức thì `λ≈0` suốt trial và Optuna không đo được tác động của `w_max`).
- `MedianPruner(n_warmup_steps=1500)`: không cắt tỉa trước iter 1500 vì các trial dùng `cutmix_prob`/`w_max` lớn thường khởi động chậm.
- DB lưu cục bộ và sao chép lên Drive sau mỗi trial; nếu Colab bị ngắt chỉ cần chạy lại, các trial cũ vẫn còn."""),
    md("## Bước A. Lấy code, cài Optuna, kiểm tra GPU"), SETUP,
    code("!pip -q install optuna\nimport optuna; print('optuna', optuna.__version__)"),
    md("## Bước B. Kết nối Drive và chép dữ liệu (không chép test)"), drive_cell("('train', 'val')"),
    md("""## Bước C. Không gian tìm kiếm
Sửa `BETA_LO/BETA_HI` theo gợi ý ở notebook **03c** (phân vị 95 của `|p1−p2|`)."""),
    code("""BETA_LO, BETA_HI = 5.0, 150.0
N_TRIALS = 20
ITERS, RAMPUP = 4000, 1500

import shutil
os.makedirs(f"{OUT_ROOT}/optuna", exist_ok=True)
DB_LOCAL, DB_DRIVE = '/content/optuna_ours_10pct.db', f"{OUT_ROOT}/optuna/ours_10pct.db"
if os.path.exists(DB_DRIVE): shutil.copy(DB_DRIVE, DB_LOCAL); print('Đã nạp lịch sử Optuna từ Drive')"""),
    md("## Bước D. Nạp dữ liệu và định nghĩa hàm mục tiêu\nMỗi trial huấn luyện `ours` ngắn và trả về `best val Dice`. Mỗi 500 iter báo kết quả trung gian để pruner cắt các trial yếu."),
    code("""cfg0 = L.make_cfg('ours', labeled_ratio=0.10)
data = L.build_data(cfg0, DATA_DIR, OUT_ROOT)

def objective(trial):
    params = dict(lr=trial.suggest_float('lr', 5e-5, 3e-4, log=True),
                  w_max=trial.suggest_float('w_max', 0.05, 1.0, log=True),
                  beta=trial.suggest_float('beta', BETA_LO, BETA_HI, log=True),
                  T=trial.suggest_float('T', 0.1, 0.5),
                  cutmix_prob=trial.suggest_float('cutmix_prob', 0.3, 0.8))
    cfg = L.make_cfg('ours', labeled_ratio=0.10, iters=ITERS, rampup_iters=RAMPUP, eval_every=500, save_ckpt=False, **params)
    def report(it, d):
        trial.report(d, it)
        if trial.should_prune(): raise optuna.TrialPruned()
    res = L.train(cfg, data, f'/content/optuna_trials/t{trial.number}', resume=False, report_fn=report, verbose=False)
    return res['best']

def sync_db(study, trial): shutil.copy(DB_LOCAL, DB_DRIVE)"""),
    md("## Bước E. Chạy Optuna"),
    code("""study = optuna.create_study(direction='maximize', study_name='ours_10pct', storage=f'sqlite:///{DB_LOCAL}', load_if_exists=True,
                            sampler=optuna.samplers.TPESampler(seed=1337),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1500, interval_steps=500))
done = len([t for t in study.trials if t.state.is_finished()])
print(f'Đã có {done} trial hoàn tất/bị cắt tỉa; chạy thêm tới tổng {N_TRIALS}')
if done < N_TRIALS:
    study.optimize(objective, n_trials=N_TRIALS - done, callbacks=[sync_db])
shutil.copy(DB_LOCAL, DB_DRIVE)"""),
    md("## Bước F. Kết quả: bảng xếp hạng, tham số tốt nhất, độ quan trọng"),
    code("""import json, matplotlib.pyplot as plt
df = study.trials_dataframe()
cols = ['number', 'state', 'value'] + [c for c in df.columns if c.startswith('params_')]
display(df[cols].sort_values('value', ascending=False).head(10))
print('Best val Dice:', study.best_value); print(study.best_params)
json.dump(dict(best_val_dice=study.best_value, params=study.best_params), open(f"{OUT_ROOT}/optuna/best_params.json", 'w'), indent=1)
try:
    optuna.visualization.matplotlib.plot_param_importances(study); plt.tight_layout()
    plt.savefig(f"{OUT_ROOT}/optuna/importance.png", dpi=120); plt.show()
    optuna.visualization.matplotlib.plot_optimization_history(study); plt.show()
except Exception as e: print('Không vẽ được biểu đồ (cần >=2 trial hoàn tất):', e)"""),
])

# =============================================================================
# 05 — Chạy chính thức
# =============================================================================
def loop_nb(path, title, goal, preset, tag, ratios, cost, note='', params_cell=None, extra_header=''):
    ratios_s = ', '.join(str(r) for r in ratios)
    cells = [
        header(title, goal, 'Bước 5 / 5 (chạy chính thức)', 'Dữ liệu `train/` + `val/`' + (' + `optuna/best_params.json`' if params_cell else ''),
               f"`{tag}_lab{{5,10,20,...}}_seed1337/` (mỗi mức nhãn một thư mục)", cost,
               note + "\n\n**Notebook này chỉ huấn luyện.** Đánh giá trên `test` và PH2 được làm **một lần duy nhất** ở notebook `05e`."),
        md("## Bước A. Lấy code mới nhất từ GitHub và kiểm tra GPU"), SETUP,
        md("## Bước B. Kết nối Drive và chép dữ liệu (không chép test)"), drive_cell("('train', 'val')"),
    ]
    if params_cell: cells += params_cell
    cells += [
        md(f"""## Bước C. Huấn luyện lần lượt các mức nhãn
Mỗi mức có thư mục riêng và tự **chạy tiếp** nếu bị ngắt. Mức đã hoàn thành trước đó sẽ được bỏ qua.
Chạy trên `iters=15000`, `rampup_iters=4000`."""),
        code(f"""RATIOS = [{ratios_s}]
for ratio in RATIOS:
    cfg = L.make_cfg('{preset}', labeled_ratio=ratio, iters=15000, rampup_iters=4000, eval_every=500, save_every=500{', **BEST' if params_cell else ''})
    run_dir = f"{{OUT_ROOT}}/{{L.run_name('{tag}', cfg)}}"
    print('\\n' + '=' * 70 + f"\\n{{run_dir}}\\n" + '=' * 70)
    data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
    L.train(cfg, data, run_dir, resume=True)"""),
        md("## Bước D. Tổng hợp best val Dice"),
        code(f"L.summarize_runs(OUT_ROOT, '{tag}_*')"),
    ]
    save(path, cells)

loop_nb('05_final/05a_final_supervised.ipynb', 'Bước 5a — Supervised ResNet34-UNet: 5%, 10%, 20%, 100% nhãn',
        'Hoàn thiện hàng "Supervised" của bảng chính, gồm cận trên (100% nhãn).', 'supervised', 'final_supervised', [0.05, 0.10, 0.20, 1.0],
        '~6–8 giờ tổng (mức 10% đã chạy ở 02a nên bỏ qua)')

loop_nb('05_final/05b_final_dcpa_resnet34.ipynb', 'Bước 5b — DCPA + ResNet34 (chưa cải tiến): 5%, 10%, 20% nhãn',
        'Hoàn thiện hàng "DCPA + ResNet34" để bảng so sánh đối xứng hoàn toàn với "Ours".', 'dcpa_resnet34', 'final_dcpa_resnet34', [0.05, 0.10, 0.20],
        '~8–10 giờ tổng (mức 10% đã chạy ở 02b nên bỏ qua)')

PARAMS_CELL = [
    md("""## Bước B2. Nạp siêu tham số tốt nhất từ Optuna (Bước 4)
Nếu chưa có `best_params.json` thì dùng tham số mặc định của `ours` (kết quả sẽ **không phải** bản đã tối ưu)."""),
    code("""import json
pj = f"{OUT_ROOT}/optuna/best_params.json"
if os.path.exists(pj):
    BEST = json.load(open(pj))['params']; print('Siêu tham số Optuna:', BEST)
else:
    BEST = {}; print('CHƯA có best_params.json -> dùng mặc định. Hãy chạy notebook 04 trước.')"""),
]
loop_nb('05_final/05c_final_ours_tuned.ipynb', 'Bước 5c — Ours (đã tối ưu Optuna): 5%, 10%, 20% nhãn',
        'Mô hình đề xuất cuối cùng với bộ siêu tham số tối ưu, chạy đủ iter ở 3 mức nhãn.', 'ours', 'final_ours', [0.05, 0.10, 0.20],
        '~10–12 giờ tổng', params_cell=PARAMS_CELL)

save('05_final/05d_final_ablation_full_iters.ipynb', [
    header('Bước 5d — Bảng Ablation chạy đủ iter chính thức (10% nhãn, siêu tham số mặc định)',
           'Chạy lại các dòng ablation với đúng `iters=15000` để số liệu khớp với bảng chính (Bước 3 chỉ chạy nháp 5000 iter).',
           'Bước 5 / 5', 'Dữ liệu `train/` + `val/`', '`final_m1_`, `final_m1m2_`, `final_oursdefault_lab10_seed1337/`',
           '~9–10 giờ tổng',
           """Các dòng còn lại của bảng ablation lấy từ: **Baseline** = `final_dcpa_resnet34_lab10` (02b), **Ours + Optuna** = `final_ours_lab10` (05c).
Đánh giá test/PH2 ở notebook `05e`."""),
    md("## Bước A. Lấy code mới nhất và kiểm tra GPU"), SETUP,
    md("## Bước B. Kết nối Drive và chép dữ liệu (không chép test)"), drive_cell("('train', 'val')"),
    md("## Bước C. Huấn luyện 3 biến thể (đều dùng tham số mặc định)"),
    code("""VARIANTS = [('m1', 'final_m1'), ('m1m2', 'final_m1m2'), ('ours', 'final_oursdefault')]
for preset, tag in VARIANTS:
    cfg = L.make_cfg(preset, labeled_ratio=0.10, iters=15000, rampup_iters=4000, eval_every=500, save_every=500)
    run_dir = f"{OUT_ROOT}/{L.run_name(tag, cfg)}"
    print('\\n' + '=' * 70 + f"\\n{run_dir}\\n" + '=' * 70)
    data = L.build_data(cfg, DATA_DIR, OUT_ROOT)
    L.train(cfg, data, run_dir, resume=True)"""),
    md("## Bước D. Tổng hợp best val Dice (10% nhãn)"),
    code("L.summarize_runs(OUT_ROOT, 'final_*_lab10_*')"),
])

save('05_final/05e_evaluate_test_ph2.ipynb', [
    header('Bước 5e — Đánh giá cuối cùng trên ISIC 2018 Test và PH2',
           'Mở tập **test (1000 ảnh)** và **PH2 (200 ảnh)** đúng **một lần** để lập bảng so sánh chính, bảng ablation và bảng cross-dataset. Tính đủ 4 metric: **Dice, IoU, 95HD, ASD** (có hậu xử lý giữ thành phần liên thông lớn nhất).',
           'Bước 5 / 5', 'Các `best.pth` của Bước 1, 2, 5 + `test/` + thư mục PH2',
           '`final/results_test_ph2.csv`, bảng markdown, hình định tính `final/qualitative.png`', '~15–30 phút',
           """> **Kỷ luật đánh giá:** chỉ chạy notebook này khi mọi quyết định (chọn mảnh, chọn siêu tham số) đã chốt. Không quay lại chỉnh mô hình dựa trên kết quả test.

Metric tính trên ảnh/mask đã resize về 256×256 (như lúc huấn luyện); đơn vị khoảng cách (HD95, ASD) là pixel ở độ phân giải này."""),
    md("## Bước A. Lấy code mới nhất và kiểm tra GPU"), SETUP,
    md("""## Bước B. Kết nối Drive, chép `test` và PH2
Đặt PH2 trên Drive rồi sửa `PH2_SRC`. Cấu trúc PH2 gốc (`IMDxxx/IMDxxx_Dermoscopic_Image/*.bmp` và `IMDxxx_lesion/*.bmp`) hoặc dạng `images/` + `masks/` đều được nhận."""),
    code("""ROOT, OUT_ROOT = L.setup_drive()
DATA_DIR = L.copy_local(ROOT, subs=('test',))
PH2_SRC = '/content/drive/MyDrive/NCKH/datasets/ph2'      # <- sửa nếu để chỗ khác
PH2_DIR = '/content/ph2_local'
if os.path.exists(PH2_SRC):
    import shutil; shutil.copytree(PH2_SRC, PH2_DIR, dirs_exist_ok=True)
else:
    print('Chưa thấy PH2 tại', PH2_SRC, '-> bỏ qua cross-dataset')"""),
    md("## Bước C. Nạp tập đánh giá"),
    code("""sets = {'ISIC2018-test': L.build_eval_set(f'{DATA_DIR}/test', img=256, name='ISIC test')}
if os.path.exists(PH2_DIR): sets['PH2'] = L.build_eval_set(PH2_DIR, img=256, name='PH2')"""),
    md("""## Bước D. Danh sách mô hình cần đánh giá
Mỗi dòng: (tên hiển thị, tiền tố thư mục run, các mức nhãn %). Thư mục run = `<tiền tố>_lab<mức>_seed1337`.
Mô hình của **Bước 1** (U-Net từ đầu, tiền tố `dcpa`) lưu `state_dict` thô nên được nạp bằng cấu hình `dcpa_goc`."""),
    code("""RUNS = [
    ('Supervised ResNet34-UNet', 'final_supervised',     [5, 10, 20, 100]),
    ('DCPA gốc (U-Net)',         'dcpa',                 [5, 10, 20]),
    ('DCPA + ResNet34',          'final_dcpa_resnet34',  [5, 10, 20]),
    ('Ours (Optuna)',            'final_ours',           [5, 10, 20]),
    # ablation 10% (đủ iter, tham số mặc định)
    ('Abl: + M1',                'final_m1',             [10]),
    ('Abl: + M1 + M2',           'final_m1m2',           [10]),
    ('Abl: Ours mặc định',       'final_oursdefault',    [10]),
]"""),
    md("## Bước E. Chạy đánh giá"),
    code("""import pandas as pd
rows, models = [], {}
for name, tag, pcts in RUNS:
    for p in pcts:
        ck = f"{OUT_ROOT}/{tag}_lab{p}_seed1337/best.pth"
        if not os.path.exists(ck): print('Thiếu', ck); continue
        m, c = L.load_model_from_ckpt(ck, cfg=L.make_cfg('dcpa_goc'))     # cfg chỉ dùng cho checkpoint thô (Bước 1)
        models[(name, p)] = m
        for sname, ds in sets.items():
            r = L.evaluate_full(m, ds, post=True)
            rows.append(dict(Model=name, Labeled=f'{p}%', Set=sname, **{k: round(v, 2) for k, v in r.items()}))
            print(name, p, sname, {k: round(v, 2) for k, v in r.items() if k in ('Dice', 'IoU', 'HD95', 'ASD')})
res = pd.DataFrame(rows)
os.makedirs(f"{OUT_ROOT}/final", exist_ok=True); res.to_csv(f"{OUT_ROOT}/final/results_test_ph2.csv", index=False)"""),
    md("## Bước F. Bảng kết quả"),
    code("""for sname in sets:
    print(f"\\n### {sname}")
    t = res[res.Set == sname].pivot_table(index='Model', columns='Labeled', values=['Dice', 'IoU', 'HD95', 'ASD'], sort=False)
    display(t.round(2))"""),
    md("## Bước G. Hình định tính (10% nhãn): ảnh – Ground Truth – dự đoán từng mô hình"),
    code("""import torch, numpy as np, matplotlib.pyplot as plt
ds = sets['ISIC2018-test']; ids = np.linspace(0, len(ds) - 1, 5).astype(int)
show = [k for k in models if k[1] == 10 and not k[0].startswith('Abl')]
fig, ax = plt.subplots(len(ids), 2 + len(show), figsize=(2.6 * (2 + len(show)), 2.6 * len(ids)))
for r, i in enumerate(ids):
    x, y = ds[i]
    ax[r, 0].imshow((x * L.STD + L.MEAN).clamp(0, 1).permute(1, 2, 0)); ax[r, 1].imshow(y[0], cmap='gray')
    if r == 0: ax[r, 0].set_title('Ảnh'); ax[r, 1].set_title('Ground Truth')
    for c, k in enumerate(show):
        with torch.no_grad(): p = (L._pred_prob(models[k], x[None].to(L.DEV), True) > 0.5)[0, 0].cpu()
        ax[r, 2 + c].imshow(p, cmap='gray')
        if r == 0: ax[r, 2 + c].set_title(k[0], fontsize=8)
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(f"{OUT_ROOT}/final/qualitative.png", dpi=120); plt.show()"""),
])
