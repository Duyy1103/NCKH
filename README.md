# DCPA trên ISIC 2018 (Task 1) — kế hoạch thực nghiệm

Tái hiện và cải tiến *Dual-Decoder Consistency via Pseudo-Labels Guided Data Augmentation* (arXiv 2308.16573) cho phân đoạn tổn thương da bán giám sát.

## Cấu trúc thư mục

| Thư mục | Notebook | Việc làm |
|---|---|---|
| `common/` | `dcpa_lib.py` | Thư viện dùng chung: dữ liệu, mô hình, loss, huấn luyện (resume + AMP), đánh giá |
| `01_dcpa_goc/` | `01_dcpa_goc_{5,10,20}pct` | **Bước 1** — DCPA gốc (U-Net từ đầu, tham số bài báo) |
| `02_resnet34_baseline/` | `02a_supervised…`, `02b_dcpa_resnet34…` | **Bước 2** — chuẩn hoá backbone ResNet34 (10% nhãn) |
| `03_ablation/` | `03a` base, `03b` M1, `03c` M2, `03d` M3 | **Bước 3** — ablation cộng dồn, 5k iter, 10% nhãn |
| `04_optuna/` | `04_optuna_tuning_ours` | **Bước 4** — Optuna cho mô hình đề xuất |
| `05_final/` | `05a`–`05d` huấn luyện, `05e` đánh giá | **Bước 5** — chạy chính thức + test ISIC + PH2 |
| `06_uncertainty_study/` | `06a` đánh giá bất định & chi phí, `06b` ablation công thức bất định | **Bước 6** — kiểm chứng RQ2/RQ3 (AUROC, loại 5/10/15%, Wilcoxon, Hard vs Soft, JSD, Entropy) |
| `07_bcp_extension/` | `07a` BCP vs Ours+BCP (10%), `07b` chạy đủ 5/10/20% & đánh giá Test/PH2 | **Bước 7** — tích hợp BCP (CVPR'23) 2 chiều vào DCPA-Ours & đối chứng |
| `tools/` | `gen_notebooks.py`, `gen_notebooks_06.py`, `gen_notebooks_07.py`, `smoke_test.py` | Sinh notebook / chạy thử nhanh trên dữ liệu giả |

## Quy ước cố định

- **Dữ liệu:** `train/` (2594), `val/` (100), `test/` (1000), PH2 (200). Thứ tự train cố định trong `split_seed1337.json` nên tập nhãn lồng nhau: 5% ⊂ 10% ⊂ 20%.
- **Kỷ luật đánh giá:** mọi quyết định (chọn mảnh, chọn tham số) chỉ nhìn `val Dice`. `test` và PH2 chỉ mở **một lần** ở `05e`. Các notebook 01–05d không chép tập `test`.
- **Warm-up tách biệt:** `rampup_iters` độc lập với `iters`. Chạy ngắn dùng 1500, chạy chính thức dùng 4000.
- **Mảnh cải tiến:**
  - **M1:** Weak–Strong + CutMix trộn cả ảnh lẫn nhãn.
  - **M2:** trọng số bất định `w = exp(-β·|p1−p2|)` từ Teacher; vùng dán từ ảnh có nhãn có `w = 1`; dùng Weighted Dice.
  - **M3:** decoder 2 = Bilinear + Attention Gate + Feature Dropout. Chốt N=2 decoder.
- **Tên run:** `<tiền tố>_lab<mức nhãn>_seed1337`, lưu trong `OUT_ROOT` (mặc định `MyDrive/NCKH/Duy/runs`).

## Thứ tự chạy

1. `01_dcpa_goc/` — đã chạy 10%; chạy thêm 5% và 20%.
2. `02a`, `02b` (ghi vào `final_supervised_lab10`, `final_dcpa_resnet34_lab10`; Bước 5 dùng lại, không chạy lại).
3. `03a` → `03b` → `03c` → `03d`; xem bảng ablation ở cuối `03d`, chốt mảnh có ích; xem gợi ý dải β ở cuối `03c`.
4. `04_optuna_tuning_ours` (sửa `BETA_LO/BETA_HI` theo `03c`).
5. `05a`, `05b`, `05c`, `05d`, rồi **`05e` cuối cùng**.
6. `06a_uncertainty_eval_and_cost` (không cần train lại, ~20–30 phút) → `06b_uncertainty_ablation_train` (so sánh Hard vs Soft L1 vs JSD vs L1+Entropy ở 10% nhãn, 15k iter).
7. `07a_bcp_vs_ours_bcp_10pct` (BCP chuẩn vs DCPA-Ours+BCP ở 10%) → `07b_ours_bcp_5_10_20_and_eval` (5%, 20% + đánh giá ISIC Test & PH2 + Wilcoxon).

## Ma trận kết quả cần có

| Mô hình | 5% | 10% | 20% | 100% |
|---|:--:|:--:|:--:|:--:|
| Supervised ResNet34-UNet | ✓ | ✓ | ✓ | ✓ |
| DCPA gốc (U-Net) | ✓ | ✓ | ✓ | — |
| DCPA + ResNet34 | ✓ | ✓ | ✓ | — |
| Ours (Optuna) | ✓ | ✓ | ✓ | — |

Ablation (10%): Baseline → +M1 → +M1+M2 → Ours mặc định → Ours + Optuna.

## Cách làm việc với Colab

Mỗi notebook tự `git clone`/`git pull` repo này và `import common.dcpa_lib`. Sửa code trong `common/` rồi `git push`; trên Colab chạy lại cell đầu của notebook (có `importlib.reload`). Nếu đổi lớp/hàm đã import, khởi động lại runtime.
