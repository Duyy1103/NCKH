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
| `05_final/` | `05a`–`05d`, `05f` huấn luyện (3 seed), **`05e` đánh giá tổng hợp**, `05g` đánh giá ISIC 2016/2017 | **Bước 5** — chạy chính thức + xuất toàn bộ bảng & hình cho ISIC + PH2 |
| `06_bcp_dcpa/` | `06a` BCP vs DCPA-Ours+BCP (10%) | **Bước 6** — đối chứng BCP (CVPR'23) 2 chiều với DCPA-Ours ở 10% nhãn |
| `07_evidential_dcpa/` | `07_evidential_dcpa_10pct` | **Bước 7** — Evidential-DCPA (ghép EVIL CBM'24 Q1 vào DCPA-Ours, 10% nhãn) |
| `08_convnext_backbone/` | `08_convnext_backbone_10pct` | **Bước 8** — Thí nghiệm độc lập Backbone (`ConvNeXt-Tiny`: Supervised vs DCPA-Ours, 10% nhãn) |
| `09_dcpa_v2/` | `09_dcpa_v2_ablation_10pct` | **Bước 9** — DCPA-Ours V2 ablation cộng dồn (`V2-a` Teacher eval, `V2-b` TTA Flip, `V2-c` Norm u + Boundary) |
| `10_effnetb3_backbone/` | `10_effnetb3_backbone_10pct_kaggle` | **Bước 10** — Thí nghiệm Backbone `EfficientNet-B3` (Supervised vs DCPA-Ours, 10% nhãn, chạy trên Kaggle/Colab) |
| `11_unimatch_v2/` | `11a_unimatch_v2_dinov2s_10pct`, `11b_unimatch_v2_uw_dinov2s_10pct` | **Bước 11** — **UniMatch V2** (`DINOv2-Small` + `DPT` + `Complementary Dropout` & bản cải tiến lọc bất định mềm `UW`) |
| `12_ham10000_eval/` | `12a_prepare_ham10000_clean`, `12b_evaluate_ham10000` | **Bước 12** — Lọc trùng 2 lớp (`image_id + lesion_id + dHash`) & đánh giá phân tầng 7 bệnh lý trên **HAM10000** |
| `13_final_report/` | `13_final_master_report` | **Bước 13 (Chốt sổ)** — Tổng hợp 3 seed EffNet-B3, đủ 5 tập test, TTA, tốc độ 4 kiến trúc & xuất 5 hình 300 DPI |
| `tools/` | `gen_notebooks.py`, `smoke_test.py` | Sinh notebook / chạy thử nhanh trên dữ liệu giả |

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
5. `05a`, `05b`, `05c`, `05d`, `05f` (3 seed), `06a` (đối chứng BCP 10%).
6. Cuối cùng chạy **`05e_evaluate_test_ph2.ipynb`** (ISIC 2018 + PH2) và **`05g_evaluate_isic2016_2017.ipynb`** (ISIC 2016 + 2017).
7. *(Mở rộng Q1)* `07_evidential_dcpa/07_evidential_dcpa_10pct.ipynb`: thử nghiệm **Evidential-DCPA** (EVIL CBM'24) ở 10% nhãn và so sánh trực tiếp Dice + AUROC bất định 1 lượt.
8. *(Mở rộng Backbone-Agnostic)* `08_convnext_backbone/08_convnext_backbone_10pct.ipynb`: chạy 2 run `Supervised` vs `DCPA-Ours` trên backbone **`ConvNeXt-Tiny`** ở 10% nhãn.
9. *(Nâng cấp thuật toán V2)* `09_dcpa_v2/09_dcpa_v2_ablation_10pct.ipynb`: ablation cộng dồn `V2-a / V2-b / V2-c` trên `ResNet34` (10% nhãn).
10. *(Backbone EfficientNet-B3 trên Kaggle)* `10_effnetb3_backbone/10_effnetb3_backbone_10pct_kaggle.ipynb`: chạy 2 run `Supervised` vs `DCPA-Ours` trên `EfficientNet-B3` (10% nhãn).
11. *(Kiến trúc mới — Vision Foundation Model)* `11_unimatch_v2/`: `11a` (`UniMatch V2` gốc) và `11b` (`UniMatch-V2-UW` lọc bất định mềm + CutMix có nhãn) trên `DINOv2-S` (10% nhãn).
12. *(Đánh giá lâm sàng quy mô lớn)* `12_ham10000_eval/`: `12a` lọc trùng 2 lớp + đóng gói `.npz`, sau đó `12b` xuất bảng tổng thể, phân tầng 7 bệnh lý (Ác tính vs Lành tính) và vị trí cơ thể trên **HAM10000**.
13. *(Chốt sổ báo cáo & Hình 300 DPI)* `13_final_report/13_final_master_report.ipynb`: tổng hợp 3 seed EffNet-B3, hoàn thiện 5 tập test, đo tốc độ 4 kiến trúc cùng 1 GPU & xuất 5 hình 300 DPI.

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
