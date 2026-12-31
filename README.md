# CAMO-FS Few-Shot YOLO — Trạm Bẫy Ảnh Sinh Thái Thông Minh

Dự án nhận diện sinh vật ngụy trang ít mẫu (**CAMO-FS**, 47 lớp, `split1`) bằng YOLO (Fine-tune cơ sở và mở rộng **Few-Shot Prototype**), hướng tới triển khai trên **Orange Pi 5 Pro (`OPI-01`)** + **Camera Luxonis OAK-D-S2 (`OAK-01`)**.

---

## 1. Thành phần đóng gói trong Git Repository

Repository này lưu mã nguồn, cấu hình 47 lớp, báo cáo/số liệu và **9 checkpoint `k5_seed0` (`weights/last.pt`)** — gồm 4 mô hình YOLO Fine-tune, 4 mô hình **Few-Shot Prototype** và 1 mô hình chính thức **`RT-DETR-L` (`freeze=10`)** (tuyệt đối không đưa `best.pt`):

| Nhóm | Biến thể (`k5_seed0`) | Đường dẫn `weights/last.pt` | Cấu hình & Kết quả Test (`Ultralytics val`, `2.655` ảnh) |
| :--- | :--- | :--- | :--- |
| **Fine-tune** | `v8s_rich_backbone` | `runs/models/v8s_rich_backbone_k5_seed0/weights/last.pt` | YOLOv8s (`11,15M` params, `freeze=10`, `mosaic=0.0`, `lr0=0.0005`). `k5_seed0`: **`13.70`** (`13.56 ± 0.12` / 3 seeds). |
| **Fine-tune** | `v8n_nomosaic_stable` | `runs/models/v8n_nomosaic_stable_k5_seed0/weights/last.pt` | YOLOv8n (`3,15M` params, `freeze=10`, `mosaic=0.0`, `lr0=0.0005`). `k5_seed0`: **`8.64`** (`8.92 ± 0.31` / 3 seeds). |
| **Fine-tune** | `yolo11s_spatial_attn` | `runs/models/yolo11s_spatial_attn_k5_seed0/weights/last.pt` | YOLO11s (`9,45M` params, `freeze=11` gồm `C2PSA`, `mosaic=0.0`). `k5_seed0`: **`14.63`** (`14.34 ± 0.26` / 3 seeds). |
| **Fine-tune** | `yolo11n_spatial_attn` | `runs/models/yolo11n_spatial_attn_k5_seed0/weights/last.pt` | YOLO11n (`2,62M` params, `freeze=11` gồm `C2PSA`, `mosaic=0.0`). `k5_seed0`: **`9.15`** (`9.34 ± 0.28` / 3 seeds). |
| **Prototype** | `v8s_proto_imprint` | `runs/models/v8s_proto_imprint_k5_seed0/weights/last.pt` | YOLOv8s + FG-BG Prototype Imprinting (`+0` params, Pure CNN chuẩn). `k5_seed0`: **`14.54`** (`14.37 ± 0.20` / 3 seeds). |
| **Prototype** | `v8s_bg_cosine_proto` | `runs/models/v8s_bg_cosine_proto_k5_seed0/weights/last.pt` | YOLOv8s + `BGPrototypeCosineHead` (`+387` params). `k5_seed0`: **`14.05`** (`14.22 ± 0.12` / 3 seeds; Non-Exact 39: **`11.94 ± 0.23`**). |
| **Prototype** | `yolo11s_proto_imprint` | `runs/models/yolo11s_proto_imprint_k5_seed0/weights/last.pt` | YOLO11s + FG-BG Prototype Imprinting (`+0` params, YOLO11s chuẩn). `k5_seed0`: **`16.19`** (`15.68 ± 0.37` / 3 seeds; 1-shot: **`7.51 ± 0.16`**). |
| **Prototype** | `yolo11s_bg_cosine_proto` | `runs/models/yolo11s_bg_cosine_proto_k5_seed0/weights/last.pt` | YOLO11s + `BGPrototypeCosineHead` (`+387` params). `k5_seed0`: **`16.40`** (**`16.01 ± 0.37`** / 3 seeds `ddof=1`; Strictly Novel 32: **`12.51 ± 0.33`**). |
| **Transformer** | `rtdetr_l_freeze10` | `runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt` | RT-DETR-L (`32,90M` params, khóa Backbone `HGNetV2` `freeze=10`, `optimizer='auto'`, `mosaic=0.0`). `k5_seed0`: **`25.31`** COCOeval (`25.19` Ultralytics); 3 seeds: **`24.41 ± 0.79`** COCOeval (`ddof=1`). |

- **Tài liệu thiết kế thực nghiệm:** [`EXPERIMENTAL_DESIGN.md`](EXPERIMENTAL_DESIGN.md) — đặc tả chi tiết lộ trình kiểm chứng 5 trục, tầng đóng băng (`freeze=10` vs `freeze=11`), tham số frozen/trainable, siêu tham số cố định và ma trận 84 lượt huấn luyện + 8 lượt kiểm định `test_clean` cho cả 9 phiên bản.
- **Mã nguồn (`code/`):** `step0_audit_data.py`, `step1_build_kshot.py`, `step1b_clean_dataset.py`, `step2_screen_models.py`, `proto_modules.py`, `step2b_prototype_yolo.py`, `step2c_ablation_unfreeze.py`, `step2d_rtdetr_freeze_ablation.py`, `kaggle_rtdetr_l_freeze10_k5_s0.ipynb`, `step4_cameraless_trap_demo.py`, `test_week1_pipeline.py`.
- **Báo cáo & Số liệu (`results/`):** `BAO_CAO_TOM_TAT.docx`, `class_overlap.json`, `model_stability_raw.csv`, `model_stability_report.md`, `prototype_experiment_raw.csv`, `prototype_experiment_report.md`, `test_clean_manifest.json`, `test_clean_comparison.csv`, `test_clean_comparison.md`, `unfreeze_ablation_raw.csv`, `unfreeze_ablation_report.md`, `rtdetr_freeze_ablation_raw.csv`, `rtdetr_freeze_ablation_report.md`, `CS406_doi_chieu_Bang3.md`, và thư mục phân rã lỗi `cs406_freeze10_k5/` (`Doi_chieu_Hinh_4.md`, `figure4.csv`, `per_class.csv`, `confusions_seed0.csv`, `object_errors_seed0.csv`, `Hinh4de_freeze10.png/.pdf`).
- **Cấu hình YOLO (`runs/configs/`):** 14 file `.yaml` ánh xạ 47 lớp (`0..46`), gồm 12 tập `k`-shot, `camo_test.yaml` (gốc `2.655` ảnh) và `camo_test_clean.yaml` (sạch song song `2.642` ảnh).

> **Dữ liệu (`runs/processed_data/`):** Không lưu trực tiếp trên Git. Dữ liệu đã tiền xử lý được chia sẻ qua Kaggle Dataset **v2**: **`nguynthphngtuyn/camo-fs-fewshot-yolo-processed`** ([link Kaggle](https://www.kaggle.com/datasets/nguynthphngtuyn/camo-fs-fewshot-yolo-processed)), bao gồm 12 tập $k$-shot lồng nhau tô xám `pixel=114`, tập `test/` gốc (`2.655` ảnh / `3.108` boxes), tập `test_clean/` song song (`2.642` ảnh / `3.093` boxes), thư mục `coco_annotations/` đã đánh lại `annotation_id` duy nhất `1..N`, và đã xóa sạch `labels.cache` Windows.

---

## 2. Thiết kế thực nghiệm có kiểm soát cho 9 phiên bản (chi tiết tại [`EXPERIMENTAL_DESIGN.md`](EXPERIMENTAL_DESIGN.md))

Toàn bộ **9 phiên bản YOLO** (**60 lượt Fine-tune** + **24 lượt Prototype** = **84 lượt huấn luyện** + **8 lượt kiểm định song song trên `test_clean`**) được cố định chung: `epochs=50`, `batch=8`, `imgsz=640`, `optimizer=AdamW`, `weight_decay=0.0005`, `warmup_epochs=3.0`, `deterministic=True`, `val=False` trong khi train, đánh giá duy nhất trên `weights/last.pt`, trên cùng 12 tập Support lồng nhau (`1 ⊂ 2 ⊂ 3 ⊂ 5` × 3 seeds; `seed=0` theo đúng `official_rank` FS-CDIS; tô xám 2 pha `pixel=114` trên 38 ảnh đa vật thể).

| # | Phiên bản (`variant`) | Trục kiểm chứng | Tổng Params | Frozen (Tầng khóa) | Trainable | `lr0` | `mosaic` | Head | Phạm vi chạy |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| 1 | `v8n_baseline` | Mốc gốc theo đề cương | `3,15M` | `40.4%` (`0..9`) | `1,88M` | `1e-3` | `1.0` | Linear `Conv2d` | `k={1,2,3,5} × 3` |
| 2 | `v8n_nomosaic_stable` | Trục 1: Tắt Mosaic + hạ `lr0` | `3,15M` | `40.4%` (`0..9`) | `1,88M` | `5e-4` | `0.0` | Linear `Conv2d` | `k={1,2,3,5} × 3` |
| 3 | `v8s_rich_backbone` | Trục 2: Tăng dung lượng Backbone (`s`) | `11,15M` | `45.5%` (`0..9`) | `6,07M` | `5e-4` | `0.0` | Linear `Conv2d` | `k={1,2,3,5} × 3` |
| 4 | `yolo11n_spatial_attn` | Trục 3: `C3k2 + C2PSA` (nano) | `2,62M` | `52.2%` (`0..10`) | `1,25M` | `5e-4` | `0.0` | Linear `Conv2d` | `k={1,2,3,5} × 3` |
| 5 | `yolo11s_spatial_attn` | Trục 3: `C3k2 + C2PSA` (small) | `9,45M` | `57.6%` (`0..10`) | `4,00M` | `5e-4` | `0.0` | Linear `Conv2d` | `k={1,2,3,5} × 3` |
| 6 | `v8s_proto_imprint` | Trục 4: FG-BG Imprint (`+0` params) | `11,15M` | `45.5%` (`0..9`) | `6,07M` | `5e-4` | `0.0` | Linear + Imprint | `k={1,5} × 3` |
| 7 | `v8s_bg_cosine_proto` | Trục 5: Cosine trừ nền (`+387` params) | `11,15M` | `45.5%` (`0..9`) | `6,07M` | `5e-4` | `0.0` | `BGPrototypeCosineHead` | `k={1,5} × 3` |
| 8 | `yolo11s_proto_imprint` | Trục 4 trên YOLO11s (`+0` params) | `9,45M` | `57.6%` (`0..10`) | `4,00M` | `5e-4` | `0.0` | Linear + Imprint | `k={1,5} × 3` |
| 9 | `yolo11s_bg_cosine_proto` | Trục 5 trên YOLO11s (`+387` params) | `9,45M` | `57.6%` (`0..10`) | `4,00M` | `5e-4` | `0.0` | `BGPrototypeCosineHead` | `k={1,5} × 3` |

*(Cơ sở chọn `freeze`: YOLOv8 gồm 23 mô-đun kết thúc Backbone tại `9:SPPF` nên `freeze=10`; YOLO11 gồm 24 mô-đun có thêm `10:C2PSA` cuối Backbone nên `freeze=11` để giữ ranh giới đóng băng Backbone tương đương, chỉ tinh chỉnh PANet Neck + `Detect`.)*

---

## 3. Giải thích phương pháp Few-Shot Prototype & Tập Test Sạch (`code/proto_modules.py`, `code/step2b_prototype_yolo.py`)

### 3.1. Động cơ từ chẩn đoán đặc trưng trên CAMO-FS
1. **Bất cân xứng khởi tạo lớp mới vs lớp trùng COCO:** Khi nạp trọng số tiền huấn luyện COCO (`yolov8s.pt` / `yolo11s.pt`) bằng Ultralytics `8.4.210`, cơ chế `cls_remap` tự động sao chép hàng trọng số cho **8 lớp trùng trực tiếp COCO**, trong khi **39 lớp mới (`Non-Exact`)** ở tầng phân loại cuối `Detect.cv3[s][-1]` (`Conv2d(128, 47, 1)`) vẫn khởi tạo ngẫu nhiên. Với chỉ `k = 1..5` mẫu mỗi lớp, gradient ban đầu yếu và nhiễu.
2. **Độ lệch nền lớn sau kích hoạt `SiLU`:** Đo kiểm trực tiếp đặc trưng 128 chiều ngay trước tầng `Conv2d(128, 47, 1)` của `yolov8s.pt` trên tập Support `k5_seed0` cho thấy vector trung bình nền $\mu_s^{\text{bg}}$ có chuẩn rất lớn (`||bg_mean|| ≈ 19.5..22.0`). Do đó, độ tương đồng Cosine thô trên đặc trưng chưa trừ nền có biên phân tách **âm** (độ giống nội lớp thấp hơn liên lớp: `margin = -0.018` trên `P3`, `-0.031` trên `P4`, `-0.025` trên `P5`). Khi trừ vector trung bình nền ($f - \mu_s^{\text{bg}}$), biên phân tách nhảy lên dương ngay từ Epoch 0 (**`+0.160`** trên `P3`, **`+0.125`** trên `P4`, **`+0.077`** trên `P5`).

### 3.2. Trích xuất FG-BG Support Prototype (không rò rỉ Test)
Trước khi bước vào vòng lặp huấn luyện (ngay trong `ProtoDetectionTrainer.get_model()`, chỉ đọc duy nhất thư mục Support của `k`-shot và `seed` hiện tại ở chế độ `eval()` + `no_grad`):
1. Cho ảnh Support (letterbox `640×640`) đi qua Backbone + Neck + 2 lớp conv đầu của `Detect.cv3[s]` để lấy bản đồ đặc trưng 128 chiều $F_s$ tại 3 mức tỉ lệ (`P3/8`, `P4/16`, `P5/32`).
2. Với mỗi ground-truth bbox của sinh vật ngụy trang thuộc lớp $c$, áp dụng **`RoIAlign(3×3)` có trọng số trung tâm** theo kernel nhị thức `[1,2,1; 2,4,2; 1,2,1]/16` nhằm ưu tiên vùng thân ở giữa hộp và giảm nhiễu nền ở 4 góc hộp.
3. Tính trung bình đặc trưng nền $\mu_s^{\text{bg}}$ trên các ô lưới nằm ngoài mọi ground-truth box và ngoài vùng đệm xám `114`.
4. Tạo **Class Prototype** chuẩn hóa đơn vị bằng hiệu Tiền cảnh − Hậu cảnh:
   $$p_{s, c} = \text{Norm}\!\left(\frac{1}{k}\sum_{i \in \mathcal{S}_c} \text{Norm}\!\left(f_{s, i}^{\text{fg}} - \mu_s^{\text{bg}}\right)\right) \in \mathbb{R}^{128}$$

### 3.3. Hai biến thể gắn Prototype vào Detect Head
1. **`*_proto_imprint` (FG-BG Prototype Weight Imprinting — `+0` tham số, giữ nguyên kiến trúc gốc):**
   - Giữ nguyên 8 hàng trọng số COCO đã remap; với 39 lớp mới, trực giao hóa prototype theo phương nền $\hat{b}_s = \text{Norm}(\mu_s^{\text{bg}})$ để $\langle p_{s, c}^{\perp}, \mu_s^{\text{bg}} \rangle = 0$:
     $$p_{s, c}^{\perp} = \text{Norm}\!\left(p_{s, c} - \langle p_{s, c}, \hat{b}_s \rangle \hat{b}_s\right), \quad w_{s, c}^{(0)} = 0.25 \cdot \bar{\alpha}_{s,\text{COCO}} \cdot p_{s, c}^{\perp}$$
   - Gán trực tiếp $w_{s, c}^{(0)}$ vào `Conv2d(128, 47, 1)` và giữ bias tiền nghiệm $b_0$ của Ultralytics (tránh nổ `cls_loss` trên 8.400 ô lưới nền ở epoch đầu), sau đó fine-tune 50 epochs bình thường (`freeze=10/11`, `AdamW`, `lr0=0.0005`, `mosaic=0.0`, `val=False`).
   - **Ưu điểm triển khai biên:** File `last.pt` là mô hình YOLOv8s / YOLO11s chuẩn 100%, không thêm tầng tùy chỉnh, tải và export ONNX/NCNN/RKNN trực tiếp.

2. **`*_bg_cosine_proto` (`BGPrototypeCosineHead` — `+387` tham số, hướng TFA cho ngụy trang):**
   - Thay tầng tuyến tính `Conv2d(128, 47, 1)` bằng bộ phân loại Cosine có trừ nền:
     $$\text{logit}_{s, c}(x, y) = \tau_s \cdot \left\langle \text{Norm}\!\left(f_s(x, y) - \mu_s^{\text{bg}}\right), \; \text{Norm}(w_{s, c}) \right\rangle + b_{s, c}$$
   - Khởi tạo $\mu_s^{\text{bg}}$ từ nền Support (cho phép tinh chỉnh theo Neck), khởi tạo $w_{s, c}$ từ hướng COCO chuẩn hóa (8 lớp trùng) và FG-BG Prototype (39 lớp mới), đặt `logit_scale` $\tau_s = 6.0$ (nhóm `weight_decay=0.0`) và bias đồng nhất $b_0$.
   - Chuẩn hóa L2 cả đặc trưng lẫn trọng số giúp triệt tiêu chênh lệch biên độ giữa 8 lớp quen COCO và 39 lớp mới; chỉ dùng các phép toán ATen chuẩn (`Sub`, `L2Norm`, `Conv2d`, `Mul`, `Add`).

### 3.4. Bảng đối chiếu kết quả Prototype vs Fine-tune (`Mean ± Std`, 3 seeds)

| Phương pháp | k-shot | All AP (47) | AP50 | AP75 | Non-Exact (39) | Strictly Novel (32) | Overlap (8) | Độ trễ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8s_rich_backbone` *(Baseline)* | 1-shot | 6.00 ± 0.65 | 8.56 ± 1.08 | 6.39 ± 0.72 | 3.55 ± 0.40 | — | 17.93 ± 2.37 | 4.33 ms |
| `v8s_proto_imprint` | 1-shot | 5.86 ± 0.35 | 8.86 ± 0.83 | 6.18 ± 0.21 | 3.70 ± 0.61 | 3.23 ± 0.29 | 16.40 ± 1.94 | 4.93 ms |
| `v8s_bg_cosine_proto` | 1-shot | 5.97 ± 0.29 | 9.32 ± 0.68 | 6.20 ± 0.33 | 4.29 ± 0.30 | 3.75 ± 0.18 | 14.19 ± 2.06 | 4.63 ms |
| `yolo11s_spatial_attn` *(Baseline)* | 1-shot | 6.72 ± 0.45 | 9.58 ± 0.68 | 6.96 ± 0.54 | 4.08 ± 0.63 | — | 19.58 ± 1.71 | 4.34 ms |
| **`yolo11s_proto_imprint`** | 1-shot | **7.51 ± 0.16** | **11.36 ± 0.05** | **7.79 ± 0.28** | **4.68 ± 0.34** | **4.28 ± 0.15** | **21.31 ± 1.78** | 4.80 ms |
| `yolo11s_bg_cosine_proto` | 1-shot | 6.40 ± 0.74 | 10.09 ± 0.88 | 6.60 ± 0.82 | 4.37 ± 0.43 | 3.99 ± 0.23 | 16.32 ± 2.60 | 4.70 ms |
| `v8s_rich_backbone` *(Baseline)* | 5-shot | 13.56 ± 0.12 | 19.82 ± 0.39 | 14.34 ± 0.20 | 10.84 ± 0.33 | — | 26.81 ± 0.88 | 4.38 ms |
| `v8s_proto_imprint` | 5-shot | 14.37 ± 0.20 | 20.82 ± 0.28 | 15.40 ± 0.13 | 11.62 ± 0.14 | 10.95 ± 0.05 | 27.77 ± 0.59 | 4.60 ms |
| `v8s_bg_cosine_proto` | 5-shot | 14.22 ± 0.12 | 21.11 ± 0.66 | 14.98 ± 0.41 | 11.94 ± 0.23 | 11.17 ± 0.09 | 25.33 ± 0.74 | 4.67 ms |
| `yolo11s_spatial_attn` *(Baseline)* | 5-shot | 14.34 ± 0.26 | 20.79 ± 0.44 | 15.01 ± 0.17 | 11.60 ± 0.27 | — | 27.69 ± 0.57 | 4.31 ms |
| `yolo11s_proto_imprint` | 5-shot | 15.68 ± 0.37 | 22.14 ± 0.61 | **16.67 ± 0.56** | **13.11 ± 0.25** | 12.47 ± 0.32 | 28.18 ± 1.08 | 4.64 ms |
| **`yolo11s_bg_cosine_proto`** | 5-shot | **16.01 ± 0.31** | **22.98 ± 0.13** | 16.65 ± 0.19 | 12.94 ± 0.23 | **12.51 ± 0.33** | **30.98 ± 1.25** | 4.70 ms |

### 3.5. Tập Test Sạch Song Song (`test_clean`) & COCO JSON Đã Sửa Trùng ID (`code/step1b_clean_dataset.py`)

Kiểm toán bản phát hành gốc `CAMO-FS` (`danhnt/camo-fs-dataset` v4, `split1`) phát hiện các dị thường có sẵn trong dữ liệu nguồn: `2` ảnh Test trùng 100% với Support (`1801`≡`1795` [Crab], `0985`≡`2606` [Spider]), `11` ảnh bản sao trong Test (gồm `1006` bị gán nhầm nhãn `Worm` của `1425` [Lizard]), `2` box vẽ lặp trên cùng 1 cá thể (`1256` [Horse], `1277` [Pig]), và `1.136` `annotation_id` trùng trong `camo5_test_split1.json` (gây ghi đè khi nạp bằng `pycocotools`).

Để bảo toàn đối chiếu 1–1 với bài báo FS-CDIS, tập Support (`197` ảnh / `235` boxes) và `test/` gốc (`2.655` ảnh / `3.108` boxes) được **giữ nguyên**, đồng thời bổ sung song song:
- **`test_clean/` (`2.642` ảnh / `3.093` boxes, `47/47` lớp)** + `runs/configs/camo_test_clean.yaml` + kê khai chi tiết trong `results/test_clean_manifest.json`.
- **`coco_annotations/` (trên Kaggle v2):** `camo5_test_split1_reindexed.json` (`1..3108`), `camo5_test_clean_split1.json` (`1..3093`), và `camo5_support_5shot_merged.json` (`1..235`) đều có `annotation_id` duy nhất và giữ nguyên `segmentation` polygon.

Chấm lại cả 8 checkpoint `k5_seed0` (`weights/last.pt`, không huấn luyện lại, chi tiết trong `results/test_clean_comparison.md`):

| Biến thể (`k5_seed0`) | Official All AP (2.655) | Clean All AP (2.642) | Δ AP | Clean AP50 | Clean Non-Exact (39) | Clean StrictNovel (32) | Clean Overlap (8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8s_rich_backbone` | 13.70 | **13.60** | -0.10 | 19.94 | 11.02 | 10.33 | 26.18 |
| `v8n_nomosaic_stable` | 8.64 | **8.50** | -0.13 | 12.93 | 6.78 | 5.95 | 16.92 |
| `yolo11s_spatial_attn` | 14.63 | **14.51** | -0.12 | 21.10 | 11.64 | 11.40 | 28.48 |
| `yolo11n_spatial_attn` | 9.15 | **9.10** | -0.05 | 13.56 | 7.84 | 6.80 | 15.26 |
| `v8s_proto_imprint` | 14.54 | **14.39** | -0.14 | 21.00 | 11.68 | 10.75 | 27.64 |
| `v8s_bg_cosine_proto` | 14.05 | **14.00** | -0.05 | 20.32 | 11.72 | 11.07 | 25.11 |
| `yolo11s_proto_imprint` | 16.19 | **16.16** | -0.03 | 22.82 | 13.41 | 12.43 | 29.59 |
| `yolo11s_bg_cosine_proto` | 16.40 | **16.37** | -0.03 | 23.06 | 13.11 | 12.84 | 32.24 |

Độ lệch chỉ từ `-0.03` đến `-0.14` AP và không thay đổi thứ hạng giữa các mô hình.

### 3.6. Đối chứng Đóng băng vs Mở khóa Backbone (`code/step2c_ablation_unfreeze.py`, `code/step2d_rtdetr_freeze_ablation.py`)

Bổ sung **36 lượt huấn luyện đối chứng** trên GPU cục bộ (`RTX 5060 Laptop`, `epochs=50`, `batch=8`, `imgsz=640`, `mosaic=0.0`, `val=False`, chấm duy nhất `weights/last.pt` trên `2.655` ảnh Test gốc, đủ `k = 1, 2, 3, 5` × `3` seeds `0, 1, 2`; các file checkpoint `.pt` giữ ngoài Git):

1. **Mở khóa toàn bộ mạng trên YOLO (`freeze=0` vs `freeze=10/11`, `Ultralytics val`, `ddof=0` — `results/unfreeze_ablation_report.md`):**

| Mô hình | 1-shot (F10/11 → F0) | 2-shot (F10/11 → F0) | 3-shot (F10/11 → F0) | 5-shot (F10/11 → F0) | Δ AP tại 5-shot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `YOLOv8s` (`v8s_unfrozen`) | 6.00 → **1.75 ± 0.30** | 8.50 → **3.17 ± 0.73** | 10.46 → **5.29 ± 0.24** | 13.56 → **7.06 ± 0.40** | **-6.50** |
| `YOLO11s` (`yolo11s_unfrozen`) | 6.72 → **1.84 ± 0.45** | 9.51 → **2.74 ± 0.38** | 11.77 → **5.05 ± 0.46** | 14.34 → **7.01 ± 0.43** | **-7.33** |

2. **Khóa Backbone `HGNetV2` trên `RT-DETR-L` (`freeze=10` tầng `0..9`, `optimizer='auto'`, `pycocotools COCOeval` trên GT đã sửa ID, `ddof=1` — `results/rtdetr_freeze_ablation_report.md`):**

| k-shot | `freeze=0` đối chứng (COCO AP) | **`freeze=10` Local (COCO AP)** | Δ Mean AP | `freeze=10` (`Ultralytics`) | Overlap (8) | Non-Exact (39) | StrictNovel (32) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-shot** | 7.79 ± 0.62 | **9.87 ± 1.40** | **+2.08** | 9.84 ± 1.38 | 42.65 ± 4.27 | 3.15 ± 0.82 | 2.96 ± 0.59 |
| **2-shot** | 11.28 ± 1.77 | **13.81 ± 1.82** | **+2.52** | 13.78 ± 1.86 | 43.93 ± 2.99 | 7.63 ± 1.61 | 6.79 ± 0.41 |
| **3-shot** | 16.92 ± 2.17 | **18.69 ± 1.60** | **+1.77** | 18.57 ± 1.60 | 46.94 ± 1.73 | 12.90 ± 1.58 | 12.28 ± 0.41 |
| **5-shot** | 24.23 ± 0.98 | **24.41 ± 0.79** | **+0.18** | 24.31 ± 0.77 | 47.80 ± 1.35 | 19.61 ± 0.82 | 18.56 ± 0.47 |

*(Tại `5-shot, seed=0`, `RT-DETR-L freeze=10` đạt **`25.31` COCO AP** [`AP50: 31.94`, `AP75: 26.54`]; checkpoint `runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt` đã đóng gói sẵn trong repo: kích thước `66.408.509 B`, SHA-256 `671c4897a00242ecf3e1a9c50dcac3a884a11c43ea15f17050c4507de56e58f2`. Hai seed còn lại ở 5-shot là `23.88` và `24.04` — bản phân rã lỗi chi tiết cho Mục 7 báo cáo CS406 lưu tại `results/cs406_freeze10_k5/`.)*

---

## 4. Hướng dẫn cài đặt và chạy lại

### Bước 1: Cài đặt thư viện Python
```bash
pip install -r requirements.txt
```
*(Đã kiểm thử trên `Python 3.13.15`, `torch 2.14.1+cu130`, `ultralytics 8.4.210`, `opencv-python 5.0.0`, `numpy 2.5.3`, `pyyaml 6.0.3`, `onnxruntime 1.20.1`).*

### Bước 2: Tải dữ liệu từ Kaggle và đặt đúng thư mục
1. Tải dataset từ [`nguynthphngtuyn/camo-fs-fewshot-yolo-processed`](https://www.kaggle.com/datasets/nguynthphngtuyn/camo-fs-fewshot-yolo-processed), copy `processed_data/` vào `runs/processed_data/`:
   ```text
   runs/processed_data/
   ├── k1_seed0/ ... k5_seed2/   (12 tập k-shot lồng nhau)
   ├── test/                     (2.655 ảnh + nhãn YOLO gốc)
   ├── test_clean/               (2.642 ảnh + nhãn YOLO sạch song song)
   └── coco_annotations/         (3 file COCO JSON đã đánh lại annotation_id 1..N)
   ```
2. Cập nhật `path:` trong `runs/configs/*.yaml` theo đường dẫn trên máy hiện tại:
   ```bash
   python -c "from pathlib import Path; target = (Path('runs/processed_data').resolve().as_posix()); [p.write_text('\n'.join([f'path: {target}' if l.startswith('path:') else l for l in p.read_text(encoding='utf-8').splitlines()]) + '\n', encoding='utf-8') for p in Path('runs/configs').glob('*.yaml')]"
   ```

### Bước 3: Kiểm thử, huấn luyện Prototype & đánh giá `last.pt`
```bash
# Kiểm thử đơn vị pipeline dữ liệu (CPU)
python code/test_week1_pipeline.py

# Kiểm thử nhanh 1 epoch các mô hình Prototype
python code/step2b_prototype_yolo.py --sanity-test --config-dir runs/configs

# Huấn luyện & đánh giá đầy đủ 4 biến thể Prototype (k=1, 5; 3 seeds)
python code/step2b_prototype_yolo.py --config-dir runs/configs --runs-dir runs/models --results-dir results --overlap-json results/class_overlap.json --k-shots 1 5 --seeds 0 1 2

# Đánh giá lại checkpoint chuẩn (Fine-tune hoặc *_proto_imprint) trên Official Test hoặc Test Clean
yolo val model=runs/models/yolo11s_proto_imprint_k5_seed0/weights/last.pt data=runs/configs/camo_test.yaml split=test imgsz=640
yolo val model=runs/models/yolo11s_proto_imprint_k5_seed0/weights/last.pt data=runs/configs/camo_test_clean.yaml split=test imgsz=640

# Đánh giá lại checkpoint *_bg_cosine_proto (cần code/ trong PYTHONPATH để nạp BGPrototypeCosineHead)
PYTHONPATH=code yolo val model=runs/models/yolo11s_bg_cosine_proto_k5_seed0/weights/last.pt data=runs/configs/camo_test.yaml split=test imgsz=640

# Tái tạo test_clean + COCO JSON re-indexed & chấm đối chiếu 8 checkpoint
python code/step1b_clean_dataset.py --raw-test-json <PATH_TO_RAW_camo5_test_split1.json> --eval-clean

# Đối chứng mở khóa toàn bộ mạng (freeze=0) trên YOLOv8s & YOLO11s (24 lượt)
python code/step2c_ablation_unfreeze.py --k-shots 1 2 3 5 --seeds 0 1 2

# Đối chứng khóa Backbone HGNetV2 (freeze=10) trên RT-DETR-L (12 lượt, kèm COCOeval)
python code/step2d_rtdetr_freeze_ablation.py --k-shots 1 2 3 5 --seeds 0 1 2

# Chấm lại hoặc suy luận nhanh trên checkpoint RT-DETR-L freeze=10 (k5_seed0) đóng gói sẵn
yolo val model=runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt data=runs/configs/camo_test.yaml split=test imgsz=640
yolo predict model=runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt source=runs/processed_data/test/images imgsz=640 conf=0.25

# Demo suy luận & xuất ảnh phân tích ca tốt/xấu trên tập Test (Bước 4)
python code/step4_cameraless_trap_demo.py --weights runs/models/v8s_rich_backbone_k5_seed0/weights/last.pt --test-images runs/processed_data/test/images --out-dir results/qualitative_demo
```
*(Trên PowerShell Windows, thay `PYTHONPATH=code ...` bằng `$env:PYTHONPATH="code"; yolo val ...`).*
