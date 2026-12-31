# CAMO-FS Few-Shot YOLO & RT-DETR-L (`freeze=10`) — CS406

> **Đồ án môn học CS406 – Xử lý Ảnh và Ứng dụng (UIT):** *Nhận diện sinh vật ngụy trang ít mẫu trên bộ dữ liệu CAMO-FS và triển khai thời gian thực trên thiết bị biên.*

---

## 1. Project

### 1.1. Mô tả bài toán & Phạm vi kho mã nguồn
- **Input:** Ảnh RGB kích thước bất kỳ (đổi cỡ `640×640` với Letterbox cho họ YOLO / trực tiếp `640×640` cho RT-DETR-L) hoặc khung hình video.
- **Processing:** Tinh chỉnh (fine-tune) có kiểm soát các mô hình tiền huấn luyện trên MS-COCO bằng $k \in \{1, 2, 3, 5\}$ mẫu/lớp (tập Support lồng nhau + tô xám 2 pha `pixel=114`), kết hợp hai cơ chế khởi tạo đầu phân loại bằng **FG-BG Support Prototype** (`Proto Imprint` và `BGPrototypeCosineHead`).
- **Output:** Tập dự đoán gồm khung bao `(x1, y1, x2, y2)`, nhãn lớp thuộc `47` lớp CAMO-FS (`0..46`) và độ tin cậy `score ∈ [0, 1]`.
- **Evaluation:** Box AP (`mAP@50:95`), `AP50`, `AP75` trên `2.655` ảnh Test gốc (`3.108` boxes) và kiểm chứng song song trên `2.642` ảnh `test_clean`, tách rõ 3 nhóm lớp: **COCO-Overlap (8 lớp)**, **Non-Exact (39 lớp)** và **Strict Novel (32 lớp)**.
- **Phạm vi phụ trách:** Repository này chứa trọn bộ phần **chuẩn hóa dữ liệu CAMO-FS**, **họ YOLO (Fine-tune + Few-Shot Prototype + đối chứng `freeze=0`)**, **đối chứng `RT-DETR-L` khóa Backbone (`freeze=10`) kèm phân rã lỗi Mục 7**, và **script suy luận/demo độc lập**. Các thành phần khác của nhóm (`RT-DETR-L freeze=0`, `iFS-RCNN`, `YOLO26s` và triển khai `RKNN/Orange Pi 5 Pro + OAK-D-S2`) nằm trên các nhánh tương ứng của repo nhóm `bowboochua9/dl-cs406-camo-fs` (`tai/transformer`, `nguyen/rcnn`, `bao/edge-benchmark`).

### 1.2. Cấu trúc thư mục
```text
camo_yolo_project/
├── README.md                              # Hướng dẫn chuẩn CS406 (Project → Installation → Dataset → Training → Testing → Demo)
├── EXPERIMENTAL_DESIGN.md                 # Đặc tả thiết kế thực nghiệm có kiểm soát (5 trục, 84 + 36 lượt chạy)
├── requirements.txt                       # Danh sách thư viện Python
├── code/
│   ├── README.md                          # Bảng tóm tắt chi tiết từng script
│   ├── step0_audit_data.py                # [Dataset] Kiểm toán ảnh/nhãn, độ phân giải W/H, phân nhóm 47 lớp vs COCO
│   ├── step1_build_kshot.py               # [Dataset] Gộp subsplit, sinh 12 tập k-shot lồng nhau & tô xám 2 pha 114
│   ├── step1b_clean_dataset.py            # [Dataset] Tạo test_clean (2.642 ảnh), đánh lại annotation_id 1..N, chấm đối chiếu
│   ├── step2_screen_models.py             # [Training] 5 biến thể YOLO Fine-tune cơ sở (60 lượt)
│   ├── proto_modules.py                   # [Training] Trích FG-BG Prototype, chẩn đoán Epoch-0, BGPrototypeCosineHead
│   ├── step2b_prototype_yolo.py           # [Training] 4 biến thể Few-Shot Prototype YOLO (24 lượt) + --diagnose-features
│   ├── step2c_ablation_unfreeze.py        # [Training] Đối chứng mở khóa toàn mạng YOLO freeze=0 (24 lượt)
│   ├── step2d_rtdetr_freeze_ablation.py   # [Training] Đối chứng RT-DETR-L khóa Backbone HGNetV2 freeze=10 (12 lượt)
│   ├── kaggle_rtdetr_l_freeze10_k5_s0.ipynb # [Training] Notebook Kaggle đối chứng RT-DETR-L freeze=10 (k5_seed0)
│   ├── step3_analyze_errors.py            # [Testing] Phân rã lỗi cấp đối tượng, bỏ sót theo kích thước & AP từng lớp (Mục 7)
│   ├── infer.py                           # [Inference/Demo] Suy luận độc lập trên 1 ảnh / thư mục ảnh / video (mọi checkpoint)
│   ├── step4_cameraless_trap_demo.py      # [Demo] Mô phỏng bẫy ảnh trên tập Test, lọc top5_good/top5_bad & kiểm tra export
│   └── test_week1_pipeline.py             # [Unit Test] Kiểm thử tự động trên CPU cho Bước 0 & Bước 1
├── runs/
│   ├── configs/                           # 14 file .yaml (12 tập k-shot, camo_test.yaml, camo_test_clean.yaml)
│   └── models/                            # 9 checkpoint k5_seed0 đóng gói sẵn (chỉ weights/last.pt, 0 best.pt)
└── results/
    ├── class_overlap.json                 # Phân nhóm 8 Overlap / 7 Semantic Family / 32 Strict Novel
    ├── model_stability_raw.csv & .md      # 60 lượt YOLO Fine-tune cơ sở
    ├── prototype_experiment_raw.csv & .md # 24 lượt Few-Shot Prototype YOLO
    ├── test_clean_manifest.json & .csv/.md# Kiểm định song song Official Test (2.655) vs Test Clean (2.642)
    ├── unfreeze_ablation_raw.csv & .md    # 24 lượt đối chứng YOLO freeze=0
    ├── rtdetr_freeze_ablation_raw.csv/.md # 12 lượt đối chứng RT-DETR-L freeze=10
    ├── CS406_doi_chieu_Bang3.md           # Bảng đối chiếu SD mẫu (ddof=1) cho Bảng 3, Hình 3 & Mục 6.4
    └── cs406_freeze10_k5/                 # Bảng phân rã lỗi chi tiết Mục 7 & Hình 4d–e (RT-DETR-L freeze=10)
```

---

## 2. Installation

### 2.1. Môi trường đã kiểm thử
- **Phần cứng:** `NVIDIA GeForce RTX 5060 Laptop GPU` (`8 GB VRAM`)
- **Phần mềm:** `Python 3.13.15`, `PyTorch 2.14.1+cu130`, `Ultralytics 8.4.210`, `OpenCV 5.0.0`, `NumPy 2.5.3`, `PyYAML 6.0.3`, `pycocotools`, `onnxruntime 1.20.1`

### 2.2. Cài đặt thư viện
```bash
git clone https://github.com/Alice0602/Camo_fewshot.git
cd Camo_fewshot
pip install -r requirements.txt
```
*(Nếu dùng GPU NVIDIA, cài bản `torch`/`torchvision` tương thích CUDA theo [pytorch.org](https://pytorch.org/get-started/locally/) trước khi chạy `pip install -r requirements.txt`.)*

### 2.3. Kiểm thử nhanh môi trường (CPU, không cần dữ liệu thật)
```bash
python code/test_week1_pipeline.py
```

---

## 3. Dataset

### 3.1. Nguồn dữ liệu & Thống kê CAMO-FS
- **Nguồn gốc công khai:** Bộ dữ liệu **CAMO-FS** (`danhnt/camo-fs-dataset`, phiên bản 4, tập chia `split1`) trên [Kaggle](https://www.kaggle.com/datasets/danhnt/camo-fs-dataset/versions/4), gồm **`2.852`** ảnh RGB thuộc **`47`** lớp (`197` ảnh Support / `235` boxes — gồm `38` ảnh chứa 2 đối tượng; `2.655` ảnh Test / `3.108` boxes; `0` ảnh giao giữa Support và Test).
- **Độ phân giải & phân bố:** Chiều rộng `154–7.360 px` (trung vị `793,5`, TB `911,4`), chiều cao `141–4.912 px` (trung vị `600`, TB `641,9`). Tập Test có trung vị `32` boxes/lớp (`Bird: 363`, `Body_Painting: 347`, `Insect: 228` vs `Tiger: 6`, `Scorpion: 7`, `Mouse: 8`).
- **Phân tầng 47 lớp so với MS-COCO (`results/class_overlap.json`):** `8` lớp trùng trực tiếp (`Bird`, `Bear`, `Cat`, `Dog`, `Elephant`, `Giraffe`, `Horse`, `Mouse`), `7` lớp gần ngữ nghĩa (`Semantic Family`), và `32` lớp mới theo tiêu chí chặt (`Strict Novel`); nhóm `Non-Exact = 39` lớp (`7 + 32`).

### 3.2. Cách tải / tái tạo thư mục `runs/processed_data/` (giữ ngoài Git)

**Cách A — Tải trực tiếp bản đã tiền xử lý từ Kaggle Dataset v2** (công khai, khuyến nghị):
- Link: [`nguynthphngtuyn/camo-fs-fewshot-yolo-processed`](https://www.kaggle.com/datasets/nguynthphngtuyn/camo-fs-fewshot-yolo-processed)
- Giải nén thư mục `processed_data/` vào `runs/processed_data/`:
```text
runs/processed_data/
├── k1_seed0/ ... k5_seed2/   # 12 tập k-shot lồng nhau (đã tô xám 2 pha pixel=114)
├── test/                     # 2.655 ảnh + nhãn YOLO gốc (3.108 boxes)
├── test_clean/               # 2.642 ảnh + nhãn YOLO sạch song song (3.093 boxes)
└── coco_annotations/         # 3 file COCO JSON đã đánh lại annotation_id 1..N
```

**Cách B — Tự tái tạo hoàn toàn từ bộ gốc công khai [`danhnt/camo-fs-dataset` v4](https://www.kaggle.com/datasets/danhnt/camo-fs-dataset/versions/4):**
```bash
# Bước 0: Kiểm toán dữ liệu, đo độ phân giải & phân tầng 47 lớp vs COCO
python code/step0_audit_data.py --data-root <CAMO_DATA_ROOT> --out-md results/DATA_CHECK.md --out-json results/class_overlap.json

# Bước 1: Hợp nhất 47 subsplit (sửa 3 ID trùng), sinh 12 tập k-shot lồng nhau & tô xám 2 pha pixel=114
python code/step1_build_kshot.py --data-root <CAMO_DATA_ROOT> --out-dir runs/processed_data --config-dir runs/configs

# Bước 1b: Tạo tập test_clean song song (2.642 ảnh) và COCO JSON đánh lại annotation_id 1..N (sửa 1.136 ID trùng)
python code/step1b_clean_dataset.py --raw-test-json <CAMO_DATA_ROOT>/few-shot-annotations/camo5_test_split1.json --merged-support-json runs/processed_data/coco_annotations/camo5_support_5shot_merged.json
```

**Cập nhật đường dẫn YAML theo máy hiện tại** (chạy 1 lần sau khi giải nén Cách A để `yolo val` chạy ngay không phụ thuộc đường dẫn Windows cũ):
```bash
python -c "from pathlib import Path; target = Path('runs/processed_data').resolve().as_posix(); [p.write_text('\n'.join([f'path: {target}' if l.startswith('path:') else l for l in p.read_text(encoding='utf-8').splitlines()]) + '\n', encoding='utf-8') for p in Path('runs/configs').glob('*.yaml')]"
```

---

## 4. Training

### 4.1. Thiết kế thực nghiệm có kiểm soát (chi tiết tại [`EXPERIMENTAL_DESIGN.md`](EXPERIMENTAL_DESIGN.md))
Toàn bộ **120 lượt huấn luyện** (`60` YOLO Fine-tune + `24` Few-Shot Prototype + `24` YOLO `freeze=0` + `12` RT-DETR-L `freeze=10`) tuân thủ nghiêm ngặt giao thức chống rò rỉ dữ liệu: `epochs=50`, `batch=8`, `imgsz=640`, `val=False` trong khi huấn luyện (`val` trỏ về tập Support), **chỉ lưu và đánh giá duy nhất trên `weights/last.pt`** (tuyệt đối không chọn `best.pt` theo tập Test).

| # | Phiên bản (`variant`) | Trục kiểm chứng | Tổng Params | Tầng khóa (`freeze`) | Trainable | `lr0` | `mosaic` | Head | Số run |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :-: |
| 1 | `v8n_baseline` | Mốc gốc theo đề cương | `3,15M` | `0..9` (`40.4%`) | `1,88M` | `1e-3` | `1.0` | Linear `Conv2d` | 12 |
| 2 | `v8n_nomosaic_stable` | T1: Tắt Mosaic + hạ `lr0` | `3,15M` | `0..9` (`40.4%`) | `1,88M` | `5e-4` | `0.0` | Linear `Conv2d` | 12 |
| 3 | `v8s_rich_backbone` | T1: Tăng dung lượng Backbone (`s`) | `11,15M` | `0..9` (`45.5%`) | `6,07M` | `5e-4` | `0.0` | Linear `Conv2d` | 12 |
| 4 | `yolo11n_spatial_attn` | T1: `C3k2 + C2PSA` (nano) | `2,62M` | `0..10` (`52.2%`) | `1,25M` | `5e-4` | `0.0` | Linear `Conv2d` | 12 |
| 5 | `yolo11s_spatial_attn` | T1: `C3k2 + C2PSA` (small) | `9,45M` | `0..10` (`57.6%`) | `4,00M` | `5e-4` | `0.0` | Linear `Conv2d` | 12 |
| 6 | `v8s_proto_imprint` | T3: FG-BG Imprint (`+0` params) | `11,15M` | `0..9` (`45.5%`) | `6,07M` | `5e-4` | `0.0` | Linear + Imprint | 6 |
| 7 | `v8s_bg_cosine_proto` | T3: Cosine trừ nền (`+387` params) | `11,15M` | `0..9` (`45.5%`) | `6,07M` | `5e-4` | `0.0` | `BGPrototypeCosineHead` | 6 |
| 8 | `yolo11s_proto_imprint` | T3 trên YOLO11s (`+0` params) | `9,45M` | `0..10` (`57.6%`) | `4,00M` | `5e-4` | `0.0` | Linear + Imprint | 6 |
| 9 | `yolo11s_bg_cosine_proto` | T3 trên YOLO11s (`+387` params) | `9,45M` | `0..10` (`57.6%`) | `4,00M` | `5e-4` | `0.0` | `BGPrototypeCosineHead` | 6 |
| 10 | `rtdetr_l_freeze10` | T2: Khóa Backbone `HGNetV2` | `32,90M` | `0..9` (`41.2%`) | `19,35M` | `auto` | `0.0` | Transformer Decoder | 12 |

### 4.2. Cơ chế Few-Shot Prototype (`code/proto_modules.py`, `code/step2b_prototype_yolo.py`)
1. **Trích FG-BG Support Prototype (chỉ dùng ảnh Support, không chạm Test):** Trích bản đồ đặc trưng 128 chiều tại `P3/P4/P5` ngay trước `Detect.cv3[s][-1]` (`RoIAlign 3×3` với trọng số trung tâm `[1,2,1; 2,4,2; 1,2,1]/16`), tính vector trung bình nền $\mu_s^{\text{bg}}$ ngoài mọi hộp GT và vùng đệm xám `114`, tạo prototype đơn vị $p_{s, c} = \text{Norm}(\frac{1}{k}\sum_{i \in \mathcal{S}_c} \text{Norm}(f_{s, i}^{\text{fg}} - \mu_s^{\text{bg}}))$.
2. **`*_proto_imprint` (`+0` tham số):** Giữ 8 hàng trọng số COCO đã remap; trực giao hóa $p_{s, c}$ theo phương nền rồi nhân $0.25 \cdot \bar{\alpha}_{s,\text{COCO}}$ gán vào 39 hàng lớp mới của `Conv2d(128, 47, 1)` — giữ 100% kiến trúc chuẩn YOLO.
3. **`*_bg_cosine_proto` (`+387` tham số):** Thay tầng cuối bằng `BGPrototypeCosineHead`: $\text{logit}_{s, c}(x, y) = \tau_s \langle \text{Norm}(f_s(x, y) - \mu_s^{\text{bg}}), \text{Norm}(w_{s, c}) \rangle + b_{s, c}$ ($\tau_s = 6.0$, `weight_decay=0.0`).

### 4.3. Lệnh huấn luyện đầy đủ
```bash
# 1. Chẩn đoán đặc trưng Epoch-0 trước khi tinh chỉnh (Mục 4.3: ||bg_mean|| & cosine margin trước/sau trừ nền)
python code/step2b_prototype_yolo.py --diagnose-features

# 2. Huấn luyện 5 biến thể YOLO Fine-tune cơ sở (60 lượt: k=1,2,3,5 x 3 seeds)
python code/step2_screen_models.py --config-dir runs/configs --runs-dir runs/models --results-dir results --overlap-json results/class_overlap.json --k-shots 1 2 3 5 --seeds 0 1 2

# 3. Kiểm thử nhanh 1 epoch & huấn luyện đầy đủ 4 biến thể Few-Shot Prototype (24 lượt: k=1,5 x 3 seeds)
python code/step2b_prototype_yolo.py --sanity-test --config-dir runs/configs
python code/step2b_prototype_yolo.py --config-dir runs/configs --runs-dir runs/models --results-dir results --overlap-json results/class_overlap.json --k-shots 1 5 --seeds 0 1 2

# 4. Đối chứng mở khóa toàn bộ mạng YOLO (freeze=0; 24 lượt)
python code/step2c_ablation_unfreeze.py --k-shots 1 2 3 5 --seeds 0 1 2

# 5. Đối chứng khóa Backbone HGNetV2 trên RT-DETR-L (freeze=10; 12 lượt, kèm pycocotools COCOeval)
python code/step2d_rtdetr_freeze_ablation.py --k-shots 1 2 3 5 --seeds 0 1 2
```

---

## 5. Testing

### 5.1. Danh mục 9 checkpoint `k5_seed0` (`weights/last.pt`) đóng gói sẵn trong repo
*(Tuyệt đối không lưu `best.pt`; tất cả ánh xạ đúng 47 lớp `0..46`.)*

| Nhóm | Biến thể (`k5_seed0`) | Đường dẫn `weights/last.pt` | Kết quả Test (`2.655` ảnh, 3 seeds `ddof=1` trong báo cáo CS406) |
| :--- | :--- | :--- | :--- |
| **Fine-tune** | `v8n_nomosaic_stable` | `runs/models/v8n_nomosaic_stable_k5_seed0/weights/last.pt` | `k5_seed0`: `8.64` Ultra (`8.85` COCO); 3 seeds: `8.92 ± 0.38` (`±0.31` `ddof=0`). |
| **Fine-tune** | `v8s_rich_backbone` | `runs/models/v8s_rich_backbone_k5_seed0/weights/last.pt` | `k5_seed0`: `13.70` Ultra (`13.98` COCO); 3 seeds: `13.56 ± 0.15` (`±0.12` `ddof=0`). |
| **Fine-tune** | `yolo11n_spatial_attn` | `runs/models/yolo11n_spatial_attn_k5_seed0/weights/last.pt` | `k5_seed0`: `9.15` Ultra; 3 seeds: `9.34 ± 0.34` (`±0.28` `ddof=0`). |
| **Fine-tune** | `yolo11s_spatial_attn` | `runs/models/yolo11s_spatial_attn_k5_seed0/weights/last.pt` | `k5_seed0`: `14.63` Ultra (`14.89` COCO); 3 seeds: `14.34 ± 0.32` (`±0.26` `ddof=0`). |
| **Prototype** | `v8s_proto_imprint` | `runs/models/v8s_proto_imprint_k5_seed0/weights/last.pt` | `k5_seed0`: `14.54` Ultra; 3 seeds: `14.37 ± 0.25` (`±0.20` `ddof=0`). |
| **Prototype** | `v8s_bg_cosine_proto` | `runs/models/v8s_bg_cosine_proto_k5_seed0/weights/last.pt` | `k5_seed0`: `14.05` Ultra; 3 seeds: `14.22 ± 0.15` (`±0.12` `ddof=0`). |
| **Prototype** | `yolo11s_proto_imprint` | `runs/models/yolo11s_proto_imprint_k5_seed0/weights/last.pt` | `k5_seed0`: `16.19` Ultra; 3 seeds: `15.68 ± 0.45` (`±0.37` `ddof=0`). |
| **Prototype** | `yolo11s_bg_cosine_proto` | `runs/models/yolo11s_bg_cosine_proto_k5_seed0/weights/last.pt` | `k5_seed0`: **`16.40`** Ultra; 3 seeds: **`16.01 ± 0.37`** `ddof=1` (`±0.31` `ddof=0`). |
| **Transformer** | `rtdetr_l_freeze10` | `runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt` | `k5_seed0`: **`25.31`** COCO (`25.19` Ultra); 3 seeds: **`24.41 ± 0.79`** COCO (`ddof=1`). |

*(Lưu ý quy ước độ lệch chuẩn: các file `*_report.md` sinh tự động từ `step2/step2b/step2c` dùng `np.std(..., ddof=0)`, trong khi báo cáo CS406 và `results/CS406_doi_chieu_Bang3.md` chuẩn hóa sang độ lệch chuẩn mẫu `ddof=1` cho cả `Ultralytics` và `COCOeval`.)*

### 5.2. Tóm tắt kết quả đối chứng chính

#### a) Few-Shot Prototype vs Fine-tune (`results/prototype_experiment_report.md`, `Ultralytics val`, 3 seeds)
| Phương pháp | 1-shot All AP | 5-shot All AP (`ddof=0` / `ddof=1`) | 5-shot Non-Exact (39) | 5-shot StrictNovel (32) | 5-shot Overlap (8) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v8s_rich_backbone` *(Baseline)* | 6.00 | 13.56 (±0.12 / ±0.15) | 10.84 | — | 26.81 |
| `v8s_proto_imprint` | 5.86 | 14.37 (±0.20 / ±0.25) | 11.62 | 10.95 | 27.77 |
| `v8s_bg_cosine_proto` | 5.97 | 14.22 (±0.12 / ±0.15) | 11.94 | 11.17 | 25.33 |
| `yolo11s_spatial_attn` *(Baseline)* | 6.72 | 14.34 (±0.26 / ±0.32) | 11.60 | — | 27.69 |
| `yolo11s_proto_imprint` | **7.51** | 15.68 (±0.37 / ±0.45) | **13.11** | 12.47 | 28.18 |
| **`yolo11s_bg_cosine_proto`** | 6.40 | **16.01** (±0.31 / **±0.37**) | 12.94 | **12.51** | **30.98** |

#### b) Đóng băng vs Mở khóa Backbone (`results/unfreeze_ablation_report.md` & `results/rtdetr_freeze_ablation_report.md`)
- **YOLO mở khóa (`freeze=0` vs `freeze=10/11`, 5-shot, `Ultralytics val`):** `YOLOv8s` sụt `13.56 → 7.06` (`-6.50 AP`); `YOLO11s` sụt `14.34 → 7.01` (`-7.33 AP`).
- **`RT-DETR-L` khóa Backbone `HGNetV2` (`freeze=10` vs `freeze=0`, `pycocotools COCOeval`, `ddof=1`):**

| k-shot | `freeze=0` đối chứng (COCO AP) | **`freeze=10` Local (COCO AP)** | Δ Mean AP | `freeze=10` (`Ultralytics`) | Overlap (8) | Non-Exact (39) | StrictNovel (32) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-shot** | 7.79 ± 0.62 | **9.87 ± 1.40** | **+2.08** | 9.84 ± 1.38 | 42.65 ± 4.27 | 3.15 ± 0.82 | 2.96 ± 0.59 |
| **2-shot** | 11.28 ± 1.77 | **13.81 ± 1.82** | **+2.52** | 13.78 ± 1.86 | 43.93 ± 2.99 | 7.63 ± 1.61 | 6.79 ± 0.41 |
| **3-shot** | 16.92 ± 2.17 | **18.69 ± 1.60** | **+1.77** | 18.57 ± 1.60 | 46.94 ± 1.73 | 12.90 ± 1.58 | 12.28 ± 0.41 |
| **5-shot** | 24.23 ± 0.98 | **24.41 ± 0.79** | **+0.18** | 24.31 ± 0.77 | 47.80 ± 1.35 | 19.61 ± 0.82 | 18.56 ± 0.47 |

*(Tại `5-shot, seed=0`, `RT-DETR-L freeze=10` đạt **`25.31` COCO AP** [`AP50: 31.94`, `AP75: 26.54`]; SHA-256 `671c4897a00242ecf3e1a9c50dcac3a884a11c43ea15f17050c4507de56e58f2`. Chấm trên `test_clean` 8 checkpoint YOLO cho độ lệch `-0.03` đến `-0.14` AP và giữ nguyên thứ hạng — xem `results/test_clean_comparison.md`; với `RT-DETR-L freeze=10` 5-shot qua 3 seeds, COCOeval tăng từ `24.41 ± 0.79` lên `24.44 ± 0.79` — xem `results/CS406_Test_Clean_RTDETR_3seed.csv`.)*

### 5.3. Lệnh kiểm chứng (Evaluation & Failure Case Analysis)
```bash
# 1. Chấm lại checkpoint đóng gói sẵn trên Official Test (2.655 ảnh) & Test Clean (2.642 ảnh)
yolo val model=runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt data=runs/configs/camo_test.yaml split=test imgsz=640
yolo val model=runs/models/yolo11s_proto_imprint_k5_seed0/weights/last.pt data=runs/configs/camo_test.yaml split=test imgsz=640
yolo val model=runs/models/yolo11s_proto_imprint_k5_seed0/weights/last.pt data=runs/configs/camo_test_clean.yaml split=test imgsz=640

# 2. Chấm checkpoint *_bg_cosine_proto (cần code/ trong PYTHONPATH để nạp BGPrototypeCosineHead)
PYTHONPATH=code yolo val model=runs/models/yolo11s_bg_cosine_proto_k5_seed0/weights/last.pt data=runs/configs/camo_test.yaml split=test imgsz=640

# 3. Kiểm chứng mức độ học thuộc trên Support (84.94 AP) vs Test (25.19 AP) của RT-DETR-L freeze=10 (Mục 6.4)
yolo val model=runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt data=runs/configs/camo_k5_seed0.yaml split=val imgsz=640

# 4. Tái lập đối chiếu 8 checkpoint trên tập Test Clean
python code/step1b_clean_dataset.py --eval-clean

# 5. Tái lập bảng phân rã lỗi cấp đối tượng, bỏ sót theo kích thước & AP từng lớp (Mục 7 / Hình 4d–e)
python code/step3_analyze_errors.py --seeds 0 --out-dir results/cs406_freeze10_k5_check
# (Hoặc chạy đủ 3 seed khi có đủ rtdetr_l_freeze10_k5_seed{0,1,2}/weights/last.pt: --seeds 0 1 2)
```
*(Trên PowerShell Windows, thay `PYTHONPATH=code ...` bằng `$env:PYTHONPATH="code"; yolo val ...`.)*

---

## 6. Demo

### 6.1. Suy luận độc lập (`code/infer.py`) — 1 ảnh, thư mục ảnh hoặc video
Script `code/infer.py` tự động thêm `code/` vào `sys.path` nên chạy trực tiếp cho **mọi checkpoint** (YOLO chuẩn, `BGPrototypeCosineHead`, `RT-DETR-L`) mà không cần cấu hình biến môi trường:
```bash
# Suy luận với RT-DETR-L (freeze=10) trên 1 ảnh hoặc thư mục ảnh
python code/infer.py --weights runs/models/rtdetr_l_freeze10_k5_seed0/weights/last.pt --source runs/processed_data/test/images --max-items 20 --conf 0.25 --out-dir results/demo_rtdetr

# Suy luận với YOLO11s + BGPrototypeCosineHead (tự nạp proto_modules.py)
python code/infer.py --weights runs/models/yolo11s_bg_cosine_proto_k5_seed0/weights/last.pt --source runs/processed_data/test/images --max-items 20 --conf 0.25 --out-dir results/demo_bg_cosine

# Suy luận trên tệp video (.mp4/.avi)
python code/infer.py --weights runs/models/v8s_rich_backbone_k5_seed0/weights/last.pt --source <PATH_TO_VIDEO.mp4> --conf 0.25 --out-dir results/demo_video
```

### 6.2. Mô phỏng bẫy ảnh lọc ca tốt/xấu & kiểm tra xuất ONNX/NCNN (`code/step4_cameraless_trap_demo.py`)
```bash
python code/step4_cameraless_trap_demo.py --weights runs/models/v8s_rich_backbone_k5_seed0/weights/last.pt --test-images runs/processed_data/test/images --out-dir results/qualitative_demo --max-images 200 --export-edge
```
*(Ứng dụng bẫy ảnh thời gian thực chạy trực tiếp trên phần cứng **Orange Pi 5 Pro RK3588 NPU + Camera OAK-D-S2** thuộc phần triển khai biên ở nhánh `bao/edge-benchmark` của repo nhóm.)*
