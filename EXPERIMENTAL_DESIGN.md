# Thiết Kế Thực Nghiệm Các Phiên Bản YOLO Trên CAMO-FS

Tài liệu này mô tả đầy đủ thiết kế thực nghiệm có kiểm soát (controlled ablation design), giao thức dữ liệu chống rò rỉ, chi tiết tầng đóng băng, siêu tham số và ma trận đánh giá cho toàn bộ **9 phiên bản YOLO** (5 biến thể Fine-tune + 4 biến thể Few-Shot Prototype; tổng cộng **84 lượt huấn luyện** + **8 lượt kiểm định song song trên `test_clean`**).

---

## 1. Thiết kế Dữ liệu & Giao thức Chống Rò rỉ (`step0`, `step1`, `step1b`)

### 1.1. Nguồn dữ liệu và phân tách Support / Test
- **Bộ dữ liệu gốc:** `CAMO-FS` (`danhnt/camo-fs-dataset`, Kaggle version 4, `split1`), gồm **47 lớp** (`category_id` ánh xạ cố định `0..46`; giữ nguyên chính tả gốc `41: Solider`).
- **Kiểm toán vật lý (`DATA_CHECK.md`):**
  - Tổng ảnh vật lý: **`2.852`** file ảnh (`camouflage_00000000.jpg` đến `camouflage_00002852.jpg`, khuyết `00001601`; lệch 6 ảnh so với con số `2.858` trong bài báo gốc do bản phát hành `split1` đã lọc trước khi đóng gói).
  - Tập Support (`split1`, gộp 47 file `*_5shot_split1.json`, đánh lại `annotation_id = 1..235` để khắc phục 3 ID trùng ở `Fish`/`Moth` và `Lizard`/`Snake`): **`197` ảnh duy nhất / `235` instances** (đúng 5 instances/lớp).
  - Tập Official Test (`camo5_test_split1.json`): **`2.655` ảnh duy nhất / `3.108` instances** (`0` file trùng tên giữa Support và Test).

### 1.2. Lấy mẫu lồng nhau theo $k$-shot & 3 seeds (`step1_build_kshot.py`)
- Bảo toàn tuyệt đối tính chất lồng nhau trong từng seed:
  $$1\text{-shot} \subset 2\text{-shot} \subset 3\text{-shot} \subset 5\text{-shot}$$
- **Quy tắc chọn theo seed:**
  - `seed = 0`: Giữ nguyên thứ tự `official_rank` trong `subsplit/split1/` của tác giả FS-CDIS (`1shot`, `2shot`, `3shot`, `5shot`).
  - `seed = 1, 2`: Hoán vị định thức 5 instances của mỗi lớp bằng `random.Random(seed * 10007 + class_id)` trước khi cắt `[:k]`.
  - Tại `k = 5`, cả 3 seed cùng sử dụng đủ tập Support (`197` ảnh / `235` boxes), còn `seed ∈ {0, 1, 2}` kiểm soát tính ngẫu nhiên của quá trình huấn luyện (thứ tự batch, tăng cường ảnh và khởi tạo ngẫu nhiên 39 hàng lớp mới).

| Mức $k$-shot | Số instances (`seed 0 / 1 / 2`) | Số ảnh huấn luyện (`seed 0 / 1 / 2`) | Số instances mỗi lớp |
| :---: | :---: | :---: | :---: |
| `k = 1` | `47 / 47 / 47` | `47 / 47 / 47` | 1 |
| `k = 2` | `94 / 94 / 94` | `94 / 92 / 90` | 2 |
| `k = 3` | `141 / 141 / 141` | `141 / 132 / 127` | 3 |
| `k = 5` | `235 / 235 / 235` | `197 / 197 / 197` | 5 |

- **Kỹ thuật chống âm tính giả (Two-Phase `pixel = 114` Masking):** Có `38/197` ảnh Support chứa ≥ 2 instances. Khi $k \in \{1, 2, 3\}$ chỉ chọn một phần đối tượng trong ảnh, hàm `mask_unselected_instances_safe` thực hiện tô xám 2 pha:
  1. *Pha 1:* Tô xám `(114, 114, 114)` toàn bộ bounding box **không được chọn** để mô hình không học nhầm chúng thành nền.
  2. *Pha 2:* Đắp lại nguyên vẹn vùng pixel gốc của các bounding box **được chọn** để không cắt lẹm vào vật thể cần học khi 2 box giao nhau hoặc lồng nhau hoàn toàn (ví dụ `camouflage_00002787.jpg`, lớp `Camel`).

### 1.3. Phân tầng 47 lớp để chống thổi phồng điểm từ COCO (`class_overlap.json`)
Vì các trọng số tiền huấn luyện COCO (`yolov8*.pt`, `yolo11*.pt`) đã học sẵn 80 lớp COCO và Ultralytics `8.4.210` tự động sao chép hàng trọng số phân loại (`cls_remap`) cho lớp trùng tên, mọi đánh giá đều tách rõ 3 tầng lớp:

| Nhóm lớp | Số lớp | Danh sách lớp (`yolo_id: Tên`) |
| :--- | :---: | :--- |
| **COCO-Overlap (`Exact`)** | **8** | `10:Bird`, `16:Bear`, `18:Cat`, `20:Dog`, `21:Elephant`, `23:Giraffe`, `26:Horse`, `31:Mouse` |
| **Họ hàng ngữ nghĩa (`Semantic Family`)** | **7** | `19:Deer`, `22:Fox`, `24:Goat`, `28:Leopard`, `29:Lion`, `35:Sea_Lion`, `38:Tiger` |
| **Mới hoàn toàn (`Strictly Pure Novel`)** | **32** | `0:Frog`, `1:Crab`, `2:Dolphin`, `3:Fish`, `4:Octopus`, `5:Seahorse`, `6:Shrimp`, `7:Starfish`, `8:Scorpion`, `9:Spider`, `11:Penguin`, `12:Snail`, `13:Insect`, `14:Moth`, `15:Bat`, `17:Camel`, `25:Hedgehog`, `27:Kangaroo`, `30:Monkey`, `32:Pig`, `33:Rabbit`, `34:Rhino`, `36:Sloth`, `37:Squirrel`, `39:Weasel`, `40:Body_Painting`, `41:Solider`, `42:Crocodile`, `43:Lizard`, `44:Snake`, `45:Turtle`, `46:Worm` |
| **Gộp không trùng tên (`Non-Exact`)** | **39** | Gồm `7 Semantic Family + 32 Strictly Pure Novel` (các lớp không được `cls_remap` từ COCO). |

### 1.4. Tập Test song song `Official Test` vs `Test Clean` (`step1b_clean_dataset.py`)
Kiểm toán nguồn dữ liệu gốc `CAMO-FS` v4 `split1` phát hiện 15 dị thường có sẵn: `2` ảnh Test trùng ảnh Support (`1801`≡`1795` [Crab], `0985`≡`2606` [Spider]), `11` ảnh bản sao trong Test (gồm `1006` gán nhầm nhãn `Worm` của `1425` [Lizard]), `2` box vẽ lặp trên cùng cá thể (`1256` [Horse], `1277` [Pig]), và `1.136` `annotation_id` trùng trong `camo5_test_split1.json` gốc.
- **Chính sách song song (không phá mốc chuẩn):** Giữ nguyên `test/` (`2.655` ảnh / `3.108` boxes) để đối chiếu 1–1 với FS-CDIS; đồng thời phát hành `test_clean/` (`2.642` ảnh / `3.093` boxes, `47/47` lớp) + 3 file COCO JSON đánh lại `annotation_id` duy nhất `1..N` trên Kaggle Dataset v2 (`nguynthphngtuyn/camo-fs-fewshot-yolo-processed`).

---

## 2. Tham số Cố định Dùng chung cho Mọi Phiên bản (Controlled Constants)

Tất cả **84 lượt huấn luyện** đều chạy trên cùng môi trường phần cứng/phần mềm và cố định cùng ngân sách tối ưu hóa để mọi chênh lệch AP phản ánh trực tiếp yếu tố thiết kế đang khảo sát:

| Hạng mục | Giá trị cố định | Mục đích kiểm soát |
| :--- | :--- | :--- |
| **Phần cứng & Phiên bản** | `NVIDIA GeForce RTX 5060 Laptop GPU`, `Python 3.13.15`, `PyTorch 2.14.1+cu130`, `Ultralytics 8.4.210` | Triệt tiêu sai khác từ phiên bản thư viện/CUDA |
| **Ngân sách huấn luyện** | `epochs=50`, `batch=8`, `imgsz=640`, `amp=True` | Công bằng về số lượt cập nhật giữa các phiên bản |
| **Bộ tối ưu hóa** | `optimizer=AdamW`, `lrf=0.01`, `momentum=0.937`, `weight_decay=0.0005`, `warmup_epochs=3.0` | Khác duy nhất `lr0` giữa `v8n_baseline` (`1e-3`) và 8 bản sau (`5e-4`) |
| **Tăng cường dữ liệu cơ sở** | `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `translate=0.1`, `scale=0.5`, `erasing=0.4`, `degrees=0.0`, `mixup=0.0`, `copy_paste=0.0` | Chỉ biến thiên có kiểm soát `mosaic` / `close_mosaic` ở Trục 1 |
| **Tính tái lập & Chống rò rỉ** | `deterministic=True`, `seed ∈ {0, 1, 2}`, **`val=False`** trong khi train | Mô hình **tuyệt đối không nhìn tập Test** trong suốt 50 epochs |
| **Checkpoint đánh giá** | **Chỉ chấm duy nhất `weights/last.pt`** (loại bỏ `best.pt`) | Không chọn epoch theo điểm tập Test |
| **Giao thức chấm độ chính xác** | `model.val(split='test', imgsz=640, batch=16)` trên `camo_test.yaml` (`2.655` ảnh) và kiểm chứng song song trên `camo_test_clean.yaml` (`2.642` ảnh) | Báo cáo `Mean ± Std` trên 3 seeds; phân tách rõ `Ultralytics val` vs `pycocotools COCOeval` |

---

## 3. Lộ trình Thiết kế Thực nghiệm 9 Phiên bản (Controlled Ablation Ladder)

Các phiên bản được thiết kế theo **5 trục kiểm chứng tuần tự**, mỗi bước chỉ thay đổi đúng một nhóm yếu tố so với mốc ngay trước đó:

```text
[Trục 1: Ổn định Few-Shot]       v8n_baseline (mosaic=1.0, lr=1e-3)
                                      │  tắt mosaic, giảm lr0 -> 5e-4
                                      ▼
                                 v8n_nomosaic_stable
                                      │
[Trục 2: Dung lượng Backbone]         ├─────────────────────────────► v8s_rich_backbone (YOLOv8s, freeze=10)
                                      │                                     │
[Trục 3: Kiến trúc C3k2+C2PSA]        ▼                                     ▼
                                 yolo11n_spatial_attn (freeze=11)     yolo11s_spatial_attn (YOLO11s, freeze=11)
                                                                            │
[Trục 4: Prototype Imprint (+0)] v8s_rich_backbone ──► v8s_proto_imprint    ├──► yolo11s_proto_imprint
                                      │                                     │
[Trục 5: BG-Cosine Head (+387)]       └──► v8s_bg_cosine_proto              └──► yolo11s_bg_cosine_proto
```

### 3.1. Chi tiết cơ sở khoa học của từng trục thiết kế

1. **Trục 1 — Ổn định huấn luyện Few-Shot trên vật ngụy trang (`v8n_baseline` → `v8n_nomosaic_stable`):**
   - *Biến đổi duy nhất:* Tắt `mosaic` (`1.0 → 0.0`, `close_mosaic: 10 → 0`) và hạ `lr0` (`0.001 → 0.0005`).
   - *Giả thuyết:* Ảnh ngụy trang dựa vào sự hòa trộn mượt giữa biên cơ thể và bối cảnh nền tự nhiên; cắt ghép 4 ảnh bằng Mosaic tạo đường biên giả và thu nhỏ vật thể quá mức trên tập 47–197 ảnh, còn `lr0=1e-3` làm lệch nhanh các đặc trưng tiền huấn luyện.
   - *Kết quả kiểm chứng:* 1-shot tăng `+1.82` AP (`2.82 → 4.64`), 5-shot tăng `+0.56` AP (`8.36 → 8.92`) và giảm độ lệch chuẩn giữa 3 seed (`0.43 → 0.31`).

2. **Trục 2 — Mở rộng dung lượng đặc trưng (`v8n_nomosaic_stable` → `v8s_rich_backbone`):**
   - *Biến đổi duy nhất:* Giữ nguyên toàn bộ siêu tham số và ranh giới `freeze=10`, nâng từ `YOLOv8n` (`3.15M` params, `1.88M` trainable) lên `YOLOv8s` (`11.15M` params, `6.07M` trainable).
   - *Giả thuyết:* Tách sinh vật ngụy trang khỏi nền phức tạp đòi hỏi số kênh đặc trưng lớn hơn ở cả Backbone (đã khóa) lẫn PANet Neck + Head (đang tinh chỉnh).
   - *Kết quả kiểm chứng:* 5-shot tăng mạnh `+4.64` AP (`8.92 → 13.56 ± 0.12`), Non-Exact 39 tăng `+3.26` AP (`7.58 → 10.84`).

3. **Trục 3 — Kiến trúc `C3k2` + Chú ý không gian `C2PSA` và ranh giới đóng băng tương đương (`YOLOv8n/s` → `YOLO11n/s`):**
   - *Biến đổi duy nhất:* Chuyển họ kiến trúc sang `YOLO11n` (`2.62M`) và `YOLO11s` (`9.45M`) với **`freeze=11`**.
   - *Cơ sở kỹ thuật chọn `freeze=11` (so với `freeze=10` ở YOLOv8):*
     - Trong **YOLOv8** (23 mô-đun `0..22`), Backbone gồm `0..9` (`Conv, Conv, C2f, Conv, C2f, Conv, C2f, Conv, C2f, SPPF`); nên `freeze=10` khóa đúng toàn bộ Backbone (`40.4%` ở `v8n`, `45.5%` ở `v8s`, tính cả hằng số `dfl`), chỉ tinh chỉnh Neck `10..21` + `22:Detect`.
     - Trong **YOLO11** (24 mô-đun `0..23`), kiến trúc bổ sung khối chú ý không gian **`10:C2PSA`** ngay sau `9:SPPF` ở cuối Backbone (`0..10`). Do đó đặt **`freeze=11`** để khóa đúng ranh giới Backbone tương đương (`52.2%` ở `yolo11n`, `57.6%` ở `yolo11s`) và chỉ tinh chỉnh PANet Neck `11..22` + `23:Detect` (nếu giữ `freeze=10` sẽ vô tình mở khóa `C2PSA` gây bất đối xứng và tăng nguy cơ quá khớp ở 1-shot).
   - *Kết quả kiểm chứng:* `yolo11s_spatial_attn` ít hơn `YOLOv8s` `1.71M` tham số nhưng vượt ở cả 4 mức shot (1-shot `6.72` vs `6.00`; 5-shot `14.34` vs `13.56`).

4. **Trục 4 — Khởi tạo FG-BG Support Prototype trực giao, không thêm tham số (`*_proto_imprint`):**
   - *Động cơ từ chẩn đoán đặc trưng:* Chạy `python code/step2b_prototype_yolo.py --diagnose-features` đo trực tiếp bản đồ đặc trưng 128 chiều ngay trước tầng `Detect.cv3[s][-1]` (`Conv2d(128, 47, 1)`) của `yolov8s.pt` trên `k5_seed0` cho thấy vector trung bình nền sau `SiLU` có chuẩn lớn, khiến hiệu độ tương đồng cosine giữa các cặp cùng lớp và khác lớp trước khi trừ nền còn thấp (`+0.068 / +0.094 / +0.132` tại `P3/P4/P5`). Sau khi trừ nền ($f - \mu_s^{\text{bg}}$), mức tách biệt tăng mạnh ngay ở Epoch 0 lên `+0.329 / +0.300 / +0.251`.
   - *Thiết kế (`code/proto_modules.py`):* Ngay trong `ProtoDetectionTrainer.get_model()` (chỉ đọc tập Support $k$-shot hiện tại ở chế độ `eval` + `no_grad`, tuyệt đối không chạm Test):
     1. Trích đặc trưng 128 chiều tại 3 mức `P3/8`, `P4/16`, `P5/32` bằng `RoIAlign(3×3)` có trọng số trung tâm `[1,2,1; 2,4,2; 1,2,1]/16` (giảm nhiễu nền ở 4 góc hộp ngụy trang).
     2. Tính trung bình nền $\mu_s^{\text{bg}}$ trên các ô lưới hợp lệ ngoài mọi GT box và ngoài vùng tô xám `114`.
     3. Tạo prototype chuẩn hóa đơn vị $p_{s,c} = \text{Norm}(\frac{1}{k}\sum_{i\in\mathcal{S}_c}\text{Norm}(f_{s,i}^{\text{fg}} - \mu_s^{\text{bg}}))$.
     4. Giữ nguyên 8 hàng trọng số COCO đã remap; với 39 lớp mới, trực giao hóa theo phương nền $p_{s,c}^{\perp} = \text{Norm}(p_{s,c} - \langle p_{s,c}, \hat{b}_s\rangle \hat{b}_s)$ để $\langle p_{s,c}^{\perp}, \mu_s^{\text{bg}}\rangle = 0$, co chuẩn $w_{s,c}^{(0)} = 0.25 \cdot \bar{\alpha}_{s,\text{COCO}} \cdot p_{s,c}^{\perp}$ và giữ bias tiền nghiệm $b_{0,s} = \ln(5 / (47 \cdot (640 / \text{stride}_s)^2))$.
   - *Thuộc tính triển khai:* **`+0` tham số**, giữ nguyên 100% kiến trúc YOLOv8s / YOLO11s chuẩn, không cần custom class khi nạp/export ONNX/NCNN/RKNN.
   - *Kết quả kiểm chứng:* 5-shot `v8s_proto_imprint` tăng `+0.81` AP (`14.37 ± 0.20`), `yolo11s_proto_imprint` tăng `+1.34` AP (`15.68 ± 0.37`); 1-shot `yolo11s_proto_imprint` đạt đỉnh 1-shot **`7.51 ± 0.16`** (`+0.79` AP).

5. **Trục 5 — Đầu phân loại Cosine trừ nền theo hướng TFA (`*_bg_cosine_proto`):**
   - *Thiết kế (`BGPrototypeCosineHead` trong `code/proto_modules.py`):* Thay tầng tuyến tính `Conv2d(128, 47, 1)` ở `Detect.cv3[s][-1]` bằng bộ phân loại Cosine trừ nền:
     $$\text{logit}_{s,c}(x, y) = \tau_s \cdot \left\langle \text{Norm}\!\left(f_s(x, y) - \mu_s^{\text{bg}}\right),\; \text{Norm}(w_{s,c}) \right\rangle + b_{s,c}$$
   - *Siêu tham số & khởi tạo cố định:*
     - Khởi tạo $\mu_s^{\text{bg}}$ từ nền Support (`learnable_bg=True`, cho phép cập nhật đồng bộ khi Neck tinh chỉnh).
     - Khởi tạo $w_{s,c}$ từ hướng COCO chuẩn hóa (8 lớp trùng) và FG-BG Support Prototype (39 lớp mới).
     - Nhiệt độ `logit_scale` $\tau_s^{(0)} = 6.0$ (kẹp trong `[1.0, 50.0]`, đặt trong nhóm `weight_decay = 0.0` của Ultralytics), bias đồng nhất $b_{0,s}$.
     - Chi phí tham số: **`+387` tham số** (`3 scales × (128 bg_proto + 1 logit_scale)`), chỉ dùng các phép toán ATen chuẩn (`Sub`, `L2Norm`, `Conv2d`, `Mul`, `Add`).
   - *Kết quả kiểm chứng:* Triệt tiêu chênh lệch chuẩn trọng số giữa 8 lớp COCO và 39 lớp mới; tại 5-shot `yolo11s_bg_cosine_proto` đạt đỉnh toàn dự án **`16.01 ± 0.31`** (AP50 `22.98 ± 0.13`, Strictly Novel 32 **`12.51 ± 0.33`**), `v8s_bg_cosine_proto` đạt Non-Exact 39 cao nhất trong họ v8 (`11.94 ± 0.23`). Tại 1-shot, điểm thấp hơn `imprint` (`6.40` vs `7.51`) vì ước lượng $\mu_s^{\text{bg}}$ và Cosine cần ~5 mẫu để ổn định hơn so với linear imprint.

---

## 4. Bảng Ma trận Cấu hình Đầy đủ 9 Phiên bản

| # | Phiên bản (`variant`) | Backbone gốc | Tổng Params | Frozen Params (Tầng khóa) | Trainable Params | `lr0` | `mosaic` | Cơ chế Classify Head | Phạm vi chạy (`k × seeds`) | Số run | Lưu `k5_seed0` |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | `v8n_baseline` | `yolov8n.pt` | `3.149.181` | `1.272.672` (`40.4%`, `0..9`) | `1.876.509` | `1e-3` | `1.0` (`close=10`) | Linear `Conv2d` chuẩn | `k={1,2,3,5} × 3` | 12 | — *(mốc đối chứng)* |
| 2 | `v8n_nomosaic_stable` | `yolov8n.pt` | `3.149.181` | `1.272.672` (`40.4%`, `0..9`) | `1.876.509` | `5e-4` | `0.0` | Linear `Conv2d` chuẩn | `k={1,2,3,5} × 3` | 12 | Có |
| 3 | `v8s_rich_backbone` | `yolov8s.pt` | `11.153.789` | `5.079.728` (`45.5%`, `0..9`) | `6.074.061` | `5e-4` | `0.0` | Linear `Conv2d` chuẩn | `k={1,2,3,5} × 3` | 12 | Có |
| 4 | `yolo11n_spatial_attn` | `yolo11n.pt` | `2.616.061` | `1.365.488` (`52.2%`, `0..10`) | `1.250.573` | `5e-4` | `0.0` | Linear `Conv2d` chuẩn | `k={1,2,3,5} × 3` | 12 | Có |
| 5 | `yolo11s_spatial_attn` | `yolo11s.pt` | `9.445.981` | `5.442.000` (`57.6%`, `0..10`) | `4.003.981` | `5e-4` | `0.0` | Linear `Conv2d` chuẩn | `k={1,2,3,5} × 3` | 12 | Có |
| 6 | `v8s_proto_imprint` | `yolov8s.pt` | `11.153.789` | `5.079.728` (`45.5%`, `0..9`) | `6.074.061` | `5e-4` | `0.0` | Linear + FG-BG Imprint (`+0`) | `k={1,5} × 3` | 6 | Có |
| 7 | `v8s_bg_cosine_proto` | `yolov8s.pt` | `11.154.176` | `5.079.728` (`45.5%`, `0..9`) | `6.074.448` | `5e-4` | `0.0` | `BGPrototypeCosineHead` (`+387`) | `k={1,5} × 3` | 6 | Có |
| 8 | `yolo11s_proto_imprint` | `yolo11s.pt` | `9.445.981` | `5.442.000` (`57.6%`, `0..10`) | `4.003.981` | `5e-4` | `0.0` | Linear + FG-BG Imprint (`+0`) | `k={1,5} × 3` | 6 | Có |
| 9 | `yolo11s_bg_cosine_proto` | `yolo11s.pt` | `9.446.368` | `5.442.000` (`57.6%`, `0..10`) | `4.004.368` | `5e-4` | `0.0` | `BGPrototypeCosineHead` (`+387`) | `k={1,5} × 3` | 6 | Có |

*(Lưu ý: số tham số đóng băng bao gồm cả hằng số `dfl` trong đầu `Detect` mà Ultralytics mặc định không cập nhật.)*

---

## 5. Tổng hợp Kết quả theo Lộ trình Thiết kế (`Ultralytics val` PyTorch, `weights/last.pt`)

### 5.1. Kết quả chính trên `Official Test` (`2.655` ảnh / `3.108` boxes, `Mean ± Std` qua 3 seeds)

| Phiên bản | 1-shot All AP | 2-shot All AP | 3-shot All AP | 5-shot All AP | 5-shot Non-Exact (39) | 5-shot Strictly Novel (32) | 5-shot Overlap (8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *FS-CDIS IMS (Box AP tham chiếu)* | *4.50* | *6.95* | *7.55* | *10.36* | — | — | — |
| `v8n_baseline` | 2.82 ± 0.62 | 4.59 ± 0.86 | 6.14 ± 0.77 | 8.36 ± 0.43 | 7.68 ± 0.40 | — | 11.63 ± 0.89 |
| `v8n_nomosaic_stable` | 4.64 ± 0.56 | 5.48 ± 0.71 | 7.38 ± 0.78 | 8.92 ± 0.31 | 7.58 ± 0.48 | — | 15.49 ± 1.15 |
| `v8s_rich_backbone` | 6.00 ± 0.65 | 8.50 ± 0.95 | 10.46 ± 0.61 | 13.56 ± 0.12 | 10.84 ± 0.33 | — | 26.81 ± 0.88 |
| `yolo11n_spatial_attn` | 4.66 ± 0.64 | 6.25 ± 0.91 | 8.40 ± 1.07 | 9.34 ± 0.28 | 7.68 ± 0.57 | — | 17.39 ± 1.96 |
| `yolo11s_spatial_attn` | 6.72 ± 0.45 | 9.51 ± 0.93 | 11.77 ± 1.26 | 14.34 ± 0.26 | 11.60 ± 0.27 | — | 27.69 ± 0.57 |
| `v8s_proto_imprint` | 5.86 ± 0.35 | — | — | 14.37 ± 0.20 | 11.62 ± 0.14 | 10.95 ± 0.05 | 27.77 ± 0.59 |
| `v8s_bg_cosine_proto` | 5.97 ± 0.29 | — | — | 14.22 ± 0.12 | 11.94 ± 0.23 | 11.17 ± 0.09 | 25.33 ± 0.74 |
| `yolo11s_proto_imprint` | **7.51 ± 0.16** | — | — | 15.68 ± 0.37 | **13.11 ± 0.25** | 12.47 ± 0.32 | 28.18 ± 1.08 |
| `yolo11s_bg_cosine_proto` | 6.40 ± 0.74 | — | — | **16.01 ± 0.31** | 12.94 ± 0.23 | **12.51 ± 0.33** | **30.98 ± 1.25** |

### 5.2. Kiểm định tính vững trên `Test Clean` (`2.642` ảnh / `3.093` boxes, `k5_seed0`, không train lại)
Chấm lại toàn bộ 8 checkpoint `k5_seed0` trên `camo_test_clean.yaml` cho thấy độ lệch chỉ từ **`-0.03` đến `-0.14` AP** và **giữ nguyên hoàn toàn thứ hạng** giữa các phiên bản (`yolo11s_bg_cosine_proto`: `16.40 → 16.37`; `yolo11s_proto_imprint`: `16.19 → 16.16`; `yolo11s_spatial_attn`: `14.63 → 14.51`; `v8s_proto_imprint`: `14.54 → 14.39`; `v8s_bg_cosine_proto`: `14.05 → 14.00`; `v8s_rich_backbone`: `13.70 → 13.60`; `yolo11n_spatial_attn`: `9.15 → 9.10`; `v8n_nomosaic_stable`: `8.64 → 8.50`), khẳng định mức tăng từ kiến trúc và Prototype không bắt nguồn từ 2 ảnh rò rỉ trong bộ dữ liệu gốc.

---

## 6. Lưu ý Đối chiếu Metric & Tái lập

1. **Phân biệt bộ chấm:** Toàn bộ điểm trên là **Box AP PyTorch (`mAP@50:95`) đo bằng `Ultralytics model.val`** (`max_det=300`), khác nhẹ với **`pycocotools COCOeval`** (`maxDets=100`, `conf=0.001`) và khác với điểm sau lượng tử hóa **ONNX/RKNN**. Đối chứng cùng SHA-256 checkpoint `k5_seed0` cho thấy `Ultralytics val` vs `COCOeval`: `v8s_rich_backbone` (`13.70` vs `13.98`), `v8n_nomosaic_stable` (`8.64` vs `8.85`), `yolo11s_spatial_attn` (`14.63` vs `14.89`).
2. **Nạp checkpoint khi tái lập / benchmark:**
   - 6 checkpoint chuẩn (`v8n_nomosaic_stable`, `v8s_rich_backbone`, `yolo11n_spatial_attn`, `yolo11s_spatial_attn`, `v8s_proto_imprint`, `yolo11s_proto_imprint`) nạp trực tiếp bằng `YOLO(path)` không cần thư viện bổ sung.
   - 2 checkpoint `*_bg_cosine_proto` cần thêm thư mục `code/` vào `PYTHONPATH` để Python nạp định nghĩa lớp `BGPrototypeCosineHead` trong `code/proto_modules.py`.
3. **Nguồn dữ liệu số liệu gốc:**
   - Giai đoạn 1 (`60` runs Fine-tune): `results/model_stability_raw.csv` & `results/model_stability_report.md` (script `code/step2_screen_models.py`).
   - Giai đoạn 2 (`24` runs Prototype): `results/prototype_experiment_raw.csv` & `results/prototype_experiment_report.md` (script `code/step2b_prototype_yolo.py`).
   - Giai đoạn 3 (`8` kiểm định sạch): `results/test_clean_comparison.csv`, `results/test_clean_comparison.md`, `results/test_clean_manifest.json` (script `code/step1b_clean_dataset.py`).
