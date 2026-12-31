# Mã nguồn (`code/`) — CAMO-FS Few-Shot YOLO & RT-DETR-L (`freeze=10`)

Thư mục này chứa trọn bộ mã nguồn xử lý dữ liệu, huấn luyện, đối chứng (ablation), phân rã lỗi và suy luận/demo cho phần **YOLO / Few-Shot Prototype / RT-DETR-L khóa Backbone** trong đồ án CS406.

## 1. Danh mục tệp mã nguồn

| Tệp | Nhóm | Chức năng chính |
| :--- | :--- | :--- |
| `step0_audit_data.py` | Dataset | Kiểm toán CAMO-FS (`2.852` ảnh, `47` lớp), đo phân bố độ phân giải (`W/H`) & số khung/lớp, đối chiếu 47 lớp với 80 lớp COCO → xuất `DATA_CHECK.md` và `class_overlap.json`. |
| `step1_build_kshot.py` | Dataset | Gộp 47 tệp `*_5shot_split1.json` (đánh lại ID `1..235`), sinh 12 tập $k$-shot lồng nhau ($1 \subset 2 \subset 3 \subset 5$ × 3 seeds), tô xám 2 pha `pixel=114` trên ảnh đa vật thể và sinh file `.yaml`. |
| `step1b_clean_dataset.py` | Dataset | Tạo tập `test_clean` song song (`2.642` ảnh / `3.093` boxes), đánh lại `annotation_id` duy nhất `1..N` cho COCO JSON Test (`camo5_test_split1_reindexed.json`), xuất `test_clean_manifest.json` và chấm đối chiếu `Official` vs `Clean`. |
| `step2_screen_models.py` | Training | Huấn luyện & đánh giá 5 biến thể YOLO Fine-tune cơ sở (`v8n_baseline`, `v8n_nomosaic_stable`, `v8s_rich_backbone`, `yolo11n_spatial_attn`, `yolo11s_spatial_attn`; `60` lượt). |
| `proto_modules.py` | Training | Trích **FG-BG Support Prototype** (`RoIAlign 3×3` trọng số trung tâm, trừ trung bình nền), hàm chẩn đoán đặc trưng Epoch-0 (`diagnose_support_features`), và lớp đầu phân loại `BGPrototypeCosineHead`. |
| `step2b_prototype_yolo.py` | Training | Huấn luyện & đánh giá 4 biến thể Few-Shot Prototype (`v8s/yolo11s` × `proto_imprint / bg_cosine_proto`; `24` lượt) + cờ `--diagnose-features` tái lập chẩn đoán Mục 4.3. |
| `step2c_ablation_unfreeze.py` | Training | Đối chứng mở khóa toàn bộ mạng (`freeze=0`) trên `YOLOv8s` & `YOLO11s` qua 4 mức shot × 3 seeds (`24` lượt). |
| `step2d_rtdetr_freeze_ablation.py` | Training | Đối chứng khóa Backbone `HGNetV2` (`freeze=10`) trên `RT-DETR-L` qua 4 mức shot × 3 seeds (`12` lượt), chấm song song `pycocotools COCOeval` và `Ultralytics val`. |
| `kaggle_rtdetr_l_freeze10_k5_s0.ipynb` | Training | Notebook Kaggle độc lập để chạy đối chứng `RT-DETR-L (freeze=10)` ở mốc `5-shot, seed 0` (chỉ lưu ở repo cá nhân `Alice0602/Camo_fewshot`). |
| `step3_analyze_errors.py` | Testing | Phân rã lỗi cấp đối tượng (đúng / sai lớp / lệch khung / bỏ sót), tỉ lệ bỏ sót theo diện tích hộp, ma trận nhầm lẫn và Box AP từng lớp (3 seeds) cho `RT-DETR-L (freeze=10)` (Mục 7 / Hình 4d–e). |
| `infer.py` | Inference / Demo | Script suy luận độc lập trên **1 ảnh, thư mục ảnh hoặc video**; tự nạp `proto_modules.py` để chạy mượt cả YOLO chuẩn, `BGPrototypeCosineHead` và `RT-DETR-L`. |
| `step4_cameraless_trap_demo.py` | Demo | Mô phỏng bẫy ảnh trên tập ảnh Test có nhãn GT, lọc `top5_good` / `top5_bad` và kiểm tra export ONNX/NCNN. |
| `test_week1_pipeline.py` | Unit Test | Kiểm thử tự động trên CPU (không cần dataset thật hay GPU) cho logic tô xám `114`, Bước 0 và Bước 1. |

## 2. Lưu ý chạy lệnh

Chạy các lệnh từ **thư mục gốc dự án** theo hướng dẫn chi tiết từng bước `Project → Installation → Dataset → Training → Testing → Demo` tại [`README.md`](../README.md).
