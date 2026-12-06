# Kết Quả Thực Nghiệm Few-Shot Prototype Trên Nền YOLOv8s & YOLO11s (`CAMO-FS`)

Giao thức: `epochs=50`, `batch=8`, `imgsz=640`, `freeze=10` (YOLOv8s) / `freeze=11` (YOLO11s), `AdamW`, `lr0=0.0005`, `mosaic=0.0`, `val=False`, đánh giá duy nhất trên `weights/last.pt` trên 2.655 ảnh Test (3.108 instances).

## 1. So Sánh Trực Tiếp Với Baseline Fine-Tune (`v8s_rich_backbone`, `yolo11s_spatial_attn`)
| Phương pháp | k-shot | Seeds | Box AP (All 47) | Box AP50 | Box AP75 | Non-Exact AP (39) | Strictly Novel (32) | COCO-Overlap (8) | Độ trễ (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8s_rich_backbone` (Baseline) | 1-shot | 3 | **6.00 ± 0.65** | 8.56 ± 1.08 | 6.39 ± 0.72 | 3.55 ± 0.40 | — | 17.93 ± 2.37 | 4.33 ms |
| `v8s_proto_imprint` | 1-shot | 3 | **5.86 ± 0.35** | 8.86 ± 0.83 | 6.18 ± 0.21 | 3.70 ± 0.61 | 3.23 ± 0.29 | 16.40 ± 1.94 | 4.93 ms |
| `v8s_bg_cosine_proto` | 1-shot | 3 | **5.97 ± 0.29** | 9.32 ± 0.68 | 6.20 ± 0.33 | 4.29 ± 0.30 | 3.75 ± 0.18 | 14.19 ± 2.06 | 4.63 ms |
| `yolo11s_spatial_attn` (Baseline) | 1-shot | 3 | **6.72 ± 0.45** | 9.58 ± 0.68 | 6.96 ± 0.54 | 4.08 ± 0.63 | — | 19.58 ± 1.71 | 4.34 ms |
| `yolo11s_proto_imprint` | 1-shot | 3 | **7.51 ± 0.16** | 11.36 ± 0.05 | 7.79 ± 0.28 | 4.68 ± 0.34 | 4.28 ± 0.15 | 21.31 ± 1.78 | 4.80 ms |
| `yolo11s_bg_cosine_proto` | 1-shot | 3 | **6.40 ± 0.74** | 10.09 ± 0.88 | 6.60 ± 0.82 | 4.37 ± 0.43 | 3.99 ± 0.23 | 16.32 ± 2.60 | 4.70 ms |
| `v8s_rich_backbone` (Baseline) | 5-shot | 3 | **13.56 ± 0.12** | 19.82 ± 0.39 | 14.34 ± 0.20 | 10.84 ± 0.33 | — | 26.81 ± 0.88 | 4.38 ms |
| `v8s_proto_imprint` | 5-shot | 3 | **14.37 ± 0.20** | 20.82 ± 0.28 | 15.40 ± 0.13 | 11.62 ± 0.14 | 10.95 ± 0.05 | 27.77 ± 0.59 | 4.60 ms |
| `v8s_bg_cosine_proto` | 5-shot | 3 | **14.22 ± 0.12** | 21.11 ± 0.66 | 14.98 ± 0.41 | 11.94 ± 0.23 | 11.17 ± 0.09 | 25.33 ± 0.74 | 4.67 ms |
| `yolo11s_spatial_attn` (Baseline) | 5-shot | 3 | **14.34 ± 0.26** | 20.79 ± 0.44 | 15.01 ± 0.17 | 11.60 ± 0.27 | — | 27.69 ± 0.57 | 4.31 ms |
| `yolo11s_proto_imprint` | 5-shot | 3 | **15.68 ± 0.37** | 22.14 ± 0.61 | 16.67 ± 0.56 | 13.11 ± 0.25 | 12.47 ± 0.32 | 28.18 ± 1.08 | 4.64 ms |
| `yolo11s_bg_cosine_proto` | 5-shot | 3 | **16.01 ± 0.31** | 22.98 ± 0.13 | 16.65 ± 0.19 | 12.94 ± 0.23 | 12.51 ± 0.33 | 30.98 ± 1.25 | 4.70 ms |
