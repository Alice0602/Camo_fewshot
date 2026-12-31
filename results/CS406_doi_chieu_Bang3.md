# CS406 · Đối chiếu Bảng 3, Hình 3 và Mục 6.4

Ngày 31/12/2026, phần Người 1. Các giá trị dưới đây được tổng hợp từ kết quả đã chạy. Mỗi hàng dùng cùng bộ chấm trên ba seed. Cột kết quả ghi trung bình ± độ lệch chuẩn mẫu, với mẫu số của phương sai là 3 − 1 = 2. Các cột seed hiển thị sáu chữ số thập phân để tiện kiểm tra. Phép tính dùng độ chính xác của tệp gốc.

| Cấu hình 5-shot | Bộ chấm | Nhóm lớp | Seed 0 | Seed 1 | Seed 2 | Box AP |
|---|---|---|---:|---:|---:|---:|
| RT-DETR-L mở | COCOeval | Trùng (8) | 40,333517 | 47,585467 | 45,793852 | 44,57 ± 3,78 |
| RT-DETR-L mở | COCOeval | Non-Exact (39) | 19,756512 | 20,621601 | 19,788057 | 20,06 ± 0,49 |
| YOLO11s BG-Cosine | Ultralytics val | Toàn bộ (47) | 16,401225 | 15,976242 | 15,655231 | 16,01 ± 0,37 |
| RT-DETR-L khóa | Ultralytics val | Strict Novel (32) | 18,815819 | 17,993842 | 18,571239 | 18,46 ± 0,42 |
| RT-DETR-L khóa | COCOeval | Strict Novel (32) | 18,926669 | 18,027648 | 18,721560 | 18,56 ± 0,47 |

Mục 6.4 dùng Ultralytics val cho cả RT-DETR-L khóa và YOLO11s BG-Cosine. Với YOLOv8n ở T1, chênh lệch 5-shot giữa hai cấu hình đầu là 0,567435 điểm trước khi làm tròn, nên Bảng 3 ghi +0,57. T4 chỉ có seed 0 cho tám checkpoint và ghi khoảng giá trị. FS-CDIS chỉ có điểm tham chiếu trong Hình 3. Không gán SD cho hai trường hợp này.

## Nguồn trên GitHub của nhóm

- [Các tệp kết quả YOLO và RT-DETR-L khóa](https://github.com/bowboochua9/dl-cs406-camo-fs/tree/691d2dd3f13abd4acaac91ac35e81db22e992c2e/models/yolo/metrics). Bốn tệp raw và test_clean_comparison.csv khớp với dữ liệu cục bộ. Các danh sách ID trong class_overlap.json cũng khớp.
- [RT-DETR-L mở theo từng seed](https://github.com/bowboochua9/dl-cs406-camo-fs/blob/99e04952d9075a2b7a0131a21dcbc242c42cf35c/results/transformer/rtdetr_l_reeval_best_v1_seed_results.csv). Hai ô phân nhóm là kết quả tính lại. Với từng seed, lấy trung bình AP của các lớp ID 10, 16, 18, 20, 21, 23, 26, 31 cho nhóm Trùng và 39 lớp còn lại cho Non-Exact. Trung bình của 47 lớp khớp với fixed_AP × 100 trong phạm vi 0,000001 điểm.
- Dữ liệu AP từng lớp ở 5-shot cho [seed 0](https://github.com/bowboochua9/dl-cs406-camo-fs/blob/99e04952d9075a2b7a0131a21dcbc242c42cf35c/artifacts/transformer/rtdetr-l_k5_s0/reeval_best_v1/per_class_fixed.csv), [seed 1](https://github.com/bowboochua9/dl-cs406-camo-fs/blob/99e04952d9075a2b7a0131a21dcbc242c42cf35c/artifacts/transformer/rtdetr-l_k5_s1/reeval_best_v1/per_class_fixed.csv) và [seed 2](https://github.com/bowboochua9/dl-cs406-camo-fs/blob/99e04952d9075a2b7a0131a21dcbc242c42cf35c/artifacts/transformer/rtdetr-l_k5_s2/reeval_best_v1/per_class_fixed.csv).
- [iFS-RCNN cho Hình 3a](https://github.com/bowboochua9/dl-cs406-camo-fs/blob/2306ced49c5e75914bc6a08ae962de7fbdf91272/ifs-rcnn/results/box_ap_per_run.csv). Chỉ dùng các dòng fixed_id với seed huấn luyện 42, 1 và 2.

*(Toàn bộ giá trị trung bình và độ lệch chuẩn mẫu `ddof=1` trong bảng đối chiếu trên có thể tính lại trực tiếp từ 4 tệp CSV gốc `model_stability_raw.csv`, `unfreeze_ablation_raw.csv`, `prototype_experiment_raw.csv`, `rtdetr_freeze_ablation_raw.csv` và `test_clean_comparison.csv` trong cùng thư mục kết quả.)*
