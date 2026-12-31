# Đối chiếu Hình 4 và Mục 7 của báo cáo CS406

Các mô hình RT-DETR-L đã được huấn luyện trước đó. Lần kiểm tra này chỉ chạy lại suy luận và COCOeval trên Test gốc đã sửa mã. Có 2.655 ảnh và 3.108 đối tượng thuộc 47 lớp. Mỗi mô hình dùng 5-shot, đóng băng 10 tầng đầu, trọng số last.pt sau 50 epoch.

| Seed | AP gốc | AP kiểm tra | Đúng | Sai lớp | Lệch | Bỏ sót | Bird thành Penguin |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 25,31304 | 25,31304 | 1402 | 884 | 449 | 373 | 133 |
| 1 | 23,87827 | 23,87827 | 1369 | 905 | 418 | 416 | 140 |
| 2 | 24,03661 | 24,03661 | 1389 | 885 | 461 | 373 | 112 |

## Cách đọc kết quả

Hình 4d–e dùng seed 0. AP từng lớp ở Mục 7.2 là trung bình của ba seed. Khi chấm AP, nhóm giữ ngưỡng 0,001, ảnh 640 pixel và tối đa 100 dự đoán theo hàm evaluate_pycocotools trong code/step2d_rtdetr_freeze_ablation.py. Khi đếm lỗi, chỉ xét dự đoán có độ tin cậy từ 0,25.

1. Có ít nhất một khung đúng lớp và IoU ≥ 0,5 thì tính đúng.
2. Nếu có khung đạt IoU ≥ 0,5 nhưng tất cả đều sai lớp, tính là lỗi phân loại. Lấy nhãn của khung có độ tin cậy cao nhất trong nhóm này để xác định cặp nhầm.
3. Nếu IoU cao nhất từ 0,1 đến dưới 0,5, tính là lệch khung.
4. Các trường hợp còn lại được tính là bỏ sót.

Mỗi nhãn được xét riêng. Không ghép một-một, không đếm các khung báo giả. Tỉ lệ đúng này không tương đương AP. Hình 4e dùng diện tích khung nhãn chia cho diện tích ảnh. Các tỉ lệ được làm tròn riêng đến một chữ số thập phân.

Đối chứng cách tính bằng predictions.json trên nhánh tai/transformer, commit 99e04952d9075a2b7a0131a21dcbc242c42cf35c, thư mục artifacts/transformer/rtdetr-l_k5_s0/reeval_best_v1. Đã tái tạo đủ tám tỉ lệ của hình cũ. Hai loạt dùng checkpoint và môi trường khác nhau nên không thể quy toàn bộ chênh lệch cho thao tác đóng băng.

## Tệp kiểm tra

- results/rtdetr_freeze_ablation_raw.csv lưu mốc AP ban đầu.
- figure4.csv lưu tử số, mẫu số và tỉ lệ mỗi nhóm ở cả hai cấu hình.
- per_class.csv lưu Box AP và độ lệch chuẩn mẫu của 47 lớp. Cột name giữ nguyên tên lớp trong dữ liệu.
- object_errors_seed0.csv ghi từng nhãn. Mã 0, 1, 2, 3 lần lượt là đúng, sai lớp, lệch và bỏ sót.
- confusions_seed0.csv ghi số lần nhầm từng cặp.
- seed0.json, seed1.json và seed2.json lưu dự đoán từ 0,25 trở lên, AP từng lớp, đường dẫn và mã kiểm tra của từng checkpoint và bộ nhãn (giữ ngoài Git vì dung lượng lớn).
- Toàn bộ bảng phân rã lỗi (`figure4.csv`, `per_class.csv`, `object_errors_seed0.csv`, `confusions_seed0.csv`) được tái lập trực tiếp bằng script `code/step3_analyze_errors.py` chạy từ gốc dự án.
