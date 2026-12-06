# Đối Chiếu Điểm AP PyTorch: `Official Test` (2.655 ảnh) vs `Test Clean` (2.642 ảnh)

- **Official Test (`camo_test.yaml`):** 2.655 ảnh, 3.108 boxes (nguyên trạng CAMO-FS v4 `split1`).
- **Test Clean (`camo_test_clean.yaml`):** 2.642 ảnh, 3.093 boxes (loại 2 ảnh trùng Support, 11 ảnh bản sao trong Test gồm 1 ảnh gán nhầm nhãn `Worm`/`Lizard`, và 2 box vẽ lặp cùng 1 cá thể). **Không huấn luyện lại** — chấm lại duy nhất `weights/last.pt` (`k5_seed0`).

| Biến thể (`k5_seed0`) | Official All AP | Clean All AP | Δ AP | Clean AP50 | Clean AP75 | Clean Non-Exact (39) | Clean StrictNovel (32) | Clean Overlap (8) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v8s_rich_backbone` | 13.70 | **13.60** | -0.10 | 19.94 | 14.54 | 11.02 | 10.33 | 26.18 |
| `v8n_nomosaic_stable` | 8.64 | **8.50** | -0.13 | 12.93 | 8.82 | 6.78 | 5.95 | 16.92 |
| `yolo11s_spatial_attn` | 14.63 | **14.51** | -0.12 | 21.10 | 15.25 | 11.64 | 11.40 | 28.48 |
| `yolo11n_spatial_attn` | 9.15 | **9.10** | -0.05 | 13.56 | 9.26 | 7.84 | 6.80 | 15.26 |
| `v8s_proto_imprint` | 14.54 | **14.39** | -0.14 | 21.00 | 15.37 | 11.68 | 10.75 | 27.64 |
| `v8s_bg_cosine_proto` | 14.05 | **14.00** | -0.05 | 20.32 | 14.42 | 11.72 | 11.07 | 25.11 |
| `yolo11s_proto_imprint` | 16.19 | **16.16** | -0.03 | 22.82 | 17.32 | 13.41 | 12.43 | 29.59 |
| `yolo11s_bg_cosine_proto` | 16.40 | **16.37** | -0.03 | 23.06 | 16.54 | 13.11 | 12.84 | 32.24 |
