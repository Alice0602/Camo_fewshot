#!/usr/bin/env python3
"""
Bước 3 (Phân tích lỗi Mục 7 — Hình 4d–e):
Phân rã lỗi cấp đối tượng, tỉ lệ bỏ sót theo diện tích khung nhãn, ma trận nhầm lẫn lớp
và Box AP từng lớp (3 seed) cho mô hình RT-DETR-L khóa Backbone (`freeze=10`, `5-shot`, `last.pt`).

Quy tắc phân loại lỗi (khớp hoàn toàn báo cáo CS406 Mục 7 và `results/cs406_freeze10_k5/Doi_chieu_Hinh_4.md`):
- Chấm AP từng lớp bằng `pycocotools COCOeval` (`conf=0.001`, `max_det=100`, `imgsz=640`).
- Phân rã lỗi xét các dự đoán có `score >= conf_err` (mặc định `0.25`) cho từng khung nhãn GT:
  0. Đúng (`correct`): có ít nhất một khung dự đoán đúng lớp và `IoU >= 0.50`.
  1. Sai lớp (`classification`): có ít nhất một khung đạt `IoU >= 0.50`, nhưng tất cả đều sai lớp
     (lấy nhãn của khung có độ tin cậy cao nhất trong nhóm `IoU >= 0.50` để đếm cặp nhầm).
  2. Lệch khung (`localization`): `IoU` cao nhất nằm trong `[0.10, 0.50)`.
  3. Bỏ sót (`missed`): các trường hợp còn lại.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from step2d_rtdetr_freeze_ablation import load_coco_gt_fixed  # noqa: E402


SIZE_BINS: List[Tuple[str, float, float]] = [
    ("[0%,5%)", 0.0, 0.05),
    ("[5%,20%)", 0.05, 0.20),
    ("[20%,50%)", 0.20, 0.50),
    ("[50%,100%]", 0.50, 1.01),
]
STATUS_NAMES = ["correct", "classification", "localization", "missed"]


def compute_iou_xywh(a: List[float], b: List[float]) -> float:
    x, y, w, h = a
    p, q, r, s = b
    inter = max(0.0, min(x + w, p + r) - max(x, p)) * max(0.0, min(y + h, q + s) - max(y, q))
    union = w * h + r * s - inter
    return inter / union if union > 0.0 else 0.0


def predict_and_eval_rtdetr(
    weights_path: Path,
    test_images_dir: Path,
    gt: Dict,
    imgsz: int = 640,
    conf_eval: float = 0.001,
    conf_err: float = 0.25,
    max_det: int = 100,
    device: str = "0",
) -> Tuple[float, Dict[int, float], List[Dict]]:
    """Chạy suy luận 1 checkpoint RT-DETR-L, tính COCOeval per-class AP và trả về danh sách dự đoán >= conf_err."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import RTDETR

    model = RTDETR(str(weights_path))
    cat_ids_sorted = sorted(c["id"] for c in gt["categories"])
    use_direct_id = cat_ids_sorted == list(range(len(cat_ids_sorted)))

    all_preds: List[Dict] = []
    for im_info in gt["images"]:
        iid = im_info["id"]
        w, h = float(im_info["width"]), float(im_info["height"])
        img_path = test_images_dir / im_info["file_name"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Thiếu ảnh test: {img_path}")
        res = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf_eval,
            max_det=max_det,
            device=device,
            verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        for xyxy, score, cls_idx in zip(
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.cls.cpu().tolist(),
        ):
            x1, y1, x2, y2 = xyxy
            if not all(map(math.isfinite, (x1, y1, x2, y2, score, cls_idx))):
                continue
            x1 = min(max(0.0, x1), w)
            y1 = min(max(0.0, y1), h)
            x2 = min(max(0.0, x2), w)
            y2 = min(max(0.0, y2), h)
            if x2 <= x1 or y2 <= y1:
                continue
            c_idx = int(cls_idx)
            cid = c_idx if use_direct_id else cat_ids_sorted[c_idx]
            all_preds.append(
                {
                    "image_id": iid,
                    "category_id": cid,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(score),
                }
            )

    truth = COCO()
    truth.dataset = gt
    truth.createIndex()
    dets = truth.loadRes(all_preds) if all_preds else truth
    ev = COCOeval(truth, dets, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    per_class: Dict[int, float] = {}
    for idx, cid in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, idx, 0, -1]
        p = p[p >= 0]
        yolo_idx = cid if use_direct_id else cat_ids_sorted.index(cid)
        per_class[int(yolo_idx)] = float(p.mean()) * 100.0 if p.size else 0.0

    coco_ap = float(ev.stats[0]) * 100.0 if ev.stats[0] >= 0 else 0.0
    filtered_preds = [d for d in all_preds if d["score"] >= conf_err]
    return coco_ap, per_class, filtered_preds


def analyze_object_errors(
    gt: Dict,
    preds: List[Dict],
    conf_err: float = 0.25,
    iou_match: float = 0.50,
    iou_loc: float = 0.10,
) -> Tuple[List[List], List[int], List[int], List[int], Counter]:
    """Phân loại từng khung nhãn GT thành 4 trạng thái (0=đúng, 1=sai lớp, 2=lệch, 3=bỏ sót) và đếm theo kích thước."""
    images_by_id = {im["id"]: im for im in gt["images"]}
    cat_names = {c["id"]: c["name"] for c in gt["categories"]}

    preds_by_img: Dict[int, List[Dict]] = defaultdict(list)
    for d in preds:
        if d["score"] >= conf_err:
            preds_by_img[d["image_id"]].append(d)

    object_rows: List[List] = []
    status_counts = [0, 0, 0, 0]
    size_totals = [0, 0, 0, 0]
    size_missed = [0, 0, 0, 0]
    confusions: Counter = Counter()

    for ann in gt["annotations"]:
        im = images_by_id[ann["image_id"]]
        bbox = ann["bbox"]
        rel_area = (bbox[2] * bbox[3]) / max(float(im["width"] * im["height"]), 1.0)
        truth_cid = ann["category_id"]

        hits = sorted(
            [
                (compute_iou_xywh(bbox, d["bbox"]), d["category_id"] == truth_cid, d["score"], d["category_id"])
                for d in preds_by_img[ann["image_id"]]
            ],
            reverse=True,
        )

        overlap = [h for h in hits if h[0] >= iou_match]
        good = [h for h in overlap if h[1]]
        if good:
            status = 0
            best = max(good, key=lambda t: t[2])
        elif overlap:
            status = 1
            best = max(overlap, key=lambda t: t[2])
            confusions[(cat_names[truth_cid], cat_names[best[3]])] += 1
        elif hits and hits[0][0] >= iou_loc:
            status = 2
            best = hits[0]
        else:
            status = 3
            best = None

        size_bin = sum(rel_area >= q for q in (0.05, 0.20, 0.50))
        status_counts[status] += 1
        size_totals[size_bin] += 1
        if status == 3:
            size_missed[size_bin] += 1

        object_rows.append(
            [
                ann["id"],
                ann["image_id"],
                cat_names[truth_cid],
                status,
                cat_names[best[3]] if best is not None else "",
                round(best[2], 5) if best is not None else "",
                round(best[0], 5) if best is not None else "",
                rel_area,
            ]
        )

    return object_rows, status_counts, size_totals, size_missed, confusions


def write_csv(path: Path, rows: List[List]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bước 3: Phân rã lỗi cấp đối tượng & AP từng lớp cho RT-DETR-L freeze=10")
    parser.add_argument("--runs-dir", type=str, default="runs/models", help="Thư mục chứa rtdetr_l_freeze10_k5_seed*/weights/last.pt")
    parser.add_argument("--gt-json", type=str, default="runs/processed_data/coco_annotations/camo5_test_split1_reindexed.json")
    parser.add_argument("--test-images", type=str, default="runs/processed_data/test/images")
    parser.add_argument("--out-dir", type=str, default="results/cs406_freeze10_k5")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--conf-err", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--from-cache-dir",
        type=str,
        default="",
        help="Tùy chọn: đọc lại seed*.json đã lưu sẵn để tái tạo các bảng CSV mà không cần chạy lại suy luận",
    )
    parser.add_argument("--save-cache", action="store_true", help="Lưu tệp trung gian seed{s}.json")
    args = parser.parse_args()

    gt = load_coco_gt_fixed(Path(args.gt_json))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_names = {c["id"]: c["name"] for c in gt["categories"]}
    gt_counts = Counter(a["category_id"] for a in gt["annotations"])
    total_gt = len(gt["annotations"])

    figure4_rows: List[List] = [["model", "metric", "group", "count", "total", "pct"]]
    per_seed_ap: Dict[int, Dict[int, float]] = {}

    for s in args.seeds:
        if args.from_cache_dir:
            cache_path = Path(args.from_cache_dir) / f"seed{s}.json"
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            coco_ap = float(data["COCO_AP"])
            per_class = {int(k): float(v) for k, v in data["per_class"].items()}
            preds = data["pred"]
        else:
            wt = Path(args.runs_dir) / f"rtdetr_l_freeze{args.freeze}_k{args.k_shot}_seed{s}" / "weights" / "last.pt"
            if not wt.is_file():
                raise FileNotFoundError(f"Thiếu checkpoint: {wt}")
            coco_ap, per_class, preds = predict_and_eval_rtdetr(
                weights_path=wt,
                test_images_dir=Path(args.test_images),
                gt=gt,
                imgsz=args.imgsz,
                conf_err=args.conf_err,
                device=args.device,
            )
            if args.save_cache:
                payload = {
                    "checkpoint": str(wt),
                    "seed": s,
                    "sha256": hashlib.sha256(wt.read_bytes()).hexdigest(),
                    "COCO_AP": coco_ap,
                    "per_class": per_class,
                    "pred": preds,
                }
                (out_dir / f"seed{s}.json").write_text(json.dumps(payload), encoding="utf-8")

        per_seed_ap[s] = per_class
        obj_rows, status_counts, size_totals, size_missed, confusions = analyze_object_errors(
            gt, preds, conf_err=args.conf_err
        )
        label = f"freeze{args.freeze}_seed{s}"
        for idx, name in enumerate(STATUS_NAMES):
            pct = round(status_counts[idx] / total_gt * 100.0, 1)
            figure4_rows.append([label, "by_object", name, status_counts[idx], total_gt, pct])
        for idx, (bin_name, _, _) in enumerate(SIZE_BINS):
            pct = round(size_missed[idx] / max(size_totals[idx], 1) * 100.0, 1)
            figure4_rows.append([label, "missed_by_size", bin_name, size_missed[idx], size_totals[idx], pct])

        print(
            f"[Seed {s}] COCO AP={coco_ap:.5f} | "
            f"Đúng={status_counts[0]} ({status_counts[0]/total_gt*100:.1f}%), "
            f"Sai lớp={status_counts[1]} ({status_counts[1]/total_gt*100:.1f}%), "
            f"Lệch={status_counts[2]} ({status_counts[2]/total_gt*100:.1f}%), "
            f"Bỏ sót={status_counts[3]} ({status_counts[3]/total_gt*100:.1f}%) | "
            f"Top nhầm={confusions.most_common(3)}"
        )

        if s == 0:
            write_csv(
                out_dir / "object_errors_seed0.csv",
                [["object_id", "image_id", "actual", "status", "prediction", "score", "iou", "relative_area"]]
                + obj_rows,
            )
            write_csv(
                out_dir / "confusions_seed0.csv",
                [["actual", "predicted", "count"]] + [[a, p, n] for (a, p), n in confusions.most_common()],
            )

    write_csv(out_dir / "figure4.csv", figure4_rows)

    header = ["category_id", "name", "test_boxes"] + [f"seed_{s}" for s in args.seeds] + ["mean_AP", "sample_SD"]
    per_class_rows: List[List] = [header]
    for cid in sorted(cat_names):
        vals = [per_seed_ap[s][cid] for s in args.seeds]
        mean_v = float(np.mean(vals))
        sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        per_class_rows.append([cid, cat_names[cid], gt_counts[cid], *vals, mean_v, sd_v])
    write_csv(out_dir / "per_class.csv", per_class_rows)
    print(f"[OK] Đã xuất bảng phân rã lỗi & AP từng lớp vào: {out_dir}")


if __name__ == "__main__":
    main()
