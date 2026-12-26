#!/usr/bin/env python3
"""
Thí nghiệm đối chứng khóa Backbone (`freeze=10`, khóa 10 tầng HGNetV2) cho RT-DETR-L
trên đầy đủ các mức k ∈ {1, 2, 3, 5}, seed=0 trên CAMO-FS.

Quy chuẩn thực nghiệm nghiêm ngặt (khớp notebook Kaggle & nhánh origin/tai/transformer):
- Tham số cố định: epochs=50, imgsz=640, batch=8, optimizer="auto", mosaic=0, close_mosaic=0,
  seed=0, deterministic=False, val=False, amp=True, cache=False, freeze=10.
- `val:` trong YAML train trỏ về chính support (KHÔNG chạm 2.655 ảnh Test).
- Chỉ chấm duy nhất `weights/last.pt` trên `runs/configs/camo_test.yaml` (Ultralytics val)
  và `runs/processed_data/coco_annotations/camo5_test_split1_reindexed.json` (pycocotools COCOeval).
- Lưu vào thư mục riêng `runs/models/rtdetr_l_freeze10_k{k}_seed{seed}/`, không ghi đè mốc cũ.
"""

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from step2_screen_models import ensure_portable_yaml_paths

# Baseline RT-DETR-L freeze=0 (Tài, origin/tai/transformer, pycocotools fixed GT, %)
TAI_FREEZE0_COCO_AP: Dict[tuple, float] = {
    (1, 0): 8.3743, (1, 1): 7.8644, (1, 2): 7.1328,
    (2, 0): 13.2144, (2, 1): 9.7374, (2, 2): 10.8966,
    (3, 0): 19.4212, (3, 1): 15.5317, (3, 2): 15.8193,
    (5, 0): 23.2590, (5, 1): 25.2112, (5, 2): 24.2146,
}

# Mốc tổng hợp 3 seed từ results_summary.csv của Tài (sample SD, ddof=1)
TAI_FREEZE0_SUMMARY_3SEED: Dict[int, tuple] = {
    1: (7.7905, 0.6240),
    2: (11.2828, 1.7704),
    3: (16.9241, 2.1674),
    5: (24.2283, 0.9762),
}

# Mốc Kaggle notebook đã xác minh (RT-DETR-L freeze=10, k=5, seed=0, 2xT4)
KAGGLE_REF_K5_S0 = {
    "COCO_AP": 24.27,
    "U_AP": 24.18,
}


def load_class_groups(overlap_json: Path):
    data = json.loads(overlap_json.read_text(encoding="utf-8"))
    overlap_8 = set(data.get("exact_or_token_overlap_yolo_ids", []))
    strict_novel_32 = set(data.get("pure_novel_yolo_ids", []))
    non_exact_39 = set(range(47)) - overlap_8
    return overlap_8, non_exact_39, strict_novel_32


def has_pycocotools() -> bool:
    try:
        import pycocotools.coco  # noqa: F401
        import pycocotools.cocoeval  # noqa: F401
        return True
    except Exception:
        return False


def load_coco_gt_fixed(gt_path: Path) -> Dict:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    anns = gt["annotations"]
    if len({a["id"] for a in anns}) != len(anns):
        for idx, a in enumerate(anns, start=1):
            a["id"] = idx
    for a in anns:
        a["iscrowd"] = 1 if a.get("iscrowd", 0) else 0
    return gt


def evaluate_ultralytics(
    last_pt: Path,
    test_yaml: Path,
    overlap_8: set,
    non_exact_39: set,
    strict_novel_32: set,
    imgsz: int = 640,
    batch: int = 16,
) -> Dict[str, float]:
    from ultralytics import RTDETR

    model = RTDETR(str(last_pt))
    t0 = time.perf_counter()
    metrics = model.val(
        data=str(test_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=2,
        verbose=False,
    )
    eval_sec = time.perf_counter() - t0

    cids = np.array(metrics.box.ap_class_index, dtype=int)
    ap = np.array(metrics.box.ap, dtype=float) * 100.0
    ap50 = np.array(metrics.box.ap50, dtype=float) * 100.0
    all_ap = np.array(metrics.box.all_ap, dtype=float) * 100.0
    ap75 = all_ap[:, 5] if all_ap.ndim == 2 and all_ap.shape[1] > 5 else np.zeros_like(ap50)

    def mean_for(id_set: set) -> float:
        mask = np.isin(cids, list(id_set))
        return float(np.mean(ap[mask])) if np.any(mask) else 0.0

    return {
        "All_AP": float(np.mean(ap)) if len(ap) else 0.0,
        "All_AP50": float(np.mean(ap50)) if len(ap50) else 0.0,
        "All_AP75": float(np.mean(ap75)) if len(ap75) else 0.0,
        "Overlap_AP": mean_for(overlap_8),
        "NonExact_AP": mean_for(non_exact_39),
        "StrictNovel_AP": mean_for(strict_novel_32),
        "Inference_ms": float(metrics.speed.get("inference", 0.0)),
        "Eval_Wall_Sec": eval_sec,
    }


def evaluate_pycocotools(
    last_pt: Path,
    test_images_dir: Path,
    gt: Dict,
    overlap_8: set,
    non_exact_39: set,
    strict_novel_32: set,
    imgsz: int = 640,
    conf: float = 0.001,
    max_det: int = 100,
) -> Dict[str, Optional[float]]:
    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from ultralytics import RTDETR

    model = RTDETR(str(last_pt))
    t0 = time.perf_counter()

    # Build mapping category index -> gt category_id (camo5_test_split1_reindexed uses 0..46)
    cat_ids_sorted = sorted(c["id"] for c in gt["categories"])
    use_direct_id = cat_ids_sorted == list(range(47))

    predictions = []
    for im_info in gt["images"]:
        iid = im_info["id"]
        w, h = float(im_info["width"]), float(im_info["height"])
        img_path = test_images_dir / im_info["file_name"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Thiếu ảnh test: {img_path}")
        res = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf,
            max_det=max_det,
            device=0,
            verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            continue
        xyxys = boxes.xyxy.cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        clss = boxes.cls.cpu().tolist()
        for xyxy, score, cls_idx in zip(xyxys, scores, clss):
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
            predictions.append({
                "image_id": iid,
                "category_id": cid,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(score),
            })

    truth = COCO()
    truth.dataset = gt
    truth.createIndex()
    if predictions:
        dets = truth.loadRes(predictions)
    else:
        dets = COCO()
        dets.dataset = {"images": gt["images"], "categories": gt["categories"], "annotations": []}
        dets.createIndex()

    ev = COCOeval(truth, dets, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    per_cat = {}
    for idx, cid in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, idx, 0, -1]
        p = p[p >= 0]
        yolo_idx = cid if use_direct_id else cat_ids_sorted.index(cid)
        per_cat[yolo_idx] = float(p.mean()) * 100.0 if p.size else 0.0

    def group_mean(id_set: set) -> float:
        vals = [per_cat[i] for i in id_set if i in per_cat]
        return float(np.mean(vals)) if vals else 0.0

    return {
        "COCO_AP": float(ev.stats[0]) * 100.0 if ev.stats[0] >= 0 else None,
        "COCO_AP50": float(ev.stats[1]) * 100.0 if ev.stats[1] >= 0 else None,
        "COCO_AP75": float(ev.stats[2]) * 100.0 if ev.stats[2] >= 0 else None,
        "COCO_Overlap_AP": group_mean(overlap_8),
        "COCO_NonExact_AP": group_mean(non_exact_39),
        "COCO_StrictNovel_AP": group_mean(strict_novel_32),
        "COCO_Eval_Sec": time.perf_counter() - t0,
    }


def read_train_wall_sec(run_dir: Path) -> float:
    results_csv = run_dir / "results.csv"
    if not results_csv.exists():
        return 0.0
    lines = results_csv.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return 0.0
    hdr = [h.strip() for h in lines[0].split(",")]
    last = [v.strip() for v in lines[-1].split(",")]
    if "time" in hdr:
        try:
            return float(last[hdr.index("time")])
        except (ValueError, IndexError):
            return 0.0
    return 0.0


def fmt_opt(val, ndigits: int = 2) -> str:
    if val is None or val == "":
        return "—"
    return f"{float(val):.{ndigits}f}"


def write_report(report_path: Path, rows_by_key: Dict, k_shots: List[int], seeds: List[int]):
    def fmt_ms_ddof1(vals: List[float]) -> str:
        if not vals:
            return "—"
        if len(vals) == 1:
            return f"{vals[0]:.2f}"
        return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}"

    lines = [
        "# Báo Cáo Đối Chứng Khóa Backbone `RT-DETR-L` (`freeze=10` vs `freeze=0`) trên CAMO-FS",
        "",
        "- **Giao thức:** `epochs=50`, `imgsz=640`, `batch=8`, `optimizer='auto'`, `mosaic=0`, `close_mosaic=0`, `deterministic=False`, **`val=False`** (`val:` trỏ về support), `amp=True`, `cache=False`, chấm duy nhất **`weights/last.pt`** trên `2.655` ảnh Test gốc.",
        "- **So sánh trực diện:** `freeze=10` (khóa 10 tầng Backbone `HGNetV2` `0..9`, chạy cục bộ trên RTX 5060) vs `freeze=0` (Tài, `origin/tai/transformer`, `pycocotools` fixed GT).",
        f"- **Phạm vi:** `k ∈ {k_shots}`, `seeds ∈ {seeds}` (`Mean ± SD`, sample SD `ddof=1` khớp `results_summary.csv` của Tài).",
        f"- **Mốc đối chiếu Kaggle (`k=5, seed=0, freeze=10`):** `pycocotools = {KAGGLE_REF_K5_S0['COCO_AP']:.2f} AP`, `Ultralytics = {KAGGLE_REF_K5_S0['U_AP']:.2f} AP`.",
        "",
        "## 1. Bảng Tổng Hợp 3 Seed (`Mean ± SD`, `ddof=1`)",
        "",
        "| k-shot | `freeze=0` Tài (COCO AP) | `freeze=10` Local (COCO AP) | Δ Mean COCO AP | `freeze=10` (Ultra AP) | COCO Overlap (8) | COCO Non-Exact (39) | COCO StrictNovel (32) | n |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in k_shots:
        r_list = [rows_by_key[(k, s)] for s in seeds if (k, s) in rows_by_key]
        if not r_list:
            continue
        coco_vals = [float(r["COCO_AP"]) for r in r_list if r.get("COCO_AP") is not None]
        ultra_vals = [float(r["All_AP"]) for r in r_list]
        ov_vals = [float(r["COCO_Overlap_AP"]) for r in r_list if r.get("COCO_Overlap_AP") is not None]
        ne_vals = [float(r["COCO_NonExact_AP"]) for r in r_list if r.get("COCO_NonExact_AP") is not None]
        sn_vals = [float(r["COCO_StrictNovel_AP"]) for r in r_list if r.get("COCO_StrictNovel_AP") is not None]

        tai_pair = TAI_FREEZE0_SUMMARY_3SEED.get(k)
        tai_str = f"{tai_pair[0]:.2f} ± {tai_pair[1]:.2f}" if tai_pair else "—"
        if tai_pair and coco_vals:
            if len(coco_vals) == len(seeds) and len(seeds) == 3:
                delta_str = f"**{np.mean(coco_vals) - tai_pair[0]:+.2f}**"
            else:
                tai_sub = [TAI_FREEZE0_COCO_AP[(k, s)] for s in seeds if (k, s) in rows_by_key and (k, s) in TAI_FREEZE0_COCO_AP]
                delta_str = f"**{np.mean(coco_vals) - np.mean(tai_sub):+.2f}** *(n={len(coco_vals)})*"
        else:
            delta_str = "—"

        lines.append(
            f"| **{k}-shot** | {tai_str} | **{fmt_ms_ddof1(coco_vals)}** | {delta_str} | "
            f"{fmt_ms_ddof1(ultra_vals)} | {fmt_ms_ddof1(ov_vals)} | {fmt_ms_ddof1(ne_vals)} | {fmt_ms_ddof1(sn_vals)} | {len(r_list)} |"
        )

    lines.extend([
        "",
        "## 2. Chi Tiết Từng Seed (`seed = 0, 1, 2`)",
        "",
        "| k-shot | seed | `freeze=0` Tài (COCO AP) | `freeze=10` (COCO AP) | Δ COCO AP | `freeze=10` (Ultra AP) | COCO AP50 | COCO AP75 | COCO Overlap (8) | COCO Non-Exact (39) | COCO StrictNovel (32) | Train (s) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k in k_shots:
        for s in seeds:
            r = rows_by_key.get((k, s))
            if r is None:
                continue
            tai_ap = TAI_FREEZE0_COCO_AP.get((k, s))
            coco_ap = r.get("COCO_AP")
            if tai_ap is not None and coco_ap is not None:
                delta_str = f"**{float(coco_ap) - tai_ap:+.2f}**"
            else:
                delta_str = "—"
            lines.append(
                f"| **{k}-shot** | {s} | {fmt_opt(tai_ap)} | **{fmt_opt(coco_ap)}** | {delta_str} | "
                f"{r['All_AP']:.2f} | {fmt_opt(r.get('COCO_AP50'))} | {fmt_opt(r.get('COCO_AP75'))} | "
                f"{fmt_opt(r.get('COCO_Overlap_AP'))} | {fmt_opt(r.get('COCO_NonExact_AP'))} | "
                f"{fmt_opt(r.get('COCO_StrictNovel_AP'))} | {r['Train_Wall_Sec']:.1f} |"
            )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Đối chứng RT-DETR-L freeze=10 trên k=1,2,3,5")
    parser.add_argument("--config-dir", type=str, default="runs/configs")
    parser.add_argument("--runs-dir", type=str, default="runs/models")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--overlap-json", type=str, default="results/class_overlap.json")
    parser.add_argument("--gt-json", type=str, default="runs/processed_data/coco_annotations/camo5_test_split1_reindexed.json")
    parser.add_argument("--test-images", type=str, default="runs/processed_data/test/images")
    parser.add_argument("--k-shots", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-coco", action="store_true")
    args = parser.parse_args()

    import torch
    from ultralytics import RTDETR

    config_dir = Path(args.config_dir).resolve()
    runs_dir = Path(args.runs_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    overlap_json = Path(args.overlap_json).resolve()
    gt_json_path = Path(args.gt_json).resolve()
    test_images_dir = Path(args.test_images).resolve()

    ensure_portable_yaml_paths(config_dir)
    test_yaml = config_dir / "camo_test.yaml"
    if not test_yaml.exists():
        raise FileNotFoundError(f"Thiếu {test_yaml}")

    overlap_8, non_exact_39, strict_novel_32 = load_class_groups(overlap_json)
    use_coco = (not args.skip_coco) and has_pycocotools() and gt_json_path.exists() and test_images_dir.exists()
    gt = load_coco_gt_fixed(gt_json_path) if use_coco else None
    print(f"[INFO] pycocotools enabled? {use_coco} (gt={gt_json_path.name})", flush=True)

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "rtdetr_freeze_ablation_raw.csv"
    report_path = results_dir / "rtdetr_freeze_ablation_report.md"

    fieldnames = [
        "model", "freeze", "k", "seed",
        "All_AP", "All_AP50", "All_AP75",
        "Overlap_AP", "NonExact_AP", "StrictNovel_AP",
        "COCO_AP", "COCO_AP50", "COCO_AP75",
        "COCO_Overlap_AP", "COCO_NonExact_AP", "COCO_StrictNovel_AP",
        "Inference_ms", "Train_Wall_Sec", "Eval_Wall_Sec", "COCO_Eval_Sec",
    ]

    existing: Dict = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (int(r["k"]), int(r["seed"]))
                parsed = {}
                for fn in fieldnames:
                    v = r.get(fn, "")
                    if fn == "model":
                        parsed[fn] = v
                    elif fn in ("freeze", "k", "seed"):
                        parsed[fn] = int(v)
                    else:
                        parsed[fn] = float(v) if v not in ("", "None", None) else None
                existing[key] = parsed

    weights_ref = str((REPO_ROOT / "rtdetr-l.pt").resolve()) if (REPO_ROOT / "rtdetr-l.pt").exists() else "rtdetr-l.pt"

    for k in args.k_shots:
        for seed in args.seeds:
            data_yaml = config_dir / f"camo_k{k}_seed{seed}.yaml"
            if not data_yaml.exists():
                raise FileNotFoundError(f"Thiếu {data_yaml}")

            run_name = f"rtdetr_l_freeze{args.freeze}_k{k}_seed{seed}"
            run_dir = runs_dir / run_name
            last_pt = run_dir / "weights" / "last.pt"

            if not last_pt.exists():
                print(f"\n[TRAIN] Đang huấn luyện {run_name} (freeze={args.freeze}, optimizer=auto, val=False)...", flush=True)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                model = RTDETR(weights_ref)
                model.train(
                    data=str(data_yaml),
                    epochs=args.epochs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=0,
                    workers=0,
                    freeze=args.freeze,
                    optimizer="auto",
                    mosaic=0,
                    close_mosaic=0,
                    seed=seed,
                    deterministic=False,
                    val=False,
                    amp=True,
                    cache=False,
                    project=str(runs_dir),
                    name=run_name,
                    exist_ok=True,
                    verbose=False,
                )
                train_sec = time.perf_counter() - t0
                print(f"[TRAIN DONE] {run_name} hoàn tất sau {train_sec:.1f}s ({train_sec/60:.2f} phút)", flush=True)
                del model
                torch.cuda.empty_cache()
            else:
                train_sec = read_train_wall_sec(run_dir)
                print(f"[SKIP TRAIN] Đã tồn tại {last_pt} (train_sec≈{train_sec:.1f}s)", flush=True)

            key = (k, seed)
            need_eval = key not in existing or (use_coco and existing[key].get("COCO_AP") is None)
            if not need_eval:
                row = existing[key]
                print(f"[CACHED EVAL] Đã có đủ kết quả của {run_name}", flush=True)
            else:
                print(f"[EVAL-ULTRA] Chấm last.pt của {run_name} trên {test_yaml.name}...", flush=True)
                u_res = evaluate_ultralytics(
                    last_pt, test_yaml, overlap_8, non_exact_39, strict_novel_32, imgsz=args.imgsz, batch=16
                )
                if use_coco:
                    print(f"[EVAL-COCO] Chấm pycocotools COCOeval last.pt của {run_name}...", flush=True)
                    c_res = evaluate_pycocotools(
                        last_pt, test_images_dir, gt, overlap_8, non_exact_39, strict_novel_32, imgsz=args.imgsz
                    )
                else:
                    c_res = {
                        "COCO_AP": None, "COCO_AP50": None, "COCO_AP75": None,
                        "COCO_Overlap_AP": None, "COCO_NonExact_AP": None, "COCO_StrictNovel_AP": None,
                        "COCO_Eval_Sec": None,
                    }
                row = {
                    "model": "rtdetr_l",
                    "freeze": args.freeze,
                    "k": k,
                    "seed": seed,
                    **u_res,
                    **c_res,
                    "Train_Wall_Sec": train_sec,
                }
                existing[key] = row
                torch.cuda.empty_cache()

            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for r in sorted(existing.values(), key=lambda x: (x["k"], x["seed"])):
                    writer.writerow({fn: ("" if r.get(fn) is None else r.get(fn)) for fn in fieldnames})

            write_report(report_path, existing, args.k_shots, args.seeds)
            tai_ap = TAI_FREEZE0_COCO_AP.get((k, seed))
            c_str = fmt_opt(row.get("COCO_AP"))
            print(
                f"  -> k={k}, seed={seed}: Ultra AP={row['All_AP']:.2f} | COCO AP={c_str} "
                f"(Tài F0={fmt_opt(tai_ap)}) | StrictNovel(U)={row['StrictNovel_AP']:.2f} | "
                f"Train={row['Train_Wall_Sec']:.1f}s",
                flush=True,
            )

    write_report(report_path, existing, args.k_shots, args.seeds)
    print(f"\n[HOÀN TẤT] CSV thô: {csv_path}")
    print(f"[HOÀN TẤT] Báo cáo: {report_path}")


if __name__ == "__main__":
    main()
