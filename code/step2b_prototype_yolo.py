#!/usr/bin/env python3
"""
Bước 2B: Thực nghiệm Few-Shot YOLO dựa trên Prototype trên CAMO-FS (trên nền v8s_rich_backbone).

Hai biến thể Prototype được kiểm chứng công bằng cùng giao thức nghiêm ngặt với Bước 2 & 3
(epochs=50, batch=8, imgsz=640, freeze=10, AdamW, lr0=0.0005, mosaic=0.0, val=False, chỉ chấm last.pt):

1. `v8s_proto_imprint`:
   - Trích xuất FG-BG Support Prototypes (RoIAlign 3x3 trọng số trung tâm, trừ trung bình nền) từ tập k-shot.
   - Gán trực tiếp (Weight Imprinting) vào 39 hàng lớp mới của tầng Conv2d(128, 47, 1) cuối cùng của Detect.cv3,
     kèm bù bias theo vector nền.
   - Giữ 100% kiến trúc chuẩn YOLOv8s Pure CNN (0 tham số thêm, 0 ms phụ trội khi suy luận).

2. `v8s_bg_cosine_proto`:
   - Thay tầng phân loại tuyến tính Conv2d(128, 47, 1) ở Detect.cv3 bằng BGPrototypeCosineHead:
       logit_{s, c}(x, y) = tau_s * <Norm(f_s(x, y) - mu_s^bg), Norm(w_{s, c})> + b_{s, c}
   - Khởi tạo mu_s^bg từ nền Support và w_{s, c} từ FG-BG Support Prototypes (39 lớp mới) + hướng COCO chuẩn hóa (8 lớp trùng).
   - Loại bỏ chênh lệch độ lớn vector trọng số giữa nhóm trùng COCO và nhóm loài mới, đồng thời tách nền ngụy trang.
"""

import argparse
import csv
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

# Đảm bảo import `proto_modules` ổn định cho cả lúc lưu/nạp checkpoint `last.pt`
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from proto_modules import (  # noqa: E402
    BGPrototypeCosineHead,
    apply_bg_cosine_proto_to_detect,
    apply_proto_imprint_to_detect,
    diagnose_support_features,
    extract_support_fg_bg_prototypes,
    find_coco_matched_class_ids,
)
from step2_screen_models import ensure_portable_yaml_paths  # noqa: E402


PROTO_VARIANTS: Dict[str, Dict] = {
    "v8s_proto_imprint": {
        "weights": "yolov8s.pt",
        "freeze": 10,
        "lr0": 0.0005,
        "mosaic": 0.0,
        "close_mosaic": 0,
        "proto_mode": "proto_imprint",
        "init_scale": 6.0,
        "imprint_all_classes": False,
        "desc": "YOLOv8s + FG-BG Support Prototype Weight Imprinting (100% Pure CNN)",
    },
    "v8s_bg_cosine_proto": {
        "weights": "yolov8s.pt",
        "freeze": 10,
        "lr0": 0.0005,
        "mosaic": 0.0,
        "close_mosaic": 0,
        "proto_mode": "bg_cosine_proto",
        "init_scale": 6.0,
        "imprint_all_classes": False,
        "desc": "YOLOv8s + Background-Centered Cosine Prototype Head (TFA-style)",
    },
    "yolo11s_proto_imprint": {
        "weights": "yolo11s.pt",
        "freeze": 11,
        "lr0": 0.0005,
        "mosaic": 0.0,
        "close_mosaic": 0,
        "proto_mode": "proto_imprint",
        "init_scale": 6.0,
        "imprint_all_classes": False,
        "desc": "YOLO11s (C2PSA) + FG-BG Support Prototype Weight Imprinting",
    },
    "yolo11s_bg_cosine_proto": {
        "weights": "yolo11s.pt",
        "freeze": 11,
        "lr0": 0.0005,
        "mosaic": 0.0,
        "close_mosaic": 0,
        "proto_mode": "bg_cosine_proto",
        "init_scale": 6.0,
        "imprint_all_classes": False,
        "desc": "YOLO11s (C2PSA) + Background-Centered Cosine Prototype Head (TFA-style)",
    },
}


def make_proto_trainer_class(
    proto_mode: str,
    init_scale: float = 12.0,
    imprint_all_classes: bool = False,
):
    """Tạo lớp con DetectionTrainer để gắn Prototype ngay sau bước load/cls_remap và trước freeze/optimizer/EMA."""
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class ProtoDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            support_img_dir = Path(self.data["train"])
            nc = int(self.data["nc"])
            imgsz = int(self.args.imgsz)
            coco_matched = find_coco_matched_class_ids(
                getattr(weights, "names", None),
                getattr(model, "names", None),
            )
            proto_stats = extract_support_fg_bg_prototypes(
                model=model,
                support_images_dir=support_img_dir,
                nc=nc,
                imgsz=imgsz,
            )
            total_filled = int((proto_stats[0]["counts"] > 0).sum().item())
            if proto_mode == "proto_imprint":
                apply_proto_imprint_to_detect(
                    model=model,
                    proto_stats=proto_stats,
                    coco_matched_ids=coco_matched,
                    imprint_all_classes=imprint_all_classes,
                )
                print(
                    f"[PROTO-IMPRINT] Support={support_img_dir.parent.name} | "
                    f"classes_with_proto={total_filled}/{nc} | coco_kept={len(coco_matched)}",
                    flush=True,
                )
            elif proto_mode == "bg_cosine_proto":
                apply_bg_cosine_proto_to_detect(
                    model=model,
                    proto_stats=proto_stats,
                    coco_matched_ids=coco_matched,
                    init_scale=init_scale,
                    imprint_all_classes=imprint_all_classes,
                    learnable_bg=True,
                )
                print(
                    f"[BG-COSINE-PROTO] Support={support_img_dir.parent.name} | "
                    f"classes_with_proto={total_filled}/{nc} | coco_dir_kept={len(coco_matched)} | "
                    f"init_scale={init_scale}",
                    flush=True,
                )
            else:
                raise ValueError(f"Unknown proto_mode: {proto_mode}")
            return model

    return ProtoDetectionTrainer


def load_class_groups(overlap_json: Path) -> Tuple[List[int], List[int], List[int]]:
    """Đọc 3 nhóm lớp từ class_overlap.json: Exact 8, Semantic Family 7, Strictly Novel 32."""
    with open(overlap_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    exact_ids = [int(x) for x in data.get("exact_or_token_overlap_yolo_ids", [])]
    all_ov_ids = [int(x) for x in data.get("All_overlap_including_semantic_yolo_ids", [])]
    strict_novel_ids = [int(x) for x in data.get("pure_novel_yolo_ids", [])]
    sem_ids = sorted(set(all_ov_ids) - set(exact_ids))
    return exact_ids, sem_ids, strict_novel_ids


def evaluate_proto_last_pt(
    last_pt: Path,
    test_yaml: Path,
    exact_ids: List[int],
    sem_ids: List[int],
    strict_novel_ids: List[int],
    imgsz: int = 640,
    batch: int = 16,
) -> Dict[str, float]:
    from ultralytics import YOLO

    model = YOLO(str(last_pt))
    t0 = time.perf_counter()
    metrics = model.val(
        data=str(test_yaml),
        split="test",
        imgsz=imgsz,
        batch=batch,
        device=0,
        workers=0,
        verbose=False,
    )
    eval_sec = time.perf_counter() - t0

    eval_class_ids = np.array(metrics.box.ap_class_index, dtype=int)
    ap_50_95 = np.array(metrics.box.ap, dtype=float) * 100.0
    ap_50 = np.array(metrics.box.ap50, dtype=float) * 100.0
    all_ap_matrix = np.array(metrics.box.all_ap, dtype=float) * 100.0
    ap_75 = (
        all_ap_matrix[:, 5]
        if all_ap_matrix.ndim == 2 and all_ap_matrix.shape[1] > 5
        else np.zeros_like(ap_50)
    )

    ov_mask = np.isin(eval_class_ids, exact_ids)
    non_exact_mask = ~ov_mask
    sem_mask = np.isin(eval_class_ids, sem_ids)
    strict_mask = np.isin(eval_class_ids, strict_novel_ids)

    def _mean(arr: np.ndarray, mask: np.ndarray) -> float:
        return float(np.mean(arr[mask])) if np.any(mask) else 0.0

    speed_ms = float(metrics.speed.get("inference", 0.0))
    return {
        "All_AP": float(np.mean(ap_50_95)) if len(ap_50_95) else 0.0,
        "All_AP50": float(np.mean(ap_50)) if len(ap_50) else 0.0,
        "All_AP75": float(np.mean(ap_75)) if len(ap_75) else 0.0,
        "Overlap_AP": _mean(ap_50_95, ov_mask),
        "Overlap_AP50": _mean(ap_50, ov_mask),
        "Novel_AP": _mean(ap_50_95, non_exact_mask),
        "Novel_AP50": _mean(ap_50, non_exact_mask),
        "SemFamily7_AP": _mean(ap_50_95, sem_mask),
        "StrictNovel32_AP": _mean(ap_50_95, strict_mask),
        "Inference_ms": speed_ms,
        "Eval_Wall_Sec": eval_sec,
    }


def resolve_weights_path(weights_name: str, project_root: Path) -> str:
    local_candidate = project_root / weights_name
    return str(local_candidate) if local_candidate.exists() else weights_name


def run_sanity_test(config_dir: Path, project_root: Path, variants: List[str]):
    """Kiểm thử nhanh (1 epoch trên k1_seed0 vào thư mục tạm) cho các biến thể Prototype: train -> save -> load -> fuse -> infer."""
    from ultralytics import YOLO

    ensure_portable_yaml_paths(config_dir)
    data_yaml = config_dir / "camo_k1_seed0.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"Thiếu {data_yaml}")

    with tempfile.TemporaryDirectory(prefix="camo_proto_sanity_") as tmp:
        tmp_dir = Path(tmp)
        for var_name in variants:
            if var_name not in PROTO_VARIANTS:
                raise ValueError(f"Biến thể '{var_name}' không hợp lệ. Chọn từ: {list(PROTO_VARIANTS.keys())}")
            cfg = PROTO_VARIANTS[var_name]
            print(f"\n[SANITY] Testing {var_name} (1 epoch)...", flush=True)
            weights_path = resolve_weights_path(cfg["weights"], project_root)
            trainer_cls = make_proto_trainer_class(
                proto_mode=cfg["proto_mode"],
                init_scale=cfg["init_scale"],
                imprint_all_classes=cfg["imprint_all_classes"],
            )
            model = YOLO(weights_path)
            model.train(
                trainer=trainer_cls,
                data=str(data_yaml),
                epochs=1,
                imgsz=640,
                batch=8,
                device=0 if torch.cuda.is_available() else "cpu",
                workers=0,
                freeze=cfg["freeze"],
                optimizer="AdamW",
                lr0=cfg["lr0"],
                mosaic=cfg["mosaic"],
                close_mosaic=cfg["close_mosaic"],
                seed=0,
                deterministic=True,
                val=False,
                cache=False,
                project=str(tmp_dir),
                name=var_name,
                exist_ok=True,
                verbose=False,
            )
            last_pt = tmp_dir / var_name / "weights" / "last.pt"
            assert last_pt.exists(), f"Không tìm thấy {last_pt}"

            reloaded = YOLO(str(last_pt))
            det = reloaded.model.model[-1]
            if cfg["proto_mode"] == "bg_cosine_proto":
                assert isinstance(det.cv3[0][-1], BGPrototypeCosineHead), "BGPrototypeCosineHead không được khôi phục!"
            else:
                assert isinstance(det.cv3[0][-1], torch.nn.Conv2d), "Conv2d chuẩn bị thay đổi ngoài ý muốn!"

            reloaded.fuse()
            dummy = torch.zeros(1, 3, 640, 640, device="cuda:0" if torch.cuda.is_available() else "cpu")
            reloaded.model.to(dummy.device).eval()
            with torch.no_grad():
                out = reloaded.model(dummy)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            assert tuple(pred.shape) == (1, 51, 8400), f"Sai shape đầu ra: {tuple(pred.shape)}"
            assert torch.isfinite(pred).all(), "Đầu ra chứa NaN/Inf!"
            print(
                f"[PASS] {var_name}: save/load last.pt + fuse + forward shape={tuple(pred.shape)}, finite=True",
                flush=True,
            )
    print("\n=== SANITY TEST PROTOTYPE PASS 100% ===", flush=True)


def load_baselines(baseline_csv: Path) -> Dict[Tuple[str, int], List[Dict[str, float]]]:
    """Đọc kết quả baseline (`v8s_rich_backbone`, `yolo11s_spatial_attn`) từ model_stability_raw.csv."""
    out = defaultdict(list)
    if not baseline_csv.exists():
        return out
    with open(baseline_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["variant"] in {"v8s_rich_backbone", "yolo11s_spatial_attn"}:
                out[(r["variant"], int(r["k"]))].append({
                    "seed": int(r["seed"]),
                    "All_AP": float(r["All_AP"]),
                    "All_AP50": float(r["All_AP50"]),
                    "All_AP75": float(r["All_AP75"]),
                    "Overlap_AP": float(r["Overlap_AP"]),
                    "Novel_AP": float(r["Novel_AP"]),
                    "Inference_ms": float(r["Inference_ms"]),
                })
    return out


def run_prototype_benchmark(
    config_dir: Path,
    runs_dir: Path,
    results_dir: Path,
    overlap_json: Path,
    variants: List[str],
    k_shots: List[int],
    seeds: List[int],
    epochs: int = 50,
    batch: int = 8,
    imgsz: int = 640,
    cache_ram: bool = True,
):
    from ultralytics import YOLO

    project_root = CODE_DIR.parent
    config_dir = config_dir.resolve()
    runs_dir = runs_dir.resolve()
    results_dir = results_dir.resolve()
    overlap_json = overlap_json.resolve()

    ensure_portable_yaml_paths(config_dir)
    exact_ids, sem_ids, strict_novel_ids = load_class_groups(overlap_json)
    test_yaml = config_dir / "camo_test.yaml"
    if not test_yaml.exists():
        raise FileNotFoundError(f"Chưa có file {test_yaml}")

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "prototype_experiment_raw.csv"
    existing_evals: Dict[Tuple[str, int, int], Dict] = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["variant"], int(r["k"]), int(r["seed"]))
                existing_evals[key] = {
                    "variant": r["variant"],
                    "weights": r["weights"],
                    "k": int(r["k"]),
                    "seed": int(r["seed"]),
                    "All_AP": float(r["All_AP"]),
                    "All_AP50": float(r["All_AP50"]),
                    "All_AP75": float(r["All_AP75"]),
                    "Overlap_AP": float(r["Overlap_AP"]),
                    "Overlap_AP50": float(r["Overlap_AP50"]),
                    "Novel_AP": float(r["Novel_AP"]),
                    "Novel_AP50": float(r["Novel_AP50"]),
                    "SemFamily7_AP": float(r["SemFamily7_AP"]),
                    "StrictNovel32_AP": float(r["StrictNovel32_AP"]),
                    "Inference_ms": float(r["Inference_ms"]),
                    "Eval_Wall_Sec": float(r["Eval_Wall_Sec"]),
                }

    for var_name in variants:
        if var_name not in PROTO_VARIANTS:
            raise ValueError(f"Biến thể '{var_name}' không hợp lệ. Chọn từ: {list(PROTO_VARIANTS.keys())}")
        cfg = PROTO_VARIANTS[var_name]
        weights_path = resolve_weights_path(cfg["weights"], project_root)

        for k in k_shots:
            for seed in seeds:
                data_yaml = config_dir / f"camo_k{k}_seed{seed}.yaml"
                run_name = f"{var_name}_k{k}_seed{seed}"
                run_dir = runs_dir / run_name
                last_pt = run_dir / "weights" / "last.pt"
                res_csv = run_dir / "results.csv"
                completed_epochs = (
                    max(0, len(res_csv.read_text(encoding="utf-8").splitlines()) - 1)
                    if res_csv.exists()
                    else 0
                )

                if not (last_pt.exists() and completed_epochs >= epochs):
                    print(f"\n[TRAIN] Đang huấn luyện {run_name} ({cfg['desc']})...", flush=True)
                    trainer_cls = make_proto_trainer_class(
                        proto_mode=cfg["proto_mode"],
                        init_scale=cfg["init_scale"],
                        imprint_all_classes=cfg["imprint_all_classes"],
                    )
                    model = YOLO(weights_path)
                    model.train(
                        trainer=trainer_cls,
                        data=str(data_yaml),
                        epochs=epochs,
                        imgsz=imgsz,
                        batch=batch,
                        device=0,
                        workers=0,
                        freeze=cfg["freeze"],
                        optimizer="AdamW",
                        lr0=cfg["lr0"],
                        mosaic=cfg["mosaic"],
                        close_mosaic=cfg["close_mosaic"],
                        seed=seed,
                        deterministic=True,
                        val=False,
                        cache="ram" if cache_ram else False,
                        project=str(runs_dir),
                        name=run_name,
                        exist_ok=True,
                        verbose=False,
                    )

                if (var_name, k, seed) in existing_evals and last_pt.exists():
                    row = existing_evals[(var_name, k, seed)]
                    print(f"[CACHED EVAL] {run_name}", flush=True)
                else:
                    print(f"[EVAL] Chấm điểm last.pt của {run_name} trên tập Test...", flush=True)
                    res = evaluate_proto_last_pt(
                        last_pt, test_yaml, exact_ids, sem_ids, strict_novel_ids, imgsz=imgsz
                    )
                    row = {
                        "variant": var_name,
                        "weights": cfg["weights"],
                        "k": k,
                        "seed": seed,
                        **res,
                    }
                    existing_evals[(var_name, k, seed)] = row

                print(
                    f"  -> All AP: {row['All_AP']:.2f} (AP50: {row['All_AP50']:.2f}) | "
                    f"Non-Exact39: {row['Novel_AP']:.2f} | StrictNovel32: {row['StrictNovel32_AP']:.2f} | "
                    f"Overlap8: {row['Overlap_AP']:.2f} | Speed: {row['Inference_ms']:.2f} ms",
                    flush=True,
                )

                all_saved_rows = list(existing_evals.values())
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(all_saved_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(all_saved_rows)

    # Xuất báo cáo đối chiếu trực tiếp với baseline v8s_rich_backbone & yolo11s_spatial_attn
    grouped = defaultdict(list)
    for row in existing_evals.values():
        grouped[(row["variant"], row["k"])].append(row)

    baselines = load_baselines(results_dir / "model_stability_raw.csv")
    md_lines = [
        "# Kết Quả Thực Nghiệm Few-Shot Prototype Trên Nền YOLOv8s & YOLO11s (`CAMO-FS`)",
        "",
        "Giao thức: `epochs=50`, `batch=8`, `imgsz=640`, `freeze=10` (YOLOv8s) / `freeze=11` (YOLO11s), `AdamW`, `lr0=0.0005`, `mosaic=0.0`, `val=False`, đánh giá duy nhất trên `weights/last.pt` trên 2.655 ảnh Test (3.108 instances).",
        "",
        "## 1. So Sánh Trực Tiếp Với Baseline Fine-Tune (`v8s_rich_backbone`, `yolo11s_spatial_attn`)",
        "| Phương pháp | k-shot | Seeds | Box AP (All 47) | Box AP50 | Box AP75 | Non-Exact AP (39) | Strictly Novel (32) | COCO-Overlap (8) | Độ trễ (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    row_order = [
        ("baseline", "v8s_rich_backbone", "`v8s_rich_backbone` (Baseline)"),
        ("proto", "v8s_proto_imprint", "`v8s_proto_imprint`"),
        ("proto", "v8s_bg_cosine_proto", "`v8s_bg_cosine_proto`"),
        ("baseline", "yolo11s_spatial_attn", "`yolo11s_spatial_attn` (Baseline)"),
        ("proto", "yolo11s_proto_imprint", "`yolo11s_proto_imprint`"),
        ("proto", "yolo11s_bg_cosine_proto", "`yolo11s_bg_cosine_proto`"),
    ]

    all_ks = sorted({k for _, k in grouped.keys()})
    for k in all_ks:
        for kind, var_name, label in row_order:
            if kind == "baseline":
                rows = baselines.get((var_name, k), [])
                if not rows:
                    continue
                def _bm(key: str) -> str:
                    vals = [r[key] for r in rows]
                    return f"{np.mean(vals):.2f} ± {np.std(vals):.2f}"
                md_lines.append(
                    f"| {label} | {k}-shot | {len(rows)} | "
                    f"**{_bm('All_AP')}** | {_bm('All_AP50')} | {_bm('All_AP75')} | "
                    f"{_bm('Novel_AP')} | — | {_bm('Overlap_AP')} | "
                    f"{np.mean([r['Inference_ms'] for r in rows]):.2f} ms |"
                )
            else:
                rows = grouped.get((var_name, k), [])
                if not rows:
                    continue
                def _pm(key: str) -> str:
                    vals = [r[key] for r in rows]
                    return f"{np.mean(vals):.2f} ± {np.std(vals):.2f}" if len(vals) > 1 else f"{vals[0]:.2f}"
                md_lines.append(
                    f"| {label} | {k}-shot | {len(rows)} | "
                    f"**{_pm('All_AP')}** | {_pm('All_AP50')} | {_pm('All_AP75')} | "
                    f"{_pm('Novel_AP')} | {_pm('StrictNovel32_AP')} | {_pm('Overlap_AP')} | "
                    f"{np.mean([r['Inference_ms'] for r in rows]):.2f} ms |"
                )

    md_path = results_dir / "prototype_experiment_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[HOÀN TẤT] Báo cáo Prototype: {md_path}", flush=True)
    print(f"[HOÀN TẤT] Dữ liệu thô:       {csv_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Bước 2B: Thực nghiệm Prototype-based Few-Shot YOLO trên CAMO-FS")
    parser.add_argument("--config-dir", type=str, default="runs/configs")
    parser.add_argument("--runs-dir", type=str, default="runs/models")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--overlap-json", type=str, default="results/class_overlap.json")
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=["v8s_proto_imprint", "v8s_bg_cosine_proto", "yolo11s_proto_imprint", "yolo11s_bg_cosine_proto"],
    )
    parser.add_argument("--k-shots", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--sanity-test", action="store_true", help="Chạy kiểm thử nhanh 1 epoch cho các biến thể chọn")
    parser.add_argument("--diagnose-features", action="store_true", help="Chẩn đoán độ lệch nền & cosine margin ở Epoch 0 (Mục 4.3)")
    parser.add_argument("--diag-weights", type=str, default="yolov8s.pt", help="Trọng số pretrained để chẩn đoán đặc trưng")
    parser.add_argument("--diag-support-dir", type=str, default="runs/processed_data/k5_seed0/images", help="Thư mục ảnh Support cho chẩn đoán")
    args = parser.parse_args()

    if args.diagnose_features:
        from ultralytics import YOLO

        model = YOLO(args.diag_weights).model
        stats = diagnose_support_features(model, Path(args.diag_support_dir), nc=47, imgsz=args.imgsz)
        print(f"=== CHẨN ĐOÁN ĐẶC TRƯNG EPOCH-0 ({args.diag_weights} trên {args.diag_support_dir}) ===")
        for s, st in stats.items():
            print(
                f"P{s + 3}: ||bg_mean||={st['bg_norm']:.2f} | "
                f"RAW(intra={st['raw_intra']:.4f}, inter={st['raw_inter']:.4f}, margin={st['raw_margin']:+.4f}, fg_to_bg={st['raw_fg_to_bg']:.4f}) | "
                f"BG-SUB(intra={st['bg_sub_intra']:.4f}, inter={st['bg_sub_inter']:.4f}, margin={st['bg_sub_margin']:+.4f}, fg_to_bg={st['bg_sub_fg_to_bg']:.4f})"
            )
        return

    if args.sanity_test:
        run_sanity_test(Path(args.config_dir).resolve(), CODE_DIR.parent, args.variants)
        return

    run_prototype_benchmark(
        config_dir=Path(args.config_dir),
        runs_dir=Path(args.runs_dir),
        results_dir=Path(args.results_dir),
        overlap_json=Path(args.overlap_json),
        variants=args.variants,
        k_shots=args.k_shots,
        seeds=args.seeds,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        cache_ram=not args.no_cache,
    )


if __name__ == "__main__":
    main()
