#!/usr/bin/env python3
"""
Thí nghiệm đối chứng mở khóa toàn bộ mạng (`freeze=0`) cho YOLOv8s và YOLO11s trên CAMO-FS.

Quy chuẩn thực nghiệm nghiêm ngặt (giống 100% step2_screen_models.py):
- Giữ nguyên mọi hằng số: epochs=50, imgsz=640, batch=8, optimizer=AdamW, lr0=0.0005,
  mosaic=0.0, close_mosaic=0, seed=0, deterministic=True, val=False, cache="ram".
- Chỉ thay duy nhất `freeze` (0 thay vì 10/11).
- Chấm duy nhất trên `weights/last.pt` trên `camo_test.yaml` (2.655 ảnh Test gốc).
- Lưu vào thư mục riêng (`*_unfrozen_k*_seed0`), tuyệt đối không ghi đè các mốc cũ.
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from step2_screen_models import (
    ensure_portable_yaml_paths,
    evaluate_last_pt,
    load_overlap_ids,
)

UNFREEZE_CONFIGS: Dict[str, Dict] = {
    "v8s_unfrozen": {
        "weights": "yolov8s.pt",
        "freeze": 0,
        "baseline_variant": "v8s_rich_backbone",
        "baseline_freeze": 10,
        "lr0": 0.0005,
        "mosaic": 0.0,
        "close_mosaic": 0,
        "desc": "YOLOv8s mở khóa toàn bộ mạng (freeze=0)",
    },
    "yolo11s_unfrozen": {
        "weights": "yolo11s.pt",
        "freeze": 0,
        "baseline_variant": "yolo11s_spatial_attn",
        "baseline_freeze": 11,
        "lr0": 0.0005,
        "mosaic": 0.0,
        "close_mosaic": 0,
        "desc": "YOLO11s mở khóa toàn bộ mạng (freeze=0)",
    },
}


def resolve_weight_path(weight_name: str) -> Path:
    direct = Path(weight_name)
    if direct.exists():
        return direct.resolve()
    repo_candidate = REPO_ROOT / weight_name
    if repo_candidate.exists():
        return repo_candidate.resolve()
    raise FileNotFoundError(f"Không tìm thấy trọng số pretrained '{weight_name}' (đã tìm tại {repo_candidate})")


def load_baseline_rows(baseline_csv: Path) -> Dict:
    baselines = {}
    if not baseline_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy file baseline: {baseline_csv}")
    with open(baseline_csv, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["variant"], int(r["k"]), int(r["seed"]))
            baselines[key] = {
                "All_AP": float(r["All_AP"]),
                "All_AP50": float(r["All_AP50"]),
                "All_AP75": float(r["All_AP75"]),
                "Overlap_AP": float(r["Overlap_AP"]),
                "Novel_AP": float(r["Novel_AP"]),
                "Inference_ms": float(r["Inference_ms"]),
            }
    return baselines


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


def write_report(
    report_path: Path,
    rows_by_key: Dict,
    baselines: Dict,
    k_shots: List[int],
    seeds: List[int],
):
    lines = [
        "# Báo Cáo Đối Chứng Mở Khóa Toàn Bộ Mạng (`freeze=0`) — YOLO trên CAMO-FS",
        "",
        "- **Giao thức giữ nguyên 100% với `step2_screen_models.py`:** `epochs=50`, `imgsz=640`, `batch=8`, `optimizer=AdamW`, `lr0=0.0005`, `mosaic=0.0`, `close_mosaic=0`, `deterministic=True`, **`val=False`**, `cache=ram`, chấm duy nhất **`weights/last.pt`** trên `camo_test.yaml` (2.655 ảnh Test gốc, Ultralytics `model.val`).",
        "- **Biến thay đổi duy nhất:** `freeze=0` (mở khóa toàn bộ Backbone + Neck + Head) so với `freeze=10` (`YOLOv8s`) và `freeze=11` (`YOLO11s`).",
        f"- **Phạm vi:** `k ∈ {k_shots}`, `seeds ∈ {seeds}` (`Mean ± Std`, `ddof=0` khớp `step2_screen_models.py`).",
        "",
        "## 1. Bảng Tổng Hợp 3 Seed (`Mean ± Std`, `ddof=0`)",
        "",
        "| Mô hình | k-shot | Freeze=10/11 All AP | Freeze=0 All AP | Δ Mean AP | AP50 (F0) | AP75 (F0) | Overlap AP (F0) | Novel AP (F0) | n |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    def fmt_ms(vals: List[float]) -> str:
        if not vals:
            return "—"
        if len(vals) == 1:
            return f"{vals[0]:.2f}"
        return f"{np.mean(vals):.2f} ± {np.std(vals, ddof=0):.2f}"

    for var_name, cfg in UNFREEZE_CONFIGS.items():
        b_var = cfg["baseline_variant"]
        b_frz = cfg["baseline_freeze"]
        for k in k_shots:
            r_list = [rows_by_key[(var_name, k, s)] for s in seeds if (var_name, k, s) in rows_by_key]
            b_list = [baselines[(b_var, k, s)] for s in seeds if (b_var, k, s) in baselines]
            if not r_list:
                continue
            r_all = [r["All_AP"] for r in r_list]
            b_all = [b["All_AP"] for b in b_list]
            b_str = f"{fmt_ms(b_all)} (F{b_frz})" if b_all else "—"
            delta_str = f"**{np.mean(r_all) - np.mean(b_all):+.2f}**" if b_all else "—"
            lines.append(
                f"| `{var_name}` | {k}-shot | {b_str} | **{fmt_ms(r_all)}** | {delta_str} | "
                f"{fmt_ms([r['All_AP50'] for r in r_list])} | {fmt_ms([r['All_AP75'] for r in r_list])} | "
                f"{fmt_ms([r['Overlap_AP'] for r in r_list])} | {fmt_ms([r['Novel_AP'] for r in r_list])} | {len(r_list)} |"
            )

    lines.extend([
        "",
        "## 2. Chi Tiết Từng Seed (`seed = 0, 1, 2`)",
        "",
        "| Mô hình | k-shot | seed | Freeze=10/11 All AP | Freeze=0 All AP | Δ All AP | AP50 | AP75 | Overlap AP | Novel AP | Train (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for var_name, cfg in UNFREEZE_CONFIGS.items():
        b_var = cfg["baseline_variant"]
        b_frz = cfg["baseline_freeze"]
        for k in k_shots:
            for s in seeds:
                r = rows_by_key.get((var_name, k, s))
                if r is None:
                    continue
                b = baselines.get((b_var, k, s))
                b_ap_str = f"{b['All_AP']:.2f} (F{b_frz})" if b is not None else "—"
                delta_str = f"{r['All_AP'] - b['All_AP']:+.2f}" if b is not None else "—"
                lines.append(
                    f"| `{var_name}` | {k}-shot | {s} | {b_ap_str} | **{r['All_AP']:.2f}** | **{delta_str}** | "
                    f"{r['All_AP50']:.2f} | {r['All_AP75']:.2f} | {r['Overlap_AP']:.2f} | {r['Novel_AP']:.2f} | "
                    f"{r['Train_Wall_Sec']:.1f} |"
                )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ablation(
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

    config_dir = config_dir.resolve()
    runs_dir = runs_dir.resolve()
    results_dir = results_dir.resolve()
    overlap_json = overlap_json.resolve()

    ensure_portable_yaml_paths(config_dir)
    overlap_ids = load_overlap_ids(overlap_json)
    test_yaml = config_dir / "camo_test.yaml"
    if not test_yaml.exists():
        raise FileNotFoundError(f"Chưa có file {test_yaml}")

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "unfreeze_ablation_raw.csv"
    report_path = results_dir / "unfreeze_ablation_report.md"
    baselines = load_baseline_rows(results_dir / "model_stability_raw.csv")

    existing_evals: Dict = {}
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["variant"], int(r["k"]), int(r["seed"]))
                existing_evals[key] = {
                    "variant": r["variant"],
                    "weights": r["weights"],
                    "freeze": int(r["freeze"]),
                    "k": int(r["k"]),
                    "seed": int(r["seed"]),
                    "All_AP": float(r["All_AP"]),
                    "All_AP50": float(r["All_AP50"]),
                    "All_AP75": float(r["All_AP75"]),
                    "Overlap_AP": float(r["Overlap_AP"]),
                    "Overlap_AP50": float(r["Overlap_AP50"]),
                    "Novel_AP": float(r["Novel_AP"]),
                    "Novel_AP50": float(r["Novel_AP50"]),
                    "Inference_ms": float(r["Inference_ms"]),
                    "Train_Wall_Sec": float(r["Train_Wall_Sec"]),
                    "Eval_Wall_Sec": float(r["Eval_Wall_Sec"]),
                }

    fieldnames = [
        "variant",
        "weights",
        "freeze",
        "k",
        "seed",
        "All_AP",
        "All_AP50",
        "All_AP75",
        "Overlap_AP",
        "Overlap_AP50",
        "Novel_AP",
        "Novel_AP50",
        "Inference_ms",
        "Train_Wall_Sec",
        "Eval_Wall_Sec",
    ]

    for var_name in variants:
        if var_name not in UNFREEZE_CONFIGS:
            raise ValueError(f"Cấu hình '{var_name}' không hợp lệ. Chọn từ: {list(UNFREEZE_CONFIGS.keys())}")
        cfg = UNFREEZE_CONFIGS[var_name]
        weight_path = resolve_weight_path(cfg["weights"])

        for k in k_shots:
            for seed in seeds:
                data_yaml = config_dir / f"camo_k{k}_seed{seed}.yaml"
                if not data_yaml.exists():
                    raise FileNotFoundError(f"Chưa có file {data_yaml}")

                run_name = f"{var_name}_k{k}_seed{seed}"
                run_dir = runs_dir / run_name
                last_pt = run_dir / "weights" / "last.pt"

                if not last_pt.exists():
                    print(f"\n[TRAIN] Đang huấn luyện {run_name} ({cfg['desc']})...", flush=True)
                    t0 = time.perf_counter()
                    model = YOLO(str(weight_path))
                    model.train(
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
                    train_sec = time.perf_counter() - t0
                    print(f"[TRAIN DONE] {run_name} hoàn tất sau {train_sec:.1f}s", flush=True)
                else:
                    train_sec = read_train_wall_sec(run_dir)
                    print(f"[SKIP TRAIN] Đã tồn tại {last_pt} (train_sec≈{train_sec:.1f}s)", flush=True)

                key = (var_name, k, seed)
                if key in existing_evals and last_pt.exists():
                    row = existing_evals[key]
                    print(f"[CACHED EVAL] Đã có kết quả của {run_name}", flush=True)
                else:
                    print(f"[EVAL] Chấm điểm duy nhất last.pt của {run_name} trên {test_yaml.name}...", flush=True)
                    res = evaluate_last_pt(last_pt, test_yaml, overlap_ids, imgsz=imgsz, batch=16)
                    row = {
                        "variant": var_name,
                        "weights": cfg["weights"],
                        "freeze": cfg["freeze"],
                        "k": k,
                        "seed": seed,
                        **res,
                        "Train_Wall_Sec": train_sec,
                    }
                    existing_evals[key] = row

                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for r in sorted(existing_evals.values(), key=lambda x: (x["variant"], x["k"], x["seed"])):
                        writer.writerow({k_col: r[k_col] for k_col in fieldnames})

                write_report(report_path, existing_evals, baselines, k_shots, seeds)

                b = baselines.get((cfg["baseline_variant"], k, seed))
                delta_txt = f" (Δ {row['All_AP'] - b['All_AP']:+.2f} vs {b['All_AP']:.2f})" if b else ""
                print(
                    f"  -> All AP: {row['All_AP']:.2f}{delta_txt} | AP50: {row['All_AP50']:.2f} | "
                    f"AP75: {row['All_AP75']:.2f} | Overlap: {row['Overlap_AP']:.2f} | "
                    f"Novel: {row['Novel_AP']:.2f} | Train: {row['Train_Wall_Sec']:.1f}s",
                    flush=True,
                )

    write_report(report_path, existing_evals, baselines, k_shots, seeds)
    print(f"\n[HOÀN TẤT] CSV thô: {csv_path}")
    print(f"[HOÀN TẤT] Báo cáo: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Đối chứng mở khóa toàn bộ mạng (freeze=0) cho YOLOv8s & YOLO11s")
    parser.add_argument("--config-dir", type=str, default="runs/configs")
    parser.add_argument("--runs-dir", type=str, default="runs/models")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--overlap-json", type=str, default="results/class_overlap.json")
    parser.add_argument("--variants", type=str, nargs="+", default=["v8s_unfrozen", "yolo11s_unfrozen"])
    parser.add_argument("--k-shots", type=int, nargs="+", default=[1, 2, 3, 5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    run_ablation(
        Path(args.config_dir),
        Path(args.runs_dir),
        Path(args.results_dir),
        Path(args.overlap_json),
        args.variants,
        args.k_shots,
        seeds=args.seeds,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        cache_ram=not args.no_cache,
    )


if __name__ == "__main__":
    main()
