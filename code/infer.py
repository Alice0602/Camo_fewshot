#!/usr/bin/env python3
"""
Script suy luận & Demo độc lập cho các mô hình CAMO-FS (tách riêng Inference khỏi Training).

Hỗ trợ đầy đủ cả 3 nhóm checkpoint do nhánh `tuyen/yolo` quản lý:
  - YOLO Fine-tune chuẩn (YOLOv8n/s, YOLO11n/s)
  - Few-Shot Prototype YOLO (`*_proto_imprint` và `*_bg_cosine_proto` — tự động nạp `proto_modules.py`)
  - RT-DETR-L khóa Backbone (`rtdetr_l_freeze10`, tự động nhận diện qua Ultralytics)

Đầu vào (`--source`) linh hoạt: 1 ảnh đơn lẻ, 1 thư mục ảnh, hoặc 1 tệp video (.mp4/.avi/.mov/.mkv).
Đầu ra: ảnh/video đã vẽ khung bao + nhãn lớp + độ tin cậy, tùy chọn xuất `predictions.json` và báo cáo tốc độ (ms / FPS).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

# Đảm bảo nạp `proto_modules.py` khi mở checkpoint `*_bg_cosine_proto` mà không cần set PYTHONPATH
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def color_for_class(cid: int) -> tuple:
    rng = np.random.default_rng(seed=cid * 97 + 13)
    return tuple(int(c) for c in rng.integers(60, 240, size=3))


def draw_detections(img: np.ndarray, dets: List[Dict]) -> np.ndarray:
    canvas = img.copy()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d["bbox_xyxy"]]
        color = color_for_class(int(d["class_id"]))
        label = f"{d['class_name']} {d['confidence']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty1 = max(0, y1 - th - baseline - 4)
        cv2.rectangle(canvas, (x1, ty1), (x1 + tw + 6, ty1 + th + baseline + 4), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, ty1 + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def extract_dets(res, names: Dict[int, str]) -> List[Dict]:
    dets: List[Dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return dets
    xyxys = res.boxes.xyxy.cpu().tolist()
    confs = res.boxes.conf.cpu().tolist()
    clss = res.boxes.cls.cpu().tolist()
    for box, conf, cid in zip(xyxys, confs, clss):
        c_int = int(cid)
        dets.append(
            {
                "class_id": c_int,
                "class_name": str(names.get(c_int, c_int)),
                "confidence": round(float(conf), 5),
                "bbox_xyxy": [round(float(v), 2) for v in box],
            }
        )
    return dets


def run_inference(
    weights: Path,
    source: Path,
    out_dir: Path,
    conf: float = 0.25,
    imgsz: int = 640,
    device: str = "",
    max_items: int = 0,
    save_json: bool = True,
) -> None:
    import torch
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp trọng số: {weights}")
    if not source.exists():
        raise FileNotFoundError(f"Không tìm thấy đầu vào: {source}")

    run_device = device if device else ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights))
    names = model.names
    out_dir.mkdir(parents=True, exist_ok=True)

    latencies_ms: List[float] = []
    records: List[Dict] = []

    if source.is_file() and source.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Không mở được video: {source}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 15.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_video = out_dir / f"pred_{source.stem}.mp4"
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_items > 0 and frame_idx >= max_items:
                    break
                t0 = time.perf_counter()
                res = model.predict(frame, imgsz=imgsz, conf=conf, device=run_device, verbose=False)[0]
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                dets = extract_dets(res, names)
                writer.write(draw_detections(frame, dets))
                records.append({"frame": frame_idx, "latency_ms": round(dt_ms, 2), "detections": dets})
                frame_idx += 1
        finally:
            cap.release()
            writer.release()
        print(f"[OK] Đã xuất video dự đoán tại: {out_video}")
    else:
        if source.is_file():
            img_files = [source]
        else:
            img_files = sorted([p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
            if max_items > 0:
                img_files = img_files[:max_items]
        if not img_files:
            raise FileNotFoundError(f"Không có ảnh hợp lệ trong: {source}")

        for img_path in img_files:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            t0 = time.perf_counter()
            res = model.predict(img, imgsz=imgsz, conf=conf, device=run_device, verbose=False)[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            dets = extract_dets(res, names)
            vis = draw_detections(img, dets)
            cv2.imwrite(str(out_dir / f"pred_{img_path.name}"), vis)
            records.append(
                {
                    "image": img_path.name,
                    "latency_ms": round(dt_ms, 2),
                    "num_detections": len(dets),
                    "detections": dets,
                }
            )
            summary_str = ", ".join(f"{d['class_name']}({d['confidence']:.2f})" for d in dets[:5]) or "không phát hiện"
            print(f"  [{img_path.name}] {dt_ms:.1f} ms | {len(dets)} box: {summary_str}")

    if save_json:
        json_path = out_dir / "predictions.json"
        json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK] Đã lưu JSON dự đoán tại: {json_path}")

    if latencies_ms:
        mean_ms = float(np.mean(latencies_ms))
        p95_ms = float(np.percentile(latencies_ms, 95))
        fps = 1000.0 / max(mean_ms, 1e-3)
        print(
            f"[TỔNG KẾT] Model={type(model.model).__name__} ({weights.name}) | "
            f"Đã xử lý={len(latencies_ms)} | TB={mean_ms:.2f} ms ({fps:.1f} FPS) | P95={p95_ms:.2f} ms"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Suy luận độc lập (Inference/Demo) cho YOLO, Prototype YOLO và RT-DETR-L")
    parser.add_argument("--weights", type=str, required=True, help="Đường dẫn file weights/last.pt")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn 1 ảnh, thư mục ảnh hoặc video")
    parser.add_argument("--out-dir", type=str, default="results/inference_demo", help="Thư mục lưu ảnh/video & JSON đầu ra")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng độ tin cậy tối thiểu")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh suy luận")
    parser.add_argument("--device", type=str, default="", help="Thiết bị ('0' hoặc 'cpu'; mặc định tự chọn)")
    parser.add_argument("--max-items", type=int, default=0, help="Giới hạn số ảnh/khung hình (0 = toàn bộ)")
    parser.add_argument("--no-json", action="store_true", help="Không ghi tệp predictions.json")
    args = parser.parse_args()

    run_inference(
        weights=Path(args.weights),
        source=Path(args.source),
        out_dir=Path(args.out_dir),
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        max_items=args.max_items,
        save_json=not args.no_json,
    )


if __name__ == "__main__":
    main()
