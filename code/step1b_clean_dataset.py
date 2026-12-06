#!/usr/bin/env python3
"""
Bước 1B: Tạo phiên bản tập Test sạch song song (`test_clean`) & COCO JSON đã đánh lại annotation_id.

Giữ nguyên 100% tập Support (`k1..k5`, `197` ảnh / `235` boxes) và tập `test/` gốc (`2.655` ảnh / `3.108` boxes)
để bảo toàn khả năng đối chiếu 1-1 với bài báo FS-CDIS và các mốc benchmark đã khóa của nhóm.

Đồng thời tạo bổ sung:
1. `processed_data/test_clean/` (`2.642` ảnh / `3.093` boxes) + `configs/camo_test_clean.yaml`:
   - Loại 2 ảnh Test rò rỉ trùng 100% với tập Support (`camouflage_00001801.jpg`, `camouflage_00000985.jpg`).
   - Loại 11 ảnh bản sao độ phân giải thấp / trùng lặp nội bộ trong Test (bao gồm `camouflage_00001006.jpg`
     bị gán nhầm nhãn `Worm` trùng với `camouflage_00001425.jpg` lớp `Lizard`).
   - Loại 2 box vẽ đè lặp lên cùng 1 cá thể (`camouflage_00001256.jpg` [Horse, IoU 0.944] và
     `camouflage_00001277.jpg` [Pig, IoU 0.980]).
2. `processed_data/coco_annotations/`:
   - `camo5_test_split1_reindexed.json` (`2.655` ảnh / `3.108` annotations, đánh lại `id = 1..3108` sửa lỗi
     `1.136` annotation_id trùng trong file gốc CAMO-FS cho pycocotools / Detectron2 / RT-DETR).
   - `camo5_test_clean_split1.json` (`2.642` ảnh / `3.093` annotations, đánh lại `id = 1..3093`).
   - `camo5_support_5shot_merged.json` (`197` ảnh / `235` annotations, `id = 1..235`).
3. `results/test_clean_manifest.json`: Bản kê khai minh bạch mọi ảnh/box đã lọc.
"""

import argparse
import copy
import csv
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


# Danh sách có kiểm chứng trực quan 100% từ kiểm toán bản phát hành CAMO-FS v4 split1
DROPPED_TEST_IMAGES: List[Dict[str, str]] = [
    {
        "stem": "camouflage_00001801",
        "kept_reference": "Support/camouflage_00001795.jpg",
        "category": "cross_split_leak",
        "reason": "Near-identical resized copy of Support image 1795 (Crab, 625x417 vs 639x426, L1=0.10/255)",
    },
    {
        "stem": "camouflage_00000985",
        "kept_reference": "Support/camouflage_00002606.jpg",
        "category": "cross_split_leak",
        "reason": "Near-identical resized copy of Support image 2606 (Spider, 880x587 vs 775x517, L1=0.14/255)",
    },
    {
        "stem": "camouflage_00001754",
        "kept_reference": "Test/camouflage_00000118.jpg",
        "category": "test_internal_duplicate",
        "reason": "Lower-resolution duplicate of 0118 (Fish, 259x194 vs 1200x900)",
    },
    {
        "stem": "camouflage_00000199",
        "kept_reference": "Test/camouflage_00002589.jpg",
        "category": "test_internal_duplicate",
        "reason": "Lower-resolution duplicate of 2589 (Frog, 640x480 vs 880x660)",
    },
    {
        "stem": "camouflage_00001165",
        "kept_reference": "Test/camouflage_00000382.jpg",
        "category": "test_internal_duplicate",
        "reason": "Lower-resolution duplicate of 0382 (Cat, 259x194 vs 640x480)",
    },
    {
        "stem": "camouflage_00001164",
        "kept_reference": "Test/camouflage_00000402.jpg",
        "category": "test_internal_duplicate",
        "reason": "Lower-resolution duplicate of 0402 (Cat, 960x640 vs 1200x800)",
    },
    {
        "stem": "camouflage_00000427",
        "kept_reference": "Test/camouflage_00001018.jpg",
        "category": "test_internal_duplicate",
        "reason": "Lower-resolution duplicate of 1018 (Lion, 620x465 vs 736x552)",
    },
    {
        "stem": "camouflage_00002102",
        "kept_reference": "Test/camouflage_00000542.jpg",
        "category": "test_internal_duplicate",
        "reason": "Lower-resolution duplicate of 0542 (Insect, 226x340 vs 418x627)",
    },
    {
        "stem": "camouflage_00002512",
        "kept_reference": "Test/camouflage_00000642.jpg",
        "category": "test_internal_duplicate",
        "reason": "Near-identical duplicate of 0642 (Bird, 880x364, RGB64 L1=0.55/255)",
    },
    {
        "stem": "camouflage_00000688",
        "kept_reference": "Test/camouflage_00000643.jpg",
        "category": "test_internal_duplicate",
        "reason": "Near-identical duplicate of 0643 (Bird, 880x707, RGB64 L1=0.83/255)",
    },
    {
        "stem": "camouflage_00001006",
        "kept_reference": "Test/camouflage_00001425.jpg",
        "category": "test_duplicate_mislabel",
        "reason": "Lower-resolution copy of 1425 (275x183 vs 880x587) mislabeled as Worm instead of Lizard (leaf-tailed gecko)",
    },
    {
        "stem": "camouflage_00001522",
        "kept_reference": "Test/camouflage_00001521.jpg",
        "category": "test_byte_identical_duplicate",
        "reason": "Byte-identical SHA-256 copy of 1521 (Seahorse, 1466x988)",
    },
    {
        "stem": "camouflage_00002627",
        "kept_reference": "Test/camouflage_00002626.jpg",
        "category": "test_byte_identical_duplicate",
        "reason": "Byte-identical SHA-256 copy of 2626 (Spider, 920x646)",
    },
]

# Các box bị vẽ đè lặp lên cùng 1 cá thể trong tập Test (chỉ số 0-based trong thứ tự gốc của ảnh)
DROPPED_DUPLICATE_BOXES: Dict[str, Dict] = {
    "camouflage_00001256": {
        "drop_index": 2,
        "class_id": 26,
        "class_name": "Horse",
        "iou_with_kept_box0": 0.944,
        "reason": "Redundant overlapping box [104.5, 64.5, 78.0, 61.0] duplicating box 0 [103.5, 63.5, 80.0, 63.0] on the same animal",
    },
    "camouflage_00001277": {
        "drop_index": 2,
        "class_id": 32,
        "class_name": "Pig",
        "iou_with_kept_box0": 0.980,
        "reason": "Redundant overlapping box [6.5, 70.5, 243.0, 169.0] (corrupt area=56526 > bbox area) duplicating box 0 [7.5, 71.5, 241.0, 167.0]",
    },
}


def build_test_clean_yolo(
    processed_dir: Path,
    config_dir: Path,
) -> Dict:
    src_img_dir = processed_dir / "test" / "images"
    src_lbl_dir = processed_dir / "test" / "labels"
    dst_img_dir = processed_dir / "test_clean" / "images"
    dst_lbl_dir = processed_dir / "test_clean" / "labels"

    if (processed_dir / "test_clean").exists():
        shutil.rmtree(processed_dir / "test_clean")
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    drop_stems = {item["stem"] for item in DROPPED_TEST_IMAGES}
    src_imgs = sorted([p for p in src_img_dir.iterdir() if p.is_file()])
    assert len(src_imgs) == 2655, f"Expected 2655 source test images, got {len(src_imgs)}"

    kept_imgs = 0
    kept_boxes = 0
    dropped_boxes_dup = 0
    cls_counts = Counter()

    for img_p in src_imgs:
        stem = img_p.stem
        if stem in drop_stems:
            continue
        lbl_p = src_lbl_dir / f"{stem}.txt"
        lines = [l.strip() for l in lbl_p.read_text(encoding="utf-8").splitlines() if l.strip()]

        if stem in DROPPED_DUPLICATE_BOXES:
            drop_idx = DROPPED_DUPLICATE_BOXES[stem]["drop_index"]
            assert 0 <= drop_idx < len(lines), f"Invalid drop_index {drop_idx} for {stem}"
            lines = [l for i, l in enumerate(lines) if i != drop_idx]
            dropped_boxes_dup += 1

        shutil.copy2(img_p, dst_img_dir / img_p.name)
        (dst_lbl_dir / lbl_p.name).write_text("\n".join(lines) + "\n", encoding="utf-8")

        kept_imgs += 1
        kept_boxes += len(lines)
        for l in lines:
            cls_counts[int(l.split()[0])] += 1

    assert kept_imgs == 2642, f"Expected 2642 clean test images, got {kept_imgs}"
    assert kept_boxes == 3093, f"Expected 3093 clean test boxes, got {kept_boxes}"
    assert len(cls_counts) == 47, f"Expected all 47 classes in test_clean, got {len(cls_counts)}"
    assert dropped_boxes_dup == len(DROPPED_DUPLICATE_BOXES)

    # Tạo file cấu hình camo_test_clean.yaml giữ nguyên mapping 47 lớp từ camo_test.yaml
    src_yaml_path = config_dir / "camo_test.yaml"
    yaml_lines = src_yaml_path.read_text(encoding="utf-8").splitlines()
    clean_yaml_lines = []
    for ln in yaml_lines:
        if ln.startswith(("train:", "val:", "test:")):
            key = ln.split(":", 1)[0]
            clean_yaml_lines.append(f"{key}: test_clean/images")
        else:
            clean_yaml_lines.append(ln)
    clean_yaml_path = config_dir / "camo_test_clean.yaml"
    clean_yaml_path.write_text("\n".join(clean_yaml_lines) + "\n", encoding="utf-8")

    print(
        f"[OK] Đã tạo {processed_dir / 'test_clean'}: "
        f"{kept_imgs} ảnh, {kept_boxes} boxes, {len(cls_counts)}/47 lớp -> {clean_yaml_path}"
    )
    return {
        "official_test_images": 2655,
        "official_test_boxes": 3108,
        "clean_test_images": kept_imgs,
        "clean_test_boxes": kept_boxes,
        "clean_test_classes": len(cls_counts),
        "dropped_images_count": len(DROPPED_TEST_IMAGES),
        "dropped_duplicate_boxes_count": dropped_boxes_dup,
    }


def build_reindexed_coco_jsons(
    raw_test_json: Path,
    merged_support_json: Optional[Path],
    out_coco_dir: Path,
) -> Dict:
    out_coco_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(raw_test_json.read_text(encoding="utf-8"))

    # 1. Official test JSON with unique sequential annotation IDs (1..3108)
    reindexed = copy.deepcopy(raw)
    orig_ann_ids = [a["id"] for a in reindexed["annotations"]]
    orig_unique_ann_ids = len(set(orig_ann_ids))
    for new_id, ann in enumerate(reindexed["annotations"], start=1):
        ann["orig_id"] = ann["id"]
        ann["id"] = new_id
    reindexed_path = out_coco_dir / "camo5_test_split1_reindexed.json"
    reindexed_path.write_text(json.dumps(reindexed, ensure_ascii=False), encoding="utf-8")

    # 2. Clean test JSON (2,642 images, 3,093 boxes, unique annotation IDs 1..3093)
    drop_stems = {item["stem"] for item in DROPPED_TEST_IMAGES}
    img_id_to_stem = {im["id"]: Path(im["file_name"]).stem for im in raw["images"]}
    drop_img_ids = {iid for iid, stem in img_id_to_stem.items() if stem in drop_stems}

    clean_images = [copy.deepcopy(im) for im in raw["images"] if im["id"] not in drop_img_ids]
    per_img_counter: Dict[int, int] = Counter()
    clean_anns = []
    for ann in raw["annotations"]:
        iid = ann["image_id"]
        if iid in drop_img_ids:
            continue
        stem = img_id_to_stem[iid]
        local_idx = per_img_counter[iid]
        per_img_counter[iid] += 1
        if stem in DROPPED_DUPLICATE_BOXES and local_idx == DROPPED_DUPLICATE_BOXES[stem]["drop_index"]:
            continue
        a_copy = copy.deepcopy(ann)
        a_copy["orig_id"] = a_copy["id"]
        a_copy["id"] = len(clean_anns) + 1
        clean_anns.append(a_copy)

    assert len(clean_images) == 2642, f"Expected 2642 COCO clean images, got {len(clean_images)}"
    assert len(clean_anns) == 3093, f"Expected 3093 COCO clean anns, got {len(clean_anns)}"
    assert len({a["id"] for a in clean_anns}) == 3093
    assert len({im["id"] for im in clean_images}) == 2642

    clean_coco = {
        "images": clean_images,
        "annotations": clean_anns,
        "categories": copy.deepcopy(raw["categories"]),
    }
    clean_path = out_coco_dir / "camo5_test_clean_split1.json"
    clean_path.write_text(json.dumps(clean_coco, ensure_ascii=False), encoding="utf-8")

    # 3. Copy merged support JSON (already unique 1..235) if provided
    sup_info = None
    if merged_support_json is not None and merged_support_json.exists():
        sup_dst = out_coco_dir / "camo5_support_5shot_merged.json"
        shutil.copy2(merged_support_json, sup_dst)
        sd = json.loads(sup_dst.read_text(encoding="utf-8"))
        assert len(sd["images"]) == 197 and len(sd["annotations"]) == 235
        assert len({a["id"] for a in sd["annotations"]}) == 235
        sup_info = {
            "file": sup_dst.name,
            "images": len(sd["images"]),
            "annotations": len(sd["annotations"]),
            "unique_annotation_ids": len({a["id"] for a in sd["annotations"]}),
        }

    print(
        f"[OK] Đã tạo COCO JSON re-indexed:\n"
        f"     - {reindexed_path.name}: {len(reindexed['images'])} imgs, {len(reindexed['annotations'])} anns "
        f"(sửa từ {orig_unique_ann_ids} unique IDs gốc -> {len(reindexed['annotations'])} unique IDs)\n"
        f"     - {clean_path.name}: {len(clean_images)} imgs, {len(clean_anns)} anns (1..{len(clean_anns)})"
    )
    return {
        "official_reindexed": {
            "file": reindexed_path.name,
            "images": len(reindexed["images"]),
            "annotations": len(reindexed["annotations"]),
            "raw_unique_annotation_ids_before_fix": orig_unique_ann_ids,
            "unique_annotation_ids_after_fix": len({a["id"] for a in reindexed["annotations"]}),
        },
        "clean_reindexed": {
            "file": clean_path.name,
            "images": len(clean_images),
            "annotations": len(clean_anns),
            "unique_annotation_ids": len({a["id"] for a in clean_anns}),
        },
        "support_merged": sup_info,
    }


def evaluate_models_on_test_clean(
    runs_dir: Path,
    config_dir: Path,
    results_dir: Path,
    overlap_json: Path,
    imgsz: int = 640,
    batch: int = 16,
):
    """Chấm lại toàn bộ 8 checkpoint k5_seed0 trên camo_test_clean.yaml để đối chiếu song song với Official Test."""
    import proto_modules  # noqa: F401 - cần đăng ký BGPrototypeCosineHead cho checkpoint Cosine
    from step2b_prototype_yolo import evaluate_proto_last_pt, load_class_groups

    exact_ids, sem_ids, strict_novel_ids = load_class_groups(overlap_json)
    clean_yaml = config_dir / "camo_test_clean.yaml"

    # Đọc điểm Official Test đã đo sẵn từ CSV
    official_lookup: Dict[str, Dict[str, float]] = {}
    for csv_name in ["model_stability_raw.csv", "prototype_experiment_raw.csv"]:
        cp = results_dir / csv_name
        if not cp.exists():
            continue
        with open(cp, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["k"]) == 5 and int(r["seed"]) == 0:
                    official_lookup[r["variant"]] = {
                        "Official_All_AP": float(r["All_AP"]),
                        "Official_AP50": float(r["All_AP50"]),
                        "Official_NonExact39": float(r["Novel_AP"]),
                        "Official_Overlap8": float(r["Overlap_AP"]),
                    }

    variants = [
        "v8s_rich_backbone",
        "v8n_nomosaic_stable",
        "yolo11s_spatial_attn",
        "yolo11n_spatial_attn",
        "v8s_proto_imprint",
        "v8s_bg_cosine_proto",
        "yolo11s_proto_imprint",
        "yolo11s_bg_cosine_proto",
    ]

    rows = []
    for var in variants:
        last_pt = runs_dir / f"{var}_k5_seed0" / "weights" / "last.pt"
        if not last_pt.exists():
            print(f"[SKIP] Không tìm thấy {last_pt}")
            continue
        print(f"[EVAL test_clean] {var}_k5_seed0 ...", flush=True)
        res = evaluate_proto_last_pt(
            last_pt, clean_yaml, exact_ids, sem_ids, strict_novel_ids, imgsz=imgsz, batch=batch
        )
        off = official_lookup.get(var, {})
        off_ap = off.get("Official_All_AP", 0.0)
        row = {
            "variant": var,
            "k": 5,
            "seed": 0,
            "Official_All_AP": off_ap,
            "Clean_All_AP": res["All_AP"],
            "Delta_All_AP": res["All_AP"] - off_ap,
            "Clean_AP50": res["All_AP50"],
            "Clean_AP75": res["All_AP75"],
            "Official_NonExact39": off.get("Official_NonExact39", 0.0),
            "Clean_NonExact39": res["Novel_AP"],
            "Clean_StrictNovel32": res["StrictNovel32_AP"],
            "Official_Overlap8": off.get("Official_Overlap8", 0.0),
            "Clean_Overlap8": res["Overlap_AP"],
            "Inference_ms": res["Inference_ms"],
        }
        rows.append(row)
        print(
            f"  -> Official AP: {row['Official_All_AP']:.2f} | Clean AP: {row['Clean_All_AP']:.2f} "
            f"(Δ={row['Delta_All_AP']:+.2f}) | Clean Non-Exact39: {row['Clean_NonExact39']:.2f} | "
            f"StrictNovel32: {row['Clean_StrictNovel32']:.2f}",
            flush=True,
        )

    csv_out = results_dir / "test_clean_comparison.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Đối Chiếu Điểm AP PyTorch: `Official Test` (2.655 ảnh) vs `Test Clean` (2.642 ảnh)",
        "",
        "- **Official Test (`camo_test.yaml`):** 2.655 ảnh, 3.108 boxes (nguyên trạng CAMO-FS v4 `split1`).",
        "- **Test Clean (`camo_test_clean.yaml`):** 2.642 ảnh, 3.093 boxes (loại 2 ảnh trùng Support, 11 ảnh bản sao trong Test gồm 1 ảnh gán nhầm nhãn `Worm`/`Lizard`, và 2 box vẽ lặp cùng 1 cá thể). **Không huấn luyện lại** — chấm lại duy nhất `weights/last.pt` (`k5_seed0`).",
        "",
        "| Biến thể (`k5_seed0`) | Official All AP | Clean All AP | Δ AP | Clean AP50 | Clean AP75 | Clean Non-Exact (39) | Clean StrictNovel (32) | Clean Overlap (8) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['variant']}` | {r['Official_All_AP']:.2f} | **{r['Clean_All_AP']:.2f}** | "
            f"{r['Delta_All_AP']:+.2f} | {r['Clean_AP50']:.2f} | {r['Clean_AP75']:.2f} | "
            f"{r['Clean_NonExact39']:.2f} | {r['Clean_StrictNovel32']:.2f} | {r['Clean_Overlap8']:.2f} |"
        )
    md_out = results_dir / "test_clean_comparison.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[HOÀN TẤT] Đã lưu bảng đối chiếu tại: {md_out} và {csv_out}")


def main():
    parser = argparse.ArgumentParser(description="Bước 1B: Tạo tập test_clean song song & COCO JSON đã re-index ann_id")
    parser.add_argument("--processed-dir", type=str, default="runs/processed_data")
    parser.add_argument("--config-dir", type=str, default="runs/configs")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--runs-dir", type=str, default="runs/models")
    parser.add_argument("--raw-test-json", type=str, default="", help="Đường dẫn tới camo5_test_split1.json gốc (nếu cần xuất COCO JSON)")
    parser.add_argument("--merged-support-json", type=str, default="results/camo5_support_5shot_merged.json")
    parser.add_argument("--overlap-json", type=str, default="results/class_overlap.json")
    parser.add_argument("--eval-clean", action="store_true", help="Chấm lại 8 checkpoint k5_seed0 trên camo_test_clean.yaml")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir).resolve()
    config_dir = Path(args.config_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    yolo_summary = build_test_clean_yolo(processed_dir, config_dir)

    coco_summary = None
    if args.raw_test_json:
        raw_jp = Path(args.raw_test_json).resolve()
        sup_jp = Path(args.merged_support_json).resolve() if args.merged_support_json else None
        coco_summary = build_reindexed_coco_jsons(raw_jp, sup_jp, processed_dir / "coco_annotations")

    manifest = {
        "schema_version": "1.0",
        "policy": "Parallel clean split (keeps official test 2655/3108 untouched; adds test_clean 2642/3093 and reindexed COCO JSONs)",
        "yolo_summary": yolo_summary,
        "coco_annotations_summary": coco_summary,
        "dropped_test_images": DROPPED_TEST_IMAGES,
        "dropped_duplicate_boxes": DROPPED_DUPLICATE_BOXES,
    }
    manifest_path = results_dir / "test_clean_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Đã lưu manifest tại: {manifest_path}")

    if args.eval_clean:
        evaluate_models_on_test_clean(
            runs_dir=Path(args.runs_dir).resolve(),
            config_dir=config_dir,
            results_dir=results_dir,
            overlap_json=Path(args.overlap_json).resolve(),
        )


if __name__ == "__main__":
    main()
