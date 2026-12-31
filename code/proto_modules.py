#!/usr/bin/env python3
"""
Các mô-đun Few-Shot dựa trên Prototype cho YOLOv8 trên tập CAMO-FS:
1. extract_support_fg_bg_prototypes():
   Trích xuất đặc trưng 128 chiều ngay trước tầng Conv 1x1 cuối của Detect.cv3
   tại 3 mức tỉ lệ (P3/8, P4/16, P5/32) hoàn toàn từ tập Support k-shot (không chạm Test).
   Sử dụng RoIAlign 3x3 có trọng số trung tâm (Gaussian/binomial) và trừ vector nền (BG Prototype)
   để tách sinh vật ngụy trang khỏi nền:
       p_{s, c} = Norm( mean_{i in S_c} Norm(f_{s, i}^fg - mu_s^bg) )
2. BGPrototypeCosineHead (Cosine Prototype Classifier — hướng TFA thích nghi cho ngụy trang):
   Thay tầng Conv2d(128, nc, 1) cuối cùng của Detect.cv3 bằng phép so khớp góc Cosine sau trừ nền:
       logit_{s, c}(x, y) = tau_s * <Norm(f_s(x, y) - mu_s^bg), Norm(w_{s, c})> + b_{s, c}
   Tất cả phép toán đều là ATen chuẩn (Sub, L2Norm, Conv2d, Mul, Add), tương thích ONNX/NCNN.
3. apply_proto_imprint_to_detect() & apply_bg_cosine_proto_to_detect():
   Hai cơ chế gắn prototype vào YOLOv8 Detect Head trước khi huấn luyện.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align


# Kernel 3x3 dạng nhị thức/Gaussian (tổng = 1.0) nhằm ưu tiên phần thân trung tâm
# của sinh vật ngụy trang và giảm nhiễu nền ở 4 góc bounding box.
CENTER_WEIGHT_3X3 = torch.tensor(
    [
        [1.0, 2.0, 1.0],
        [2.0, 4.0, 2.0],
        [1.0, 2.0, 1.0],
    ],
    dtype=torch.float32,
) / 16.0


class BGPrototypeCosineHead(nn.Module):
    """Đầu phân loại Cosine Prototype có trừ vector nền (Background-Centered Cosine Classifier).

    Đầu vào: feature map x có dạng (B, C, H, W) ngay trước lớp phân loại cuối của Detect.cv3.
    Đầu ra: logits có dạng (B, nc, H, W) tương thích trực tiếp với Detect.forward_head và BCE/TAL loss.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        init_scale: float = 12.0,
        learnable_bg: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = num_classes  # Giữ thuộc tính out_channels để tương thích kiểm tra của Ultralytics
        self.num_classes = num_classes
        self.eps = eps

        self.weight = nn.Parameter(torch.empty(num_classes, in_channels, 1, 1))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        self.bias = nn.Parameter(torch.zeros(num_classes))
        # Tên 'logit_scale' được Ultralytics build_optimizer tự đưa vào nhóm weight_decay=0.0
        self.logit_scale = nn.Parameter(torch.tensor(float(init_scale), dtype=torch.float32))

        bg_init = torch.zeros(1, in_channels, 1, 1, dtype=torch.float32)
        if learnable_bg:
            self.bg_proto = nn.Parameter(bg_init)
        else:
            self.register_buffer("bg_proto", bg_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x - self.bg_proto.to(dtype=x.dtype, device=x.device)
        x_norm = F.normalize(x_centered, p=2, dim=1, eps=self.eps)
        w_norm = F.normalize(self.weight.to(dtype=x.dtype), p=2, dim=1, eps=self.eps)
        cos_sim = F.conv2d(x_norm, w_norm, bias=None, stride=1, padding=0)
        scale = self.logit_scale.to(dtype=x.dtype).clamp(min=1.0, max=50.0)
        return cos_sim * scale + self.bias.to(dtype=x.dtype).view(1, -1, 1, 1)


def letterbox_image(img_bgr: np.ndarray, imgsz: int = 640) -> Tuple[np.ndarray, float, int, int]:
    """Resize giữ tỉ lệ kèm đệm xám 114 giống chuẩn tiền xử lý Ultralytics."""
    h, w = img_bgr.shape[:2]
    r = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    if (w, h) != (nw, nh):
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_bgr
    pad_w = (imgsz - nw) / 2.0
    pad_h = (imgsz - nh) / 2.0
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    out = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return out, r, left, top


def find_coco_matched_class_ids(
    src_names: Optional[Dict[int, str]],
    tgt_names: Optional[Dict[int, str]],
) -> Set[int]:
    """Trả về tập chỉ số lớp (0..nc-1) trùng tên trực tiếp với lớp tiền huấn luyện COCO (cls_remap)."""
    if not (isinstance(src_names, dict) and isinstance(tgt_names, dict)):
        return set()
    src_set = {str(v).strip().lower() for v in src_names.values()}
    matched = set()
    for cid, name in tgt_names.items():
        if str(name).strip().lower() in src_set:
            matched.add(int(cid))
    return matched


@torch.no_grad()
def extract_support_fg_bg_prototypes(
    model: nn.Module,
    support_images_dir: Path,
    nc: int = 47,
    imgsz: int = 640,
    device: Optional[torch.device] = None,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Trích xuất FG-BG Support Prototypes tại 3 mức đầu ra của Detect.cv3 (trước Conv 1x1 cuối).

    Hoàn toàn chỉ đọc tập ảnh/nhãn trong `support_images_dir` (tuyệt đối không chạm tập Test).
    Trả về dict theo scale s in {0, 1, 2}:
      - 'prototypes': Tensor (nc, C) đã chuẩn hóa L2 (đơn vị)
      - 'bg_mean':    Tensor (C,) vector trung bình vùng nền (ngoài mọi box và ngoài vùng đệm 114)
      - 'counts':     Tensor (nc,) số instance Support thu được cho từng lớp
    """
    orig_device = next(model.parameters()).device
    orig_training = model.training
    run_device = device if device is not None else (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )

    model.to(run_device)
    model.eval()

    det = model.model[-1]
    nl = det.nl
    strides = [float(s) for s in det.stride.tolist()]
    in_ch = det.cv3[0][-1].in_channels

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for s in range(nl):
        def _make_hook(scale_idx: int):
            def _hook(_mod, inp, _out):
                captured[scale_idx] = inp[0].detach().float()
            return _hook
        hooks.append(det.cv3[s][-1].register_forward_hook(_make_hook(s)))

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_dir = Path(support_images_dir)
    lbl_dir = img_dir.parent / "labels"
    img_files = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in img_exts])

    w_kernel = CENTER_WEIGHT_3X3.to(run_device).view(1, 1, 3, 3)

    cls_raw_feats: Dict[int, Dict[int, List[torch.Tensor]]] = {
        s: {c: [] for c in range(nc)} for s in range(nl)
    }
    bg_sum = {s: torch.zeros(in_ch, dtype=torch.float64, device=run_device) for s in range(nl)}
    bg_cnt = {s: 0 for s in range(nl)}

    try:
        for img_p in img_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h0, w0 = img.shape[:2]
            lb, r, pad_l, pad_t = letterbox_image(img, imgsz=imgsz)

            # Xác định vùng ảnh thật (bỏ biên letterbox và bỏ vùng tô xám 114 khi tính trung bình nền)
            is_gray_114 = (
                (lb[:, :, 0] == 114) & (lb[:, :, 1] == 114) & (lb[:, :, 2] == 114)
            )
            valid_img_mask = ~is_gray_114

            x = (
                torch.from_numpy(lb[:, :, ::-1].copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(run_device)
            )

            boxes_px: List[List[float]] = []
            cids: List[int] = []
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                if not (0 <= cid < nc):
                    continue
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
                x1 = max(0.0, (xc - bw / 2.0) * w0 * r + pad_l)
                y1 = max(0.0, (yc - bh / 2.0) * h0 * r + pad_t)
                x2 = min(float(imgsz), (xc + bw / 2.0) * w0 * r + pad_l)
                y2 = min(float(imgsz), (yc + bh / 2.0) * h0 * r + pad_t)
                if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                    continue
                boxes_px.append([0.0, x1, y1, x2, y2])
                cids.append(cid)

            if not boxes_px:
                continue

            captured.clear()
            _ = model(x)
            rois = torch.tensor(boxes_px, dtype=torch.float32, device=run_device)

            for s in range(nl):
                fmap = captured[s]  # (1, C, fh, fw)
                stride = strides[s]
                _, _, fh, fw = fmap.shape

                # Trích RoIAlign 3x3 có trọng số trung tâm (ưu tiên thân sinh vật ngụy trang)
                pooled = roi_align(
                    fmap, rois, output_size=(3, 3), spatial_scale=1.0 / stride, aligned=True
                )  # (N, C, 3, 3)
                vecs = (pooled * w_kernel).sum(dim=(2, 3))  # (N, C)
                for idx_b, cid in enumerate(cids):
                    cls_raw_feats[s][cid].append(vecs[idx_b].detach())

                # Thu thập pixel nền hợp lệ (không nằm trong GT box và không phải vùng tô xám 114)
                valid_grid = cv2.resize(
                    valid_img_mask.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_AREA
                ) > 0
                bg_mask = torch.from_numpy(valid_grid).to(run_device)
                for _, x1, y1, x2, y2 in boxes_px:
                    gx1 = max(0, int(math.floor(x1 / stride)))
                    gy1 = max(0, int(math.floor(y1 / stride)))
                    gx2 = min(fw, int(math.ceil(x2 / stride)))
                    gy2 = min(fh, int(math.ceil(y2 / stride)))
                    bg_mask[gy1:gy2, gx1:gx2] = False
                if bg_mask.any():
                    bg_pix = fmap[0, :, bg_mask].double()  # (C, M)
                    bg_sum[s] += bg_pix.sum(dim=1)
                    bg_cnt[s] += int(bg_mask.sum().item())
    finally:
        for h in hooks:
            h.remove()
        model.to(orig_device)
        if orig_training:
            model.train()

    out_stats: Dict[int, Dict[str, torch.Tensor]] = {}
    for s in range(nl):
        bg_mean = (bg_sum[s] / max(bg_cnt[s], 1)).float().cpu()  # (C,)
        protos = torch.zeros((nc, in_ch), dtype=torch.float32)
        counts = torch.zeros((nc,), dtype=torch.long)
        for c in range(nc):
            f_list = cls_raw_feats[s][c]
            counts[c] = len(f_list)
            if f_list:
                stack = torch.stack([v.cpu() for v in f_list], dim=0)  # (k, C)
                centered = stack - bg_mean.unsqueeze(0)
                unit_inst = F.normalize(centered, p=2, dim=1, eps=1e-6)
                proto_c = F.normalize(unit_inst.mean(dim=0), p=2, dim=0, eps=1e-6)
                protos[c] = proto_c
        out_stats[s] = {
            "prototypes": protos,
            "bg_mean": bg_mean,
            "counts": counts,
        }
    return out_stats


def apply_proto_imprint_to_detect(
    model: nn.Module,
    proto_stats: Dict[int, Dict[str, torch.Tensor]],
    coco_matched_ids: Set[int],
    imprint_all_classes: bool = False,
    norm_ratio: float = 0.25,
) -> None:
    """
    Gán (imprint) trực tiếp Support FG-BG Prototypes vào tầng Conv2d(128, nc, 1) của Detect.cv3.

    - Giữ nguyên kiến trúc thuần CNN của YOLOv8 (0 tham số thêm, 0 ms phụ trội).
    - Trực giao hóa mỗi vector prototype lớp theo phương trung bình nền (bg_mean) để
      <w_c, bg_mean> = 0, tránh kích hoạt dương tính giả trên 8.400 ô lưới nền ở epoch đầu,
      đồng thời co chuẩn theo `norm_ratio * alpha_coco` để biên độ logit khởi đầu khớp BCE/TAL.
    """
    det = model.model[-1]
    nc = det.nc
    strides = [float(s) for s in det.stride.tolist()]

    for s in range(det.nl):
        conv: nn.Conv2d = det.cv3[s][-1]
        device = conv.weight.device
        dtype = conv.weight.dtype

        protos = proto_stats[s]["prototypes"].to(device=device, dtype=torch.float32)  # (nc, C)
        bg_mean = proto_stats[s]["bg_mean"].to(device=device, dtype=torch.float32)    # (C,)
        bg_unit = F.normalize(bg_mean, p=2, dim=0, eps=1e-6)
        counts = proto_stats[s]["counts"]

        # Lấy độ lớn chuẩn L2 tham chiếu từ chính các hàng COCO đã remap
        w_curr = conv.weight.data.squeeze(-1).squeeze(-1)  # (nc, C)
        if len(coco_matched_ids) > 0:
            matched_idx = sorted(coco_matched_ids)
            alpha_s = float(w_curr[matched_idx].norm(p=2, dim=1).mean().item()) * norm_ratio
        else:
            alpha_s = float(w_curr.norm(p=2, dim=1).mean().item()) * norm_ratio

        b0_s = math.log(5.0 / nc / ((640.0 / strides[s]) ** 2))

        with torch.no_grad():
            for c in range(nc):
                if (not imprint_all_classes) and (c in coco_matched_ids):
                    continue
                if counts[c].item() == 0:
                    continue
                p_c = protos[c]
                # Trực giao hóa theo phương nền: p_orth . bg_mean == 0
                p_orth = p_c - torch.dot(p_c, bg_unit) * bg_unit
                p_orth = F.normalize(p_orth, p=2, dim=0, eps=1e-6)
                conv.weight.data[c, :, 0, 0] = (alpha_s * p_orth).to(dtype)
                conv.bias.data[c] = b0_s


def apply_bg_cosine_proto_to_detect(
    model: nn.Module,
    proto_stats: Dict[int, Dict[str, torch.Tensor]],
    coco_matched_ids: Set[int],
    init_scale: float = 12.0,
    imprint_all_classes: bool = False,
    learnable_bg: bool = True,
) -> None:
    """
    Thay tầng phân loại tuyến tính Conv2d(128, nc, 1) ở Detect.cv3[s][2] bằng BGPrototypeCosineHead.

    - Khởi tạo bg_proto từ trung bình đặc trưng nền Support.
    - Khởi tạo các vector prototype lớp từ FG-BG Support Prototypes (39 lớp mới) và hướng trọng số COCO
      đã chuẩn hóa L2 (8 lớp trùng, hoặc toàn bộ 47 lớp từ support nếu imprint_all_classes=True).
    - Đặt bias đồng nhất theo tiền nghiệm focal b_0 và logit_scale=init_scale.
    """
    det = model.model[-1]
    nc = det.nc
    strides = [float(s) for s in det.stride.tolist()]

    for s in range(det.nl):
        old_conv: nn.Conv2d = det.cv3[s][-1]
        in_ch = old_conv.in_channels
        device = old_conv.weight.device
        dtype = old_conv.weight.dtype

        protos = proto_stats[s]["prototypes"].to(device=device, dtype=dtype)  # (nc, C)
        bg_mean = proto_stats[s]["bg_mean"].to(device=device, dtype=dtype)    # (C,)
        counts = proto_stats[s]["counts"]

        cosine_head = BGPrototypeCosineHead(
            in_channels=in_ch,
            num_classes=nc,
            init_scale=init_scale,
            learnable_bg=learnable_bg,
        ).to(device=device, dtype=dtype)

        b0_s = math.log(5.0 / nc / ((640.0 / strides[s]) ** 2))
        old_w = old_conv.weight.data.squeeze(-1).squeeze(-1)  # (nc, C)

        with torch.no_grad():
            cosine_head.bg_proto.copy_(bg_mean.view(1, in_ch, 1, 1))
            cosine_head.bias.fill_(b0_s)
            for c in range(nc):
                if (not imprint_all_classes) and (c in coco_matched_ids):
                    w_dir = F.normalize(old_w[c].float(), p=2, dim=0, eps=1e-6).to(dtype)
                    cosine_head.weight.data[c, :, 0, 0] = w_dir
                elif counts[c].item() > 0:
                    cosine_head.weight.data[c, :, 0, 0] = protos[c]
                else:
                    w_dir = F.normalize(old_w[c].float(), p=2, dim=0, eps=1e-6).to(dtype)
                    cosine_head.weight.data[c, :, 0, 0] = w_dir

        det.cv3[s][-1] = cosine_head


@torch.no_grad()
def diagnose_support_features(
    model: nn.Module,
    support_images_dir: Path,
    nc: int = 47,
    imgsz: int = 640,
    device: Optional[torch.device] = None,
) -> Dict[int, Dict[str, float]]:
    """
    Chẩn đoán đặc trưng 128 chiều ngay trước tầng Detect.cv3[s][-1] ở Epoch 0 (Mục 4.3 báo cáo):
    So sánh chuẩn vector trung bình nền ||bg_mean||, độ tương đồng Cosine nội lớp vs liên lớp,
    và độ tương đồng giữa vật thể với nền trước và sau khi trừ vector nền (f - bg_mean) trên P3/P4/P5.
    """
    orig_device = next(model.parameters()).device
    orig_training = model.training
    run_device = device if device is not None else (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )

    model.to(run_device)
    model.eval()

    det = model.model[-1]
    nl = det.nl
    strides = [float(s) for s in det.stride.tolist()]
    in_ch = det.cv3[0][-1].in_channels

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    for s in range(nl):
        def _make_hook(scale_idx: int):
            def _hook(_mod, inp, _out):
                captured[scale_idx] = inp[0].detach().float()
            return _hook
        hooks.append(det.cv3[s][-1].register_forward_hook(_make_hook(s)))

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    img_dir = Path(support_images_dir)
    lbl_dir = img_dir.parent / "labels"
    img_files = sorted([p for p in img_dir.glob("*") if p.suffix.lower() in img_exts])
    w_kernel = CENTER_WEIGHT_3X3.to(run_device).view(1, 1, 3, 3)

    all_feats: Dict[int, List[torch.Tensor]] = {s: [] for s in range(nl)}
    all_cids: List[int] = []
    bg_sum = {s: torch.zeros(in_ch, dtype=torch.float64, device=run_device) for s in range(nl)}
    bg_cnt = {s: 0 for s in range(nl)}

    try:
        for img_p in img_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            h0, w0 = img.shape[:2]
            lb, r, pad_l, pad_t = letterbox_image(img, imgsz=imgsz)
            valid_img_mask = ~((lb[:, :, 0] == 114) & (lb[:, :, 1] == 114) & (lb[:, :, 2] == 114))
            x = (
                torch.from_numpy(lb[:, :, ::-1].copy())
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
                .unsqueeze(0)
                .to(run_device)
            )
            boxes_px: List[List[float]] = []
            cids: List[int] = []
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                if not (0 <= cid < nc):
                    continue
                xc, yc, bw, bh = [float(v) for v in parts[1:]]
                x1 = max(0.0, (xc - bw / 2.0) * w0 * r + pad_l)
                y1 = max(0.0, (yc - bh / 2.0) * h0 * r + pad_t)
                x2 = min(float(imgsz), (xc + bw / 2.0) * w0 * r + pad_l)
                y2 = min(float(imgsz), (yc + bh / 2.0) * h0 * r + pad_t)
                if x2 - x1 >= 1.0 and y2 - y1 >= 1.0:
                    boxes_px.append([0.0, x1, y1, x2, y2])
                    cids.append(cid)
            if not boxes_px:
                continue

            captured.clear()
            _ = model(x)
            rois = torch.tensor(boxes_px, dtype=torch.float32, device=run_device)
            all_cids.extend(cids)

            for s in range(nl):
                fmap = captured[s]
                stride = strides[s]
                _, _, fh, fw = fmap.shape
                pooled = roi_align(fmap, rois, output_size=(3, 3), spatial_scale=1.0 / stride, aligned=True)
                vecs = (pooled * w_kernel).sum(dim=(2, 3)).detach().cpu()
                all_feats[s].append(vecs)

                valid_grid = cv2.resize(valid_img_mask.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_AREA) > 0
                bg_mask = torch.from_numpy(valid_grid).to(run_device)
                for _, x1, y1, x2, y2 in boxes_px:
                    gx1 = max(0, int(math.floor(x1 / stride)))
                    gy1 = max(0, int(math.floor(y1 / stride)))
                    gx2 = min(fw, int(math.ceil(x2 / stride)))
                    gy2 = min(fh, int(math.ceil(y2 / stride)))
                    bg_mask[gy1:gy2, gx1:gx2] = False
                if bg_mask.any():
                    bg_pix = fmap[0, :, bg_mask].double()
                    bg_sum[s] += bg_pix.sum(dim=1)
                    bg_cnt[s] += int(bg_mask.sum().item())
    finally:
        for h in hooks:
            h.remove()
        model.to(orig_device)
        if orig_training:
            model.train()

    lbl = torch.tensor(all_cids, dtype=torch.long)
    same = (lbl[:, None] == lbl[None, :]) & (~torch.eye(len(lbl), dtype=torch.bool))
    diff = lbl[:, None] != lbl[None, :]

    report: Dict[int, Dict[str, float]] = {}
    for s in range(nl):
        X = torch.cat(all_feats[s], dim=0)
        bg_mean = (bg_sum[s] / max(bg_cnt[s], 1)).float().cpu()
        bg_unit = F.normalize(bg_mean, p=2, dim=0, eps=1e-6)

        X_raw = F.normalize(X, p=2, dim=1, eps=1e-6)
        S_raw = X_raw @ X_raw.T
        raw_same = float(S_raw[same].mean().item())
        raw_diff = float(S_raw[diff].mean().item())
        raw_fg_bg = float((X_raw @ bg_unit).mean().item())

        X_sub = F.normalize(X - bg_mean.unsqueeze(0), p=2, dim=1, eps=1e-6)
        S_sub = X_sub @ X_sub.T
        sub_same = float(S_sub[same].mean().item())
        sub_diff = float(S_sub[diff].mean().item())
        sub_fg_bg = float((X_sub @ bg_unit).mean().item())

        report[s] = {
            "bg_norm": float(bg_mean.norm().item()),
            "raw_intra": raw_same,
            "raw_inter": raw_diff,
            "raw_margin": raw_same - raw_diff,
            "raw_fg_to_bg": raw_fg_bg,
            "bg_sub_intra": sub_same,
            "bg_sub_inter": sub_diff,
            "bg_sub_margin": sub_same - sub_diff,
            "bg_sub_fg_to_bg": sub_fg_bg,
        }
    return report
