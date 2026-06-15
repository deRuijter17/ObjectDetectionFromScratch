# utils/loss.py
import math
import torch
import torch.nn.functional as F


STRIDES = [8, 16, 32]  # Removed P6 (64) - now only 3 levels
REG_RANGES = [(0, 64), (32, 128), (64, 1e8)]  # Fixed ranges for 3 levels (P3, P4, P5)
LABEL_SMOOTHING = 0.1  # Label smoothing factor


def make_points(outputs, image_size: int, device: torch.device):
    all_points, all_strides, all_ranges, shapes = [], [], [], []
    for out, stride, reg_range in zip(outputs["cls"], STRIDES, REG_RANGES):
        h, w = out.shape[-2:]
        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        points = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
        all_points.append(points)
        all_strides.append(torch.full((points.shape[0],), stride, device=device))
        all_ranges.append(torch.tensor(reg_range, device=device, dtype=torch.float32).view(1, 2).expand(points.shape[0], 2))
        shapes.append((h, w))
    return torch.cat(all_points), torch.cat(all_strides), torch.cat(all_ranges), shapes


def flatten_outputs(outputs):
    cls = torch.cat([x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, x.shape[1]) for x in outputs["cls"]], dim=1)
    box = torch.cat([x.permute(0, 2, 3, 1).reshape(x.shape[0], -1, 4) for x in outputs["box"]], dim=1)
    ctr = torch.cat([x.permute(0, 2, 3, 1).reshape(x.shape[0], -1) for x in outputs["ctr"]], dim=1)
    return cls, box, ctr


def encode_targets(targets, points, strides, reg_ranges, num_classes: int):
    batch = len(targets)
    n = points.shape[0]
    labels = torch.full((batch, n), -1, dtype=torch.long, device=points.device)
    reg_targets = torch.zeros((batch, n, 4), dtype=torch.float32, device=points.device)
    ctr_targets = torch.zeros((batch, n), dtype=torch.float32, device=points.device)

    xs, ys = points[:, 0], points[:, 1]
    for b, target in enumerate(targets):
        boxes = target["boxes"].to(points.device)
        gt_labels = target["labels"].to(points.device)
        if len(boxes) == 0:
            continue
        l = xs[:, None] - boxes[None, :, 0]
        t = ys[:, None] - boxes[None, :, 1]
        r = boxes[None, :, 2] - xs[:, None]
        btm = boxes[None, :, 3] - ys[:, None]
        reg = torch.stack([l, t, r, btm], dim=2)
        inside_box = reg.min(dim=2).values > 0

        centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
        radius = strides[:, None] * 1.5
        center_x1 = torch.maximum(boxes[None, :, 0], centers[None, :, 0] - radius)
        center_y1 = torch.maximum(boxes[None, :, 1], centers[None, :, 1] - radius)
        center_x2 = torch.minimum(boxes[None, :, 2], centers[None, :, 0] + radius)
        center_y2 = torch.minimum(boxes[None, :, 3], centers[None, :, 1] + radius)
        inside_center = (xs[:, None] >= center_x1) & (xs[:, None] <= center_x2) & (ys[:, None] >= center_y1) & (ys[:, None] <= center_y2)

        max_reg = reg.max(dim=2).values
        in_range = (max_reg >= reg_ranges[:, None, 0]) & (max_reg <= reg_ranges[:, None, 1])
        areas = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[None, :].expand(n, len(boxes)).clone()
        areas[~(inside_box & inside_center & in_range)] = 1e8
        min_area, min_inds = areas.min(dim=1)
        pos = min_area < 1e8
        matched = min_inds[pos]
        labels[b, pos] = gt_labels[matched]
        reg_targets[b, pos] = reg[pos, matched] / strides[pos, None]
        left_right = reg_targets[b, pos][:, [0, 2]]
        top_bottom = reg_targets[b, pos][:, [1, 3]]
        ctr_targets[b, pos] = torch.sqrt(
            (left_right.min(dim=1).values / left_right.max(dim=1).values.clamp(min=1e-6))
            * (top_bottom.min(dim=1).values / top_bottom.max(dim=1).values.clamp(min=1e-6))
        ).clamp(0, 1)
    return labels, reg_targets, ctr_targets


def sigmoid_focal_loss(logits, targets, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "sum", label_smoothing: float = 0.0):
    prob = logits.sigmoid()
    # Apply label smoothing
    if label_smoothing > 0:
        targets = targets * (1 - label_smoothing) + 0.5 * label_smoothing
    ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * loss
    return loss.sum() if reduction == "sum" else loss.mean()


def distances_to_boxes(points, distances, strides=None):
    if strides is not None:
        distances = distances * strides[:, None]
    x1 = points[:, 0] - distances[:, 0]
    y1 = points[:, 1] - distances[:, 1]
    x2 = points[:, 0] + distances[:, 2]
    y2 = points[:, 1] + distances[:, 3]
    return torch.stack([x1, y1, x2, y2], dim=1)


def box_iou_matrix(boxes1, boxes2):
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), device=boxes1.device)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-6)


def giou_loss(pred_boxes, target_boxes):
    lt = torch.maximum(pred_boxes[:, :2], target_boxes[:, :2])
    rb = torch.minimum(pred_boxes[:, 2:], target_boxes[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0) * (pred_boxes[:, 3] - pred_boxes[:, 1]).clamp(min=0)
    area_t = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0) * (target_boxes[:, 3] - target_boxes[:, 1]).clamp(min=0)
    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-6)
    enclose_lt = torch.minimum(pred_boxes[:, :2], target_boxes[:, :2])
    enclose_rb = torch.maximum(pred_boxes[:, 2:], target_boxes[:, 2:])
    enclose_wh = (enclose_rb - enclose_lt).clamp(min=0)
    area_c = enclose_wh[:, 0] * enclose_wh[:, 1]
    giou = iou - (area_c - union) / area_c.clamp(min=1e-6)
    return 1 - giou


def detection_loss(outputs, targets, image_size: int, label_smoothing: float = LABEL_SMOOTHING):
    cls_logits, box_pred, ctr_logits = flatten_outputs(outputs)
    points, strides, reg_ranges, _ = make_points(outputs, image_size, cls_logits.device)
    labels, reg_targets, ctr_targets = encode_targets(targets, points, strides, reg_ranges, cls_logits.shape[-1])
    pos = labels >= 0
    num_pos = pos.sum().clamp(min=1).float()

    cls_targets = torch.zeros_like(cls_logits)
    pos_b, pos_i = torch.where(pos)
    cls_targets[pos_b, pos_i, labels[pos]] = 1.0
    cls_loss = sigmoid_focal_loss(cls_logits, cls_targets, reduction="sum", label_smoothing=label_smoothing) / num_pos

    if pos.sum() == 0:
        box_loss = box_pred.sum() * 0
        ctr_loss = ctr_logits.sum() * 0
    else:
        points_pos = points[pos_i]
        strides_pos = strides[pos_i]
        pred_boxes = distances_to_boxes(points_pos, box_pred[pos_b, pos_i], strides_pos)
        target_boxes = distances_to_boxes(points_pos, reg_targets[pos_b, pos_i], strides_pos)
        weights = ctr_targets[pos].detach()
        box_loss = (giou_loss(pred_boxes, target_boxes) * weights).sum() / weights.sum().clamp(min=1e-6)
        ctr_loss = F.binary_cross_entropy_with_logits(ctr_logits[pos], ctr_targets[pos], reduction="sum") / num_pos

    total = cls_loss + 2.0 * box_loss + ctr_loss
    return {"loss": total, "cls_loss": cls_loss.detach(), "box_loss": box_loss.detach(), "ctr_loss": ctr_loss.detach(), "num_pos": num_pos.detach()}