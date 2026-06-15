# utils/nms.py
import torch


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


def nms(boxes, scores, iou_threshold: float):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break
        ious = box_iou_matrix(boxes[current].unsqueeze(0), boxes[order[1:]]).squeeze(0)
        order = order[1:][ious <= iou_threshold]
    return torch.stack(keep)


def classwise_nms(boxes, scores, labels, iou_threshold: float):
    keep = []
    for label in labels.unique():
        inds = torch.where(labels == label)[0]
        keep.append(inds[nms(boxes[inds], scores[inds], iou_threshold)])
    if not keep:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    keep = torch.cat(keep)
    return keep[scores[keep].argsort(descending=True)]


@torch.no_grad()
def decode_detections(outputs, image_size: int, conf_thresh: float, nms_thresh: float, topk: int = 1500, max_det: int = 300):
    from utils.loss import make_points, flatten_outputs, distances_to_boxes
    
    cls_logits, box_pred, ctr_logits = flatten_outputs(outputs)
    points, strides, _ranges, _shapes = make_points(outputs, image_size, cls_logits.device)
    probs = cls_logits.sigmoid() * ctr_logits.sigmoid().unsqueeze(-1).sqrt()
    results = []
    for b in range(cls_logits.shape[0]):
        scores, flat_inds = torch.topk(probs[b].reshape(-1), k=min(topk, probs.shape[1] * probs.shape[2]))
        keep = scores >= conf_thresh
        if keep.sum() == 0:
            results.append({"boxes": torch.empty((0, 4), device=cls_logits.device), "scores": torch.empty((0,), device=cls_logits.device), "labels": torch.empty((0,), dtype=torch.long, device=cls_logits.device)})
            continue
        scores = scores[keep]
        flat_inds = flat_inds[keep]
        point_inds = flat_inds // probs.shape[2]
        labels = flat_inds % probs.shape[2]
        boxes = distances_to_boxes(points[point_inds], box_pred[b, point_inds], strides[point_inds])
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, image_size - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, image_size - 1)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        chosen = classwise_nms(boxes, scores, labels, nms_thresh)[:max_det]
        results.append({"boxes": boxes[chosen], "scores": scores[chosen], "labels": labels[chosen]})
    return results