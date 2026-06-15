# train.py
import argparse
import math
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

from utils.dataset import DetectionDataset, collate_fn, load_classes
from utils.loss import detection_loss
from utils.model import build_model
from utils.nms import decode_detections


SEED = 42
IMAGE_SIZE = 640
EPOCHS = 24
MIN_EPOCHS = 8
EARLY_STOP_PATIENCE = 6
SKIP_VALID_EPOCHS = 0  # No skip validation - check after fixes
USE_EMA = False  # EMA causes issues when resuming from checkpoint
BATCH_SIZE = 16
NUM_WORKERS = 0
LR = 1.5e-4
WEIGHT_DECAY = 1e-4
PRETRAINED_BACKBONE = True

VAL_CONF_THRESH = 0.03
PRED_CONF_THRESH = 0.05
NMS_THRESH = 0.55
TOPK_CANDIDATES = 1000  # Reduced from 1500 due to removing P6 (fewer points)
MAX_DET = 200  # Reduced from 300 due to removing P6 (fewer points)


def find_data_root(data_root_arg):
    if data_root_arg and os.path.exists(data_root_arg):
        return Path(data_root_arg)
    candidates = [
        Path("./datasets"),
        Path("./data"),
        Path("./dataset"),
    ]
    for candidate in candidates:
        if (candidate / "classes.json").exists():
            return candidate
    raise FileNotFoundError(f"Could not find classes.json in {data_root_arg} or default locations. Please specify a valid --data_root.")


def make_grad_scaler():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return torch.cuda.amp.GradScaler(enabled=False)
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def autocast_context():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return nullcontext()
    try:
        return torch.amp.autocast("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=True)


class ModelEMA:
    """Exponential Moving Average for model weights"""
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow with current model weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


def average_precision(recalls: list, precisions: list) -> float:
    import numpy as np
    recalls = np.concatenate([[0.0], recalls, [1.0]])
    precisions = np.concatenate([[0.0], precisions, [0.0]])
    for i in range(len(precisions) - 1, 0, -1):
        precisions[i - 1] = max(precisions[i - 1], precisions[i])
    change = np.where(recalls[1:] != recalls[:-1])[0]
    return float(np.sum((recalls[change + 1] - recalls[change]) * precisions[change + 1]))


def map_at_iou(predictions: list, targets: list, num_classes: int, iou_threshold: float = 0.5) -> float:
    import numpy as np
    from utils.nms import box_iou_matrix
    
    aps = []
    for cls in range(num_classes):
        pred_rows = []
        gt_by_image, matched = {}, {}
        for target in targets:
            image_id = str(target["image_id"])
            cls_boxes = target["boxes"][target["labels"] == cls]
            gt_by_image[image_id] = cls_boxes
            matched[image_id] = np.zeros((len(cls_boxes),), dtype=bool)
        for pred in predictions:
            image_id = str(pred["image_id"])
            for box, score in zip(pred["boxes"][pred["labels"] == cls], pred["scores"][pred["labels"] == cls]):
                pred_rows.append((image_id, float(score), box))
        total_gt = sum(len(v) for v in gt_by_image.values())
        if total_gt == 0:
            continue
        if not pred_rows:
            aps.append(0.0)
            continue
        pred_rows.sort(key=lambda row: row[1], reverse=True)
        tp = np.zeros((len(pred_rows),), dtype=np.float32)
        fp = np.zeros((len(pred_rows),), dtype=np.float32)
        for i, (image_id, _score, box) in enumerate(pred_rows):
            gt_boxes = gt_by_image.get(image_id)
            if gt_boxes is None or len(gt_boxes) == 0:
                fp[i] = 1
                continue
            ious = box_iou_matrix(box.unsqueeze(0), gt_boxes.to(box.device)).squeeze(0).cpu().numpy()
            best = int(np.argmax(ious))
            if ious[best] >= iou_threshold and not matched[image_id][best]:
                tp[i] = 1
                matched[image_id][best] = True
            else:
                fp[i] = 1
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / max(float(total_gt), 1e-6)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)
        aps.append(average_precision(recalls, precisions))
    return float(np.mean(aps)) if aps else 0.0


@torch.no_grad()
def validate(model, loader, image_size: int, conf_thresh: float, nms_thresh: float, device: torch.device, num_classes: int):
    model.eval()
    predictions, targets_for_metric = [], []
    iterator = tqdm(loader, desc="valid", leave=False) if tqdm else loader
    for images, targets in iterator:
        images = images.to(device)
        outputs = model(images)
        decoded = decode_detections(outputs, image_size, conf_thresh, nms_thresh, TOPK_CANDIDATES, MAX_DET)
        for pred, target in zip(decoded, targets):
            predictions.append({
                "image_id": target["image_id"],
                "boxes": pred["boxes"].cpu(),
                "scores": pred["scores"].cpu(),
                "labels": pred["labels"].cpu(),
            })
            targets_for_metric.append({
                "image_id": target["image_id"],
                "boxes": target["boxes"].cpu(),
                "labels": target["labels"].cpu(),
            })
    return map_at_iou(predictions, targets_for_metric, num_classes=num_classes, iou_threshold=0.5)


def parse_args():
    parser = argparse.ArgumentParser(description='Train FCOS detector')
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--val_data', type=str, required=True)
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--val_image_dir', type=str, required=True)
    parser.add_argument('--checkpoint_dir', type=str, default='./models')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--weight_decay', type=float, default=WEIGHT_DECAY)
    parser.add_argument('--img_size', type=int, default=IMAGE_SIZE)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=NUM_WORKERS)
    parser.add_argument('--pretrained', action='store_true', default=PRETRAINED_BACKBONE)
    parser.add_argument('--resume', type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    RUN_DIR = Path(args.checkpoint_dir)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = torch.device(args.device if torch.cuda.is_available() else "cpu")
    GPU_COUNT = torch.cuda.device_count() if DEVICE.type == "cuda" else 0

    import random
    import numpy as np
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Load classes from train_data JSON
    import json
    with open(args.train_data, 'r') as f:
        train_ann = json.load(f)
    CLASSES = train_ann.get("classes", ["person", "car", "dog", "cat", "chair"])
    print("classes:", CLASSES)
    num_classes = len(CLASSES)

    train_ds = DetectionDataset(
        annotation_path=args.train_data,
        image_dir=args.image_dir,
        image_size=args.img_size,
        augment=True,
        classes=CLASSES
    )
    val_ds = DetectionDataset(
        annotation_path=args.val_data,
        image_dir=args.val_image_dir,
        image_size=args.img_size,
        augment=False,
        classes=CLASSES
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn, pin_memory=DEVICE.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=max(1, min(args.batch_size, 16)), shuffle=False, num_workers=0, collate_fn=collate_fn, pin_memory=DEVICE.type == "cuda")

    base_model = build_model(num_classes=num_classes, pretrained=args.pretrained, device=DEVICE)
    if GPU_COUNT > 1:
        print(f"using DataParallel on {GPU_COUNT} GPUs")
        model = nn.DataParallel(base_model)
    else:
        model = base_model

    # Initialize EMA
    ema = ModelEMA(base_model) if USE_EMA else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        div_factor=10,
        final_div_factor=100,
    )
    scaler = make_grad_scaler()

    def model_state_dict_for_save(model):
        return model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()

    start_epoch = 0
    best_map = -1.0
    epochs_without_improve = 0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=DEVICE)
        model.load_state_dict(ckpt['model'])
        start_epoch = ckpt.get('epoch', 0)
        best_map = ckpt.get('map50', -1.0)
        print(f"Resumed from epoch {start_epoch}, best_map50={best_map:.4f}")

    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        running = 0.0
        iterator = tqdm(train_loader, desc=f"epoch {epoch:03d}") if tqdm else train_loader
        for step, (images, targets) in enumerate(iterator, start=1):
            images = images.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context():
                outputs = model(images)
                losses = detection_loss(outputs, targets, image_size=args.img_size, label_smoothing=0.1)
                loss = losses["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            # Update EMA
            if ema is not None:
                ema.update()

            running += float(loss.detach().cpu())
            if tqdm:
                iterator.set_postfix(
                    loss=running / step,
                    cls=float(losses["cls_loss"]),
                    box=float(losses["box_loss"]),
                    ctr=float(losses["ctr_loss"]),
                    pos=int(losses["num_pos"].item()),
                )
            elif step % 25 == 0 or step == len(train_loader):
                print(f"epoch={epoch:03d} step={step:04d}/{len(train_loader)} loss={running / step:.4f}")

        # Skip validation for first SKIP_VALID_EPOCHS epochs
        if epoch <= SKIP_VALID_EPOCHS:
            print(f"epoch={epoch:03d} skipped validation (first {SKIP_VALID_EPOCHS} epochs)")
            checkpoint = {"model": model_state_dict_for_save(model), "classes": CLASSES, "image_size": args.img_size, "epoch": epoch, "map50": -1.0}
            torch.save(checkpoint, RUN_DIR / "last.pth")
            continue
        
        # Apply EMA shadow for validation
        if ema is not None:
            ema.apply_shadow()
        
        map50 = validate(model, val_loader, args.img_size, VAL_CONF_THRESH, NMS_THRESH, DEVICE, num_classes)
        print(f"epoch={epoch:03d} val_map50={map50:.4f}")
        
        # Restore original model weights
        if ema is not None:
            ema.restore()
        
        checkpoint = {"model": model_state_dict_for_save(model), "classes": CLASSES, "image_size": args.img_size, "epoch": epoch, "map50": map50}
        torch.save(checkpoint, RUN_DIR / "last.pth")
        if map50 > best_map:
            best_map = map50
            epochs_without_improve = 0
            torch.save(checkpoint, RUN_DIR / "best.pth")
            print(f"saved best checkpoint map50={best_map:.4f}")
        else:
            epochs_without_improve += 1

        if epoch >= MIN_EPOCHS and epochs_without_improve >= EARLY_STOP_PATIENCE:
            print(f"early stop: no improvement for {epochs_without_improve} epochs after epoch {epoch}")
            break

    print("best val mAP@0.5:", best_map)


if __name__ == '__main__':
    main()