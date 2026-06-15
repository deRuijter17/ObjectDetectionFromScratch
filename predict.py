# predict.py
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from huggingface_hub import hf_hub_download

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

from utils.dataset import InferenceImageDataset, _image_to_tensor, _letterbox
from utils.model import build_model
from utils.nms import decode_detections


PRED_CONF_THRESH = 0.05
NMS_THRESH = 0.55
TOPK_CANDIDATES = 1000  # Reduced from 1500 due to removing P6 (fewer points)
MAX_DET = 200  # Reduced from 300 due to removing P6 (fewer points)

def ensure_checkpoint_exists(checkpoint_path):
    if os.path.exists(checkpoint_path):
        return

    print("Checkpoint not found in local directory. Downloading from Hugging Face...")

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    hf_hub_download(
        repo_id="deRuijter17/fcos-license-plate",
        filename="best.pth",
        local_dir="models"
    )

    print("Download complete.")

def parse_args():
    parser = argparse.ArgumentParser(description='Predict with FCOS detector')
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default='./models/best.pth')
    parser.add_argument('--img_size', type=int, default=640)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--conf_thresh', type=float, default=PRED_CONF_THRESH)
    parser.add_argument('--nms_thresh', type=float, default=NMS_THRESH)
    parser.add_argument('--tta', action='store_true', default=False)
    return parser.parse_args()


def main():
    args = parse_args()
    DEVICE = torch.device(args.device if torch.cuda.is_available() else "cpu")
    
    # Load classes from checkpoint
    ensure_checkpoint_exists(args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=DEVICE)
    CLASSES = ckpt.get('classes', ["person", "car", "dog", "cat", "chair"])
    print("classes:", CLASSES)
    num_classes = len(CLASSES)
    
    model = build_model(num_classes=num_classes, pretrained=False, device=DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}")
    
    test_ds = InferenceImageDataset(image_dir=args.image_dir, image_size=args.img_size)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    
    results = {}  # Use dict to ensure unique image_ids
    iterator = tqdm(test_loader, desc="predicting") if tqdm else test_loader
    
    with torch.no_grad():
        for images, meta in iterator:
            if isinstance(meta, list):
                image_id = meta[0]["image_id"]
                orig_size = meta[0]["orig_size"]
                scale_pad = meta[0]["scale_pad"]
            else:
                image_id = meta["image_id"]
                orig_size = meta["orig_size"]
                scale_pad = meta["scale_pad"]
            
            # Ensure image_id is a string (hashable)
            if isinstance(image_id, list):
                image_id = image_id[0] if len(image_id) > 0 else str(image_id)
            image_id = str(image_id)
            
            if args.tta:
                # Horizontal flip TTA
                images_flip = torch.flip(images, dims=[3])
                outputs = model(images.to(DEVICE))
                outputs_flip = model(images_flip.to(DEVICE))
                # Average predictions
                for key in outputs:
                    for i in range(len(outputs[key])):
                        outputs[key][i] = (outputs[key][i] + outputs_flip[key][i]) / 2
            else:
                outputs = model(images.to(DEVICE))
            
            decoded = decode_detections(
                outputs, args.img_size, args.conf_thresh, args.nms_thresh, 
                TOPK_CANDIDATES, MAX_DET
            )
            
            det = decoded[0]
            boxes = det["boxes"].cpu().numpy()
            scores = det["scores"].cpu().numpy()
            labels = det["labels"].cpu().numpy()
            
            # Scale back to original image coordinates
            if len(boxes) > 0:
                # Handle different scale_pad structures
                if scale_pad.dim() == 1:
                    scale = scale_pad[0].item()
                    pad_x = scale_pad[1].item()
                    pad_y = scale_pad[2].item()
                else:
                    # If scale_pad is 2D or has different structure
                    scale = scale_pad.flatten()[0].item()
                    pad_x = scale_pad.flatten()[1].item()
                    pad_y = scale_pad.flatten()[2].item()
                boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
                boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
                # Handle orig_size - might be (h, w) or (w, h) or single value
                if orig_size.dim() == 1 and orig_size.shape[0] == 2:
                    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_size[1].item())
                    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_size[0].item())
                else:
                    # If orig_size is single value or different structure, use a large default
                    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, 10000)
                    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, 10000)
            
            img_result = {"image_id": image_id, "boxes": []}

            # Lấy kích thước ảnh gốc để clamp bbox
            orig_size_flat = orig_size.flatten()

            if len(orig_size_flat) >= 2:
                orig_h = int(orig_size_flat[0].item())
                orig_w = int(orig_size_flat[1].item())
            else:
                raise ValueError(
                    f"Invalid orig_size for {image_id}: {orig_size}"
                )    

            for box, score, label in zip(boxes, scores, labels):

                x1 = int(round(float(box[0])))
                y1 = int(round(float(box[1])))
                x2 = int(round(float(box[2])))
                y2 = int(round(float(box[3])))

                # Clamp lần cuối sau khi round
                x1 = max(0, min(x1, orig_w - 1))
                y1 = max(0, min(y1, orig_h - 1))
                x2 = max(0, min(x2, orig_w - 1))
                y2 = max(0, min(y2, orig_h - 1))

                # Loại box không hợp lệ
                if x2 <= x1 or y2 <= y1:
                    continue

                img_result["boxes"].append({
                    "class": CLASSES[int(label)],
                    "confidence": round(float(score), 4),
                    "bbox": [x1, y1, x2, y2]
                })

            results[image_id] = img_result
    
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(list(results.values()), f, indent=2)
    
    total_boxes = sum(len(r["boxes"]) for r in results.values())
    print(f"Done. {total_boxes} total detections → {args.output}")


if __name__ == '__main__':
    main()