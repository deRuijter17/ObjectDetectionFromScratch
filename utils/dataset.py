# utils/dataset.py
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


DEFAULT_CLASSES = ["person", "car", "dog", "cat", "chair"]


@dataclass
class Sample:
    image_id: str
    boxes: np.ndarray
    labels: np.ndarray


def normalize_classes(raw):
    if isinstance(raw, dict):
        if "root" in raw and isinstance(raw["root"], list):
            return [str(item) for item in raw["root"]]
        if all(isinstance(v, int) for v in raw.values()):
            return [name for name, _ in sorted(raw.items(), key=lambda item: item[1])]
        if all(isinstance(k, str) and k.isdigit() for k in raw):
            return [raw[str(i)] for i in range(len(raw))]
    if isinstance(raw, list):
        return [str(item) for item in raw]
    return list(DEFAULT_CLASSES)


def load_classes(data_root: str | Path) -> list[str]:
    path = Path(data_root) / "classes.json"
    if not path.exists():
        return list(DEFAULT_CLASSES)
    with path.open("r", encoding="utf-8") as f:
        return normalize_classes(json.load(f))


def _parse_box(raw: Any) -> list[float] | None:
    if isinstance(raw, dict):
        keys = raw.keys()
        if {"x_min", "y_min", "x_max", "y_max"}.issubset(keys):
            return [raw["x_min"], raw["y_min"], raw["x_max"], raw["y_max"]]
        if {"xmin", "ymin", "xmax", "ymax"}.issubset(keys):
            return [raw["xmin"], raw["ymin"], raw["xmax"], raw["ymax"]]
        if {"x", "y", "width", "height"}.issubset(keys):
            x, y, w, h = raw["x"], raw["y"], raw["width"], raw["height"]
            return [x, y, x + w, y + h]
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        return [float(v) for v in raw]
    return None


def _iter_annotation_objects(data: Any):
    if isinstance(data, dict) and "annotations" in data:
        yield from _iter_annotation_objects(data["annotations"])
    elif isinstance(data, dict):
        for value in data.values():
            yield from _iter_annotation_objects(value)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                if _parse_box(item.get("bbox", item.get("box", item))) is not None:
                    yield item
                else:
                    for key in ("objects", "annotations", "boxes", "bboxes", "bounding_boxes"):
                        if isinstance(item.get(key), list):
                            yield from _iter_annotation_objects(item[key])


def _infer_numeric_label_offset(data: Any, num_classes: int) -> int:
    values = []
    for obj in _iter_annotation_objects(data):
        for key in ("class", "label", "category", "category_name", "class_name", "category_id"):
            if key in obj and isinstance(obj[key], (int, np.integer)):
                values.append(int(obj[key]))
                break
    if values and min(values) >= 1 and max(values) <= num_classes:
        return 1
    return 0


def _label_to_index(value: Any, class_to_idx: dict[str, int], label_offset: int = 0) -> int | None:
    if isinstance(value, str):
        return class_to_idx.get(value.lower())
    if isinstance(value, (int, np.integer)):
        idx = int(value) - label_offset
        if 0 <= idx < len(class_to_idx):
            return idx
    return None


def _parse_object(obj: dict[str, Any], class_to_idx: dict[str, int], label_offset: int = 0):
    box = None
    for key in ("bbox", "box", "bounding_box"):
        if key in obj:
            box = _parse_box(obj[key])
            break
    if box is None:
        box = _parse_box(obj)
    if box is None:
        return None

    label_value = None
    for key in ("class", "label", "category", "category_name", "class_name", "category_id"):
        if key in obj:
            label_value = obj[key]
            break
    label = _label_to_index(label_value, class_to_idx, label_offset)
    if label is None:
        return None

    x1, y1, x2, y2 = [float(v) for v in box]
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2], label


def _objects_from_sample(item: dict[str, Any]):
    if isinstance(item.get("boxes"), list) and isinstance(item.get("labels"), list):
        return [{"bbox": box, "class": label} for box, label in zip(item["boxes"], item["labels"])]
    for key in ("objects", "annotations", "boxes", "bboxes", "bounding_boxes"):
        value = item.get(key)
        if isinstance(value, list):
            return value
    return []


def _image_id_from_item(item: dict[str, Any]) -> str | None:
    for key in ("image_id", "file_name", "filename", "image", "path"):
        if item.get(key) is not None:
            return str(item[key])
    return None


def _sample_from_objects(image_id: str, objects, class_to_idx: dict[str, int], label_offset: int) -> Sample:
    boxes, labels = [], []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        parsed = _parse_object(obj, class_to_idx, label_offset)
        if parsed is None:
            continue
        box, label = parsed
        boxes.append(box)
        labels.append(label)
    return Sample(
        image_id=str(image_id),
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        labels=np.asarray(labels, dtype=np.int64),
    )


def load_annotations(path: str | Path, classes: list[str]) -> list[Sample]:
    path = Path(path)
    class_to_idx = {name.lower(): i for i, name in enumerate(classes)}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    label_offset = _infer_numeric_label_offset(data, len(classes))

    if isinstance(data, dict) and "images" in data and "annotations" in data:
        if isinstance(data.get("categories"), list):
            category_to_name = {
                item.get("id"): item.get("name")
                for item in data["categories"]
                if isinstance(item, dict) and "id" in item and "name" in item
            }
            for ann in data["annotations"]:
                if "category_id" in ann and ann["category_id"] in category_to_name:
                    ann.setdefault("class", category_to_name[ann["category_id"]])
        id_to_name = {
            item.get("id", item.get("image_id")): item.get("file_name", item.get("filename"))
            for item in data["images"]
        }
        grouped = {str(name): [] for name in id_to_name.values() if name}
        for ann in data["annotations"]:
            image_key = ann.get("image_id")
            image_id = id_to_name.get(image_key, image_key)
            if image_id is not None:
                grouped.setdefault(str(image_id), []).append(ann)
        return [_sample_from_objects(image_id, objects, class_to_idx, label_offset) for image_id, objects in grouped.items()]

    if isinstance(data, dict) and "annotations" in data:
        data = data["annotations"]

    if isinstance(data, list):
        flat_rows = [item for item in data if isinstance(item, dict) and _parse_box(item.get("bbox", item.get("box", item))) is not None]
        if flat_rows:
            grouped = {}
            for item in flat_rows:
                image_id = _image_id_from_item(item)
                if image_id:
                    grouped.setdefault(image_id, []).append(item)
            return [_sample_from_objects(image_id, objects, class_to_idx, label_offset) for image_id, objects in grouped.items()]
        samples = []
        for item in data:
            if not isinstance(item, dict):
                continue
            image_id = _image_id_from_item(item)
            if image_id:
                samples.append(_sample_from_objects(image_id, _objects_from_sample(item), class_to_idx, label_offset))
        return samples

    if isinstance(data, dict):
        samples = []
        for image_id, value in data.items():
            if isinstance(value, dict):
                objects = _objects_from_sample(value)
            elif isinstance(value, list):
                objects = value
            else:
                objects = []
            samples.append(_sample_from_objects(str(image_id), objects, class_to_idx, label_offset))
        return samples

    raise ValueError(f"Unsupported annotation format in {path}")


def _find_image(image_root: Path, image_id: str) -> Path:
    direct = image_root / str(image_id)
    if direct.exists():
        return direct
    basename = Path(str(image_id)).name
    direct = image_root / basename
    if direct.exists():
        return direct
    stem = Path(basename).stem
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        candidate = image_root / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return image_root / basename


def _image_to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _letterbox(image: Image.Image, boxes: np.ndarray, image_size: int):
    orig_w, orig_h = image.size
    scale = image_size / max(orig_w, orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    image = image.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (image_size, image_size), (114, 114, 114))
    pad_x = (image_size - new_w) // 2
    pad_y = (image_size - new_h) // 2
    canvas.paste(image, (pad_x, pad_y))
    boxes = boxes.copy()
    if len(boxes):
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + pad_x
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + pad_y
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, image_size - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, image_size - 1)
    meta = {"orig_h": orig_h, "orig_w": orig_w, "scale": scale, "pad_x": pad_x, "pad_y": pad_y}
    return canvas, boxes, meta


def _random_scale_jitter(image: Image.Image, boxes: np.ndarray, image_size: int):
    """Random crop and scale jitter instead of letterbox"""
    orig_w, orig_h = image.size
    
    # Random scale between 0.5 and 1.5 of image_size
    scale = random.uniform(0.5, 1.5)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))
    
    # Resize
    image = image.resize((new_w, new_h), Image.BILINEAR)
    boxes = boxes.copy()
    if len(boxes):
        boxes[:, [0, 2]] *= scale
        boxes[:, [1, 3]] *= scale
    
    # Random crop to image_size
    if new_w > image_size or new_h > image_size:
        max_x = max(0, new_w - image_size)
        max_y = max(0, new_h - image_size)
        crop_x = random.randint(0, max_x) if max_x > 0 else 0
        crop_y = random.randint(0, max_y) if max_y > 0 else 0
        
        image = image.crop((crop_x, crop_y, crop_x + image_size, crop_y + image_size))
        if len(boxes):
            boxes[:, [0, 2]] -= crop_x
            boxes[:, [1, 3]] -= crop_y
    elif new_w < image_size or new_h < image_size:
        # Pad if smaller
        canvas = Image.new("RGB", (image_size, image_size), (114, 114, 114))
        pad_x = (image_size - new_w) // 2
        pad_y = (image_size - new_h) // 2
        canvas.paste(image, (pad_x, pad_y))
        image = canvas
        if len(boxes):
            boxes[:, [0, 2]] += pad_x
            boxes[:, [1, 3]] += pad_y
    
    # Clip boxes
    if len(boxes):
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, image_size - 1)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, image_size - 1)
    
    meta = {"orig_h": orig_h, "orig_w": orig_w, "scale": scale, "pad_x": 0, "pad_y": 0}
    return image, boxes, meta


def _mosaic_augmentation(dataset, idx: int, image_size: int):
    """Mosaic augmentation: combine 4 images into 1"""
    # Get 4 random indices
    indices = [idx] + [random.randint(0, len(dataset) - 1) for _ in range(3)]
    
    # Create mosaic canvas
    mosaic_img = Image.new("RGB", (image_size, image_size), (114, 114, 114))
    
    # Split into 4 quadrants
    xc, yc = [random.randint(0, image_size) for _ in range(2)]
    w2, h2 = image_size // 2, image_size // 2
    
    all_boxes = []
    all_labels = []
    
    for i, sample_idx in enumerate(indices):
        sample = dataset.samples[sample_idx]
        path = _find_image(dataset.image_root, sample.image_id)
        img = Image.open(path).convert("RGB")
        boxes = sample.boxes.copy()
        labels = sample.labels.copy()
        
        # Resize to random scale
        scale = random.uniform(0.5, 1.0)
        nw, nh = int(img.size[0] * scale), int(img.size[1] * scale)
        img = img.resize((nw, nh), Image.BILINEAR)
        
        if len(boxes):
            boxes[:, [0, 2]] *= scale
            boxes[:, [1, 3]] *= scale
        
        # Place in quadrant
        if i == 0:  # top left
            x1a, y1a, x2a, y2a = max(xc - nw, 0), max(yc - nh, 0), xc, yc
            x1b, y1b, x2b, y2b = nw - (x2a - x1a), nh - (y2a - y1a), nw, nh
        elif i == 1:  # top right
            x1a, y1a, x2a, y2a = xc, max(yc - nh, 0), min(xc + nw, image_size), yc
            x1b, y1b, x2b, y2b = 0, nh - (y2a - y1a), min(nw, x2a - x1a), nh
        elif i == 2:  # bottom left
            x1a, y1a, x2a, y2a = max(xc - nw, 0), yc, xc, min(yc + nh, image_size)
            x1b, y1b, x2b, y2b = nw - (x2a - x1a), 0, nw, min(nh, y2a - y1a)
        else:  # bottom right
            x1a, y1a, x2a, y2a = xc, yc, min(xc + nw, image_size), min(yc + nh, image_size)
            x1b, y1b, x2b, y2b = 0, 0, min(nw, x2a - x1a), min(nh, y2a - y1a)
        
        # Paste image
        mosaic_img.paste(img.crop((x1b, y1b, x2b, y2b)), (x1a, y1a))
        
        # Adjust boxes
        if len(boxes):
            # Avoid division by zero
            x_scale = (x2a - x1a) / (x2b - x1b) if (x2b - x1b) > 0 else 1.0
            y_scale = (y2a - y1a) / (y2b - y1b) if (y2b - y1b) > 0 else 1.0
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * x_scale + x1a
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * y_scale + y1a
            
            # Clip boxes to mosaic
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, image_size - 1)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, image_size - 1)
            
            # Filter valid boxes
            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[valid]
            labels = labels[valid]
            
            if len(boxes) > 0:
                all_boxes.append(boxes)
                all_labels.append(labels)
    
    # Combine all boxes
    if all_boxes:
        final_boxes = np.vstack(all_boxes)
        final_labels = np.concatenate(all_labels)
    else:
        final_boxes = np.zeros((0, 4), dtype=np.float32)
        final_labels = np.zeros((0,), dtype=np.int64)
    
    meta = {"orig_h": image_size, "orig_w": image_size, "scale": 1.0, "pad_x": 0, "pad_y": 0}
    return mosaic_img, final_boxes, final_labels, meta


class DetectionDataset(Dataset):
    def __init__(self, data_root: str | Path = None, split: str = None, annotation_path: str | Path = None, image_dir: str | Path = None, image_size: int = 640, augment: bool = False, classes=None):
        # Support both old and new interface
        if annotation_path is not None and image_dir is not None:
            # New interface
            self.annotation_path = Path(annotation_path)
            self.image_root = Path(image_dir)
            self.classes = classes or DEFAULT_CLASSES
            self.samples = load_annotations(self.annotation_path, self.classes)
        else:
            # Old interface
            self.data_root = Path(data_root)
            self.split = split
            self.image_size = image_size
            self.augment = augment
            self.classes = classes or load_classes(data_root)
            self.samples = load_annotations(self.data_root / "annotations" / f"{split}.json", self.classes)
            self.image_root = self.data_root / split / "images"
        self.image_size = image_size
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        
        # Mosaic augmentation (50% probability during training)
        if self.augment and random.random() < 0.5:
            image, boxes, labels, meta = _mosaic_augmentation(self, idx, self.image_size)
        else:
            path = _find_image(self.image_root, sample.image_id)
            image = Image.open(path).convert("RGB")
            boxes = sample.boxes.copy()
            labels = sample.labels.copy()
            
            # Use random scale jitter instead of letterbox during augmentation
            if self.augment:
                image, boxes, meta = _random_scale_jitter(image, boxes, self.image_size)
            else:
                image, boxes, meta = _letterbox(image, boxes, self.image_size)

        if self.augment:
            # Horizontal flip
            if len(boxes) and random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                old_x1 = boxes[:, 0].copy()
                old_x2 = boxes[:, 2].copy()
                boxes[:, 0] = self.image_size - old_x2
                boxes[:, 2] = self.image_size - old_x1
            # Color jitter
            if random.random() < 0.7:
                image = ImageEnhance.Color(image).enhance(random.uniform(0.75, 1.30))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.30))
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.80, 1.25))

        return _image_to_tensor(image), {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.long),
            "image_id": Path(sample.image_id).name,
            "orig_size": torch.tensor([meta["orig_h"], meta["orig_w"]], dtype=torch.long),
            "scale_pad": torch.tensor([meta["scale"], meta["pad_x"], meta["pad_y"]], dtype=torch.float32),
        }


class InferenceImageDataset(Dataset):
    def __init__(self, data_root: str | Path = None, split: str = "test", image_dir: str | Path = None, image_size: int = 640):
        # Support both old and new interface
        if image_dir is not None:
            # New interface
            self.image_root = Path(image_dir)
        else:
            # Old interface
            self.data_root = Path(data_root)
            self.split = split
            self.image_root = self.data_root / split / "images"
        self.image_size = image_size
        self.paths = sorted([
            path
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
            for path in self.image_root.glob(ext)
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        empty_boxes = np.zeros((0, 4), dtype=np.float32)
        image, _boxes, meta = _letterbox(image, empty_boxes, self.image_size)
        return _image_to_tensor(image), {
            "image_id": path.name,
            "orig_size": torch.tensor([meta["orig_h"], meta["orig_w"]], dtype=torch.long),
            "scale_pad": torch.tensor([meta["scale"], meta["pad_x"], meta["pad_y"]], dtype=torch.float32),
        }


def collate_fn(batch):
    images, targets = zip(*batch)
    return torch.stack(images, dim=0), list(targets)