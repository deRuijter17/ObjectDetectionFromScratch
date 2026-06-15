# FCOS Object Detection from Scratch

This project implements an FCOS (Fully Convolutional One-Stage) object detection model from scratch using PyTorch. The model is built according to the assignment requirements, implementing all components manually without using pre-built detection frameworks like YOLOv5/v8, Detectron2, MMDetection, or torchvision Faster R-CNN/SSD.

## Features

- **FCOS architecture** with pre-trained ResNet50 backbone
- **Custom FPN neck** for multi-scale feature extraction
- **Point-based detection** (anchor-free) with centerness prediction
- **Custom loss functions** (focal loss, GIoU loss, centerness loss)
- **Advanced data augmentation** (mosaic, random crop + scale jitter, horizontal flip, color jitter)
- **Label smoothing** for better generalization
- **Class-wise NMS** for inference
- **3-level FPN** (P3, P4, P5) with strides [8, 16, 32]

## Dataset

The model is trained on a custom dataset with 5 classes:
- person
- car
- dog
- cat
- chair

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (for GPU support)

### Install Dependencies

```bash
pip install torch torchvision
pip install pillow numpy tqdm huggingface_hub
```

Or create a `requirements.txt`:
```
torch>=2.0.0
torchvision>=0.15.0
pillow>=9.0.0
numpy>=1.21.0
tqdm>=4.65.0
huggingface_hub>=0.16.0
```

## Training

Train the model using the required command-line interface:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/
```

### Training Configuration

- **Epochs**: 16 (with early stopping)
- **Batch size**: 16
- **Learning rate**: 1.5e-4 (with OneCycleLR scheduler)
- **Image size**: 640x640
- **Optimizer**: AdamW with weight decay 1e-4
- **Mixed precision**: Enabled (AMP)
- **Data augmentation**: Mosaic (50%), random crop + scale jitter, horizontal flip, color jitter
- **Label smoothing**: 0.1

### Optional Training Arguments

- `--epochs`: Number of training epochs (default: 16)
- `--batch_size`: Batch size (default: 16)
- `--lr`: Learning rate (default: 1.5e-4)
- `--img_size`: Input image size (default: 640)
- `--num_workers`: Number of data loading workers (default: 0)
- `--device`: Device to use (cuda or cpu, default: cuda)
- `--pretrained`: Use pretrained backbone (default: True)
- `--resume`: Path to checkpoint to resume from (e.g., ./models/last.pth)

## Inference

Run predictions on images:

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json
```

### Model Weights

The model weights are automatically downloaded from HuggingFace if not found locally:
- **HuggingFace repo**: `deRuijter17/fcos-license-plate`
- **Local path**: `./models/best.pth`
- **Download**: Automatic if local checkpoint doesn't exist

### Optional Inference Arguments

- `--checkpoint`: Path to model checkpoint (default: ./models/best.pth)
- `--img_size`: Input image size (default: 640)
- `--conf_thresh`: Confidence threshold (default: 0.05)
- `--nms_thresh`: NMS IoU threshold (default: 0.55)
- `--device`: Device to use (cuda or cpu, default: cuda)
- `--tta`: Enable test-time augmentation (horizontal flip)

## Model Architecture

### Backbone
- **ResNet50** (pre-trained on ImageNet) for feature extraction
- Stem: conv1 + bn1 + relu + maxpool
- Layers: layer1, layer2, layer3, layer4

### Feature Pyramid Network (FPN)
- **3-level FPN** (P3, P4, P5) with strides [8, 16, 32]
- Lateral convolutions: 1x1 conv to reduce channels to 128
- Top-down pathway with nearest-neighbor upsampling
- FPN output channels: 128

### Detection Head (FCOS-style)
- **Classification tower**: 4 conv blocks (3x3 conv + GroupNorm + ReLU)
- **Box regression tower**: 4 conv blocks (3x3 conv + GroupNorm + ReLU)
- **Centerness tower**: Shared with box regression tower
- **Outputs**:
  - Classification logits: num_classes per location
  - Box distances: [l, t, r, b] per location
  - Centerness: 1 value per location
- **Scale parameter**: Learnable scale per FPN level

### Loss Functions
- **Focal loss**: For classification (alpha=0.25, gamma=2.0, label_smoothing=0.1)
- **GIoU loss**: For box regression
- **Binary cross-entropy**: For centerness prediction
- **Total loss**: cls_loss + 2.0 * box_loss + ctr_loss

## Evaluation

Evaluate predictions using the provided evaluation script:

```bash
python public/tools/evaluate_predictions.py \
  --ground_truth public/annotations/val.json \
  --predictions val_predictions.json \
  --output val_score.json
```

### Performance

- **Validation mAP@0.5**: 0.7959 (epoch 16)
- **Training time**: ~50-60 minutes per epoch (with mosaic augmentation)
- **Model size**: ~100MB (ResNet50 backbone + FPN + heads)

## Project Structure

```
.
├── public/               # Dataset directory (not included in submission)
│   ├── annotations/
│   ├── train/images/
│   ├── val/images/
│   └── tools/
├── models/              # Saved model checkpoints
│   └── best.pth        # Best validation model (mAP@0.5 = 0.7959)
├── utils/               # Utility modules
│   ├── dataset.py       # Dataset class and augmentation
│   ├── model.py         # FCOS model architecture
│   ├── loss.py          # Loss functions (focal, GIoU, centerness)
│   └── nms.py           # NMS implementation
├── train.py             # Training script
├── predict.py           # Inference script (with HuggingFace download)
├── Dockerfile           # Docker configuration for grading
└── README.md           # This file
```

## Docker Grading

The code is compatible with Docker grading. To prepare submission:

```bash
mkdir -p my_submission
cp predict.py my_submission/
cp -r utils my_submission/
mkdir -p my_submission/models
cp models/best.pth my_submission/models/
```

Then run grading:
```bash
docker build -t object-detection-exam:2026 .
cd my_submission
docker run --rm --gpus all \
  -v "$PWD/public/val/images:/exam/val_images:ro" \
  -v "$PWD:/workspace" \
  -v "$PWD/grading_outputs:/exam/outputs" \
  object-detection-exam:2026 \
  python predict.py \
    --image_dir /exam/val_images \
    --output /exam/outputs/val_predictions.json
```

## Notes

- The model is implemented from scratch without using pre-built detection frameworks
- Pre-trained backbone (ResNet50) is used as permitted by the requirements
- All detection components (head, loss, NMS) are custom implementations
- The implementation follows FCOS architecture principles with optimizations
- Model weights are automatically downloaded from HuggingFace if not found locally

## Requirements Met

✅ Data loading and preprocessing  
✅ Advanced data augmentation (mosaic, random crop, scale jitter, flip, color)  
✅ Feature extraction with pre-trained backbone  
✅ Custom detection head (FCOS-style with centerness)  
✅ Custom loss functions (focal, GIoU, centerness)  
✅ Inference with confidence threshold  
✅ Class-wise Non-Maximum Suppression (NMS)  
✅ Required CLI interface for training and inference  
✅ Correct output format for predictions  
✅ Docker-compatible for grading  
✅ HuggingFace integration for weight distribution
