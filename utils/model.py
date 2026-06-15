# utils/model.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_gn_relu(in_ch: int, out_ch: int, k: int = 3):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=k // 2, bias=False),
        nn.GroupNorm(16, out_ch),
        nn.ReLU(inplace=True),
    )


class Scale(nn.Module):
    def __init__(self, init_value: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(init_value)))

    def forward(self, x):
        return x * self.scale


class FCOSResNet50FPN(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, channels: int = 128):
        super().__init__()
        from torchvision.models import resnet50

        try:
            from torchvision.models import ResNet50_Weights
            weights = ResNet50_Weights.DEFAULT if pretrained else None
            base = resnet50(weights=weights)
        except Exception as exc:
            if pretrained:
                print("pretrained backbone unavailable, using random init:", repr(exc))
            try:
                base = resnet50(weights=None)
            except TypeError:
                base = resnet50(pretrained=False)

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        self.lat3 = nn.Conv2d(512, channels, kernel_size=1)
        self.lat4 = nn.Conv2d(1024, channels, kernel_size=1)
        self.lat5 = nn.Conv2d(2048, channels, kernel_size=1)
        self.p3 = conv_gn_relu(channels, channels)
        self.p4 = conv_gn_relu(channels, channels)
        self.p5 = conv_gn_relu(channels, channels)
        # Removed P6 stride (64) - now only 3 levels: P3, P4, P5

        tower = []
        for _ in range(4):
            tower.append(conv_gn_relu(channels, channels))
        self.cls_tower = nn.Sequential(*tower)
        tower = []
        for _ in range(4):
            tower.append(conv_gn_relu(channels, channels))
        self.box_tower = nn.Sequential(*tower)

        self.cls_logits = nn.Conv2d(channels, num_classes, kernel_size=3, padding=1)
        self.bbox_pred = nn.Conv2d(channels, 4, kernel_size=3, padding=1)
        self.centerness = nn.Conv2d(channels, 1, kernel_size=3, padding=1)
        self.scales = nn.ModuleList([Scale(1.0) for _ in range(3)])  # Changed from 4 to 3

        prior_prob = 0.01
        nn.init.constant_(self.cls_logits.bias, -math.log((1 - prior_prob) / prior_prob))

    def forward(self, x):
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        features = [self.p3(p3), self.p4(p4), self.p5(p5)]  # Only 3 levels now

        cls_outputs, box_outputs, ctr_outputs = [], [], []
        for level, feat in enumerate(features):
            cls_feat = self.cls_tower(feat)
            box_feat = self.box_tower(feat)
            cls_outputs.append(self.cls_logits(cls_feat))
            box_outputs.append(F.relu(self.scales[level](self.bbox_pred(box_feat))))
            ctr_outputs.append(self.centerness(box_feat))
        return {"cls": cls_outputs, "box": box_outputs, "ctr": ctr_outputs}


def build_model(num_classes=5, backbone='resnet50', pretrained=True, device='cuda', **kwargs):
    model = FCOSResNet50FPN(num_classes=num_classes, pretrained=pretrained, channels=128)
    return model.to(device)