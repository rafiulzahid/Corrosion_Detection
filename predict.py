"""Inference code for the CorroSeg model (U-Net + MobileNetV2 encoder + CBAM decoder).
Architecture, input size (224x224), ImageNet normalisation, 2 classes
(0 = objects/background, 1 = Corrosion) all copied from your training notebooks."""
import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

IMG_SIZE = 224
NUM_CLASSES = 2
DECODER_CHANNELS = (256, 128, 64, 32, 16)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- CBAM (verbatim from your notebook) ----------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


class DecoderBlockWithCBAM(nn.Module):
    def __init__(self, decoder_block, cbam_module):
        super().__init__()
        self.decoder_block = decoder_block
        self.cbam = cbam_module

    def forward(self, x, height, width, skip_connection=None):
        x = self.decoder_block(x, height, width, skip_connection=skip_connection)
        return self.cbam(x)


def build_model():
    # encoder_weights=None: no ImageNet download needed, the checkpoint supplies all weights
    model = smp.Unet(encoder_name="mobilenet_v2", encoder_weights=None,
                     decoder_channels=DECODER_CHANNELS, in_channels=3,
                     classes=NUM_CLASSES, activation=None)
    for i, ch in enumerate(DECODER_CHANNELS):
        model.decoder.blocks[i] = DecoderBlockWithCBAM(model.decoder.blocks[i], CBAM(ch, 16, 7))
    return model


def load_model(ckpt_path):
    model = build_model()
    state = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


# ---------------- Inference ----------------
@torch.no_grad()
def corrosion_probability_map(model, image_rgb):
    """image_rgb: HxWx3 uint8 RGB. Returns HxW float map (P(corrosion)) at original size."""
    h, w = image_rgb.shape[:2]
    x = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    x = (x.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float().to(DEVICE)
    probs = torch.softmax(model(x), dim=1)[0, 1].cpu().numpy()
    return cv2.resize(probs, (w, h), interpolation=cv2.INTER_LINEAR)


def classify(model, image_rgb, pixel_thresh=0.5, area_thresh=0.01):
    """Returns (label, corrosion_ratio, binary_mask, overlay_rgb)."""
    if image_rgb.ndim == 2:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    image_rgb = image_rgb[..., :3].astype(np.uint8)
    prob = corrosion_probability_map(model, image_rgb)
    mask = prob > pixel_thresh
    ratio = float(mask.mean())
    label = "Corrosion" if ratio >= area_thresh else "No corrosion"
    overlay = image_rgb.copy()
    red = np.array([255, 0, 0], dtype=np.float32)
    overlay[mask] = (0.5 * overlay[mask] + 0.5 * red).astype(np.uint8)
    return label, ratio, mask, overlay
