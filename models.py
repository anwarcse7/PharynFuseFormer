"""PharynFuseFormer reconstruction, Table 5 ablations and Table 3 comparisons."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.ops import StochasticDepth

MODELS = ("pharyn", "swin_t", "convnext_tiny", "resnet50_mobile", "resnet50")
VARIANTS = ("full", "no_vit", "no_texture", "no_multiscale", "no_gate", "no_attention", "no_se")
SETTINGS = {
    "pharyn": ("adamw", .0035, 16), "swin_t": ("adamw", .001, 32),
    "convnext_tiny": ("adamw", .0001, 32), "resnet50_mobile": ("sgd", .0001, 16),
    "resnet50": ("sgd", .0001, 16),
}


class ChannelNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class WindowAttention(nn.Module):
    def __init__(self, channels=96, heads=4, window=7):
        super().__init__()
        self.window = window
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.window
        if h % s or w % s:
            raise ValueError("Feature-map dimensions must be multiples of window size 7")
        windows = x.reshape(b, c, h//s, s, w//s, s).permute(0, 2, 4, 3, 5, 1)
        tokens = windows.reshape(-1, s*s, c)
        tokens = self.attn(tokens, tokens, tokens, need_weights=False)[0]
        return tokens.reshape(b, h//s, w//s, s, s, c).permute(0, 5, 1, 3, 2, 4).reshape_as(x)


class Gate(nn.Module):
    def __init__(self, c, ratio):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c//ratio, 1),
                                  nn.GELU(), nn.Conv2d(c//ratio, c, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(x)


class MultiScale(nn.Module):
    def __init__(self, use_attention, use_gate):
        super().__init__()
        self.scales = nn.ModuleList(nn.Conv2d(3, 32, k, stride=4, padding=k//2) for k in (3, 5, 7))
        self.norm = ChannelNorm(96)
        self.attention = WindowAttention() if use_attention else None
        self.gate = Gate(96, 4) if use_gate else nn.Identity()

    def forward(self, x):
        maps = [F.gelu(conv(x)) for conv in self.scales]
        size = maps[0].shape[-2:]
        aligned = [F.interpolate(m, size=size, mode="bilinear", align_corners=False)
                   if m.shape[-2:] != size else m for m in maps]
        fused = self.norm(torch.cat(aligned, dim=1))
        if self.attention is not None:
            fused = fused + self.attention(fused)
        return self.gate(fused)


def separable(c_in, c_out, stride):
    return nn.Sequential(nn.Conv2d(c_in, c_in, 3, stride, 1, groups=c_in),
                         nn.Conv2d(c_in, c_out, 1))


def texture_branch(depth, use_se):
    parts = []
    c_in = 3
    for i, c in enumerate((32, 64, 96)[:depth]):
        stride = 2 if i < 2 else 1
        parts.extend([separable(c_in, c, stride), ChannelNorm(c), nn.GELU(),
                      separable(c, c, 1), nn.GroupNorm(8, c), nn.GELU()])
        if use_se:
            parts.append(Gate(c, 8))
        c_in = c
    return nn.Sequential(*parts, ChannelNorm(c_in)), c_in


class Refine(nn.Module):
    def __init__(self, use_attention):
        super().__init__()
        self.attention = (nn.Sequential(ChannelNorm(96), WindowAttention(), nn.Dropout(.1))
                          if use_attention else None)
        self.mix = nn.Sequential(ChannelNorm(96), nn.Conv2d(96, 384, 1),
                                 nn.Conv2d(384, 384, 3, padding=1, groups=384),
                                 nn.GELU(), nn.Dropout(.1), nn.Conv2d(384, 96, 1))
        self.drop_path = StochasticDepth(.1, mode="row")

    def forward(self, x):
        if self.attention is not None:
            x = x + self.attention(x)
        return x + self.drop_path(self.mix(x))


class PharynFuseFormer(nn.Module):
    def __init__(self, variant="full", depth=2):
        super().__init__()
        if variant not in VARIANTS or depth not in (2, 3):
            raise ValueError("Unsupported ablation or texture depth")
        attention = variant != "no_attention"
        self.multi = MultiScale(attention, variant != "no_gate") if variant != "no_multiscale" else None
        self.texture, texture_c = (texture_branch(depth, variant != "no_se")
                                   if variant != "no_texture" else (None, 0))
        self.vit = (nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), Refine(attention),
                                  Refine(attention), ChannelNorm(96)) if variant != "no_vit" else None)
        c = texture_c + 96 * int(self.multi is not None) + 96 * int(self.vit is not None)
        self.fused = nn.Identity()  # Stable hook for class-specific Grad-CAM.
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(c, 128),
                                  nn.GELU(), nn.Dropout(.3), nn.Linear(128, 1))

    def forward(self, x):
        if any(d % 28 for d in x.shape[-2:]):
            raise ValueError("Image height and width must be multiples of 28")
        maps = [branch(x) for branch in (self.multi, self.texture, self.vit) if branch is not None]
        return self.head(self.fused(torch.cat(maps, dim=1)))


class ResMobile(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.res = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.mobile = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None)
        self.head = nn.Linear(self.res.fc.in_features + self.mobile.last_channel, 1)
        self.res.fc = nn.Identity()
        self.mobile.classifier = nn.Identity()

    def forward(self, x):
        return self.head(torch.cat([self.res(x), self.mobile(x)], dim=1))


def make_model(name, variant="full", depth=2, pretrained=False):
    if name == "pharyn":
        if pretrained:
            raise ValueError("No verified proposed-model weights supplied")
        return PharynFuseFormer(variant, depth)
    if variant != "full" or depth != 2:
        raise ValueError("Ablations and texture depth apply only to PharynFuseFormer")
    if name == "resnet50_mobile":
        return ResMobile(pretrained)
    if name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, 1)
    elif name == "swin_t":
        net = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        net.head = nn.Linear(net.head.in_features, 1)
    elif name == "convnext_tiny":
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"Unknown model {name}")
    return net
