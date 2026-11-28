"""Research inference and local Grad-CAM for a development-refit checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from experiment import load_final, save_json
from images import ThroatImages


def unit(x):
    lo, hi = x.min(), x.max()
    return (x-lo)/(hi-lo).clamp_min(1e-8)


def inspect(run, image, out, explain=False, target=1):
    net, cfg = load_final(run, torch.device("cpu"))
    row = dict(path=image.name, label="0", image_id="query")
    x = ThroatImages(image.parent, [row], size=cfg["size"])[0][0].unsqueeze(0)
    if explain and cfg["model"] != "pharyn":
        raise ValueError("The fused-map target is defined for PharynFuseFormer")
    out.mkdir(parents=True, exist_ok=False)
    feature = {}
    def hook(module, inputs, output):
        feature["map"] = output
    handle = net.fused.register_forward_hook(hook) if explain else None
    try:
        with torch.set_grad_enabled(explain):
            logit = net(x).squeeze()
            p = torch.sigmoid(logit).item()
            save_json(out/"prediction.json", dict(pharyngitis_probability=p, class_id=int(p >= .5),
                                                  threshold=.5, model=cfg["model"]))
            if not explain:
                return
            feat = feature["map"]
            gradient, = torch.autograd.grad(logit if target else -logit, feat)
            cam = (gradient.mean((2, 3), keepdim=True)*feat).sum(1, keepdim=True).relu()
            # Save every channel to retain the actual representation size in this reconstruction.
            maps = feat.detach().cpu().numpy()[0]
            np.save(out/"final_feature_maps.npy", maps, allow_pickle=False)
            with Image.open(image) as src:
                original = ImageOps.exif_transpose(src).convert("RGB").resize((cfg["size"], cfg["size"]))
            from matplotlib import colormaps
            for name, m in [("gradcam", cam), ("average_activation", feat.mean(1, keepdim=True))]:
                mask = unit(F.interpolate(m.detach(), size=x.shape[-2:], mode="bilinear", align_corners=False))
                rgb = colormaps["magma"](mask[0, 0].cpu().numpy())[:, :, :3]
                color = Image.fromarray(np.uint8(255*rgb))
                color.save(out/f"{name}.png")
                Image.blend(original, color, .4).save(out/f"{name}_overlay.png")
            save_json(out/"explanation.json", dict(target_class=target, layer="fused",
                      channels=int(maps.shape[0]), purpose="Qualitative research visualization"))
    finally:
        if handle is not None:
            handle.remove()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--explain", action="store_true")
    p.add_argument("--target", type=int, choices=(0, 1), default=1)
    a = p.parse_args()
    inspect(a.run, a.image, a.out, a.explain, a.target)
