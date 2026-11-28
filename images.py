import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, Compose, Normalize, RandomAffine, RandomHorizontalFlip, ToTensor
from torchvision.transforms.functional import InterpolationMode

from dataset import image_path


def deterministic(path, size):
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb = cv2.bilateralFilter(rgb, 5, 25, 25)
    return Image.fromarray(rgb).resize((size, size), Image.Resampling.BILINEAR)


class ThroatImages(Dataset):
    def __init__(self, root, rows, train=False, size=224):
        self.root, self.rows, self.train, self.size = root, rows, train, size
        self.augment = Compose([RandomHorizontalFlip(.5), RandomAffine(8, scale=(.95, 1.05),
                                interpolation=InterpolationMode.BILINEAR), ColorJitter(brightness=.08)])
        self.normalize = Normalize([.485, .456, .406], [.229, .224, .225])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        y = int(r["label"])
        im = deterministic(image_path(self.root, r["path"]), self.size)
        augment = self.train and torch.rand(()).item() < (.75 if y else .25)
        x = ToTensor()(self.augment(im) if augment else im)
        if augment:
            x = (x + torch.randn_like(x) * .01).clamp(0, 1)
        return self.normalize(x), torch.tensor(y, dtype=torch.float32), r["image_id"]
