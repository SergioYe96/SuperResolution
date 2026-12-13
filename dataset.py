"""Dataset en módulo importable para que DataLoader funcione con spawn en Windows."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps

class SRDataset(Dataset):
    def __init__(self, archivos, patch=256, escala=4, patches=4, entrenamiento=False, semilla=42):
        self.archivos = list(map(Path, archivos))
        self.patch, self.escala, self.patches = patch, escala, patches
        self.entrenamiento, self.semilla, self.epoch = entrenamiento, semilla, 0
        if not self.archivos or patch % escala:
            raise ValueError('Se necesitan imágenes y un patch divisible por la escala')

    def __len__(self):
        return len(self.archivos) * self.patches

    def __getitem__(self, i):
        rng = np.random.default_rng([self.semilla, self.epoch if self.entrenamiento else 0, i])
        with Image.open(self.archivos[i // self.patches]) as original:
            im = original.convert('RGB')
        p = self.patch
        w, h = im.size
        if min(w, h) < p:
            raise ValueError(f'Imagen demasiado pequeña: {self.archivos[i // self.patches]}')
        x, y = int(rng.integers(w-p+1)), int(rng.integers(h-p+1))
        hr = im.crop((x, y, x+p, y+p))
        if self.entrenamiento and rng.random() < 0.5:
            hr = ImageOps.mirror(hr)
        if self.entrenamiento and rng.random() < 0.5:
            hr = ImageOps.flip(hr)
        lr = hr.resize((p//self.escala, p//self.escala), Image.Resampling.BICUBIC)
        def tensor(im):
            return torch.from_numpy(np.array(im, dtype=np.float32)/255).permute(2,0,1).contiguous()
        return tensor(lr), tensor(hr)
