import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Preparamos los pares de parches que recibe el modelo. De cada imagen
# extraemos un recorte RGB de 256 × 256 píxeles como referencia (HR)
# y lo reducimos a 64 × 64 con interpolación bicúbica para obtener la entrada (LR).
# Durante el entrenamiento variamos la posición, el giro y el reflejo del recorte.
# En validación y prueba usamos recortes fijos para evaluar siempre los mismos ejemplos.

class SRDataset(Dataset):
    def __init__(self, archivos, patch=256, escala=4, patches=4, train=False, semilla=42):
        if patch % escala or patch <= 0:
            raise ValueError("El lado HR debe ser un múltiplo positivo de la escala.")
        self.archivos = list(archivos)
        self.patch, self.escala, self.patches = patch, escala, patches
        self.train, self.semilla, self.epoch = train, semilla, 0

    def __len__(self):
        return len(self.archivos) * self.patches

    def __getitem__(self, idx):
        # Localizamos la imagen y el parche correspondiente.
        i, j = divmod(idx, self.patches)
        path = self.archivos[i]
        epoch = self.epoch if self.train else 0
        rng = random.Random(f"{self.semilla}/{path.stem}/{epoch}/{j}")
        p = self.patch
        with Image.open(path) as im:
            dx, dy = im.width - p, im.height - p
            if min(dx, dy) < 0:
                raise ValueError(f"Imagen demasiado pequeña para este parche: {path}")
            # Variamos la posición solo durante el entrenamiento.
            if self.train:
                x, y = rng.randint(0, dx), rng.randint(0, dy)
            else:
                x = round(dx * (0.25 + 0.5 * (j % 2)))
                y = round(dy * (0.25 + 0.5 * ((j // 2) % 2)))
            hr = im.crop((x, y, x+p, y+p)).convert("RGB")
        if self.train:
            if rng.randrange(2):
                hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            hr = hr.rotate(90 * rng.randrange(4))
        # Reducimos el parche después de aplicar los giros y reflejos.
        side = p // self.escala
        lr = hr.resize((side, side), Image.Resampling.BICUBIC)

        def tensor(im):
            return torch.from_numpy(np.array(im)).permute(2, 0, 1).float().div_(255)
        return tensor(lr), tensor(hr)
