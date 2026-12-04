"""
Clasifica una o varias imágenes de galaxias con el mejor modelo guardado.

Uso:
    python src/predecir.py data/galaxias/test/fusion/decals10_train_3644.jpg

Igual que en la parte PRODUCTION de los apuntes: se crea la misma arquitectura,
se cargan los pesos con load_state_dict y la imagen pasa por las transformaciones
de validación antes de entrar en la red.
"""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models import vgg16
from torchvision.transforms import v2

RAIZ = Path(__file__).resolve().parents[1]
N_CLASES = 7


# --- Las mismas arquitecturas que en el cuaderno ------------------------------------
def crear_densa(activacion=nn.ReLU):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 128 * 128, 256), activacion(), nn.Dropout(0.3),
                         nn.Linear(256, N_CLASES))


def crear_cnn2():
    return nn.Sequential(nn.Conv2d(3, 32, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(0.25),
                         nn.Flatten(), nn.Linear(64 * 30 * 30, 128), nn.ReLU(), nn.Dropout(0.5),
                         nn.Linear(128, N_CLASES))


def crear_cnn3(activacion=nn.ReLU):
    return nn.Sequential(nn.Conv2d(3, 32, kernel_size=3), activacion(), nn.MaxPool2d(2),
                         nn.Conv2d(32, 64, kernel_size=3), activacion(), nn.MaxPool2d(2), nn.Dropout(0.25),
                         nn.Conv2d(64, 128, kernel_size=3), activacion(), nn.MaxPool2d(2), nn.Dropout(0.25),
                         nn.Flatten(), nn.Linear(128 * 14 * 14, 128), activacion(), nn.Dropout(0.5),
                         nn.Linear(128, N_CLASES))


def bloque(entrada, salida):
    return nn.Sequential(nn.Conv2d(entrada, salida, kernel_size=3, padding=1), nn.BatchNorm2d(salida),
                         nn.ReLU(), nn.MaxPool2d(2))


def crear_cnn_bn():
    return nn.Sequential(bloque(3, 32), bloque(32, 64), bloque(64, 128), bloque(128, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, N_CLASES))


def crear_vgg16():
    base_model = vgg16(weights=None).features          # los pesos se cargan después desde el .pth
    return nn.Sequential(base_model, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 256), nn.ReLU(),
                         nn.Linear(256, N_CLASES))


CREAR = {'densa': crear_densa, 'cnn2': crear_cnn2, 'cnn3': crear_cnn3,
         'cnn3_sigmoide': lambda: crear_cnn3(nn.Sigmoid), 'cnn_bn': crear_cnn_bn, 'vgg16': crear_vgg16}


def transformacion(arquitectura):
    if arquitectura == 'vgg16':
        return v2.Compose([v2.CenterCrop(180), v2.Resize((224, 224)), v2.ToImage(),
                           v2.ToDtype(torch.float32, scale=True),
                           v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    return v2.Compose([v2.CenterCrop(180), v2.Resize((128, 128)), v2.ToImage(),
                       v2.ToDtype(torch.float32, scale=True)])


def main():
    ap = argparse.ArgumentParser(description="Clasificador de galaxias GalaxIA")
    ap.add_argument("imagenes", nargs="+", type=Path, help="ruta(s) de imagen (jpg, png...)")
    ap.add_argument("--modelo", type=Path, default=RAIZ / "modelos" / "mejor_modelo.pth")
    args = ap.parse_args()

    info = json.loads(args.modelo.with_suffix(".json").read_text(encoding="utf-8"))
    model = CREAR[info["arquitectura"]]()
    model.load_state_dict(torch.load(args.modelo, map_location="cpu"))
    model.eval()
    transform = transformacion(info["arquitectura"])
    print(f"Modelo: {info['modelo']}")

    for ruta in args.imagenes:
        # Las imágenes de Galaxy10 son de 256x256; cualquier otra se lleva a ese tamaño antes del recorte
        im = Image.open(ruta).convert("RGB").resize((256, 256))
        with torch.no_grad():
            probs = torch.softmax(model(transform(im).unsqueeze(0)), dim=1)[0]
        print(f"\n{ruta.name}")
        for i in probs.argsort(descending=True)[:3].tolist():
            print(f"  {info['clases'][i]:<20} {probs[i]:6.1%}  {'█' * round(float(probs[i]) * 30)}")


if __name__ == "__main__":
    main()
