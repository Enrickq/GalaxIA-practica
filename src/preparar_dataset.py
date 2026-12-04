"""
Prepara el dataset de GalaxIA a partir de Galaxy10 DECaLS.

Descarga (una sola vez) la versión "skyviewer" de Galaxy10 DECaLS publicada en
Hugging Face por Mike Walmsley (Galaxy Zoo), se queda con 7 clases, elige
100 imágenes por clase al azar (semilla fija) y las reparte en
train / val / test (70 / 15 / 15) como JPG en carpetas (una por clase), listas
para `torchvision.datasets.ImageFolder`.

Uso:
    python src/preparar_dataset.py                    # lo que hay en el repositorio
    python src/preparar_dataset.py --por-clase 300    # más datos (más cómputo)

Opcional: --extra N guarda además N imágenes por clase en data/galaxias_extra
(en bloques de 100), por si se quiere probar a entrenar con más datos. El
cuaderno no las usa.

El resultado ya viene incluido en el repositorio (data/galaxias), así que
solo hace falta ejecutarlo si quieres regenerarlo o cambiar las clases.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import shutil
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
URL_BASE = "https://huggingface.co/datasets/mwalmsley/galaxy10_decals/resolve/main/skyviewer/"
FICHEROS = ["train-00000-of-00001.parquet", "test-00000-of-00001.parquet"]

# Etiqueta original de Galaxy10 DECaLS  ->  nombre de carpeta en GalaxIA.
# Se descartan 0 (perturbadas), 3 (redondas "intermedias") y 6 (espiral cerrada)
# porque se solapan mucho con otras clases y con 100 imágenes no se aprenden bien.
CLASES = {
    1: "fusion",            # Merging
    2: "eliptica_redonda",  # Round Smooth
    4: "eliptica_cigarro",  # Cigar Shaped Smooth
    5: "espiral_barrada",   # Barred Spiral
    7: "espiral_abierta",   # Unbarred Loose Spiral
    8: "canto_sin_bulbo",   # Edge-on without Bulge
    9: "canto_con_bulbo",   # Edge-on with Bulge
}
REPARTO = {"train": 0.70, "val": 0.15, "test": 0.15}


def descargar(destino: Path) -> list[Path]:
    destino.mkdir(parents=True, exist_ok=True)
    rutas = []
    for nombre in FICHEROS:
        ruta = destino / nombre
        if not ruta.exists():
            print(f"Descargando {nombre} ...")
            urllib.request.urlretrieve(URL_BASE + nombre, ruta)
        rutas.append(ruta)
    return rutas


def huella(jpg: bytes) -> np.ndarray:
    """Huella perceptual (16x16 en gris) para detectar imágenes repetidas."""
    im = Image.open(io.BytesIO(jpg)).convert("L").resize((16, 16), Image.BILINEAR)
    v = np.asarray(im, dtype=np.float32).ravel()
    return (v - v.mean()) / (v.std() + 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--por-clase", type=int, default=100, help="imágenes por clase (train+val+test)")
    ap.add_argument("--extra", type=int, default=0, help="imágenes extra por clase solo para entrenar")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--crudo", type=Path, default=RAIZ / "data" / "_crudo", help="carpeta de descarga")
    ap.add_argument("--salida", type=Path, default=RAIZ / "data" / "galaxias")
    args = ap.parse_args()

    # 1) Leer los parquet (train + test originales juntos: haremos nuestro propio reparto)
    indices: dict[int, list[tuple[str, bytes]]] = defaultdict(list)
    for ruta in descargar(args.crudo):
        t = pq.read_table(ruta, columns=["image", "label", "id_str"])
        for img, lab, ident in zip(t.column("image").to_pylist(), t.column("label").to_pylist(), t.column("id_str").to_pylist()):
            if lab in CLASES:
                indices[lab].append((ident, img["bytes"]))
    print("Disponibles por clase:", {CLASES[k]: len(v) for k, v in sorted(indices.items())})

    # 2) Muestreo estratificado con semilla fija, saltando duplicados casi exactos
    rng = random.Random(args.semilla)
    necesarias = args.por_clase + args.extra
    huellas = np.zeros((len(CLASES) * necesarias, 256), np.float32)
    n_huellas = 0
    filas = []
    for lab, nombre in CLASES.items():
        candidatos = indices[lab][:]
        rng.shuffle(candidatos)
        elegidas = []
        for ident, jpg in candidatos:
            h = huella(jpg)
            # correlación con todas las ya elegidas (de cualquier clase): > 0.995 = misma imagen
            if n_huellas and float((huellas[:n_huellas] @ h).max()) / h.size > 0.995:
                print(f"  duplicado descartado: {ident}")
                continue
            huellas[n_huellas] = h
            n_huellas += 1
            elegidas.append((ident, jpg))
            if len(elegidas) == necesarias:
                break
        if len(elegidas) < necesarias:
            raise SystemExit(f"La clase {nombre} solo tiene {len(elegidas)} imágenes válidas")

        n_train = round(args.por_clase * REPARTO["train"])
        n_val = round(args.por_clase * REPARTO["val"])
        for i, (ident, jpg) in enumerate(elegidas):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            elif i < args.por_clase:
                split = "test"
            else:  # reserva extra en bloques de 100 por clase (bloque1, bloque2, ...)
                split = f"bloque{(i - args.por_clase) // 100 + 1}"
            filas.append((split, nombre, lab, ident, jpg))

    # 3) Escribir las imágenes tal cual (JPG original de 256x256, sin recomprimir)
    if args.salida.exists():
        shutil.rmtree(args.salida)
    extra_dir = args.salida.parent / (args.salida.name + "_extra")
    if extra_dir.exists():
        shutil.rmtree(extra_dir)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida.parent / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "clase", "etiqueta_galaxy10", "id_original", "fichero"])
        for split, nombre, lab, ident, jpg in filas:
            base = extra_dir / split if split.startswith("bloque") else args.salida / split
            carpeta = base / nombre
            carpeta.mkdir(parents=True, exist_ok=True)
            fichero = carpeta / f"{ident}.jpg"
            fichero.write_bytes(jpg)
            w.writerow([split, nombre, lab, ident, fichero.relative_to(RAIZ).as_posix()])

    resumen = Counter((s, c) for s, c, *_ in filas)
    for split in sorted({s for s, *_ in filas}, key=lambda s: ["train", "val", "test"].index(s) if s in ("train", "val", "test") else 9):
        fila = {c: resumen[(split, c)] for c in CLASES.values() if resumen[(split, c)]}
        if fila:
            print(f"{split:>5}: {sum(fila.values()):4d} imágenes  {fila}")


if __name__ == "__main__":
    main()
