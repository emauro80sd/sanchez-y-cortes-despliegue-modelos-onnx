"""Arma el set de prueba (10.000 imágenes de MNIST) y lo sube al bucket. Se corre una sola vez.

Fuente: archivos oficiales t10k de MNIST (formato IDX) en el espejo público de Google.
Resultado: un .npz con ``x`` (10000, 28, 28) uint8 e ``y`` (10000,) uint8 en TEST_DATA_URI.

    python -m scripts.preparar_datos_prueba
"""

from __future__ import annotations

import argparse
import gzip
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

from scripts import almacenamiento as alm
from scripts.config import cargar_config

ESPEJO = "https://storage.googleapis.com/cvdf-datasets/mnist"
IMAGENES = "t10k-images-idx3-ubyte.gz"
ETIQUETAS = "t10k-labels-idx1-ubyte.gz"


def leer_idx(ruta: Path, desplazamiento: int) -> np.ndarray:
    with gzip.open(ruta, "rb") as archivo:
        return np.frombuffer(archivo.read(), dtype=np.uint8, offset=desplazamiento)


def obtener(origen: str, destino: Path) -> Path:
    if origen.startswith("http"):
        urllib.request.urlretrieve(origen, destino)
        return destino
    return Path(origen)


def main() -> None:
    config = cargar_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagenes", default=f"{ESPEJO}/{IMAGENES}", help="URL o ruta local del archivo IDX")
    parser.add_argument("--etiquetas", default=f"{ESPEJO}/{ETIQUETAS}", help="URL o ruta local del archivo IDX")
    parser.add_argument("--destino", default=config["TEST_DATA_URI"])
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as carpeta:
        carpeta = Path(carpeta)
        x = leer_idx(obtener(args.imagenes, carpeta / IMAGENES), 16).reshape(-1, 28, 28)
        y = leer_idx(obtener(args.etiquetas, carpeta / ETIQUETAS), 8)
        assert len(x) == len(y) == 10_000, "El set de prueba de MNIST debe tener 10.000 imágenes"

        salida = carpeta / "mnist_test.npz"
        np.savez_compressed(salida, x=x, y=y)
        alm.subir(salida, args.destino, "application/octet-stream")

    print(f"Subidas {len(x)} imágenes de prueba a {args.destino}")
    print("Imágenes por dígito:", dict(enumerate(np.bincount(y).tolist())))


if __name__ == "__main__":
    main()
