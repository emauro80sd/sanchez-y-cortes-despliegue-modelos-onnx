"""Convierte una imagen cualquiera (dibujo del navegador o foto) al formato MNIST.

MNIST tiene dígitos blancos sobre fondo negro, escalados a una caja de 20x20 píxeles
y centrados por su centro de masa en una imagen de 28x28. Aplicar el mismo
procedimiento a los dibujos del usuario hace que el modelo los reconozca bien.
"""

from __future__ import annotations

import base64
import binascii
import io

import numpy as np
from PIL import Image, UnidentifiedImageError

LADO = 28
CAJA = 20
UMBRAL_TRAZO = 30
MAX_BYTES = 2 * 1024 * 1024  # 2 MB


def imagen_desde_base64(datos: str) -> np.ndarray:
    """Decodifica una imagen en base64 (o data URL) y la devuelve en formato MNIST."""
    if "," in datos and datos.strip().startswith("data:"):
        datos = datos.split(",", 1)[1]
    try:
        crudo = base64.b64decode(datos, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("imagen_base64 no es un texto base64 válido") from error
    if len(crudo) > MAX_BYTES:
        raise ValueError("La imagen supera el tamaño máximo de 2 MB")
    try:
        imagen = Image.open(io.BytesIO(crudo))
        imagen.load()
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("imagen_base64 no contiene una imagen PNG/JPG válida") from error

    if imagen.mode in ("RGBA", "LA", "P"):
        # Las zonas transparentes se tratan como fondo blanco (papel)
        fondo = Image.new("RGBA", imagen.size, (255, 255, 255, 255))
        imagen = Image.alpha_composite(fondo, imagen.convert("RGBA"))
    gris = np.asarray(imagen.convert("L"), dtype=np.float32)
    return normalizar_como_mnist(gris)


def normalizar_como_mnist(gris: np.ndarray) -> np.ndarray:
    """Recorta el trazo, lo escala a 20x20 y lo centra por centro de masa en 28x28."""
    gris = np.asarray(gris, dtype=np.float32)
    # 1. Trazo blanco sobre fondo negro, como en MNIST (si el fondo es claro, se invierte)
    if np.median(gris) > 127:
        gris = 255.0 - gris

    # 2. Recortar al rectángulo que contiene el trazo
    mascara = gris > UMBRAL_TRAZO
    if not mascara.any():
        return np.zeros((LADO, LADO), dtype=np.float32)
    filas = np.where(mascara.any(axis=1))[0]
    columnas = np.where(mascara.any(axis=0))[0]
    recorte = gris[filas[0] : filas[-1] + 1, columnas[0] : columnas[-1] + 1]

    # 3. Escalar manteniendo la proporción para que el lado mayor mida 20 píxeles
    alto, ancho = recorte.shape
    escala = CAJA / max(alto, ancho)
    nuevo_alto, nuevo_ancho = max(1, round(alto * escala)), max(1, round(ancho * escala))
    pequena = Image.fromarray(np.clip(recorte, 0, 255).astype(np.uint8)).resize(
        (nuevo_ancho, nuevo_alto), Image.Resampling.LANCZOS
    )
    pequena = np.asarray(pequena, dtype=np.float32)

    # 4. Ubicar en 28x28 de modo que el centro de masa quede en el centro
    total = pequena.sum()
    if total > 0:
        ys, xs = np.indices(pequena.shape)
        centro_y, centro_x = (ys * pequena).sum() / total, (xs * pequena).sum() / total
    else:
        centro_y, centro_x = nuevo_alto / 2, nuevo_ancho / 2
    arriba = int(np.clip(round(LADO / 2 - centro_y), 0, LADO - nuevo_alto))
    izquierda = int(np.clip(round(LADO / 2 - centro_x), 0, LADO - nuevo_ancho))

    lienzo = np.zeros((LADO, LADO), dtype=np.float32)
    lienzo[arriba : arriba + nuevo_alto, izquierda : izquierda + nuevo_ancho] = pequena
    return np.clip(lienzo, 0, 255)
