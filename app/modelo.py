"""Envoltura del modelo ONNX de reconocimiento de dígitos (MNIST).

El archivo .onnx no está en el repositorio: el pipeline lo descarga del bucket
(registro de modelos) y lo copia dentro de la imagen de Docker.

Contrato del modelo (ONNX Model Zoo, familia ``mnist``):
* Entrada: tensor float32 de forma (1, 1, 28, 28) con píxeles en escala 0-255,
  fondo negro y trazo blanco (igual que el dataset MNIST).
* Salida: tensor float32 de forma (1, 10) con un puntaje (logit) por dígito.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

LADO = 28
CLASES = 10


@dataclass(frozen=True)
class Prediccion:
    digito: int
    confianza: float
    probabilidades: list[float]


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / e.sum()


def validar_imagen(imagen) -> np.ndarray:
    """Convierte la entrada a un tensor (1, 1, 28, 28) float32 o lanza ValueError."""
    try:
        x = np.asarray(imagen, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("La imagen debe ser numérica") from error
    if x.size != LADO * LADO:
        raise ValueError(f"La imagen debe tener {LADO}x{LADO} = {LADO * LADO} píxeles y tiene {x.size}")
    if not np.all(np.isfinite(x)):
        raise ValueError("La imagen contiene valores no numéricos (NaN o infinito)")
    if x.min() < 0 or x.max() > 255:
        raise ValueError("Los píxeles deben estar en la escala 0-255")
    return x.reshape(1, 1, LADO, LADO)


class ModeloONNX:
    """Carga el modelo con ONNX Runtime y expone predicciones de un dígito."""

    def __init__(self, ruta_modelo: str | Path, ruta_metadata: str | Path | None = None):
        ruta_modelo = Path(ruta_modelo)
        if not ruta_modelo.exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {ruta_modelo}. "
                "Descárguelo del bucket con: python -m scripts.descargar_artefactos"
            )
        self.ruta = ruta_modelo
        self.sesion = ort.InferenceSession(str(ruta_modelo), providers=["CPUExecutionProvider"])
        entrada = self.sesion.get_inputs()[0]
        salida = self.sesion.get_outputs()[0]
        self.nombre_entrada = entrada.name
        self.forma_entrada = list(entrada.shape)
        self.forma_salida = list(salida.shape)

        self.metadata: dict = {}
        if ruta_metadata and Path(ruta_metadata).exists():
            self.metadata = json.loads(Path(ruta_metadata).read_text(encoding="utf-8"))

    @property
    def nombre(self) -> str:
        return self.metadata.get("nombre", "mnist")

    @property
    def version(self) -> str:
        return self.metadata.get("version", "desconocida")

    @property
    def etiqueta(self) -> str:
        """Identificador corto del modelo, por ejemplo ``mnist:2.0.0``."""
        return f"{self.nombre}:{self.version}"

    def logits(self, imagen) -> np.ndarray:
        x = validar_imagen(imagen)
        return self.sesion.run(None, {self.nombre_entrada: x})[0].reshape(-1)

    def predecir(self, imagen) -> Prediccion:
        probabilidades = softmax(self.logits(imagen))
        digito = int(np.argmax(probabilidades))
        return Prediccion(
            digito=digito,
            confianza=float(probabilidades[digito]),
            probabilidades=[round(float(p), 6) for p in probabilidades],
        )

    def predecir_lote(self, imagenes: np.ndarray) -> np.ndarray:
        """Predice el dígito de cada imagen de un arreglo (n, 28, 28).

        Los modelos del Zoo tienen el lote fijo en 1, por eso se recorre imagen por imagen.
        """
        return np.array([int(np.argmax(self.logits(img))) for img in imagenes], dtype=np.int64)
