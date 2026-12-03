"""Fixtures compartidas.

Las pruebas usan los artefactos que la etapa test descarga del bucket a ``artefactos/``
(el modelo y los datos NO están en el repositorio). Para correrlas en local:

    python -m scripts.descargar_artefactos
    pytest
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from app.modelo import ModeloONNX
from scripts.config import RUTA_DATOS, RUTA_LINEA_BASE, RUTA_METADATA, RUTA_METRICAS, RUTA_MODELO, cargar_config

# Datos de entrada definidos: índice fijo en el set de prueba de MNIST → dígito que contiene.
# Es la primera imagen de cada dígito en el archivo oficial t10k.
CASOS_DEFINIDOS = {0: 3, 1: 2, 2: 1, 3: 18, 4: 4, 5: 8, 6: 11, 7: 0, 8: 61, 9: 7}


def _requerir(ruta: Path) -> Path:
    if not ruta.exists():
        pytest.fail(
            f"Falta {ruta}. Descargue los artefactos del bucket con: python -m scripts.descargar_artefactos",
            pytrace=False,
        )
    return ruta


@pytest.fixture(scope="session")
def config() -> dict:
    return cargar_config()


@pytest.fixture(scope="session")
def ruta_modelo() -> Path:
    return _requerir(Path(os.getenv("MODEL_PATH", RUTA_MODELO)))


@pytest.fixture(scope="session")
def ruta_metadata() -> Path:
    return _requerir(Path(os.getenv("MODEL_METADATA_PATH", RUTA_METADATA)))


@pytest.fixture(scope="session")
def modelo(ruta_modelo, ruta_metadata) -> ModeloONNX:
    return ModeloONNX(ruta_modelo, ruta_metadata)


@pytest.fixture(scope="session")
def datos_prueba() -> tuple[np.ndarray, np.ndarray]:
    datos = np.load(_requerir(RUTA_DATOS))
    return datos["x"], datos["y"]


@pytest.fixture(scope="session")
def linea_base() -> dict | None:
    """Métricas del modelo que está hoy en producción (None si aún no hay ninguno)."""
    if not RUTA_LINEA_BASE.exists():
        return None
    return json.loads(RUTA_LINEA_BASE.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def metricas(modelo, datos_prueba, linea_base, config) -> dict:
    """Evalúa el modelo una sola vez sobre todo el set de prueba y guarda reportes/metricas.json."""
    x, y = datos_prueba
    latencias, predichos = [], []
    for imagen in x:
        inicio = time.perf_counter()
        predichos.append(int(np.argmax(modelo.logits(imagen))))
        latencias.append((time.perf_counter() - inicio) * 1000)
    predichos = np.array(predichos)

    recall = {int(c): float(np.mean(predichos[y == c] == c)) for c in range(10)}
    clase_min = min(recall, key=recall.get)
    resultado = {
        "modelo": modelo.etiqueta,
        "version": modelo.version,
        "sha256": modelo.metadata.get("sha256", ""),
        "n_muestras": int(len(y)),
        "accuracy": float(np.mean(predichos == y)),
        "recall_por_clase": recall,
        "recall_min": recall[clase_min],
        "clase_recall_min": clase_min,
        "latencia_ms_p50": float(np.percentile(latencias, 50)),
        "latencia_ms_p95": float(np.percentile(latencias, 95)),
        "linea_base": linea_base and {"modelo": linea_base["modelo"], "accuracy": linea_base["accuracy"]},
        "umbrales": {
            "min_accuracy": float(config["MIN_ACCURACY"]),
            "max_degradacion": float(config["MAX_DEGRADACION"]),
            "min_recall_clase": float(config["MIN_RECALL_CLASE"]),
        },
    }
    RUTA_METRICAS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_METRICAS.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultado
