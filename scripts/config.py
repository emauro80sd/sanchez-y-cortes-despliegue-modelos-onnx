"""Lectura de config/modelo.env: la referencia al modelo y los umbrales de las pruebas."""

from __future__ import annotations

import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARCHIVO_CONFIG = RAIZ / "config" / "modelo.env"
ARTEFACTOS = RAIZ / "artefactos"  # descargas del bucket (ignorado por git)
REPORTES = RAIZ / "reportes"  # resultados de las pruebas (ignorado por git)

RUTA_MODELO = ARTEFACTOS / "model.onnx"
RUTA_METADATA = ARTEFACTOS / "metadata.json"
RUTA_DATOS = ARTEFACTOS / "mnist_test.npz"
RUTA_LINEA_BASE = ARTEFACTOS / "linea_base_prod.json"
RUTA_METRICAS = REPORTES / "metricas.json"


def cargar_config(archivo: Path = ARCHIVO_CONFIG) -> dict[str, str]:
    """Lee pares CLAVE=valor; una variable de entorno con el mismo nombre tiene prioridad."""
    valores: dict[str, str] = {}
    for linea in archivo.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue
        clave, _, valor = linea.partition("=")
        valores[clave.strip()] = valor.strip()
    for clave in valores:
        if os.getenv(clave):
            valores[clave] = os.environ[clave]

    registro = valores["MODEL_REGISTRY"].rstrip("/")
    version = valores["MODEL_VERSION"]
    valores["MODEL_URI"] = f"{registro}/{version}/model.onnx"
    valores["METADATA_URI"] = f"{registro}/{version}/metadata.json"
    valores["DESPLIEGUES_URI"] = valores["BASELINE_URI"].rsplit("/", 1)[0]
    return valores


def escribir_salida_github(**valores: str) -> None:
    """Expone valores como outputs del paso actual de GitHub Actions (si aplica)."""
    salida = os.getenv("GITHUB_OUTPUT")
    if not salida:
        return
    with open(salida, "a", encoding="utf-8") as archivo:
        for clave, valor in valores.items():
            archivo.write(f"{clave}={valor}\n")
