"""Descarga del bucket el modelo ONNX, los datos de prueba y la línea base de producción.

Uso:
    python -m scripts.descargar_artefactos                  # todo (etapa test)
    python -m scripts.descargar_artefactos --solo-modelo    # etapa build
    python -m scripts.descargar_artefactos --solo-datos     # prueba de humo

Verifica la integridad del modelo: su SHA-256 debe coincidir con el de metadata.json
(y con --sha256-esperado, para garantizar que se construye el mismo modelo que se probó).
"""

from __future__ import annotations

import argparse
import json
import sys

from scripts import almacenamiento as alm
from scripts.config import (
    RUTA_DATOS,
    RUTA_LINEA_BASE,
    RUTA_METADATA,
    RUTA_MODELO,
    cargar_config,
    escribir_salida_github,
)


def descargar_modelo(config: dict, sha256_esperado: str | None) -> dict:
    print(f"Modelo      {config['MODEL_URI']}")
    alm.descargar(config["MODEL_URI"], RUTA_MODELO)
    alm.descargar(config["METADATA_URI"], RUTA_METADATA)
    metadata = json.loads(RUTA_METADATA.read_text(encoding="utf-8"))

    calculado = alm.sha256(RUTA_MODELO)
    if calculado != metadata["sha256"]:
        sys.exit(f"ERROR: el SHA-256 del modelo ({calculado}) no coincide con metadata.json ({metadata['sha256']})")
    if sha256_esperado and calculado != sha256_esperado:
        sys.exit(f"ERROR: el modelo descargado ({calculado}) no es el que pasó las pruebas ({sha256_esperado})")
    if metadata["version"] != config["MODEL_VERSION"]:
        sys.exit(f"ERROR: metadata.json dice versión {metadata['version']} y la config pide {config['MODEL_VERSION']}")

    print(f"            versión {metadata['version']} · {metadata.get('origen', '')} · sha256 {calculado[:12]}… ✓")
    escribir_salida_github(model_version=metadata["version"], model_sha256=calculado)
    return metadata


def descargar_datos(config: dict) -> None:
    print(f"Datos       {config['TEST_DATA_URI']}")
    alm.descargar(config["TEST_DATA_URI"], RUTA_DATOS)

    print(f"Línea base  {config['BASELINE_URI']}")
    if alm.existe(config["BASELINE_URI"]):
        alm.descargar(config["BASELINE_URI"], RUTA_LINEA_BASE)
        base = json.loads(RUTA_LINEA_BASE.read_text(encoding="utf-8"))
        print(f"            producción usa {base['modelo']} con accuracy {base['accuracy']:.4f}")
    else:
        RUTA_LINEA_BASE.unlink(missing_ok=True)
        print("            todavía no hay un modelo en producción (primer despliegue)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument("--solo-modelo", action="store_true", help="Descargar solo el modelo y su metadata")
    grupo.add_argument("--solo-datos", action="store_true", help="Descargar solo los datos de prueba y la línea base")
    parser.add_argument("--sha256-esperado", help="SHA-256 que debe tener el modelo descargado")
    args = parser.parse_args()

    config = cargar_config()
    if not args.solo_datos:
        descargar_modelo(config, args.sha256_esperado)
    if not args.solo_modelo:
        descargar_datos(config)


if __name__ == "__main__":
    main()
