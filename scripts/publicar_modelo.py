"""Publica una versión nueva del modelo en el registro de modelos (Blob Storage).

Cada versión queda en su propia carpeta y no se sobrescribe (registro inmutable):

    https://<cuenta>.blob.core.windows.net/mlops/modelos/mnist/<version>/model.onnx
    https://<cuenta>.blob.core.windows.net/mlops/modelos/mnist/<version>/metadata.json  ← SHA-256, origen...

Ejemplo:
    python -m scripts.publicar_modelo --onnx descargas/mnist-12-int8.onnx --version 2.0.0 \\
        --origen "ONNX Model Zoo · mnist-12-int8" \\
        --url-origen https://github.com/onnx/models/tree/main/validated/vision/classification/mnist \\
        --descripcion "CNN MNIST cuantizada a INT8 (opset 12)"

Después basta con cambiar MODEL_VERSION en config/modelo.env y hacer push.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import onnx
import onnxruntime as ort

from scripts import almacenamiento as alm
from scripts.config import cargar_config


def validar_contrato(ruta: Path) -> dict:
    """El modelo debe cargar en ONNX Runtime y respetar la entrada (1,1,28,28) y salida (1,10)."""
    sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
    entrada, salida = sesion.get_inputs()[0], sesion.get_outputs()[0]
    if list(entrada.shape)[-3:] != [1, 28, 28] or list(salida.shape)[-1] != 10:
        sys.exit(f"ERROR: contrato inesperado: entrada {entrada.shape}, salida {salida.shape}")
    modelo = onnx.load(str(ruta))
    return {
        "entrada": {"nombre": entrada.name, "forma": list(entrada.shape), "tipo": entrada.type},
        "salida": {"nombre": salida.name, "forma": list(salida.shape), "tipo": salida.type},
        "opset": max(o.version for o in modelo.opset_import if o.domain in ("", "ai.onnx")),
        "productor": f"{modelo.producer_name} {modelo.producer_version}".strip(),
    }


def main() -> None:
    config = cargar_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", required=True, type=Path, help="Archivo .onnx local")
    parser.add_argument("--version", required=True, help="Versión semántica, p. ej. 2.0.0")
    parser.add_argument("--origen", required=True, help="De dónde sale el modelo")
    parser.add_argument("--url-origen", default="")
    parser.add_argument("--descripcion", default="")
    parser.add_argument("--registro", default=config["MODEL_REGISTRY"], help="Carpeta del registro en el bucket")
    parser.add_argument("--forzar", action="store_true", help="Sobrescribir una versión existente")
    args = parser.parse_args()

    destino = f"{args.registro.rstrip('/')}/{args.version}"
    if alm.existe(f"{destino}/model.onnx") and not args.forzar:
        sys.exit(f"ERROR: la versión {args.version} ya existe en {destino}; las versiones no se sobrescriben")

    metadata = {
        "nombre": config["MODEL_NAME"],
        "version": args.version,
        "archivo": "model.onnx",
        "sha256": alm.sha256(args.onnx),
        "bytes": args.onnx.stat().st_size,
        "origen": args.origen,
        "url_origen": args.url_origen,
        "descripcion": args.descripcion,
        "preprocesamiento": "Imagen 28x28 en escala de grises, fondo negro y trazo blanco, píxeles 0-255 (sin normalizar)",
        **validar_contrato(args.onnx),
        "publicado": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    with tempfile.TemporaryDirectory() as carpeta:
        ruta_metadata = Path(carpeta) / "metadata.json"
        ruta_metadata.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        alm.subir(args.onnx, f"{destino}/model.onnx", "application/octet-stream")
        alm.subir(ruta_metadata, f"{destino}/metadata.json", "application/json")

    print(f"Publicado {metadata['nombre']}:{args.version} en {destino}")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
