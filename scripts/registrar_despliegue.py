"""Deja constancia de un despliegue exitoso en el bucket.

* ``despliegues/<entorno>.json``: qué modelo atiende hoy cada endpoint y con qué métricas.
  El de prod es la línea base contra la que se compara el próximo modelo en la etapa test.
* ``despliegues/historial.txt``: una línea por despliegue (trazabilidad).

    python -m scripts.registrar_despliegue --entorno dev --url https://... --imagen ...:tag
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

from app.registro import RegistroTexto
from scripts import almacenamiento as alm
from scripts.config import RUTA_METRICAS, cargar_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entorno", required=True, choices=["dev", "prod"])
    parser.add_argument("--url", required=True)
    parser.add_argument("--imagen", required=True)
    parser.add_argument("--revision", default="")
    args = parser.parse_args()

    config = cargar_config()
    metricas = json.loads(RUTA_METRICAS.read_text(encoding="utf-8"))
    fecha = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    repositorio = os.getenv("GITHUB_REPOSITORY", "")
    ejecucion = f"{os.getenv('GITHUB_SERVER_URL', 'https://github.com')}/{repositorio}/actions/runs/{os.getenv('GITHUB_RUN_ID', '')}"

    registro = {
        "entorno": args.entorno,
        "url": args.url,
        "modelo": metricas["modelo"],
        "version": metricas["version"],
        "sha256": metricas["sha256"],
        "accuracy": metricas["accuracy"],
        "recall_min": metricas["recall_min"],
        "imagen": args.imagen,
        "revision": args.revision,
        "commit": os.getenv("GITHUB_SHA", "local"),
        "ejecucion": ejecucion if repositorio else "",
        "fecha": fecha,
    }
    destino = config["DESPLIEGUES_URI"]
    alm.escribir_texto(f"{destino}/{args.entorno}.json", json.dumps(registro, indent=2, ensure_ascii=False))
    RegistroTexto(f"{destino}/historial.txt").agregar(
        f"{fecha} | entorno={args.entorno} | modelo={registro['modelo']} | accuracy={registro['accuracy']:.4f}"
        f" | commit={registro['commit'][:7]} | imagen={args.imagen}"
    )
    print(json.dumps(registro, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
