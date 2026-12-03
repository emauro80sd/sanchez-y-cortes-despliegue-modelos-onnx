"""Prueba de humo contra un servicio desplegado (o un contenedor local).

1. /salud responde con el entorno y la versión del modelo esperados.
2. /predecir reconoce una imagen de prueba (un 7 del set de prueba del bucket).
3. La predicción quedó registrada en el TXT del entorno (/predicciones).

    python -m scripts.prueba_humo --url https://... --entorno dev --version-esperada 2.0.0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

import numpy as np

from scripts.config import RUTA_DATOS


def pedir(url: str, datos: dict | None = None, intentos: int = 1) -> tuple[int, str]:
    cuerpo = json.dumps(datos).encode() if datos is not None else None
    solicitud = urllib.request.Request(url, data=cuerpo, headers={"Content-Type": "application/json"})
    for intento in range(1, intentos + 1):
        try:
            with urllib.request.urlopen(solicitud, timeout=30) as respuesta:
                return respuesta.status, respuesta.read().decode("utf-8")
        except OSError as error:  # URLError, conexión rechazada o reiniciada, tiempo agotado
            if intento == intentos:
                raise
            print(f"  intento {intento}: {error}; reintentando…")
            time.sleep(min(2 * intento, 10))
    raise RuntimeError("inalcanzable")


def verificar(condicion: bool, mensaje: str) -> None:
    print(("  ✓ " if condicion else "  ✗ ") + mensaje)
    if not condicion:
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--entorno", required=True)
    parser.add_argument("--version-esperada", required=True)
    parser.add_argument("--sin-datos", action="store_true", help="Usar una imagen en blanco (sin set de prueba)")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    print(f"Prueba de humo sobre {url}")
    _, texto = pedir(f"{url}/salud", intentos=10)
    salud = json.loads(texto)
    verificar(salud["estado"] == "ok", f"/salud responde ok ({salud['modelo']})")
    verificar(salud["entorno"] == args.entorno, f"entorno = {salud['entorno']}")
    verificar(salud["version"] == args.version_esperada, f"versión del modelo = {salud['version']}")

    if args.sin_datos:
        imagen, esperado = np.zeros((28, 28)), None
    else:
        datos = np.load(RUTA_DATOS)
        indice = int(np.flatnonzero(datos["y"] == 7)[0])
        imagen, esperado = datos["x"][indice], 7
    _, texto = pedir(f"{url}/predecir", {"pixeles": imagen.astype(float).tolist(), "origen": "prueba-humo"}, intentos=3)
    respuesta = json.loads(texto)
    if esperado is not None:
        verificar(respuesta["prediccion"] == esperado, f"/predecir reconoce un {esperado} (confianza {respuesta['confianza']:.3f})")
    else:
        verificar(0 <= respuesta["prediccion"] <= 9, f"/predecir responde un dígito ({respuesta['prediccion']})")
    verificar(respuesta["registrado"] is True, "la predicción se registró en el TXT")

    _, texto = pedir(f"{url}/predicciones?n=50")
    verificar(respuesta["id"] in texto, f"/predicciones contiene la línea id={respuesta['id']}")
    print("Prueba de humo superada.")


if __name__ == "__main__":
    main()
