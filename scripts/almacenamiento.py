"""Lectura y escritura de artefactos en Azure Blob Storage (https://...) o en una ruta local.

Aceptar rutas locales permite probar los scripts sin nube; en el pipeline siempre
se usan URLs de Blob Storage y la credencial viene de la federación OIDC con GitHub.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

from app.nube import cliente_blob, es_blob_azure


def _ajustes(tipo: str | None):
    from azure.storage.blob import ContentSettings

    return ContentSettings(content_type=tipo) if tipo else None


def existe(uri: str) -> bool:
    return cliente_blob(uri).exists() if es_blob_azure(uri) else Path(uri).exists()


def descargar(uri: str, destino: Path) -> Path:
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    if es_blob_azure(uri):
        with open(destino, "wb") as archivo:
            cliente_blob(uri).download_blob().readinto(archivo)
    else:
        shutil.copyfile(uri, destino)
    return destino


def subir(origen: Path, uri: str, tipo: str | None = None) -> None:
    if es_blob_azure(uri):
        with open(origen, "rb") as archivo:
            cliente_blob(uri).upload_blob(archivo, overwrite=True, content_settings=_ajustes(tipo))
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origen, uri)


def escribir_texto(uri: str, texto: str, tipo: str = "application/json") -> None:
    if es_blob_azure(uri):
        cliente_blob(uri).upload_blob(texto.encode("utf-8"), overwrite=True, content_settings=_ajustes(tipo))
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        Path(uri).write_text(texto, encoding="utf-8")


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()
