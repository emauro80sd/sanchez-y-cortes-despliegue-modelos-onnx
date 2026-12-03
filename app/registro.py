"""Registro de predicciones en archivos de texto (TXT), una línea por predicción.

En la nube cada entorno escribe en su propio archivo del almacenamiento:

    https://<cuenta>.blob.core.windows.net/mlops/predicciones/predicciones_dev.txt
    https://<cuenta>.blob.core.windows.net/mlops/predicciones/predicciones_prod.txt

Los archivos son *Append Blobs* de Azure: un tipo de blob pensado para bitácoras en el
que cada escritura agrega un bloque al final de forma atómica. Así, dos peticiones
simultáneas nunca se pisan y no hay que reescribir el archivo completo.

Sin almacenamiento configurado (desarrollo local y pruebas) se escribe en un archivo local.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.nube import cliente_blob, es_blob_azure

TIPO_TEXTO = "text/plain; charset=utf-8"


def destino_predicciones(entorno: str) -> str:
    """Ruta del archivo de predicciones según las variables de entorno."""
    if os.getenv("PREDICCIONES_URI"):
        return os.environ["PREDICCIONES_URI"]
    archivo = f"predicciones_{entorno}.txt"
    if os.getenv("ALMACENAMIENTO_URL"):
        return f"{os.environ['ALMACENAMIENTO_URL'].rstrip('/')}/predicciones/{archivo}"
    return str(Path("predicciones") / archivo)


def formatear_linea(
    *,
    entorno: str,
    modelo: str,
    prediccion: int,
    confianza: float,
    latencia_ms: float,
    origen: str,
    id_prediccion: str,
    fecha: datetime | None = None,
) -> str:
    fecha = fecha or datetime.now(timezone.utc)
    campos = [
        fecha.strftime("%Y-%m-%dT%H:%M:%SZ"),
        f"entorno={entorno}",
        f"modelo={modelo}",
        f"prediccion={prediccion}",
        f"confianza={confianza:.4f}",
        f"latencia_ms={latencia_ms:.2f}",
        f"origen={origen}",
        f"id={id_prediccion}",
    ]
    return " | ".join(campos)


class RegistroTexto:
    """Agrega líneas a un archivo de texto local o a un Append Blob de Azure."""

    def __init__(self, destino: str):
        self.destino = destino
        self._candado = threading.Lock()
        self._blob = cliente_blob(destino) if es_blob_azure(destino) else None

    @property
    def en_la_nube(self) -> bool:
        return self._blob is not None

    def agregar(self, linea: str) -> None:
        datos = (linea.rstrip("\n") + "\n").encode("utf-8")
        if self.en_la_nube:
            self._agregar_blob(datos)
            return
        with self._candado:
            ruta = Path(self.destino)
            ruta.parent.mkdir(parents=True, exist_ok=True)
            with ruta.open("ab") as archivo:
                archivo.write(datos)

    def _agregar_blob(self, datos: bytes) -> None:
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError, ResourceNotFoundError
        from azure.storage.blob import ContentSettings

        try:
            self._blob.append_block(datos)
        except ResourceNotFoundError:
            # Primera predicción del entorno: crear el Append Blob (si otro proceso lo
            # creó al mismo tiempo, la precondición falla y simplemente se agrega)
            try:
                self._blob.create_append_blob(
                    content_settings=ContentSettings(content_type=TIPO_TEXTO),
                    match_condition=MatchConditions.IfMissing,
                )
            except (ResourceExistsError, ResourceModifiedError):
                pass
            self._blob.append_block(datos)

    def leer(self) -> str:
        if self.en_la_nube:
            from azure.core.exceptions import ResourceNotFoundError

            try:
                return self._blob.download_blob().readall().decode("utf-8")
            except ResourceNotFoundError:
                return ""
        ruta = Path(self.destino)
        return ruta.read_text(encoding="utf-8") if ruta.exists() else ""

    def ultimas(self, n: int = 20) -> list[str]:
        lineas = [linea for linea in self.leer().splitlines() if linea.strip()]
        return lineas[-n:]
