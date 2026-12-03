"""Servicio web del modelo: interfaz para dibujar un dígito + API REST (FastAPI).

Rutas:
* ``GET  /``             Página para dibujar un dígito y ver la predicción.
* ``POST /predecir``     Predice el dígito y agrega una línea al TXT de predicciones del entorno.
* ``GET  /predicciones`` Últimas líneas del TXT de predicciones del entorno.
* ``GET  /info``         Entorno, versión del modelo, commit y destino del registro.
* ``GET  /salud``        Verificación de salud (la usa la prueba de humo del pipeline).
* ``GET  /docs``         Documentación interactiva de la API (Swagger).
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from app.modelo import ModeloONNX
from app.preprocesamiento import imagen_desde_base64
from app.registro import RegistroTexto, destino_predicciones, formatear_linea

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("servicio")

ESTATICOS = Path(__file__).parent / "static"


def _config() -> dict:
    return {
        "entorno": os.getenv("ENTORNO", "local"),
        "ruta_modelo": os.getenv("MODEL_PATH", "artefactos/model.onnx"),
        "ruta_metadata": os.getenv("MODEL_METADATA_PATH", "artefactos/metadata.json"),
        "commit": os.getenv("GIT_SHA", "local"),
    }


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    config = _config()
    app.state.config = config
    app.state.modelo = ModeloONNX(config["ruta_modelo"], config["ruta_metadata"])
    app.state.registro = RegistroTexto(destino_predicciones(config["entorno"]))
    log.info(
        "Modelo %s cargado en entorno %s; predicciones → %s",
        app.state.modelo.etiqueta,
        config["entorno"],
        app.state.registro.destino,
    )
    yield


app = FastAPI(
    title="Reconocimiento de dígitos · MNIST ONNX",
    description="Servicio del proyecto final de MLOps (despliegue automático de modelos ONNX).",
    version="1.0.0",
    lifespan=ciclo_de_vida,
)
app.mount("/static", StaticFiles(directory=ESTATICOS), name="static")


class SolicitudPrediccion(BaseModel):
    """Envíe **una** de las dos formas de imagen."""

    imagen_base64: str | None = Field(
        default=None,
        description="Imagen PNG/JPG en base64 (o data URL) con un dígito escrito a mano.",
    )
    pixeles: list[list[float]] | list[float] | None = Field(
        default=None,
        description="Imagen ya en formato MNIST: 28x28 (o 784) valores 0-255, fondo negro y trazo blanco.",
    )
    origen: str = Field(default="api", max_length=30, pattern=r"^[\w\-]+$", description="Quién hace la petición.")

    @model_validator(mode="after")
    def una_sola_imagen(self):
        if (self.imagen_base64 is None) == (self.pixeles is None):
            raise ValueError("Envíe exactamente uno de los campos: imagen_base64 o pixeles")
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [{"pixeles": [[0.0] * 28 for _ in range(28)], "origen": "api"}],
        }
    }


class RespuestaPrediccion(BaseModel):
    id: str
    fecha: str
    entorno: str
    modelo: str
    prediccion: int
    confianza: float
    probabilidades: list[float]
    latencia_ms: float
    registrado: bool = Field(description="True si la predicción quedó escrita en el TXT del entorno.")


@app.get("/", include_in_schema=False)
def inicio():
    return FileResponse(ESTATICOS / "index.html")


@app.post("/predecir", response_model=RespuestaPrediccion, tags=["modelo"])
def predecir(solicitud: SolicitudPrediccion, request: Request):
    estado = request.app.state
    inicio_ms = time.perf_counter()
    try:
        if solicitud.imagen_base64 is not None:
            imagen = imagen_desde_base64(solicitud.imagen_base64)
        else:
            imagen = solicitud.pixeles
        resultado = estado.modelo.predecir(imagen)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    latencia_ms = (time.perf_counter() - inicio_ms) * 1000

    ahora = datetime.now(timezone.utc)
    id_prediccion = uuid.uuid4().hex[:12]
    entorno = estado.config["entorno"]
    linea = formatear_linea(
        entorno=entorno,
        modelo=estado.modelo.etiqueta,
        prediccion=resultado.digito,
        confianza=resultado.confianza,
        latencia_ms=latencia_ms,
        origen=solicitud.origen,
        id_prediccion=id_prediccion,
        fecha=ahora,
    )
    registrado = True
    try:
        estado.registro.agregar(linea)
    except Exception:  # la predicción se entrega aunque falle el registro; el error queda en los logs
        log.exception("No se pudo registrar la predicción %s", id_prediccion)
        registrado = False

    return RespuestaPrediccion(
        id=id_prediccion,
        fecha=ahora.strftime("%Y-%m-%dT%H:%M:%SZ"),
        entorno=entorno,
        modelo=estado.modelo.etiqueta,
        prediccion=resultado.digito,
        confianza=round(resultado.confianza, 6),
        probabilidades=resultado.probabilidades,
        latencia_ms=round(latencia_ms, 2),
        registrado=registrado,
    )


@app.get("/predicciones", response_class=PlainTextResponse, tags=["monitoreo"])
def predicciones(request: Request, n: int = Query(default=20, ge=1, le=500)):
    """Últimas `n` líneas del archivo de predicciones de este entorno."""
    lineas = request.app.state.registro.ultimas(n)
    return "\n".join(lineas) + ("\n" if lineas else "")


@app.get("/info", tags=["monitoreo"])
def info(request: Request):
    estado = request.app.state
    modelo = estado.modelo
    return {
        "entorno": estado.config["entorno"],
        "modelo": modelo.etiqueta,
        "version": modelo.version,
        "metadata": modelo.metadata,
        "entrada": {"nombre": modelo.nombre_entrada, "forma": modelo.forma_entrada},
        "salida": {"forma": modelo.forma_salida},
        "commit": estado.config["commit"],
        "registro_predicciones": estado.registro.destino,
    }


@app.get("/salud", tags=["monitoreo"])
def salud(request: Request):
    estado = request.app.state
    return {
        "estado": "ok",
        "entorno": estado.config["entorno"],
        "modelo": estado.modelo.etiqueta,
        "version": estado.modelo.version,
    }
