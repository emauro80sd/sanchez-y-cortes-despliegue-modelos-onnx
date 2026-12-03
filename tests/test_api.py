"""Pruebas de integración del servicio FastAPI (interfaz, API y registro de predicciones)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.conftest import CASOS_DEFINIDOS
from tests.test_preprocesamiento import png_base64


@pytest.fixture
def archivo_predicciones(tmp_path):
    return tmp_path / "predicciones_pruebas.txt"


@pytest.fixture
def cliente(monkeypatch, ruta_modelo, ruta_metadata, archivo_predicciones):
    monkeypatch.setenv("ENTORNO", "pruebas")
    monkeypatch.setenv("MODEL_PATH", str(ruta_modelo))
    monkeypatch.setenv("MODEL_METADATA_PATH", str(ruta_metadata))
    monkeypatch.setenv("PREDICCIONES_URI", str(archivo_predicciones))
    from app.main import app

    with TestClient(app) as c:
        yield c


def pixeles(datos_prueba, digito):
    x, _ = datos_prueba
    return x[CASOS_DEFINIDOS[digito]].astype(float).tolist()


def test_salud(cliente, config):
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json() == {
        "estado": "ok",
        "entorno": "pruebas",
        "modelo": f"mnist:{config['MODEL_VERSION']}",
        "version": config["MODEL_VERSION"],
    }


def test_info_describe_el_modelo(cliente, archivo_predicciones):
    info = cliente.get("/info").json()
    assert info["entrada"]["forma"][-2:] == [28, 28]
    assert info["metadata"]["sha256"]
    assert info["registro_predicciones"] == str(archivo_predicciones)


def test_pagina_principal(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    assert "Reconocimiento de dígitos" in r.text
    assert cliente.get("/static/app.js").status_code == 200


def test_predecir_con_pixeles(cliente, datos_prueba):
    r = cliente.post("/predecir", json={"pixeles": pixeles(datos_prueba, 7)})
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["prediccion"] == 7
    assert cuerpo["registrado"] is True
    assert len(cuerpo["probabilidades"]) == 10


def test_predecir_con_imagen_del_lienzo(cliente, datos_prueba):
    x, _ = datos_prueba
    imagen = png_base64(x[CASOS_DEFINIDOS[4]])
    r = cliente.post("/predecir", json={"imagen_base64": imagen, "origen": "web"})
    assert r.status_code == 200
    assert r.json()["prediccion"] == 4


def test_cada_prediccion_agrega_una_linea_al_txt(cliente, datos_prueba, archivo_predicciones):
    ids = []
    for digito in (1, 2, 3):
        r = cliente.post("/predecir", json={"pixeles": pixeles(datos_prueba, digito), "origen": "prueba"})
        ids.append(r.json()["id"])
    lineas = archivo_predicciones.read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 3
    for linea, id_prediccion, digito in zip(lineas, ids, (1, 2, 3)):
        assert f"id={id_prediccion}" in linea
        assert f"prediccion={digito}" in linea
        assert "entorno=pruebas" in linea and "origen=prueba" in linea


def test_endpoint_predicciones_devuelve_las_ultimas(cliente, datos_prueba):
    for digito in (5, 6):
        cliente.post("/predecir", json={"pixeles": pixeles(datos_prueba, digito)})
    texto = cliente.get("/predicciones", params={"n": 1}).text
    assert texto.count("\n") == 1 and "prediccion=6" in texto


@pytest.mark.parametrize(
    "cuerpo",
    [
        {},
        {"pixeles": [[0.0] * 28] * 28, "imagen_base64": "abc"},
        {"pixeles": [0.0] * 100},
        {"imagen_base64": "esto no es base64!!"},
        {"pixeles": [0.0] * 784, "origen": "con espacios"},
    ],
    ids=["vacia", "dos_imagenes", "tamano_incorrecto", "base64_invalido", "origen_invalido"],
)
def test_solicitudes_invalidas_responden_422(cliente, cuerpo, archivo_predicciones):
    assert cliente.post("/predecir", json=cuerpo).status_code == 422
    assert not archivo_predicciones.exists(), "una solicitud inválida no debe registrarse"


def test_falla_del_registro_no_impide_responder(cliente, datos_prueba, monkeypatch):
    def fallar(_linea):
        raise OSError("bucket no disponible")

    monkeypatch.setattr(cliente.app.state.registro, "agregar", fallar)
    r = cliente.post("/predecir", json={"pixeles": pixeles(datos_prueba, 0)})
    assert r.status_code == 200
    assert r.json()["registrado"] is False
