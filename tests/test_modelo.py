"""Prueba 1 · El modelo responde con datos de entrada definidos."""

from __future__ import annotations

import numpy as np
import pytest

from app.modelo import CLASES
from scripts.almacenamiento import sha256
from tests.conftest import CASOS_DEFINIDOS


def test_contrato_de_entrada_y_salida(modelo):
    """El modelo recibe una imagen 28x28 de un canal y devuelve 10 puntajes."""
    assert modelo.forma_entrada[-3:] == [1, 28, 28]
    assert modelo.forma_salida[-1] == CLASES


@pytest.mark.parametrize("digito, indice", sorted(CASOS_DEFINIDOS.items()), ids=lambda v: str(v))
def test_reconoce_imagenes_definidas(modelo, datos_prueba, digito, indice):
    """Para cada dígito, una imagen fija del set de prueba se clasifica correctamente."""
    x, y = datos_prueba
    assert y[indice] == digito, "el dato definido no corresponde al dígito esperado"
    prediccion = modelo.predecir(x[indice])
    assert prediccion.digito == digito
    assert prediccion.confianza > 0.5


@pytest.mark.parametrize(
    "nombre, imagen",
    [
        ("en_blanco", np.zeros((28, 28))),
        ("saturada", np.full((28, 28), 255.0)),
        ("ruido", np.random.default_rng(7).uniform(0, 255, (28, 28))),
        ("vector_784", np.zeros(784)),
    ],
)
def test_responde_con_probabilidades_validas(modelo, nombre, imagen):
    """Con cualquier entrada válida responde un dígito y 10 probabilidades que suman 1."""
    prediccion = modelo.predecir(imagen)
    probabilidades = np.array(prediccion.probabilidades)
    assert 0 <= prediccion.digito <= 9
    assert probabilidades.shape == (CLASES,)
    assert np.all((probabilidades >= 0) & (probabilidades <= 1))
    assert probabilidades.sum() == pytest.approx(1.0, abs=1e-4)
    assert prediccion.confianza == pytest.approx(probabilidades.max(), abs=1e-6)


def test_prediccion_determinista(modelo, datos_prueba):
    """La misma entrada produce siempre la misma salida."""
    x, _ = datos_prueba
    assert modelo.predecir(x[0]) == modelo.predecir(x[0])


@pytest.mark.parametrize(
    "entrada",
    [np.zeros((10, 10)), np.full((28, 28), 300.0), np.full((28, 28), np.nan), "no es una imagen"],
    ids=["tamano_incorrecto", "fuera_de_rango", "nan", "texto"],
)
def test_rechaza_entradas_invalidas(modelo, entrada):
    with pytest.raises(ValueError):
        modelo.predecir(entrada)


def test_metadata_corresponde_al_modelo(modelo, config, ruta_modelo):
    """El archivo probado es la versión pedida en config/modelo.env y no está alterado."""
    assert modelo.version == config["MODEL_VERSION"]
    assert sha256(ruta_modelo) == modelo.metadata["sha256"]
