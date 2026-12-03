"""Pruebas del preprocesamiento: dibujos del navegador y fotos → formato MNIST."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image

from app.preprocesamiento import imagen_desde_base64, normalizar_como_mnist
from tests.conftest import CASOS_DEFINIDOS


def png_base64(arreglo: np.ndarray, lado: int = 280, data_url: bool = True) -> str:
    """Simula el lienzo del navegador: la imagen ampliada a 280x280 y codificada en PNG."""
    imagen = Image.fromarray(np.asarray(arreglo, dtype=np.uint8)).resize((lado, lado), Image.Resampling.BILINEAR)
    bufer = io.BytesIO()
    imagen.save(bufer, format="PNG")
    texto = base64.b64encode(bufer.getvalue()).decode()
    return f"data:image/png;base64,{texto}" if data_url else texto


@pytest.mark.parametrize("digito, indice", sorted(CASOS_DEFINIDOS.items()), ids=lambda v: str(v))
def test_dibujo_ampliado_se_reconoce(modelo, datos_prueba, digito, indice):
    x, _ = datos_prueba
    imagen = imagen_desde_base64(png_base64(x[indice]))
    assert modelo.predecir(imagen).digito == digito


def test_fondo_blanco_se_invierte(modelo, datos_prueba):
    """Una foto con trazo oscuro sobre papel blanco se convierte a trazo blanco sobre negro."""
    x, _ = datos_prueba
    indice = CASOS_DEFINIDOS[3]
    imagen = imagen_desde_base64(png_base64(255 - x[indice], data_url=False))
    assert modelo.predecir(imagen).digito == 3


def test_resultado_en_formato_mnist(datos_prueba):
    x, _ = datos_prueba
    imagen = imagen_desde_base64(png_base64(x[CASOS_DEFINIDOS[0]]))
    assert imagen.shape == (28, 28)
    assert imagen.min() >= 0 and imagen.max() <= 255
    ys, xs = np.indices(imagen.shape)
    total = imagen.sum()
    centro = ((ys * imagen).sum() / total, (xs * imagen).sum() / total)
    assert centro == pytest.approx((14, 14), abs=1.5), "el dígito debe quedar centrado"


def test_lienzo_vacio_da_imagen_en_negro():
    assert not normalizar_como_mnist(np.zeros((280, 280))).any()


@pytest.mark.parametrize("texto", ["esto no es base64!!", base64.b64encode(b"no es una imagen").decode()])
def test_base64_invalido(texto):
    with pytest.raises(ValueError):
        imagen_desde_base64(texto)
