"""Prueba 2 · No hay un cambio significativo en las métricas del modelo.

Se evalúa el modelo candidato con las 10.000 imágenes de prueba descargadas del bucket y:
* su accuracy no puede ser menor que un mínimo absoluto (MIN_ACCURACY);
* no puede caer más de MAX_DEGRADACION frente al modelo que hoy está en producción;
* ningún dígito puede quedar con un recall menor que MIN_RECALL_CLASE.
Los umbrales están en config/modelo.env.
"""

from __future__ import annotations

import pytest


def test_accuracy_minima(metricas, config):
    minimo = float(config["MIN_ACCURACY"])
    assert metricas["accuracy"] >= minimo, f"accuracy {metricas['accuracy']:.4f} < {minimo}"


def test_sin_degradacion_frente_a_produccion(metricas, linea_base, config):
    if linea_base is None:
        pytest.skip("Todavía no hay un modelo en producción con el cual comparar (primer despliegue)")
    tolerancia = float(config["MAX_DEGRADACION"])
    limite = linea_base["accuracy"] - tolerancia
    assert metricas["accuracy"] >= limite, (
        f"accuracy {metricas['accuracy']:.4f} cae más de {tolerancia} frente a producción "
        f"({linea_base['modelo']} = {linea_base['accuracy']:.4f})"
    )


def test_recall_minimo_por_digito(metricas, config):
    minimo = float(config["MIN_RECALL_CLASE"])
    bajos = {d: round(r, 4) for d, r in metricas["recall_por_clase"].items() if r < minimo}
    assert not bajos, f"dígitos con recall menor que {minimo}: {bajos}"
