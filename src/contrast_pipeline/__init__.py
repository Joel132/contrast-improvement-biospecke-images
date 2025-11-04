"""
Paquete principal para procesar secuencias speckle.

Incluye utilidades de IO, métodos de mejora, generación de resúmenes
y cálculo de métricas, así como funciones auxiliares usadas por la CLI.
"""

from . import io, metrics, pipeline, summary, methods

__all__ = [
    "io",
    "metrics",
    "pipeline",
    "summary",
    "methods",
]
