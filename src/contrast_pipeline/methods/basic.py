from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from . import registry


@registry.register("identity", "Retorna los frames sin modificaciones.")
def identity() -> registry.FrameProcessor:
    def _identity(image: np.ndarray) -> np.ndarray:
        return image

    return _identity


@registry.register(
    "gaussian",
    "Filtro Gaussiano simple. Parámetros: kernel (ímpar), sigma.",
)
def gaussian(kernel: int = 5, sigma: float = 0.0) -> registry.FrameProcessor:
    if kernel % 2 == 0:
        raise ValueError("El tamaño del kernel debe ser impar.")

    def _gaussian(image: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma)

    return _gaussian


@registry.register(
    "median",
    "Filtro de mediana. Parámetro: kernel (ímpar).",
)
def median(kernel: int = 3) -> registry.FrameProcessor:
    if kernel % 2 == 0:
        raise ValueError("El tamaño del kernel debe ser impar.")

    def _median(image: np.ndarray) -> np.ndarray:
        return cv2.medianBlur(image.astype(np.uint8), kernel).astype(np.float32)

    return _median


@registry.register(
    "clahe",
    "Aplicación de CLAHE. Parámetros: clip_limit, tile_grid_size.",
)
def clahe(
    clip_limit: float = 2.5,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> registry.FrameProcessor:
    clahe_filter = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def _clahe(image: np.ndarray) -> np.ndarray:
        enhanced = clahe_filter.apply(image.astype(np.uint8))
        return enhanced.astype(np.float32)

    return _clahe


@registry.register(
    "he",
    "Equalización de histograma global con OpenCV.",
)
def equalize_hist() -> registry.FrameProcessor:
    def _equalize(image: np.ndarray) -> np.ndarray:
        return cv2.equalizeHist(image.astype(np.uint8)).astype(np.float32)

    return _equalize
