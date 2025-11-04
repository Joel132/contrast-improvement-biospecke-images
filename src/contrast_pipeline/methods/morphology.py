from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.ndimage import (
    grey_closing,
    grey_dilation,
    grey_erosion,
    grey_opening,
    median_filter,
)
from skimage.morphology import disk, square

from . import registry

KernelShape = Literal["disk", "square"]


def _footprint(radius: int, shape: KernelShape) -> np.ndarray:
    if radius < 1:
        raise ValueError("El radio debe ser mayor o igual a 1.")
    if shape == "disk":
        return disk(radius)
    if shape == "square":
        return square(radius)
    raise ValueError(f"Forma de kernel no reconocida: {shape}")


@registry.register(
    "morphology-multiscale",
    "Top/Bottom-hat multiescala. Parámetros: iterations, min_radius, max_radius, shape, occo, weight_bright, weight_dark.",
)
def multiscale_morphology(
    iterations: int = 3,
    min_radius: int = 1,
    max_radius: int = 3,
    shape: KernelShape = "disk",
    occo: bool = False,
    weight_bright: float = 0.75,
    weight_dark: float = 0.25,
) -> registry.FrameProcessor:
    def _process(image: np.ndarray) -> np.ndarray:
        img = image.astype(np.float32, copy=False)
        h, w = img.shape
        accum = np.zeros((h, w, 4), dtype=np.float32)
        mth, mbh, msth, msbh = np.rollaxis(accum, -1)
        base = _footprint(min_radius, shape)
        if occo:
            img = 0.5 * grey_opening(grey_closing(img, footprint=base), footprint=base)
            img += 0.5 * grey_closing(grey_opening(img, footprint=base), footprint=base)

        last_top = np.zeros_like(img)
        last_bottom = np.zeros_like(img)
        for idx in range(iterations):
            small = _footprint(min_radius + idx, shape)
            large = _footprint(max_radius + idx, shape)
            bottom = np.maximum(
                grey_erosion(grey_dilation(img, footprint=small), footprint=large) - img,
                0.0,
            )
            top = np.maximum(
                img - grey_dilation(grey_erosion(img, footprint=small), footprint=large),
                0.0,
            )
            mth[:] = np.maximum(mth, top)
            mbh[:] = np.maximum(mbh, bottom)
            if idx > 0:
                msth[:] = np.maximum(msth, top - last_top)
                msbh[:] = np.maximum(msbh, bottom - last_bottom)
            last_top = top
            last_bottom = bottom

        enhanced = img + weight_bright * (mth + msth) - weight_dark * (mbh + msbh)
        return np.clip(enhanced, 0, 255)

    return _process


@registry.register(
    "median-multiscale",
    "Mediana iterativa acumulando top/bottom hat. Parámetros: iterations, radius, shape, weight_bright, weight_dark.",
)
def multiscale_median(
    iterations: int = 3,
    radius: int = 3,
    shape: KernelShape = "disk",
    weight_bright: float = 0.75,
    weight_dark: float = 0.25,
) -> registry.FrameProcessor:
    footprint = _footprint(radius, shape)

    def _process(image: np.ndarray) -> np.ndarray:
        img = image.astype(np.float32, copy=False)
        bright = np.zeros_like(img)
        dark = np.zeros_like(img)
        current = img
        for _ in range(iterations):
            filtered = median_filter(current, footprint=footprint)
            bright = np.maximum(bright, np.maximum(current - filtered, 0.0))
            dark = np.maximum(dark, np.maximum(filtered - current, 0.0))
            current = filtered
        enhanced = img + weight_bright * bright - weight_dark * dark
        return np.clip(enhanced, 0, 255)

    return _process

