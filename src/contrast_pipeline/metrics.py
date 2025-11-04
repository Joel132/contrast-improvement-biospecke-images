from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, Mapping, Optional

import numpy as np
from skimage.filters import rank
from skimage.measure import shannon_entropy
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.morphology import square

from . import io


MetricFunction = Callable[[np.ndarray, Optional[np.ndarray]], float]


def entropy(image: np.ndarray, _: Optional[np.ndarray] = None) -> float:
    return float(shannon_entropy(image, base=2))


def ambe(image: np.ndarray, reference: Optional[np.ndarray]) -> float:
    if reference is None:
        raise ValueError("La métrica AMBE requiere una imagen de referencia.")
    return float(np.abs(reference.mean() - image.mean()))


def contrast_improvement_ratio(
    image: np.ndarray, reference: Optional[np.ndarray], window: int = 7
) -> float:
    if reference is None:
        raise ValueError("La métrica CIR requiere una imagen de referencia.")
    footprint = square(window)
    reference_entropy = rank.entropy(reference.astype(np.uint8), footprint)
    image_entropy = rank.entropy(image.astype(np.uint8), footprint)
    denom = np.mean(reference_entropy) + 1e-6
    return float(np.mean(image_entropy) / denom)


def spatial_frequency(image: np.ndarray, _: Optional[np.ndarray] = None) -> float:
    dx = np.diff(image, axis=1)
    dy = np.diff(image, axis=0)
    return float(np.sqrt(np.mean(dx ** 2) + np.mean(dy ** 2)))


def global_contrast(image: np.ndarray, _: Optional[np.ndarray] = None) -> float:
    return float(np.std(image))


def ssim(image: np.ndarray, reference: Optional[np.ndarray]) -> float:
    if reference is None:
        raise ValueError("SSIM requiere una imagen de referencia.")
    return float(
        structural_similarity(
            reference,
            image,
            data_range=float(image.max() - image.min() + 1e-6),
        )
    )


def psnr(image: np.ndarray, reference: Optional[np.ndarray]) -> float:
    if reference is None:
        raise ValueError("PSNR requiere una imagen de referencia.")
    ref = reference.astype(np.float64, copy=False)
    img = image.astype(np.float64, copy=False)
    mse = np.mean((ref - img) ** 2)
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


METRIC_REGISTRY: Mapping[str, MetricFunction] = {
    "entropy": entropy,
    "ambe": ambe,
    "cir": contrast_improvement_ratio,
    "contrast": global_contrast,
    "spatial-frequency": spatial_frequency,
    "ssim": ssim,
    "psnr": psnr,
}


def list_metrics() -> Iterable[str]:
    return sorted(METRIC_REGISTRY.keys())


@dataclass
class MetricResult:
    name: str
    value: float


def evaluate_image(
    image_path: Path,
    metrics: Iterable[str],
    reference_path: Path | None = None,
) -> Dict[str, float]:
    image = io.load_frame(image_path)
    reference = io.load_frame(reference_path) if reference_path else None
    results: Dict[str, float] = {}
    for metric in metrics:
        key = metric.lower()
        func = METRIC_REGISTRY.get(key)
        if func is None:
            raise KeyError(
                f"Métrica '{metric}' desconocida. "
                f"Disponibles: {', '.join(list_metrics())}"
            )
        results[key] = func(image, reference)
    return results


def evaluate_sequences(
    reference_dir: Path,
    processed_dir: Path,
    metrics: Iterable[str],
) -> Dict[str, Dict[str, float]]:
    metric_names = [name.lower() for name in metrics]
    unavailable = [name for name in metric_names if name not in METRIC_REGISTRY]
    if unavailable:
        raise KeyError(
            f"Métricas desconocidas: {', '.join(unavailable)}. "
            f"Disponibles: {', '.join(list_metrics())}"
        )

    refs = io.stack_from_directory(reference_dir)
    processed = io.stack_from_directory(processed_dir)
    if refs.shape != processed.shape:
        raise ValueError("Las secuencias deben tener la misma cantidad de cuadros.")

    results: Dict[str, Dict[str, float]] = {}
    for idx in range(refs.shape[2]):
        ref = refs[:, :, idx]
        proc = processed[:, :, idx]
        entry: Dict[str, float] = {}
        for name in metric_names:
            func = METRIC_REGISTRY[name]
            entry[name] = func(proc, ref)
        results[str(idx)] = entry
    return results
