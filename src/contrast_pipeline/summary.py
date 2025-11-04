from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from . import io
from .methods.temporal import temporal_avd, temporal_fujii


def mean_image(stack: np.ndarray) -> np.ndarray:
    return np.mean(stack, axis=2)


def sum_image(stack: np.ndarray) -> np.ndarray:
    return np.sum(stack, axis=2)


def max_image(stack: np.ndarray) -> np.ndarray:
    return np.max(stack, axis=2)


SUMMARY_REGISTRY: Mapping[str, callable] = {
    "mean": mean_image,
    "sum": sum_image,
    "max": max_image,
    "fujii": temporal_fujii,
    "avd": temporal_avd,
}


def list_summaries() -> list[str]:
    return sorted(SUMMARY_REGISTRY.keys())


def build_summary(
    input_dir: Path | str,
    summary_name: str,
    limit: int | None = None,
) -> np.ndarray:
    input_path = Path(input_dir)
    summary_name = summary_name.lower()
    if summary_name not in SUMMARY_REGISTRY:
        raise KeyError(
            f"Resumen desconocido '{summary_name}'. "
            f"Opciones disponibles: {', '.join(list_summaries())}."
        )
    stack = io.stack_from_directory(input_path, limit=limit)
    func = SUMMARY_REGISTRY[summary_name]
    result = func(stack)
    return np.clip(result, 0, 255)
