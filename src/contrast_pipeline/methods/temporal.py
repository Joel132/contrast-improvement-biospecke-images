from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import cupy as cp
except ImportError:  # CuPy es opcional
    cp = None


def temporal_fujii(stack: np.ndarray) -> np.ndarray:
    stack = stack.astype(np.float32, copy=False)
    if stack.shape[2] < 2:
        raise ValueError("Se requieren al menos dos cuadros para Fujii.")
    diff = np.abs(np.diff(stack, axis=2))
    summ = stack[..., 1:] + stack[..., :-1] + np.finfo(np.float32).eps
    return 200.0 * np.sum(diff / summ, axis=2) / (stack.shape[2] - 1)


def temporal_avd(stack: np.ndarray) -> np.ndarray:
    stack = stack.astype(np.float32, copy=False)
    if stack.shape[2] < 2:
        raise ValueError("Se requieren al menos dos cuadros para AVD.")
    return np.sum(np.abs(np.diff(stack, axis=2)), axis=2) / (stack.shape[2] - 1)


def temporal_std(stack: np.ndarray) -> np.ndarray:
    stack = stack.astype(np.float32, copy=False)
    return np.std(stack, axis=2, ddof=0)


def gpu_temporal_fujii(stack: "cp.ndarray") -> "cp.ndarray":
    if cp is None:
        raise RuntimeError("CuPy no está disponible en el entorno actual.")
    stack = stack.astype(cp.float32)
    if stack.shape[2] < 2:
        raise ValueError("Se requieren al menos dos cuadros para Fujii GPU.")
    diff = cp.abs(cp.diff(stack, axis=2))
    summ = stack[..., 1:] + stack[..., :-1] + cp.finfo(cp.float32).eps
    return 200.0 * diff.sum(axis=2) / (stack.shape[2] - 1)


def gpu_temporal_avd(stack: "cp.ndarray") -> "cp.ndarray":
    if cp is None:
        raise RuntimeError("CuPy no está disponible en el entorno actual.")
    stack = stack.astype(cp.float32)
    if stack.shape[2] < 2:
        raise ValueError("Se requieren al menos dos cuadros para AVD GPU.")
    diff = cp.abs(cp.diff(stack, axis=2))
    return diff.sum(axis=2) / (stack.shape[2] - 1)

