from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping, MutableMapping

import numpy as np


FrameProcessor = Callable[[np.ndarray], np.ndarray]
Factory = Callable[..., FrameProcessor]


@dataclass(frozen=True)
class MethodSpec:
    name: str
    factory: Factory
    description: str


_REGISTRY: MutableMapping[str, MethodSpec] = {}


def register(name: str, description: str) -> Callable[[Factory], Factory]:
    """Registra un nuevo método en el catálogo global."""

    def decorator(factory: Factory) -> Factory:
        key = name.lower()
        if key in _REGISTRY:
            raise ValueError(f"El método '{name}' ya está registrado.")
        _REGISTRY[key] = MethodSpec(name=key, factory=factory, description=description)
        return factory

    return decorator


def list_methods() -> Iterable[str]:
    return sorted(_REGISTRY.keys())


def method_help() -> Mapping[str, str]:
    return {name: spec.description for name, spec in _REGISTRY.items()}


def build(name: str, **kwargs) -> FrameProcessor:
    key = name.lower()
    spec = _REGISTRY.get(key)
    if spec is None:
        raise KeyError(
            f"Método '{name}' no encontrado. "
            f"Disponibles: {', '.join(list_methods())}"
        )
    return spec.factory(**kwargs)

