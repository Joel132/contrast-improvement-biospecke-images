from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List

import cv2
import numpy as np


IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")


def _is_numeric_frame(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES
        and path.stem.isdecimal()
    )


@dataclass(frozen=True)
class SequencePaths:
    """Contenedor de rutas para secuencias de cuadros."""

    input_dir: Path
    output_dir: Path
    overwrite: bool = False

    def iter_frames(self) -> Iterator[Path]:
        frames = _collect_numeric_frames(self.input_dir)
        if not frames:
            raise FileNotFoundError(
                f"No se encontraron imágenes numéricas en {self.input_dir}"
            )
        return iter(frames)


def _collect_numeric_frames(root: Path) -> List[Path]:
    if not root.exists():
        raise FileNotFoundError(f"La carpeta {root} no existe.")
    return sorted(
        (path for path in root.iterdir() if _is_numeric_frame(path)),
        key=lambda p: int(p.stem),
    )


def load_frame(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise IOError(f"No se pudo leer la imagen {path}")
    return image.astype(np.float32, copy=False)


def save_frame(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), np.clip(image, 0, 255).astype(np.uint8))
    if not ok:
        raise IOError(f"No se pudo guardar la imagen {path}")


def stack_from_directory(directory: Path, limit: int | None = None) -> np.ndarray:
    frames = _collect_numeric_frames(directory)
    if limit is not None:
        frames = frames[:limit]
    if not frames:
        raise FileNotFoundError(
            f"No se encontraron imágenes numéricas en {directory}"
        )
    stack = [load_frame(frame) for frame in frames]
    return np.stack(stack, axis=2)


def ensure_empty_directory(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"La carpeta de salida {path} no está vacía. "
            "Usa --overwrite para continuar de todos modos."
        )
    path.mkdir(parents=True, exist_ok=True)

