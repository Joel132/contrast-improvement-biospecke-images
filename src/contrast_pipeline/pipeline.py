from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

import numpy as np
from tqdm import tqdm

from . import io


FrameProcessor = Callable[[np.ndarray], np.ndarray]


@dataclass
class ProcessConfig:
    """Configuración para procesar una secuencia cuadro a cuadro."""

    source: io.SequencePaths
    method: FrameProcessor
    show_progress: bool = True


def run_sequence(config: ProcessConfig) -> None:
    io.ensure_empty_directory(config.source.output_dir, config.source.overwrite)
    frame_iter = config.source.iter_frames()
    iterator = _with_progress(frame_iter, config.show_progress, "Procesando")
    for frame_path in iterator:
        frame = io.load_frame(frame_path)
        result = config.method(frame)
        destination = config.source.output_dir / frame_path.name
        io.save_frame(result, destination)


def _with_progress(
    frames: Iterator[Path], enabled: bool, description: str
) -> Iterable[Path]:
    if not enabled:
        return frames
    return tqdm(frames, desc=description, unit="frame")

