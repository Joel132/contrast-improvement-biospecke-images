from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

from .. import metrics


def _parse_metrics(value: str | None) -> List[str]:
    available = set(metrics.list_metrics())
    if not value:
        return sorted(available)
    result = [item.strip().lower() for item in value.split(",") if item.strip()]
    invalid = [name for name in result if name not in available]
    if invalid:
        raise ValueError(
            f"Métricas inválidas: {', '.join(invalid)}. "
            f"Disponibles: {', '.join(sorted(available))}."
        )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calcula métricas sobre una imagen individual o sobre pares original/procesado."
        )
    )
    parser.add_argument("--image", type=Path, help="Imagen sobre la cual calcular métricas.")
    parser.add_argument(
        "--processed",
        type=Path,
        help="Imagen procesada para comparar contra --reference.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Imagen de referencia al comparar.",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Directorio con la secuencia original.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        help="Directorio con la secuencia procesada.",
    )
    parser.add_argument(
        "--metrics",
        help="Lista separada por comas de métricas a calcular (por defecto: todas).",
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="Archivo destino (CSV o JSON) para guardar resultados.",
    )
    parser.add_argument(
        "--list-metrics",
        action="store_true",
        help="Muestra las métricas disponibles y termina.",
    )
    return parser


def _export_results(path: Path, data: Dict[str, Dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".json":
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    elif suffix == ".csv":
        with path.open("w", newline="") as csvfile:
            headers = ["item"] + sorted({k for entry in data.values() for k in entry.keys()})
            writer = csv.DictWriter(csvfile, fieldnames=headers)
            writer.writeheader()
            for key, values in data.items():
                row = {"item": key}
                row.update(values)
                writer.writerow(row)
    else:
        raise ValueError("El archivo de exportación debe ser .csv o .json.")


def _validate_args(args: argparse.Namespace) -> None:
    single = args.image is not None and args.reference_dir is None
    pair = args.processed is not None and args.reference is not None
    seq = args.processed_dir is not None and args.reference_dir is not None
    if args.list_metrics:
        return
    if seq:
        return
    if pair:
        return
    if single and args.reference is None and args.processed is None:
        return
    raise ValueError(
        "Debes indicar una imagen (--image), un par (--reference y --processed) "
        "o directorios completos (--reference-dir y --processed-dir)."
    )


def main(argv: List[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_metrics:
        for name in metrics.list_metrics():
            print(name)
        return

    _validate_args(args)
    metric_names = _parse_metrics(args.metrics)

    results: Dict[str, Dict[str, float]]
    if args.reference_dir and args.processed_dir:
        results = metrics.evaluate_sequences(
            reference_dir=args.reference_dir,
            processed_dir=args.processed_dir,
            metrics=metric_names,
        )
    elif args.reference and args.processed:
        value = metrics.evaluate_image(
            image_path=args.processed,
            metrics=metric_names,
            reference_path=args.reference,
        )
        results = {args.processed.name: value}
    else:
        value = metrics.evaluate_image(
            image_path=args.image,
            metrics=metric_names,
            reference_path=args.reference,
        )
        identifier = args.image.name if args.image else "result"
        results = {identifier: value}

    if args.export:
        _export_results(args.export, results)
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
