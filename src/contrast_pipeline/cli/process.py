from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

from .. import io, pipeline
from ..methods import registry


def parse_kv(arg: str) -> Dict[str, str]:
    if "=" not in arg:
        raise argparse.ArgumentTypeError("Usa el formato clave=valor para --param.")
    key, value = arg.split("=", maxsplit=1)
    return {key: value}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Procesa una secuencia de frames aplicando un método de mejora."
    )
    parser.add_argument("--input", required=True, type=Path, help="Carpeta con frames.")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Carpeta destino para los frames procesados.",
    )
    parser.add_argument(
        "--method",
        default="identity",
        help=f"Método a utilizar. Usa --list-methods para ver opciones (por defecto: identity).",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=[],
        type=parse_kv,
        help="Parámetros adicionales en formato clave=valor (repetible).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribe el directorio de salida si ya existe.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Desactiva la barra de progreso.",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="Muestra los métodos disponibles y termina.",
    )
    parser.add_argument(
        "--show-methods-json",
        action="store_true",
        help="Muestra información de métodos en formato JSON.",
    )
    return parser


def parse_params(values) -> Dict[str, str]:
    params: Dict[str, str] = {}
    for pair in values:
        params.update(pair)
    return params


def cast_param(value: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_methods or args.show_methods_json:
        data = {name: info for name, info in registry.method_help().items()}
        if args.show_methods_json:
            print(json.dumps(data, indent=2, ensure_ascii=False))
        else:
            for name, description in data.items():
                print(f"{name}: {description}")
        return

    params = {k: cast_param(v) for k, v in parse_params(args.param).items()}
    method = registry.build(args.method, **params)
    config = pipeline.ProcessConfig(
        source=io.SequencePaths(args.input, args.output, overwrite=args.overwrite),
        method=method,
        show_progress=not args.no_progress,
    )
    pipeline.run_sequence(config)


if __name__ == "__main__":
    main()
