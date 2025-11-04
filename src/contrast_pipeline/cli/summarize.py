from __future__ import annotations

import argparse
from pathlib import Path

from .. import io, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genera una imagen resumen a partir de una secuencia."
    )
    parser.add_argument("--input", required=True, type=Path, help="Carpeta con frames.")
    parser.add_argument("--output", type=Path, help="Archivo destino.")
    parser.add_argument(
        "--method",
        default="mean",
        help="Tipo de resumen a generar. Usa --list-methods para opciones.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Número máximo de frames a utilizar (útil para pruebas).",
    )
    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="Muestra los resúmenes disponibles y termina.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_methods:
        for name in summary.list_summaries():
            print(name)
        return

    if args.input is None or args.output is None:
        parser.error("--input y --output son obligatorios salvo cuando se usa --list-methods.")

    result = summary.build_summary(args.input, args.method, limit=args.limit)
    io.save_frame(result, args.output)


if __name__ == "__main__":
    main()
