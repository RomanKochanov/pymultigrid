"""Command line interface for pymultigrid."""

from __future__ import annotations

import argparse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pymultigrid")
    subparsers = parser.add_subparsers(dest="command")

    demo1 = subparsers.add_parser("demo1", help="Run basic DSM static demo.")
    demo1.add_argument("--par-file", default="CO2.par", help="Path to HITRAN .par file.")

    demo2 = subparsers.add_parser("demo2", help="Run DSM demo with T/P input fields.")
    demo2.add_argument("--par-file", default="CO2.par", help="Path to HITRAN .par file.")
    demo2.add_argument("--molecule-id", type=int, default=2)
    demo2.add_argument("--nu-min", type=float, default=2100.0)
    demo2.add_argument("--nu-max", type=float, default=2400.0)
    demo2.add_argument("--nu-resolution", type=float, default=0.01)
    demo2.add_argument("--temperature", type=float, default=296.0)
    demo2.add_argument("--pressure", type=float, default=1.0)
    demo2.add_argument("--mole-fraction", type=float, default=400e-6)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "demo1":
        from demo.dsm_demo_1 import example_basic_calculation

        example_basic_calculation(
            par_file=args.par_file,
        )
        return

    if args.command == "demo2":
        from demo.dsm_demo_2 import run_demo

        run_demo(
            par_file=args.par_file,
            molecule_id=args.molecule_id,
            nu_min=args.nu_min,
            nu_max=args.nu_max,
            nu_resolution=args.nu_resolution,
            temperature=args.temperature,
            pressure=args.pressure,
            mole_fraction=args.mole_fraction,
        )
        return

    parser.print_help()
