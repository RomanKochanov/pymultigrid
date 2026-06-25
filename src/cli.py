"""Command line interface for pymultigrid."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .calc import run_calculation


def _demo_names() -> list[str]:
    import demo

    demo_dir = Path(demo.__file__).resolve().parent
    return sorted(
        path.stem
        for path in demo_dir.glob("*.py")
        if path.stem != "__init__" and not path.stem.startswith("_")
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pymultigrid",
        description="Line-by-line molecular spectra (DSM and multigrid).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser(
        "demo",
        help="Launch a demo script (name without .py extension).",
    )
    demo_parser.add_argument(
        "name",
        metavar="DEMO",
        help=f"Demo name, e.g. dsm_demo_1. Available: {', '.join(_demo_names())}.",
    )

    calc_parser = subparsers.add_parser(
        "calc",
        help="Calculate cross-section or absorption coefficient and save to a file.",
    )
    calc_parser.add_argument(
        "-m",
        "--method",
        choices=("dsm", "multigrid"),
        default="dsm",
        help="Calculation method (default: dsm).",
    )
    calc_parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input HITRAN .par line list file.",
    )
    calc_parser.add_argument(
        "-t",
        "--temperature",
        type=float,
        default=296.0,
        help="Temperature in K (default: 296).",
    )
    calc_parser.add_argument(
        "-p",
        "--pressure",
        type=float,
        default=1.0,
        help="Pressure in atm (default: 1).",
    )
    calc_parser.add_argument(
        "-f",
        "--fraction",
        type=float,
        default=0.0,
        help="Mole fraction of self (default: 0).",
    )
    calc_parser.add_argument(
        "-r",
        "--range",
        nargs=2,
        type=float,
        metavar=("NU_MIN", "NU_MAX"),
        default=None,
        help="Wavenumber range in cm-1 (default: inferred from the input file).",
    )
    calc_parser.add_argument(
        "-s",
        "--step",
        type=float,
        default=None,
        help="Wavenumber step in cm-1 (default: 0.01).",
    )
    calc_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Two-column output file (wavenumber, value).",
    )
    calc_parser.add_argument(
        "-x",
        "--abscoef",
        action="store_true",
        help="Compute absorption coefficient instead of cross-section.",
    )
    calc_parser.add_argument(
        "--ngrids",
        type=int,
        default=8,
        help="Number of multigrid levels (default: 8).",
    )
    calc_parser.add_argument(
        "--nu-delta",
        type=float,
        default=300.0,
        dest="nu_delta",
        help="Multigrid wavenumber interval width in cm-1 (default: 300).",
    )
    calc_parser.add_argument(
        "--nsect-coarse",
        type=int,
        default=10,
        dest="nsect_coarse",
        help="Number of sections on the coarsest multigrid (default: 10).",
    )
    calc_parser.add_argument(
        "-T",
        "--multigrid-t",
        type=float,
        default=0.7,
        dest="mg_t",
        help="Multigrid base radius T in cm-1 (default: 0.7).",
    )

    return parser


def _run_demo(name: str) -> None:
    import demo

    demo_dir = Path(demo.__file__).resolve().parent
    script = demo_dir / f"{name}.py"
    if not script.is_file():
        available = _demo_names()
        raise SystemExit(
            f"Unknown demo {name!r}. Available demos: {', '.join(available)}"
        )
    subprocess.run([sys.executable, str(script)], check=True)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "demo":
        _run_demo(args.name)
        return

    if args.command == "calc":
        nu_range = tuple(args.range) if args.range is not None else None
        run_calculation(
            method=args.method,
            par_file=args.input,
            temperature=args.temperature,
            pressure=args.pressure,
            self_fraction=args.fraction,
            nu_range=nu_range,
            nu_step=args.step,
            output=args.output,
            abscoef=args.abscoef,
            ngrids=args.ngrids,
            nu_delta=args.nu_delta,
            nsect_coarse=args.nsect_coarse,
            mg_t=args.mg_t,
        )
        return

    parser.print_help()
