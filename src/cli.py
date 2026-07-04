"""Command line interface for pymultigrid."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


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
        choices=("dsm", "multigrid", "multigrid_parallel_1", "multigrid_parallel_2", 
                 "hapi", "hapi2"),
        default="multigrid",
        help=(
            "Calculation method: multigrid (serial), multigrid_parallel_1 "
            "(shared grids + atomics), multigrid_parallel_2 (thread-private grids)."
        ),
    )
    calc_parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input line list file (HITRAN .par or HDF5 .h5/.hdf5).",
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
        "--resolution-coarse",
        type=float,
        default=30.0,
        dest="resolution_coarse",
        help="Coarsest multigrid section size in cm-1 (default: 30).",
    )
    calc_parser.add_argument(
        "--resolution-target",
        type=float,
        default=0.25,
        dest="resolution_target",
        help="Target finest multigrid section size in cm-1 (default: 0.25).",
    )
    calc_parser.add_argument(
        "-T",
        "--multigrid-t",
        type=float,
        default=0.7,
        dest="mg_t",
        help="Multigrid base radius T in cm-1 (default: 0.7).",
    )
    calc_parser.add_argument(
        "--minimal-cutoff",
        type=float,
        default=25.0,
        dest="minimal_cutoff",
        help="Line wing cutoff in cm-1 (default: 25).",
    )

    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert a HITRAN line list to a fast-read binary format.",
    )
    convert_parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input HITRAN .par line list file.",
    )
    convert_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output file path.",
    )
    convert_parser.add_argument(
        "--output-format",
        choices=("hdf5",),
        required=True,
        help="Target output format (currently: hdf5).",
    )
    convert_parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        dest="batch_size",
        help="Lines per write batch during conversion (default: 100000).",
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
        from .calc import run_calculation, run_calculation_hapi

        nu_range = tuple(args.range) if args.range is not None else None
        
        if args.method in ["dsm", "multigrid", "multigrid_parallel_1", "multigrid_parallel_2"]:
        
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
                resolution_coarse=args.resolution_coarse,
                resolution_target=args.resolution_target,
                mg_t=args.mg_t,
                minimal_cutoff=args.minimal_cutoff,
            )
            
        elif args.method in ["hapi", "hapi2"]:
            
            run_calculation_hapi(
                method=args.method,
                par_file=args.input,
                temperature=args.temperature,
                pressure=args.pressure,
                self_fraction=args.fraction,
                nu_range=nu_range,
                nu_step=args.step,
                output=args.output,
                abscoef=args.abscoef,
                minimal_cutoff=args.minimal_cutoff,
            )
            
        else:
            
            raise Exception('unknown method:',args.method)

        return

    if args.command == "convert":
        from .convert import DEFAULT_BATCH_SIZE, run_convert

        run_convert(
            input_path=args.input,
            output_path=args.output,
            output_format=args.output_format,
            batch_size=args.batch_size or DEFAULT_BATCH_SIZE,
        )
        return

    parser.print_help()
