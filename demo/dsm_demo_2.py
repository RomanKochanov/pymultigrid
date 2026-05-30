"""Interactive DSM demo using HITRAN .par line lists."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
import numpy as np

try:
    from pymultigrid.dsm import DSM, HITRANReader, print_dsm_banner
except ImportError:  # Support running directly from repository root.
    from src.dsm import DSM, HITRANReader, print_dsm_banner


def run_demo(
    par_file: str,
    molecule_id: int = 2,
    nu_min: float = 2100.0,
    nu_max: float = 2400.0,
    nu_resolution: float = 0.01,
    temperature: float = 296.0,
    pressure: float = 1.0,
    mole_fraction: float = 400e-6,
) -> None:
    """Run DSM plot with static input boxes for T and P."""
    print_dsm_banner()
    print("Interactive demo: CO2 absorption with DSM")

    par_path = Path(par_file)
    if not par_path.exists():
        raise FileNotFoundError(
            f"Line list not found: {par_path}. Pass path with --par-file."
        )

    nu_grid = np.arange(nu_min, nu_max + nu_resolution, nu_resolution)
    lines = HITRANReader.read_par_file(
        file_path=str(par_path),
        molecule_id=molecule_id,
        wavenumber_min=nu_min,
        wavenumber_max=nu_max,
        intensity_threshold=1e-30,
    )
    if not lines:
        raise RuntimeError("No spectral lines loaded for selected settings.")

    dsm = DSM()

    def compute_alpha(temp: float, pres: float) -> np.ndarray:
        return dsm.calculate_absorption_coefficient(
            nu_grid=nu_grid,
            lines=lines,
            T=temp,
            P=pres,
            mole_fraction=mole_fraction,
            line_cutoff_cm=25.0,
            wing_correction="none",
        )

    alpha = compute_alpha(temperature, pressure)

    fig, ax = plt.subplots(figsize=(12, 6))
    plt.subplots_adjust(left=0.1, bottom=0.26)
    (line_plot,) = ax.plot(nu_grid, alpha, color="tab:blue", linewidth=0.8)
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("Absorption coefficient (cm-1)")
    ax.set_title("DSM CO2 Absorption (interactive)")
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    t_ax = fig.add_axes([0.12, 0.14, 0.2, 0.05])
    p_ax = fig.add_axes([0.37, 0.14, 0.2, 0.05])
    update_ax = fig.add_axes([0.62, 0.135, 0.14, 0.06])
    reset_ax = fig.add_axes([0.79, 0.135, 0.14, 0.06])

    temp_input = TextBox(t_ax, "T [K]", initial=f"{temperature:.1f}")
    pressure_input = TextBox(p_ax, "P [atm]", initial=f"{pressure:.3f}")
    update_button = Button(update_ax, "Update")
    reset_button = Button(reset_ax, "Reset")

    def _apply_values(temp: float, pres: float) -> None:
        updated = compute_alpha(temp, pres)
        line_plot.set_ydata(updated)
        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw_idle()

    def _update(_event: object) -> None:
        try:
            new_t = float(temp_input.text)
            new_p = float(pressure_input.text)
        except ValueError:
            print("Invalid input: T and P must be numeric.")
            return
        if new_t <= 0.0 or new_p <= 0.0:
            print("Invalid input: T and P must be positive.")
            return
        _apply_values(new_t, new_p)

    def _reset(_event: object) -> None:
        temp_input.set_val(f"{temperature:.1f}")
        pressure_input.set_val(f"{pressure:.3f}")
        _apply_values(float(temperature), float(pressure))

    update_button.on_clicked(_update)
    reset_button.on_clicked(_reset)

    plt.show()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DSM HITRAN demo with static T/P input boxes."
    )
    parser.add_argument(
        "--par-file",
        default="CO2.par",
        help="Path to HITRAN .par line list (default: CO2.par).",
    )
    parser.add_argument("--molecule-id", type=int, default=2)
    parser.add_argument("--nu-min", type=float, default=2100.0)
    parser.add_argument("--nu-max", type=float, default=2400.0)
    parser.add_argument("--nu-resolution", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=296.0)
    parser.add_argument("--pressure", type=float, default=1.0)
    parser.add_argument("--mole-fraction", type=float, default=400e-6)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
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


if __name__ == "__main__":
    main()
