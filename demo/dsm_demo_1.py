"""Basic DSM demo copied from legacy example."""

import matplotlib.pyplot as plt
import numpy as np

try:
    from pymultigrid.dsm import DSM, HITRANReader, print_dsm_banner
except ImportError:
    from src.dsm import DSM, HITRANReader, print_dsm_banner


def example_basic_calculation(par_file: str = "CO2.par"):
    print_dsm_banner()
    print("Example: CO2 Absorption Calculation")
    print("=" * 60)

    NU_MIN, NU_MAX = 0.0, 4000.0
    NU_RESOLUTION = 0.05
    T, P = 323.0, 1.0
    MOLE_FRACTION = 400e-6

    print(f"\n  Range      : {NU_MIN}-{NU_MAX} cm-1")
    print(f"  Resolution : {NU_RESOLUTION} cm-1")
    print(f"  T={T} K, P={P} atm, CO2={MOLE_FRACTION*1e6:.0f} ppm")

    nu_grid = np.arange(NU_MIN, NU_MAX + NU_RESOLUTION, NU_RESOLUTION)

    print("\nLoading spectral lines...")
    lines = HITRANReader.read_par_file(
        par_file,
        molecule_id=2,
        wavenumber_min=NU_MIN,
        wavenumber_max=NU_MAX,
        intensity_threshold=1e-30,
    )
    if not lines:
        print(f"No lines loaded -- check {par_file}")
        return

    dsm = DSM()
    print("\nComputing absorption coefficient...")
    alpha = dsm.calculate_absorption_coefficient(
        nu_grid,
        lines,
        T,
        P,
        MOLE_FRACTION,
        line_cutoff_cm=25.0,
        wing_correction="none",
    )

    print(f"\n  Max alpha : {alpha.max():.3e} cm-1")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(nu_grid, alpha, "b-", linewidth=0.6)
    ax.set_xlabel("Wavenumber (cm-1)")
    ax.set_ylabel("Absorption coefficient (cm-1)")
    ax.set_title("DSM v3: CO2 Absorption Coefficient")
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
    plt.tight_layout()
    plt.savefig("dsm_python_example.png", dpi=300)
    print("\n  Plot saved: dsm_python_example.png")
    plt.show()


if __name__ == "__main__":
    example_basic_calculation()
