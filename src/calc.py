"""Spectrum calculation helpers for the pymultigrid CLI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .dsm import DSM, HITRANReader, MOLECULAR_MASSES, SpectralLine

from .multigrid_parallel_cpu import (
#from .multigrid import (
    calc_profiles_multigrid,
    clear_grids,
    collapse_grid,
    create_multigrid_3,
    derive_multigrid_layout,
    interpolation_chain,
)

from .profiles.kuntz.voigt import calc_profile_scalar

DEFAULT_MOLE_FRACTION = 400e-6
DEFAULT_LINE_CUTOFF_CM = 25.0
DEFAULT_INTENSITY_THRESHOLD = 1e-30
DEFAULT_MULTIGRID_RESOLUTION_COARSE = 30.0
DEFAULT_MULTIGRID_RESOLUTION_TARGET = 0.25
DEFAULT_MULTIGRID_T = 0.7
DEFAULT_NU_STEP = 0.01


def scan_par_file(file_path: str) -> Tuple[float, float, int]:
    """Return (nu_min, nu_max, dominant molecule_id) from a HITRAN .par file."""
    nu_min = float("inf")
    nu_max = float("-inf")
    mol_counts: dict[int, int] = {}

    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw in handle:
            if len(raw) < 15:
                continue
            try:
                mol_id = int(raw[0:2].strip())
                nu = float(raw[3:15].strip())
            except ValueError:
                continue
            nu_min = min(nu_min, nu)
            nu_max = max(nu_max, nu)
            mol_counts[mol_id] = mol_counts.get(mol_id, 0) + 1

    if not mol_counts:
        raise ValueError(f"No spectral lines found in {file_path}")

    molecule_id = max(mol_counts, key=mol_counts.get)
    return nu_min, nu_max, molecule_id


def build_nu_grid(nu_min: float, nu_max: float, nu_step: float) -> np.ndarray:
    return np.arange(nu_min, nu_max + nu_step, nu_step)


def save_two_column_spectrum(
    output_path: str,
    nu_grid: np.ndarray,
    values: np.ndarray,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.column_stack([nu_grid, values]), fmt="%.8e %.8e")


def _build_multigrid_radia(
    ngrids: int,
    line_cutoff_cm: float,
    mg_t: float = DEFAULT_MULTIGRID_T,
) -> np.ndarray:
    """Outer radii for each grid level; wing cutoff is included in the last radius."""
    radia = np.array([(2.0 ** i) * mg_t for i in range(ngrids)], dtype=np.float64)
    radia[-1] = max(radia[-1],line_cutoff_cm)
    return radia


def _voigt_line_parameters(
    dsm: DSM,
    lines: List[SpectralLine],
    T: float,
    P: float,
    self_broadening_fraction: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-line center, intensity S(T), and Voigt params [GammaD, GammaL, Delta]."""
    if not lines:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )

    const = dsm.const
    tips = dsm.tips
    P_self = P * self_broadening_fraction
    mol_id = lines[0].mol_id

    nu_arr = np.array([line.nu for line in lines])
    S_arr = np.array([line.S for line in lines])
    E_low_arr = np.array([line.E_low for line in lines])
    gamma_air_arr = np.array([line.gamma_air for line in lines])
    gamma_self_arr = np.array([line.gamma_self for line in lines])
    n_air_arr = np.array([line.n_air for line in lines])
    delta_air_arr = np.array([line.delta_air for line in lines])

    tips._calculate_tips_cache(T, lines)
    Q_T = np.array(
        [tips.tips_table[(line.mol_id, line.iso_id, T)] for line in lines]
    )
    T_ref = const.T_ref
    if T_ref == T:
        Q_ref = Q_T
    else:
        tips._calculate_tips_cache(T_ref, lines)
        Q_ref = np.array(
            [tips.tips_table[(line.mol_id, line.iso_id, T_ref)] for line in lines]
        )
    partition_ratio = Q_ref / Q_T

    nu_shifted = nu_arr + delta_air_arr * P
    boltz_ratio = (
        np.exp(-const.c2 * E_low_arr / T) / np.exp(-const.c2 * E_low_arr / T_ref)
    )
    c2_nu_T = const.c2 * nu_shifted / T
    c2_nu_r = const.c2 * nu_shifted / T_ref
    stim_T = np.where(c2_nu_T > 50.0, 1.0, 1.0 - np.exp(-c2_nu_T))
    stim_r = 1.0 - np.exp(-c2_nu_r)
    emiss_ratio = np.where(stim_r > 0.0, stim_T / stim_r, 1.0)
    S_T_arr = S_arr * partition_ratio * boltz_ratio * emiss_ratio

    M = MOLECULAR_MASSES.get(mol_id, 44.0)
    m = M / const.Na
    doppler_factor = np.sqrt(
        2.0 * const.k_B * T * np.log(2.0) / (m * const.c**2)
    )
    gamma_D_arr = nu_arr * doppler_factor

    pressure_term = gamma_air_arr * (P - P_self) + gamma_self_arr * P_self
    temp_factor = (const.T_ref / T) ** n_air_arr
    gamma_L_arr = pressure_term * temp_factor
    delta_arr = delta_air_arr * P

    valid = (S_T_arr > 0.0) & (np.maximum(gamma_D_arr, gamma_L_arr) > 0.0)
    centers = np.ascontiguousarray(nu_arr[valid], dtype=np.float64)
    intensities = np.ascontiguousarray(S_T_arr[valid], dtype=np.float64)
    paramss = np.ascontiguousarray(
        np.column_stack([gamma_D_arr[valid], gamma_L_arr[valid], delta_arr[valid]]),
        dtype=np.float64,
    )
    return centers, intensities, paramss


def calculate_spectrum_dsm(
    nu_grid: np.ndarray,
    lines: List[SpectralLine],
    T: float,
    P: float,
    *,
    abscoef: bool = False,
    self_fraction: float = 0.0,
    mole_fraction: float = DEFAULT_MOLE_FRACTION,
    line_cutoff_cm: float = DEFAULT_LINE_CUTOFF_CM,
) -> np.ndarray:
    dsm = DSM()
    t0 = time.perf_counter()
    if abscoef:
        values, profile_call_count = dsm.calculate_absorption_coefficient(
            nu_grid,
            lines,
            T,
            P,
            mole_fraction,
            self_broadening_fraction=self_fraction,
            line_cutoff_cm=line_cutoff_cm,
            wing_correction="none",
            return_profile_call_count=True,
        )
    else:
        values, profile_call_count = dsm.calculate_absorption_cross_section(
            nu_grid,
            lines,
            T,
            P,
            self_broadening_fraction=self_fraction,
            line_cutoff_cm=line_cutoff_cm,
            wing_correction="none",
            return_profile_call_count=True,
        )
    elapsed_s = time.perf_counter() - t0
    print(f"Number of calls to profile func: {profile_call_count}")
    print(f"Calculation elapsed time: {elapsed_s:.3f} s")
    return values


def calculate_spectrum_multigrid(
    nu_min: float,
    nu_max: float,
    lines: List[SpectralLine],
    T: float,
    P: float,
    *,
    abscoef: bool = False,
    self_fraction: float = 0.0,
    mole_fraction: float = DEFAULT_MOLE_FRACTION,
    line_cutoff_cm: float = DEFAULT_LINE_CUTOFF_CM,
    resolution_coarse: float = DEFAULT_MULTIGRID_RESOLUTION_COARSE,
    resolution_target: float = DEFAULT_MULTIGRID_RESOLUTION_TARGET,
    mg_t: float = DEFAULT_MULTIGRID_T,
) -> Tuple[np.ndarray, np.ndarray]:
    dsm = DSM()
    t0 = time.perf_counter()
    nu_start = nu_min
    nu_range = nu_max - nu_min
    grids, nu_steps, nu_delta, nsect_coarse, ngrids = create_multigrid_3(
        nu_range, resolution_coarse, resolution_target
    )
    radia = _build_multigrid_radia(ngrids, line_cutoff_cm, mg_t)

    print("Calculated radia:", radia)

    t = time.perf_counter()
    centers, intensities, paramss = _voigt_line_parameters(
        dsm, lines, T, P, self_broadening_fraction=self_fraction
    )
    elapsed_s = time.perf_counter() - t
    print(f"Parameter calculation elapsed time: {elapsed_s:.3f} s")

    if len(centers) == 0:
        nu_grid, sigma = collapse_grid(nu_start, nu_steps[0], grids[0], final=True)
        elapsed_s = time.perf_counter() - t0
        print("Number of calls to profile func: 0")
        print(f"Calculation elapsed time: {elapsed_s:.3f} s")
        return nu_grid, np.zeros_like(sigma)

    clear_grids(grids)
    profile_call_count = calc_profiles_multigrid(
        calc_profile_scalar,
        centers,
        intensities,
        paramss,
        nu_start,
        nu_steps,
        grids,
        radia,
        DEBUG=False,
        OUTPUT=False,
    )
    print(f"Number of calls to profile func: {profile_call_count}")

    interpolation_chain(grids, DEBUG=False)

    nu_grid, sigma = collapse_grid(nu_start, nu_steps[0], grids[0], final=True)

    if abscoef:
        const = dsm.const
        n_total = (P * const.atm_to_pa) / (const.k_B_SI * T) / 1e6
        sigma = sigma * n_total * mole_fraction

    elapsed_s = time.perf_counter() - t0
    print(f"Total calculation elapsed time: {elapsed_s:.3f} s")
    
    calc_profiles_multigrid.parallel_diagnostics(level=4)

    return nu_grid, sigma


def run_calculation(
    *,
    method: str,
    par_file: str,
    temperature: float,
    pressure: float,
    self_fraction: float,
    nu_range: Optional[Tuple[float, float]],
    nu_step: Optional[float],
    output: str,
    abscoef: bool,
    resolution_coarse: float = DEFAULT_MULTIGRID_RESOLUTION_COARSE,
    resolution_target: float = DEFAULT_MULTIGRID_RESOLUTION_TARGET,
    mg_t: float = DEFAULT_MULTIGRID_T,
    minimal_cutoff: float = DEFAULT_LINE_CUTOFF_CM,
) -> None:
    par_path = Path(par_file)
    if not par_path.is_file():
        raise FileNotFoundError(f"Input line list not found: {par_path}")

    if nu_range is None:
        nu_min, nu_max, molecule_id = scan_par_file(str(par_path))
    else:
        nu_min, nu_max = nu_range
        _, _, molecule_id = scan_par_file(str(par_path))

    step = DEFAULT_NU_STEP if nu_step is None else nu_step

    lines = HITRANReader.read_par_file(
        str(par_path),
        molecule_id=molecule_id,
        wavenumber_min=nu_min,
        wavenumber_max=nu_max,
        intensity_threshold=DEFAULT_INTENSITY_THRESHOLD,
    )
    if not lines:
        raise RuntimeError(
            f"No spectral lines loaded from {par_path} "
            f"(molecule_id={molecule_id}, range {nu_min}-{nu_max} cm-1)."
        )

    quantity = "absorption coefficient" if abscoef else "cross-section"
    if method == "multigrid":
        nu_range = nu_max - nu_min
        nu_delta, nsect_coarse, ngrids = derive_multigrid_layout(
            nu_range, resolution_coarse, resolution_target
        )
        print(
            f"Computing {quantity} ({method}): "
            f"{len(lines)} lines, {nu_min:.2f}-{nu_max:.2f} cm-1, "
            f"resolution_coarse={resolution_coarse} cm-1, "
            f"resolution_target={resolution_target} cm-1, "
            f"nu_delta={nu_delta} cm-1, nsect_coarse={nsect_coarse}, ngrids={ngrids}, "
            f"multigrid T={mg_t} cm-1, minimal_cutoff={minimal_cutoff} cm-1, "
            f"temperature={temperature} K, P={pressure} atm, self fraction={self_fraction}"
        )        
    else:
        print(
            f"Computing {quantity} ({method}): "
            f"{len(lines)} lines, {nu_min:.2f}-{nu_max:.2f} cm-1, step {step} cm-1, "
            f"minimal_cutoff={minimal_cutoff} cm-1, "
            f"T={temperature} K, P={pressure} atm, self fraction={self_fraction}"
        )

    if method == "dsm":
        nu_grid = build_nu_grid(nu_min, nu_max, step)
        values = calculate_spectrum_dsm(
            nu_grid,
            lines,
            temperature,
            pressure,
            abscoef=abscoef,
            self_fraction=self_fraction,
            line_cutoff_cm=minimal_cutoff,
        )
    elif method == "multigrid":
        nu_grid, values = calculate_spectrum_multigrid(
            nu_min,
            nu_max,
            lines,
            temperature,
            pressure,
            abscoef=abscoef,
            self_fraction=self_fraction,
            line_cutoff_cm=minimal_cutoff,
            resolution_coarse=resolution_coarse,
            resolution_target=resolution_target,
            mg_t=mg_t,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    save_two_column_spectrum(output, nu_grid, values)
    print(f"Saved {len(nu_grid)} points to {output}")
