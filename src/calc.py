"""Spectrum calculation helpers for the pymultigrid CLI."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .dsm import DSM, SpectralLine
from .reader import HITRANReader

#from .multigrid_parallel2_cpu import (
#from .multigrid_parallel_cpu import (
from .multigrid import (
    calc_profiles_multigrid as calc_profiles_multigrid_serial,
    clear_grids,
    collapse_grid,
    create_multigrid_3,
    derive_multigrid_layout,
    final_interpolation_values as final_interpolation_values_serial,
    interpolation_chain,
)
from .multigrid_parallel_cpu import (
    calc_profiles_multigrid as calc_profiles_multigrid_parallel1,
)
from .multigrid_parallel2_cpu import (
    calc_profiles_multigrid as calc_profiles_multigrid_parallel2,
    final_interpolation_values as final_interpolation_values_parallel2,
    interpolation_chain as interpolation_chain_parallel2,
)

from .profiles.kuntz.voigt import (
    build_line_param_lookup,
    calc_profile_scalar,
    calc_params,
    get_indexes,
)

DEFAULT_MOLE_FRACTION = 400e-6
DEFAULT_LINE_CUTOFF_CM = 25.0
#DEFAULT_INTENSITY_THRESHOLD = 1e-30
DEFAULT_INTENSITY_THRESHOLD = 0.0
DEFAULT_MULTIGRID_RESOLUTION_COARSE = 30.0
DEFAULT_MULTIGRID_RESOLUTION_TARGET = 0.25
DEFAULT_MULTIGRID_T = 0.7
DEFAULT_NU_STEP = 0.01

MULTIGRID_METHODS = {
    "multigrid": calc_profiles_multigrid_serial,
    "multigrid_parallel_1": calc_profiles_multigrid_parallel1,
    "multigrid_parallel_2": calc_profiles_multigrid_parallel2,
}

INTERPOLATION_METHODS = {
    "multigrid": interpolation_chain,
    "multigrid_parallel_1": interpolation_chain,
    "multigrid_parallel_2": interpolation_chain_parallel2,
}

FINAL_INTERPOLATION_METHODS = {
    "multigrid": final_interpolation_values_serial,
    "multigrid_parallel_1": final_interpolation_values_serial,
    "multigrid_parallel_2": final_interpolation_values_parallel2,
}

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

    return nu_min, nu_max


def build_nu_grid(nu_min: float, nu_max: float, nu_step: float) -> np.ndarray:
    """Uniform grid including nu_max when it falls on the step (DSM legacy behaviour)."""
    return np.arange(nu_min, nu_max + nu_step, nu_step)


def build_output_nu_grid(nu_min: float, nu_max: float, nu_step: float) -> np.ndarray:
    """Uniform output grid: np.arange(nu_min, nu_max, nu_step)."""
    return np.arange(nu_min, nu_max, nu_step)


def save_two_column_spectrum(
    output_path: str,
    nu_grid: np.ndarray,
    values: np.ndarray,
    *,
    nu_step: Optional[float] = None,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if nu_step is not None:
        # Fixed-point wavenumbers make a uniform step (e.g. 0.01) easy to read.
        np.savetxt(path, np.column_stack([nu_grid, values]), fmt="%.8f %.8e")
    else:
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
    molec_ids: List[int],
    local_iso_ids: List[int],
    profile_centers: List[float],
    profile_intensities: List[float],
    db_paramss: np.ndarray,
    T: float,
    P: float,
    *,
    variant: str = "multigrid",
    abscoef: bool = False,
    self_fraction: float = 0.0,
    mole_fraction: float = DEFAULT_MOLE_FRACTION,
    line_cutoff_cm: float = DEFAULT_LINE_CUTOFF_CM,
    resolution_coarse: float = DEFAULT_MULTIGRID_RESOLUTION_COARSE,
    resolution_target: float = DEFAULT_MULTIGRID_RESOLUTION_TARGET,
    mg_t: float = DEFAULT_MULTIGRID_T,
    nu_out_step: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if variant not in MULTIGRID_METHODS:
        raise ValueError(
            f"Unknown multigrid variant {variant!r}; "
            f"expected one of {sorted(MULTIGRID_METHODS)}"
        )
    calc_profiles_multigrid = MULTIGRID_METHODS[variant]
    interpolation_chain = INTERPOLATION_METHODS[variant]
    final_interpolation_values = FINAL_INTERPOLATION_METHODS[variant]
    dsm = DSM()
    t0 = time.perf_counter()
    nu_start = nu_min
    nu_range = nu_max - nu_min
    grids, nu_steps, nu_delta, nsect_coarse, ngrids = create_multigrid_3(
        nu_range, resolution_coarse, resolution_target
    )
    radia = _build_multigrid_radia(ngrids, line_cutoff_cm, mg_t)

    print("Calculated radia:", radia)

    if len(profile_centers) == 0:
        if nu_out_step is None:
            nu_grid, sigma = collapse_grid(nu_start, nu_steps[0], grids[0], final=True)
        else:
            nu_grid = build_output_nu_grid(nu_min, nu_max, nu_out_step)
            sigma = np.zeros_like(nu_grid)
        elapsed_s = time.perf_counter() - t0
        print("Number of calls to profile func: 0")
        print(f"Calculation elapsed time: {elapsed_s:.3f} s")
        return nu_grid, sigma

    par_indices = get_indexes(HITRANReader.header)
    pair_index, partition_ratios_lut, doppler_factors_lut = build_line_param_lookup(
        molec_ids, local_iso_ids, T
    )
    P_self = P * self_fraction

    clear_grids(grids)
    t_grid0 = time.perf_counter()
    profile_call_count = calc_profiles_multigrid(
        calc_profile_scalar,
        calc_params,
        profile_centers,
        profile_intensities,
        db_paramss,
        par_indices,
        molec_ids,
        local_iso_ids,
        pair_index,
        partition_ratios_lut,
        doppler_factors_lut,
        T,
        P,
        P_self,
        nu_start,
        nu_steps,
        grids,
        radia,
        DEBUG=False,
        OUTPUT=False,
    )
    grid_elapsed_s = time.perf_counter() - t_grid0

    t_interp0 = time.perf_counter()
    interpolation_chain(grids, DEBUG=False)
    interp_elapsed_s = time.perf_counter() - t_interp0

    t_final0 = time.perf_counter()
    if nu_out_step is None:
        nu_grid, sigma = collapse_grid(nu_start, nu_steps[0], grids[0], final=True)
        final_stage_label = "Output grid collapse"
    else:
        nu_grid = build_output_nu_grid(nu_min, nu_max, nu_out_step)
        sigma = final_interpolation_values(
            nu_start,
            nu_steps[0],
            nu_grid,
            grids[0],
        )
        final_stage_label = "Final interpolation"
        print(
            f"Output grid: {len(nu_grid)} points, "
            f"step={nu_out_step} cm-1, "
            f"{nu_grid[0]:.8f}-{nu_grid[-1]:.8f} cm-1"
        )
    final_elapsed_s = time.perf_counter() - t_final0

    if abscoef:
        const = dsm.const
        n_total = (P * const.atm_to_pa) / (const.k_B_SI * T) / 1e6
        sigma = sigma * n_total * mole_fraction

    total_elapsed_s = time.perf_counter() - t0
    print(f"Number of calls to profile func: {profile_call_count}")
    print(f"Grid calculation elapsed time: {grid_elapsed_s:.3f} s")
    print(f"Interpolation chain elapsed time: {interp_elapsed_s:.3f} s")
    print(f"{final_stage_label} elapsed time: {final_elapsed_s:.3f} s")
    print(f"Total calculation elapsed time: {total_elapsed_s:.3f} s")
    
    #calc_profiles_multigrid.parallel_diagnostics(level=4)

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
        nu_min, nu_max = scan_par_file(str(par_path))
    else:
        nu_min, nu_max = nu_range
        _, _, = scan_par_file(str(par_path))

    step = DEFAULT_NU_STEP if nu_step is None else nu_step

    #lines = HITRANReader.read_par_file(
    #    str(par_path),
    #    wavenumber_min=nu_min,
    #    wavenumber_max=nu_max,
    #    intensity_threshold=DEFAULT_INTENSITY_THRESHOLD,
    #)
    #if not lines:
    #    raise RuntimeError(
    #        f"No spectral lines loaded from {par_path} "
    #        f"range {nu_min}-{nu_max} cm-1)."
    #    )
        
    molec_ids, local_iso_ids, profile_centers, profile_intensities, db_paramss = \
    HITRANReader.read_par_file(
        str(par_path),
        wavenumber_min=nu_min,
        wavenumber_max=nu_max,
        intensity_threshold=DEFAULT_INTENSITY_THRESHOLD,
    )
    if len(molec_ids) == 0:
        raise RuntimeError(
            f"No spectral lines loaded from {par_path} "
            f"range {nu_min}-{nu_max} cm-1)."
        )

    quantity = "absorption coefficient" if abscoef else "cross-section"
    if method in MULTIGRID_METHODS:
        nu_range = nu_max - nu_min
        nu_delta, nsect_coarse, ngrids = derive_multigrid_layout(
            nu_range, resolution_coarse, resolution_target
        )
        step_info = (
            f"step={nu_step} cm-1, "
            if nu_step is not None
            else "finest multigrid grid (no --step), "
        )
        print(
            f"Computing {quantity} ({method}): "
            f"{len(molec_ids)} lines, {nu_min:.2f}-{nu_max:.2f} cm-1, "
            f"{step_info}"
            f"resolution_coarse={resolution_coarse} cm-1, "
            f"resolution_target={resolution_target} cm-1, "
            f"nu_delta={nu_delta} cm-1, nsect_coarse={nsect_coarse}, ngrids={ngrids}, "
            f"multigrid T={mg_t} cm-1, minimal_cutoff={minimal_cutoff} cm-1, "
            f"temperature={temperature} K, P={pressure} atm, self fraction={self_fraction}"
        )
    else:
        print(
            f"Computing {quantity} ({method}): "
            f"{len(molec_ids)} lines, {nu_min:.2f}-{nu_max:.2f} cm-1, step {step} cm-1, "
            f"minimal_cutoff={minimal_cutoff} cm-1, "
            f"T={temperature} K, P={pressure} atm, self fraction={self_fraction}"
        )

    if method == "dsm":
        raise NotImplementedError(
            "DSM calculation with flat line arrays is not yet wired; use method='multigrid'."
        )
        # nu_grid = build_nu_grid(nu_min, nu_max, step)
        # values = calculate_spectrum_dsm(...)
    elif method in MULTIGRID_METHODS:
        nu_grid, values = calculate_spectrum_multigrid(
            nu_min,
            nu_max,
            molec_ids,
            local_iso_ids,
            profile_centers,
            profile_intensities,
            db_paramss,
            temperature,
            pressure,
            variant=method,
            abscoef=abscoef,
            self_fraction=self_fraction,
            line_cutoff_cm=minimal_cutoff,
            resolution_coarse=resolution_coarse,
            resolution_target=resolution_target,
            mg_t=mg_t,
            nu_out_step=nu_step,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    save_two_column_spectrum(
        output,
        nu_grid,
        values,
        nu_step=nu_step if method in MULTIGRID_METHODS else step,
    )
    print(f"Saved {len(nu_grid)} points to {output}")


def run_calculation_hapi(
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
    minimal_cutoff: float = DEFAULT_LINE_CUTOFF_CM,
) -> None:
    par_path = Path(par_file)
    if not par_path.is_file():
        raise FileNotFoundError(f"Input line list not found: {par_path}")

    if nu_range is None:
        nu_min, nu_max = scan_par_file(str(par_path))
    else:
        nu_min, nu_max = nu_range
        _, _, = scan_par_file(str(par_path))

    step = DEFAULT_NU_STEP if nu_step is None else nu_step
    
    import os
    import hapi as h
    
    filestem,ext = os.path.splitext(par_file); ext=ext[1:]
    h.storage2cache(filestem,ext=ext)
    
    if method=='hapi':
        abscoef = h.absorptionCoefficient_Voigt        
    elif method=='hapi2':
        import hapi2 as h2
        abscoef = h2.opacity.lbl.numba.absorptionCoefficient_Voigt
    else:
        raise Exception('unknown method:',method)
        
    wngrid = np.arange(nu_min,nu_max,step)
    
    nu_grid,values = abscoef(
        SourceTables = filestem,
        WavenumberGrid = wngrid,
        WavenumberWing = minimal_cutoff,
        Diluent = {'air':1-self_fraction,'self':self_fraction},
        Environment = {'T':temperature, 'p':pressure},
        HITRAN_units = not abscoef,
    )

    save_two_column_spectrum(
        output,
        nu_grid,
        values,
        nu_step=nu_step if method in MULTIGRID_METHODS else step,
    )
    print(f"Saved {len(nu_grid)} points to {output}")
