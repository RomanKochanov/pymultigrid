"""Numba-compiled Voigt spectral line profile implementation."""

import math

import numpy as np
from numba import float64, int32, njit, uint32
from numba.types import Tuple

from ..constants import T_ref, c, c2, k_B, Na
from ...utils import tips
from ...utils.iso import ISO

_MAX_MOLEC_ID = 0
_MAX_LOCAL_ISO_ID = 0
for _m, _i in ISO:
    if _m > _MAX_MOLEC_ID:
        _MAX_MOLEC_ID = _m
    if _i > _MAX_LOCAL_ISO_ID:
        _MAX_LOCAL_ISO_ID = _i
MAX_MOLEC_ID = _MAX_MOLEC_ID
MAX_LOCAL_ISO_ID = _MAX_LOCAL_ISO_ID

NUMBA_FASTMATH = True
NUMBA_CACHE = True

PI = np.float64(np.pi)
SQRT_PI = np.float64(np.sqrt(np.pi))
SQLN2 = np.float64(np.sqrt(np.log(2.0)))

U_ASYM = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0], dtype=np.float64)
W_ASYM = np.array(
    [-0.688, 0.2667, 0.6338, 0.4405, 0.2529, 0.1601, 0.1131, 0.0853, 0.068],
    dtype=np.float64,
)

@njit(float64(float64, float64, float64), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def lorentz(x, lor_hwhm, line_intensity):
    """Lorentzian line shape."""
    return lor_hwhm / (PI * (x * x + lor_hwhm * lor_hwhm)) * line_intensity

@njit(float64(float64, float64, float64), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def doppler(x, dop_hwhm, line_intensity):
    """Doppler (Gaussian) line shape."""
    return (
        SQLN2
        / (SQRT_PI * dop_hwhm)
        * math.exp(-((x / dop_hwhm) ** 2) * math.log(2.0))
        * line_intensity
    )

@njit(float64(float64, float64, float64, float64), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def voigt_asymptotic1(x, lor_hwhm, vx, line_intensity):
    """Lorentz-leading asymptotic correction for Voigt profile."""
    return lorentz(x, lor_hwhm, line_intensity) * (1.0 + 1.5 / (vx * vx))

@njit(float64(float64, float64, float64, float64, float64), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def voigt_asymptotic2(x, lor_hwhm, vx, dop_hwhm, line_intensity):
    """Doppler + Lorentz with asymptotic correction."""
    i = int(vx / 0.5 - 1.00001)
    f = 2.0 * (W_ASYM[i] * (U_ASYM[i + 1] - vx) + W_ASYM[i + 1] * (vx - U_ASYM[i]))
    return doppler(x, dop_hwhm, line_intensity) + (
        lor_hwhm / (PI * x * x) * (1.0 + f)
    ) * line_intensity

@njit(float64(float64, float64, float64, float64), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def voigt(x, dop_hwhm, lor_hwhm, line_intensity):
    """
    Thread-safe Voigt profile based on the Humlicek-Kuntz method.

    Parameters are equivalent to the Fortran implementation, except chi-correction
    arguments were removed and replaced with plain Lorentzian behavior.
    
    Calculates profile value on a scalar wavenumber.
    """
    vx = abs(SQLN2 * x / dop_hwhm)
    vy = SQLN2 * lor_hwhm / dop_hwhm

    if vx >= 15.0:
        return lorentz(x, lor_hwhm, line_intensity)

    vx_squared = vx * vx

    if vx + vy >= 15.0:
        y1 = vy
        y_sq = y1 * y1
        a1 = (0.2820948 + 0.5641896 * y_sq) * y1
        b1 = 0.5641896 * y1
        a2 = 0.25 + y_sq + y_sq * y_sq
        b2 = y_sq + y_sq - 1.0
        return (
            (a1 + b1 * vx_squared)
            / (a2 + b2 * vx_squared + vx_squared * vx_squared)
            / SQRT_PI
            / (dop_hwhm / SQLN2)
            * line_intensity
        )

    if vx + vy >= 5.5:
        y2 = vy
        y_sq = y2 * y2
        a3 = y2 * (((0.56419 * y_sq + 3.10304) * y_sq + 4.65456) * y_sq + 1.05786)
        b3 = y2 * ((1.69257 * y_sq + 0.56419) * y_sq + 2.962)
        c3 = y2 * (1.69257 * y_sq - 2.53885)
        d3 = y2 * 0.56419
        a4 = (((y_sq + 6.0) * y_sq + 10.5) * y_sq + 4.5) * y_sq + 0.5625
        b4 = ((4.0 * y_sq + 6.0) * y_sq + 9.0) * y_sq - 4.5
        c4 = 10.5 + 6.0 * (y_sq - 1.0) * y_sq
        d4 = 4.0 * y_sq - 6.0
        return (
            (((d3 * vx_squared + c3) * vx_squared + b3) * vx_squared + a3)
            / ((((vx_squared + d4) * vx_squared + c4) * vx_squared + b4) * vx_squared + a4)
            / SQRT_PI
            / (dop_hwhm / SQLN2)
            * line_intensity
        )

    if vx <= 1.0 or vy >= 0.02:
        y3 = vy
        a5 = (
            ((((((((0.564224 * y3 + 7.55895) * y3 + 49.5213) * y3 + 204.510) * y3 + 581.746) * y3 + 1174.8) * y3 + 1678.33) * y3 + 1629.76) * y3 + 973.778) * y3
            + 272.102
        )
        b5 = (
            ((((((2.25689 * y3 + 22.6778) * y3 + 100.705) * y3 + 247.198) * y3 + 336.364) * y3 + 220.843) * y3 - 2.34403) * y3
            - 60.5644
        )
        c5 = ((((3.38534 * y3 + 22.6798) * y3 + 52.8454) * y3 + 42.5683) * y3 + 18.546) * y3 + 4.58029
        d5 = ((2.25689 * y3 + 7.56186) * y3 + 1.66203) * y3 - 0.128922
        e5 = 0.971457e-3 + 0.564224 * y3
        a6 = (
            (((((((((y3 + 13.3988) * y3 + 88.2674) * y3 + 369.199) * y3 + 1074.41) * y3 + 2256.98) * y3 + 3447.63) * y3 + 3764.97) * y3 + 2802.87) * y3 + 1280.83) * y3
            + 272.102
        )
        b6 = (
            (((((((5.0 * y3 + 53.5952) * y3 + 266.299) * y3 + 793.427) * y3 + 1549.68) * y3 + 2037.31) * y3 + 1758.34) * y3 + 902.306) * y3
            + 211.678
        )
        c6 = (((((10.0 * y3 + 80.3928) * y3 + 269.292) * y3 + 479.258) * y3 + 497.302) * y3 + 308.186) * y3 + 78.866
        d6 = (((10.0 * y3 + 53.5952) * y3 + 92.7586) * y3 + 55.0293) * y3 + 22.0353
        e6 = (5.0 * y3 + 13.3988) * y3 + 1.49645
        return (
            ((((e5 * vx_squared + d5) * vx_squared + c5) * vx_squared + b5) * vx_squared + a5)
            / (((((vx_squared + e6) * vx_squared + d6) * vx_squared + c6) * vx_squared + b6) * vx_squared + a6)
            / SQRT_PI
            / (dop_hwhm / SQLN2)
            * line_intensity
        )

    if vx > 5.0:
        return voigt_asymptotic1(x, lor_hwhm, vx, line_intensity)
    if vx > math.sqrt(1.4):
        return voigt_asymptotic2(x, lor_hwhm, vx, dop_hwhm, line_intensity)
    return doppler(x, dop_hwhm, line_intensity)

#######################
# FUNCTION INTERFACES #
#######################

@njit(float64(float64, float64, float64, float64[:]), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def calc_profile_scalar(wavenumber, center, intensity, params):
    """
    Calculate profile in a single wavenumber point.
    
    Inputs:
        wavenumber - current wavenumber to calculate on
        intensity - line intensity
        center - line center (not shifted)
        params - line profile parameters 1-d array
        
    The structure of params for the Voigt profile:
        params = [center,intensity,GammaD,Gamma0,Delta0],
        
        where GammaD - Doppler broadening
              Gamma - Lorentz broadening
              Delta - Line shift
    """
    GammaD = params[0]
    Gamma = params[1]
    Delta = params[2]
    return voigt(
        wavenumber - (center + Delta),
        GammaD,
        Gamma,
        intensity,
    )
    
@njit(float64[:](float64[:], float64, float64, float64[:]), cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def calc_profile_array(wavenumbers, center, intensity, params):
    """
    Calculate profile on array of wavenumber points.
    
    Inputs:
        wavenumber - wavenumber grid to calculate
        center - line center (not shifted)
        intensity - line intensity
        params - line profile parameters 1-d array
        
    The structure of params for the Voigt profile:
        profile_params = [center,intensity,GammaD,Gamma0,Delta0],
        
        where center - line center
              intensity - line intensity
              GammaD - Doppler broadening
              Gamma - Lorentz broadening
              Delta - Line shift
    """
    GammaD = params[0]
    Gamma = params[1]
    Delta = params[2]
    profile = np.empty(wavenumbers.size, dtype=np.float64)
    for i in range(wavenumbers.size):
        profile[i] = voigt(
            wavenumbers[i] - (center + Delta),
            GammaD,
            Gamma,
            intensity,
        )
    return profile

@njit(
    Tuple((float64, float64, float64[:]))(
        float64,
        float64,
        float64,
        float64,
        float64[:],
        int32[:],
        uint32,
        uint32,
        int32[:, :],
        float64[:],
        float64[:],
        float64,
    ),
    cache=NUMBA_CACHE,
    fastmath=NUMBA_FASTMATH,
)
def calc_params(
    temperature,
    pressure,
    nu,
    S,
    db_params,
    par_indexes,
    molec_id,
    local_iso_id,
    pair_index,
    partition_ratios_lut,
    doppler_factors_lut,
    P_self,
):
    """
    Calculate Voigt profile parameters for a single spectral line.

    Returns center (unshifted), intensity S(T), and params [GammaD, GammaL, Delta].

    Partition ratio and Doppler prefactor are read from compact lookup tables
    indexed by (molec_id, local_iso_id); see build_line_param_lookup.
    """
    lut_idx = pair_index[molec_id, local_iso_id]
    partition_ratio = partition_ratios_lut[lut_idx]
    doppler_factor = doppler_factors_lut[lut_idx]

    gamma_air = db_params[par_indexes[0]]
    gamma_self = db_params[par_indexes[1]]
    elower = db_params[par_indexes[2]]
    n_air = db_params[par_indexes[3]]
    delta_air = db_params[par_indexes[4]]

    delta = delta_air * pressure
    nu_shifted = nu + delta

    exp_el_T = math.exp(-c2 * elower / temperature)
    exp_el_ref = math.exp(-c2 * elower / T_ref)
    boltz_ratio = exp_el_T / exp_el_ref

    c2_nu_T = c2 * nu_shifted / temperature
    c2_nu_r = c2 * nu_shifted / T_ref
    if c2_nu_T > 50.0:
        stim_T = 1.0
    else:
        stim_T = 1.0 - math.exp(-c2_nu_T)
    stim_r = 1.0 - math.exp(-c2_nu_r)
    if stim_r > 0.0:
        emiss_ratio = stim_T / stim_r
    else:
        emiss_ratio = 1.0

    intensity = S * partition_ratio * boltz_ratio * emiss_ratio

    gamma_D = nu * doppler_factor
    pressure_term = gamma_air * (pressure - P_self) + gamma_self * P_self
    temp_factor = (T_ref / temperature) ** n_air
    gamma_L = pressure_term * temp_factor

    profile_params = np.empty(3, dtype=np.float64)
    profile_params[0] = gamma_D
    profile_params[1] = gamma_L
    profile_params[2] = delta
    return nu, intensity, profile_params


def _collect_unique_molecule_isotopologue_pairs(molec_ids, local_iso_ids):
    """Return sorted unique (M, I) pairs present in the line list."""
    seen = set()
    for i in range(len(molec_ids)):
        seen.add((int(molec_ids[i]), int(local_iso_ids[i])))
    return sorted(seen)


def build_line_param_lookup(molec_ids, local_iso_ids, T, T_ref_value=T_ref):
    """
    Build compact (molec_id, local_iso_id) lookup tables for multigrid.

    Returns
    -------
    pair_index : int32[MAX_MOLEC_ID + 1, MAX_LOCAL_ISO_ID + 1]
        Maps (M, I) to a compact LUT row, or -1 if absent.
    partition_ratios_lut : float64[n_pairs]
        Q_ref / Q_T for each unique (M, I) pair at the given temperature.
    doppler_factors_lut : float64[n_pairs]
        sqrt(2 k_B T ln2 / (m c^2)) for each unique (M, I) pair.
    """
    unique_pairs = _collect_unique_molecule_isotopologue_pairs(molec_ids, local_iso_ids)
    n_pairs = len(unique_pairs)

    pair_index = np.full(
        (MAX_MOLEC_ID + 1, MAX_LOCAL_ISO_ID + 1),
        -1,
        dtype=np.int32,
    )
    partition_ratios_lut = np.empty(n_pairs, dtype=np.float64)
    doppler_factors_lut = np.empty(n_pairs, dtype=np.float64)

    ln2 = math.log(2.0)
    for idx, (m, iso) in enumerate(unique_pairs):
        pair_index[m, iso] = idx

        Q_T = tips.TIPS_2025(m, iso, T)
        if T_ref_value == T:
            Q_ref = Q_T
        else:
            Q_ref = tips.TIPS_2025(m, iso, T_ref_value)
        partition_ratios_lut[idx] = Q_ref / Q_T if Q_T > 0.0 else 1.0

        iso_entry = ISO.get((m, iso))
        if iso_entry is None:
            molar_mass = 44.0
        else:
            molar_mass = iso_entry[2]
        m = molar_mass / Na
        doppler_factors_lut[idx] = math.sqrt(2.0 * k_B * T * ln2 / (m * c * c))

    return pair_index, partition_ratios_lut, doppler_factors_lut


def get_indexes(table_header):
    """Map db_params column names to fixed lookup indices for calc_params."""
    lookup = {parname: i for i, parname in enumerate(table_header)}
    local_header = [
        "gamma_air",
        "gamma_self",
        "elower",
        "n_air",
        "delta_air",
    ]
    indexes = [lookup[parname] for parname in local_header]
    return np.asarray(indexes, dtype=np.int32)
        
