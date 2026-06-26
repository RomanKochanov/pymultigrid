"""
Python implementation based on the Direct Summation Method (DSM)
"""

import numpy as np

from dataclasses import dataclass
from typing import List, Dict, Optional
from scipy.special import wofz

from .utils import tips

import warnings
warnings.filterwarnings('ignore')

__version__ = "3.0.0"
# v3 fixes:
#   1. voigt_normalized: removed spurious /sqrt(pi) -> integral now = 1
#   2. calculate_absorption_cross_section: removed broken LBL cascade path;
#      flat-grid Voigt summation is the only (correct) path for alpha(nu)
#   3. DSM.__init__: removed use_multigrid / n_grids (cascade not used for spectra)
#   4. example updated to reflect single correct computation path

# ==============================================================================
# PHYSICAL CONSTANTS
# ==============================================================================

class Constants:
    """Physical constants"""
    c        = 2.99792458e10    # speed of light [cm/s]
    h        = 6.62606957e-27   # Planck constant [erg·s]
    k_B      = 1.380649e-16     # Boltzmann constant [erg/K]
    k_B_SI   = 1.380649e-23     # Boltzmann constant [J/K]
    Na       = 6.02214129e23    # Avogadro constant [1/mol]
    R        = 8.314472e7       # Gas constant [erg/(mol·K)]
    c2       = 1.4388           # second radiation constant [cm·K]
    T_ref    = 296.0            # reference temperature [K]
    P_ref    = 1.0              # reference pressure [atm]
    atm_to_pa = 101325.0        # 1 atm = 101325 Pa
    sqrt_pi  = np.sqrt(np.pi)
    sqrt_ln2 = np.sqrt(np.log(2.0))
    ln2_pi   = np.log(2.0) / np.pi


# ==============================================================================
# MOLECULE DATA (HITRAN molecules 1-12) DEPRECATED
# ==============================================================================

# REMOVE MOLECULE_NAMES, DEPRECATED; USE ISO FROM ISO.PY INSTEAD
MOLECULE_NAMES = {   
    1: "H2O", 2: "CO2", 3: "O3",  4: "N2O",  5: "CO",
    6: "CH4", 7: "O2",  8: "NO",  9: "SO2",  10: "NO2",
    11: "NH3", 12: "HNO3"
}

# REMOVE MOLECULAR_MASSES, DEPRECATED; USE ISO FROM ISO.PY INSTEAD
MOLECULAR_MASSES = {
    1: 18.010565, 2: 43.989830, 3: 47.984745, 4: 44.001062,
    5: 27.994915, 6: 16.031300, 7: 31.989830, 8: 29.997989,
    9: 63.961901, 10: 45.992904, 11: 17.026549, 12: 62.995644
}


# ==============================================================================
# SPECTRAL LINE DATA STRUCTURE
# ==============================================================================

@dataclass
class SpectralLine:
    """HITRAN spectral line parameters"""
    mol_id:       int
    iso_id:       int
    nu:           float
    S:            float
    A:            float
    gamma_air:    float
    gamma_self:   float
    E_low:        float
    n_air:        float
    delta_air:    float
    g_upper:      int
    g_lower:      int


# ==============================================================================
# HITRAN LINE LIST READER
# ==============================================================================

class HITRANReader:
    """Reader for fixed-width HITRAN .par line lists."""

    @staticmethod
    def _parse_line(line: str, molecule_id: int) -> Optional[SpectralLine]:
        if len(line) < 67:
            return None
        try:
            mol_id = int(line[0:2].strip())
            if mol_id != molecule_id:
                return None
                
            iso_id = int(line[2:3].strip())
            if iso_id==0: iso_id = 10
                
            nu = float(line[3:15].strip())
            S = float(line[15:25].strip())
            A = float(line[25:35].strip())
            gamma_air = float(line[35:40].strip())
            gamma_self = float(line[40:45].strip())
            E_low = float(line[45:55].strip())
            n_air = float(line[55:59].strip())
            delta_air = float(line[59:67].strip())
        except ValueError:
            return None

        return SpectralLine(
            mol_id=mol_id,
            iso_id=iso_id,
            nu=nu,
            S=S,
            A=A,
            gamma_air=gamma_air,
            gamma_self=gamma_self,
            E_low=E_low,
            n_air=n_air,
            delta_air=delta_air,
            g_upper=0,
            g_lower=0,
        )

    @staticmethod
    def read_par_file(file_path: str,
                      molecule_id: int,
                      wavenumber_min: float,
                      wavenumber_max: float,
                      intensity_threshold: float = 0.0) -> List[SpectralLine]:
        lines: List[SpectralLine] = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = HITRANReader._parse_line(raw, molecule_id)
                if line is None:
                    continue
                if line.nu < wavenumber_min or line.nu > wavenumber_max:
                    continue
                if line.S < intensity_threshold:
                    continue
                lines.append(line)
        return lines


# ==============================================================================
# TIPS DATABASE
# ==============================================================================

class TIPS:
    """Total Internal Partition Sums from Gamache et al. (2017)"""

    def __init__(self, T=296.0, lines=None):
        self.Q_ref_296 = {
            1: 178.12,  2: 289.49,  3: 4870.3,  4: 1122.3,
            5: 108.58,  6: 590.43,  7: 216.21,  8: 159.47,
            9: 5792.6,  10: 2379.5, 11: 169.24, 12: 11456.0
        }
        self.tips_table = {}        
        #self.T_grid = np.arange(20, 1002, 2)
        #self._calculate_tips_table()
        if lines: self._calculate_tips_cache(T,lines)
        
            
    def _calculate_tips_cache(self, T: float, lines: List[SpectralLine]):
        if not lines: return
        lookup = {}
        for line in lines:
            mit = (line.mol_id,line.iso_id,T)
            if mit not in lookup:
                lookup[mit] = tips.TIPS_2025(*mit)
        self.tips_table.update(lookup)
                
    def get_Q(self, mol_id: int, iso_id: int, T: float) -> float:
        mit = (mol_id,iso_id,T)
        lookup = self.tips_table
        if mit in lookup:
            return lookup[mit] # FAST
        else:
            return tips.TIPS_2025(*mit) # SLOW

    #def _calculate_tips_table(self):
    #    self.tips_table = {}
    #    for mol_id in range(1, 13):
    #        Q_ref = self.Q_ref_296.get(mol_id, 100.0)
    #        self.tips_table[mol_id] = Q_ref * (self.T_grid / 296.0) ** 1.5
    #
    #def get_Q(self, mol_id: int, T: float) -> float:
    #    if mol_id not in self.tips_table:
    #        mol_id = 2
    #    T = np.clip(T, 20.0, 1000.0)
    #    idx = int((T - 20.0) / 2.0)
    #    idx = max(0, min(idx, len(self.T_grid) - 2))
    #    T1, T2 = self.T_grid[idx], self.T_grid[idx + 1]
    #    Q1, Q2 = self.tips_table[mol_id][idx], self.tips_table[mol_id][idx + 1]
    #    return Q1 + (Q2 - Q1) * (T - T1) / (T2 - T1)


# ==============================================================================
# LINE SHAPE FUNCTIONS
# ==============================================================================

class LineShapes:
    """Spectral line shape functions matching Fortran LineShapes module"""

    @staticmethod
    def voigt_humlicek(x: np.ndarray, a: float) -> np.ndarray:
        """Voigt function via Humlíček (1982) / Faddeeva function"""
        z = x + 1j * a
        w = wofz(z)
        return np.real(w) / Constants.sqrt_pi

    @staticmethod
    def voigt_normalized(x: np.ndarray, gamma_L: float, gamma_D: float) -> np.ndarray:
        if gamma_D == 0:
            return LineShapes.lorentz(x, gamma_L)
        if gamma_L == 0:
            return LineShapes.doppler(x, gamma_D)
        x_reduced = x / gamma_D
        a = gamma_L / gamma_D
        K = LineShapes.voigt_humlicek(x_reduced, a)
        # voigt_humlicek returns Re[w(z)]/sqrt(pi), which already carries one
        # sqrt(pi) in the denominator.  Dividing by gamma_D alone gives a
        # profile whose integral over all x equals 1 [cm^2/molecule per cm^-1].
        # Dividing by gamma_D*sqrt_pi a second time would underestimate by sqrt(pi).
        return K / gamma_D

    @staticmethod
    def lorentz(x: np.ndarray, gamma: float) -> np.ndarray:
        return gamma / (np.pi * (x**2 + gamma**2))

    @staticmethod
    def doppler(x: np.ndarray, gamma_D: float) -> np.ndarray:
        return (Constants.sqrt_ln2 / (gamma_D * Constants.sqrt_pi)) * \
               np.exp(-Constants.ln2_pi * (x / gamma_D)**2)


# ==============================================================================
# WING CORRECTION FUNCTIONS (Chi-factors)
# ==============================================================================

class WingCorrections:
    """Sub-Lorentzian wing correction functions"""

    @staticmethod
    def tonkov_chi(delta_nu: np.ndarray, nu0: float) -> np.ndarray:
        abs_delta = np.abs(delta_nu)
        chi = np.ones_like(delta_nu, dtype=float)
        mask2 = (abs_delta > 25.0) & (abs_delta <= 250.0)
        chi[mask2] = 1.0 - 0.02 * ((abs_delta[mask2] - 25.0) / 225.0)**2
        mask3 = abs_delta > 250.0
        chi[mask3] = 0.98 * np.exp(-(abs_delta[mask3] - 250.0) / 200.0)
        return chi

    @staticmethod
    def perrin_chi(delta_nu: np.ndarray, nu0: float) -> np.ndarray:
        abs_delta = np.abs(delta_nu)
        chi = np.ones_like(delta_nu, dtype=float)
        mask = abs_delta > 20.0
        chi[mask] = np.exp(-0.0015 * (abs_delta[mask] - 20.0))
        return chi

    @staticmethod
    def no_correction(delta_nu: np.ndarray, nu0: float) -> np.ndarray:
        return np.ones_like(delta_nu, dtype=float)

# ==============================================================================
# CORE DSM CALCULATOR
# ==============================================================================

class DSM:
    """
    Main calculation engine for the Direct Summation Method (DSM).
    Integrates the simple LBL calculation with
    temperature-dependent intensities, pressure broadening, and chi-factors.
    """

    def __init__(self):
        self.const = Constants()
        self.tips  = TIPS()

    # ------------------------------------------------------------------
    # line parameter helpers
    # ------------------------------------------------------------------

    def calculate_doppler_width(self, nu0: float, T: float, mol_id: int) -> float:
        M = MOLECULAR_MASSES.get(mol_id, 44.0)
        m = M / self.const.Na
        return nu0 * np.sqrt(2.0 * self.const.k_B * T * np.log(2.0) /
                             (m * self.const.c**2))

    def calculate_lorentz_width(self, line: SpectralLine,
                                P: float, P_self: float, T: float) -> float:
        pressure_term      = line.gamma_air * (P - P_self) + line.gamma_self * P_self
        temperature_factor = (self.const.T_ref / T) ** line.n_air
        return pressure_term * temperature_factor

    def calculate_line_intensity_at_T(self, line: SpectralLine,
                                      T: float, P: float) -> float:
        nu_shifted = line.nu + line.delta_air * P
        Q_T        = self.tips.get_Q(line.mol_id, T)
        Q_ref      = self.tips.get_Q(line.mol_id, self.const.T_ref)
        partition_ratio  = Q_ref / Q_T if Q_T > 0 else 1.0
        boltzmann_ratio  = (np.exp(-self.const.c2 * line.E_low / T) /
                            np.exp(-self.const.c2 * line.E_low / self.const.T_ref))
        c2_nu_T = self.const.c2 * nu_shifted / T
        c2_nu_r = self.const.c2 * nu_shifted / self.const.T_ref
        emission_ratio = (1.0 if c2_nu_T > 50 else
                          (1.0 - np.exp(-c2_nu_T)) / (1.0 - np.exp(-c2_nu_r)))
        return line.S * partition_ratio * boltzmann_ratio * emission_ratio

    # ------------------------------------------------------------------
    # absorption cross-section -- with full LBL multi-grid cascade
    # ------------------------------------------------------------------

    def calculate_absorption_cross_section(self,
                                           nu_grid: np.ndarray,
                                           lines: List[SpectralLine],
                                           T: float,
                                           P: float,
                                           self_broadening_fraction: float = 0.0,
                                           line_cutoff_cm: float = 25.0,
                                           wing_correction: str = 'none',
                                           return_profile_call_count: bool = False,
                                           ):
        """
        Calculate monochromatic absorption cross-section sigma(nu) [cm2/molecule].

        Uses a direct line-by-line Voigt summation on the supplied nu_grid.
        For each spectral line, the Voigt profile is evaluated at all grid
        points within line_cutoff_cm of the line center and accumulated into
        sigma.

        OPTIMIZATIONS (v3.1):
        - All per-line scalar quantities (S_T, gamma_D, gamma_L) are computed
          in one vectorised NumPy pass before the Voigt loop, eliminating
          thousands of Python-level function calls.
        - TIPS partition sums (Q_T, Q_ref) are evaluated only once per call
          instead of twice per line.
        - The Doppler pre-factor sqrt(2*k_B*T*ln2 / (m*c^2)) is constant for
          a given (T, mol_id) and is computed once, then multiplied by nu.
        - np.searchsorted replaces the O(N_grid) boolean-mask creation for
          every line, reducing window-finding from O(N_lines * N_grid) to
          O(N_lines * log N_grid).

        Parameters
        ----------
        nu_grid   : wavenumber grid [cm-1]  -- must be sorted ascending
        lines     : list of SpectralLine objects (from HITRANReader)
        T         : temperature [K]
        P         : total pressure [atm]
        self_broadening_fraction : fraction of P that is self-pressure (0-1)
        line_cutoff_cm : wing cutoff [cm-1] -- profile set to zero beyond this
        wing_correction : 'none' | 'tonkov' | 'perrin' (sub-Lorentzian chi-factor)

        Returns
        -------
        sigma : np.ndarray, shape (len(nu_grid),), units cm2/molecule
                Integral of sigma over all nu equals the line intensity S(T).
        profile_call_count : int, optional
                Number of scalar-equivalent profile evaluations (grid points
                within the wing cutoff per line). Returned only when
                return_profile_call_count is True.
        """
        if not lines:
            sigma = np.zeros_like(nu_grid)
            if return_profile_call_count:
                return sigma, 0
            return sigma

        sigma  = np.zeros(len(nu_grid), dtype=float)
        P_self = P * self_broadening_fraction
        mol_id = lines[0].mol_id

        chi_func = {
            'tonkov': WingCorrections.tonkov_chi,
            'perrin': WingCorrections.perrin_chi,
        }.get(wing_correction, WingCorrections.no_correction)

        # ------------------------------------------------------------------
        # OPTIMISATION 1: vectorise all per-line scalar parameters at once.
        # ------------------------------------------------------------------
        nu_arr         = np.array([l.nu          for l in lines])
        S_arr          = np.array([l.S           for l in lines])
        E_low_arr      = np.array([l.E_low       for l in lines])
        gamma_air_arr  = np.array([l.gamma_air   for l in lines])
        gamma_self_arr = np.array([l.gamma_self  for l in lines])
        n_air_arr      = np.array([l.n_air       for l in lines])
        delta_air_arr  = np.array([l.delta_air   for l in lines])
        
        tips = self.tips; 
        def create_Qt_array(T,lines,tips):
            tips._calculate_tips_cache(T,lines) # calculate cache for fast lookup
            tips_list = [tips.tips_table[(line.mol_id,line.iso_id,T)] for line in lines]
            return np.array(tips_list)

        # OPTIMISATION 2: TIPS called once instead of 2 × N_lines times.
        #Q_T   = self.tips.get_Q(mol_id, T)
        #Q_ref = self.tips.get_Q(mol_id, self.const.T_ref)
        #partition_ratio = Q_ref / Q_T if Q_T > 0 else 1.0
        T_ref = self.const.T_ref
        Q_T = create_Qt_array(T,lines,tips)
        Q_ref = Q_T if T_ref==T else create_Qt_array(T_ref,lines,tips)
        partition_ratio = Q_ref / Q_T

        # Vectorised line intensity at T  (matches calculate_line_intensity_at_T)
        nu_shifted  = nu_arr + delta_air_arr * P
        boltz_ratio = (np.exp(-self.const.c2 * E_low_arr / T) /
                       np.exp(-self.const.c2 * E_low_arr / self.const.T_ref))
        c2_nu_T     = self.const.c2 * nu_shifted / T
        c2_nu_r     = self.const.c2 * nu_shifted / self.const.T_ref
        stim_T      = np.where(c2_nu_T > 50.0, 1.0, 1.0 - np.exp(-c2_nu_T))
        stim_r      = 1.0 - np.exp(-c2_nu_r)
        emiss_ratio = np.where(stim_r > 0.0, stim_T / stim_r, 1.0)
        S_T_arr     = S_arr * partition_ratio * boltz_ratio * emiss_ratio

        # OPTIMISATION 3: Doppler pre-factor is constant for this (T, mol_id).
        M          = MOLECULAR_MASSES.get(mol_id, 44.0)
        m          = M / self.const.Na
        doppler_factor = np.sqrt(2.0 * self.const.k_B * T * np.log(2.0) /
                                 (m * self.const.c ** 2))
        gamma_D_arr = nu_arr * doppler_factor

        # Vectorised Lorentz width
        pressure_term = gamma_air_arr * (P - P_self) + gamma_self_arr * P_self
        temp_factor   = (self.const.T_ref / T) ** n_air_arr
        gamma_L_arr   = pressure_term * temp_factor

        # Pre-filter lines that contribute nothing
        valid_mask = (S_T_arr > 0.0) & (np.maximum(gamma_D_arr, gamma_L_arr) > 0.0)
        valid_idx  = np.where(valid_mask)[0]

        # ------------------------------------------------------------------
        # OPTIMISATION 4: searchsorted for O(log N_grid) window finding.
        # ------------------------------------------------------------------
        profile_call_count = 0
        for i in valid_idx:
            nu0     = nu_arr[i]
            lo      = np.searchsorted(nu_grid, nu0 - line_cutoff_cm)
            hi      = np.searchsorted(nu_grid, nu0 + line_cutoff_cm, side='right')
            if lo >= hi:
                continue

            profile_call_count += hi - lo

            x       = nu_grid[lo:hi] - nu0
            profile = LineShapes.voigt_normalized(x, gamma_L_arr[i], gamma_D_arr[i])

            if wing_correction != 'none':
                profile = profile * chi_func(x, nu0)

            sigma[lo:hi] += S_T_arr[i] * profile

        if return_profile_call_count:
            return sigma, profile_call_count
        return sigma

    def calculate_absorption_coefficient(self,
                                         nu_grid: np.ndarray,
                                         lines: List[SpectralLine],
                                         T: float,
                                         P: float,
                                         mole_fraction: float,
                                         self_broadening_fraction: float = 0.0,
                                         line_cutoff_cm: float = 25.0,
                                         wing_correction: str = 'none',
                                         return_profile_call_count: bool = False,
                                         ):
        """
        Monochromatic volume absorption coefficient alpha(nu) [cm-1].

        alpha(nu) = sigma(nu) * n_species
        where n_species = n_total * mole_fraction  [molecules / cm3]

        Parameters
        ----------
        nu_grid           : wavenumber grid [cm-1]
        lines             : list of SpectralLine objects
        T                 : temperature [K]
        P                 : total pressure [atm]
        mole_fraction     : volume mixing ratio of absorbing species (0-1)
        self_broadening_fraction : fraction of P for self-broadening (0-1)
        line_cutoff_cm    : wing cutoff [cm-1]
        wing_correction   : 'none' | 'tonkov' | 'perrin'

        Returns
        -------
        alpha : np.ndarray, shape (len(nu_grid),), units cm-1
        """
        sigma, profile_call_count = self.calculate_absorption_cross_section(
                      nu_grid, lines, T, P,
                      self_broadening_fraction=self_broadening_fraction,
                      line_cutoff_cm=line_cutoff_cm,
                      wing_correction=wing_correction,
                      return_profile_call_count=True)
        # Number density of total air [molecules / cm3]
        # n = P [Pa] / (k_B [J/K] * T [K])  ->  [molecules / m3]  /1e6 -> [/cm3]
        n_total = (P * self.const.atm_to_pa) / (self.const.k_B_SI * T) / 1e6
        alpha = sigma * n_total * mole_fraction
        if return_profile_call_count:
            return alpha, profile_call_count
        return alpha


# ==============================================================================
# ATMOSPHERIC PROFILE
# ==============================================================================

@dataclass
class AtmosphericProfile:
    z:   np.ndarray
    P:   np.ndarray
    T:   np.ndarray
    vmr: Dict[int, np.ndarray]

    @classmethod
    def us_standard(cls):
        z   = np.array([0, 10, 20, 30, 50, 70, 100], dtype=float)
        P   = np.array([1.0, 0.265, 0.055, 0.012, 0.001, 0.00005, 0.000003])
        T   = np.array([288, 223, 217, 227, 271, 220, 210], dtype=float)
        vmr = {2: 400e-6 * np.ones_like(z)}
        return cls(z, P, T, vmr)


# ==============================================================================
# PT-TABLE GENERATOR
# ==============================================================================

class PTTableGenerator:
    def __init__(self, dsm: DSM):
        self.dsm = dsm

    def generate_table(self,
                       nu_grid: np.ndarray,
                       lines: List[SpectralLine],
                       P_grid: np.ndarray,
                       T_grid: np.ndarray,
                       mole_fraction: float,
                       output_file: str):
        print(f"\nGenerating PT table...")
        print(f"  Pressures   : {len(P_grid)} points")
        print(f"  Temperatures: {len(T_grid)} points")
        print(f"  Wavenumbers : {len(nu_grid)} points")

        n_P, n_T, n_nu = len(P_grid), len(T_grid), len(nu_grid)
        table = np.zeros((n_P, n_T, n_nu))

        for i, P in enumerate(P_grid):
            for j, T in enumerate(T_grid):
                print(f"  P={P:.3e} atm  T={T:.1f} K", end='\r')
                table[i, j, :] = self.dsm.calculate_absorption_coefficient(
                    nu_grid, lines, T, P, mole_fraction)

        print(f"\n  Table complete")
        np.save(output_file, table)
        print(f"  Saved: {output_file}")
        return table


# ==============================================================================
# BANNER
# ==============================================================================

def print_dsm_banner():
    print("""
+----------------------------------------------------------------------+
|                             DSM                                    |
|     Direct Summation Method for Molecular Absorption                |
|                          Analysis                                    |
|                                                                      |
|                    Python Implementation v3.0                        |
|                                                                      |
+----------------------------------------------------------------------+
""")


