# pymultigrid

**Line-by-line molecular absorption spectra with the Direct Summation Method (DSM) and hierarchical multigrid acceleration.**

---

## 1. Introduction

Line-by-line (LBL) radiative transfer is a high-accuracy framework for computing how molecular gases absorb and emit electromagnetic radiation. In each LBL calculation, the absorption cross-section (or absorption coefficient) is evaluated at thousands or millions of wavenumber points; at every point the signal is the sum of contributions from nearby spectral line wings. This level of detail is essential whenever small spectral errors would propagate into large errors in concentration retrieval, cross-interference compensation, or instrument calibration.

Typical applications include:

- **Biomedical and biophotonic sensing** — exhaled breath analysis, blood-gas monitoring, and laser spectroscopy of trace biomarkers (CO₂, NO, NH₃, CO, CH₄, and related species).
- **Atmospheric and meteorological modeling** — radiative transfer in gases, sharing the same physical and computational foundations.

Each spectral line is represented by a Voigt profile (convolution of Lorentzian pressure broadening and Gaussian Doppler broadening). Near the line centre the profile varies extremely rapidly; in the far wings it varies slowly. A uniform grid fine enough to resolve every line core would be prohibitively expensive when extended over the full wing span of tens to hundreds of cm⁻¹.

**pymultigrid** addresses this bottleneck with a hierarchical multi-resolution grid: a nested set of grids in which the finest level resolves line cores with high density, while progressively coarser levels cover the near and far wings. The approach preserves LBL-level spectral fidelity while greatly reducing the number of explicit Voigt profile evaluations.

This implementation is based on the serial multigrid algorithm by **B. A. Fomin** (*Effective interpolation technique for line-by-line calculations of radiation absorption in gases*, *Journal of Quantitative Spectroscopy and Radiative Transfer*, 53(6), 663–669, 1995; [doi:10.1016/0022-4073(95)00029-1](https://doi.org/10.1016/0022-4073(95)00029-1)). The package also provides a reference **Direct Summation Method (DSM)** implementation for validation and small test cases.

**Requirements:** Python ≥ 3.8, NumPy, Numba, SciPy, Matplotlib, h5py, and hitran-api.

---

## 2. Installation

### From source (development)

Clone the repository and install in editable or regular mode from the project root:

```bash
cd MULTIGRID-PY/git-repo
pip install .
```

For an editable install while developing:

```bash
pip install -e .
```

### From PyPI

```bash
pip install pymultigrid
```

After installation, the `pymultigrid` command-line tool is available on your `PATH`.

---

## 3. Input data — HITRAN line lists

Spectrum calculations require a **line list**: a catalogue of molecular transition parameters from which Voigt profiles are built and summed. **pymultigrid** accepts two input formats:

| Format | Extension | Notes |
|--------|-----------|-------|
| HITRAN ASCII | `.par` | Standard fixed-width text format from [HITRAN](https://hitran.org) / [HITRANonline](https://hitran.org/hitran/) |
| Columnar HDF5 | `.h5`, `.hdf5` | Binary format produced by `pymultigrid convert`; much faster to read for large lists |

### HITRAN `.par` format

The traditional HITRAN line list is a plain-text file with **one fixed-width record per spectral line** (typically 160 characters per line in the full database format). Each record stores the molecular identifiers, line position, intensity, broadening coefficients, and related metadata needed for line-by-line radiative transfer.

**pymultigrid** reads the following fields from each record (0-based column indices):

| Columns | Field | Description | Units |
|---------|-------|-------------|-------|
| 0–2 | Mol | Molecule ID (e.g. 2 = CO₂) | — |
| 2–3 | Iso | Isotopologue ID (1 = most abundant) | — |
| 3–15 | ν | Line centre wavenumber | cm⁻¹ |
| 15–25 | S | Line intensity at 296 K | cm/molecule (HITRAN cgs) |
| 35–40 | γ_air | Air-broadened Lorentz half-width at 1 atm | cm⁻¹ |
| 40–45 | γ_self | Self-broadened Lorentz half-width at 1 atm | cm⁻¹ |
| 45–55 | E_lower | Lower-state energy | cm⁻¹ |
| 55–59 | n_air | Temperature exponent for air broadening | — |
| 59–67 | δ_air | Pressure-induced line shift (air) | cm⁻¹ |

Temperature-dependent line strengths and Voigt profile parameters are derived from these quantities inside the calculator (partition functions via TIPS, Doppler and Lorentz widths from broadening data and the chosen *T*, *P*, and self-broadening fraction).

**Obtaining line lists:** download `.par` files for the molecule and spectral range you need from [HITRANonline](https://hitran.org/hitran/), or use the [HITRAN Application Programming Interface (HAPI)](https://hitran.org/hapi/) to fetch and cache them locally. For repeated calculations over the same database, convert the file once to HDF5 (see [Format conversion](#42-format-conversion-convert) below).

**Example:** a CO₂ window around 2100–2400 cm⁻¹ might be stored as `CO2.par` and passed to the tools below as `-i CO2.par`.

---

## 4. Command-line usage

General help:

```bash
pymultigrid --help
```

The CLI has three subcommands: `calc`, `convert`, and `demo`.

### 4.1 Spectrum calculation (`calc`)

Compute a molecular absorption spectrum and write a two-column text file (wavenumber, value):

```bash
pymultigrid calc -i CO2.par -o spectrum.txt
```

Multigrid calculation with explicit spectral window, grid step, temperature, and absorption coefficient output:

```bash
pymultigrid calc -m multigrid -i CO2.par -r 2100 2400 -s 0.05 -t 323 -o out.txt -x
```

Use a pre-converted HDF5 line list (faster I/O for large databases):

```bash
pymultigrid calc -m multigrid -i CO2.h5 -r 2100 2400 -s 0.01 -o out.txt
```

Parallel multigrid variants:

```bash
pymultigrid calc -m multigrid_parallel_1 -i CO2.h5 -r 2100 2400 -o out.txt
pymultigrid calc -m multigrid_parallel_2 -i CO2.h5 -r 2100 2400 -o out.txt
```

Compare against HAPI reference implementations:

```bash
pymultigrid calc -m hapi  -i CO2.par -r 2100 2400 -s 0.01 -o hapi_out.txt
pymultigrid calc -m hapi2 -i CO2.par -r 2100 2400 -s 0.01 -o hapi2_out.txt
```

#### `calc` options

| Option | Description |
|--------|-------------|
| `-m`, `--method` | Calculation backend (default: `multigrid`). See table below. |
| `-i`, `--input` | Input line list: HITRAN `.par` or HDF5 `.h5`/`.hdf5` (**required**) |
| `-t`, `--temperature` | Temperature in K (default: 296) |
| `-p`, `--pressure` | Total pressure in atm (default: 1) |
| `-f`, `--fraction` | Self-broadening mole fraction (default: 0, i.e. pure air broadening) |
| `-r`, `--range` | Wavenumber range `NU_MIN NU_MAX` in cm⁻¹ (default: inferred from input file) |
| `-s`, `--step` | Output wavenumber step in cm⁻¹ (default: 0.01 for multigrid; finest multigrid grid if omitted) |
| `-o`, `--output` | Output file path (**required**) |
| `-x`, `--abscoef` | Output absorption coefficient (cm⁻¹) instead of cross-section (cm²/molecule) |
| `--resolution-coarse` | Coarsest multigrid section size in cm⁻¹ (default: 30) |
| `--resolution-target` | Target finest multigrid section size in cm⁻¹ (default: 0.25) |
| `-T`, `--multigrid-t` | Multigrid base radius *T* in cm⁻¹ (default: 0.7) |
| `--minimal-cutoff` | Line wing cutoff in cm⁻¹ (default: 25) |

#### Calculation methods

| Method | Description |
|--------|-------------|
| `multigrid` | Serial hierarchical multigrid (default, recommended) |
| `multigrid_parallel_1` | Parallel multigrid with shared grids and atomic updates |
| `multigrid_parallel_2` | Parallel multigrid with thread-private grids |
| `hapi` | Reference calculation via [HAPI](https://hitran.org/hapi/) |
| `hapi2` | Reference calculation via HAPI2 (Numba LBL backend) |
| `dsm` | Direct Summation Method — listed for completeness; **not yet wired through the CLI** (use the Python API below) |

**Output format:** plain text, two columns — wavenumber (cm⁻¹) and spectral value. Without `-x`, values are absorption cross-sections in cm²/molecule (HITRAN units). With `-x`, values are absorption coefficients in cm⁻¹ for a default mole fraction of 400 ppm (used internally for multigrid abscoef conversion).

---

### 4.2 Format conversion (`convert`)

Large HITRAN `.par` files are slow to parse repeatedly. Convert them once to a columnar HDF5 format for faster subsequent reads:

```bash
pymultigrid convert -i CO2.par -o CO2.h5 --output-format hdf5
```

Optional batch size for streaming conversion (default: 100 000 lines per batch):

```bash
pymultigrid convert -i huge.par -o huge.h5 --output-format hdf5 --batch-size 200000
```

Progress and a summary (line counts, wavenumber range, file sizes, elapsed time) are printed to the terminal.

---

### 4.3 Demo scripts (`demo`)

Launch bundled demonstration scripts by name (without the `.py` extension):

```bash
pymultigrid demo dsm_demo_1
pymultigrid demo dsm_demo_2
pymultigrid demo multigrid_demo_1
```

| Demo | Description |
|------|-------------|
| `dsm_demo_1` | Basic DSM calculation for CO₂; plots and saves `dsm_python_example.png`. Requires a `CO2.par` line list in the working directory. |
| `dsm_demo_2` | Interactive DSM demo with matplotlib widgets to change temperature and pressure. Accepts CLI flags such as `--par-file`, `--nu-min`, `--nu-max`, `--temperature`, `--pressure`. |
| `multigrid_demo_1` | Visual exploration of multigrid grids, interpolation, and line-profile splitting (educational; uses legacy plotting helpers). |

List available demos:

```bash
pymultigrid demo --help
```

---

## 5. Python script usage

Import `pymultigrid` in your own scripts after installation. The examples below assume a HITRAN `.par` line list is available locally.

### 5.1 High-level spectrum calculation

The `run_calculation` function mirrors the `pymultigrid calc` CLI:

```python
from pymultigrid.calc import run_calculation

run_calculation(
    method="multigrid",
    par_file="CO2.par",
    temperature=323.0,
    pressure=1.0,
    self_fraction=0.0,
    nu_range=(2100.0, 2400.0),
    nu_step=0.05,
    output="spectrum.txt",
    abscoef=True,
    resolution_coarse=30.0,
    resolution_target=0.25,
    mg_t=0.7,
    minimal_cutoff=25.0,
)
```

For HAPI cross-checks:

```python
from pymultigrid.calc import run_calculation_hapi

run_calculation_hapi(
    method="hapi2",
    par_file="CO2.par",
    temperature=296.0,
    pressure=1.0,
    self_fraction=0.0,
    nu_range=(2100.0, 2400.0),
    nu_step=0.01,
    output="hapi2_spectrum.txt",
    abscoef=False,
    minimal_cutoff=25.0,
)
```

### 5.2 Direct Summation Method (DSM)

For full control over the uniform grid and line list filtering, use the `DSM` class directly:

```python
import numpy as np
from pymultigrid.dsm import DSM, HITRANReader

nu_min, nu_max, nu_step = 2100.0, 2400.0, 0.01
nu_grid = np.arange(nu_min, nu_max + nu_step, nu_step)

lines = HITRANReader.read_par_file(
    "CO2.par",
    molecule_id=2,
    wavenumber_min=nu_min,
    wavenumber_max=nu_max,
    intensity_threshold=1e-30,
)

dsm = DSM()

# Absorption coefficient (cm^-1) for a given mole fraction
alpha = dsm.calculate_absorption_coefficient(
    nu_grid,
    lines,
    T=323.0,
    P=1.0,
    mole_fraction=400e-6,
    line_cutoff_cm=25.0,
)

# Or absorption cross-section (cm^2/molecule)
sigma = dsm.calculate_absorption_cross_section(
    nu_grid,
    lines,
    T=296.0,
    P=1.0,
    self_broadening_fraction=0.0,
    line_cutoff_cm=25.0,
)
```

See `demo/dsm_demo_1.py` and `demo/dsm_demo_2.py` for complete working examples.

### 5.3 Multigrid calculation (programmatic)

For lower-level access — e.g. choosing a parallel backend or reusing loaded line arrays — call `calculate_spectrum_multigrid`:

```python
from pymultigrid.calc import calculate_spectrum_multigrid, scan_par_file
from pymultigrid.reader import read_line_list

nu_min, nu_max = 2100.0, 2400.0

molec_ids, local_iso_ids, centers, intensities, db_params = read_line_list(
    "CO2.par",
    wavenumber_min=nu_min,
    wavenumber_max=nu_max,
)

nu_grid, sigma = calculate_spectrum_multigrid(
    nu_min,
    nu_max,
    molec_ids,
    local_iso_ids,
    centers,
    intensities,
    db_params,
    T=323.0,
    P=1.0,
    variant="multigrid",          # or "multigrid_parallel_1", "multigrid_parallel_2"
    abscoef=True,
    self_fraction=0.0,
    line_cutoff_cm=25.0,
    resolution_coarse=30.0,
    resolution_target=0.25,
    mg_t=0.7,
    nu_out_step=0.05,
)
```

Save results with the helper provided in `calc`:

```python
from pymultigrid.calc import save_two_column_spectrum

save_two_column_spectrum("out.txt", nu_grid, sigma, nu_step=0.05)
```

### 5.4 Line list I/O and conversion

Scan wavenumber bounds, read lines, or convert HITRAN files from Python:

```python
from pymultigrid.calc import scan_par_file
from pymultigrid.reader import read_line_list, detect_line_list_format
from pymultigrid.convert import convert_hitran_to_hdf5, print_convert_stats

# Quick wavenumber range scan (.par or .h5)
nu_min, nu_max = scan_par_file("CO2.par")

# Detect format
fmt = detect_line_list_format("CO2.h5")  # 'hdf5' or 'hitran'

# Read flat arrays for multigrid (works with .par and .h5)
arrays = read_line_list("CO2.h5", wavenumber_min=2100, wavenumber_max=2400)

# Convert .par -> .h5
stats = convert_hitran_to_hdf5("CO2.par", "CO2.h5")
print_convert_stats(stats)
```

### 5.5 Package exports

The top-level package exposes core DSM types:

```python
from pymultigrid import DSM, PTTableGenerator, SpectralLine
from pymultigrid.dsm import HITRANReader
```

---

## References

- B. A. Fomin, *Effective interpolation technique for line-by-line calculations of radiation absorption in gases*, JQSRT **53**, 663–669 (1995). [doi:10.1016/0022-4073(95)00029-1](https://doi.org/10.1016/0022-4073(95)00029-1)
- HITRAN molecular spectroscopic database: [https://hitran.org](https://hitran.org)

## License

MIT — see package metadata in `pyproject.toml`.
