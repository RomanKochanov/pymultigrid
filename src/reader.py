# ==============================================================================
# LINE LIST READERS
# ==============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import h5py
import numpy as np

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
HDF5_GROUP = "lines"
DEFAULT_READ_CHUNK = 1_000_000


class Reader:
    pass


def detect_line_list_format(file_path: str) -> str:
    """Return ``'hdf5'`` or ``'hitran'`` from extension or file signature."""
    path = Path(file_path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        return "hdf5"
    with open(path, "rb") as handle:
        if handle.read(len(HDF5_MAGIC)) == HDF5_MAGIC:
            return "hdf5"
    return "hitran"


class HITRANReader(Reader):
    """Reader for fixed-width HITRAN .par line lists."""

    header = [
        "gamma_air",
        "gamma_self",
        "elower",
        "n_air",
        "delta_air",
    ]

    @staticmethod
    def _parse_line(
        line: str,
    ) -> Tuple[
        Optional[int],
        Optional[int],
        Optional[float],
        Optional[float],
        Optional[np.ndarray],
    ]:
        if len(line) < 67:
            return None, None, None, None, None
        try:
            molec_id = int(line[0:2].strip())
            local_iso_id = int(line[2:3].strip())
            if local_iso_id == 0:
                local_iso_id = 10
            nu = float(line[3:15].strip())
            sw = float(line[15:25].strip())
            gamma_air = float(line[35:40].strip())
            gamma_self = float(line[40:45].strip())
            elower = float(line[45:55].strip())
            n_air = float(line[55:59].strip())
            delta_air = float(line[59:67].strip())
        except ValueError:
            return None, None, None, None, None

        db_params = np.array(
            [gamma_air, gamma_self, elower, n_air, delta_air],
            dtype=np.float64,
        )
        return molec_id, local_iso_id, nu, sw, db_params

    @staticmethod
    def read_par_file(
        file_path: str,
        wavenumber_min: float,
        wavenumber_max: float,
        intensity_threshold: float = 0.0,
    ):
        molec_ids = []
        local_iso_ids = []
        profile_centers = []
        profile_intensities = []
        db_paramss = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                molec_id, local_iso_id, profile_center, profile_intensity, db_params = (
                    HITRANReader._parse_line(raw)
                )
                if molec_id is None:
                    continue
                if profile_center < wavenumber_min or profile_center > wavenumber_max:
                    continue
                if profile_intensity < intensity_threshold:
                    continue
                molec_ids.append(molec_id)
                local_iso_ids.append(local_iso_id)
                profile_centers.append(profile_center)
                profile_intensities.append(profile_intensity)
                db_paramss.append(db_params)
        return (
            np.asarray(molec_ids, dtype=np.uint32),
            np.asarray(local_iso_ids, dtype=np.uint32),
            np.asarray(profile_centers, dtype=np.float64),
            np.asarray(profile_intensities, dtype=np.float64),
            np.asarray(db_paramss, dtype=np.float64),
        )

    @staticmethod
    def scan_par_file(file_path: str) -> Tuple[float, float]:
        """Return (nu_min, nu_max) from a HITRAN .par file."""
        nu_min = float("inf")
        nu_max = float("-inf")

        with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
            for raw in handle:
                if len(raw) < 15:
                    continue
                try:
                    nu = float(raw[3:15].strip())
                except ValueError:
                    continue
                nu_min = min(nu_min, nu)
                nu_max = max(nu_max, nu)

        if nu_min == float("inf"):
            raise ValueError(f"No spectral lines found in {file_path}")

        return nu_min, nu_max


class HDF5Reader(Reader):
    """Reader for columnar HDF5 line lists produced by ``convert``."""

    header = HITRANReader.header

    @staticmethod
    def scan_file(file_path: str) -> Tuple[float, float]:
        with h5py.File(file_path, "r") as handle:
            if "nu_min" in handle.attrs and "nu_max" in handle.attrs:
                return float(handle.attrs["nu_min"]), float(handle.attrs["nu_max"])
            nu = handle[f"{HDF5_GROUP}/nu"]
            if nu.shape[0] == 0:
                raise ValueError(f"No spectral lines found in {file_path}")
            return float(nu[0]), float(nu[-1])

    @staticmethod
    def read_file(
        file_path: str,
        wavenumber_min: float,
        wavenumber_max: float,
        intensity_threshold: float = 0.0,
        *,
        read_chunk: int = DEFAULT_READ_CHUNK,
    ):
        """Read selected lines without loading the full file into RAM."""
        with h5py.File(file_path, "r") as handle:
            group = handle[HDF5_GROUP]
            n_lines = group["molec_id"].shape[0]
            if n_lines == 0:
                return (
                    np.array([], dtype=np.uint32),
                    np.array([], dtype=np.uint32),
                    np.array([], dtype=np.float64),
                    np.array([], dtype=np.float64),
                    np.empty((0, len(HITRANReader.header)), dtype=np.float64),
                )

            file_nu_min = handle.attrs.get("nu_min")
            file_nu_max = handle.attrs.get("nu_max")
            if (
                intensity_threshold <= 0.0
                and file_nu_min is not None
                and file_nu_max is not None
                and wavenumber_min <= float(file_nu_min)
                and wavenumber_max >= float(file_nu_max)
            ):
                return (
                    group["molec_id"][:],
                    group["local_iso_id"][:],
                    group["nu"][:],
                    group["sw"][:],
                    group["db_params"][:],
                )

            molec_chunks = []
            iso_chunks = []
            nu_chunks = []
            sw_chunks = []
            db_chunks = []

            for start in range(0, n_lines, read_chunk):
                end = min(start + read_chunk, n_lines)
                nu = group["nu"][start:end]
                mask = (nu >= wavenumber_min) & (nu <= wavenumber_max)
                if intensity_threshold > 0.0:
                    mask &= group["sw"][start:end] >= intensity_threshold
                if not np.any(mask):
                    continue
                molec_chunks.append(group["molec_id"][start:end][mask])
                iso_chunks.append(group["local_iso_id"][start:end][mask])
                nu_chunks.append(nu[mask])
                sw_chunks.append(group["sw"][start:end][mask])
                db_chunks.append(group["db_params"][start:end][mask])

        def _concat(chunks, dtype):
            if not chunks:
                return np.array([], dtype=dtype)
            return np.concatenate(chunks)

        return (
            _concat(molec_chunks, np.uint32),
            _concat(iso_chunks, np.uint32),
            _concat(nu_chunks, np.float64),
            _concat(sw_chunks, np.float64),
            np.concatenate(db_chunks) if db_chunks else np.empty(
                (0, len(HITRANReader.header)), dtype=np.float64
            ),
        )


def scan_line_list(file_path: str) -> Tuple[float, float]:
    """Return (nu_min, nu_max) for HITRAN or HDF5 line lists."""
    if detect_line_list_format(file_path) == "hdf5":
        return HDF5Reader.scan_file(file_path)
    return HITRANReader.scan_par_file(file_path)


def read_line_list(
    file_path: str,
    wavenumber_min: float,
    wavenumber_max: float,
    intensity_threshold: float = 0.0,
):
    """Load filtered line-list columns from HITRAN or HDF5 input."""
    if detect_line_list_format(file_path) == "hdf5":
        return HDF5Reader.read_file(
            file_path,
            wavenumber_min,
            wavenumber_max,
            intensity_threshold,
        )
    return HITRANReader.read_par_file(
        file_path,
        wavenumber_min,
        wavenumber_max,
        intensity_threshold,
    )
