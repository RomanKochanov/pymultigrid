"""Convert HITRAN line lists to fast-read binary formats."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict

import h5py
import numpy as np

from .reader import HITRANReader

DEFAULT_BATCH_SIZE = 100_000
HDF5_FORMAT_VERSION = 1
HDF5_GROUP = "lines"


def _init_hdf5_datasets(
    handle: h5py.File,
    *,
    batch_size: int,
) -> Dict[str, h5py.Dataset]:
    """Create resizable, chunked column datasets for streaming writes."""
    chunk = (batch_size,)
    chunk_2d = (batch_size, len(HITRANReader.header))
    group = handle.create_group(HDF5_GROUP)
    specs = {
        "molec_id": (np.uint32, chunk),
        "local_iso_id": (np.uint32, chunk),
        "nu": (np.float64, chunk),
        "sw": (np.float64, chunk),
        "db_params": (np.float64, chunk_2d),
    }
    datasets: Dict[str, h5py.Dataset] = {}
    for name, (dtype, chunks) in specs.items():
        datasets[name] = group.create_dataset(
            name,
            shape=(0,) if name != "db_params" else (0, len(HITRANReader.header)),
            maxshape=(None,) if name != "db_params" else (None, len(HITRANReader.header)),
            dtype=dtype,
            chunks=chunks,
            compression=None,
        )
    return datasets


def convert_hitran_to_hdf5(
    input_path: str,
    output_path: str,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, object]:
    """Stream a HITRAN .par file into a columnar HDF5 line list."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input line list not found: {in_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    buffers = {
        "molec_id": np.empty(batch_size, dtype=np.uint32),
        "local_iso_id": np.empty(batch_size, dtype=np.uint32),
        "nu": np.empty(batch_size, dtype=np.float64),
        "sw": np.empty(batch_size, dtype=np.float64),
        "db_params": np.empty((batch_size, len(HITRANReader.header)), dtype=np.float64),
    }

    stats: Dict[str, object] = {
        "lines_read": 0,
        "lines_written": 0,
        "lines_skipped": 0,
        "nu_min": float("inf"),
        "nu_max": float("-inf"),
        "molecule_counts": {},
    }
    mol_counts: Dict[int, int] = {}
    nu_min = float("inf")
    nu_max = float("-inf")
    batch_pos = 0
    t0 = time.perf_counter()

    with h5py.File(out_path, "w") as handle:
        datasets = _init_hdf5_datasets(handle, batch_size=batch_size)
        handle.attrs["format_version"] = HDF5_FORMAT_VERSION
        handle.attrs["source_format"] = "HITRAN"
        handle.attrs["db_param_columns"] = np.asarray(HITRANReader.header, dtype="S")

        def flush_batch() -> None:
            nonlocal batch_pos
            if batch_pos == 0:
                return
            start = datasets["molec_id"].shape[0]
            end = start + batch_pos
            for name, dataset in datasets.items():
                dataset.resize(end, axis=0)
                dataset[start:end] = buffers[name][:batch_pos]
            batch_pos = 0

        with open(in_path, "r", encoding="utf-8", errors="ignore") as source:
            for raw in source:
                stats["lines_read"] = int(stats["lines_read"]) + 1
                parsed = HITRANReader._parse_line(raw)
                if parsed[0] is None:
                    stats["lines_skipped"] = int(stats["lines_skipped"]) + 1
                    continue

                molec_id, local_iso_id, nu, sw, db_params = parsed
                buffers["molec_id"][batch_pos] = molec_id
                buffers["local_iso_id"][batch_pos] = local_iso_id
                buffers["nu"][batch_pos] = nu
                buffers["sw"][batch_pos] = sw
                buffers["db_params"][batch_pos] = db_params

                nu_min = min(nu_min, nu)
                nu_max = max(nu_max, nu)
                mol_counts[molec_id] = mol_counts.get(molec_id, 0) + 1

                batch_pos += 1
                if batch_pos == batch_size:
                    flush_batch()

            flush_batch()

        n_lines = datasets["molec_id"].shape[0]
        if n_lines == 0:
            raise ValueError(f"No spectral lines parsed from {in_path}")

        handle.attrs["n_lines"] = n_lines
        handle.attrs["nu_min"] = nu_min
        handle.attrs["nu_max"] = nu_max

    elapsed_s = time.perf_counter() - t0
    input_size = in_path.stat().st_size
    output_size = out_path.stat().st_size

    stats["lines_written"] = n_lines
    stats["nu_min"] = nu_min
    stats["nu_max"] = nu_max
    stats["molecule_counts"] = mol_counts
    stats["elapsed_s"] = elapsed_s
    stats["input_size_bytes"] = input_size
    stats["output_size_bytes"] = output_size
    stats["output_path"] = str(out_path)
    stats["input_path"] = str(in_path)
    return stats


def print_convert_stats(stats: Dict[str, object]) -> None:
    """Print a human-readable summary after conversion."""
    mol_counts = stats["molecule_counts"]
    assert isinstance(mol_counts, dict)
    dominant_mol = max(mol_counts, key=mol_counts.get) if mol_counts else None

    print(f"Converted {stats['input_path']} -> {stats['output_path']}")
    print(f"  Lines read:     {stats['lines_read']:,}")
    print(f"  Lines written:  {stats['lines_written']:,}")
    print(f"  Lines skipped:  {stats['lines_skipped']:,}")
    print(f"  Wavenumber range: {stats['nu_min']:.6f} - {stats['nu_max']:.6f} cm-1")
    print(f"  Molecule IDs:   {len(mol_counts)} unique")
    if dominant_mol is not None:
        print(
            f"  Dominant mol_id: {dominant_mol} "
            f"({mol_counts[dominant_mol]:,} lines)"
        )
    print(
        f"  Input size:     {stats['input_size_bytes']:,} bytes "
        f"({stats['input_size_bytes'] / 1e6:.2f} MB)"
    )
    print(
        f"  Output size:    {stats['output_size_bytes']:,} bytes "
        f"({stats['output_size_bytes'] / 1e6:.2f} MB)"
    )
    print(f"  Elapsed time:   {stats['elapsed_s']:.3f} s")


def run_convert(
    *,
    input_path: str,
    output_path: str,
    output_format: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Dispatch conversion to the requested output format."""
    if output_format == "hdf5":
        stats = convert_hitran_to_hdf5(
            input_path,
            output_path,
            batch_size=batch_size,
        )
        print_convert_stats(stats)
        return
    raise ValueError(f"Unsupported output format: {output_format!r}")
