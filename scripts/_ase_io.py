"""Shared input and output for PET commands that operate on ASE structures."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import iread, write


def structure_parser(description):
    parser = ArgumentParser(description=description)
    parser.add_argument("--model", type=Path, required=True, help="Exported PET .pt model")
    parser.add_argument("--input", type=Path, required=True, help="ASE-readable structures")
    parser.add_argument("--input-format", help="ASE format override, e.g. vasp or extxyz")
    parser.add_argument("--output", type=Path, required=True, help="Output .extxyz file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--extensions-directory", type=Path, help="Model extension directory")
    return parser


def write_structures(args, transform):
    """Run a transform for each input frame and publish the completed result."""
    from metatomic_ase import MetatomicCalculator

    input_path = args.input.resolve()
    model_path = args.model.resolve()
    output_path = args.output.resolve()
    if output_path in (input_path, model_path):
        raise ValueError("Output must differ from the input structures and model")

    calculator = MetatomicCalculator(
        model_path, device=args.device, extensions_directory=args.extensions_directory
    )
    frames = iread(
        input_path, index=":", format=args.input_format, do_not_split_by_at_sign=True
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_path.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            for count, atoms in enumerate(frames, start=1):
                if len(atoms) == 0:
                    raise ValueError(f"Frame {count} is empty")
                atoms.calc = calculator
                transform(atoms, count)
                write(temporary, atoms, format="extxyz")
        if count == 0:
            raise ValueError(f"No structures found in {input_path}")
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return count


def has_bulk_cell(atoms):
    return atoms.pbc.all() and atoms.cell.volume > 0


def store_prediction(atoms, *, stress):
    """Write raw model predictions under the canonical ASE result names."""
    results = {
        "energy": atoms.get_potential_energy(apply_constraint=False),
        "forces": atoms.get_forces(apply_constraint=False),
    }
    if stress:
        results["stress"] = atoms.get_stress(apply_constraint=False)
    for key, value in results.items():
        if not np.isfinite(value).all():
            raise ValueError(f"PET returned non-finite {key}")

    # ASE's extxyz writer stores calculator outputs in these names.
    for key in ("energy", "forces", "stress"):
        atoms.info.pop(key, None)
        atoms.arrays.pop(key, None)
    atoms.calc = SinglePointCalculator(atoms, **results)
