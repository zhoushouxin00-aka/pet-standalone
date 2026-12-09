#!/usr/bin/env python3
"""Convert the bundled OMat24 ASE LMDB shards to Metatrain MemmapDataset."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import decompress

import lmdb
import numpy as np
from ase import Atoms
from ase.io import write
from ase.io.jsonio import decode
from ase.stress import voigt_6_to_full_3x3_stress


REPO = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


@contextmanager
def open_shard(path):
    with lmdb.open(str(path), subdir=False, readonly=True, lock=False) as db:
        with db.begin() as transaction:
            yield transaction


def shard_counts(shard):
    with np.load(shard.with_name("metadata.npz"), allow_pickle=False) as metadata:
        counts = metadata["natoms"].astype(np.int64, copy=False)
    with open_shard(shard) as transaction:
        row_count = decode(decompress(transaction.get(b"nextid")).decode()) - 1
    if counts.shape != (row_count,) or np.any(counts < 1):
        raise ValueError(f"Atom-count metadata does not match {shard}")
    return counts


def rows(shard, indices) -> Iterator[dict]:
    with open_shard(shard) as transaction:
        for index in indices:
            payload = transaction.get(str(int(index) + 1).encode())
            if payload is None:
                raise ValueError(f"{shard}: missing ASE row {int(index) + 1}")
            yield decode(decompress(payload).decode())


def select_rows(shard, counts, split, train_elements):
    """Keep CPU smoke structures small and use known elements in validation/test."""
    selected = []
    requested = 4 if split == "train" else 1
    candidates = np.argsort(counts, kind="stable")
    for index, row in zip(candidates, rows(shard, candidates), strict=True):
        elements = set(row["numbers"])
        if split == "train":
            train_elements.update(elements)
        elif not elements.issubset(train_elements):
            continue
        selected.append(index)
        if len(selected) == requested:
            return np.array(selected, dtype=np.int64)
    raise ValueError(f"{shard}: could not select {requested} smoke structures")


def write_split(destination, source, split, smoke, train_elements):
    shards = sorted((source / split).glob(f"*/{split}.aselmdb"))
    if not shards:
        raise ValueError(f"No {split} shards under {source / split}")
    selections = []
    for shard in shards:
        counts = shard_counts(shard)
        indices = select_rows(shard, counts, split, train_elements) if smoke else None
        selected_counts = counts if indices is None else counts[indices]
        selections.append((shard, selected_counts, indices))

    counts = np.concatenate([counts for _, counts, _ in selections])
    offsets = np.empty(len(counts) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts, out=offsets[1:])
    num_structures = len(counts)
    num_atoms = int(offsets[-1])
    destination.mkdir()
    np.save(destination / "ns.npy", np.int64(num_structures))
    np.save(destination / "na.npy", offsets)

    # File names and dtypes are the documented Metatrain MemmapDataset format.
    layouts = {
        "a": ("int32", (num_atoms,)),
        "x": ("float32", (num_atoms, 3)),
        "c": ("float32", (num_structures, 3, 3)),
        "e": ("float32", (num_structures, 1)),
        "f": ("float32", (num_atoms, 3)),
        "s": ("float32", (num_structures, 3, 3)),
    }
    arrays = {
        key: np.memmap(destination / f"{key}.bin", dtype=dtype, shape=shape, mode="w+")
        for key, (dtype, shape) in layouts.items()
    }
    first_test_structure = None
    index = 0
    for shard, selected_counts, selected_indices in selections:
        indices = selected_indices
        if indices is None:
            indices = range(len(selected_counts))
        for row in rows(shard, indices):
            atoms = slice(offsets[index], offsets[index + 1])
            if len(row["numbers"]) != counts[index] or not np.all(row["pbc"]):
                raise ValueError(f"{shard}: unexpected atom count or non-periodic cell")
            arrays["a"][atoms] = row["numbers"]
            arrays["x"][atoms] = row["positions"]
            arrays["c"][index] = row["cell"]
            arrays["e"][index] = row["energy"]
            arrays["f"][atoms] = row["forces"]
            arrays["s"][index] = voigt_6_to_full_3x3_stress(row["stress"])
            if split == "test" and index == 0:
                first_test_structure = Atoms(
                    numbers=row["numbers"],
                    positions=row["positions"],
                    cell=row["cell"],
                    pbc=row["pbc"],
                )
            index += 1
        print(f"{split}: {shard.parent.name} ({index:,}/{num_structures:,})", flush=True)

    for array in arrays.values():
        array.flush()
    if first_test_structure is not None:
        write(destination.parent / "input.extxyz", first_test_structure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--raw-dir", type=Path, default=REPO / "data/omat24-1pct/raw")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = (args.output_dir or REPO / "data/prepared" / args.profile).absolute()
    if destination.exists():
        parser.error(
            f"Output directory already exists: {destination}. "
            "Select --output-dir to write a new dataset."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        train_elements = set()
        for split in SPLITS:
            write_split(
                staging / split, args.raw_dir, split, args.profile == "smoke", train_elements
            )
        staging.rename(destination)
    print(f"Prepared {args.profile} data in {destination}")


if __name__ == "__main__":
    main()
