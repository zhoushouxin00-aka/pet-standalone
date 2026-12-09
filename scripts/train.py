"""Train public PET in a direct-label phase followed by conservative fine-tuning."""

import argparse
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def dataset(path, *, conservative, auxiliary):
    energy = {"key": "e", "unit": "eV", "forces": False, "stress": False}
    if conservative:
        energy.update(forces={"key": "f"}, stress={"key": "s"})

    targets = {"energy": energy}
    if auxiliary:
        targets.update(
            {
                "non_conservative_force": {
                    "key": "f",
                    "quantity": "force",
                    "unit": "eV/angstrom",
                    "sample_kind": "atom",
                    "type": {"cartesian": {"rank": 1}},
                },
                "non_conservative_stress": {
                    "key": "s",
                    "quantity": "stress",
                    "unit": "eV/angstrom^3",
                    "sample_kind": "system",
                    "type": {"cartesian": {"rank": 2}},
                },
            }
        )
    return {
        "systems": {"read_from": str(path), "length_unit": "angstrom"},
        "targets": targets,
    }


def run_phase(directory, options):
    directory.mkdir()
    options_path = directory / "options.yaml"
    OmegaConf.save(options, options_path)
    subprocess.run(
        [
            sys.executable, "-m", "metatrain", "train",
            options_path.name, "--output", "model.pt",
        ],
        cwd=directory,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, help="directory holding train/val/test")
    args = parser.parse_args()

    data_dir = (args.data_dir or ROOT / "data/prepared" / args.profile).resolve()
    for split in ("train", "val", "test"):
        if not (data_dir / split / "ns.npy").is_file():
            parser.error(f"missing prepared split: {data_dir / split}; run prepare_data.py")

    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        parser.error(f"run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create(dataset(data_dir / "test", conservative=True, auxiliary=False)),
        run_dir / "evaluate.yaml",
    )

    base = OmegaConf.load(CONFIG / "pet.yaml")
    base.device = args.device
    smoke = OmegaConf.load(CONFIG / "smoke.yaml") if args.profile == "smoke" else {}

    direct = OmegaConf.merge(
        base,
        smoke,
        {
            "training_set": dataset(data_dir / "train", conservative=False, auxiliary=True),
            "validation_set": dataset(data_dir / "val", conservative=False, auxiliary=True),
        },
    )
    run_phase(run_dir / "direct", direct)

    conservative = OmegaConf.merge(
        base,
        OmegaConf.load(CONFIG / "conservative.yaml"),
        smoke,
        {
            "training_set": dataset(data_dir / "train", conservative=True, auxiliary=True),
            "validation_set": dataset(data_dir / "val", conservative=True, auxiliary=True),
            "architecture": {
                "training": {
                    "finetune": {
                        "read_from": str(run_dir / "direct/model.ckpt"),
                        "method": "full",
                    }
                }
            },
        },
    )
    run_phase(run_dir / "conservative", conservative)

    print(f"Exported PET: {run_dir / 'conservative/model.pt'}", flush=True)


if __name__ == "__main__":
    main()
