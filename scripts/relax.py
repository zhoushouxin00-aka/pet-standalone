"""Relax positions or positions and periodic cells with an exported PET model."""

import math
import sys

from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

from _ase_io import has_bulk_cell, store_prediction, structure_parser, write_structures


def main():
    parser = structure_parser(__doc__)
    parser.add_argument("--relax-cell", action="store_true", help="Relax the periodic unit cell too")
    parser.add_argument(
        "--fmax", type=float, default=0.05, help="FIRE force threshold (default 0.05 eV/Å)"
    )
    parser.add_argument(
        "--steps", type=int, default=200, help="Maximum steps per structure (default 200)"
    )
    args = parser.parse_args()
    if not math.isfinite(args.fmax) or args.fmax <= 0:
        parser.error("--fmax must be finite and positive")
    if args.steps < 1:
        parser.error("--steps must be positive")

    converged_count = 0

    def relax(atoms, frame):
        nonlocal converged_count
        bulk = has_bulk_cell(atoms)
        if args.relax_cell and not bulk:
            raise ValueError(
                f"Cell relaxation requires a fully periodic, nonzero cell (frame {frame})"
            )
        target = FrechetCellFilter(atoms) if args.relax_cell else atoms
        with FIRE(target, logfile=None) as optimizer:
            converged = bool(optimizer.run(fmax=args.fmax, steps=args.steps))
            atoms.info["relax_converged"] = converged
            atoms.info["relax_steps"] = optimizer.get_number_of_steps()
        converged_count += converged
        store_prediction(atoms, stress=bulk)

    count = write_structures(args, relax)
    print(f"Wrote {count} relaxed structures to {args.output} ({converged_count} converged)")
    if converged_count != count:
        print(
            "Some structures reached the step limit. Check relax_converged in the output.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
