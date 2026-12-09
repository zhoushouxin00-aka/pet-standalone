"""Predict PET energy and forces, and optionally stress, for ASE input files."""

from _ase_io import has_bulk_cell, store_prediction, structure_parser, write_structures


def main():
    parser = structure_parser(__doc__)
    parser.add_argument(
        "--stress", action="store_true", help="Include stress for fully periodic structures"
    )
    args = parser.parse_args()

    def predict(atoms, frame):
        if args.stress and not has_bulk_cell(atoms):
            raise ValueError(f"Stress requires a fully periodic, nonzero cell (frame {frame})")
        store_prediction(atoms, stress=args.stress)

    count = write_structures(args, predict)
    print(f"Wrote {count} predicted structures to {args.output}")


if __name__ == "__main__":
    main()
