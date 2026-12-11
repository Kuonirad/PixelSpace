from pixelspace.training.cli import training_parser
from pixelspace.training.fit import fit_generator


if __name__ == "__main__":
    parser = training_parser("Fit raster transition counts on clean images.", "raster.npz")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    fit_generator(args.root, args.manifest, args.output, device=args.device)
    print(f"Wrote {args.output}")
