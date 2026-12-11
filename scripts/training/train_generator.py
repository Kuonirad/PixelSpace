from pixelspace.training.cli import training_args
from pixelspace.training.fit import fit_generator


if __name__ == "__main__":
    args = training_args("Fit raster transition counts on clean images.", "raster.npz")
    fit_generator(args.root, args.manifest, args.output)
    print(f"Wrote {args.output}")
