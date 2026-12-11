from pixelspace.training.cli import training_args
from pixelspace.training.fit import fit_reward


if __name__ == "__main__":
    args = training_args("Fit artifact probabilities from paired masks.", "artifact.npz")
    fit_reward(args.root, args.manifest, args.output)
    print(f"Wrote {args.output}")
