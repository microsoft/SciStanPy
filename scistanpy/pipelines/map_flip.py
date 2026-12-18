# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


"""Same layout as `mcmc_flip.py` but with the `map` pipeline."""

import argparse
import os.path

import torch

from scistanpy.defaults import DEFAULT_EARLY_STOP, DEFAULT_LR, DEFAULT_N_EPOCHS
from scistanpy.pipelines.mcmc_flip import check_base_args, define_base_parser, prep_run


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    # Build the parser specifically for this pipeline
    parser = argparse.ArgumentParser(
        description="Maximum a posteriori (MAP) estimation for FLIP datasets.",
        parents=[define_base_parser()],
    )

    # Add options specific to this pipeline
    optional_group = parser._action_groups[3]  # pylint: disable=protected-access
    assert optional_group.title == "optional arguments"
    optional_group.add_argument(
        "--n_epochs",
        type=int,
        default=DEFAULT_N_EPOCHS,
        help=(
            "Maximum number of passes over the data during optimization. "
            f"Default = {DEFAULT_N_EPOCHS}."
        ),
    )
    optional_group.add_argument(
        "--early_stopping",
        type=int,
        default=DEFAULT_EARLY_STOP,
        help=(
            "Number of epochs to wait before stopping if the loss does not improve. "
            f"Default = {DEFAULT_EARLY_STOP}."
        ),
    )
    optional_group.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LR,
        help=f"Learning rate for the optimizer. Default = {DEFAULT_LR}.",
    )
    optional_group.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        choices=["cpu"]
        + (
            list(map(str, range(torch.cuda.device_count())))
            if torch.cuda.is_available()
            else []
        ),
        help=(
            "Device to run the model on. Default = "
            f"{'0' if torch.cuda.is_available() else 'cpu'}."
        ),
    )
    optional_group.add_argument(
        "--sample_batch_size",
        type=int,
        default=1,
        help="Batch size for sampling. Default = 1.",
    )

    return parser.parse_args()


def check_args(args: argparse.Namespace) -> None:
    """Check the arguments for the pipeline."""
    # Check the base arguments
    check_base_args(args)

    # Epochs, early stopping, and learning rate must be positive
    for attr in ("n_epochs", "early_stopping", "lr"):
        if getattr(args, attr) <= 0:
            raise ValueError(f"{attr} must be greater than 0.")


def run_map(args: argparse.Namespace) -> None:
    """Run the MAP pipeline."""
    # Prepare the run
    model = prep_run(args)

    # Run MAP estimation. CUDA device indices are passed to torch as integers.
    map_result = model.map(
        epochs=args.n_epochs,
        early_stop=args.early_stopping,
        lr=args.lr,
        device=int(args.device) if args.device.isdigit() else args.device,
        seed=args.seed,
    )

    # Save the loss curve
    base_outfile = (
        f"{args.dataset}_{args.subset}_{args.fitness_dist}_{args.growth_curve}"
    )
    map_result.losses.to_csv(
        os.path.join(args.output_dir, f"{base_outfile}_loss-curve.csv"), index=False
    )

    # Draw samples from the MAP fit
    nc_filename = os.path.join(args.output_dir, f"{base_outfile}_samples.nc")
    inference_kwargs = {
        "seed": args.seed,
        "batch_size": args.sample_batch_size,
        "use_dask": args.use_dask,
    }
    if args.use_dask:
        inference_kwargs["netcdf_filename"] = nc_filename
    samples = map_result.get_inference_obj(**inference_kwargs)

    # The sample has already been saved if using Dask. Otherwise, save it here.
    if not args.use_dask:
        samples.save_netcdf(nc_filename)


def main():
    """Main function to run the pipeline."""
    # Parse the arguments
    args = parse_args()

    # Check the arguments
    check_args(args)

    # Run the pipeline
    run_map(args)


if __name__ == "__main__":
    main()
