# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


"""Runs Hamiltonian Monte Carlo (HMC) for FLIP datasets."""

from __future__ import annotations

import argparse
import os.path
from typing import TYPE_CHECKING

from flipv3.constants import DEFAULT_HYPERPARAMS
from flipv3.k50_models import get_k50_instance
from flipv3.nuclease_models import get_nuc_instance
from flipv3.pdz3_models import get_pdz3_instance
from flipv3.trpb_models import get_trpb_instance
from scistanpy.defaults import DEFAULT_SEED
from scistanpy.model.results.hmc import SampleResults, load_converted, sampling_complete

if TYPE_CHECKING:
    from scistanpy.model.model import Model

# Define valid combinations of dataset and subset.
VALID_COMBINATIONS = {
    "trpb": {
        "libA",
        "libB",
        "libC",
        "libD",
        "libE",
        "libF",
        "libG",
        "libH",
        "libI",
        "four-site",
    },
    "pdz": {"cript-c", "cript-n", "cis", "trans-1", "trans-2"},
    "nuc": {"G1", "G2", "G3", "G4"},
    "k50": {None},
}


def define_base_parser() -> argparse.ArgumentParser:
    """Defines the base parser shared by all pipelines."""
    # Build the base parser
    parser = argparse.ArgumentParser(add_help=False)

    # A few required arguments
    required_group = parser.add_argument_group("required arguments")
    required_group.add_argument(
        "--dataset",
        type=str,
        choices=["trpb", "pdz", "nuc", "k50"],
        required=True,
        help="Datset on which to run HMC.",
    )
    required_group.add_argument(
        "--subset",
        type=str,
        required=False,
        help="Name of the specific dataset to use (e.g., libA for trpb)",
        default=None,
    )
    required_group.add_argument(
        "--fitness_dist",
        type=str,
        choices=["exponential", "gamma", "lomax"],
        required=False,
        default=None,
        help="Distribution that defines the mean rate of the model.",
    )
    required_group.add_argument(
        "--growth_curve",
        type=str,
        choices=["exponential", "sigmoid"],
        required=False,
        default=None,
        help="Growth function to use. Required for trpb and pdz datasets.",
    )
    required_group.add_argument(
        "--flip_data",
        type=str,
        required=True,
        help="Path to the folder containing all raw flip data.",
    )
    required_group.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to the folder where the output will be saved.",
    )

    # Now some optionals
    optional_group = parser.add_argument_group("optional arguments")
    optional_group.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility. Default = {DEFAULT_SEED}.",
    )
    optional_group.add_argument(
        "--use_dask",
        action="store_true",
        help="Use Dask when possible.",
    )

    # Now some hyperparameters that can be overridden
    hyperparam_group = parser.add_argument_group(
        "hyperparameters",
        description="Hyperparameter values. Individual args ignored when not relevant.",
    )
    for k, v in DEFAULT_HYPERPARAMS.items():
        hyperparam_group.add_argument(
            f"--{k}",
            type=float,
            default=None,
            help=f"{k} hyperparameter. Default = {v}.",
        )
    hyperparam_group.add_argument(
        "--centered",
        action="store_false",
        dest="noncentered",
        help=(
            "By default, models are non-centered. Set this flag to use a centered "
            "parameterization instead."
        ),
    )
    hyperparam_group.add_argument(
        "--experimental_dist",
        type=str,
        choices=["normal", "lognormal"],
        default="lognormal",
        help=(
            "When modeling experimental noise, do we model it as a normal distribution "
            "or a lognormal distribution? Default is lognormal."
        ),
    )

    return parser


def parse_args():
    """Parse command line arguments."""
    # Build the parser specifically for this pipeline
    parser = argparse.ArgumentParser(
        description="Run HMC for FLIP datasets.",
        parents=[define_base_parser()],
    )

    # Add arguments specific to this pipeline
    optional_group = parser._action_groups[3]  # pylint: disable=protected-access
    assert optional_group.title == "optional arguments"
    optional_group.add_argument(
        "--n_chains",
        type=int,
        default=8,
        help="Number of chains to run. Default = 8.",
    )
    optional_group.add_argument(
        "--n_warmup",
        type=int,
        default=2000,
        help="Number of warmup iterations. Default = 2000.",
    )
    optional_group.add_argument(
        "--n_samples",
        type=int,
        default=2000,
        help="Number of samples to draw after warmup. Default = 2000.",
    )
    optional_group.add_argument(
        "--force_compile",
        action="store_true",
        help="Force compilation of the model even if it is already compiled.",
    )
    optional_group.add_argument(
        "--conversion_catchup",
        action="store_true",
        help=(
            "If set, the pipeline will not run HMC but will instead catch up on "
            "previous runs that failed during the csv-to-nc conversion step."
        ),
    )
    optional_group.add_argument(
        "--amlt_ckpt",
        action="store_true",
        help=(
            "Set if running on Amulet and we want to be able to recover from a checkpoint "
            "state if one was set. Checkpointing is minimal due to the sequential "
            "nature of HMC, but it is helpful for restarting during (1) the csv-to-nc "
            "conversion step or (2) calculation of diagnostics, as these are the "
            "steps most likely to fail due to disk issues and/or when resources "
            "appear idle and so are terminated by AML. If set, the pipeline will "
            "look at outputs and automatically determine where to restart from."
        ),
    )

    return parser.parse_args()


def check_base_args(args: argparse.Namespace) -> None:
    """Checks command line arguments shared by all pipelines"""
    # Check if the dataset and subset are valid
    if args.dataset not in VALID_COMBINATIONS:
        raise ValueError(f"Invalid dataset: {args.dataset}.")
    if args.subset not in VALID_COMBINATIONS[args.dataset]:
        raise ValueError(
            f"Invalid subset for {args.dataset}: {args.subset}. Options are: "
            f"{', '.join(VALID_COMBINATIONS[args.dataset])}."
        )

    # Flip data dir must exist
    if not os.path.exists(args.flip_data):
        raise ValueError(f"Flip data directory does not exist: {args.flip_data}.")

    # Output dir must exist
    if not os.path.exists(args.output_dir):
        raise ValueError(f"Output directory does not exist: {args.output_dir}.")

    # Seed must be a positive integer
    if args.seed <= 0:
        raise ValueError("Seed must be a positive integer.")

    # If dataset is trpb or pdz, growth_curve is required
    if args.dataset in {"trpb", "pdz"} and args.growth_curve is None:
        raise ValueError(
            f"Growth curve is required for dataset {args.dataset} but was not provided."
        )

    # If the dataset is anything but k50, then there must be a subset and there
    # must be a fitness distribution
    if args.dataset != "k50":
        if args.subset is None:
            raise ValueError(
                f"Subset is required for dataset {args.dataset} but was not provided."
            )
        if args.fitness_dist is None:
            raise ValueError(
                f"Fitness distribution is required for dataset {args.dataset} but "
                "was not provided."
            )


def check_args(args: argparse.Namespace) -> None:
    """Checks command line arguments for validity."""
    # Check base arguments
    check_base_args(args)

    # `amlt_ckpt` and `conversion_catchup` cannot both be set
    if args.amlt_ckpt and args.conversion_catchup:
        raise ValueError("Cannot set both amlt_ckpt and conversion_catchup to True.")

    # Chains, warmup, and samples must be positive integers
    for arg in ("n_chains", "n_warmup", "n_samples"):
        if getattr(args, arg) <= 0:
            raise ValueError(f"{arg} must be a positive integer.")


def prep_run(args: argparse.Namespace) -> "Model":
    """
    Preps for the run by creating the output directory, loading the data, and
    instantiating the model.
    """
    # Finalize the output path. This is the provided output location with additional
    # folders for the dataset and subset added on.
    args.output_dir = os.path.join(
        args.output_dir, args.dataset, args.subset if args.subset else ""
    )
    os.makedirs(args.output_dir, exist_ok=True)

    # Build the model instance
    if args.dataset in {"trpb", "pdz"}:

        # Build shared kwargs
        instance_kwargs = {
            "filepath": os.path.join(
                args.flip_data, "counts", args.dataset, args.subset
            ),
            "growth_curve": args.growth_curve,
            "growth_rate": args.fitness_dist,
        }

        # Select the right factory function and finalize kwargs
        if args.dataset == "trpb":
            instance_factory = get_trpb_instance
            instance_kwargs["filepath"] += ".csv"
            instance_kwargs["lib"] = args.subset
        else:
            instance_factory = get_pdz3_instance
            instance_kwargs["filepath"] += ".tsv"

    elif args.dataset == "nuc":

        # Build shared kwargs
        instance_kwargs = {
            "dirpath": os.path.join(args.flip_data, "counts", "nuclease"),
            "lib": args.subset,
            "dist": args.fitness_dist,
        }

        # Select instance factory
        instance_factory = get_nuc_instance

    elif args.dataset == "k50":

        # Build shared kwargs
        instance_kwargs = {
            "data_dir": os.path.join(args.flip_data, "counts", "tsuboyama")
        }

        # Select instance factory
        instance_factory = get_k50_instance

    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # Add hyperparameters that are provided
    instance_kwargs.update(
        {
            k: v
            for k, v in vars(args).items()
            if k in DEFAULT_HYPERPARAMS and v is not None
        }
    )

    # The below are relevant only for non-K50 datasets
    if args.dataset != "k50":
        instance_kwargs["noncentered"] = args.noncentered
        instance_kwargs["experimental_dist"] = args.experimental_dist

    return instance_factory(**instance_kwargs)


def run_hmc(args: argparse.Namespace) -> None:
    """Run HMC for the specified dataset and model."""
    # Prepare the run
    model = prep_run(args)
    model_name = f"{args.dataset}_{args.subset}_{args.fitness_dist}"
    if args.growth_curve:
        model_name += f"_{args.growth_curve}"

    # Print the model summary before running HMC
    print("Model summary:")
    print(model)

    # If running on amulet, we want to make sure we're checking the actual output
    # directory, not the dirsync directory
    amlt_output_dir = (
        os.path.join(
            os.environ["AMLT_OUTPUT_DIR"],
            args.dataset,
            args.subset if args.subset else "",
        )
        if args.amlt_ckpt
        else None
    )

    # If running with Amulet checkpointing enabled, check for existing diagnosed
    # netcdf to report diagnostics from. We mainly need this when log streaming
    # failed during or prior to diagnostics reporting.
    converted_kwargs = {
        "outdir": amlt_output_dir,
        "expected_samples": args.n_samples,
        "expected_chains": args.n_chains,
        "allow_missing": True,
    }
    if (
        args.amlt_ckpt
        and (res := load_converted(diagnosed=True, **converted_kwargs)) is not None
    ):
        print(
            "Detected that diagnostics are already calculated. Displaying diagnostics..."
        )
        res.identify_failed_diagnostics()
        return

    # If running with Amulet checkpointing enabled and we do not detect a diagnosed
    # file, check for existing netcdf to restart from for diagnostics calculation.
    if (
        args.amlt_ckpt
        and (res := load_converted(diagnosed=False, **converted_kwargs)) is not None
    ):
        print(
            "Detected that csv-to-nc conversion is complete. Starting at diagnostics "
            "calculation."
        )

    # If we are catching up due to a failed csv-to-nc conversion OR if we are running
    # on Amulet with checkpointing AND we detect that sampling is complete but
    # that diagnostics have not been run.
    elif args.conversion_catchup or (
        args.amlt_ckpt and sampling_complete(**converted_kwargs)
    ):

        # Report
        if args.amlt_ckpt:
            print(
                "Detected that sampling is complete but that conversion to NetCDF "
                "failed. Starting at conversion from csv to nc."
            )

        # Load the fit object from the csv files
        res = SampleResults(
            model=model,
            results=os.path.join(
                amlt_output_dir if args.amlt_ckpt else args.output_dir,
                f"{model_name}*.csv",
            ),
            use_dask=args.use_dask,
        )

    else:
        # Run HMC
        res = model.mcmc(
            output_dir=args.output_dir,
            force_compile=args.force_compile,
            model_name=model_name,
            chains=args.n_chains,
            seed=args.seed,
            iter_warmup=args.n_warmup,
            iter_sampling=args.n_samples,
            show_console=True,
            refresh=10,
            use_dask=args.use_dask,
        )

    # Run diagnostics on the results
    print("Running diagnostics...")
    _ = res.diagnose()

    # Save the inference object with diagnostics completed
    print("Saving updated results...")
    res.save_netcdf(os.path.join(args.output_dir, f"{model_name}_diagnosed.nc"))


def main():
    """Main function to run HMC for FLIP datasets."""
    # Parse command line arguments
    args = parse_args()

    # Check arguments
    check_args(args)

    # Run HMC
    run_hmc(args)


if __name__ == "__main__":
    main()
