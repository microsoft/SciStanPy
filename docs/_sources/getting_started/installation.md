# Installation

SciStanPy requires Python 3.12 or later. Full Bayesian inference also requires
[CmdStan](https://mc-stan.org/docs/cmdstan-guide/), which SciStanPy installs for you,
and CmdStan needs a C++ toolchain.

## Install SciStanPy

Clone the repository and install it with `pip`:

```bash
git clone https://github.com/microsoft/scistanpy.git
cd scistanpy
pip install .
```

This installs SciStanPy and its Python dependencies, including PyTorch, CmdStanPy,
and ArviZ.

```{tip}
For GPU-accelerated MAP estimation, install a CUDA-enabled build of PyTorch
*before* installing SciStanPy, following the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/).
```

## Install CmdStan

SciStanPy samples posteriors with CmdStan, which is installed with a single command:

```bash
install_cmdstan
```

This downloads and builds the latest CmdStan release in `~/.cmdstan`. Building
requires a C++ compiler and `make`. On Linux, install them with your package manager
(for example, `sudo apt install build-essential`). On macOS, install the Xcode
command-line tools (`xcode-select --install`). On Windows, run
`install_cmdstan --compiler` to install a toolchain as well. See the
[CmdStanPy installation guide](https://mc-stan.org/cmdstanpy/installation.html) for
details and troubleshooting.

## Development environment

To contribute to SciStanPy, or to use the same environment as its developers, create
the conda environment instead. It includes CmdStan, Jupyter, the test suite's
dependencies, and the tools needed to build this documentation:

```bash
git clone https://github.com/microsoft/scistanpy.git
cd scistanpy
conda env create -f conda.yml
conda activate scistanpy
```

## Check the installation

This short script fits a model to eight coin flips. It compiles a Stan program, so
the first run takes up to a minute:

```python
import numpy as np
import scistanpy as ssp


class Coin(ssp.Model):
    def __init__(self, heads, flips):
        super().__init__(default_data={"heads": heads})
        self.p = ssp.parameters.Beta(alpha=1.0, beta=1.0)
        self.heads = ssp.parameters.Binomial(N=flips, theta=self.p)


results = Coin(heads=np.array(6), flips=8).mcmc()
print(results.inference_obj.posterior["p"].mean().item())  # About 0.7
```

If it prints a number close to 0.7, you are ready for the {doc}`quickstart`.
