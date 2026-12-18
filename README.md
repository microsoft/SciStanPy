# SciStanPy: Bayesian modeling for scientists

**[Documentation](https://microsoft.github.io/scistanpy/)** |
**[Quickstart](https://microsoft.github.io/scistanpy/getting_started/quickstart.html)** |
**[Examples](https://microsoft.github.io/scistanpy/examples/index.html)**

SciStanPy lets you describe how your data were generated as an ordinary Python
class, then fit it with the best tools available. From one model definition,
SciStanPy

- writes, compiles, and runs an optimized, readable **Stan** program for full
  Bayesian inference with Hamiltonian Monte Carlo;
- builds a **PyTorch** module for fast maximum a posteriori estimation on CPUs or
  GPUs, or for use inside other PyTorch code;
- simulates from the prior with **NumPy and SciPy** for prior predictive checks and
  simulation studies.

It also provides numerically stable log-space distributions for high-dimensional
compositional and count data, an interactive prior predictive dashboard, every
standard MCMC diagnostic, posterior predictive checks, and out-of-memory handling of
very large posteriors.

```python
import numpy as np
import scistanpy as ssp


class MichaelisMenten(ssp.Model):
    def __init__(self, conc, treated, rate):
        super().__init__(default_data={"rate": rate})
        self.v_max = ssp.parameters.LogNormal(mu=np.log(200.0), sigma=0.5, shape=(2,))
        self.k_m = ssp.parameters.LogNormal(mu=np.log(0.1), sigma=1.0, shape=(2,))
        self.noise = ssp.parameters.HalfNormal(sigma=20.0)
        self.conc = ssp.Constant(conc, togglable=False)
        self.v_max_i = self.v_max[treated]
        self.k_m_i = self.k_m[treated]
        self.expected_rate = self.v_max_i * self.conc / (self.k_m_i + self.conc)
        self.rate = ssp.parameters.Normal(mu=self.expected_rate, sigma=self.noise)


model = MichaelisMenten(conc, treated, rate)
model.prior_predictive()  # Tune the priors in an interactive dashboard
map_fit = model.map()  # Most probable parameters, with PyTorch
results = model.mcmc()  # Full posterior, with Stan
results.diagnose()  # MCMC diagnostics
results.run_ppc()  # Posterior predictive checks
```

<img src="docs_source/_static/thumbnails/quickstart.png" alt="Posterior Michaelis-Menten curves" width="480">

The [quickstart](https://microsoft.github.io/scistanpy/getting_started/quickstart.html)
walks through this analysis, and the
[examples](https://microsoft.github.io/scistanpy/examples/index.html) cover
hierarchical models, dose–response analysis, growth curves, and deep mutational
scanning.

# Installation

SciStanPy requires Python 3.12 or later. Clone the repository and install it with
`pip`, then install CmdStan:

```bash
git clone https://github.com/microsoft/scistanpy.git
cd scistanpy
pip install .
install_cmdstan
```

Building CmdStan requires a C++ toolchain. See the
[installation guide](https://microsoft.github.io/scistanpy/getting_started/installation.html)
for details, including GPU support.

To contribute to SciStanPy, or to use its development environment, create the conda
environment instead. It includes CmdStan and the tools needed to run the tests and
build the documentation:

```bash
conda env create -f conda.yml
conda activate scistanpy
```

# Citing SciStanPy

If you use SciStanPy in your research, please cite it as described on the
[About page](https://microsoft.github.io/scistanpy/about.html) of the documentation.

# Contributing

This project welcomes contributions and suggestions. Most contributions require you to
agree to a Contributor License Agreement (CLA) declaring that you have the right to,
and actually do, grant us the rights to use your contribution. For details, visit
https://cla.microsoft.com.

When you submit a pull request, a CLA-bot will automatically determine whether you need
to provide a CLA and decorate the PR appropriately (e.g., label, comment). Simply follow the
instructions provided by the bot. You will only need to do this once across all repositories using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/)
or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

# Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft trademarks or logos is subject to and must follow [Microsoft’s Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks). Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks or logos are subject to those third-party’s policies.
