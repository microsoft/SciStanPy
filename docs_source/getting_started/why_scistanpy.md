# Why SciStanPy?

Bayesian inference lets you encode how your data were generated and carry every
source of uncertainty into your conclusions. In practice, though, it usually means
learning a dedicated probabilistic programming language such as Stan, or adopting a
Python framework tied to a single inference engine.

SciStanPy takes a different approach. You write your model once, as an ordinary
Python class with NumPy-style arithmetic, and SciStanPy turns that one definition
into three things:

- an optimized, readable **Stan program**, sampled with Stan's No-U-Turn sampler
  for full Bayesian inference;
- a **PyTorch module**, for fast maximum a posteriori (MAP) estimation on CPUs or
  GPUs, or for use inside other PyTorch code;
- a **NumPy/SciPy simulator**, for prior predictive checks and simulation studies.

## What you get

**Models that read like your science.** A model is a Python class. Each attribute
is a named variable, and arithmetic, indexing, and broadcasting follow NumPy rules.
The model is checked when you create it, so shape mismatches and invalid arguments
surface as Python errors, not as Stan compiler messages.

**Stan code an expert would write.** SciStanPy infers types, sizes, bounds, and
loops, and it applies the techniques that experienced Stan users apply by hand.
Hierarchical normal parameters are non-centered. Hyperparameters are passed as data,
so one compiled program serves many prior settings. Terms that depend only on data
are computed once. The result is a self-contained Stan program that you can read,
modify, and share. See {doc}`/user_guide/stan_code`.

**Distributions for scientific data.** Log-space distributions describe quantities
that span many orders of magnitude. Numerically stable log-CDFs, growth curves, and
sequence convolutions are available as model components. See
{doc}`/user_guide/distributions`.

**The Bayesian workflow, built in.** An interactive dashboard shows what your priors
imply before you fit. After fitting, SciStanPy checks every standard MCMC
diagnostic, helps you find failing variables and draws, and checks whether your data
look like draws from the fitted model. Results are ArviZ `InferenceData` objects, so
the whole ArviZ ecosystem works with them.

**Stable in high dimensions.** SciStanPy was developed for deep mutational scanning,
where a single experiment tracks the frequencies of many thousands of genetic
variants, most of them rare. Distributions such as `ExpDirichlet` and
`MultinomialLogTheta` work with log-frequencies throughout, so models stay
numerically stable even with very many, very rare components. For large models, MAP
estimation runs on GPUs, MCMC results are streamed to chunked NetCDF files that can
be analyzed out of memory with Dask, and sampling runs can be prepared locally and
executed later on a cluster.

## How it compares

| | CmdStanPy / PyStan | PyMC | Pyro / NumPyro | brms / Bambi | SciStanPy |
|---|:---:|:---:|:---:|:---:|:---:|
| Model written in Python | No (Stan) | Yes | Yes | Formula | Yes |
| Arbitrary (non-regression) generative models | Yes | Yes | Yes | Limited | Yes |
| Sampling with Stan's NUTS and diagnostics | Yes | No | No | brms only | Yes |
| Readable Stan program produced for the user | Hand-written | No | No | brms only | Yes |
| Same model usable as a PyTorch module | No | No | Pyro only | No | Yes |
| Types, sizes, loops, and indexing inferred | No | Yes | Yes | Yes | Yes |
| Non-centered hierarchies applied automatically | No | No | No | Yes | Yes |
| Interactive prior predictive dashboard | No | No | No | No | Yes |

"Yes" means supported natively, and "No" means unsupported or requiring substantial
user code. Entries describe typical use at the time of writing.

Other projects also generate or translate Stan code. YAPS provides Python syntax
that maps closely onto Stan statements, SlicStan compiles a block-free dialect to
Stan, brms generates Stan from regression formulas, and BridgeStan exposes a compiled
Stan model's log density to Python. SciStanPy is distinguished by the combination of
an object-oriented, array-based model definition in Python; compilation of that
definition to Stan, PyTorch, *and* NumPy/SciPy; distributions designed for
high-dimensional compositional and count data; and integrated workflow tools.

## Limitations

SciStanPy makes some trade-offs to provide all of this from one model definition:

- Only distributions implemented in all three backends are available. See
  {doc}`/user_guide/distributions` for the current list.
- Array shapes are fixed when the model is created.
- Discrete latent parameters are not supported, as in Stan. Discrete *observed*
  data, such as counts, are fully supported.
- The PyTorch backend finds MAP estimates. Full posterior inference uses Stan.
- Stan's optimization, variational inference, and Pathfinder methods are available
  but experimental.

If SciStanPy is not the right fit, the [Stan](https://mc-stan.org/),
[PyMC](https://www.pymc.io/), and [NumPyro](https://num.pyro.ai/) projects are all
excellent.
