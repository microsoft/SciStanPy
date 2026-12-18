:html_theme.sidebar_secondary.remove: true

.. title:: SciStanPy: Bayesian modeling for scientists

#########
SciStanPy
#########

.. rst-class:: hero-tagline

Bayesian modeling for scientists, in Python

.. rst-class:: hero-lead

Describe how your data were generated as a Python class. SciStanPy writes an
optimized Stan program for it, builds a PyTorch module from it, and gives you the
tools to check the result, so you can focus on the science instead of the sampler.

.. container:: hero-buttons

   .. button-ref:: getting_started/quickstart
      :ref-type: doc
      :color: primary
      :shadow:

      Get started

   .. button-ref:: examples/index
      :ref-type: doc
      :color: primary
      :outline:

      Browse examples

   .. button-link:: https://github.com/microsoft/scistanpy
      :color: secondary
      :outline:

      :fab:`github` GitHub

One model, three backends
=========================

Here is a model of enzyme kinetics with two experimental conditions, from the
:doc:`quickstart <getting_started/quickstart>`. Write it once, and SciStanPy turns it
into a Stan program, a PyTorch module, and a NumPy simulator:

.. tab-set::

   .. tab-item:: Python model

      .. code-block:: python

         import numpy as np
         import scistanpy as ssp


         class MichaelisMenten(ssp.Model):
             def __init__(self, conc, treated, rate):
                 super().__init__(default_data={"rate": rate})

                 # Priors: a maximum velocity and a Michaelis constant per condition
                 self.v_max = ssp.parameters.LogNormal(mu=np.log(200.0), sigma=0.5, shape=(2,))
                 self.k_m = ssp.parameters.LogNormal(mu=np.log(0.1), sigma=1.0, shape=(2,))
                 self.noise = ssp.parameters.HalfNormal(sigma=20.0)

                 # Mechanism: the Michaelis-Menten equation for every measurement
                 self.conc = ssp.Constant(conc, togglable=False)
                 self.v_max_i = self.v_max[treated]
                 self.k_m_i = self.k_m[treated]
                 self.expected_rate = self.v_max_i * self.conc / (self.k_m_i + self.conc)

                 # Likelihood: the measured rates scatter around the expected rates
                 self.rate = ssp.parameters.Normal(mu=self.expected_rate, sigma=self.noise)

   .. tab-item:: Generated Stan

      .. code-block:: stan

         data {
             vector[23] conc;
             real k_m__mu;
             real<lower=0> k_m__sigma;
             array[23] int k_m_i__idx_0;
             real<lower=0> noise__sigma;
             vector[23] rate;
             real v_max__mu;
             real<lower=0> v_max__sigma;
             array[23] int v_max_i__idx_0;
         }

         parameters {
             vector<lower=0.0>[2] k_m;
             real<lower=0.0> noise;
             vector<lower=0.0>[2] v_max;
         }

         transformed parameters {
             vector[23] k_m_i;
             vector[23] v_max_i;
             vector[23] expected_rate;

             k_m_i = k_m[k_m_i__idx_0];
             v_max_i = v_max[v_max_i__idx_0];
             expected_rate = (v_max_i .* conc) ./ (k_m_i + conc);
         }

         model {
             k_m ~ lognormal(k_m__mu, k_m__sigma);
             noise ~ normal(0, noise__sigma);
             v_max ~ lognormal(v_max__mu, v_max__sigma);
             rate ~ normal(expected_rate, noise);
         }

         generated quantities {
             array[23] real rate_ppc;

             rate_ppc = normal_rng(expected_rate, noise);
         }

   .. tab-item:: Fit and check

      .. code-block:: python

         model = MichaelisMenten(conc, treated, rate)

         prior = model.draw(1000)  # Simulate from the prior with NumPy and SciPy
         model.prior_predictive()  # Tune the priors in an interactive dashboard
         map_fit = model.map()  # Find the most probable parameters with PyTorch
         results = model.mcmc()  # Sample the full posterior with Stan
         results.diagnose()  # Check divergences, R-hat, effective sample sizes, and more
         results.run_ppc()  # Compare the data with the model's predictions

   .. tab-item:: Result

      .. image:: /_static/thumbnails/quickstart.png
         :alt: Posterior Michaelis-Menten curves for treated and untreated enzyme
         :width: 480px

      Puromycin treatment increases the enzyme's maximum velocity by about a third
      (94% credible interval 18% to 47%).

Why SciStanPy
=============

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: :fas:`code` Models are Python classes

      Write models with NumPy-style arithmetic, indexing, and broadcasting. Models
      are checked when you create them, so mistakes surface as Python errors, not
      Stan compiler messages.

   .. grid-item-card:: :fas:`layer-group` One definition, three backends

      Simulate with NumPy and SciPy, find MAP estimates with PyTorch on CPUs or
      GPUs, and sample posteriors with Stan's No-U-Turn sampler.

   .. grid-item-card:: :fas:`wand-magic-sparkles` Stan code an expert would write

      Automatic non-centering of hierarchies, vectorized statements, and
      hyperparameters passed as data, in a readable program you can share.

   .. grid-item-card:: :fas:`dna` Distributions for scientific data

      Log-space distributions that stay numerically stable for quantities spanning
      orders of magnitude and for high-dimensional compositions, such as the variant
      frequencies in a deep mutational scan.

   .. grid-item-card:: :fas:`list-check` The Bayesian workflow, built in

      Interactive prior predictive checks, every standard MCMC diagnostic,
      posterior predictive checks, and full ArviZ compatibility.

   .. grid-item-card:: :fas:`server` Built to scale

      GPU-accelerated MAP estimation, posteriors larger than memory, and sampling
      runs prepared locally and executed on a cluster.

.. button-ref:: getting_started/why_scistanpy
   :ref-type: doc
   :color: primary
   :outline:

   How SciStanPy compares with other tools

Examples
========

.. grid:: 1 2 4 4
   :gutter: 3

   .. grid-item-card:: Bioassay
      :link: examples/bioassay
      :link-type: doc
      :img-top: /_static/thumbnails/bioassay.png
      :img-alt: Posterior dose-response curve with the LD50 interval
      :class-card: gallery-card

      Dose–response and LD50 from twenty animals.

   .. grid-item-card:: Eight schools
      :link: examples/eight_schools
      :link-type: doc
      :img-top: /_static/thumbnails/eight_schools.png
      :img-alt: Funnel-shaped posteriors of the centered and non-centered models
      :class-card: gallery-card

      Hierarchical models that sample without divergences.

   .. grid-item-card:: Growth curves
      :link: examples/growth_curves
      :link-type: doc
      :img-top: /_static/thumbnails/growth_curves.png
      :img-alt: Fitted growth curves for six strains
      :class-card: gallery-card

      Which mutants grow more slowly than the wild type?

   .. grid-item-card:: Deep mutational scanning
      :link: examples/dms_enrichment
      :link-type: doc
      :img-top: /_static/thumbnails/dms_enrichment.png
      :img-alt: Estimated against true fitness for naive and Bayesian estimates
      :class-card: gallery-card

      Fitness of a thousand variants, with calibrated uncertainty.

Get started
===========

Install SciStanPy and CmdStan:

.. code-block:: bash

   git clone https://github.com/microsoft/scistanpy.git
   cd scistanpy
   pip install .
   install_cmdstan

Then work through the :doc:`quickstart <getting_started/quickstart>`. If you use
SciStanPy in your research, please :doc:`cite it <about>`.

.. toctree::
   :hidden:

   getting_started/index
   user_guide/index
   examples/index
   background/index
   api/index
   about
