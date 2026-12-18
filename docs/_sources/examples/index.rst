Examples
========

Each example is a complete analysis, from data to conclusions, that you can
download and run as a Jupyter notebook. Together they cover the main features of
SciStanPy, on problems from biochemistry, toxicology, education, microbiology, and
genomics.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Enzyme kinetics
      :link: /getting_started/quickstart
      :link-type: doc
      :img-top: /_static/thumbnails/quickstart.png
      :img-alt: Posterior Michaelis-Menten curves
      :class-card: gallery-card
      :footer: Nonlinear regression · Prior predictive checks · MAP · MCMC

      Compare the Michaelis–Menten parameters of an enzyme with and without
      puromycin treatment. The quickstart: a tour of the whole workflow.

   .. grid-item-card:: Bioassay
      :link: bioassay
      :link-type: doc
      :img-top: /_static/thumbnails/bioassay.png
      :img-alt: Posterior dose-response curve with the LD50 interval
      :class-card: gallery-card
      :footer: Binomial data · Derived quantities · ArviZ

      Estimate a compound's LD50 from twenty animals, with honest uncertainty.

   .. grid-item-card:: Eight schools
      :link: eight_schools
      :link-type: doc
      :img-top: /_static/thumbnails/eight_schools.png
      :img-alt: Funnel-shaped posteriors of the centered and non-centered models
      :class-card: gallery-card
      :footer: Hierarchical models · Divergences · Partial pooling

      See how automatic non-centering turns a hierarchical model that fails to sample
      into one that samples perfectly.

   .. grid-item-card:: Growth curves
      :link: growth_curves
      :link-type: doc
      :img-top: /_static/thumbnails/growth_curves.png
      :img-alt: Fitted growth curves for six strains
      :class-card: gallery-card
      :footer: Growth models · Log-space operations · Posterior probabilities

      Fit logistic growth to plate-reader data from six strains, and ask which
      mutants grow more slowly than the wild type.

   .. grid-item-card:: Deep mutational scanning
      :link: dms_enrichment
      :link-type: doc
      :img-top: /_static/thumbnails/dms_enrichment.png
      :img-alt: Estimated against true fitness for naive and Bayesian estimates
      :class-card: gallery-card
      :footer: Count data · Log-space distributions · MAP versus MCMC

      Estimate the fitness of a thousand variants from sequencing counts, with
      calibrated uncertainty for every one.

.. toctree::
   :hidden:

   bioassay
   eight_schools
   growth_curves
   dms_enrichment
