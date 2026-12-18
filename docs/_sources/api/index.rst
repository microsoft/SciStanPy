API reference
=============

This reference documents every public module, class, and function in SciStanPy. Most
models need only the components in the table below, all of which are available
directly from ``import scistanpy as ssp``. For an introduction to how they fit
together, see the :doc:`/user_guide/index`.

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Component
     - Purpose
   * - :py:class:`ssp.Model <scistanpy.model.model.Model>`
     - Base class for all models. Provides :py:meth:`~scistanpy.model.model.Model.draw`,
       :py:meth:`~scistanpy.model.model.Model.prior_predictive`,
       :py:meth:`~scistanpy.model.model.Model.map`, and
       :py:meth:`~scistanpy.model.model.Model.mcmc`.
   * - :py:mod:`ssp.parameters <scistanpy.model.components.parameters>`
     - Probability distributions for latent parameters and observed data.
   * - :py:mod:`ssp.operations <scistanpy.operations>`
     - Transformations such as ``exp``, ``log_sigmoid``, ``normalize_log``, and
       growth curves.
   * - :py:class:`ssp.Constant <scistanpy.model.components.constants.Constant>`
     - Named constants, such as data that are not modeled.
   * - :py:mod:`ssp.results <scistanpy.model.results>`
     - Results of MAP estimation (:py:class:`~scistanpy.model.results.map.MAP`) and
       MCMC (:py:class:`~scistanpy.model.results.hmc.SampleResults`), with
       diagnostics and model checks.
   * - :py:func:`ssp.manual_seed <scistanpy.manual_seed>`
     - Seeds all of SciStanPy's random number generators for reproducibility.

All modules
-----------

.. toctree::
   :maxdepth: 1

   model/index
   operations
   plotting/index
   custom_types
   defaults
   exceptions
   utils

Package-level objects
---------------------

.. autofunction:: scistanpy.manual_seed

.. autodata:: scistanpy.RNG
   :no-value:
