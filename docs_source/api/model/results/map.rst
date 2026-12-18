Maximum a Posteriori Estimation Results API Reference
=====================================================

.. automodule:: scistanpy.model.results.map
   :undoc-members:
   :show-inheritance:

In combination, the following provide a comprehensive framework for analyzing
maximum a posteriori estimation results. Quickly navigate to specific sections using
the links below:

- :py:class:`~scistanpy.model.results.map.MAP`
- :py:class:`~scistanpy.model.results.map.MAPParam`
- :py:class:`~scistanpy.model.results.map.MAPInferenceRes`

Maximum a Posteriori Estimation Results
---------------------------------------
.. autoclass:: scistanpy.model.results.map.MAP
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: scistanpy.model.results.map.MAPParam
   :members:
   :undoc-members:
   :show-inheritance:

Bootstrapped Parameter Values and Analysis
------------------------------------------
.. autoclass:: scistanpy.model.results.map.MAPInferenceRes
   :members:
   :undoc-members:
   :show-inheritance:

NetCDF Conversion
-----------------
Users will not typically interact with this class directly. It writes the draws
from a fitted MAP model to NetCDF when building a
:py:class:`~scistanpy.model.results.map.MAPInferenceRes`.

.. autoclass:: scistanpy.model.results.map.MAPToNetCDFConverter
   :members:
   :undoc-members:
   :show-inheritance:
