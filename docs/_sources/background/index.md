# Background

SciStanPy was developed to analyze deep mutational scanning and other
high-throughput protein fitness data, including the datasets of the FLIP v3
benchmark. These notes describe the statistical models behind those analyses: how
sequencing counts are modeled, the growth models that connect counts over time to
variant fitness, and how the two combine for the FLIP v3 datasets.

The {doc}`deep mutational scanning example </examples/dms_enrichment>` is a
simplified, runnable version of these models.

```{toctree}
:maxdepth: 1

count_models
growth_models
flip_models
```
