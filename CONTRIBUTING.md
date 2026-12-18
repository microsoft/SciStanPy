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

## Building the documentation

The documentation sources are in `docs_source/`. The built site in `docs/` is served
by GitHub Pages. The conda environment in `conda.yml` includes everything needed to
build it.

Pages are written in reStructuredText or MyST Markdown. The quickstart and the
examples are Jupyter notebooks whose outputs are stored in the notebooks themselves:
Sphinx renders those outputs but never runs the notebooks. After changing a notebook,
or SciStanPy behavior that a notebook shows, run it again:

```bash
python docs_source/_tools/execute_notebooks.py  # All notebooks
python docs_source/_tools/execute_notebooks.py docs_source/examples/bioassay.ipynb  # One notebook
```

Running the notebooks requires CmdStan, and Chrome or Chromium to store static
images of interactive plots. The first image from a cell tagged `thumbnail` becomes
the notebook's image in the example gallery.

To preview the site, build it outside the repository:

```bash
python -m sphinx -b html docs_source /tmp/scistanpy-docs
```

To update the published site, build into `docs/`:

```bash
cd docs_source
make html
```
