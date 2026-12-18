# Configuration file for the Sphinx documentation builder.

import scistanpy

# Basic information about the project.
project = "SciStanPy"
copyright = "%Y, Microsoft Corporation"
author = "Bruce Wittmann"
release = scistanpy.__version__
version = release

# Extensions
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.viewcode",  # add links to source code
    "sphinx.ext.intersphinx",  # optional cross-references
    "sphinx.ext.githubpages",  # Support GitHub pages
    "myst_nb",  # Markdown pages and Jupyter notebooks
    "sphinx_design",  # Cards, grids, tabs, and buttons
    "sphinx_copybutton",  # Copy buttons on code blocks
]

autosummary_generate = True  # Turn on sphinx.ext.autosummary
autodoc_mock_imports = ["torch"]  # Mock torch

templates_path = ["_templates"]  # Path to templates
exclude_patterns = [  # Patterns to ignore
    "_build",
    "_tools",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
]

# Set the maximum line length for function signatures in the documentation
maximum_signature_line_length = 100

# Cross-references to other projects' documentation
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "xarray": ("https://docs.xarray.dev/en/stable", None),
    "cmdstanpy": ("https://mc-stan.org/cmdstanpy", None),
}

# Markdown and notebooks. Notebooks are executed ahead of time with
# `_tools/execute_notebooks.py`, which also stores static images of interactive
# plots, so Sphinx only renders them.
nb_execution_mode = "off"
nb_output_stderr = "remove"
myst_enable_extensions = ["amsmath", "colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3

# Leave prompts out of copied code
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# HTML output settings
html_theme = "pydata_sphinx_theme"
html_title = "SciStanPy"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_sourcelink_suffix = ""  # The download button serves notebooks as .ipynb
html_theme_options = {
    "logo": {"text": "SciStanPy"},
    "github_url": "https://github.com/microsoft/scistanpy",
    "navbar_align": "left",
    "header_links_before_dropdown": 6,
    "show_toc_level": 2,
    "use_edit_page_button": True,
    "secondary_sidebar_items": ["page-toc", "download-notebook", "edit-this-page"],
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
}
html_context = {  # Used by the "Edit on GitHub" button
    "github_user": "microsoft",
    "github_repo": "scistanpy",
    "github_version": "main",
    "doc_path": "docs_source",
}
html_sidebars = {"index": [], "examples/index": []}
