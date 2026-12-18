"""Execute the documentation notebooks and store their outputs.

Sphinx renders the stored outputs and never executes notebooks, so rerun this
script after changing a notebook or SciStanPy behavior that a notebook shows::

    python docs_source/_tools/execute_notebooks.py            # all notebooks
    python docs_source/_tools/execute_notebooks.py NB.ipynb   # selected notebooks

Running the notebooks requires CmdStan, and the static images of interactive
plots require Chrome or Chromium.

Interactive HoloViews and Panel outputs are stored as PNG screenshots so that they
display in the documentation and on GitHub. Running a notebook in Jupyter restores
the interactive versions. Matplotlib figures are stored at double resolution.
Progress bars, compiler logs, and other ``stderr`` output are dropped. The first
image of a cell tagged ``thumbnail`` becomes the notebook's thumbnail in the
example gallery (``_static/thumbnails/<notebook name>.png``).
"""

import argparse
import base64
import glob
import os

import nbformat
from nbclient import NotebookClient

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.dirname(TOOLS_DIR)
THUMBNAIL_DIR = os.path.join(DOCS_DIR, "_static", "thumbnails")
SETUP_SOURCE = (
    f"import sys\nsys.path.insert(0, {TOOLS_DIR!r})\n"
    "import render_png\nrender_png.register()\n"
    "get_ipython().run_line_magic('config', \"InlineBackend.figure_formats = ['retina']\")"
)

# Outputs used by interactive HoloViews, Panel, Bokeh, and widget displays
INTERACTIVE_MIMETYPES = {
    "application/javascript",
    "application/vnd.bokehjs_exec.v0+json",
    "application/vnd.bokehjs_load.v0+json",
    "application/vnd.holoviews_exec.v0+json",
    "application/vnd.holoviews_load.v0+json",
    "application/vnd.jupyter.widget-view+json",
}
BOKEH_HTML_MARKERS = ("data-root-id", "esms-options", "bk-root", "BokehJS")


def clean_output(output: nbformat.NotebookNode) -> nbformat.NotebookNode | None:
    """Return the output as it should be stored, or None to drop it."""
    if output.output_type == "stream":
        # Progress bars leave blank lines on stdout
        keep = output.name == "stdout" and output.text.strip()
        return output if keep else None
    if output.output_type not in ("display_data", "execute_result"):
        return output

    data = output.get("data", {})
    html = data.get("text/html", "")
    interactive = bool(INTERACTIVE_MIMETYPES & data.keys()) or any(
        marker in html for marker in BOKEH_HTML_MARKERS
    )
    if not interactive:
        return output if data else None
    if "image/png" not in data:
        return None

    # Keep only the static rendering of interactive plots
    output.data = {"image/png": data["image/png"]}
    output.metadata = {"image/png": output.get("metadata", {}).get("image/png", {})}
    return output


def execute(path: str) -> None:
    """Execute a notebook in place, keeping cleaned outputs."""
    notebook = nbformat.read(path, as_version=4)
    notebook.cells.insert(0, nbformat.v4.new_code_cell(SETUP_SOURCE))
    NotebookClient(
        notebook,
        timeout=3600,
        kernel_name="python3",
        record_timing=False,
        resources={"metadata": {"path": os.path.dirname(os.path.abspath(path))}},
    ).execute()
    notebook.cells.pop(0)
    # Progress bars leave widget state behind that no stored output uses
    notebook.metadata.pop("widgets", None)

    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        cell.execution_count = count
        cell.outputs = [
            cleaned for output in cell.outputs if (cleaned := clean_output(output))
        ]
        for output in cell.outputs:
            if output.output_type == "execute_result":
                output.execution_count = count

    nbformat.write(notebook, path)
    save_thumbnail(notebook, path)


def save_thumbnail(notebook: nbformat.NotebookNode, path: str) -> None:
    """Save the first image output of the cell tagged "thumbnail", if any."""
    for cell in notebook.cells:
        if "thumbnail" not in cell.metadata.get("tags", []):
            continue
        for output in cell.outputs:
            if "image/png" in output.get("data", {}):
                name = os.path.splitext(os.path.basename(path))[0]
                os.makedirs(THUMBNAIL_DIR, exist_ok=True)
                with open(os.path.join(THUMBNAIL_DIR, f"{name}.png"), "wb") as f:
                    f.write(base64.b64decode(output.data["image/png"]))
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("notebooks", nargs="*", help="Notebooks to run (default: all)")
    notebooks = parser.parse_args().notebooks or sorted(
        path
        for path in glob.glob(os.path.join(DOCS_DIR, "**", "*.ipynb"), recursive=True)
        if "_build" not in path and ".ipynb_checkpoints" not in path
    )
    for path in notebooks:
        print(f"Executing {os.path.relpath(path, DOCS_DIR)}", flush=True)
        execute(path)


if __name__ == "__main__":
    main()
