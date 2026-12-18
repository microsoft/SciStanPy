"""Static PNG renderings of HoloViews and Panel objects in executed notebooks.

:py:func:`register` is called in the kernel by ``execute_notebooks.py``. It adds an
``image/png`` representation to every HoloViews or Panel object that a notebook
displays. The image is a headless Chrome screenshot of the object saved as
standalone HTML, so it matches the interactive plot shown in Jupyter.
"""

import io
import os
import shutil
import subprocess
import tempfile

import holoviews as hv
import numpy as np
import panel as pn
from bokeh.resources import INLINE
from IPython import get_ipython
from PIL import Image

CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
SCALE = 2  # Device pixel ratio of the screenshots
PADDING = 8  # CSS pixels of background kept around the cropped content
TALL_WINDOW = (1400, 3000)  # Fits fixed-size plots, which are cropped afterward
STRETCH_WINDOW = (1200, 1000)  # Layouts that stretch vertically fill the window
STRETCH_MODES = {"stretch_both", "stretch_height", "scale_both", "scale_height"}
WIDGET_WAIT_MS = 1000  # Virtual time for widget styles and Markdown to render


def find_chrome() -> str:
    """Return the path of a Chrome or Chromium executable."""
    for name in CHROME_NAMES:
        if path := shutil.which(name):
            return path
    raise RuntimeError("Chrome or Chromium is required to render plots.")


def crop(image: Image.Image) -> Image.Image:
    """Crop the uniform background from the edges of a screenshot."""
    pixels = np.asarray(image.convert("RGB")).astype(np.int16)
    content = np.abs(pixels - pixels[0, 0]).sum(-1) > 30
    rows, cols = np.flatnonzero(content.any(1)), np.flatnonzero(content.any(0))
    if rows.size == 0:
        return image
    pad = PADDING * SCALE
    return image.crop(
        (
            max(cols[0] - pad, 0),
            max(rows[0] - pad, 0),
            min(cols[-1] + pad + 1, image.width),
            min(rows[-1] + pad + 1, image.height),
        )
    )


def render(obj) -> tuple[bytes, dict[str, int]]:
    """Screenshot a HoloViews or Panel object.

    :returns: PNG bytes and display metadata giving the width in CSS pixels
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        html = os.path.join(tmpdir, "plot.html")
        png = os.path.join(tmpdir, "plot.png")
        window = TALL_WINDOW
        wait = []
        if isinstance(obj, pn.viewable.Viewable):
            obj.save(html, resources=INLINE)
            if obj.select(lambda o: getattr(o, "sizing_mode", None) in STRETCH_MODES):
                window = STRETCH_WINDOW
            # Widgets finish rendering after the load event, when Chrome would
            # otherwise take the screenshot. Waiting adds about 25 s per image.
            if obj.select(pn.widgets.Widget):
                wait = [f"--virtual-time-budget={WIDGET_WAIT_MS}"]
        else:
            hv.save(obj, html, resources=INLINE, backend="bokeh")
        # The command is Chrome with fixed options and a file this function wrote
        subprocess.run(  # nosec B603
            [
                find_chrome(),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                f"--user-data-dir={os.path.join(tmpdir, 'profile')}",
                f"--force-device-scale-factor={SCALE}",
                f"--window-size={window[0]},{window[1]}",
                f"--screenshot={png}",
                *wait,
                f"file://{html}",
            ],
            check=True,
            capture_output=True,
            timeout=300,
        )
        image = crop(Image.open(png))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), {"width": image.width // SCALE}


def register() -> None:
    """Add PNG renderings to HoloViews and Panel objects displayed by IPython."""
    formatter = get_ipython().display_formatter.formatters["image/png"]
    formatter.for_type(hv.core.dimension.Dimensioned, render)
    formatter.for_type(pn.viewable.Viewable, render)
