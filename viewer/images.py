"""Arrays -> PNG data URLs for the browser."""
import base64
import io

import numpy as np
from matplotlib import colormaps
from PIL import Image


def png_url(image, vmin, vmax, cmap="gray"):
    """Data URL of an image stored as [x, y], drawn with y pointing up like the project's figures."""
    shown = np.clip((np.asarray(image, dtype=float).T[::-1] - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    if cmap != "gray":
        shown = colormaps[cmap](shown)[..., :3]
    buffer = io.BytesIO()
    Image.fromarray(np.round(255 * shown).astype(np.uint8)).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
