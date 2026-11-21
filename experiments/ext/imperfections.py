"""Extra hardware limits for Exp B (same distortion interface as mrisim.imperfections)."""
import numpy as np

from mrisim.config import GAMMA_BAR
from mrisim.imperfections import slew_limit


def amp_limit(g_max_mTm):
    """Hardware gradient amplitude limit per axis [mT/m]."""
    g_lim = g_max_mTm * 1e-3 * GAMMA_BAR                        # [Hz/m]
    def f(t, G):
        return np.clip(G, -g_lim, g_lim)
    return f


def hw_limit(g_max_mTm, s_max_Tms):
    """Combined hardware amplitude + slew-rate limit."""
    clip = amp_limit(g_max_mTm)
    slew = slew_limit(s_max_Tms)
    def f(t, G):
        return slew(t, clip(t, G))
    return f
