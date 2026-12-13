"""Element patterns for phased-array-modeling (``phased_array``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from edgecem.constants import ETA0
from edgecem.results import EmbeddedPatterns


def element_patterns(patterns: EmbeddedPatterns) -> list[Any]:
    """One ``GriddedElementPattern`` per port.

    Amplitudes are scaled so that the squared magnitude is the linear realized gain of the
    embedded element. The phase is referred to each element's own position because the
    consumer's array factor adds the position phase. Sample phi over a full turn.
    """
    try:
        from phased_array import GriddedElementPattern
    except ImportError as error:
        raise ImportError("this adapter needs: pip install 'edgecem[pam]'") from error
    f_theta, f_phi = patterns.local_phase()
    scale = np.sqrt(4 * np.pi / ETA0)
    return [
        GriddedElementPattern(patterns.theta, patterns.phi, scale * t, scale * p)
        for t, p in zip(f_theta, f_phi, strict=True)
    ]
