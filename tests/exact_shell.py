"""An antenna inside a closed spherical shell, solved exactly by adding up dipoles."""

from dataclasses import dataclass

import numpy as np

from edgecem.fixed import FixedAntenna
from edgecem.layers import LayerStack
from edgecem.verify.shell import dipole_in_shell


@dataclass(frozen=True)
class InShell(FixedAntenna):
    """The same radiating currents with the modal series in place of the wall model."""

    inner_radius: float = 0.0
    stack: LayerStack | None = None

    def embedded_field(self, theta, phi):
        t, p = np.broadcast_arrays(np.ravel(theta), np.ravel(phi))
        out = np.zeros((len(t), 2, self.own.n_cases), dtype=complex)
        for moments, magnetic in ((self.own.jdl, False), (self.own.mdl, True)):
            for point, moment in zip(self.own.points, moments, strict=True):
                for case in np.flatnonzero(np.any(moment != 0, axis=0)):
                    f = dipole_in_shell(
                        self.frequency,
                        self.inner_radius,
                        self.stack,
                        point,
                        moment[:, case],
                        t,
                        p,
                        magnetic=magnetic,
                    )
                    out[:, :, case] += np.stack(f, axis=1)
        return out


def in_shell(antenna: FixedAntenna, stack: LayerStack, radius: float) -> InShell:
    """``radius`` is that of the middle of the wall, as for ``Radome.dome``."""
    return InShell(**vars(antenna), inner_radius=radius - stack.thickness / 2, stack=stack)
