"""Thin wrapper over NEC2 (necpp) for dipoles along x, used only as a reference."""

import numpy as np
import pytest

necpp = pytest.importorskip("necpp")


def _ok(code):
    if code:
        raise RuntimeError(necpp.nec_error_message())


def _structure(frequency, centres, length, radius, segments):
    nec = necpp.nec_create()
    for tag, (x, y, z) in enumerate(centres, start=1):
        _ok(
            necpp.nec_wire(
                nec, tag, segments, x - length / 2, y, z, x + length / 2, y, z, radius, 1.0, 1.0
            )
        )
    _ok(necpp.nec_geometry_complete(nec, 0))
    _ok(necpp.nec_gn_card(nec, -1, 0, 0, 0, 0, 0, 0, 0))
    _ok(necpp.nec_fr_card(nec, 0, 1, frequency / 1e6, 0.0))
    return nec


def driven(frequency, centres, length, radius, voltages, loads=None, segments=41, theta=()):
    """Input impedances of driven dipoles and the gain (dB) in the xz plane at ``theta``."""
    nec = _structure(frequency, centres, length, radius, segments)
    mid = segments // 2 + 1
    for tag, z in (loads or {}).items():
        _ok(necpp.nec_ld_card(nec, 4, tag + 1, mid, mid, float(z.real), float(z.imag), 0.0))
    for tag, v in voltages.items():
        _ok(necpp.nec_ex_card(nec, 0, tag + 1, mid, 0, v.real, v.imag, 0, 0, 0, 0))
    if len(theta):
        gain = []
        for th in theta:
            _ok(necpp.nec_rp_card(nec, 0, 1, 1, 0, 5, 0, 0, np.degrees(th), 0.0, 0, 0, 0, 0))
            gain.append(necpp.nec_gain(nec, len(gain), 0, 0))
        out = np.array(gain)
    else:
        _ok(necpp.nec_xq_card(nec, 0))
        out = None
    z = complex(necpp.nec_impedance_real(nec, 0), necpp.nec_impedance_imag(nec, 0))
    necpp.nec_delete(nec)
    return z, out


def scattering(frequency, centres, length, radius, loads, theta, segments=41):
    """RCS over wavelength squared (dB) in the xz plane, for a wave arriving from +z, E along x."""
    nec = _structure(frequency, centres, length, radius, segments)
    mid = segments // 2 + 1
    for tag, z in loads.items():
        _ok(necpp.nec_ld_card(nec, 4, tag + 1, mid, mid, float(z.real), float(z.imag), 0.0))
    _ok(necpp.nec_ex_card(nec, 1, 1, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    out = []
    for th in theta:
        _ok(necpp.nec_rp_card(nec, 0, 1, 1, 0, 5, 0, 0, np.degrees(th), 0.0, 0, 0, 0, 0))
        out.append(necpp.nec_gain(nec, len(out), 0, 0))
    necpp.nec_delete(nec)
    return np.array(out)
