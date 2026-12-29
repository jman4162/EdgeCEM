"""Check an installed wheel that has only the core dependencies."""

import edgecem
from edgecem.planner import run

lam = 0.0299792458  # 10 GHz
outcome = run(
    {
        "frequencies_hz": [10e9],
        "array": {
            "element": {"type": "dipole"},
            "nx": 2,
            "ny": 2,
            "dx_m": lam / 2,
            "dy_m": lam / 2,
            "z0_ohm": 70.0,
            "ground_spacing_m": lam / 4,
        },
        "radome": {
            "shape": "dome",
            "radius_m": 2 * lam,
            "layers": [{"thickness_m": 0.02 * lam, "eps_r": 2.5}],
        },
    },
    out_dir="smoke-run",
    fields=True,
)
gain = outcome.summary["results"][0]["scans"][0]["scan"][0]["realized_gain_dbi"]
assert outcome.status == "ok", outcome.summary["failed_checks"]
assert 10 < gain < 13, gain
print(f"{edgecem.__name__} works: {gain:.2f} dBi")
