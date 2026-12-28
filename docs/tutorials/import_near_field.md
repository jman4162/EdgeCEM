# Your own antenna behind a radome

EdgeCEM builds dipole and Vivaldi arrays and described dishes. Any other antenna can be used if you know its
electric and magnetic field on a closed surface around it, from another solver or from a measurement. This
tutorial makes such a file, checks it, breaks it on purpose, and puts the antenna behind a radome.

You need `pip install edgecem`.

## What the surface must be

- Closed and convex, such as a box or a sphere, with the whole antenna inside and free space around it.
- Sampled every quarter of a wavelength or closer.
- With the antenna facing +z.

## From HFSS

Export the near field on a box or a sphere. HFSS writes a `.and` file that names `.nfd` files next to it.

```bash
edgecem nearfield antenna.and --out antenna.csv
```

The command does not replace a file unless you add `--replace`. The reader follows the [published format](https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v252/en/Subsystems/HFSS/Content/HFSS/ANSYSNearFieldDescriptionFileFormatSpecification.htm).
It has been tested with files written from that text, and not with a file that HFSS itself wrote. Compare
the radiated power it reports with what HFSS says.

## From anything else

Write a CSV file. Each row is one sample at one frequency, in SI units, with peak phasors for $e^{+j\omega t}$:

```
frequency_hz,x_m,y_m,z_m,nx,ny,nz,area_m2,ex_re,ex_im,ey_re,ey_im,ez_re,ez_im,hx_re,hx_im,hy_re,hy_im,hz_re,hz_im
```

`nx,ny,nz` is the unit normal that points away from the antenna, and `area_m2` the part of the surface that the
sample stands for. From Python, `edgecem.interop.nearfield` writes it. This block stands in for your own
solver: four dipoles above a metal plate, sampled on a box.

```python
import numpy as np
from edgecem.array import FiniteArray
from edgecem.constants import C0, wavenumber
from edgecem.interop.nearfield import NearField, write_csv
from edgecem.primitives import box, plate, strip_dipole

f = 10e9
lam = C0 / f
ground = plate(2.0 * lam, 2.0 * lam, 0.13 * lam).translate((0, 0, -lam / 4))
array = FiniteArray.rectangular(
    strip_dipole(0.46 * lam, 0.02 * lam, 8), 4, 4, lam / 2, lam / 2, [ground]
).solve(f, z0=70.0)
source = array.sources().combine(array.steering_weights(0, 0))

around = box(3.2 * lam, 3.2 * lam, 1.4 * lam, 0.2 * lam)
e, h = source.fields(wavenumber(f), np.ascontiguousarray(around.centroids))
data = NearField(f, around.centroids, around.normals, around.areas, e[:, :, 0], h[:, :, 0])
write_csv("antenna.csv", data)
```

## Check it

```bash
edgecem nearfield antenna.csv
```

The currents that stand for a correct field radiate nothing toward the inside of the surface.
`field_left_inside` says how much yours leave, as a share of the field on the surface, and more than 5% is
refused. That finds flipped normals, a wrong unit of H, samples too far apart and missing sides. The check also turns
every phase around, which finds data for $e^{-i\omega t}$:

```python
from edgecem.interop.nearfield import read_csv

(data,) = read_csv("antenna.csv")
wrong = NearField(f, data.points, data.normals, data.area, data.e.conj(), data.h.conj())
try:
    wrong.check()
except ValueError as error:
    print(error)
```

One mistake it cannot find is a common factor on both fields, such as RMS values in place of peak values. Compare
`radiated_power_w` with what your antenna should radiate. Loss and pointing under the radome do not depend on it.

`widest_beamwidth_deg` and `beam_points_off_z_deg` describe the beam. Behind a radome the planner takes beams up to 33
degrees wide at half power, because the wall model was not compared with anything for wider ones. The beam must point
along z.

## Cover it

```python
from edgecem.planner import run

problem = {
    "frequencies_hz": [f],
    "near_field": {"path": "antenna.csv"},
    "radome": {
        "shape": "dome",
        "radius_m": 3.4 * lam,
        "layers": [{"thickness_m": 0.0006, "eps_r": 3.3, "loss_tangent": 0.005}],
    },
    "scan": {"theta_deg": [0, 20], "phi_deg": [0]},
    "accuracy_db": 1.0,
}
outcome = run(problem, "covered")
print(outcome.label)
for row in outcome.summary["results"][0]["radome_effect"][0]["scan"]:
    print(row["theta_deg"], round(row["insertion_loss_db"], 2))
```

`theta_deg` turns the whole antenna on a gimbal. To steer an array electronically, export the field of each
steered beam to a file of its own, or build the array in EdgeCEM.

Two things are left out. Waves that the radome sends back pass through the antenna, where the real one would
scatter them. And a single file has no difference beams, so there is no `null_shift_deg`.
