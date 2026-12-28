# EdgeCEM

[![PyPI](https://img.shields.io/pypi/v/edgecem)](https://pypi.org/project/edgecem/)
[![Python](https://img.shields.io/pypi/pyversions/edgecem)](https://pypi.org/project/edgecem/)
[![CI](https://github.com/jman4162/EdgeCEM/actions/workflows/ci.yml/badge.svg)](https://github.com/jman4162/EdgeCEM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/jman4162/EdgeCEM/blob/main/LICENSE)
[![Status: alpha](https://img.shields.io/badge/status-alpha-orange)](#how-accurate-is-it)

Electromagnetic simulation of finite antenna arrays and what surrounds them, in Python:

- **Finite phased arrays.** Every element is solved with its coupling to the others, so edge
  elements, active match and scan limits come out of the solution. Strip dipoles and all-metal
  Vivaldi elements are built in.
- **Reconfigurable surfaces (RIS).** Cells with tunable loads, their coupling included. A new
  set of load states needs no new field solution.
- **Radomes.** Walls of any number of dielectric layers, flat, domed or ogive, solved together
  with the array: insertion loss, beam pointing and the change in active match.
- **Dishes and imported antennas behind radomes.** A round or rectangular aperture described by its size and
  taper, or any antenna whose near field you have, turned on a gimbal: insertion loss, sidelobes and the
  boresight error of a tracking radar.
- **Installed antennas.** The array, with or without its radome, on an aircraft or other
  platform from a STEP, STL or built-in shape.
- **A planner.** Describe the problem and the accuracy you need. It assigns a solver to each
  part, states the expected error, and refuses when no solver it has is good enough.

EdgeCEM is the step between [EdgeFEM](https://pypi.org/project/edgefem/), which solves one
element in detail, and array or link tools such as
[phased-array-modeling](https://pypi.org/project/phased-array-modeling/) and
[OpenSatCom](https://pypi.org/project/opensatcom/).

**Status: alpha.** Results have been checked against exact solutions and other solvers, with the
errors listed below. None has been compared with a measurement.

![Aircraft coloured by surface current, with a 4x4 dipole array under a radome on its back](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/07_currents.png)

A 4x4 dipole array under a sandwich radome, 0.75 wavelengths above an aircraft 12 wavelengths long.
The planner chose the method of moments for the array, a two-way coupled wall for the radome and
physical optics for the aircraft. Planning and solving took under a minute on a laptop
([script](https://github.com/jman4162/EdgeCEM/blob/main/examples/07_installed_array_from_a_problem.py)).

## Install

```bash
pip install edgecem            # solver, planner, Touchstone and file export
pip install "edgecem[cad]"     # STEP, IGES, BREP and STL import (gmsh, which is GPL)
pip install "edgecem[mcp]"     # server for AI agents
pip install "edgecem[plot]"    # pictures of a run
pip install "edgecem[ui]"      # the local app
```

Python 3.11 or later on Linux or macOS. The first run compiles the kernels, which took eight
seconds on a laptop; they are cached after that.

## Solve an array, cover it, install it

```python
import numpy as np
from edgecem.array import FiniteArray
from edgecem.installed import install
from edgecem.layers import Layer, LayerStack
from edgecem.primitives import cylinder, plate, strip_dipole
from edgecem.radome import Radome, cover

f = 10e9
lam = 299792458 / f

# 4 x 4 dipoles over a finite ground plane
element = strip_dipole(0.46 * lam, 0.02 * lam, 8)
ground = plate(2.2 * lam, 2.2 * lam, 0.13 * lam).translate((0, 0, -lam / 4))
array = FiniteArray.rectangular(element, 4, 4, lam / 2, lam / 2, [ground])
bare = array.solve(f, z0=70.0)
print(bare.scan([0, 30, 60], phi_deg=90).realized_gain)  # dBi, mismatch included

# an A-sandwich dome, coupled both ways
wall = LayerStack.a_sandwich(Layer(0.03 * lam, 4.0, 0.015), Layer(0.18 * lam, 1.1))
covered = cover(bare, Radome.dome(wall, 2.4 * lam, 0.15 * lam))
print(covered.compare([0, 30, 60], phi_deg=90).insertion_loss)  # dB

# on a fuselage
fuselage = cylinder(lam, 8 * lam, 0.15 * lam).rotate("y", 90).translate((0, 0, -1.8 * lam))
installed = install(covered, fuselage)
weights = installed.steering_weights(np.radians(30), 0.0)
pattern = installed.far_field(weights, np.radians(np.arange(0, 181)), [0.0])
print(10 * np.log10(pattern.realized_gain.max()))
```

## Examples

Each figure comes from a script in
[examples](https://github.com/jman4162/EdgeCEM/tree/main/examples).

**Installed array.** For the array pictured above, the radome and the aircraft together move the peak
gain by less than 0.2 dB and the rest of the main beam by up to 0.5 dB. The lobes behind it change
far more, but physical optics is unreliable there.

![Gain of the array alone, under its radome and on the aircraft, steered to 0 and 45 degrees](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/07_installed_array.png)

**Wideband Vivaldi array.** From 3 to 10 GHz this 5x5 array accepts at least 77% of the incident
power at scans of 0, 45 and 60 degrees. Commanded to endfire, its beam stops between 49 and 55
degrees.

![Power accepted, gain and beam direction of a 5x5 Vivaldi array over scan](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/03_vivaldi_array.png)

**Reconfigurable surface.** Choosing the load states with the coupling included never sends less
power to the target than the usual phase ramp. With 2-bit cells it gains 10.7 dB at 70 degrees.

![Reflection phase, scattered pattern and steering efficiency of a 10x10 surface](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/04_ris_steering.png)

**Antenna on an aircraft.** For a single dipole with no ground plane, physical optics is within 1.6 to
1.8 dB RMS of the full solution up to 75 degrees from vertical. Below the aircraft it is off by a
median of 5 to 13 dB.

![Gain of a dipole on an aircraft from the full solution and from physical optics](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/06_antenna_on_aircraft.png)

A fifth figure shows insertion loss and pointing error over scan under an
[ogive radome](https://github.com/jman4162/EdgeCEM/blob/main/docs/figures/05_radome_scan.png).

## Let the planner split the problem

```python
from edgecem.planner import plan, run

lam = 0.0299792458  # 10 GHz
problem = {
    "frequencies_hz": [10e9],
    "array": {
        "element": {"type": "dipole"},
        "nx": 4,
        "ny": 4,
        "dx_m": lam / 2,
        "dy_m": lam / 2,
        "z0_ohm": 70.0,
        "ground_spacing_m": lam / 4,
    },
    "platform": {
        "shape": "cylinder",
        "radius_m": 1.5 * lam,
        "length_m": 8 * lam,
        "center_m": [0, 0, -2.5 * lam],
    },
    "scan": {"theta_deg": [0, 30, 60], "phi_deg": [0, 90]},
    "accuracy_db": 1.0,
}
p = plan(problem)
print(p.to_dict()["chosen"])  # method of moments for the array, physical optics for the body
outcome = run(p, "result")  # writes S-parameters, far-field tables, a summary and a view
print(outcome.status)  # "ok", or "suspect" with the checks that failed
```

Ask for `accuracy_db` of 0.5 and the same platform goes into the array's matrix instead. Ask for
0.1 and the planner refuses and says why. The rules are fixed and listed in the
[design notes](https://github.com/jman4162/EdgeCEM/blob/main/docs/design.md); no language model
takes part in them.

## Use it from the command line

```bash
edgecem example > problem.json          # a 4x4 array under a dome on a cylinder, to edit
edgecem plan problem.json               # solvers, expected error, time; nothing is solved
edgecem run problem.json --out result --fields
edgecem render result --view wave --theta-deg 40 --phi-deg 90    # needs edgecem[plot]
edgecem wall problem.json --incidence-deg 0,30,60
```

Each command prints one JSON document on standard output and its progress on standard error. The exit
code is 0 when the result can be used, 1 if something broke, 2 for wrong input, 3 when the planner
refuses the problem and 4 when a check after the run failed.

![Wave leaving a 4x4 array steered to 40 degrees, with a sandwich radome and without it](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/08_wave.png)

What those commands draw. `--fields` saves the near field of every scan beam, which can take as long as
the solution. Grey marks places where the solver has no trustworthy field: close to surfaces, inside the
radome wall and inside solid bodies.

Every picture carries the run's label: whether its checks passed, the expected error, and which parts
are approximate. The `pattern` view can steer to any angle, and `wall` colours the radome by angle of
incidence, loss or phase. The run folder also holds `view.json` and raw arrays for other viewers.

## A radar behind a nose cone

```bash
edgecem example --antenna aperture > nose.json
edgecem run nose.json --out nose --fields
edgecem render nose --view wave --theta-deg 20
```

![Wave from a dish turned by 20 degrees, with a nose cone and without it](https://raw.githubusercontent.com/jman4162/EdgeCEM/main/docs/figures/09_nose.png)

A dish 10 cm wide at 9.4 GHz, turned by 20 degrees. The nose takes 0.2 dB from the beam and throws a small part of it
back across to the other side. Each result says how far the radome moves the null that a tracking radar follows, and how
wrong that number may be.

Two tutorials go through it step by step:
[a weather radar behind a nose cone](https://github.com/jman4162/EdgeCEM/blob/main/docs/tutorials/nose_radome.md) and
[your own antenna behind a radome](https://github.com/jman4162/EdgeCEM/blob/main/docs/tutorials/import_near_field.md),
which takes near fields from HFSS or a CSV file. The equations are in
[methods](https://github.com/jman4162/EdgeCEM/blob/main/docs/methods.md).

## Design a radome in the local app

```bash
edgecem ui --workspace radomes     # needs edgecem[ui]; opens a browser
```

Change the antenna, the layers and shape of the radome, or what it is mounted on, and the page shows the
geometry, the loss of the flat wall, and the planner's verdict: which solvers it would use, the error to expect
and the time it takes, or why it refuses. Lengths can be in millimetres, inches or wavelengths. Solve runs in
the background and can be cancelled. The list of runs includes those that an agent or the command line put in
the same folder. Every design can be copied as a problem file, a command or Python.

The app answers this computer only. It listens on 127.0.0.1, checks the address each request was sent to,
and needs the key in the address that it prints when it starts.

## Look at a run in a browser

```bash
edgecem report result       # writes result/report.html
edgecem explore             # writes explore.html; needs no run
```

`report.html` is one file that opens from disk with no network and no installation, so it can be sent to
someone or opened on a tablet. It shows the moving wave with and without the radome, the pattern in 3D and
as a cut, the loss of the wall against angle and frequency, the scan results, and the evidence behind the
expected error. Turn the beam and the wave, pattern, gain and loss follow at once: the page adds up what
the solver found for each element and solves nothing itself.

The Explore part is for people new to radomes, from about 11 years old. It holds 48 radomes solved in
advance. Make a wall thicker and watch it trap the beam, then let it out again at half a wave; build a
sandwich; steer the beam; compare a dome with a nose cone; then design one. Walls that the planner would
refuse are included, because they show what a bad wall does, and they are marked as a rough guide.

## Materials and tolerances

A layer takes constants, `{"thickness_m": 0.001, "eps_r": 3.3, "loss_tangent": 0.004}`, or a material whose
values follow frequency, `{"thickness_m": 0.001, "material": "quartz_cyanate"}`. `edgecem capabilities` lists the
built-in ones: glass and quartz laminates, Rohacell HF foams, fused silica, PTFE and cross-linked polystyrene.
Each has a public source, the range of frequencies it was measured over, and an uncertainty. They describe
particular specimens. Design a real radome with measurements of your own laminate, in a file:

```
# source: our lab, panel 7
# eps_r_error: 0.01
frequency_hz,eps_r,loss_tangent
8e9,3.30,0.004
12e9,3.28,0.005
```

Use the name of the file as the material. The planner refuses frequencies that the values do not reach.

```bash
edgecem wall --layer 0.0068,quartz_cyanate --frequencies-hz 10e9 --tolerance 1e-4
```

This adds the lowest and highest loss and phase found when every layer may be 0.1 mm thicker or thinner and
its permittivity and loss tangent off by the uncertainty of the material. `--tolerance 1e-4,0.02,0.001` sets
2% and 0.001 instead.

## Use it from an AI agent

`edgecem-mcp` (or `edgecem mcp`) serves these tools over the Model Context Protocol: list the solvers
and their measured errors, plan, run, look up the transmission of a layered wall, check an antenna's near field,
start a run in the background, follow or cancel it, draw a finished run, and write its `report.html`. It reads and writes files only inside its
workspace folder. Solutions started by the server or by the `edgecem` command take turns, one at a time
for each user, because each may need most of the memory.

```json
{"mcpServers": {"edgecem": {"command": "edgecem-mcp", "args": ["--workspace", "/path/to/work"]}}}
```

For the [Agentic Phased Array Builder](https://github.com/jman4162/agentic-phased-array-builder),
`edgecem-apab` is the `apab` command with these tools added to its agent. The agent can then plan
and run an installed array, and import the result for `apab`'s own pattern and link tools:

```bash
pip install apab "edgecem[mcp]"
edgecem-apab design          # same commands and configuration as apab
edgecem-apab mcp serve       # both tool sets from one server
```

## How accurate is it

| Case | Reference | Difference |
|---|---|---|
| Metal sphere, ka = 2, scattered pattern | Mie series | 0.03 dB RMS |
| Round wire dipole, input impedance | NEC2 | 0.4% (thin), 4% (thicker) |
| Strip dipole 0.01 wavelengths wide, input impedance | NEC2 | 9.5%, target was 5% |
| Vivaldi element, scattered pattern | Bempp-cl | 0.04 dB |
| Dipole inside layered spherical shells, radius 2 to 4 wavelengths | Exact series | 0.36 to 0.51 dB RMS at worst for each wall, target was 0.3 |
| Same, radius 1.5 to 1.85 | Same | 0.57 to 0.75 dB RMS at worst |
| Array under thin domes, insertion loss | Wall inside the moment-method matrix | 0.1 dB |
| Array under ogives, single wall or sandwich, insertion loss | Same | 0.1 to 0.5 dB |
| Dish in spherical shells, main beam | Exact series | 0.04 dB RMS at worst, target was 0.3 |
| Dish under ogives with solid walls, insertion loss | Meep | 0.11 dB at worst, target was 0.5 |
| Dishes and a rectangular panel under ogives with sheet or sandwich walls, insertion loss | Wall solved by the moment method | 0.28 dB at worst |
| Same, shift of the tracking null | Same | 0.13 degrees at worst for antennas 3 wavelengths wide, 0.35 for a dish of 2 |
| Published 7 GHz ogive with a dense wall and a metal tip, which the planner refuses | CST, read from the paper | 0.6 dB in loss and 0.8 degrees in the null at worst, targets were 0.4 and 0.2 |
| 4x4 array on an aircraft, physical optics, main beam | Full method of moments | 0.4 dB RMS |
| Dipole without a ground plane on the aircraft, main beam | Same | 1.2 dB RMS, 2.9 dB at worst |

[docs/validation.md](https://github.com/jman4162/EdgeCEM/blob/main/docs/validation.md) has every
comparison, including the missed targets, and is written by a script that measures them.

## What it does not do

- **Dielectric substrates.** Dielectrics exist only as radome walls, so printed patches, printed
  Vivaldis and substrate-backed RIS cells are out of reach.
- **Radome walls that reflect strongly**, such as a quarter-wave wall. The radome model was off by
  1 dB or more for some of them, so the planner refuses them. Half-wave, thin and sandwich walls
  pass if they are tuned for the band.
- **Pointing budgets for arrays under a radome.** For a 34 degree beam, boresight error was wrong by up to 1
  degree under domes, which can be more than the true value, and by up to 4 degrees under an ogive
  with a dense wall. Treat it as a trend unless the wall is thin enough to be solved as a sheet. For dishes, use
  `null_shift_deg`, which comes with its own error.
- **What a real antenna does to waves the radome sends back.** Dishes and imported antennas let them pass.
- **Life-size airliner noses and weather domes.** The planner estimates ten minutes for a dish 6 wavelengths wide in a
  nose, at five gimbal positions. For one 9 wide it estimates 50, past its default limit of 30, and beyond 15 the mesh of
  the nose is too large.
- **Very small changes in match under a radome.** Changes in S below about 0.01 are not resolved.
- **Shadowed directions on large platforms.** Physical optics has no edge diffraction or creeping
  waves. Behind the aircraft it was off by a median of up to 13 dB.
- **Beams that pass close to the platform.** The planner refuses physical optics when the platform is
  within 30 degrees of a commanded beam. Over a wide, flat skin that means scans past about 65
  degrees, unless the platform is small enough to solve in full.
- **Reflections from the platform into the array**, unless both are small enough to solve
  together. The result carries an estimate of what was left out.
- **Large arrays.** Memory grows with the square of the unknowns: about 30,000 fit in 14 GB, or
  roughly 9 x 9 Vivaldi elements. The planner also refuses any part that needs more than 100,000
  triangles.
- Frequency-selective radomes, rain layers, sharp-tip corrections, GPUs.

On endfire and deep scan: the 5 x 5 Vivaldi example keeps its gain within 1 dB to 45 degrees.
At 10 GHz it loses 5 dB by 60 degrees, and beyond that its beam stays near 55 degrees whatever
the command. The scan report shows this instead of assuming the beam went where it was sent.

## Works with

| Package | What EdgeCEM provides |
|---|---|
| phased-array-modeling | Embedded element patterns, one per element |
| OpenSatCom | Coupled-array file for link budgets |
| metasurface-py | Lattice, and load states for a wanted phase map |
| EdgeFEM | Far field and platform illumination from a near-field surface it exports |
| Anything that reads Touchstone | Array S-parameters over frequency |

## Development

```bash
uv sync --all-extras --group dev
uv run pytest                                  # about twenty minutes; -m "not slow" for less
uv run python scripts/validation_report.py     # rewrites docs/validation.md
```

MIT licence. NEC2 (through `necpp`) and gmsh are GPL; the first is used only by the tests and the
second only by the optional `cad` extra. Meep, also GPL, ran separately, and only its numbers are here.

To cite EdgeCEM, use [CITATION.cff](https://github.com/jman4162/EdgeCEM/blob/main/CITATION.cff) with the version you ran.
