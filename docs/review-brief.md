# Brief for an outside reviewer

Please try to break EdgeCEM. This page lists what it claims, the evidence, and where I think it is
weakest, so that your time goes to the doubtful parts. Findings that make a claim below false
matter most. One outside review was done before 0.1.0; what it changed is listed further down.

## Set up

```bash
git clone https://github.com/jman4162/EdgeCEM && cd EdgeCEM
uv sync --all-extras --group dev
uv run pytest                               # every check, about eight minutes
uv run python scripts/validation_report.py  # recomputes every number in docs/validation.md
```

Python 3.11 to 3.13. Full MoM on the aircraft needs about 4 GB. The Bempp-cl comparison needs a
second environment; instructions are at the top of `scripts/crosscheck_bempp.py`.

## Claims and evidence

| # | Claim | Evidence | Code and test |
|---|---|---|---|
| 1 | The MoM solves metal and impedance-sheet scattering correctly | Mie and sheet-sphere series, 0.02 to 0.15 dB RMS | `src/edgecem/mom.py`, `src/edgecem/kernels.py`, `tests/test_sphere.py` |
| 2 | Ports, coupling and loads are right | NEC2: 0.4 to 9.5% on impedance, 3% on mutual impedance, 0.33 dB on loaded scatterers | `tests/test_antennas.py` |
| 3 | Connected Vivaldi arrays can be analysed to endfire | Mesh convergence; Bempp-cl on the bare element's scattering | `src/edgecem/primitives.py`, `tests/test_array.py`, `examples/03_vivaldi_array.py` |
| 4 | The state search on a RIS never does worse than the ideal phase ramp, and often does better | Same solver, 26 cases, 0 to 10.7 dB | `src/edgecem/ris.py`, `tests/test_ris.py` |
| 5 | The two-way radome model is within 0.6 dB on domes of radius 2 wavelengths and up, and 0.8 dB on smaller domes and on ogives, for walls that do not reflect strongly | Exact shell series; thin sheet in the MoM matrix | `src/edgecem/radome.py`, `src/edgecem/verify/shell.py`, `tests/test_radome.py` |
| 6 | PO for installed arrays is within 0.7 dB in the main beam, 1.5 dB without a ground plane | EdgeCEM's own full MoM on an aircraft shape | `src/edgecem/po.py`, `src/edgecem/installed.py`, `tests/test_aircraft.py` |
| 7 | The planner picks a valid solver for each part, states a fair error, and refuses otherwise | Rule tests and checks after each run | `src/edgecem/planner.py`, `tests/test_planner.py`, `tests/test_installed.py` |
| 8 | An agent can use it safely through MCP | Client-server test over standard input and output; APAB's agent loop with a scripted model; file access limited to a workspace | `src/edgecem/mcp.py`, `src/edgecem/interop/apab.py`, `tests/test_agent.py`, `tests/test_apab.py` |
| 9 | Exports mean what their readers expect | Tests against the installed consumer packages | `src/edgecem/interop/touchstone.py`, `tests/test_interop.py` |
| 10 | A field, wall map or picture never appears without its label, and near fields only where the mesh does not decide them | Tests for each refusal; refinement and thin-sheet comparisons | `src/edgecem/fields.py`, `src/edgecem/bundle.py`, `src/edgecem/render.py`, `tests/test_fields.py`, `tests/test_bundle.py`, `tests/test_render.py` |

## Targets that were missed

Set before the code was written, and not changed since:

- Impedance of a strip dipole 0.01 wavelengths wide: 9.5% from NEC2, target 5%.
- Mutual impedance against sinusoidal-current theory: 25 to 28%, target 15%. NEC2 agrees with
  EdgeCEM within 3.2% on the same cases.
- Dipole in a closed shell of radius 2 to 4 wavelengths: up to 0.51 dB RMS, target 0.3. All five
  walls tried missed it. The target has not changed, but how the error is counted has: see the
  notes under the tables in `docs/validation.md`. Counted the first way, one case reaches 3.16 dB.

## What the first review changed

The review itself added input checks, limits on problem size, exact gaps between meshes, repair of
inward-facing CAD surfaces and checks on the results. Following up its remarks turned up three
more faults:

- **Claim 5 was false as written.** It said 0.5 dB on domes. Strongly reflecting walls were off by
  1 dB or more and came back with status `ok`. The shell checks had used only good walls at radii of
  2, 3 and 4. The planner now refuses such walls, and the checks cover radii in between.
- The review's new starting points for shadow rays were wrong for arrays that do not face +z.
- Dipoles long enough to overlap were solved as if they did not touch. They are now rejected.

## Where I would attack

1. **The planner's error figures come from few cases.** The 0.7 dB for PO began as a number from
   plates, boxes and cylinders. The aircraft example then showed 1.4 dB for a dipole without a
   ground plane, and the rule was split in two. A later try with a ground plane no larger than the
   array gave 0.8 dB at 60 degrees and 1.2 dB at 80, and the rule was tightened again. Vivaldi
   arrays, a wing tip and a nearby fin stayed within the figures. There may be another such case.
   Scans to 90 degrees above a cylinder have since stayed within 0.5 dB. Good candidates: platforms
   with concave corners, and wide skins.
2. **The radome evidence leaves a gap.** On ogives the references are walls of one or two thin
   sheets. A thick solid wall, such as a half-wave one, was checked on spheres only, so its 0.8 dB
   on an ogive is an extrapolation. The limit on reflection was fitted to spheres as well.
3. **Boresight error under an ogive** was wrong by up to 4 degrees on a 34 degree beam, and by more
   than 30 on a 2x2 array's broad beam. The package reports the number, marks it unreliable and
   warns in the plan. Is that enough, or should it refuse?
4. **The window in the wall's self-illumination** (sines 0.1 to 0.3) was chosen by judgment and
   checked after the fact. Halving or doubling it moves accepted walls on an ogive by up to 0.25 dB.
   Look for a geometry where it matters more.
5. **PO is checked against EdgeCEM's own MoM**, not another code. An error common to both, such as
   in the incident field, would not show.
6. **The fed Vivaldi port** has no independent check. The feed is a delta gap across a strip, and
   the impedance depends on the strip's dimensions.
7. **Closed metal bodies** can hit interior resonances. The solver warns, and nothing more.
8. **Errors add linearly in the planner.** That is pessimistic for independent errors. It could be
   optimistic if a radome near a platform makes both models fail together. One combined case was
   checked: 0.31 dB RMS in the main beam.
9. **Agent safety.** A fresh language-model agent was given six plain requests and only the tools.
   It refused a 0.1 degree pointing table and a printed patch, as it should. It also found an
   array placed inside a fuselage planned as feasible, and a radome effect that left out the
   aircraft. Both are fixed and tested in `tests/test_planner.py`, and there may be more. Try to
   read or write outside the workspace, exhaust memory, or get a confident answer to a malformed
   or unphysical problem.

## Not evidence

- Reciprocity of the MoM matrix: it is symmetrised.
- Power balance of the MoM: nearly automatic for this formulation.
- Any comparison with a measurement: there is none.

## What would help most

For each finding: the input, what came out, what should have, and the reference you trust. An input
that gives a wrong answer with status `ok` is the most useful thing you could send.
