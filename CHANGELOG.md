# Changelog

## 0.2.0 (2026-12-30)

- `edgecem` command: `example`, `capabilities`, `plan`, `run`, `wall`, `render` and `mcp`, with JSON on
  standard output and an exit code for each kind of outcome.
- Near fields on a plane (`edgecem.fields`), hidden where the solver has none to trust, and maps of the
  incidence angle, loss and phase on a radome wall (`edgecem.radome.wall_map`).
- Each run folder gains `view.json` with meshes, embedded patterns and wall maps for viewers, and near
  fields with `--fields`.
- Pictures of a run (`edgecem.render`) that carry its status and expected error.
- MCP tools to start, follow and cancel a run in the background and to draw it. The four earlier tools
  take the same input; `edgecem_run` now also takes turns with the `edgecem` command and other servers.
- `edgecem report` writes a run as one HTML file that opens offline: the wave, pattern, wall, scan and
  evidence, with live steering. The MCP tool `edgecem_report` does the same.
- `edgecem explore` writes a page of 48 radomes solved in advance, for people new to radomes.
- `edgecem ui`, a local app: edit a design and see its geometry, wall loss and plan as you type, solve in the
  background, open any run in the folder, and copy the design as a file, a command or Python.
- Materials whose permittivity follows frequency, from a small library with sources, ranges and
  uncertainties or from a CSV file (`edgecem.materials`). The planner refuses frequencies outside them.
- `edgecem wall --tolerance` and `edgecem.tolerance`: extremes of loss and phase when layers are not
  exactly as designed. The local app draws them as a band.
- Dishes and rectangular apertures on a gimbal, and antennas imported as a near field, with and without a radome
  (`aperture` and `near_field` in a problem; `edgecem.apertures`, `edgecem.fixed`). Results include the shift of the
  monopulse null with its error. `edgecem example --antenna aperture` writes one to start from.
- `edgecem nearfield` and the MCP tool `edgecem_near_field` check a near field and refuse one that cannot be that of an
  antenna. They read a documented CSV file and HFSS near-field files, and replace a file only when asked to.
- A wall model with first-order terms for those antennas (`edgecem.walls`), compared with exact shells, Meep and
  full-wave sheets. Results of `cover` for arrays are unchanged.
- Ogives with a metal tip (`Radome.ogive(metal_tip=...)`), for `cover_fixed` only and with a warning. The planner does
  not offer them, because the one published case that was compared missed its targets.
- A page with the equations, two tutorials, and `CITATION.cff`.
- `summary.json` records package versions and a hash of the problem. Numbers that are not finite are
  written as null, which JSON allows, instead of NaN.

## 0.1.0 (2026-12-13)

First version.

- Method-of-moments solver for metal surfaces with delta-gap ports, lumped loads and impedance
  sheets, in double or mixed precision.
- Finite arrays: S-parameters, embedded patterns, scan reports. Strip dipole, strip monopole and
  all-metal Vivaldi elements, separate or connected, with a finite ground plane.
- Reconfigurable surfaces: phase curve, discrete states, coupling-aware state search.
- Layered radomes coupled both ways to the array; a thin-sheet model inside the matrix as a
  second method.
- One-way physical optics with shadowing for antennas on platforms, and the full solution for
  platforms that fit in memory.
- STEP, IGES, BREP, STL and MSH import.
- Planner that assigns solvers to parts of a problem from measured errors, with checks after the
  run. MCP server, and `edgecem-apab`, which adds its tools to the Agentic Phased Array Builder.
- Export to Touchstone, phased-array-modeling, OpenSatCom and metasurface-py; import from EdgeFEM.

Changed after an outside review, before the first release:

- The planner refuses radome walls that reflect strongly, and `cover` warns about them. The radome
  model was off by 1 dB or more for some of these walls, and the planner had accepted them. Its
  stated error for domes went from 0.5 to 0.6 dB, and to 0.8 dB for a radius below 2 wavelengths.
- Boresight error is marked unreliable unless the radome wall was solved in the array's matrix.
- Shadow rays start from the middle of each element instead of its port, whichever way the array
  faces.
- The planner refuses physical optics when the platform is within 30 degrees of a commanded beam,
  a dome whose rim is inside the scan, a flat radome smaller than the array, dipoles long enough to
  overlap, and problems too large to mesh, before building them.
- Non-finite, negative and duplicate inputs are rejected with the name of the field.
- CAD surfaces with inward normals are turned outward. Gaps between meshes are measured exactly,
  including between crossing edges. Importing a file has a time limit.
- Results that are not finite, or that radiate more power than they accept, are marked `suspect`.
- Memory is released between frequencies, and the memory limit respects containers.
