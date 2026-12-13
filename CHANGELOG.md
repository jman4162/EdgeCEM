# Changelog

## 0.1.0 (unreleased)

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
