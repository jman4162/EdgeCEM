# Changelog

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
