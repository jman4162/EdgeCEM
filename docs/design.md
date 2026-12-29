# Design notes

The equations are in [methods](methods.md) and the measured errors in [validation](validation.md).

## What a problem is split into

| Part | Solver | Coupling to the rest |
|---|---|---|
| Array, with its ground plane | Method of moments (MoM) | Full, between all elements |
| Radome | Locally flat layered wall, iterated with the array | Two-way with the array |
| Radome, electrically thin | Impedance sheet in the array's matrix | Full |
| Dish or imported antenna | Its field is given | None: waves that come back pass through it |
| Radome in front of a given field | Locally flat layered wall with first-order terms | One-way, and with itself |
| Platform, large | Physical optics (PO) | One-way: the platform sees the array and radome |
| Platform, small or close | The array's matrix | Full |

Phased arrays, reconfigurable surfaces and finite metasurfaces are the same MoM problem with
different things connected to the ports. One factorization per frequency gives the port matrix
and the current for each port. Sources, loads and RIS states then need only small dense algebra.

## Conventions

- Time dependence `exp(+jωt)`, outgoing waves `exp(-jkr)`, SI units, peak phasors, radians.
  Scan functions and reports take degrees and say so in the argument name.
- Far field `E(r) = F(θ,φ) exp(-jkr)/r` with `F` in volts and phase at the global origin.
- An embedded pattern has port *n* driven by a unit incident wave, which carries half a watt,
  and the other ports matched to `z0`.
- Realized gain counts mismatch. Each exporter converts to what its consumer expects: phase at the
  element rather than at the origin, or gain on accepted rather than incident power.

## Method of moments

Galerkin electric-field equation on triangles with Rao-Wilton-Glisson functions. An edge shared
by *t* triangles carries *t* − 1 functions, which lets a monopole join a ground plane.

- Far triangle pairs use 3-point quadrature. Near pairs subtract `1/R`, integrate it in closed
  form over the source triangle, and use 7 points for the rest.
- Near pairs are averaged over both orders, so the matrix is symmetric. Reciprocity is therefore
  built in and proves nothing.
- `precision="mixed"` factors in single precision and refines with double-precision residuals. It
  halves the memory, and raises an error if the refinement stalls.
- An impedance sheet adds a sparse term. Closed metal surfaces can resonate inside at some
  frequencies, as with any electric-field equation; the solver warns about closed surfaces.

## Radome model

For each port separately:

1. Compute E and H of the array's currents at the centroid of every wall triangle.
2. Take the direction of travel from the Poynting vector. Where little net power flows, use the
   ray from the element.
3. Split the field into TE and TM at the local incidence angle and apply the exact transfer
   matrix of the layers, referred to the middle of the wall.
4. Use the jump in E and H across the wall as equivalent currents. A wall of air gives no jump,
   so open edges need no special care.
5. Radiate those currents onto the array and onto the rest of the wall, solve again with the same
   factorization, and repeat until the change is below the tolerance.

Neither reciprocity nor power balance is enforced, so both are real checks. The wall's own
re-illumination uses a window that fades out sources near the plane of the observing triangle,
from 0.1 to 0.3 in the sine of the angle. Those limits are a choice. Halving or doubling them
moved insertion loss by at most 0.25 dB and boresight error by at most 2 degrees for the walls the
planner accepts, half-wave ones included.

Walls that reflect strongly are another matter. The same change moved a quarter-wave wall by 1.3 dB
and 14 degrees, and closed shells show errors of 1 dB and more, because each wave thrown back
across the radome carries the locally flat error again. `reflects_too_much` therefore sets a limit
on the field reflected by the flat wall:

- 0.35 head-on, or 0.1 if reflection falls as incidence steepens, which marks a wall tuned past
  half a wavelength;
- 0.6 anywhere within 60 degrees.

The limits were fitted to closed shells of 18 walls, 13 of which pass, and are not derived from
theory. `cover` warns outside them and the planner refuses.

## Antennas whose field is given

`FixedAntenna` stands for a dish or an imported antenna. It offers what a solved array offers, so scans, pictures and the
planner treat both alike, with these differences:

- A gimbal turns the whole antenna. Each position is a set of ports of its own, and only those positions exist.
  Asking for another beam is an error everywhere, and the viewer has buttons in place of a slider.
- A dish has four quadrants, which give the sum beam and two difference beams at each position. `null_shift_deg` is the
  shift of their null. `boresight_error_deg`, the shift of the beam's peak, is still reported and marked unreliable.
- Waves that the radome returns pass through. What reaches the ports is found by reciprocity, so there is a standing-wave
  ratio, but there are no S-parameters of the antenna itself and no Touchstone file.
- `cover_fixed` uses the wall with first-order terms, `cover` does not. Adding it to `cover` would change every result
  for arrays and needs its own validation.

The planner takes them only inside the range that was compared with other solutions, in wavelengths:

| Limit | Dome | Ogive | Flat |
|---|---|---|---|
| Stated error of the wall | 0.1 dB | 0.3 dB | 0.3 dB |
| Error of the null, share of the beamwidth | 0.5% | 1.5% | 1% |
| Least radius | 2.2 | 1.8 | |
| Greatest length over radius | | 2.5 | |
| Greatest gimbal angle | 60° | 60° | 45° |

Every shape needs 0.5 of room between the antenna and the wall at every position, a wall at most 0.32 thick, and a radome
that all of the beam meets: every ray from the antenna along the beam must hit it. The limits on reflection are those for
arrays. Together with a platform they are refused, because nothing was checked.

The antenna must be at least 2 across, with or without a radome. Its size does not say how wide its beam is, and an
imported field shows only the size of the surface around it. Behind a radome the beam at the lowest frequency may
therefore be at most 33° wide at half power, which is that of a dish 2 across with a 10 dB taper. An imported beam that
points away from z by more than half its width is refused too, because the planner looks for the wall along z.

The error of the null is a share of the half-power beamwidth of the bare beam, along the side of the antenna where it is
wider. Most of the comparisons are for dishes with a 10 dB taper. A dish without taper and a panel of 3 by 2 stayed within
the same share under an ogive.

Planning computes no currents for the gimbal positions, and what it does compute keeps to one thread. An agent may plan
while something else solves, and Numba stops the process when two threads enter parallel code.

A published 7 GHz ogive shows what lies beyond the limits. It breaks three of them, and there the null's shift was wrong by
up to 0.8 degrees ([validation](validation.md)). That comparison is also the only one with a metal tip, so metal tips stay out
of problem files: `Radome.ogive(metal_tip=...)` exists in the library, for `cover_fixed` alone, and always warns.

An imported field must pass `NearField.check`. If the opposite time convention would leave less than twice as much field
inside the surface, the data does not tell which one it has, and the planner refuses.

## Physical optics

`J = 2 n × H` on triangles that an unobstructed ray reaches from the element. No edge
diffraction, no creeping waves, one bounce. The platform's reflection back into the ports is
computed afterwards and reported as `platform_reaction`, because the S-parameters leave it out.

## Near fields and wall maps

`field_slice` adds up the fields of the solved currents on a plane. Those currents are stored as
points, so the field is wrong close to them, and inside a radome wall there is none: the wall is
replaced by currents on its middle surface. Such places hold NaN, so no program can draw them by
mistake. The band reaches the largest of 0.15 wavelengths, the mean mesh edge and half the wall's
thickness from every surface that carries current. For a given antenna it reaches 1.5 times the distance between its
sources, where the field was within 2% of the peak; at the distance itself it was off by up to 13%. For a dish that is
0.19 wavelengths. For an imported antenna the whole inside of its surface is hidden too. Solid bodies are hidden whole, also when a fin or
another loose sheet stands on them. A body with walls inside its skin is refused, because inside and
outside cannot be told apart there.

Outside the band, refining a radome's mesh changes the field by 0.1%, and the locally flat wall agrees
with the wall solved in the matrix within 0.8% ([validation](validation.md)). Refining the antenna's own
mesh matters more, 3%. The planner's stated error is for the main-beam gain and does not cover near
fields.

`wall_map` repeats steps 2 and 3 of the radome model for a whole beam. It shows the first pass only,
before anything is thrown back across the radome, while the solver applies the same rule to each port
and iterates.

## Run folder

`planner.run(problem, folder)` writes the numbers first (`summary.json`, Touchstone, far-field tables),
then `view/*.bin` and last `view.json`, which describes those raw little-endian arrays: meshes, embedded
patterns of each port, cuts in the scan planes, wall maps and, on request, near fields. A run stopped
halfway therefore leaves no description of files that are missing.

`view.json` repeats the status, the expected error and whether a part is approximate. `load_view`
refuses a view without them, one whose `summary.json` is from another run, and one that names files
outside its folder. A viewer needs no solver: it adds up ports with the steering weights given under
`convention`.

At most 64 beams get wall maps, since each can take megabytes; a longer scan has none, and the view says
so. Near fields are saved per offset of the elements along the plane, at most 64 in one plane and 512 in
one run. A run that needs more, or a plane over 40 wavelengths wide, is refused before solving.

A new run into the same folder removes the earlier `report.html` and the pictures that `edgecem render`
named itself, which would show the old problem. A picture whose name someone chose stays.

## Viewer

`web/` holds one page in TypeScript, React and three.js. `pnpm build` packs it into a single HTML file,
which the wheel carries as `edgecem/web/viewer.html`; users need no Node. `edgecem.report` places the data
of a run inside a copy of that page.

- The page has no solver. It multiplies saved fields per element by steering weights and adds them up, as
  `edgecem.render` does. `web/test/` compares the two to 1e-5 of the peak.
- Labels come first: the page refuses a result without status, label, expected error and failed checks,
  and shows the label above every view. There is no way to hide it.
- Any beam can be steered to, but the planner checked only the scanned angles. Outside them the page and
  `edgecem render` say that nobody checked this beam, and mark it like a suspect result. A dish on a gimbal has only
  the positions that were solved.
- The page leaves out the paths of the files a run wrote and the folder of an imported platform.
- Cells without a trustworthy field have no value in the file, so the page cannot draw one.
- Near fields and the patterns over the whole sphere are rounded to 16 bits. The cuts, from which gains
  are read, are exact.
- A content security policy forbids the page to load or send anything and to run any script but its own.
  Data is escaped so that text in a problem file cannot become markup.

`scripts/build_gallery.py` solves the radomes of the Explore part with `cover` and writes
`edgecem/web/gallery.json`, which is kept in git. It calls `cover` directly because the planner refuses
walls that reflect strongly. Those designs carry the planner's reason, the status `suspect`, and an error of
1.5 dB, the most measured for a quarter-wave shell rounded up. Run it again after a change to the radome model;
`--check` solves two of the designs and compares.

## Materials

A layer is a `Layer` of constants or a `MaterialLayer`. The second has no permittivity attribute; only
`at(frequency)` gives one, so solver code that forgets the frequency fails at once. `LayerStack.at` resolves
all layers, and for constants it returns them as they are.

- A table is interpolated over the logarithm of frequency. One row with a stated range follows the
  wideband Debye model of Djordjevic and Sarkar, which is causal.
- Outside its range a material warns and holds its last value. The planner refuses, `edgecem wall` marks
  the result as suspect, and wall maps stop there.
- Library values were read from the printed tables, not from recognised text, which had two losses wrong
  by a factor of ten. Where the source has a second method or laboratory, the stated error covers it.
- `summary.json` holds the full table of each material used, as it was read when the problem was planned, and
  the hash of a problem includes it. Replies to agents leave the table out.
- The expected error of a run is that of the solvers. The uncertainty of a material comes on top, and the
  plan says so.

`tolerance.wall_spread` computes walls at the limits and 1000 walls drawn at random between them. The limits
alone are not enough: a tuned wall has its lowest loss inside the range. Up to nine uncertain values give all
their combinations. With more, it takes 512 combinations at random and those the slopes at the nominal wall point
to, and the reply says that the search was partial. All walls are solved together, and phases are added factor by
factor, so a change of more than half a turn is reported as such.

## Local app

`edgecem ui` starts `edgecem.ui.server`, which serves the same page with another payload. The page then asks
the server for plans and runs. The server adds no physics: it calls the planner, `bundle.wall_loss` and the job
manager, and uses the same rules for files as the MCP server (`edgecem.workspace`).

- The socket listens on 127.0.0.1. A request with any other Host header is refused, so that a web page
  elsewhere cannot reach the app by pointing its own name at this computer. Calls under `/api` need the
  token of the session in a header. The browser gets it in the part of the address after `#`, which is never
  sent, and keeps it for the tab. There are no CORS headers.
- On Linux every user can read the command lines of others, so there the browser is started with a file that
  only its owner can read and that leads on to the address with the token.
- One plan is made at a time. A newer design from the same page takes the place of those that wait.
- The design in the page is the problem file, in metres. Units change only how numbers are shown.
- Each edit clears the old verdict before the planner is asked again, and only the answer to the newest
  edit is used. Solve is off while there is no verdict, or while a field holds text that is not a usable number.
- A run is replaced only after the person agrees. The server answers 409 otherwise.

## Background runs

A job is `edgecem run` in its own process, so that it can be stopped and its memory is freed. It ends
by itself when the server that started it is gone. The lock file `~/.cache/edgecem/solver.lock` makes
the `edgecem` command and the servers take turns. The system releases it when its holder ends for
whatever reason. Where files cannot be locked, only runs within one process take turns. Calls to
`planner.run` from Python do not wait.

The server plans in one thread while it may be solving in another. Numba's default threading ends the
process when two threads enter parallel code together, so nothing that planning calls may be a
parallel Numba function.

## Planner rules

`edgecem.planner` lists every combination of radome and platform solver and applies these rules.
Distances are in wavelengths at the lowest frequency, and from the face of a radome wall.

| Solver | Error it states | Refused when |
|---|---|---|
| MoM | 0.2 dB | memory, mesh-size or time limit exceeded |
| Thin-sheet radome | 0.3 dB | the sheet's transmission is off by more than 0.07 up to the commanded scan angle (at least 60°), or it touches the array |
| Locally flat radome | 0.6 dB; 0.8 dB for ogives and for domes of radius below 2 | the wall reflects too much (above), closer than 0.5 to the array, radius below 1.5 (ogive 1.8), flat panel smaller than the array, or dome rim inside the commanded scan |
| Given aperture field, or imported near field | 0.1 dB | see above |
| Locally flat radome with first-order terms, only with those two | 0.1 dB for domes, 0.3 dB otherwise | see above |
| PO platform | 0.7 dB; 1.5 dB unless a ground plane reaches 0.1 beyond the outer cells | closer than 0.5 to the array, smaller than 3 by 1.5, within 75° of broadside, or within 30° of any commanded scan beam |

Whatever the solver, a mounting is refused when the array or radome is inside a closed platform,
when the platform touches or cuts through the array, or when the radome's face is within 0.03 of
the platform. Separately built meshes share no edges, so metal that crosses would be solved as if it
were not connected, and the checks after the run would still pass.

Errors add up, which is pessimistic. A combination is valid when the sum is within `accuracy_db`
and it fits the limits; the fastest valid one runs. The rest are returned with the reason against
each. The stated errors are for gain in the main beam. Sidelobes, shadow regions and pointing
are worse.

The 30° between a beam and the platform is cautious. Against the full solution, a 4x4 array
above a cylinder stayed within 0.5 dB with the beam 22° from it, and beside a bulkhead within
0.3 dB at 31°. With the beam on the bulkhead the error passed 1 dB.

`radome_effect` and `platform_effect` in the results compare the complete problem with the same
problem less that one part.

After a run the planner checks power balance (including passivity and finiteness), convergence,
the radome's reciprocity, the share of grazing incidence, whether physical optics lit any part of
the platform, and the platform's reaction. Any failure makes the status `suspect`. `radome_effect`
also sets `boresight_error_reliable: false`, with a note on how far off it has been, unless the
wall was solved in the array's matrix.

The unknown count is exact when meshes are built during planning; problems whose analytical
triangle estimate already exceeds the meshing or memory limits are refused before building meshes.
Run times are estimates from one laptop and can be off by a factor of two or three elsewhere.

## Decisions

**Own MoM instead of wrapping Bempp-cl.** Ports, tunable loads, embedded patterns and PO would
have been ours to write in either case, and Bempp-cl serves as an independent check instead.

**Numba, not C++, Rust, CUDA, JAX or PyTorch.** For dense matrices memory runs out before time
does, and a faster language does not change that. Numba keeps the wheel free of compiled code.
The kernels take and return plain arrays, so C++ can replace them. Apple GPUs lack double
precision. Automatic differentiation would help RIS optimization, which needs only the port
matrix and can be done outside.

**Next for large arrays.** Identical elements on a lattice repeat the same matrix blocks. Storing
each distinct block once would cut a 20 x 20 array of 300 unknowns per element from about 230 GB
to about 2 GB. It needs an iterative solver and separate handling of the ground plane's edges.

## Related work

- A. Abrardo, A. Toccafondi and M. Di Renzo, *Design of Reconfigurable Intelligent Surfaces by
  Using S-Parameter Multiport Network Theory: Optimization and Full-Wave Validation*, 2023,
  [arXiv:2311.06648](https://arxiv.org/abs/2311.06648). Tunable loads on a scattering matrix, with
  coupling and structural scattering. EdgeCEM's surfaces use the same idea with the matrix computed
  by its own MoM and a simple coordinate search.
- M. Di Renzo and P. del Hougne, *Multiport Network Theory for Modeling and Optimizing
  Reconfigurable Metasurfaces*, 2024, [arXiv:2411.19685](https://arxiv.org/abs/2411.19685). A short
  survey.
- G. Kristensson, *Verification of radome problems - Part I*, Lund University TEAT-7262, 2018
  ([PDF](https://lup.lub.lu.se/search/files/109350390/TEAT_7262.pdf)). Exact series for an
  off-centre dipole inside one dielectric spherical shell, proposed as a test for approximate
  radome codes. `edgecem.verify.shell` follows the proposal. It handles several layers and gets
  there by reciprocity, from the field a plane wave produces at the dipole. The two have not been
  compared number by number.
- J. W. Jordan and B. L. Cannon, *Discretized Aperture Integration, Surface Integration Analysis of
  Airborne Radomes*, ACES Journal 31(3), 210, 2016
  ([PDF](https://journals.riverpublishers.com/index.php/ACES/article/download/10177/8491/31849)). A
  wall model of the same family as `cover_fixed`: antenna and wall in groups, each pair with its own
  direction of travel, and bounces between the walls. Ours adds the first-order term.
- B. L. Cannon and J. W. Jordan, *Integration of an Equivalent Aperture Method into Full-wave
  Electromagnetic Simulation of Airborne Radomes*, ACES Journal 31(5), 473-480, 2016
  ([abstract](https://journals.riverpublishers.com/index.php/ACES/article/view/10097)). The CST
  solution of the published ogive in [validation](validation.md).
- T. Betcke and M. W. Scroggs, *Bempp-cl: A fast Python based just-in-time compiling boundary
  element library*, Journal of Open Source Software 6(59), 2879, 2021.
- T. C. A. Molteno, *NEC2++: An NEC-2 compatible Numerical Electromagnetics Code*, Electronics
  Technical Reports 2014-3, 2014. The `necpp` package used by the tests.
