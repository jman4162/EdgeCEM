# Validation

Written by `scripts/validation_report.py`; do not edit by hand. Lengths are in wavelengths.

Levels: **V0** implemented, **V1** checked against itself or by conservation and convergence,
**V2** against an exact solution, **V3** against another solver, **V4** against measurement.
Nothing here is V4: no result has been compared with a measurement.

Targets were set before the code was written. A missed target is marked **missed** and is
discussed under the tables.

EdgeCEM 0.2.0, Python 3.12.13, numpy 2.5.5, numba 0.68.1, Darwin arm64.

## Moment method, scattering

Level V2 (exact series).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| Metal sphere, ka = 1, bistatic RCS | Mie series | < 0.3 dB RMS, falling with refinement | 0.065 dB, then 0.023 dB on a finer mesh | met |
| Metal sphere, ka = 2, bistatic RCS | Mie series | < 0.3 dB RMS, falling with refinement | 0.094 dB, then 0.032 dB on a finer mesh | met |
| Impedance-sheet sphere, resistive, inductive and capacitive | Analytic series | < 0.3 dB RMS | worst 0.151 dB | met |

## Ports, coupling and loads

Level V3 (NEC2).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| Round wire dipole of radius 0.0005, input impedance | NEC2 | 5% | 0.4% | met |
| Round wire dipole of radius 0.0025, input impedance | NEC2 | 5% | 3.8% | met |
| Strip dipole 0.002 wavelengths wide, input impedance | NEC2, wire of equivalent radius | 5% | 4.2% | met |
| Strip dipole 0.01 wavelengths wide, input impedance | NEC2, wire of equivalent radius | 5% | 9.5% | **missed** |
| Mutual impedance of two dipoles at 0.25, 0.5 and 1 wavelength | NEC2 | 5% | 3.1%, 3.1%, 3.2% | met |
| Mutual impedance of two dipoles at 0.25, 0.5 and 1 wavelength | Sinusoidal-current theory (phased-array-modeling) | 15% | 25%, 27%, 28% | **missed** |
| Nine reactively loaded dipoles under a plane wave, main lobe | NEC2 with lumped loads | < 0.5 dB | 0.33 dB | met |

## Finite arrays and Vivaldi elements

Level V1, and V3 for Vivaldi scattering (energy, mesh convergence, Bempp-cl).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| Power radiated over power accepted, 4x4 dipoles and 3x3 connected Vivaldis | Conservation of energy | 1% | within 0.0038% | met |
| Vivaldi element on three meshes, edges 0.12, 0.08 and 0.06 wavelengths | Finest mesh | converged; no number set | reflection moves 0.007 then 0.015; gain -0.33 then +0.03 dB |  |
| Vivaldi element under three plane waves, same mesh (scattering only, not the fed port) | Bempp-cl 0.4.2, run separately on 2026-12-12 | < 0.5 dB | currents differ by 0.06%, patterns by 0.04 dB at most | met |

## Reconfigurable surfaces

Level V1; the load model is covered by the NEC2 check above (self-consistency).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| 10x10 lossless surface: reflected amplitude over the load range | 1 for an infinite lossless surface | none set | 0.98 to 1.04, phase span 358 degrees |  |
| Coupling-aware state search, 1 and 2 bits, 13 angles from 10 to 70 degrees | Ideal phase ramp in the same solver | never worse | +0.00 to +10.71 dB, median +0.82 dB | met |

## Radomes

Level V2 for spherical shells, V1 for other shapes (exact shell series, full-wave thin sheet).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| Flat lossy wall, both polarizations | Closed-form slab | 1e-10 | 2e-16 | met |
| Dipole in a closed thin monolithic shell, 8 radii from 2 to 4, 4 positions | Exact modal series | < 0.3 dB RMS | at most 0.36 dB, median 0.16 dB | **missed** |
| Same, 4 radii from 1.5 to 1.85 | Exact modal series | none set | at most 0.63 dB, median 0.27 dB |  |
| Dipole in a closed A-sandwich shell, 8 radii from 2 to 4, 4 positions | Exact modal series | < 0.3 dB RMS | at most 0.36 dB, median 0.09 dB | **missed** |
| Same, 4 radii from 1.5 to 1.85 | Exact modal series | none set | at most 0.57 dB, median 0.16 dB |  |
| Dipole in a closed half-wave shell, 8 radii from 2 to 4, 4 positions | Exact modal series | < 0.3 dB RMS | at most 0.47 dB, median 0.18 dB | **missed** |
| Same, 4 radii from 1.5 to 1.85 | Exact modal series | none set | at most 0.57 dB, median 0.29 dB |  |
| Dipole in a closed dense monolithic, at the planner's head-on limit, shell, 8 radii from 2 to 4, 4 positions | Exact modal series | < 0.3 dB RMS | at most 0.40 dB, median 0.21 dB | **missed** |
| Same, 4 radii from 1.5 to 1.85 | Exact modal series | none set | at most 0.75 dB, median 0.36 dB |  |
| Dipole in a closed detuned half-wave, near the oblique limit, shell, 8 radii from 2 to 4, 4 positions | Exact modal series | < 0.3 dB RMS | at most 0.51 dB, median 0.21 dB | **missed** |
| Same, 4 radii from 1.5 to 1.85 | Exact modal series | none set | at most 0.59 dB, median 0.40 dB |  |
| Thin monolithic shell, all 12 radii, counting directions where the shell cancels the field | Exact modal series | none set | at most 3.16 dB, median 0.18 dB |  |
| Quarter-wave shell, which the planner refuses, 8 radii from 2 to 4 | Exact modal series | none set | at most 1.41 dB, median 0.54 dB |  |
| Same, off-centre, with and without the reflected field returning | Exact modal series | none set | 1.30 dB one-way, 0.14 dB two-way |  |
| Change in the centred dipole's impedance, over its resistance | Exact modal series | same trend and size | within 0.038 | met |
| 3x3 array under a low-contrast dome, scanned to 45 degrees | Wall inside the moment-method matrix | published | insertion loss within 0.01 of up to 0.17 dB; boresight error within 0.0 of up to 0.5 degrees; S within 0.0016 of a 0.0509 change |  |
| 3x3 array under a low-contrast ogive, scanned to 45 degrees | Wall inside the moment-method matrix | published | insertion loss within 0.11 of up to 0.27 dB; boresight error within 1.0 of up to 1.4 degrees; S within 0.0005 of a 0.0077 change |  |
| 3x3 array under a dense dome, scanned to 45 degrees | Wall inside the moment-method matrix | published | insertion loss within 0.08 of up to 0.58 dB; boresight error within 0.3 of up to 1.4 degrees; S within 0.0054 of a 0.1513 change |  |
| 3x3 array under a dense ogive, scanned to 45 degrees | Wall inside the moment-method matrix | published | insertion loss within 0.53 of up to 1.15 dB; boresight error within 3.9 of up to 6.0 degrees; S within 0.0025 of a 0.0294 change |  |
| 3x3 array under a sandwich dome, scanned to 45 degrees | Both skins as sheets inside the moment-method matrix | published | insertion loss within 0.08 of up to 0.09 dB; boresight error within 0.4 of up to 0.7 degrees; S within 0.0082 of a 0.0206 change |  |
| 3x3 array under a sandwich ogive 3 long, scanned to 45 degrees | Both skins as sheets inside the moment-method matrix | published | insertion loss within 0.21 of up to 0.28 dB; boresight error within 1.3 of up to 1.4 degrees; S within 0.0035 of a 0.0042 change |  |
| 3x3 array under a sandwich ogive 5 long, scanned to 45 degrees | Both skins as sheets inside the moment-method matrix | published | insertion loss within 0.30 of up to 1.07 dB; boresight error within 1.7 of up to 6.4 degrees; S within 0.0030 of a 0.0023 change |  |
| 2x2 array, whose beam is broad, under a sandwich ogive 5 long | Both skins as sheets inside the moment-method matrix | published | insertion loss within 0.43 of up to 1.58 dB; boresight error within 33.4 of up to 17.5 degrees; S within 0.0028 of a 0.0045 change |  |
| Same 2x2 array under a sandwich dome of radius 1.7 | Both skins as sheets inside the moment-method matrix | published | insertion loss within 0.13 of up to 0.13 dB; boresight error within 1.3 of up to 2.3 degrees; S within 0.0116 of a 0.0381 change |  |
| 3x3 array under a sandwich dome of radius 2.2 | Both skins as sheets inside the moment-method matrix | published | insertion loss within 0.08 of up to 0.15 dB; boresight error within 1.0 of up to 0.2 degrees; S within 0.0080 of a 0.0460 change |  |

## Dishes and imported antennas behind radomes

Level V2 for spherical shells and an endless flat wall, V3 for solid walls (exact series, Meep, EdgeCEM's own moment method for walls made of sheets).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| Directivity of dishes 12 across with 0, 10 and 20 dB of edge taper | Closed form for large dishes | none set | 0.054 dB at worst |  |
| Dish 3 across, imported from its field on a box and on a sphere, peak gain | The dish itself | none set | 0.002 dB at worst |  |
| Dish 3 across, off centre and turned by 30 degrees, in closed shells of radius 3: thin, half-wave and sandwich | Exact series | < 0.3 dB RMS | main beam 0.029 dB RMS, null 0.005 degrees, at worst | met |
| Dish 3 across in a solid wall, sphere, half-wave, straight ahead | Meep | < 0.5 dB loss | loss 0.03 dB, main beam 0.04 dB RMS; Meep's loss is 0.01 dB and changed by 0.03 on a grid twice as fine | met |
| Dish 3 across in a solid wall, sphere, quarter-wave, straight ahead | Meep | < 0.5 dB loss | loss 0.03 dB, main beam 0.09 dB RMS; Meep's loss is 1.13 dB and changed by 0.00 on a grid twice as fine | met |
| Dish 3 across in a solid wall, ogive 2.5 by 5, half-wave, straight ahead | Meep | < 0.5 dB loss | loss 0.10 dB, main beam 0.17 dB RMS; Meep's loss is 0.26 dB and changed by 0.03 on a grid twice as fine | met |
| Dish 3 across in a solid wall, ogive 2.5 by 5, half-wave at the slant, straight ahead | Meep | < 0.5 dB loss | loss 0.01 dB, main beam 0.19 dB RMS; Meep's loss is 0.04 dB and changed by 0.02 on a grid twice as fine | met |
| Dish 3 across in a solid wall, ogive 2.5 by 5, thin, straight ahead | Meep | < 0.5 dB loss | loss 0.11 dB, main beam 0.13 dB RMS; Meep's loss is 0.47 dB and changed by 0.05 on a grid twice as fine | met |
| Dish 3 across in a solid wall, ogive 2.5 by 3.5, half-wave, straight ahead | Meep | < 0.5 dB loss | loss 0.03 dB, main beam 0.06 dB RMS; Meep's loss is 0.10 dB and changed by 0.00 on a grid twice as fine | met |
| Dish 3 across, ogive 2.4 by 5, one sheet, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.08 of up to 0.47 dB, main beam 0.07 dB RMS, null 0.06 of up to 0.57 degrees, which is 0.3% of the beamwidth | met |
| Dish 3 across, ogive 2.4 by 5, sandwich, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.14 of up to 0.55 dB, main beam 0.11 dB RMS, null 0.10 of up to 0.93 degrees, which is 0.4% of the beamwidth | met |
| Dish 3 across, ogive 2.4 by 5, light sandwich, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.02 of up to 0.13 dB, main beam 0.03 dB RMS, null 0.07 of up to 0.57 degrees, which is 0.3% of the beamwidth | met |
| Dish 2 across, ogive 2 by 5, sandwich, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.21 of up to 0.85 dB, main beam 0.17 dB RMS, null 0.35 of up to 1.48 degrees, which is 1.1% of the beamwidth | met |
| Dish 3 across, ogive 2 by 4, sandwich, 3 beams to 20 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.25 of up to 0.73 dB, main beam 0.20 dB RMS, null 0.04 of up to 1.01 degrees, which is 0.2% of the beamwidth | met |
| Dish 2 across, ogive 1.8 by 4.5, sandwich, 3 beams to 20 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.28 of up to 1.12 dB, main beam 0.21 dB RMS, null 0.09 of up to 1.73 degrees, which is 0.3% of the beamwidth | met |
| Dish 3 across without taper, ogive 2.4 by 5, sandwich, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.15 of up to 0.61 dB, main beam 0.13 dB RMS, null 0.12 of up to 0.91 degrees, which is 0.6% of the beamwidth | met |
| Panel 3 by 2 without taper, ogive 2.4 by 5, sandwich, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.5% of the beamwidth | loss 0.13 of up to 0.75 dB, main beam 0.12 dB RMS, null 0.12 of up to 0.95 degrees, which is 0.5% of the beamwidth | met |
| Dish 3 across, dome 2.4, sandwich, 9 beams to 60 degrees | Moment method with the wall as sheets | as stated: < 0.1 dB loss, null < 0.5% of the beamwidth | loss 0.03 of up to 0.08 dB, main beam 0.03 dB RMS, null 0.03 of up to 0.03 degrees, which is 0.2% of the beamwidth | met |
| Dish 2 across, dome 2.2, light sandwich, 3 beams to 20 degrees | Moment method with the wall as sheets | as stated: < 0.1 dB loss, null < 0.5% of the beamwidth | loss 0.01 of up to 0.01 dB, main beam 0.02 dB RMS, null 0.05 of up to 0.03 degrees, which is 0.1% of the beamwidth | met |
| Dish 3 across, flat, one sheet, 7 beams to 45 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.0% of the beamwidth | loss 0.05 of up to 0.47 dB, main beam 0.04 dB RMS, null 0.03 of up to 0.15 degrees, which is 0.2% of the beamwidth | met |
| Dish 3 across, flat, sandwich, 7 beams to 45 degrees | Moment method with the wall as sheets | as stated: < 0.3 dB loss, null < 1.0% of the beamwidth | loss 0.08 of up to 0.11 dB, main beam 0.07 dB RMS, null 0.13 of up to 0.38 degrees, which is 0.6% of the beamwidth | met |
| Dish 3 across, endless half-wave flat wall, both polarizations, gimbal at 0, 15, 30 degrees | Exact: far field times transmission | as stated: < 0.3 dB loss | loss 0.09 dB, null 0.07 degrees, at worst | met |
| Dish 3 across, endless half-wave flat wall, both polarizations, gimbal at 45 degrees | Exact: far field times transmission | as stated: < 0.3 dB loss | loss 0.16 dB, null 0.19 degrees, at worst | met |
| Published ogive at 7 GHz, permittivity 7, metal tip, gimbal to 30 degrees in both planes: insertion loss | CST, read from the paper's curves | < 0.4 dB | 0.56 dB at worst from the slot array, 0.50 from the paper's own aperture | **missed** |
| Published ogive at 7 GHz, permittivity 7, metal tip, gimbal to 30 degrees in both planes: size of the null's shift | CST, read from the paper's curves | < 0.2 degrees | 0.84 degrees at worst from the slot array, 0.76 from the paper's own aperture | **missed** |

## Installed antennas by physical optics

Level V2 for a plate, V1 otherwise (closed form, EdgeCEM's own moment method).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| Plate at normal incidence | 4 pi A^2 / wavelength^2 | 1% | 1e-13 | met |
| Dipole above a 4x4 plate | Full moment method | published | main beam 0.12 dB RMS, 0.25 dB at worst; median 1 dB off more than 120 degrees from up |  |
| Dipole above a 3x2x1 box | Full moment method | published | main beam 0.34 dB RMS, 0.73 dB at worst; median 2 dB off more than 120 degrees from up |  |
| Dipole above a cylinder 5 long | Full moment method | published | main beam 0.52 dB RMS, 1.04 dB at worst; median 5 dB off more than 120 degrees from up |  |
| Dipole half a wavelength above an aircraft 8 long | Full moment method | published | main beam 1.22 dB RMS, 2.91 dB at worst; median 10 dB off more than 120 degrees from up |  |
| 4x4 array with a ground plane above the aircraft | Full moment method | published | main beam 0.43 dB RMS, 0.61 dB at worst; median 3 dB off more than 120 degrees from up |  |
| 4x4 array above a cylinder, scanned along it to 60, 75 and 90 degrees | Full moment method | published | main beam 0.20 dB RMS, 0.44 dB at worst; median 3 dB off more than 120 degrees from up |  |
| Same array beside a bulkhead, scanned to 31 degrees from its edge | Full moment method | published | main beam 0.14 dB RMS, 0.20 dB at worst; median 3 dB off more than 120 degrees from up |  |
| Same, scanned into the bulkhead, which the planner refuses | Full moment method | published | main beam 0.80 dB RMS, 1.48 dB at worst; median 3 dB off more than 120 degrees from up |  |
| 4x4 array under an A-sandwich dome on the aircraft | Array and aircraft in one matrix, same wall model | published | main beam 0.31 dB RMS, 0.56 dB at worst; median 4 dB off more than 120 degrees from up |  |

## Near fields, where they are shown

Level V1 (mesh refinement, full-wave thin sheet).

| Check | Reference | Target | Measured | |
|---|---|---|---|---|
| 3x3 array under a sandwich dome, wall mesh refined from 0.14 to 0.07 | The finer mesh | < 1% | 0.10% | met |
| 3x3 array under a low-contrast dome, inside and outside | Wall inside the moment-method matrix | < 2% | 0.41%, where the dome itself changes the field by 11% | met |
| 3x3 array under a dense dome, inside and outside | Wall inside the moment-method matrix | < 2% | 0.73%, where the dome itself changes the field by 22% | met |
| 3x3 array alone, its own mesh refined from 0.13 to 0.05 | The finer mesh | none set | 2.9% |  |
| Same array above a cylinder, the cylinder's mesh refined from 0.14 to 0.07 | The finer mesh | none set | 0.1% |  |

## Missed targets and weak spots

- **Walls in front of dishes: how the model was chosen.** The first-order term can be built on the
  electric or on the magnetic field, and the average of both was chosen from comparisons with Meep, the
  shells and an ogive of one sheet ([methods](methods.md)). Those rows are therefore not independent
  of the model. The sandwich and flat walls, the wide gimbal angles and the smaller dish were compared
  after the choice.
- **Targets marked "as stated".** They are what the planner promises, and it promises what these
  comparisons showed. Meeting them guards against later changes and is not evidence of its own.
- **Dishes under ogives with a sandwich wall.** These have the largest error, up to 0.28 dB in loss,
  and it was not traced. It is largest for the smallest radomes.

- **Wide strip dipole against NEC2.** NEC2 models a round wire, so the strip is compared with
  a wire of a quarter of its width in radius. Meshing that round wire instead removes
  more than half of the difference. The rest grows with radius and was not traced; the two codes also
  differ in how they model the feed gap and the wire's ends.
- **Mutual impedance against sinusoidal-current theory.** The theory assumes the current shape.
  NEC2, which solves for the current, agrees with EdgeCEM where the theory does not.
- **Change in S under a radome.** Where the wall reflects little, the change is a few thousandths
  and the model's error is about as large. Read changes below 0.01 as zero.
- **Closed shells.** The wall model treats a curved wall as locally flat, so the error falls as
  the radius grows. It rises with the wall's reflection, because every wave thrown back across
  the radome picks up the error again. The planner states 0.6 dB for domes of radius 2 and up
  and 0.8 dB for smaller domes and ogives, and refuses walls that reflect too much.
- **How the shell error is counted.** Directions count when the exact field is within 10 dB of
  its peak with the shell as well as without it. An earlier version left out "with the shell" and
  used radii 2, 3 and 4 only. Between those radii a shell can cancel the field in one direction,
  and the error in decibels there outweighs all others. The table has a row for that count too.

- **The published ogive.** This is the 7 GHz case of
  [Cannon and Jordan](https://journals.riverpublishers.com/index.php/ACES/article/view/10097), solved
  there with CST. It was chosen as a stress test, and the planner refuses it for three reasons: the
  wall reflects too much, the ogive is too slender and the antenna is too close. The model misses both
  targets, and pointing by far more than loss. The paper calls 11 in the base radius, but its other
  dimensions fit only a diameter of 11 in, which is what was solved. Its antenna is an array of slots;
  ours is an evenly lit disc with the same first null. The paper does not define the sign of its angles
  in both planes, so sizes are compared. The readings are in `tests/data/cannon_jordan_2016.json`.

## What has not been checked

- No comparison with a measured antenna, radome or surface.
- The fed Vivaldi port and the Vivaldi array have no independent reference; only the bare
  element's scattering does.
- Arrays under radomes other than spheres were compared with EdgeCEM's own moment method, with walls
  made of one or two sheets. Solid walls on ogives were compared with Meep for dishes, straight
  ahead only.
- The scattering of real antenna hardware: a dish or an imported antenna lets returning waves pass.
- An HFSS near-field file written by HFSS itself. The reader follows the published format.
- Near fields have no independent reference and no part in the planner's stated error. They are
  hidden within 0.15 wavelengths of any surface, where the field of the discrete currents depends
  on the mesh, and inside radome walls and solid bodies.
- Platforms were at most 12 wavelengths long.
- Reciprocity holds by construction in the moment method and is not listed as evidence there.
  Power balance nearly does too: it tests that the far field and the matrix agree with each
  other, not that either is accurate. For radomes and physical optics neither is built in.
