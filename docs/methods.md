# Methods

The equations that EdgeCEM solves for radomes, with the module that holds each. The reasons for
the choices are in the [design notes](design.md) and the measured errors in
[validation](validation.md).

Fields vary as $e^{+j\omega t}$ and are peak phasors in SI units. $k$ is the wavenumber and $\eta$ the
wave impedance of air. The far field is $\mathbf E(\mathbf r) = \mathbf F(\theta,\phi)\,e^{-jkr}/r$ with $\mathbf F$ in volts and its
phase at the global origin.

## Currents that radiate

Every solution ends as electric and magnetic point currents $\mathbf J_i, \mathbf M_i$ at points $\mathbf r_i$, each already
multiplied by the area it stands for (`edgecem.sources`). With $\mathbf R = \mathbf r - \mathbf r_i$ and $G = e^{-jkR}/4\pi R$,

$$\mathbf E = -jk\eta \sum_i \Big(1 + \frac{\nabla\nabla}{k^2}\Big) G\,\mathbf J_i - \sum_i \nabla G \times \mathbf M_i ,\qquad
\mathbf H = \sum_i \nabla G \times \mathbf J_i - \frac{jk}{\eta}\sum_i \Big(1 + \frac{\nabla\nabla}{k^2}\Big) G\,\mathbf M_i .$$

Near fields, far fields and the field that one part throws on another all come from these two sums.

## Arrays

Metal is solved with the electric-field integral equation, Rao-Wilton-Glisson functions $\mathbf f_n$ on triangles, and
Galerkin testing (`edgecem.mom`):

$$Z_{mn} = jk\eta \iint \Big[\mathbf f_m\cdot\mathbf f_n - \frac{1}{k^2}\,\nabla\!\cdot\mathbf f_m\,\nabla\!\cdot\mathbf f_n\Big] G\;dS'dS .$$

One factorization gives the current for each port and the scattering matrix.

## The flat layered wall

`edgecem.layers` multiplies the transfer matrices of the layers for TE and TM waves at angle $\theta$ from the
normal. With $n^2 = \varepsilon_r(1 - j\tan\delta)$ and $q=\sqrt{n^2-\sin^2\theta}$, a layer of thickness $d$ has

$$\begin{pmatrix}\cos kqd & jZ\sin kqd\\ \tfrac{j}{Z}\sin kqd & \cos kqd\end{pmatrix},\qquad
Z_{TE} = \eta/q,\quad Z_{TM} = \eta q/n^2 .$$

The result is a transmission and a reflection coefficient for the tangential electric field. Below, $T$ and $R$ are
those coefficients referred to the middle of the wall, with the phase of the same path in air taken out. A wall of
air then has $T=1$ and $R=0$.

## The curved wall, locally flat

`edgecem.radome.cover` treats each triangle of the wall as part of a flat wall. The direction of travel is that of the
Poynting vector $\tfrac12\mathrm{Re}\,\mathbf E\times\mathbf H^*$ of the arriving field, for each port alone. That gives the angle and the TE and
TM axes. The wall is replaced by the currents on its middle surface that produce the change it makes:

$$\mathbf J = \hat{\mathbf n}\times\big[(T-1) + R\big]\mathbf H_t,\qquad
\mathbf M = -\hat{\mathbf n}\times\big[(T-1) - R\big]\mathbf E_t ,$$

where $\hat{\mathbf n}$ points to the side that the wave leaves toward, and $T$ and $R$ act on the TE and TM parts separately.

These currents radiate onto the array and onto the rest of the wall. The array answers through its own factored
matrix, the wall by the same rule, and the passes repeat until one adds less than $10^{-3}$ of the first. The sum over
the passes is a Neumann series. It converges slowly, and its error grows, when the wall reflects strongly.

## The curved wall, to first order

The wall that `edgecem.fixed.cover_fixed` uses, in `edgecem.walls`, keeps one more term. A flat wall is an operator that multiplies
the plane wave with tangential wave vector $\mathbf k_t$ by a matrix $D(\mathbf k_t)$. Applied to $\mathbf a(\mathbf s)\,e^{j\psi(\mathbf s)}$ with a slow
amplitude $\mathbf a$ and a fast phase $\psi$, its expansion is

$$D\,\mathbf a + \frac{j}{2}\sum_i\big[G_i\,\partial_i\mathbf a + \partial_i(G_i\,\mathbf a)\big],\qquad
G_i = \frac{\partial D}{\partial k_i}\Big|_{\mathbf k_t = \nabla\psi} .$$

The first term is the locally flat rule. The second holds what is left to first order when the amplitude, the direction
of travel or the direction of the wall changes from place to place. In terms of rays, a ray leaves a slanted wall
further along than it entered. The symmetric form, half of $G\,\partial\mathbf a$ and half of $\partial(G\mathbf a)$, is the one that belongs to
an operator whose symbol varies slowly.

A plane wave can be named by its electric or its magnetic field, which gives two versions of the rule. Close to an
antenna they differ at second order, with opposite signs, and the library uses half of each. That is a choice made from
comparisons, not a result derived from Maxwell's equations. The versions were developed against Meep on solid walls, and
then they and their average were compared on three exact shells and an ogive made of one sheet:

| Error in dB | From E | From H | Average |
|---|---|---|---|
| Thin shell, main beam RMS | 0.01 | 0.02 | 0.01 |
| Half-wave shell, main beam RMS | 0.06 | 0.05 | 0.03 |
| Sandwich shell, main beam RMS | 0.02 | 0.02 | 0.01 |
| Ogive of one sheet, main beam RMS, worst of nine beams | 0.08 | 0.13 | 0.07 |
| Ogive of one sheet, loss, worst of nine beams | 0.04 | 0.13 | 0.08 |

The average has the smallest error for the half-wave and sandwich shells. On the ogive it is barely ahead of the version
from E in the main beam, and behind it in loss. The differences are small against the 0.3 dB that the planner states for
ogives. Sandwich walls on ogives and domes, flat walls, gimbal angles to 60 degrees and the smaller dish were compared
only after the choice.

The phase $\psi$ is taken as $-k$ times the distance to a group of sources, so the antenna is divided into groups one
wavelength across and the wall answers each of them. Derivatives along the wall come from a plane fitted to the 12
nearest triangles. The first-order term is limited to half of the arriving field, a limit that matters only at grazing
incidence.

## Antennas whose field is given

A dish or an imported antenna is a fixed set of currents (`edgecem.fixed`). For an aperture with field $\mathbf E_a$ across
it, constant in phase, they are those of Huygens:

$$\mathbf J = \hat{\mathbf z}\times\mathbf H_a = -\mathbf E_a/\eta,\qquad \mathbf M = -\hat{\mathbf z}\times\mathbf E_a .$$

The amplitude is a parabola on a pedestal, $c + (1-c)(1 - r^2/a^2)$, with $c$ set by the edge taper.

Waves that the radome sends back pass through the antenna. Real hardware would scatter them. What arrives in the ports
follows from reciprocity, with the wall's currents and the antenna's own field per port $m$:

$$S_{mn} = -\tfrac12 \sum_i\big(\mathbf E_m\cdot\mathbf J_i^{(n)} - \mathbf H_m\cdot\mathbf M_i^{(n)}\big) .$$

This is exact for a matched antenna that receives with the field it transmits.

A radome from the library can end in a metal tip (`Radome.ogive(..., metal_tip=...)`). It takes the currents of physical
optics from the antenna's own field and ignores what the rest of the wall sends to it. Problem files have no such tip,
because the only comparison with one missed its targets.

### Boresight error

The four quadrants of the aperture are separate excitations. Their sum $\Sigma$ is the beam, and the differences left
minus right and top minus bottom, $\Delta_x$ and $\Delta_y$, vanish where a tracking radar believes the target to be. For
quadrants that differ in place but not in phase, the ratio $\Delta/\Sigma$ is imaginary near the axis. The null is where both

$$\mathrm{Im}\,\frac{\Delta_x}{\Sigma} = 0,\qquad \mathrm{Im}\,\frac{\Delta_y}{\Sigma} = 0 ,$$

for a target with the polarization of the bare antenna. `null_shift_deg` is how far the radome moves that point within
the plane of the gimbal angle, and `null_shift_across_deg` how far across it.

### Imported near fields

$\mathbf E$ and $\mathbf H$ on a closed surface with outward normal give $\mathbf J = \hat{\mathbf n}\times\mathbf H$ and $\mathbf M = -\hat{\mathbf n}\times\mathbf E$. By the equivalence
principle these radiate the antenna's field outside the surface and nothing inside. `edgecem nearfield` measures what
they leave inside. A wrong sign, a wrong ratio of $E$ to $H$, the time convention $e^{-i\omega t}$, or samples too far apart
all leave a field there, and the file is refused. A wrong common scale does not, so the radiated power is reported
for the user to compare.

## Platforms

Large bodies are solved by physical optics (`edgecem.installed`): $\mathbf J = 2\hat{\mathbf n}\times\mathbf H$ on every triangle that the
antenna can see, and zero elsewhere.

## References

- S. M. Rao, D. R. Wilton and A. W. Glisson, *Electromagnetic scattering by surfaces of arbitrary shape*, IEEE
  Transactions on Antennas and Propagation 30(3), 1982. The functions $\mathbf f_n$.
- D. J. Kozakoff, *Analysis of Radome-Enclosed Antennas*, 2nd edition, Artech House, 2010. Flat-wall and surface-integration
  methods for radomes, and the definitions of boresight error.
- J. W. Jordan and B. L. Cannon, *Discretized Aperture Integration, Surface Integration Analysis of Airborne Radomes*, ACES
  Journal 31(3), 2016, linked in the [design notes](design.md#related-work). Dividing the antenna into small groups that
  each have their own direction of travel at the wall.
- L. Hörmander, *The Analysis of Linear Partial Differential Operators III*, Springer, 1985, chapter 18. The symmetric
  first-order term is that of the Weyl quantization.
