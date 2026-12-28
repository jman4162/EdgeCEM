# A weather radar behind a nose cone

A small aircraft carries a flat radar antenna 10 cm wide at 9.4 GHz. It turns on a gimbal inside a pointed
radome. This tutorial finds out how much signal the radome takes, how far it moves the direction that the
radar believes it is looking in, and what happens to both when the wall changes. Nose and antenna are smaller
than real ones, so that the solver finishes in about a minute.

You need `pip install "edgecem[plot,ui]"`.

## Describe it

```bash
edgecem example --antenna aperture > nose.json
```

The file has five parts:

- `frequencies_hz`: 9.4 GHz, a wavelength of 31.9 mm.
- `aperture`: a round antenna 0.1 m in diameter. `edge_taper_db: 10` says that the field at its rim is 10 dB
  below that in the middle, which is typical of a dish fed by a horn. It sits 10 mm in front of the point
  that the gimbal turns about, and that point is the origin.
- `radome`: an ogive 0.08 m in base radius and 0.17 m long, starting 30 mm behind the origin. Its wall is a
  sandwich: two skins of 0.8 mm with 6 mm of foam between them, listed from inside to outside.
- `scan`: the gimbal turns to 0, 20 and 40 degrees, once in the plane of x and z and once in that of y and z.
- `accuracy_db`: the largest error you accept in the gain of the main beam.

## Look at the wall first

```bash
edgecem wall nose.json --incidence-deg 0,30,45,60
```

This takes no time, because it computes the wall as if it were flat and endless. The slanted rows matter
most. Straight ahead, most of this beam meets the nose at 40 to 50 degrees from the normal of the wall, and
with the gimbal at 40 degrees it is 20 to 35. The "Angle on the wall" picture in the report shows where.

## Ask what can be solved

```bash
edgecem plan nose.json
```

The reply names the method for each part, the error to expect, and the time. Here that is a given aperture
field and a wall that is locally flat with first-order terms, 0.4 dB in all. Ask for `"accuracy_db": 0.3`
and the reply is a refusal with the reason, and exit code 3. Nothing is solved in either case.

## Solve and look

```bash
edgecem run nose.json --out nose --fields
edgecem report nose
```

Open `nose/report.html` in a browser. Turn the antenna to 20 degrees and look at the wave with the radome and
without it. The bent wall sends a small part of the beam back across the nose and out on the other side. In
the pattern that is the broad lobe near −85 degrees, about 23 dB below the beam, where the bare antenna
has almost nothing. Radar engineers call it the flash lobe. It can show the radar an echo from a direction it
is not looking in.

`nose/summary.json` holds the numbers. For the plane of x and z, under `radome_effect`:

| Gimbal | `insertion_loss_db` | `null_shift_deg` | `null_shift_error_deg` |
|---|---|---|---|
| 0° | 0.12 | 0.00 | 0.31 |
| 20° | 0.17 | 0.32 | 0.31 |
| 40° | 0.01 | 0.21 | 0.31 |

`insertion_loss_db` is the gain lost in the main beam. `null_shift_deg` is the boresight error of a tracking
radar: how far the null between the two halves of the antenna moves. Straight ahead it must vanish by symmetry.

The last column is how wrong the shift may be. Here it is about as large as the shift itself. The honest reading
is that the radome bends the beam by less than about 0.6 degrees, and not that it bends it by 0.32. The error is
1.5% of this antenna's beamwidth of 21 degrees. A wider antenna has a narrower beam and a smaller error in
proportion.

## Change the wall

Real walls are not made exactly as drawn. This shows the loss when every layer may be 0.1 mm off:

```bash
edgecem wall nose.json --incidence-deg 45 --tolerance 1e-4
```

Now make the wall one solid layer a quarter of a wave thick, which reflects as much as a wall of that material
can. In `nose.json`, replace the three layers by

```json
{"thickness_m": 0.0044, "eps_r": 3.3, "loss_tangent": 0.005}
```

`edgecem plan` now refuses. Its reason says how strongly the wall reflects, and that the model was off by more
than 1 dB for such walls. `edgecem explore` writes a page that shows what such a wall does to a beam, marked as a
rough guide.

## Do the same in the app

```bash
edgecem ui
```

Choose "Dish or panel" as the antenna and "Nose cone" as the shape. The page draws the nose, plots the loss of the
wall, and repeats the planner's verdict after each change.
