# Morison_Element (pywecsim port)

Offshore-wind monopile (D = 10 m, 30 m water depth) + tower, welded to the sea bed, in an
irregular PM sea (Hs = 2 m, Tp = 5 s). `run.py` runs both sub-cases (as `runMorisonElement.m`)
and draws `plotMorisonElement.m`:

* `morisonElement`: monopile = drag body (`nonHydro = 2`), one Morison element
  (`option = 1`, Cd = Ca = 1), 3-direction spread sea (0/30/90 deg, 10/20/70 %);
* `monopile`: monopile = BEM hydro body (`hydroData/monopile.h5`), long-crested.

## Simulink -> Python

| monopile.slx block | pywecsim |
|---|---|
| Rigid Body body(1) monopile, body(2) tower | `bodyClass` (`nonHydro` 2/0 and 1) |
| Fixed constraint world -> monopile, monopile -> tower | `constraintClass` (Fixed) |
| (Morison element inside the body block) | `wecsim.core.advanced` Morison plugin (`irregWaveMorison.m`) |

No user blocks.

## Validation

* The Morison force (`-forceMorisonAndViscous`) is recomputed independently from the WEC-Sim
  source `irregWaveMorison.m` (fixed body) at 200 samples: agreement to 1e-15 in all DOFs,
  including WEC-Sim's quirk that every direction uses the first direction's random phases.
* BEM excitation std vs spectral prediction `sum 1/2 |X|^2 A dw`: surge 4.98e5 vs 5.36e5 N,
  pitch 4.46e6 vs 4.69e6 N m (one 300 s realisation; the elevation std is also 5 % below Hs/4).
* Morison vs BEM: same sign/phase behaviour but ~9x larger. Expected from the app's input:
  `VME = pi*10^2*30` uses the diameter as radius (4x the volume), a single element at z = -5 m
  carries the whole column, and D/lambda ~ 0.25 is in the diffraction regime.

## Note

`runMorisonElement.m` has a typo (`"monpile"`), so in MATLAB only the Morison case runs; both are
run here.
