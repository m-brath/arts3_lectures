# Exercise 4: Jacobian and opacity rule (pyarts3)

Altitudinal brightness-temperature Jacobians around the 183 GHz water-vapor
line for a midlatitude-summer atmosphere, seen from a satellite at 800 km
(nadir), together with the cumulative (opacity) profile — the basis for the
"radiation originates where τ ≈ 1" opacity rule.  The ARTS 3 port of the
ARTS 2.6 exercise `04-jacobian`.

The lower boundary is a **Fresnel surface** with 0.4 reflectivity at nadir
(emissivity 0.6), *not* a blackbody — the lecture needs a radiatively cool
surface that emits less than a blackbody and mirrors the cold downwelling
radiation back to space.

Use the repository's `arts3Lectures` environment and run commands from this
directory:

```sh
mamba run -n arts3Lectures python jacobian_pyarts3.py
```

The first run downloads the ARTS 3 catalogues (cached under `~/.cache/arts/`).
Note that `pa.data.download()` is silently skipped when the environment
variables `ARTS_DATA_PATH` or `ARTS_INCLUDE_PATH` are set; make sure neither
is set so the exercise uses the standard catalogues shipped with the ARTS 3
release.

## Files

| File | Description |
| --- | --- |
| `jacobian_pyarts3.py` | Module (`calc_jacobians`, plotting helpers) and standalone script |
| `jacobian.ipynb` | Student notebook with the exercise tasks |
| `jacobian_solution.ipynb` | Lecturer solution: step-by-step worked tasks (each step explained, with tables and embedded figures — fully executed) plus answers to the discussion questions |
| `plots/` | Figures produced by the scripts/notebooks |

## Workflow

Work through `jacobian.ipynb`; the reference answers and completed
calculations are in `jacobian_solution.ipynb`.

## Data

All line and profile data come from the standard ARTS 3 packages downloaded
by `pa.data.download()`: the line catalogues from `arts-cat-data` and the
midlatitude-summer atmosphere from `arts-xml-data`
(`planets/Earth/afgl/midlatitude-summer/`).  The exercise adds no local data
files.

## Differences to the ARTS 2.6 exercise

* The non-blackbody surface of ARTS 2.6 (`surface_scalar_reflectivity = 0.4`
  with `surface_rtprop_agendaSet("Specular_NoPol_ReflFix_SurfTFromt_surface")`)
  is realised in ARTS 3 as a Fresnel surface: `spectral_surf_refl_agendaSet(
  "FlatRealFresnel")` inside the `SurfaceReflectance` surface agenda, driven
  by a scalar refractive index `n = (1 + √0.4)/(1 − √0.4) ≈ 4.441` chosen so
  that the nadir power reflectance ((n−1)/(n+1))² equals the 2.6 value of 0.4.
  Kirchhoff's law gives emissivity 0.6; the downwelling radiation is reflected
  specularly.  Only at non-nadir viewing does the reflectance deviate from the
  2.6 constant, following the Fresnel equations.
* The H2O Jacobian target `unit="rel"` of ARTS 2.6 has no working equivalent
  in this ARTS 3 build, so the absolute→relative (log-VMR) conversion is
  applied explicitly in `calc_jacobians`.
* The cumulative opacity profile and the Jacobian normalisation per km
  reproduce the 2.6 conventions in explicit Python (see module docstring).
* Same species-tag behaviour as exercise 03 (plain `lines/` catalogues).
