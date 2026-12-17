# Exercise 2: Line shape (pyarts3)

Absorption line shapes of isolated lines: how the 183 GHz water-vapor line
changes with pressure, absorption cross section vs. absorption coefficient,
and full-width at half maximum (FWHM) as a function of pressure (altitude)
for a microwave and an infrared line.  The ARTS 3 port of the ARTS 2.6
exercise `02-line_shape`.

Use the repository's `arts3Lectures` environment and run commands from this
directory:

```sh
mamba run -n arts3Lectures python lineshape_pyarts3.py
```

The first run downloads the ARTS 3 catalogues (cached under `~/.cache/arts/`).
Note that `pa.data.download()` is silently skipped when the environment
variables `ARTS_DATA_PATH` or `ARTS_INCLUDE_PATH` are set; make sure neither
is set so the exercise uses the standard catalogues shipped with the ARTS 3
release.

## Files

| File | Description |
| --- | --- |
| `lineshape_pyarts3.py` | Module (`calculate_absxsec`, `linewidth`, `tag2tex`) and standalone script |
| `lineshape.ipynb` | Student notebook with the exercise tasks |
| `lineshape_solution.ipynb` | Lecturer solution: step-by-step worked tasks (each step explained, with tables and embedded figures — fully executed) plus answers to the discussion questions |
| `plots/` | Figures produced by the scripts/notebooks |

## Workflow

Work through `lineshape.ipynb`; the reference answers and completed
calculations are in `lineshape_solution.ipynb`.

## Data

All spectroscopic data comes from the standard ARTS 3 line catalogues
(`arts-cat-data`) downloaded by `pa.data.download()`; the exercise adds no
local data files.

## Differences to the ARTS 2.6 exercise

* The calculation deliberately uses a **line-by-line-only** (Voigt) workspace
  (`spectral_propmatAddVoigtLTE` without the predefined/CIA continuum) so the
  FWHM analysis sees a clean, isolated line.  (Exercise 01 uses the recipe
  with continua instead.)
* At high pressure the isolated 183 GHz line is very broad (pressure
  broadening); the frequency window used here (±4–5 GHz) is sized so the
  half-maximum level crosses the baseline at all pressures.
* For the infrared-line task the solution uses an isolated ro-vibrational
  line of HCl near 8.6 µm — the dense 10 µm Q-branch of CO2 does not yield a
  cleanly resolvable single line.
