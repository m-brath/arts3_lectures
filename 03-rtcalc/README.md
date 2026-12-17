# Exercise 3: Atmospheric brightness temperature spectra (pyarts3)

Clear-sky radiative transfer: zenith opacity and brightness temperature
spectra of a midlatitude-summer atmosphere over a smooth land surface, for a
ground-based observer, an aircraft at 10 km, and a satellite at 800 km
(nadir), using the N2/O2/H2O line catalogues.  The ARTS 3 port of the ARTS
2.6 exercise `03-rtcalc`.

Use the repository's `arts3Lectures` environment and run commands from this
directory:

```sh
mamba run -n arts3Lectures python rtcalc_pyarts3.py
```

The first run downloads the ARTS 3 catalogues (cached under `~/.cache/arts/`).
Note that `pa.data.download()` is silently skipped when the environment
variables `ARTS_DATA_PATH` or `ARTS_INCLUDE_PATH` are set; make sure neither
is set so the exercise uses the standard catalogues shipped with the ARTS 3
release.

## Files

| File | Description |
| --- | --- |
| `rtcalc_pyarts3.py` | Module (`run_arts`, `tags2tex`, Planck inversion) and standalone script |
| `rtcalc.ipynb` | Student notebook with the exercise tasks |
| `rtcalc_solution.ipynb` | Lecturer solution: step-by-step worked tasks (each step explained, with tables and embedded figures — fully executed) plus answers to the discussion questions |
| `plots/` | Figures produced by the scripts/notebooks |

## Workflow

Work through `rtcalc.ipynb`; the reference answers and completed
calculations are in `rtcalc_solution.ipynb`.

## Data

All line and profile data come from the standard ARTS 3 packages downloaded
by `pa.data.download()`: the line catalogues from `arts-cat-data` and the
midlatitude-summer atmosphere from `arts-xml-data`
(`planets/Earth/afgl/midlatitude-summer/`, read via `atm_fieldRead`).  The
exercise adds no local data files.

## Differences to the ARTS 2.6 exercise

* The lecture species tags `N2`/`O2`/`H2O` resolve to the plain `lines/`
  catalogues of ARTS 3 (`species_from_tags`); the `-PWR2022`-style heavy line
  sets are not used.
* The 2.6 profile calls (`AtmosphereSet1D`/afgl reading) are replaced by
  `ws.atm_fieldRead(basename="planets/Earth/afgl/midlatitude-summer/")`; the
  surface temperature is taken from the lowest profile level.
* Brightness temperature is obtained by inverting the Planck function from
  the intensity output with `spectral_rad_transform_operatorSet(option="Tb")`.
