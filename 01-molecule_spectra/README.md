# Exercise 1: Molecule absorption spectra (pyarts3)

Single-molecule absorption cross sections from the microwave (rotational
spectra) to the infrared (vibrational spectra), computed with the pyarts3
recipe `pa.recipe.SingleSpeciesAbsorption`.  The recipe returns the *total*
absorption (line-by-line Voigt plus predefined/CIA continua), converted to a
cross section via the species number density.  The ARTS 3 port of the ARTS 2.6
exercise `01-molecule_spectra`.

Use the repository's `arts3Lectures` environment and run commands from this
directory:

```sh
mamba run -n arts3Lectures python absorption_pyarts3.py
```

The first run downloads the ARTS 3 catalogues (cached under `~/.cache/arts/`).
Note that `pa.data.download()` is silently skipped when the environment
variables `ARTS_DATA_PATH` or `ARTS_INCLUDE_PATH` are set; make sure neither
is set so the exercise uses the standard catalogues shipped with the ARTS 3
release.

## Files

| File | Description |
| --- | --- |
| `absorption_pyarts3.py` | Module (`calculate_absxsec`, `tag2tex`) and standalone script (N2O example) |
| `absorption.ipynb` | Student notebook with the exercise tasks |
| `absorption_solution.ipynb` | Lecturer solution: step-by-step worked tasks (each step explained, with tables and embedded figures — fully executed) plus answers to the discussion questions |
| `plots/` | Figures produced by the scripts/notebooks |

## Workflow

Work through `absorption.ipynb`; the reference answers and completed
calculations are in `absorption_solution.ipynb`.

## Data

All spectroscopic data comes from the standard ARTS 3 packages downloaded by
`pa.data.download()` (line data from `arts-cat-data`, nothing else needed);
the exercise itself adds no local data files.

## Differences to the ARTS 2.6 exercise

* The calculation goes through the pyarts3 recipe rather than a hand-built
  workspace.  The recipe includes the predefined continua in addition to the
  lines — for the isolated line-shape study see exercise 02, which excludes
  them deliberately.
