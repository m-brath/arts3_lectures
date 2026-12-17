# Exercise 5: Inversion theory (pyarts3)

This port demonstrates a linear Optimal Estimation Method retrieval of the
H2O profile from a simulated, upward-looking 22 GHz water-vapor radiometer.
The profile and a priori covariance retain the legacy exercise's 48 retrieval
levels.

Use the repository's `arts3Lectures` environment and run commands from this directory:

```sh
mamba run -n arts3Lectures python simulate_measurement_pyarts3.py
mamba run -n arts3Lectures python oem_pyarts3.py
```

The first run downloads the ARTS 3 catalogues (cached under `~/.cache/arts/`).
Note that `pa.data.download()` is silently skipped when the environment
variables `ARTS_DATA_PATH` or `ARTS_INCLUDE_PATH` are set; make sure neither
is set so the exercise uses the standard catalogues shipped with the ARTS 3
release.

The generator writes deterministic synthetic data as ARTS 3 `GriddedField1`
XML files to `input/measurement_arts3.xml` and `input/x_true_arts3.xml`. The
notebooks only read those generated files; they do not overwrite them. Run the
student notebook after generating the data, and use the solution notebook to
see completed retrieval, gain-matrix, and averaging-kernel calculations.

The ARTS 3 port uses its available split catalog and continuum data rather than
the exact ARTS 2.6 CKDMT/TRE05 selections. At three sample channels around the
22.235 GHz line, the ARTS 3 brightness temperatures were about 0.197 K (5.2%)
lower than ARTS 2.6; the Jacobian relative norm difference was about 1.3%.
Regenerated measurements are internally consistent with the ARTS 3 forward
model, so do not compare retrieval residuals directly with the legacy
measurement.
