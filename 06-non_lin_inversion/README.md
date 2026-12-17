# Exercise 6: Non-linear OEM retrievals from airborne observations (pyarts3)

This exercise retrieves temperature and water-vapor profiles from simulated
HALO/HAMP airborne microwave radiometer observations using the non-linear
Optimal Estimation Method (OEM).  It is the ARTS 3 port of the ARTS 2.6
exercise `06-non_lin_inversion`: the same flight segment (906 clear-sky
profiles, ~200 km, tropical Pacific), the same five HAMP channel sets
(22/50/90/118/183 GHz), the same simplified sensor (box passbands plus
sidebands, NeDT per band), nadir view from 15 km altitude, surface
temperature 300 K and reflectivity 0.4.

Use the repository's `arts3Lectures` environment and run commands from this directory:

```sh
mamba run -n arts3Lectures python simulate_airborne_measurement_pyarts3.py   # ~1.5 min
mamba run -n arts3Lectures python temperature_retrieval_pyarts3.py           # ~3 min
mamba run -n arts3Lectures python water_vapor_retrieval_pyarts3.py           # ~6 h (!)
```

If `mamba run` does not work on your machine, call
`$HOME/miniforge3/envs/arts3Lectures/bin/python` directly.  The first run downloads the
ARTS 3 absorption catalogues (cached under `~/.cache/arts/`).  Note that
`pa.data.download()` is silently skipped when the environment variables
`ARTS_DATA_PATH` or `ARTS_INCLUDE_PATH` are set; make sure neither is set so
the exercises use the standard catalogues shipped with the ARTS 3 release.

## Workflow

1. **Simulate the measurements** with the ARTS 3 forward model:
   `simulate_airborne_measurement_pyarts3.py` (run once; the results are part
   of the repository).  It writes, per band, the noise-free and noisy
   brightness temperatures (`y_*.xml`, `y_obs_*.xml`), the sensor description
   (`SensorCharacteristics_*.xml`) and the latitudes (`lat.xml`) to
   `observation/generated/`, plus a check plot to
   `check_plots/airborne_measurement.pdf`.  Noise is drawn with a fixed seed
   (12345), so the output is deterministic.  `--limit N` and `--bands ...`
   restrict the run for quick tests.
2. **Work through the student notebooks**, filling in the task cells:
   - `Temperature_retrieval_pyarts3.ipynb`
   - `Water-vapor_retrieval_pyarts3.ipynb`
   Both read the data from `observation/generated/`; they only write figures
   to `plots/`.  The completed reference solutions are the two scripts below.
3. **Reference solutions** (equivalent to the executed notebooks):
   - `temperature_retrieval_pyarts3.py` (50 GHz band, single profile + full
     segment)
   - `water_vapor_retrieval_pyarts3.py` (183 GHz band, log10-VMR state)
   Both accept `--limit N` to restrict the segment loop for a quick test.
   The water-vapor retrieval uses finite-difference Jacobians, so the full
   906-profile segment takes about 6 hours on a laptop; a subset of a few
   tens of profiles is enough to reproduce the plots qualitatively.

## Files

| File | Description |
| --- | --- |
| `nonlin_oem_pyarts3.py` | Module: legacy XML loaders, explicit sensor response, ARTS 3 `ForwardModel`, OEM solvers, HAMP channel definitions, covariance helpers |
| `simulate_airborne_measurement_pyarts3.py` | Regenerates all five bands with ARTS 3 into `observation/generated/` |
| `Temperature_retrieval_pyarts3.ipynb` | Student notebook (tasks left blank) |
| `Water-vapor_retrieval_pyarts3.ipynb` | Student notebook (tasks left blank) |
| `temperature_retrieval_pyarts3.py` | Worked temperature retrieval (50 GHz) |
| `water_vapor_retrieval_pyarts3.py` | Worked water-vapor retrieval (183 GHz) |
| `observation/` | Legacy ARTS 2.6 data, kept unchanged for reference |
| `observation/generated/` | ARTS 3 simulation used by the notebooks and scripts |
| `atmosphere/` | Legacy truth/atmosphere XML (read by the loaders in the module) |
| `prepare_airborne_data.py` | Original developer script (reference only; needs an external GEM scene that is not part of this repository) |

## Differences to the ARTS 2.6 exercise

* **Physics.** The forward model uses the ARTS 3 predefined species
  `H2O-PWR2022`, `O2-PWR2022`, `N2-SelfContPWR2021` — the same absorption
  model family the ARTS 2.6 version used (absorption coefficients agree to
  better than 1e-9 relative precision at 50 GHz / 1e5 Pa / 300 K / 1% H2O).
* **Surface.** ARTS 2 treated the surface reflectivity with specular
  reflection; ARTS 3 uses its flat-scalar surface-reflectance agenda.
  Channels that are opaque in both models agree within ~0.1 K; channels that
  see the surface differ by up to ~2 K (verified for the dropsonde profile
  in the V band: max difference 1.83 K, on the two most surface-sensitive
  channels).  This only shifts the brightness temperatures slightly; the
  retrieval behaviour and results are unchanged.
* **Sensor response.** The ARTS 2 workspace method `sensor_responseGenericAMSU`
  does not exist in ARTS 3.  It is replaced by an explicit, fully documented
  boxcar model (`sensor_f_grid` + `channel_response_weights`): every channel
  is a passband box plus two sideband boxes, each averaged exactly for a
  piecewise-linear spectrum.
* **Measurements.** All five bands were **regenerated** with the ARTS 3
  forward model (deterministic, seed 12345) into `observation/generated/`,
  so observations and retrieval use one and the same forward model.  The
  original ARTS 2 measurements in `observation/` are kept for reference.
* **Measurement covariance.** The scripts and notebooks put NeDT**2
  (variance) on the diagonal of `S_y`.  The legacy scripts put the NeDT
  (standard deviation) there — a bug; the regenerated noise has standard
  deviation NeDT, so NeDT**2 is the statistically consistent choice.
* **H2O Jacobian.** ARTS 3's predefined-model analytical VMR derivative is
  inconsistent with its own forward model at the 183 GHz wing channels
  (20–40% level-dependent deviations, step-size independent).  The
  water-vapor retrieval therefore builds its Jacobian by central finite
  differences of the forward model itself (accurate, but ~15x slower per
  iteration than the analytic temperature Jacobian).
* **OEM solver.** ARTS 2's built-in `ws.OEM(method="lm")` does not exist in
  ARTS 3; the module contains an equivalent explicit Levenberg–Marquardt
  solver with the same controls (`max_iter=50`, convergence on `max|dx| <
  0.01` state units).  A stationary point is detected even when the cost can
  no longer strictly decrease (fixed vs. the naive implementation, which can
  stall at machine precision).
* **Data access.** The legacy files are ARTS 2 `GriddedField4` XML, which
  pyarts3 cannot read; the module provides small ElementTree-based loaders
  (same approach as Exercise 5) that return plain NumPy dictionaries
  (`dropsonde["T"]`, `dropsonde["z"]`, `dropsonde["abs_species-H2O"]`,
  `dropsonde["p"]`).  Generated files are plain ARTS 3 Matrix/Vector XML and
  are read by the same loaders.
* **Notebooks** use `%matplotlib inline` (the `ipywidgets` backend used by
  ARTS 2 is not installed in the `arts3Lectures` environment).  The legacy typo
  `y_obs_22GHz.xml.xml` in the task-cell example is fixed, and the sensor
  description comments now state the correct units (Hz).
* **Reusable model.** `temperature_retrieval` and `watervapor_retrieval`
  accept an additional keyword `model=` with a pre-built `ForwardModel`, so
  the segment loops do not rebuild the ARTS 3 workspace (~1.5 s) per
  profile.  The legacy call pattern without `model` still works.

## Validation

* ARTS 3 forward model vs. ARTS 2.6 (pyarts still available in `arts3Lectures`) for
  the dropsonde profile, V band: max |ΔBT| = 1.83 K (surface-sensitive
  channels only; the four opaque channels agree within 0.1 K).
* Temperature Jacobian (analytic) vs. central finite differences: max
  relative difference 3.8e-4 at the most sensitive levels.
* H2O finite-difference Jacobian: step-independent to machine precision
  between relative steps 1e-2 … 1e-4 (this is why it is used instead of the
  analytic ARTS 3 derivative).
* OEM retrievals on self-consistent synthetic profiles converge in 6–8
  iterations; averaging-kernel row sums stay in [0.59, 1.07]; retrieval
  errors stay within ~2.5× the reported posterior uncertainty except in
  layers where the 183 GHz channels carry no information (there the error
  equals the a priori error, as expected).
* Full segments: temperature 906/906 retrievals without a single convergence
  failure (≈0.3 s/profile); the water-vapor segment runs at ≈25 s/profile
  (use `--limit`).
* Both student notebooks were executed headlessly (empty task cells run
  cleanly), and a filled-in variant of every task ran without errors.
