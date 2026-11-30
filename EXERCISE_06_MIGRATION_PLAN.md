# Plan: migrate Exercise 6 to ARTS 3

## Goal and scope

Port the complete non-linear inversion exercise from
`../arts2.6-lectures/exercises/06-non_lin_inversion/` into
`06-non_lin_inversion/` in this repository. Preserve the two student
notebooks, both worked retrieval scripts, five HAMP-like channel bands,
supporting image and data, and the full flight-segment workflow. Use the
repository's `arts3Lectures` environment and pyarts3. Regenerate observations for all
five bands with the ARTS 3 forward model, starting from the supplied legacy
atmospheric profiles. Use NeDT squared for measurement covariance.

The original raw scene is unavailable. Keep its legacy preparation script as a
clearly labeled reference, document its external data requirement, and do not
make raw-scene regeneration a prerequisite. Do not silently substitute legacy
observations for the regenerated observations.

Current status: legacy inputs are already staged in the target directory
(`Halo.jpg`, `atmosphere/`, `observation/`, `prepare_airborne_data.py`, and a
staging README). The copied `y_obs_*.xml` files remain ARTS 2.6 simulations
and must be superseded, in clearly separate files, by ARTS 3 regenerations.

## Todos

1. **Inventory and data migration**
   - Inputs are already staged; verify rather than re-copy. Inspect all source
     data layouts and notebook/script dependencies. Confirm the HALO image,
     atmospheric profiles, auxiliary data, dropsondes, latitude, and all five
     sensor descriptions are complete and consistent; validate every field's
     units, ordering, dimensions, and profile/channel alignment (906 profiles
     ↔ 906 latitude entries ↔ per-band observation rows).
   - Decide from actual pyarts3 XML support whether to convert legacy
     `GriddedField4`/array data or use an explicit, validated reader, following
     the Exercise 5 approach where appropriate (explicit `ElementTree` reader
     for legacy grids, `pa.xml` for ARTS 3 outputs). Preserve all needed data,
     not just the two retrieval bands. Keep input and generated observations
     distinguishable (e.g. an `observation/generated/` set or `_arts3` suffix)
     and make paths independent of the working directory.
2. **Forward model and instrument**
   - Port the relevant functions in `nonlin_oem.py` to a pyarts3 module.
      Preserve 15 km nadir geometry, clear-sky atmosphere, 300 K surface,
      0.4 surface reflectivity, Planck brightness temperature, channel order,
      passbands/sidebands, and the full spectral response for all five bands.
    - Installed pyarts3 is 3.0.0dev10: it has no ARTS 2-style
      `sensor_description_amsu`/`sensor_responseGenericAMSU` or sensor agenda,
      and no `abs_matchEquation`. Build on the measurement stack instead:
      `measurement_sensorAddRawSensor`/`SensorMetaInfo`/`SensorObsel` (with
      passband and sideband channel definitions), `measurement_vecFromSensor`,
      `ray_path_observersFromSensor`, `ray_pathGeometricDownlooking`,
      `single_rad_surface_agendaSet`/`spectral_rad_surface_agenda` for the
      fixed-reflectivity specular surface, `spectral_radApplyUnit` with
      `SpectralRadianceUnitType` for Planck BT, and
      `jac_targetsToggleLogarithmic*` for the log10 state vector. Verify these
      against the local ARTS 3 examples and installed version before porting;
      fall back to explicit frequency-grid integration with precomputed
      response weights only if the sensor stack cannot model sidebands.
      Ensure surface reflection and response integration are actually modeled,
      not replaced by a blackbody or channel-center samples. Preserve the
      direct frequency-grid path exposed to students.
    - Determine whether the legacy PWR2022/PWR2021 absorption choices are
      supported; if not, use supported catalog/continuum physics, quantify
      representative differences against ARTS 2.6, and document the choice.
3. **Nonlinear retrieval and diagnostics**
    - Port temperature and log10(H2O VMR) nonlinear OEM with the a priori,
      background atmosphere, covariance helpers, iterative forward model and
      Jacobian, and legacy return shapes/options used by notebooks and
      scripts. Preserve the intent of the legacy LM convergence controls
      (max 50 iterations, stop on ‖dx‖ < 0.01); prefer a supported ARTS 3
      implementation if one is available (`ws.measurement_inversion_agenda`
      exists in the installed build and should be investigated first),
      otherwise an equivalent explicit numpy LM solver; expose nonconvergence
      and invalid inputs.
    - Ensure the log10 chain rule, posterior/observation and smoothing
      uncertainties, averaging kernels and gain matrix are consistent with
      the state vector and sensor channel ordering. Form measurement covariance
      using NeDT². Note explicitly that this corrects a legacy inconsistency:
      the legacy scripts set `S_y = Sparse(diag(NeDT))` (variance diagonal =
      NeDT, not NeDT²) while noise was drawn with std NeDT; document the
      change in the README. Check the legacy height-varying a priori
      covariance for symmetry and positive definiteness; use a valid covariance
      if necessary and explain any numerical or scientific deviation.
4. **Regenerate observations and port learning materials**
    - Port the deterministic observation generator: use supplied true profiles
      and latitude, simulate all five bands using the same forward/sensor
      model as retrieval, and add independent seeded Gaussian noise with the
      documented band-specific NeDT (legacy seed 12345). Store generated files
      separately from legacy source data, without notebooks overwriting them.
    - Migrate both notebooks, retaining exercises, prompts, teaching flow, and
      editable student work while updating imports, data loading, signatures,
      units and the broken `.xml.xml` filenames (both notebooks, line 99).
      Both notebooks begin with `%matplotlib widget`, but `ipywidgets` is not
      installed in `arts3Lectures`: switch to `%matplotlib inline` or document the extra
      dependency. Port the two worked scripts including single-profile
      diagnostics (50 GHz T retrieval, idx 328; 183 GHz WV retrieval) and
      segment plots; retain all five bands for students' channel selection.
    - Upgrade the existing staging README into the full exercise README:
      setup, input provenance, regeneration, run order, computational cost,
      scientific differences (including the NeDT² change and absorption
      catalog differences), and the raw-scene limitation. Include the legacy
      preparation script as reference only, with its external path clearly
      identified (`/scratch2/u237/user_data/mbrath/EarthCARE_Scenes/39320_test_data/`).
5. **Validate**
    - In `arts3Lectures`, syntax-check migrated Python files, confirm data round trips and
      dimension/order/units consistency, and test that regeneration is
      repeatable with the fixed seed. Validate finite spectra and Jacobians,
      sensor response normalization and sidebands on all bands, and surface
      reflectivity; compare representative forward spectra against the legacy
      model while explaining differences.
    - Check temperature and log10 water-vapor Jacobians against finite
      differences; test covariance symmetry/positive definiteness, NeDT²,
      invalid inputs and convergence handling. For each retrieval, verify
      finite profile, error, fit, averaging-kernel and gain shapes; test a
      single observation and multiple segment profiles, and verify objective
      improvement and residuals using the internally consistent observations.
    - Execute both notebooks in `arts3Lectures` with the student blanks retained, exercise
      completed retrievals through the worked scripts, and verify all figures
      are finite/nonempty. Run the full segment workflow and all five-band
      generator when feasible; if computational resources prevent a full run,
      report exactly what was and was not verified rather than claiming full
      validation.

## Considerations

- The original source includes 906 true atmospheric profiles: generation is
  906 × 5 band simulations, and each worked script runs 906 sequential LM
  retrievals. Provide a subset/limit parameter in the ported scripts so
  bounded validation is routine without removing the full-segment
  functionality.
- Legacy observation and ARTS 3 simulations can differ due to spectroscopy and
  sensor implementation; avoid mixing them in a retrieval and report
  scientific deviations with comparison data.
- The legacy notebooks are student exercises, not completed solutions. The
  worked Python scripts are the accompanying solution/reference workflows.
- The former `mamba run -n srs` prefix-resolution issue no longer applies:
  `mamba run -n arts3Lectures` resolves to
  `$HOME/miniforge3/envs/arts3Lectures` (use
  `$HOME/miniforge3/envs/arts3Lectures/bin/python` as fallback).
