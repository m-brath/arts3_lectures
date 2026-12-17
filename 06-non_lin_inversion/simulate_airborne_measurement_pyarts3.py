#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulate airborne radiometric measurements from a HALO-like airplane.

ARTS 3 (pyarts3) port of the legacy ARTS 2.6 script
``simulate_airborne_measurement.py``.

This script simulates radiometric measurements of atmospheric radiation in five frequency bands:
- H2O (22 GHz)
- O2_low (50 GHz)
- Window (90 GHz)
- O2_high (118 GHz)
- H2O (183 GHz)

The simulation assumes:
- Aircraft altitude of 15 km
- Nadir-looking geometry (180 degree line of sight)
- Known constant surface reflectivity of 0.4
- Known constant surface temperature of 300K

The script:
1. Loads atmospheric data and auxiliary information
2. Simulates clean measurements for each frequency band
3. Adds random measurement noise based on specified NeDT
4. Saves results as XML files
5. Generates plots of simulated measurements vs latitude

Differences to the legacy script:
- The forward model is the pyarts3 workspace of :mod:`nonlin_oem_pyarts3`
  (same physics models; see the module docstring for the surface-reflectance
  treatment).
- One :class:`~nonlin_oem_pyarts3.ForwardModel` is built per band and reused
  for all profiles, which is substantially faster than the legacy
  per-profile setup.
- The outputs go to ``observation/generated/`` so that the original ARTS 2
  observation files remain untouched for comparison.  In addition to the
  legacy outputs the noise-free brightness temperatures are saved as
  ``y_<suffix>.xml``.
- ``--limit`` simulates only the first N profiles (plus a shorter check
  plot), useful for quick tests; a full run simulates all 906 profiles.

Files:
    Input:
        - atmosphere/atmospheres_true.xml: Atmospheric profiles
        - atmosphere/aux1d_true.xml: Auxiliary data including latitudes

    Output:
        - observation/generated/y_obs_*.xml: Simulated noisy measurements
        - observation/generated/y_*.xml: Simulated noise-free measurements
        - observation/generated/SensorCharacteristics_*.xml: Sensor description
        - observation/generated/lat.xml: Latitude points
        - check_plots/airborne_measurement.pdf: Visualization of results

Dependencies:
    - numpy: For numerical operations
    - matplotlib: For plotting
    - pyarts3: For XML handling and the radiative transfer calculations
    - nonlin_oem_pyarts3: Custom module for radiative transfer calculations

Ported from code created on Sat Jan 4 00:42:52 2025
@author: Manfred Brath
"""

import argparse
import time

import numpy as np
import matplotlib.pyplot as plt
import pyarts3 as pa

import nonlin_oem_pyarts3 as nlo


# =============================================================================
# %% paths and constants
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="simulate only the first N profiles (0 = all)",
    )
    parser.add_argument(
        "--bands",
        nargs="*",
        default=["K", "V", "W", "F", "G"],
        help="subset of the bands K V W F G to simulate",
    )
    # parse_known_args() instead of parse_args(): in VS Code interactive mode
    # the ipykernel connection file appears in sys.argv as an unrecognised
    # --f=...json argument, which would make parse_args() abort with SystemExit(2).
    args, _ = parser.parse_known_args()

    suffix_of = {"K": "22GHz", "V": "50GHz", "W": "90GHz", "F": "118GHz", "G": "183GHz"}
    for band in args.bands:
        if band not in suffix_of:
            parser.error(f"band {band!r} not in {sorted(suffix_of)}")

    obs_dir = nlo.HERE / "observation" / "generated"
    plot_dir = nlo.HERE / "check_plots"
    obs_dir.mkdir(exist_ok=True)
    plot_dir.mkdir(exist_ok=True)

    # atmospheric data
    atms = nlo.load_atmospheres(nlo.HERE / "atmosphere" / "atmospheres_true.xml")
    lat = nlo.load_latitudes(nlo.HERE / "atmosphere" / "aux1d_true.xml")
    if args.limit > 0:
        atms = atms[: args.limit]
        lat = lat[: args.limit]

    # surface reflectivity
    # It is assumed that the surface reflectivity is known and constant
    surface_reflectivity = 0.4

    # surface temperature
    # It is assumed that the surface temperature is known and constant
    surface_temperature = 300.0  # K

    # define sensor positions and line of sight
    # we assume a HALO like airplane with a sensor at 15 km altitude and a line of sight of 180 degrees
    sensor_altitude = 15000.0
    sensor_los = 180.0

    # set the random number generator
    rng = np.random.default_rng(12345)

    # =========================================================================
    # %% simulate the observation

    results = {}
    for band in args.bands:
        suffix = suffix_of[band]
        print(f"\n{band}\n", flush=True)

        # set the "channels" (frequencies) for the simulation
        (
            sensor_description_fine,
            NeDT,
            Accuracy,
            FWHM_Antenna,
        ) = nlo.Hamp_channels([band], rel_mandatory_grid_spacing=1.0 / 1.0)

        # one workspace per band, reused for every profile
        model = nlo.ForwardModel(
            sensor_description=sensor_description_fine,
            surface_reflectivity=surface_reflectivity,
            surface_temperature=surface_temperature,
            sensor_altitude=sensor_altitude,
            sensor_los=sensor_los,
        )

        t0 = time.time()
        y = np.zeros((len(atms), sensor_description_fine.shape[0]))
        for i, atm in enumerate(atms):
            if i % 100 == 0:
                print(f"Simulating measurement for atm {i}", flush=True)
            y[i, :], _ = model.simulate(atm)
        print(f"  {len(atms)} profiles in {time.time() - t0:.1f} s", flush=True)

        y_obs = y + rng.normal(0, NeDT, y.shape)

        results[("y_" + band)] = y
        results[("y_obs_" + band)] = y_obs
        results[("f_grid_" + band)] = (
            sensor_description_fine[:, 0] + sensor_description_fine[:, 1] + sensor_description_fine[:, 2]
        )
        results["NeDT_" + band] = NeDT
        results[(band + "_suffix")] = suffix
        results[("sensor_description_" + band)] = sensor_description_fine

        pa.xml.save(pa.arts.Matrix(y_obs), str(obs_dir / f"y_obs_{suffix}.xml"))
        pa.xml.save(pa.arts.Matrix(y), str(obs_dir / f"y_{suffix}.xml"))
        pa.xml.save(
            pa.arts.Matrix(sensor_description_fine),
            str(obs_dir / f"SensorCharacteristics_{suffix}.xml"),
        )

    pa.xml.save(pa.arts.Vector(lat), str(obs_dir / "lat.xml"))

    # %% plot results

    cmap = np.array(
        [
            [0, 0.44701, 0.74101, 1],
            [0.85001, 0.32501, 0.09801, 1],
            [0.92901, 0.69401, 0.12501, 1],
            [0.49401, 0.18401, 0.55601, 1],
            [0.46601, 0.67401, 0.18801, 1],
            [0.30101, 0.74501, 0.93301, 1],
            [0.63501, 0.07801, 0.18401, 1],
        ]
    )

    fig, ax = plt.subplots(len(args.bands), 1, figsize=(16, 16), sharey=False)
    ax = np.atleast_1d(ax)

    for i, band in enumerate(args.bands):

        ax[i].set_prop_cycle(color=cmap)
        sen_desc = results[f"sensor_description_{band}"]

        for j in range(sen_desc.shape[0]):
            if sen_desc[j, 1] + sen_desc[j, 2] > 0:
                label = f"{sen_desc[j, 0] / 1e9:0.2f}" + r" $\pm$ " + f"{(sen_desc[j, 1] + sen_desc[j, 2]) / 1e9:0.2f} GHz"
            else:
                label = f"{sen_desc[j, 0] / 1e9:0.2f}"

            ax[i].plot(lat, results[(f"y_{band}")][:, j], label=label)

        ax[i].set_prop_cycle(color=cmap)
        for j in range(sen_desc.shape[0]):
            if sen_desc[j, 1] + sen_desc[j, 2] > 0:
                label = f"{sen_desc[j, 0] / 1e9:0.2f}" + r" $\pm$ " + f"{(sen_desc[j, 1] + sen_desc[j, 2]) / 1e9:0.2f} GHz"
            else:
                label = f"{sen_desc[j, 0] / 1e9:0.2f}"
            ax[i].plot(
                lat, results[(f"y_obs_{band}")][:, j], "--", label=f"{label} (obs)"
            )

        ax[i].set_title(band)
        ax[i].legend()
        ax[i].set_xlabel("Latitude")
        ax[i].set_ylabel("Brightness temperature [K]")
        ax[i].grid()

    fig.tight_layout()
    fig.savefig(plot_dir / "airborne_measurement.pdf")


if __name__ == "__main__":
    main()
