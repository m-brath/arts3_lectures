#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Temperature Retrieval Analysis Script (ARTS 3 / pyarts3 port)

This script performs temperature profile retrievals from radiometric observations
in the 50 GHz range using the Optimal Estimation Method (OEM).

The script:
1. Loads atmospheric data (true profiles, a priori data from dropsondes)
2. Loads observation data (sensor channels, measurements, location)
3. Performs single profile retrieval with diagnostics
4. Performs retrieval for a complete observation segment
5. Creates visualization plots of the results

Key Features:
- Single profile retrieval with averaging kernels and gain matrix analysis
- Multiple profile retrieval along a latitude segment
- Comparison between retrieved, true and a priori profiles
- Uncertainty estimation and visualization
- Observation fitting analysis and residuals

Differences to the legacy ARTS 2.6 script:
- The forward model is the pyarts3 workspace from ``nonlin_oem_pyarts3``.
- The measurements are the ARTS 3 simulation from
  ``simulate_airborne_measurement_pyarts3.py`` (in ``observation/generated/``)
  so that retrieval and observation are consistent.
- ``S_y`` carries NeDT**2 on the diagonal.  The legacy script put the NeDT
  itself there while the noise was drawn with a standard deviation of NeDT;
  here the variance is used, which is the statistically consistent choice.
- A ``--limit`` option runs the segment retrieval only for the first N
  profiles (useful for a quick test); the full segment has 906 profiles.

Required Data Files:
- atmosphere/atmospheres_true.xml: True atmospheric profiles
- observation/dropsonde_T.xml: A priori and background data
- observation/generated/SensorCharacteristics_50GHz.xml: Sensor description
  (the whole ``generated/`` set is the ARTS 3 simulation of the segment)

Ported from a script created in the ARTS 2.6 lectures
@author: Manfred Brath
"""

import argparse
import os
import time

import numpy as np
import matplotlib.pyplot as plt

import nonlin_oem_pyarts3 as nlo


# =============================================================================
# %% read data
# =============================================================================


parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
parser.add_argument(
    "--limit",
    type=int,
    default=0,
    help="retrieve only the first N profiles of the segment (0 = all)",
)
# parse_known_args() instead of parse_args(): in VS Code interactive mode the
# ipykernel connection file appears in sys.argv as an unrecognised --f=...json
# argument, which would make parse_args() abort with SystemExit(2).
args, _ = parser.parse_known_args()

# all data and plot paths are anchored at nlo.HERE (the script's directory)
# so the script can be run from any working directory
os.makedirs(nlo.HERE / "plots", exist_ok=True)

# surface temperature
surface_temperature = 300  # K

# surface reflectivity
surface_reflectivity = 0.4

# sensor position and line of sight
sensor_pos = 15e3
sensor_los = 180.0

# load true data
atms = nlo.load_atmospheres(nlo.HERE / "atmosphere/atmospheres_true.xml")

# load dropsonde data this will serve as a priori and background data
dropsonde = nlo.load_dropsonde(nlo.HERE / "observation/dropsonde_T.xml")

# load frequency data for 50 GHz channels
sensor_characteristics = nlo.load_matrix(
    nlo.HERE / "observation/generated/SensorCharacteristics_50GHz.xml"
)

# load measurement vector (ARTS 3 simulation, see simulate_airborne_measurement_pyarts3.py)
y_obs = nlo.load_matrix(nlo.HERE / "observation/generated/y_obs_50GHz.xml")

lat = nlo.load_vector(nlo.HERE / "observation/generated/lat.xml")

NeDT = 0.2  # K


# %% do the retrieval for one observation

# select observation idx
idx = 328
y = y_obs[idx, :]

# create and add a priori covariance matrix
delta_x = 6
correlation_length = nlo.set_correlation_length(
    dropsonde["z"], len_sfc=500, len_toa=2e3
)
S_a = nlo.create_apriori_covariance_matrix(
    dropsonde["T"],
    dropsonde["z"],
    delta_x,
    correlation_length,
)

# Define S_y, the measurement covariance:  variance = NeDT**2 on the diagonal
S_y = np.diag(np.ones(sensor_characteristics.shape[0]) * NeDT**2)

# one forward model for the band, reused for all retrievals below
model = nlo.ForwardModel(
    sensor_description=sensor_characteristics,
    surface_reflectivity=surface_reflectivity,
    surface_temperature=surface_temperature,
    sensor_altitude=sensor_pos,
    sensor_los=sensor_los,
)

# Temperature retrieval for selected observation
T_ret, DeltaT, y_fit, A, G = nlo.temperature_retrieval(
    y,
    [],
    sensor_pos,
    sensor_los,
    dropsonde,
    surface_temperature,
    surface_reflectivity,
    S_y,
    S_a,
    Diagnostics=True,
    Verbosity=True,
    sensor_description=sensor_characteristics,
    model=model,
)


# %% plot results for the single observation

T_apr = dropsonde["T"]
T_true = atms[idx]["T"]
z_true = atms[idx]["z"]
z_ret = dropsonde["z"]
DeltaT_apriori = np.sqrt(np.diag(S_a))

# Frequencies of the channels
f_grid = sensor_characteristics[:, 0] + sensor_characteristics[:, 1] + sensor_characteristics[:, 2]

fig, ax = plt.subplots(1, 3, figsize=(14.14, 10))

# plot difference to true temperature
ax[0].plot(T_ret - T_true, z_ret, "s-", color="r", label="ret")
ax[0].fill_betweenx(
    z_ret, T_ret - T_true - DeltaT, T_ret - T_true + DeltaT, alpha=0.3, color="r"
)
ax[0].plot(T_apr - T_true, z_ret, "o-", color="g", label="apriori")
ax[0].fill_betweenx(
    z_ret,
    T_apr - T_true - DeltaT_apriori,
    T_apr - T_true + DeltaT_apriori,
    alpha=0.3,
    color="g",
)
ax[0].set_title("Difference to T$_{true}$")
ax[0].set_xlabel("Temperature [K]")
ax[0].set_ylabel("Altitude [m]")
ax[0].legend()

# Plot temperature profile
ax[1].plot(T_true, z_true, "x-", label="truth")
ax[1].plot(T_apr, z_ret, "x-", label="a priori")
ax[1].plot(T_ret, z_ret, "x-", label="retrieved")
ax[1].set_xlabel("Temperature [K]")
ax[1].set_ylabel("Altitude [m]")
ax[1].set_title("Temperature Profiles")
ax[1].legend()

ax[2].plot(f_grid / 1e9, y, "x-", label="obs")
ax[2].plot(f_grid / 1e9, y_fit, "s-", label="fit")
ax[2].set_xlabel("Frequency [GHz]")
ax[2].set_ylabel("Brightness temperature [K]")
ax[2].legend()
fig.tight_layout()
fig.savefig(nlo.HERE / "plots/temperature_single_profile.pdf")


# new figure
fig2, ax2 = plt.subplots(1, 2, figsize=(14.14, 10))

# plot averaging kernels
colormap = plt.cm.YlOrRd
colors = [colormap(i) for i in np.linspace(0, 1, np.size(A, 1))]
for i in range(np.size(A, 1)):
    ax2[0].plot(
        A[:, i],
        z_ret,
        color=colors[i],
    )
A_sum = np.sum(A, axis=1)
ax2[0].plot(A_sum / 5, z_ret, color="k", label=r"$\Sigma A_{i}$/5")
ax2[0].legend()
ax2[0].set_xlabel("Averaging kernel")
ax2[0].set_ylabel("Altitude [m]")
ax2[0].set_title("Averaging Kernels")


# plot gain matrix
for i in range(np.size(G, 1)):
    ax2[1].plot(G[:, i], z_ret, label=f"{f_grid[i] / 1e9:.2f}GHz")
ax2[1].set_title("Gain Matrix")
ax2[1].legend()
ax2[1].set_xlabel("Contributions / KK$^{-1}$")
ax2[1].set_ylabel("Altitude [m]")
fig2.tight_layout()
fig2.savefig(nlo.HERE / "plots/temperature_single_profile_diagnostics.pdf")


# %% now do the retrieval for the whole segment

n_obs = y_obs.shape[0] if args.limit <= 0 else min(args.limit, y_obs.shape[0])

# allocate
DeltaT_all = np.zeros((n_obs, dropsonde["z"].size))
T_all = np.zeros((n_obs, dropsonde["z"].size))
y_fit_all = np.zeros((n_obs, len(f_grid)))
A_summed_all = np.zeros((n_obs, dropsonde["z"].size))
G_summed_all = np.zeros((n_obs, dropsonde["z"].size))


# loop over the observations
t0 = time.time()
for i in range(n_obs):

    print(f"...retrieving profile {i} of {n_obs}")

    y = y_obs[i, :]
    T_ret, DeltaT, y_fit, A, G = nlo.temperature_retrieval(
        y,
        [],
        sensor_pos,
        sensor_los,
        dropsonde,
        surface_temperature,
        surface_reflectivity,
        S_y,
        S_a,
        Diagnostics=True,
        sensor_description=sensor_characteristics,
        model=model,
    )

    DeltaT_all[i, :] = DeltaT
    T_all[i, :] = T_ret
    y_fit_all[i, :] = y_fit
    A_summed_all[i, :] = np.sum(A, axis=1)
    G_summed_all[i, :] = np.sum(G, axis=1)

print(f"segment retrieval of {n_obs} profiles finished in {time.time() - t0:.1f} s")


# %% plot the whole segment

fig, ax = plt.subplots(2, 3, figsize=(14.14, 10))

# plot difference to a priori
cmap = "YlOrRd"
data = T_all - T_apr  # T_all.mean(0)
data_max = np.max(np.abs(data))
pcm = ax[0, 0].pcolormesh(
    lat[:n_obs], z_ret / 1e3, data.T, cmap="RdBu_r", clim=[-data_max, data_max], rasterized=True
)
fig.colorbar(pcm, ax=ax[0, 0], label=r"$\Delta T$ [K]")
ax[0, 0].set_xlabel("Latitude [deg]")
ax[0, 0].set_ylabel("Altitude [km]")
ax[0, 0].set_title("Difference to a priori")

data = DeltaT_all
pcm = ax[0, 1].pcolormesh(
    lat[:n_obs],
    z_ret / 1e3,
    data.T,
    cmap=cmap,
    clim=[np.min(data), np.max(data)],
    rasterized=True,
)

# plot retrieved terperature uncertainty
fig.colorbar(pcm, ax=ax[0, 1], label=r"$\Delta T$ [K]")
ax[0, 1].set_xlabel("Latitude [deg]")
ax[0, 1].set_ylabel("Altitude [km]")
ax[0, 1].set_title("Retrieved Temperature uncertainty")

# plot observed and fitted brightness temperatures
for i in range(y_obs.shape[1]):
    ax[1, 0].plot(lat[:n_obs], y_obs[:n_obs, i], label=f"{f_grid[i] / 1e9:.2f}$\\,$GHz, obs")
ax[1, 0].set_prop_cycle(None)
for i in range(y_fit_all.shape[1]):
    ax[1, 0].plot(
        lat[:n_obs], y_fit_all[:, i], "--"
    )
ax[1, 0].set_prop_cycle(None)
ax[1, 0].set_xlabel("Latitude [deg]")
ax[1, 0].set_ylabel("Brightness temperature [K]")
ax[1, 0].legend()

# plot residuals
ax[1, 1].plot(lat[:n_obs], y_obs[:n_obs] - y_fit_all, "-", label="residual")
ax[1, 1].set_xlabel("Latitude [deg]")
ax[1, 1].set_ylabel("Brightness temperature [K]")
ax[1, 1].set_title("Residuals")

# plot retrieved temperature
pcm = ax[0, 2].pcolormesh(
    lat[:n_obs],
    z_ret / 1e3,
    T_all.T,
    cmap=cmap,
    rasterized=True,
    clim=[np.min(T_all), np.max(T_all)],
)
fig.colorbar(pcm, ax=ax[0, 2], label="T$_{ret}$ [K]")
ax[0, 2].set_xlabel("Latitude [deg]")
ax[0, 2].set_ylabel("Altitude [km]")
ax[0, 2].set_title("Retrieved Temperature T$_{ret}$ [K]")

# plot true temperature
pcm = ax[1, 2].pcolormesh(
    lat[:n_obs],
    z_true / 1e3,
    np.array([atms[i]["T"] for i in range(n_obs)]).T,
    cmap=cmap,
    rasterized=True,
    clim=[np.min(T_all), np.max(T_all)],
)
fig.colorbar(pcm, ax=ax[1, 2], label="T$_{true}$ [K]")
ax[1, 2].set_xlabel("Latitude [deg]")
ax[1, 2].set_ylabel("Altitude [km]")
ax[1, 2].set_title("True Temperature T$_{true}$ [K]")

fig.tight_layout()
fig.savefig(nlo.HERE / "plots/temperature_segment.pdf")

plt.show()
