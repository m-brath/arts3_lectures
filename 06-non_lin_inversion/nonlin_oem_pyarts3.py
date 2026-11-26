"""Non-linear OEM retrievals for Exercise 6 (pyarts3 port).

Ported from the ARTS 2.6 module ``nonlin_oem.py`` of the legacy exercise
``../arts2.6-lectures/exercises/06-non_lin_inversion/``.

Main differences to the legacy version
---------------------------------------
* The forward model uses pyarts3 with the ARTS 3 *predefined* absorption
  species ``H2O-PWR2022``, ``O2-PWR2022`` and ``N2-SelfContPWR2021``.  These
  are the same physics models the ARTS 2.6 exercise used (identical
  absorption coefficients verified at 1e-9 relative precision), so legacy and
  ARTS 3 spectra are directly comparable.
* The sensor response is modelled explicitly: every channel is a box passband
  plus two symmetric box sidebands (offset1; offset2 is unused by HAMP), each
  normalised to one third of the channel integral.  ``sensor_f_grid`` builds a
  frequency grid resolving all box windows and
  ``channel_response_weights`` integrates the Planck brightness temperature
  spectrum over the exact box overlaps with piecewise-linear interpolation.
  The ARTS 2 workspace method ``sensor_responseGenericAMSU`` does not exist in
  ARTS 3; this explicit construction replaces it and is fully transparent to
  students.
* The surface is a fixed scalar reflectance
  (``surf_field["flat scalar reflectance"]``) treated with ARTS 3's
  flat-scalar surface-reflectance agenda instead of ARTS 2's specular
  reflection.  Opaque channels agree with the legacy model to ~0.1 K;
  semi-transparent channels that see the surface differ by up to ~2 K
  (documented in the exercise README).
* The Levenberg-Marquardt OEM solved with ARTS 2's ``ws.OEM`` is replaced by
  an equivalent explicit NumPy solver in :func:`_oem_lm` (same cost function,
  max_iter and stop_dx controls).
* Measurement covariances use NeDT**2 (variance).  The legacy scripts put the
  NeDT itself on the diagonal of ``S_y`` while the simulated noise had a
  standard deviation of NeDT; the port uses the statistically consistent
  NeDT**2.
* The a priori covariance produced by :func:`create_apriori_covariance_matrix`
  is height-dependent and not exactly symmetric.  The retrieval functions
  symmetrise it before use (and project it to positive definiteness if
  required); the returned diagnostics use the symmetrised matrix.

Retrieval state vectors are the profile levels of the background atmosphere
(40 levels): temperature in K, or log10(H2O VMR) for the water-vapor
retrieval, with the legacy log10 chain rule applied to the Jacobian.
"""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pyarts3 as pa

HERE = Path(__file__).parent

# Planck constants for the brightness-temperature conversion
H = 6.62607015e-34  # J s
C = 299792458.0  # m / s
K_B = 1.380649e-23  # J / K

triple_point_water = 273.16  # Triple point temperature in K

ABSORPTION_SPECIES = ["H2O-PWR2022", "O2-PWR2022", "N2-SelfContPWR2021"]

O2_VMR_DEFAULT = 0.2095
N2_VMR_DEFAULT = 0.7808


# %% legacy XML data readers
#
# The student-facing data files are still ARTS 2.6 XML (GriddedField4 /
# Matrix / Vector).  pyarts3 cannot read ARTS 2 GriddedField4 files, so the
# readers below parse them explicitly into NumPy arrays (same approach as
# Exercise 5).  Generated ARTS 3 observations are plain Matrix/Vector files
# and are read with pyarts3's xml module.


def _parse_gf4(gf, idx=None):
    """Parse one ARTS 2.6 GriddedField4 element into a dict of 1d arrays.

    The first Vector grid (pressure in Pa) is returned under the key "p";
    every tensor data book is returned under its name from the book-name
    array (e.g. "T", "z", "abs_species-H2O").
    """
    names = [s.text.strip('"') for s in gf.find("Array").findall("String")]
    tensors = gf.findall("Tensor4")
    if len(tensors) != 1:
        raise ValueError("Expected exactly one data book tensor")
    tensor = tensors[0]
    npages = int(tensor.get("npages", "0"))
    nbooks = int(tensor.get("nbooks", "0"))
    values = np.fromstring(tensor.text or "", sep=" ")
    if nbooks != len(names) or values.size != nbooks * npages:
        raise ValueError(f"Unexpected GriddedField4 layout ({nbooks} books)")
    grids = [np.fromstring(v.text or "", sep=" ") for v in gf.findall("Vector")]
    if not grids or grids[0].size != npages:
        raise ValueError("GriddedField4 pressure grid does not match data")

    out = {name: data.copy() for name, data in zip(names, values.reshape(nbooks, npages))}
    out["p"] = grids[0]
    return out


def load_atmospheres(path=HERE / "atmosphere" / "atmospheres_true.xml"):
    """Load all legacy true atmospheric profiles as a list of dicts."""
    root = ET.parse(path).getroot()
    fields = root.find("GriddedField4")
    if fields is not None:
        return [_parse_gf4(fields)]
    arr = root.find("Array")
    if arr is None:
        raise ValueError(f"No GriddedField4 found in {path}")
    return [_parse_gf4(gf) for gf in arr.findall("GriddedField4")]


def load_atmosphere(path, idx=0):
    """Load one legacy GriddedField4 profile (handles single and array files)."""
    return load_atmospheres(path)[idx] if idx is not None else load_atmospheres(path)


def load_dropsonde(path=HERE / "observation" / "dropsonde_T.xml"):
    """Load a legacy dropsonde GriddedField4 file as a dict of 1d arrays."""
    return load_atmosphere(path)


def load_latitudes(path=HERE / "atmosphere" / "aux1d_true.xml"):
    """Read the flight latitudes from the legacy auxiliary GriddedField1 file."""
    root = ET.parse(path).getroot()
    arr = root.find("Array")
    fields = arr.findall("GriddedField1") if arr is not None else []
    if not fields:
        raise ValueError(f"No GriddedField1 found in {path}")

    lats = np.empty(len(fields))
    for i, gf in enumerate(fields):
        names = [s.text.strip('"') for s in gf.find("Array").findall("String")]
        data = gf.find("Vector")
        if data is None or data.get("name") != "Data":
            raise ValueError("GriddedField1 without Data vector")
        values = np.fromstring(data.text or "", sep=" ")
        lats[i] = values[names.index("latitude")]
    return lats


def load_matrix(path):
    """Read an ARTS Matrix XML file (ARTS 2.6 or ARTS 3 written) as ndarray."""
    root = ET.parse(path).getroot()
    m = root.find("Matrix")
    if m is None:
        raise ValueError(f"No Matrix found in {path}")
    shape = m.get("shape")  # ARTS 3 format: "nrows ncols"
    if shape is not None:
        dims = tuple(int(s) for s in shape.split())
    else:  # ARTS 2.6 format
        dims = (int(m.get("nrows")), int(m.get("ncols")))
    return np.fromstring(m.text or "", sep=" ").reshape(dims)


def load_vector(path):
    """Read an ARTS Vector XML file (ARTS 2.6 or ARTS 3 written) as 1d ndarray."""
    root = ET.parse(path).getroot()
    v = root.find("Vector")
    if v is None:
        raise ValueError(f"No Vector found in {path}")
    return np.fromstring(v.text or "", sep=" ")


# %% Planck brightness-temperature conversion


def _planck_bt(freq, intensity):
    a = 2.0 * H * freq**3 / C**2
    x = H * freq / K_B
    return x / np.log1p(a / intensity)


def _dbtdi(freq, intensity):
    a = 2.0 * H * freq**3 / C**2
    x = H * freq / K_B
    log_term = np.log1p(a / intensity)
    return (x * a / (intensity**2 * (1.0 + a / intensity))) / log_term**2


# %% explicit sensor response


def sensor_box_edges(sensor_description):
    """Return the list of (channel_row, lo, hi) box edges of a sensor description.

    Every channel consists of a passband [f - bw/2, f + bw/2] plus sidebands
    at f +/- offset1 (and f +/- offset2, unused by HAMP); all boxes have the
    channel bandwidth.  This mirrors the ARTS 2 sensor_description_amsu format
    of ``Hamp_channels`` (frequency, offset1, offset2, bandwidth, df), all in
    Hz.
    """
    boxes = []
    for row, (f, o1, o2, bw, _df) in enumerate(np.atleast_2d(sensor_description)):
        offsets = [0.0]
        if o1 > 0:
            offsets += [float(o1), -float(o1)]
        if o2 > 0:
            offsets += [float(o2), -float(o2)]
        for off in offsets:
            boxes.append((row, f + off - bw / 2, f + off + bw / 2))
    return boxes


def sensor_f_grid(sensor_description, pts_per_bandwidth=8):
    """Frequency grid resolving every box window of the sensor description.

    The grid contains the exact box edges and interior points with a spacing
    of at most bandwidth/pts_per_bandwidth; only frequencies inside the
    response windows are needed because the channel value is a weighted
    integral over the boxes only.
    """
    points = set()
    for _row, lo, hi in sensor_box_edges(sensor_description):
        bw = hi - lo
        n = max(2, int(np.ceil(bw / (bw / pts_per_bandwidth))))
        for x in np.linspace(lo, hi, n + 1):
            points.add(round(float(x), 3))
    return np.array(sorted(points))


def _box_weights(f_grid, lo, hi):
    """Weights for the box average (1/(hi-lo)) * integral of y over [lo, hi].

    The weights are exact for y that is linear between the points of
    ``f_grid``, so the boxcar response integration does not depend on the
    grid aligning with the box edges.
    """
    w = np.zeros_like(f_grid)
    a = np.maximum(lo, f_grid[:-1])
    b = np.minimum(hi, f_grid[1:])
    keep = b > a
    if not np.any(keep):
        return w
    fs = f_grid[:-1]
    s = f_grid[1:] - fs
    k = (b - a)[keep]
    fs_k = fs[keep]
    c_next = ((b[keep] ** 2 - a[keep] ** 2) / 2 - fs_k * k) / s[keep]
    c_curr = k - c_next
    idx = np.arange(len(f_grid) - 1)[keep]
    w[idx] += c_curr
    w[idx + 1] += c_next
    return w / (hi - lo)


def channel_response_weights(sensor_description, f_grid):
    """Weights matrix (n_channels, n_frequency) integrating BT over responses.

    Each channel weight normalises to one: passband plus sideband boxes each
    contribute one third of the channel response (coincident boxes for
    offset-free channels simply add up to one box average).
    """
    sensor_description = np.atleast_2d(sensor_description)
    W = np.zeros((sensor_description.shape[0], f_grid.size))
    n_boxes = np.zeros(sensor_description.shape[0])
    for row, lo, hi in sensor_box_edges(sensor_description):
        W[row] += _box_weights(f_grid, lo, hi)
        n_boxes[row] += 1
    W /= n_boxes[:, None]
    if not np.allclose(W.sum(axis=1), 1.0, atol=1e-9):
        raise RuntimeError("Sensor response weights do not normalise to one")
    return W


# %% ARTS 3 forward model


def _profile_points(profile):
    """Convert a profile dict into pyarts3 AtmPoints on its altitude grid."""
    z = np.asarray(profile["z"], dtype=float)
    T = np.asarray(profile["T"], dtype=float)
    p = np.asarray(profile["p"], dtype=float)
    h2o = np.asarray(profile["abs_species-H2O"], dtype=float)

    def _species_array(key, default):
        value = profile.get(key, None)
        if value is None:
            return np.full(z.size, default)
        value = np.asarray(value, dtype=float).ravel()
        if value.size == 1:
            return np.full(z.size, float(value[0]))
        if value.size != z.size:
            raise ValueError(f"species profile {key} has {value.size} levels, expected {z.size}")
        return value

    o2 = _species_array("abs_species-O2", O2_VMR_DEFAULT)
    n2 = _species_array("abs_species-N2", N2_VMR_DEFAULT)

    points = pa.arts.ArrayOfAtmPoint()
    for i in range(z.size):
        point = pa.arts.AtmPoint()
        point.pressure = float(p[i])
        point.temperature = float(T[i])
        point.wind = np.zeros(3)
        point["H2O"] = float(np.clip(h2o[i], 1e-10, 1.0))
        point["O2"] = float(o2[i])
        point["N2"] = float(n2[i])
        points.append(point)
    return points


class ForwardModel:
    """Reusable ARTS 3 forward model for one fixed band and geometry.

    Building the workspace (catalogue and response setup) is the expensive
    part; call :meth:`simulate` once per atmospheric profile.  The sensor is
    described by ``sensor_description`` (rows [f, offset1, offset2, bandwidth,
    df] in Hz) in which case output is at the sensor channels, or by an
    explicit ``f_grid`` in Hz in which case output is on that grid
    (``channel_weights`` is the identity there).

    Parameters mirror the legacy module: nadir-looking sensor at
    ``sensor_altitude`` over a surface with fixed scalar
    ``surface_reflectivity`` and temperature ``surface_temperature``.
    ``retrieval_quantity`` selects the Jacobian ("T", "H2O" or "" for none).

    Jacobians are derivatives of the channel brightness temperatures with
    respect to the absolute temperature [K] or absolute H2O VMR of every
    profile level.  For the temperature the analytic ARTS 3 derivative is
    used (agrees with finite differences to ~1e-3 relative).  For the H2O
    VMR the Jacobian is built by central finite differences of this very
    forward model (:meth:`jacobian_fd`), because the ARTS 3 predefined-model
    VMR derivative (``jac_targetsAddSpeciesVMR`` on predefined species) is
    inconsistent with the forward model itself — it deviates by 20–40 % at
    the 183 GHz wing channels, step-independently, while the finite
    differences are stable to machine precision between step sizes.
    """

    def __init__(
        self,
        f_grid=None,
        sensor_description=None,
        surface_reflectivity=0.4,
        surface_temperature=300.0,
        sensor_altitude=15e3,
        sensor_los=180.0,
        retrieval_quantity="",
    ):
        if (f_grid is None) == (sensor_description is None):
            raise ValueError("provide exactly one of f_grid or sensor_description")

        self.sensor_altitude = float(sensor_altitude)
        self.surface_reflectivity = float(surface_reflectivity)
        self.surface_temperature = float(surface_temperature)
        if float(sensor_los) != 180.0:
            raise ValueError("the ARTS 3 port supports the nadir geometry (sensor_los=180)")
        self.retrieval_quantity = retrieval_quantity
        if retrieval_quantity not in ("", "T", "H2O"):
            raise ValueError("retrieval_quantity must be '', 'T' or 'H2O'")

        if sensor_description is not None and np.size(sensor_description) > 0:
            self.sensor_description = np.atleast_2d(sensor_description)
            self.f_grid = sensor_f_grid(self.sensor_description)
            self.channel_weights = channel_response_weights(
                self.sensor_description, self.f_grid
            )
        else:
            self.sensor_description = None
            self.f_grid = np.asarray(f_grid, dtype=float)
            if self.f_grid.ndim != 1 or self.f_grid.size < 2 or not np.all(np.diff(self.f_grid) > 0):
                raise ValueError("f_grid must be a one-dimensional increasing grid")
            self.channel_weights = np.eye(self.f_grid.size)

        self._ws = pa.Workspace()
        pa.data.download()
        ws = self._ws
        ws.abs_speciesSet(species=ABSORPTION_SPECIES)
        ws.ReadCatalogData()
        ws.freq_grid = pa.arts.AscendingGrid(self.f_grid)
        ws.spectral_propmat_agendaAuto()
        ws.spectral_rad_space_agendaSet(option="UniformCosmicBackground")
        ws.surf_fieldPlanet(option="Earth")
        ws.surf_field["t"] = float(surface_temperature)
        ws.surf_field["flat scalar reflectance"] = float(surface_reflectivity)
        ws.spectral_surf_refl_agendaSet(option="FlatScalar")
        ws.spectral_rad_surface_agendaSet(option="SurfaceReflectance")
        ws.measurement_sensor = []
        self._n_levels = None

    def _set_profile(self, profile):
        z = np.asarray(profile["z"], dtype=float)
        ws = self._ws
        ws.atm_fieldFromProfile(
            atm_profile=_profile_points(profile), alt_grid=pa.arts.AscendingGrid(z)
        )
        if self._n_levels is not None and z.size != self._n_levels:
            raise ValueError("all profiles must have the same number of levels")
        if self.retrieval_quantity:
            ws.jac_targetsInit()
            if self.retrieval_quantity == "T":
                ws.jac_targetsAddTemperature()
            else:
                ws.jac_targetsAddSpeciesVMR(species="H2O")
            ws.jac_targetsFinalize()
        self._n_levels = z.size

    def _run(self):
        ws = self._ws
        ws.ray_pathGeometric(
            pos=[self.sensor_altitude, 0.0, 0.0],
            los=[180.0, 0.0],
            as_observer=1,
            max_stepsize=200.0,
        )
        ws.spectral_radClearskyEmission()
        freq = np.asarray(ws.freq_grid)
        intensity = np.asarray(ws.spectral_rad)[:, 0]
        if not np.all(np.isfinite(intensity)) or np.any(intensity <= 0):
            raise RuntimeError("forward model returned non-physical radiance")
        bt = _planck_bt(freq, intensity)

        jacobian = None
        if self.retrieval_quantity:
            sj = np.asarray(ws.spectral_rad_jac)  # (n_jac, n_freq, 4 Stokes)
            if sj.ndim != 3:
                raise RuntimeError(f"unexpected spectral_rad_jac shape {sj.shape}")
            jacobian = (sj[:, :, 0] * _dbtdi(freq, intensity)).T  # (n_freq, n_jac)
        return bt, jacobian

    def simulate(self, profile):
        """Brightness temperature on the channel grid and its Jacobian."""
        self._set_profile(profile)
        bt, jacobian = self._run()
        y = self.channel_weights @ bt
        if jacobian is not None:
            jacobian = self.channel_weights @ jacobian
        if not (np.all(np.isfinite(y)) and (jacobian is None or np.all(np.isfinite(jacobian)))):
            raise RuntimeError("forward model returned non-finite output")
        return y, jacobian

    def jacobian_fd(self, profile, quantity):
        """Central finite-difference Jacobian of y w.r.t. one profile quantity.

        ``quantity`` is "T" (absolute temperature [K], step 0.05 K) or "H2O"
        (absolute VMR, relative step 1e-3 with an absolute floor).  Returns
        an array (n_channels, n_levels) valid at ``profile``; also returns
        the unperturbed y.
        """
        if quantity not in ("T", "H2O"):
            raise ValueError('quantity must be "T" or "H2O"')

        keep_quantity = self.retrieval_quantity
        self.retrieval_quantity = ""
        base = {k: v for k, v in profile.items()}
        y0, _ = self.simulate(base)

        z = np.asarray(profile["z"], dtype=float)
        jac = np.zeros((y0.size, z.size))
        key = "T" if quantity == "T" else "abs_species-H2O"
        values = np.asarray(profile[key], dtype=float).copy()

        perturbed = dict(base)
        for i in range(z.size):
            if quantity == "T":
                step = 0.05
            else:
                step = max(abs(values[i]) * 1e-3, 5e-9)
            vals = values.copy()
            up = vals.copy(); up[i] = vals[i] + step
            dn = vals.copy(); dn[i] = np.maximum(vals[i] - step, 1e-12 if quantity == "H2O" else -np.inf)
            if dn[i] == vals[i]:  # floor hit: fall back to one-sided
                dn[i] = vals[i] - step
            perturbed[key] = up
            y_up, _ = self.simulate(perturbed)
            perturbed[key] = dn
            y_dn, _ = self.simulate(perturbed)
            jac[:, i] = (y_up - y_dn) / (up[i] - dn[i])
            if not np.all(np.isfinite(jac[:, i])):
                self.retrieval_quantity = keep_quantity
                raise RuntimeError(f"finite-difference Jacobian diverged at level {i}")
        self.retrieval_quantity = keep_quantity
        return y0, jac


def Forward_model(
    f_grid,
    atm_fields_compact,
    surface_reflectivity,
    surface_temperature,
    sensor_altitude,
    sensor_los,
    retrieval_quantity="",
    sensor_description=[],
    verbose=False,
):
    """Legacy-compatible single-profile forward model.

    Same call pattern as the ARTS 2.6 ``nonlin_oem.Forward_model`` but with
    the ARTS 3 stack; see :class:`ForwardModel` (prefer reusing a
    ``ForwardModel`` instance when calling the model repeatedly).
    """
    model = ForwardModel(
        f_grid=f_grid if np.size(f_grid) > 0 else None,
        sensor_description=sensor_description if np.size(sensor_description) > 0 else None,
        surface_reflectivity=surface_reflectivity,
        surface_temperature=surface_temperature,
        sensor_altitude=sensor_altitude,
        sensor_los=sensor_los,
        retrieval_quantity=retrieval_quantity,
    )
    return model.simulate(atm_fields_compact)


# %% OEM solver (replaces ARTS 2's ws.OEM(method="lm"))


def _as_matrix(S, n, name):
    """Accept scalar, 1d (diagonal) or 2d covariance input."""
    if np.isscalar(S):
        return np.eye(n) * float(S)
    S = np.asarray(getattr(S, "value", S), dtype=float)
    if S.ndim == 0:
        return np.eye(n) * float(S)
    if S.ndim == 1:
        return np.diag(S)
    if S.shape != (n, n):
        raise ValueError(f"{name} has shape {S.shape}, expected ({n}, {n})")
    return S


def _valid_covariance(S, name):
    """Symmetrise and, if necessary, project a covariance to positive definite."""
    S_sym = 0.5 * (S + S.T)
    eigvals, eigvecs = np.linalg.eigh(S_sym)
    floor = max(1e-12, 1e-9 * max(float(np.max(eigvals)), 1e-30))
    if np.min(eigvals) < floor:
        eigvals = np.clip(eigvals, floor, None)
        S_sym = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return 0.5 * (S_sym + S_sym.T)


def _oem_lm(y_forward, y_jacobian, x, xa, S_a_inv, S_y_inv, y, lam):
    """Solve one Levenberg-Marquardt-damped Gauss-Newton step for the OEM cost.

    Returns (dx, A, g, lam) with the step ``dx``, the normal matrix ``A``,
    the gradient ``g`` (needed for the final linear analysis) and the
    damping factor actually used.
    """
    n = x.size
    A = y_jacobian.T @ S_y_inv @ y_jacobian + S_a_inv
    g = y_jacobian.T @ S_y_inv @ (y - y_forward) - S_a_inv @ (x - xa)
    D = np.maximum(np.diag(A), 1e-30)
    for _ in range(40):
        try:
            dx = np.linalg.solve(A + lam * np.diag(D), g)
        except np.linalg.LinAlgError:
            lam *= 4
            continue
        if not np.all(np.isfinite(dx)):
            lam *= 4
            continue
        return dx, A, g, lam
    raise RuntimeError("Levenberg-Marquardt damping failed to produce a step")


def oem_retrieval(
    model,
    profile,
    y,
    S_y,
    S_a,
    quantity,
    max_iter=50,
    stop_dx=0.01,
    Diagnostics=False,
    Verbosity=False,
):
    """Non-linear OEM retrieval with the explicit Levenberg-Marquardt solver.

    Parameters
    ----------
    model : ForwardModel
        Forward model (without pre-set Jacobian targets; Jacobians are
        requested internally for ``quantity``).
    profile : dict
        Background atmosphere (as returned by the loaders); provides p, z, T
        and the non-retrieved species and, for the temperature retrieval, the
        a priori temperature.
    y : ndarray
        Measurement vector.
    S_y, S_a : ndarray
        Measurement and a priori covariances.  NeDT**2 must be on the
        diagonal of S_y; S_a is symmetrised before use.
    quantity : {"T", "H2O"}
        "H2O" retrieves log10(VMR).

    Returns dict with x, x_apr, y_fit, S_o, S_s, dx_o, dx_s and, if
    Diagnostics, A and G.
    """
    if quantity not in ("T", "H2O"):
        raise ValueError('quantity must be "T" or "H2O"')

    z = np.asarray(profile["z"], dtype=float)
    n = z.size
    y = np.asarray(y, dtype=float).ravel()
    S_y = _valid_covariance(_as_matrix(S_y, y.size, "S_y"), "S_y")
    S_a = _valid_covariance(_as_matrix(S_a, n, "S_a"), "S_a")
    S_y_inv = np.linalg.inv(S_y)
    S_a_inv = np.linalg.inv(S_a)

    base_profile = dict(profile)
    if quantity == "T":
        xa = np.asarray(profile["T"], dtype=float).copy()
        x = xa.copy()
    else:
        base_h2o = np.clip(np.asarray(profile["abs_species-H2O"], dtype=float), 1e-10, 1.0)
        xa = np.log10(base_h2o)
        x = xa.copy()

    if quantity == "H2O":
        # H2O Jacobians come from central finite differences of the forward
        # model (see the ForwardModel docstring for why the analytic ARTS 3
        # predefined-model derivative is not used).
        model.retrieval_quantity = ""
    else:
        model.retrieval_quantity = "T"

    def forward(x_state):
        prof = dict(base_profile)
        if quantity == "T":
            prof["T"] = np.clip(x_state, 100.0, 400.0)
            y_fit, K = model.simulate(prof)
        else:
            vmr = 10.0 ** np.clip(x_state, -12.0, 0.0)
            prof["abs_species-H2O"] = vmr
            y_fit, K = model.jacobian_fd(prof, "H2O")
            # chain rule d/dlog10(vmr) = vmr * ln(10) * d/dvmr
            K = K * (vmr * np.log(10.0))[None, :]
        return y_fit, K

    def cost(x_state, y_fit):
        r = y_fit - y
        d = x_state - xa
        return r @ S_y_inv @ r + d @ S_a_inv @ d

    lam = 1.0
    y_fit, K = forward(x)
    cost_now = cost(x, y_fit)
    n_iter = 0
    converged = False
    for n_iter in range(1, max_iter + 1):
        dx, A, _, lam = _oem_lm(y_fit, K, x, xa, S_a_inv, S_y_inv, y, lam)
        x_trial = x + dx
        y_trial, K_trial = forward(x_trial)
        cost_trial = cost(x_trial, y_trial)
        if Verbosity:
            print(f"iter {n_iter}: cost {cost_now:.4e} -> {cost_trial:.4e}, lam {lam:.1e}, |dx| {np.max(np.abs(dx)):.2e}")
        if cost_trial < cost_now:
            x, y_fit, K, cost_now = x_trial, y_trial, K_trial, cost_trial
            lam = max(lam / 3.0, 1e-12)
            if np.max(np.abs(dx)) < stop_dx:
                converged = True
                break
        else:
            # The step does not reduce the cost.  If it is also small this is
            # not a damping problem but a true stationary point of the cost
            # function (the linear step is below the rounding noise of the
            # cost), so treat it as converged rather than damping forever.
            if np.max(np.abs(dx)) < stop_dx and cost_trial <= cost_now + 1e-9 * max(abs(cost_now), 1.0):
                converged = True
                break
            lam *= 4.0
            if lam > 1e12:
                break

    if Verbosity:
        status = "converged" if converged else "NOT converged"
        print(f"{status} after {n_iter} iterations, cost {cost_now:.4e}")
    if not converged:
        print(f"OEM did not converge within {max_iter} iterations (cost {cost_now:.4e})")

    # linear analysis around the converged state
    A_lin = S_a_inv + K.T @ S_y_inv @ K
    S_o = np.linalg.inv(A_lin)
    G = S_o @ K.T @ S_y_inv
    A_avk = G @ K
    S_s = S_a - S_o

    dx_o = A_avk @ (x - xa)
    dx_s = (np.eye(n) - A_avk) @ (x - xa)

    result = {
        "x": x,
        "x_apr": xa,
        "y_fit": y_fit,
        "S_o": S_o,
        "S_s": S_s,
        "dx_o": dx_o,
        "dx_s": dx_s,
        "converged": converged,
        "iterations": n_iter,
    }
    if Diagnostics:
        result["A"] = A_avk
        result["G"] = G
    return result


# %% legacy-compatible retrieval interfaces


def _check_reused_model(model, surface_temperature, surface_reflectivity, sensor_altitude):
    """Warn-free consistency guard for ForwardModel instances passed to retrievals."""
    for name, model_value, value in (
        ("surface_temperature", model.surface_temperature, surface_temperature),
        ("surface_reflectivity", model.surface_reflectivity, surface_reflectivity),
        ("sensor_altitude", model.sensor_altitude, sensor_altitude),
    ):
        if value is not None and float(value) != model_value:
            raise ValueError(
                f"reused model {name}={model_value} conflicts with requested {value}; "
                "build the ForwardModel with the retrieval settings"
            )


def temperature_retrieval(
    y_obs,
    f_grid,
    sensor_altitude,
    sensor_los,
    background_atmosphere,
    surface_temperature,
    surface_reflectivity,
    S_y,
    S_a,
    sensor_description=[],
    Diagnostics=False,
    Verbosity=False,
    model=None,
    **kwargs,
):
    """Retrieves atmospheric temperature profile using the Optimal Estimation Method (OEM).

    Same call pattern and return values as the legacy
    ``nonlin_oem.temperature_retrieval``; state vector is temperature on the
    levels of ``background_atmosphere``.

    Pass a pre-built :class:`ForwardModel` for the matching band as ``model``
    to avoid rebuilding the ARTS 3 workspace on every call (recommended for
    loops over many profiles; a new model is built otherwise).
    """
    if model is None:
        model = ForwardModel(
            f_grid=f_grid if np.size(f_grid) > 0 else None,
            sensor_description=sensor_description if np.size(sensor_description) > 0 else None,
            surface_reflectivity=surface_reflectivity,
            surface_temperature=surface_temperature,
            sensor_altitude=sensor_altitude,
            sensor_los=sensor_los,
        )
    else:
        _check_reused_model(model, surface_temperature, surface_reflectivity, sensor_altitude)
    result = oem_retrieval(
        model, background_atmosphere, y_obs, S_y, S_a, "T",
        Diagnostics=Diagnostics, Verbosity=Verbosity, **kwargs,
    )

    T_ret = result["x"]
    DeltaT = np.sqrt(result["dx_o"] ** 2 + result["dx_s"] ** 2)
    y_fit = result["y_fit"]

    if Diagnostics:
        A = result["A"]
        G = result["G"]
        return T_ret, DeltaT, y_fit, A, G

    return T_ret, DeltaT, y_fit


def watervapor_retrieval(
    y_obs,
    f_grid,
    sensor_altitude,
    sensor_los,
    background_atmosphere,
    surface_temperature,
    surface_reflectivity,
    S_y,
    S_a,
    sensor_description=[],
    Diagnostics=False,
    Verbosity=False,
    model=None,
    **kwargs,
):
    """Retrieves log10(H2O VMR) profiles using the Optimal Estimation Method (OEM).

    Same call pattern and return values as the legacy
    ``nonlin_oem.watervapor_retrieval``; the state vector is log10 of the
    water-vapor volume mixing ratio on the levels of
    ``background_atmosphere`` and the Jacobian carries the log10 chain rule.

    Pass a pre-built :class:`ForwardModel` for the matching band as ``model``
    to avoid rebuilding the ARTS 3 workspace on every call (recommended for
    loops over many profiles; a new model is built otherwise).
    """
    if model is None:
        model = ForwardModel(
            f_grid=f_grid if np.size(f_grid) > 0 else None,
            sensor_description=sensor_description if np.size(sensor_description) > 0 else None,
            surface_reflectivity=surface_reflectivity,
            surface_temperature=surface_temperature,
            sensor_altitude=sensor_altitude,
            sensor_los=sensor_los,
        )
    else:
        _check_reused_model(model, surface_temperature, surface_reflectivity, sensor_altitude)
    result = oem_retrieval(
        model, background_atmosphere, y_obs, S_y, S_a, "H2O",
        Diagnostics=Diagnostics, Verbosity=Verbosity, **kwargs,
    )

    WV_ret = result["x"]
    DeltaWV = np.sqrt(result["dx_o"] ** 2 + result["dx_s"] ** 2)
    y_fit = result["y_fit"]

    if Diagnostics:
        A = result["A"]
        G = result["G"]
        return WV_ret, DeltaWV, y_fit, A, G, result

    return WV_ret, DeltaWV, y_fit, result


# %% aux functions (ported unchanged from the legacy module)


def vmr2relative_humidity(vmr, p, T, e_eq=None):
    r"""Convert water vapor VMR into relative humidity.

    .. math::
        \mathrm{RH} = \frac{x \cdot p}{e_s(T)}

    Note:
        By default, the relative humidity is calculated with respect to
        saturation over liquid water in accordance to the WMO standard for
        radiosonde observations.

    Parameters:
        vmr (float or ndarray): Volume mixing ratio,
        p (float or ndarray): Pressure [Pa].
        T (float or ndarray): Temperature [K].
        e_eq (callable): Function to calculate the equilibrium vapor
            pressure of water in Pa.  If ``None``
            :func:`e_eq_water_mk` is used.

    Returns:
        float or ndarray: Relative humidity [unitless].
    """
    if e_eq is None:
        e_eq = e_eq_water_mk

    return vmr * p / e_eq(T)


def e_eq_ice_mk(T):
    r"""Calculate the equilibrium vapor pressure of water over ice.

    .. math::
        \ln(e_\mathrm{ice}) = 9.550426
                   - \frac{5723.265}{T}
                   + 3.53068 \cdot \ln(T)
                   - 0.00728332 \cdot T

    Parameters:
        T (float or ndarray): Temperature [K].

    Returns:
        float or ndarray: Equilibrium vapor pressure [Pa].
    """
    if np.any(T <= 0):
        raise ValueError("Temperatures must be larger than 0 Kelvin.")

    e = 9.550426 - 5723.265 / T + 3.53068 * np.log(T) - 0.00728332 * T

    return np.exp(e)


def e_eq_water_mk(T):
    r"""Calculate the equilibrium vapor pressure of water over liquid water.

    .. math::
        \ln(e_\mathrm{liq}) &=
                    54.842763 - \frac{6763.22}{T} - 4.21 \cdot \ln(T) \\
                    &+ 0.000367 \cdot T
                    + \tanh \left(0.0415 \cdot (T - 218.8)\right) \\
                    &\cdot \left(53.878 - \frac{1331.22}{T}
                                 - 9.44523 \cdot \ln(T)
                                 + 0.014025 \cdot T \right)

    Parameters:
        T (float or ndarray): Temperature [K].

    Returns:
        float or ndarray: Equilibrium vapor pressure [Pa].
    """
    if np.any(T <= 0):
        raise ValueError("Temperatures must be larger than 0 Kelvin.")

    e = (
        54.842763
        - 6763.22 / T
        - 4.21 * np.log(T)
        + 0.000367 * T
        + np.tanh(0.0415 * (T - 218.8))
        * (53.878 - 1331.22 / T - 9.44523 * np.log(T) + 0.014025 * T)
    )

    return np.exp(e)


def e_eq_mixed_mk(T):
    r"""Return equilibrium pressure of water with respect to the mixed-phase.

    The equilibrium pressure over water is taken for temperatures above the
    triple point :math:`T_t`, the value over ice is taken for temperatures
    below :math:`T_t - 23\,\mathrm{K}`.  For intermediate temperatures the
    equilibrium pressure is computed as a combination of the values over
    water and ice according to the IFS documentation.

    Parameters:
        T (float or ndarray): Temperature [K].

    Returns:
        float or ndarray: Equilibrium pressure [Pa].
    """
    is_float_input = np.isscalar(T)
    if is_float_input:
        T = np.asarray([T])

    e_eq_water = e_eq_water_mk(T)
    e_eq_ice = e_eq_ice_mk(T)

    is_water = T > triple_point_water

    is_ice = T < (triple_point_water - 23.0)

    e_eq = (
        e_eq_ice
        + (e_eq_water - e_eq_ice) * ((T - triple_point_water + 23) / 23) ** 2
    )
    e_eq[is_ice] = e_eq_ice[is_ice]
    e_eq[is_water] = e_eq_water[is_water]

    return e_eq[0] if is_float_input else e_eq


def create_apriori_covariance_matrix(x, z, delta_x, correlation_length):
    """Creates a covariance matrix for a priori knowledge based on exponential correlation.

    This function generates a covariance matrix using exponential correlation
    between points, allowing for either constant or varying correlation
    lengths and standard deviations across the vertical grid.

    Parameters
    ----------
    x : array-like
        State vector values (must have same length as z)
    z : array-like
        Vertical coordinate grid points
    delta_x : float or array-like
        Standard deviation(s) of the a priori knowledge.
    correlation_length : float or array-like
        Correlation length(s) [m] determining how quickly correlations decay
        with distance.

    Returns
    -------
    numpy.ndarray
        The covariance matrix with shape (len(z), len(z))

    Notes
    -----
    The covariance matrix is constructed using the exponential correlation
    function S_ij = delta_x^2 * exp(-|z_i - z_j|/correlation_length).  With
    height-varying correlation length this legacy formula is not exactly
    symmetric; the retrieval functions symmetrise the matrix before use.
    """

    # check if x and z have the same length
    if len(x) != len(z):
        raise ValueError("x and z must have the same length")

    # check if correlation_length is either a scalar or a 1D array of the same length as z
    if not (np.isscalar(correlation_length) or (len(correlation_length) == len(z))):
        raise ValueError(
            "Correlation length must be either a scalar or a 1D array\n of the same length as z"
        )

    # check if delta_x is either a scalar or a 1D array of the same length as z
    if not (np.isscalar(delta_x) or (len(delta_x) == len(z))):
        raise ValueError(
            "variance_ii must be either a scalar or a 1D array\n of the same length as z"
        )

    # create a covariance matrix
    S_x = np.zeros((len(z), len(z)))

    # fill the covariance matrix
    for i in range(len(z)):

        if np.isscalar(correlation_length) and np.isscalar(delta_x):
            S_x[i, :] = delta_x**2 * np.exp(-np.abs(z - z[i]) / correlation_length)
        elif np.isscalar(correlation_length):
            S_x[i, :] = delta_x[i] ** 2 * np.exp(-np.abs(z - z[i]) / correlation_length)
        elif np.isscalar(delta_x):
            S_x[i, :] = delta_x**2 * np.exp(-np.abs(z - z[i]) / correlation_length[i])
        else:
            S_x[i, :] = delta_x[i] ** 2 * np.exp(
                -np.abs(z - z[i]) / correlation_length[i]
            )

    return S_x


def set_correlation_length(z, len_sfc, len_toa=None):
    """Calculate the correlation length for each altitude level.

    Parameters
    ----------
    z : numpy.ndarray
        Altitude levels [m]
    len_sfc : float
        Correlation length at the surface [m]
    len_toa : float, optional
        Correlation length at the top of atmosphere [m].  If None, a constant
        correlation length equal to len_sfc is used.

    Returns
    -------
    numpy.ndarray
        Correlation length for each altitude level [m]
    """

    if len_toa is None:
        correlation_length = np.ones_like(z) * len_sfc
    else:
        correlation_length = (len_toa - len_sfc) / (z[-1] - z[0]) * z + len_sfc

    return correlation_length


# %% HAMP channel specifications (ported unchanged from the legacy module)


def Hamp_channels_simplified(Band):
    """
    Get simplified HAMP radiometer channel frequencies and noise specifications.

    Parameters
    ----------
    Band : str
        The radiometer band: "H2O", "O2_low", or "O2_high".

    Returns
    -------
    tuple
        (f_grid [Hz], NeDT [K])
    """

    if Band == "H2O":
        f_grid = np.array([22.24, 23.04, 23.84, 25.44, 26.24, 27.84, 31.40]) * 1e9  # Hz
        NeDT = 0.1  # K
    elif Band == "O2_low":
        f_grid = np.array([50.3, 51.76, 52.8, 53.75, 54.94, 56.66, 58.00]) * 1e9
        NeDT = 0.2  # K
    elif Band == "O2_high":
        f_grid = (118.75 + np.array([1.3, 2.3, 4.2, 8.5])) * 1e9
        NeDT = 0.6
    else:
        raise ValueError("Band not defined")

    return f_grid, NeDT


def Hamp_channels(band_selection, rel_mandatory_grid_spacing=1.0 / 4.0):
    """
    Returns sensor description and characteristics for HAMP channels.

    This function provides frequency specifications and sensor characteristics
    for the frequency bands 'K', 'V', 'W', 'F', and 'G' of the HAMP
    instrument (see the legacy module docstring for details).

    Parameters
    ----------
    band_selection : list
        List of band strings to include.  If empty, prints all bands.
    rel_mandatory_grid_spacing : float, optional
        Relative mandatory frequency grid spacing for the passbands.

    Returns
    -------
    tuple or None
        (sensor_description, NeDT, Accuracy, FWHM_Antenna) with
        sensor_description rows [frequency, offset1, offset2, bandwidth, df],
        all frequencies in Hz.
    """

    channels = {}
    channels["K"] = {
        "f_center": np.array([22.24, 23.04, 23.84, 25.44, 26.24, 27.84, 31.40]) * 1e9,
        "Offset1": np.zeros(7),
        "Offset2": np.zeros(7),
        "NeDT": 0.1,
        "Accuracy": 0.5,
        "Bandwidth": 230e6,
        "FWHM_Antenna": 5.0,
        "df": rel_mandatory_grid_spacing,
    }
    channels["V"] = {
        "f_center": np.array([50.3, 51.76, 52.8, 53.75, 54.94, 56.66, 58.00]) * 1e9,
        "Offset1": np.zeros(7),
        "Offset2": np.zeros(7),
        "NeDT": 0.2,
        "Accuracy": 0.5,
        "Bandwidth": 230e6,
        "FWHM_Antenna": 3.5,
        "df": rel_mandatory_grid_spacing,
    }
    channels["W"] = {
        "f_center": np.array([90]) * 1e9,
        "Offset1": np.zeros(1),
        "Offset2": np.zeros(1),
        "NeDT": 0.25,
        "Accuracy": 1.5,
        "Bandwidth": 2e9,
        "FWHM_Antenna": 3.3,
        "df": rel_mandatory_grid_spacing,
    }

    channels["F"] = {
        "f_center": np.ones(4) * 118.75e9,
        "Offset1": np.array([1.3, 2.3, 4.2, 8.5]) * 1e9,
        "Offset2": np.zeros(4),
        "NeDT": 0.6,
        "Accuracy": 1.5,
        "Bandwidth": 400e6,
        "FWHM_Antenna": 3.3,
        "df": rel_mandatory_grid_spacing,
    }

    channels["G"] = {
        "f_center": np.ones(6) * 183.31e9,
        "Offset1": np.array([0.6, 1.5, 2.5, 3.5, 5.0, 7.5]) * 1e9,
        "Offset2": np.zeros(6),
        "NeDT": 0.6,
        "Accuracy": 1.5,
        "Bandwidth": np.array([200e6, 200e6, 200e6, 200e6, 200e6, 1000e6]),
        "FWHM_Antenna": 2.7,
        "df": rel_mandatory_grid_spacing,
    }

    if len(band_selection) == 0:
        print("No band selected")
        print("Following bands are available:\n")
        for key in channels.keys():
            print(f"{key} =====================================================")
            print(f'f_grid: {channels[key]["f_center"]} Hz')
            print(f'Offset1: {channels[key]["Offset1"]} Hz')
            print(f'Offset2: {channels[key]["Offset2"]} Hz')
            print(f'NeDT: {channels[key]["NeDT"]} K')
            print(f'Accuracy: {channels[key]["Accuracy"]} K')
            print(f'Bandwidth: {channels[key]["Bandwidth"]} Hz')
            print(f'FWHM_Antenna: {channels[key]["FWHM_Antenna"]} deg')
            print(f'df: {channels[key]["df"]}')
            print("=====================================================\n")
        return

    else:

        sensor_description = []
        NeDT = []
        Accuracy = []
        FWHM_Antenna = []

        for band in band_selection:

            if band in channels.keys():

                for i in range(len(channels[band]["f_center"])):
                    freq = channels[band]["f_center"][i]
                    offset1 = channels[band]["Offset1"][i]
                    offset2 = channels[band]["Offset2"][i]

                    if isinstance(channels[band]["Bandwidth"], float):
                        bandwidth = channels[band]["Bandwidth"]
                    else:
                        bandwidth = channels[band]["Bandwidth"][i]

                    desc_i = [freq, offset1, offset2, bandwidth, bandwidth * channels[band]["df"]]

                    sensor_description.append(desc_i)
                    NeDT.append(channels[band]["NeDT"])
                    Accuracy.append(channels[band]["Accuracy"])
                    FWHM_Antenna.append(channels[band]["FWHM_Antenna"])

            else:
                raise ValueError(f"Band {band} not available")

        return np.array(sensor_description), np.array(NeDT), np.array(Accuracy), np.array(FWHM_Antenna)
