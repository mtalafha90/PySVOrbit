"""Masses, orbital parallax and distance reported by the fit.

The velocity amplitudes K1 and K2 fix the size of the relative orbit in
physical units, and the astrometry fixes its angular size, so a combined fit
measures the parallax.  Fitting (a, K1, K2) and deriving the parallax is a
one-to-one change of variables from fitting (a, parallax, mass ratio); with
the full covariance it gives the same parallax and the same uncertainty.
"""
from pathlib import Path

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

import backend

EXAMPLES = Path(__file__).resolve().parents[1] / "static" / "examples"
GL765 = str(EXAMPLES / "GL765_Test1.inp")


@pytest.fixture(autouse=True)
def _no_figures(monkeypatch):
    monkeypatch.setattr(backend, "orbplot", lambda *a, **k: None)


@pytest.fixture(scope="module")
def combined():
    """Combined fit of GJ 765.2, with its derived quantities."""
    original = backend.orbplot
    backend.orbplot = lambda *a, **k: None
    try:
        backend.readinp(GL765)
        backend.fitorb()
        return backend.orb.el.copy(), backend.orb.cov.copy(), backend.derived_quantities()
    finally:
        backend.orbplot = original


def _restore(el, cov):
    backend.readinp(GL765)
    backend.orb.el[:] = el
    backend.orb.cov = cov.copy()


# ---------------------------------------------------------------- covariance
def test_fit_keeps_the_full_covariance(combined):
    el, cov, _ = combined
    assert cov.shape == (10, 10)
    assert np.allclose(cov, cov.T)
    _restore(el, cov)
    backend.fitorb()
    assert np.allclose(np.sqrt(np.diag(backend.orb.cov)), backend.orb.elerr)
    # P and T are strongly correlated; the diagonal alone would lose that.
    corr = backend.orb.cov[0, 1] / np.sqrt(backend.orb.cov[0, 0] * backend.orb.cov[1, 1])
    assert abs(corr) > 0.1


def test_fixed_elements_have_empty_covariance_rows():
    backend.readinp(GL765)
    backend.restrict_points(rv1_keep=[], rv2_keep=[])
    for name in ("K1", "K2", "V0"):
        backend.orb.fixel[backend.orb.elname.index(name)] = 0
    backend.fitorb()
    assert np.all(backend.orb.cov[7:10, :] == 0) and np.all(backend.orb.cov[:, 7:10] == 0)
    assert np.all(np.diag(backend.orb.cov)[:7] > 0)


def test_reading_a_new_file_forgets_the_old_covariance(combined):
    backend.readinp(GL765)
    assert backend.orb.cov is None


# ---------------------------------------------------------------- the values
def test_gj765_orbital_parallax_and_masses(combined):
    _, _, d = combined
    assert d["parallax_orbital_mas"]["value"] == pytest.approx(35.7, abs=0.2)
    assert d["parallax_orbital_mas"]["error"] == pytest.approx(2.25, abs=0.1)
    assert d["M_total"]["value"] == pytest.approx(1.589, abs=0.005)
    assert d["M_total"]["error"] == pytest.approx(0.053, abs=0.003)
    assert d["distance_pc"]["value"] == pytest.approx(1000.0 / d["parallax_orbital_mas"]["value"])
    assert d["M1"]["value"] + d["M2"]["value"] == pytest.approx(d["M_total"]["value"])
    assert d["q"]["value"] == pytest.approx(d["M2"]["value"] / d["M1"]["value"])


def test_orbital_parallax_returns_the_spectroscopic_mass_through_keplers_law(combined):
    # Putting the orbital parallax into a^3/P^2 must give back the mass from
    # K1 + K2: the two routes describe one orbit.  The 4e-5 tolerance covers
    # the classical solar-unit form of Kepler's law against the IAU value of
    # G*M_sun with Julian years used for the velocity amplitudes.
    el, _, d = combined
    kepler = backend.calculate_total_mass(el[0], el[3], d["parallax_orbital_mas"]["value"], T=el[1])
    assert kepler == pytest.approx(d["M_total"]["value"], rel=1e-4)


def test_monte_carlo_errors_agree_with_linear_propagation(combined):
    el, cov, d = combined

    def f(x):
        return backend._derived_arrays(x[0], x[2], x[3], x[6], x[7], x[8], x[1], None, True)

    keys = list(f(el))
    jac = np.zeros((len(keys), len(el)))
    for k in range(len(el)):
        h = 1e-6 * max(abs(el[k]), 1.0)
        up, down = el.copy(), el.copy()
        up[k] += h
        down[k] -= h
        fu, fd = f(up), f(down)
        jac[:, k] = [(fu[q] - fd[q]) / (2 * h) for q in keys]
    linear = np.sqrt(np.diag(jac @ cov @ jac.T))
    for q, sigma in zip(keys, linear):
        assert d[q]["error"] == pytest.approx(sigma, rel=0.03), q


def test_monte_carlo_is_reproducible(combined):
    el, cov, d = combined
    _restore(el, cov)
    again = backend.derived_quantities()
    for key in backend.DERIVED_LABELS:
        assert again[key] == d[key]


def test_no_random_draws_from_an_invalid_covariance(combined):
    # An ill-conditioned fit can leave a covariance with a negative
    # eigenvalue; draws from it would be meaningless, so none are made.
    el, cov, _ = combined
    bad = cov.copy()
    bad[0, 1] = bad[1, 0] = 10 * np.sqrt(cov[0, 0] * cov[1, 1])
    _restore(el, bad)
    d = backend.derived_quantities()
    assert d["monte_carlo"] == {"skipped": "covariance not positive definite"}
    assert d["M_total"]["error"] is None and d["M_total"]["value"] > 0
    assert "no uncertainties" in backend.format_derived_quantities(d)[0]


def test_spectroscopic_mass_uses_the_iau_solar_mass_parameter():
    # 1.036149e-7 (1-e^2)^{3/2} (K1+K2)^3 P, with K in km/s and P in days.
    P, e, i, K1, K2 = 11.7295, 0.2489, 81.909, 7.9420, 7.6956
    m12, _, _ = backend.calculate_spectroscopic_masses(P, e, i, K1, K2)
    expected = 1.036149e-7 * (1 - e ** 2) ** 1.5 * (K1 + K2) ** 3 * (P * 365.25)
    assert m12 == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------- what is defined
def test_without_astrometry_only_the_projected_mass_and_ratio(capsys):
    backend.readinp(GL765)
    backend.restrict_points(pos_keep=[])
    for name in ("a", "W", "i"):
        backend.orb.fixel[backend.orb.elname.index(name)] = 0
    backend.fitorb()
    d = backend.derived_quantities()
    assert set(k for k in d if k in backend.DERIVED_LABELS) == {"M_sin3i", "q"}
    assert "need astrometry" in capsys.readouterr().out


def test_single_lined_data_give_no_derived_quantities():
    backend.readinp(GL765)
    backend.restrict_points(rv2_keep=[])
    backend.orb.fixel[backend.orb.elname.index("K2")] = 0
    backend.fitorb()
    assert backend.derived_quantities() is None
    assert "both velocity curves" in backend.format_derived_quantities(None)[0]


def test_saved_results_include_the_derived_quantities(combined, tmp_path, monkeypatch):
    el, cov, d = combined
    _restore(el, cov)
    monkeypatch.chdir(tmp_path)
    backend.orb.obj["fname"] = "gj765.inp"
    backend.orbsave()
    text = (tmp_path / "gj765_output.csv").read_text()
    section = text.split("# Derived Quantities\n", 1)[1]
    row = next(line for line in section.splitlines() if line.startswith("parallax_orbital_mas,"))
    assert float(row.split(",")[2]) == pytest.approx(d["parallax_orbital_mas"]["value"])


# ---------------------------------------------------------------- rounding
@pytest.mark.parametrize("value,error,expected", [
    (11.73021, 0.07312, ("11.730", "0.073")),
    (35.62, 2.349, ("35.6", "2.3")),
    (0.24891, 0.01003, ("0.249", "0.010")),
    (1.5888, 0.0996, ("1.59", "0.10")),      # the error rounds up to 0.10
    (1234.5, 123.0, ("1230", "120")),
    (5.0, 0.0, ("5", "")),
    (5.0, None, ("5", "")),
])
def test_round_to_error(value, error, expected):
    assert backend.round_to_error(value, error) == expected
