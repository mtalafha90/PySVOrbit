"""The diagnostic figures: geometry of the orbit plot, time axes and scales."""
from pathlib import Path

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import backend

EXAMPLES = Path(__file__).resolve().parents[1] / "static" / "examples"
GL765 = str(EXAMPLES / "GL765_Test1.inp")
REAL_ORBPLOT = backend.orbplot


@pytest.fixture(autouse=True)
def _close_figures(monkeypatch):
    monkeypatch.setattr(backend, "orbplot", lambda *a, **k: None)
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def fitted():
    original = backend.orbplot
    backend.orbplot = lambda *a, **k: None
    try:
        backend.readinp(GL765)
        backend.fitorb()
        return backend.orb.el.copy(), backend.orb.elerr.copy()
    finally:
        backend.orbplot = original


def _use(fitted):
    backend.readinp(GL765)
    backend.orb.el[:] = fitted[0]
    backend.orb.elerr[:] = fitted[1]


def _orbit_points(el, n=20000):
    return backend._sky_offsets(el, el[1] + el[0] * np.linspace(0, 1, n))


# ---------------------------------------------------------------- orbit geometry
def test_line_of_nodes_lies_at_position_angle_omega_and_ends_on_the_orbit(fitted):
    el = fitted[0]
    east, north = backend.line_of_nodes(el)
    angles = np.degrees(np.arctan2(east, north)) % 360
    assert angles[0] == pytest.approx(el[4] % 360, abs=1e-6)
    assert angles[1] == pytest.approx((el[4] + 180) % 360, abs=1e-6)
    oe, on = _orbit_points(el)
    for x, y in zip(east, north):
        assert np.min(np.hypot(oe - x, on - y)) < 1e-4 * el[3]


def test_nearly_edge_on_orbit_is_elongated_along_the_line_of_nodes(fitted):
    # GJ 765.2 has i = 82 deg, so the projected orbit is a thin ellipse
    # lying along the line of nodes (the earlier plot drew it at 90 deg).
    el = fitted[0]
    oe, on = _orbit_points(el)
    pts = np.column_stack([oe, on])
    pts -= pts.mean(axis=0)
    major = np.linalg.eigh(pts.T @ pts)[1][:, -1]
    pa_major = np.degrees(np.arctan2(major[0], major[1])) % 180
    assert abs((pa_major - el[4] % 180 + 90) % 180 - 90) < 5


def test_line_of_apsides_passes_through_the_primary(fitted):
    el = fitted[0]
    east, north = backend._sky_offsets(el, [el[1], el[1] + el[0] / 2])
    # periastron, primary and apastron are collinear, primary in between
    assert abs(east[0] * north[1] - east[1] * north[0]) < 1e-12
    assert east[0] * east[1] <= 0 and north[0] * north[1] <= 0


@pytest.mark.parametrize("inclination,anticlockwise", [(50.0, True), (130.0, False)])
def test_sense_of_motion_follows_the_inclination(inclination, anticlockwise):
    el = np.array([10.0, 2000.0, 0.3, 0.2, 40.0, 70.0, inclination, 0, 0, 0])
    assert backend.moves_anticlockwise(el) is anticlockwise
    # and the position angle indeed increases for anticlockwise motion
    t = 2000.0 + np.array([1.0, 1.01])
    pa = backend.eph(el, t, rho=True)[:, 0]
    assert bool(backend._wrap_deg_diff(pa[1] - pa[0]) > 0) is anticlockwise


def test_marker_area_grows_with_precision():
    areas = backend._marker_areas([0.04, 0.04, 0.005])
    assert areas[2] > areas[0]
    assert areas.max() / areas.min() <= 9.0 + 1e-12


# ---------------------------------------------------------------- time axes
def test_epochs_are_plotted_in_the_original_mjd(fitted):
    # The file gives the RVs as MJD; they are held internally as Besselian
    # years (the time scale of T) and must come back unchanged for plotting.
    text = Path(GL765).read_text().splitlines()
    first_rv = next(float(line.split()[0]) for line in text
                    if line.strip() and line.split()[0].replace(".", "").isdigit()
                    and float(line.split()[0]) > 3000)
    _use(fitted)
    assert backend._epochs_as_mjd(backend.orb.rv1[0, 0]) == pytest.approx(first_rv, abs=1e-6)
    assert backend._epochs_as_years(backend.orb.rv1[0, 0]) == pytest.approx(backend.orb.rv1[0, 0])


def test_velocity_curve_is_drawn_against_mjd(fitted):
    _use(fitted)
    ax = backend.rv_time_figure().axes[0]
    assert ax.get_xlabel() == "Time (MJD)"
    assert 40000 < ax.get_xlim()[0] < ax.get_xlim()[1] < 60000


# ---------------------------------------------------------------- scales and lines
def test_phase_plot_runs_from_minus_0_1_to_1_1_with_the_systemic_velocity(fitted):
    _use(fitted)
    ax = backend.rv_phase_figure().axes[0]
    assert ax.get_xlim() == pytest.approx((-0.1, 1.1))
    levels = sorted(line.get_ydata()[0] for line in ax.get_lines()
                    if len(set(line.get_ydata())) == 1 and len(line.get_ydata()) == 2)
    V0, sV0 = fitted[0][9], fitted[1][9]
    assert levels == pytest.approx([V0 - sV0, V0, V0 + sV0])


def test_residual_panels_are_symmetric_and_show_the_rms(fitted):
    _use(fitted)
    for fig in backend.residual_plots() + (backend.rv_residual_figure(),):
        for ax in fig.axes:
            low, high = ax.get_ylim()
            assert low == pytest.approx(-high)
        ax = fig.axes[0]
        dashed = [line.get_ydata()[0] for line in ax.get_lines() if line.get_linestyle() == "--"]
        assert len(dashed) == 2 and dashed[0] == pytest.approx(-dashed[1])


def test_saved_figures(fitted, tmp_path, monkeypatch):
    _use(fitted)
    monkeypatch.chdir(tmp_path)
    backend.orb.obj["fname"] = "gj765.inp"
    REAL_ORBPLOT(ps=True)
    names = sorted(p.name for p in tmp_path.glob("*.png"))
    assert names == ["gj765_POS.png", "gj765_RV_phase.png", "gj765_RV_residuals.png",
                     "gj765_RV_time.png"]
    assert len(backend.orbplot_streamlit()) == 4
