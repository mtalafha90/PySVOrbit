"""The bounded (trust-region-reflective) fit and the Levenberg-Marquardt fit."""
from pathlib import Path

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

import backend

GL765 = str(Path(__file__).resolve().parents[1] / "static" / "examples" / "GL765_Test1.inp")


@pytest.fixture(autouse=True)
def _no_figures(monkeypatch):
    monkeypatch.setattr(backend, "orbplot", lambda *a, **k: None)


def _fit(method=None, start=None, **kwargs):
    backend.readinp(GL765)
    if start is not None:
        backend.orb.el[:10] = start
    backend.fitorb(method=method, **kwargs)
    return backend.orb.el[:10].copy(), backend.orb.elerr[:10].copy(), backend.orb.obj["chi2"]


@pytest.fixture(scope="module")
def reference():
    original = backend.orbplot
    backend.orbplot = lambda *a, **k: None
    try:
        return {m: _fit(m) for m in ("bounded", "lm")}
    finally:
        backend.orbplot = original


def test_bounded_is_the_default():
    assert backend.DEFAULT_FIT_METHOD == "bounded"


def test_both_methods_reach_the_same_solution_from_the_file_start(reference):
    (el_b, err_b, chi2_b), (el_l, err_l, chi2_l) = reference["bounded"], reference["lm"]
    assert chi2_b == pytest.approx(chi2_l, abs=1e-6)
    assert np.all(np.abs(el_b - el_l) < 1e-3 * err_l)
    assert np.allclose(err_b, err_l, rtol=1e-3)


def test_bounded_fit_escapes_where_lm_stalls_at_zero_eccentricity(reference):
    # A start 20 per cent away from the file values (seeded, see
    # scripts/perturbation_experiment.py).  LM keeps proposing e < 0, is
    # refused, and stops against e = 0; the bounded fit reaches the solution.
    start = np.array([11.6164, 1996.2543, 0.1722, 0.2618, 109.3209,
                      92.8009, 78.9922, 6.7007, 6.5370, -4.4317])
    el_ref, err_ref, chi2_ref = reference["bounded"]
    el_lm, _, chi2_lm = _fit("lm", start)
    el_b, _, chi2_b = _fit("bounded", start)
    assert el_lm[2] < 1e-3 and chi2_lm > chi2_ref + 100
    assert chi2_b == pytest.approx(chi2_ref, abs=1e-3)
    assert np.all(np.abs(el_b - el_ref) < 0.01 * err_ref)


def test_inclination_is_reported_between_0_and_180(reference):
    el_ref, _, chi2_ref = reference["bounded"]
    start = el_ref.copy()
    start[6] = -start[6]          # same orbit: the model depends on cos i
    for method in ("bounded", "lm"):
        el, _, chi2 = _fit(method, start)
        assert 0 <= el[6] <= 180
        assert el[6] == pytest.approx(el_ref[6], abs=1e-3)
        assert chi2 == pytest.approx(chi2_ref, abs=1e-6)


def test_node_and_periastron_are_reduced_to_one_turn(reference):
    el_ref, _, _ = reference["bounded"]
    start = el_ref.copy()
    start[4] += 360.0
    start[5] -= 360.0
    el, _, _ = _fit("bounded", start)
    assert 0 <= el[4] < 360 and 0 <= el[5] < 360
    assert el[4] == pytest.approx(el_ref[4], abs=1e-3)


def test_ranges_limit_the_fit(capsys):
    # The file starts at e = 0.224 and the free solution has e = 0.249.
    el, _, _ = _fit("bounded", ranges={"e": (None, 0.23)})
    assert el[2] == pytest.approx(0.23)
    assert "e ended at a limit" in capsys.readouterr().out


@pytest.mark.parametrize("ranges,message", [
    ({"X": (0, 1)}, "Unknown element"),
    ({"P": (13.0, 12.0)}, "empty"),
    ({"P": (12.0, 13.0)}, "outside its allowed range"),
])
def test_invalid_ranges_are_refused(ranges, message):
    backend.readinp(GL765)
    with pytest.raises(ValueError, match=message):
        backend.fitorb(ranges=ranges)


def test_ranges_need_the_bounded_method():
    backend.readinp(GL765)
    with pytest.raises(ValueError, match="bounded"):
        backend.fitorb(method="lm", ranges={"P": (10, 13)})


def test_unknown_method_is_refused():
    backend.readinp(GL765)
    with pytest.raises(ValueError, match="Unknown fit method"):
        backend.fitorb(method="nelder-mead")


# ---------------------------------------------------------------- data balance
def test_fit_notes_when_astrometry_and_velocities_disagree_with_their_errors(capsys):
    backend.readinp(GL765)
    backend.orb.rv1[:, 2] /= 3.0           # velocity errors three times too small
    backend.orb.rv2[:, 2] /= 3.0
    backend.fitorb()
    out = capsys.readouterr().out
    assert "fits its quoted errors much better" in out


def test_no_note_when_the_errors_are_on_a_common_scale(capsys):
    backend.readinp(GL765)
    backend.fitorb()
    assert "fits its quoted errors much better" not in capsys.readouterr().out


def test_balance_note_needs_both_kinds_of_data():
    assert backend.data_balance_note([1.0, 1.0, 0.0, 0.0], [10, 10, 0, 0]) is None
    assert backend.data_balance_note([1.0, 1.0, 50.0, 50.0], [10, 10, 10, 10]) is not None
