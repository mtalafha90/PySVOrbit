"""The web app: fitting method, precession switch and the fit-derived table."""
import json

import pytest

import matplotlib
matplotlib.use("Agg")

pytest.importorskip("flask")
pytest.importorskip("plotly")

import app  # noqa: E402
import backend  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(backend, "orbplot", lambda *a, **k: None)
    return app.app.test_client()


def _run(client, **options):
    form = {"input_mode": "sample", "sample_file": "gl765"}
    form.update({f"fit_{nm}": "on" for nm in backend.orb.elname[:10]})
    form.update(options)
    return client.post("/run", data=form)


def _summary(tmp_path):
    (path,) = tmp_path.glob("*/summary.json")
    return json.loads(path.read_text())


def test_default_run_is_bounded_and_precessed_and_reports_the_orbital_parallax(client, tmp_path):
    response = _run(client)
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "Masses and orbital parallax from the fit" in page
    assert "Orbital parallax (mas)" in page
    assert "precessed to J2000.0" in page
    summary = _summary(tmp_path)
    assert summary["stats"]["fit_method"] == "bounded"
    assert summary["stats"]["precessed"] is True
    parallax = next(r for r in summary["fit_derived"] if r["key"] == "parallax_orbital_mas")
    assert float(parallax["value"]) == pytest.approx(35.7, abs=0.2)
    assert parallax["error"] == "2.3"


def test_lm_and_no_precession_can_be_chosen_and_survive_a_refit(client, tmp_path, monkeypatch):
    response = _run(client, fit_method="lm", precess="no")
    assert response.status_code == 200
    assert "as given" in response.get_data(as_text=True)
    summary = _summary(tmp_path)
    assert summary["stats"]["fit_method"] == "lm"
    assert summary["stats"]["precessed"] is False

    captured = {}
    real = app.run_fit_to_dir

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(app, "run_fit_to_dir", spy)
    keep = {f"pos_keep_{r['idx']}": "on" for r in summary["point_tables"]["pos"]}
    client.post(f"/refit/{summary['run_id']}", data=keep)
    assert captured["fit_method"] == "lm" and captured["precess"] is False


def test_unknown_fit_method_is_reported(client):
    response = _run(client, fit_method="simplex")
    assert response.status_code == 200
    assert "Unknown fit method" in response.get_data(as_text=True)


def test_plotly_figures_include_the_velocity_residuals(client):
    _run(client)
    titles = [f["title"] for f in app.orbplot_plotly()]
    assert titles == ["Visual Orbit", "RV vs Time", "RV vs Phase", "RV residuals vs Phase",
                      "Residuals: Δρ (separation)", "Residuals: Δθ (position angle)"]
