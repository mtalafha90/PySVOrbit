"""Every sample dataset offered by the web apps can be read and fitted."""
import contextlib
import io
from pathlib import Path

import pytest

import matplotlib
matplotlib.use("Agg")

import backend  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "static" / "examples"
SAMPLES = sorted(p.name for p in EXAMPLES.glob("*.inp"))


@pytest.mark.parametrize("name", SAMPLES)
def test_sample_dataset_reads_and_fits(name, monkeypatch):
    monkeypatch.setattr(backend, "orbplot", lambda *a, **k: None)   # fitorb() draws the figures
    with contextlib.redirect_stdout(io.StringIO()):
        backend.readinp(str(EXAMPLES / name))
        n_obs = sum(backend.orb.obj[k] for k in ("npos", "nrv1", "nrv2"))
        assert n_obs > 0, f"{name}: no observations read"
        backend.fitorb()
    assert backend.orb.obj["chi2"] > 0


def test_web_apps_offer_every_sample_dataset():
    pytest.importorskip("flask")
    import app
    assert sorted(app.SAMPLE_FILES.values()) == SAMPLES
    assert set(app.SAMPLE_LABELS) == set(app.SAMPLE_FILES)


def test_misplaced_data_flags_are_explained(tmp_path):
    path = tmp_path / "shifted.inp"
    path.write_text(
        "Object: test\nP 10\nT 2000\ne 0.3\na 0.2\nW 10\nw 20\ni 30\nK1 0\nK2 0\nV0 0\n"
        "1990.0  100.0  0.20  0.01  2.0  0.001  I1\n")
    with pytest.raises(ValueError, match=r"(?i)line 12 has a data flag .* in the wrong place"):
        backend.readinp(str(path))
