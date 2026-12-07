"""The redesigned web pages: display helpers, the data-balance note, the
plot colours the page recolours for dark mode, and the PDF report request."""
import json
import re
from pathlib import Path

import pytest

import matplotlib
matplotlib.use("Agg")

pytest.importorskip("flask")
pytest.importorskip("plotly")

import app  # noqa: E402
import backend  # noqa: E402

APP_JS = Path(app.APP_DIR, "static", "js", "app.js")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(backend, "orbplot", lambda *a, **k: None)
    return app.app.test_client()


def _run(client):
    form = {"input_mode": "sample", "sample_file": "gl765"}
    form.update({f"fit_{nm}": "on" for nm in backend.orb.elname[:10]})
    return client.post("/run", data=form)


def test_value_error_rounds_the_value_to_its_error():
    assert app.value_error(11.73021, 0.07312) == ("11.730", "0.073")
    # without a usable error the value is shown in full, not as 2.45346e+06
    assert app.value_error(2453456.1234, None) == ("2453456.123", "")
    assert app.value_error(1.5, 0.0) == ("1.5", "")


def test_element_symbols_are_escaped_or_from_the_fixed_table():
    assert str(app.element_symbol("W")) == "Ω"
    assert str(app.element_symbol("K1")) == "K<sub>1</sub>"
    assert str(app.element_symbol("<b>")) == "&lt;b&gt;"


def test_data_balance_is_flagged_only_when_the_two_kinds_disagree():
    stats = {"npos": 10, "nrv1": 20, "nrv2": 0, "chi2n_theta": 1.0, "chi2n_rho": 1.0,
             "chi2n_rv1": 1.2, "chi2n_rv2": 0.0}
    assert app._data_balance(stats) is None
    stats["chi2n_rv1"] = 9.0
    balance = app._data_balance(stats)
    assert balance == {"astrometry": 1.0, "n_astrometry": 20, "velocities": 9.0, "n_velocities": 20}
    stats["nrv1"] = 0           # one kind of data only: nothing to compare
    assert app._data_balance(stats) is None


def test_result_page_shows_rounded_elements_and_the_tabs(client):
    page = _run(client).get_data(as_text=True)
    assert 'role="tablist"' in page
    assert ">11.728<" in page and ">0.073<" in page        # P of GL 765, as in the paper
    assert "Position angle of the ascending node" in page
    assert 'id="plot-data"' in page


def _colours(obj, out):
    """Every value stored under a 'color' or 'fillcolor' key."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "template":
                continue
            if key in ("color", "fillcolor") and isinstance(value, str):
                out.add(value.replace(" ", "").lower())
            else:
                _colours(value, out)
    elif isinstance(obj, list):
        for value in obj:
            _colours(value, out)
    return out


def _js_colour_pairs():
    pairs = re.search(r"COLOUR_PAIRS = \[(.*?)\];", APP_JS.read_text(), re.S).group(1)
    return [list(p) for p in re.findall(r'\["([^"]+)",\s*"([^"]+)"\]', pairs)]


def test_page_script_and_python_share_the_dark_theme_steps():
    assert _js_colour_pairs() == app.PLOT_COLOUR_PAIRS


def test_every_plot_colour_has_a_dark_theme_step(client):
    """The page (static/js/app.js) and the Streamlit app (app.themed_figure)
    recolour the figures for dark mode by looking each colour up in a table;
    a colour missing there would stay as drawn."""
    _run(client)
    light = {pair[0].replace(" ", "").lower() for pair in app.PLOT_COLOUR_PAIRS}
    used = set()
    for item in app.orbplot_plotly():
        _colours(json.loads(item["fig_json"]), used)
    assert used, "no colours found"
    assert used <= light, f"colours without a dark-theme step: {sorted(used - light)}"


def test_themed_figure_switches_colours_both_ways(client):
    _run(client)
    fig = json.loads(app.orbplot_plotly()[1]["fig_json"])     # velocities against time
    dark = app.themed_figure(fig, "dark")
    assert dark["layout"]["paper_bgcolor"] == "#141922"
    assert {t["marker"]["color"] for t in dark["data"] if "marker" in t} >= {"#4c9be8", "#ef6464"}
    back = app.themed_figure(dark, "light")
    assert back["data"] == app.themed_figure(fig, "light")["data"]
    assert fig["layout"]["paper_bgcolor"] == "#ffffff"         # the original is untouched


def test_pdf_report_accepts_large_figures_from_the_page(client, tmp_path, monkeypatch):
    _run(client)
    (summary,) = tmp_path.glob("*/summary.json")
    run_id = json.loads(summary.read_text())["run_id"]
    captions = []
    png = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00"
           b"\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa75\x81\x84"
           b"\x00\x00\x00\x00IEND\xaeB`\x82")
    monkeypatch.setattr(app, "_plotly_json_to_png", lambda fig_json, **k: png)
    real_paragraph = app.Paragraph

    def spy(text, style, *a, **k):
        captions.append(text)
        return real_paragraph(text, style, *a, **k)

    monkeypatch.setattr(app, "Paragraph", spy)
    big = [{"title": "Visual orbit", "data": [{"x": list(range(60000)), "y": list(range(60000))}],
            "layout": {}}]
    assert len(json.dumps(big)) > 500_000           # more than Flask's default form limit
    # sent as multipart form data, as the page's FormData does
    response = client.post(f"/report/{run_id}", data={"plot_states": json.dumps(big)},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert response.mimetype == "application/pdf"
    assert "Visual orbit" in captions
