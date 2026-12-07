"""PySVOrbit in Streamlit.

The same fit, results and PDF report as the Flask web app (app.py). The data
and the fit settings are in the sidebar; the results are in three tabs:
an overview, the plots and the data points (where points can be left out or
flipped by 180 degrees before fitting again)."""
import html
import json
import shutil
import tempfile
import traceback
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from werkzeug.utils import secure_filename

from app import (
    DERIVED_QUANTITY_LABELS,
    ELEMENT_FULL_NAMES,
    ELEMENT_GLOSSARY,
    ELEMENT_SHORT_LABELS,
    SAMPLE_FILES,
    SAMPLE_LABELS,
    backend,
    build_report_pdf,
    compute_derived,
    run_fit_to_dir,
    themed_figure,
    value_error,
)

APP_DIR = Path(__file__).resolve().parent
EXAMPLES_DIR = APP_DIR / "static" / "examples"
EXAMPLE_FILE = EXAMPLES_DIR / "example_visual_binary.inp"
ICON = APP_DIR / "static" / "img" / "pysvorbit-icon.svg"
REPO_URL = "https://github.com/mtalafha90/PySVOrbit"

# Symbols as printed in the paper; the input file and the fit use W, w, K1...
SYMBOLS = {"W": "Ω", "w": "ω", "K1": "K₁", "K2": "K₂", "V0": "V₀"}

# backend.DERIVED_LABELS (masses and parallax from the fit) for display
FIT_DERIVED_LABELS = {
    "M_sin3i": "(M₁ + M₂) sin³i (M☉)",
    "q": "Mass ratio q = M₂/M₁ = K₁/K₂",
    "M_total": "Total mass M₁ + M₂ (M☉)",
    "M1": "Primary mass M₁ (M☉)",
    "M2": "Secondary mass M₂ (M☉)",
    "a_AU": "Semi-major axis a (AU)",
    "parallax_orbital_mas": "Orbital parallax (mas)",
    "distance_pc": "Distance (pc)",
}
# app.compute_derived (masses from the parallax) for display
PARALLAX_DERIVED_LABELS = {
    "parallax_mas": "Parallax (mas)",
    "distance_pc": "Distance (pc)",
    "a_AU": "Semi-major axis a (AU)",
    "P_yr": "Period used (years)",
    "M_total_Msun": "Total mass M₁ + M₂ (M☉)",
    "q_M2_over_M1": "Mass ratio q = M₂/M₁",
    "M1_Msun": "Primary mass M₁ (M☉)",
    "M2_Msun": "Secondary mass M₂ (M☉)",
}

# Title in app.orbplot_plotly() -> (heading, description, full width?)
PLOT_INFO = {
    "Visual Orbit": (
        "Visual orbit",
        "The fitted orbit on the sky, with north up and east to the left. Each measurement is "
        "joined to where the fit puts the companion at that time; larger points are more precise.",
        True),
    "RV vs Time": (
        "Radial velocities against time",
        "The measured velocities of both stars, with the fitted curves.",
        False),
    "RV vs Phase": (
        "Radial velocities against orbital phase",
        "The same velocities folded on the period. Phase 0 is periastron; open points in the "
        "shaded bands are repeats.",
        False),
    "RV residuals vs Phase": (
        "Velocity residuals",
        "Observed minus fitted velocity for each star. The dashed lines mark ± the RMS residual.",
        True),
    "Residuals: Δρ (separation)": (
        "Separation residuals, Δρ",
        "Observed minus fitted separation against time. The box on the right summarises their spread.",
        False),
    "Residuals: Δθ (position angle)": (
        "Position-angle residuals, Δθ",
        "Observed minus fitted position angle against time. The box on the right summarises "
        "their spread.",
        False),
}
MARKER_SYMBOLS = ["circle", "square", "diamond", "cross", "x", "triangle-up", "star"]
DEFAULT_MARKER = {"colour": "#1f77b4", "size": 8, "symbol": "circle"}

LOGO_SVG = (
    '<svg width="40" height="40" viewBox="0 0 32 32" aria-hidden="true">'
    '<ellipse cx="16" cy="16" rx="12" ry="8.5" transform="rotate(-25 16 16)" fill="none" '
    'stroke="#ffffff" stroke-width="1.6" opacity=".6"/>'
    '<circle cx="8.3" cy="19.6" r="3.3" fill="#fcd34d"/>'
    '<circle cx="20.2" cy="6.8" r="2.1" fill="#93c5fd"/></svg>'
)

# Colours here work on both the light and the dark theme.
CSS = """
<style>
.pysv-banner {
  display: flex; align-items: center; gap: 14px; padding: 14px 20px; margin-bottom: 6px;
  border-radius: 14px; background: linear-gradient(100deg, #0f1d3d, #172b5c); color: #f8fafc;
}
.pysv-banner svg { flex: none; }
.pysv-banner .name { font-weight: 700; font-size: 1.3rem; letter-spacing: -.01em; line-height: 1.2; }
.pysv-banner .tag { color: #b4c2df; font-size: .92rem; }
.pysv-eyebrow {
  margin: 0 0 -.4rem; font-size: .76rem; font-weight: 650; letter-spacing: .07em;
  text-transform: uppercase; opacity: .7;
}
.pysv-table { width: 100%; border-collapse: collapse; font-size: .92rem; margin: .2rem 0 .6rem; }
.pysv-table th {
  text-align: left; font-weight: 600; font-size: .82rem; opacity: .75; padding: 8px 10px;
  border-bottom: 1px solid rgba(128, 128, 128, .35); white-space: nowrap;
}
.pysv-table td { padding: 8px 10px; border-bottom: 1px solid rgba(128, 128, 128, .2); vertical-align: middle; }
.pysv-table tr:last-child td { border-bottom: 0; }
.pysv-table .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.pysv-table .sym { font-weight: 700; display: inline-block; min-width: 1.9em; }
.pysv-table .sub { opacity: .72; font-size: .9em; }
.pysv-badge {
  display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .75rem; font-weight: 600;
  border: 1px solid rgba(128, 128, 128, .4); white-space: nowrap;
}
.pysv-badge.fitted { background: rgba(59, 130, 246, .14); border-color: rgba(59, 130, 246, .5); }
.pysv-footer { font-size: .84rem; opacity: .78; line-height: 1.55; }
.pysv-footer p { margin: 0 0 .4rem; }
section[data-testid="stSidebar"] h3 { font-size: 1.02rem; margin-top: .3rem; }
</style>
"""


def page_theme():
    """'dark' or 'light', as the visitor's Streamlit theme is now."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def esc(value):
    return html.escape(str(value))


def html_table(header, rows, numeric=()):
    """A small results table. Cells are escaped unless given as ('html', markup)."""
    def cell(value):
        return value[1] if isinstance(value, tuple) and value[0] == "html" else esc(value)

    head = "".join(f'<th class="{"num" if i in numeric else ""}">{esc(h)}</th>'
                   for i, h in enumerate(header))
    body = "".join(
        "<tr>" + "".join(f'<td class="{"num" if i in numeric else ""}">{cell(v)}</td>'
                         for i, v in enumerate(row)) + "</tr>"
        for row in rows)
    return f'<table class="pysv-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def show_html(markup):
    st.markdown(markup, unsafe_allow_html=True)


# ---------------------------------------------------------------- session ---

def store_run(summary, run_dir=None, uploaded_path=None, fixel_map=None, fit_options=None):
    """Keep a finished fit; new fits also reset the plot styles."""
    state = st.session_state
    new_fit = run_dir is not None
    state["summary"] = summary
    if new_fit:
        state["run_dir"] = str(run_dir)
        state["uploaded_path"] = str(uploaded_path)
        state["fixel_map"] = fixel_map
        state["fit_options"] = fit_options
    state["fit_version"] = state.get("fit_version", 0) + 1
    state.pop("pdf_bytes", None)
    state.pop("fit_error", None)
    for key in list(state):
        if key.startswith("preset_") or (new_fit and key.startswith("plot_")):
            del state[key]


def clear_run():
    for key in ("summary", "run_dir", "uploaded_path", "fixel_map", "fit_options",
                "pdf_bytes", "fit_error", "pdf_signature", "open_tab"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith(("plot_", "preset_")):
            del st.session_state[key]


# ---------------------------------------------------------------- sidebar ---

def sidebar_settings():
    elnames = list(backend.orb.elname)
    with st.sidebar:
        st.markdown("### 1 · Data")
        source = st.radio(
            "Source of the data", ["sample", "upload"],
            format_func={"sample": "Sample dataset", "upload": "Upload a file"}.get,
            horizontal=True, key="source", label_visibility="collapsed")
        sample_key = upload = None
        if source == "sample":
            sample_key = st.selectbox(
                "Sample dataset", list(SAMPLE_LABELS), format_func=SAMPLE_LABELS.get,
                key="sample_key",
                help="The synthetic example is a made-up binary with positions, velocities and "
                     "known answers: a good first try.")
        else:
            upload = st.file_uploader(
                "Data file", type=["inp", "csv", "txt"], key="upload",
                help=".inp is the classic orbit format; .csv and .txt files are comma-separated, "
                     "with an instrument or source label on each row. A file may hold positions, "
                     "radial velocities, or both.")
            if EXAMPLE_FILE.exists():
                st.download_button(
                    "Download the example file", EXAMPLE_FILE.read_bytes(),
                    file_name=EXAMPLE_FILE.name, icon=":material/download:", type="tertiary")

        with st.form("fit_settings", border=False):
            st.markdown("### 2 · Elements to fit")
            st.caption("Ticked elements are fitted; unticked ones stay at the value in your file.")
            for name in elnames:
                st.checkbox(f"**{SYMBOLS.get(name, name)}** · {ELEMENT_SHORT_LABELS.get(name, '')}",
                            value=True, key=f"fit_{name}")
            st.caption("No radial velocities in your file? Untick K₁, K₂ and V₀: there is "
                       "nothing to measure them with.")

            st.markdown("### 3 · Options")
            st.radio(
                "Fitting method", ["bounded", "lm"],
                format_func={"bounded": "Bounded (recommended)", "lm": "Levenberg–Marquardt"}.get,
                captions=["Keeps 0 ≤ e < 1, 0° ≤ i ≤ 180°, P, a > 0 and K₁, K₂ ≥ 0 throughout "
                          "the fit.", "No limits on the elements, as in version 1.0."],
                key="fit_method")
            st.radio(
                "Position angles", ["file", "no"],
                format_func={"file": "Precess to J2000.0", "no": "Use them as given"}.get,
                captions=["Needs RA and Dec in the file; skipped if the file says Precess: no.",
                          "For angles already referred to J2000.0."],
                key="precess_choice")
            run = st.form_submit_button("Run fit", type="primary", icon=":material/play_arrow:",
                                        width="stretch")

        with st.expander("What do P, T, e, a… mean?"):
            st.markdown("\n".join(
                f"- **{SYMBOLS.get(n, n)}**, {ELEMENT_FULL_NAMES.get(n, n).lower()}: "
                f"{ELEMENT_GLOSSARY.get(n, '')}" for n in elnames))

    return {
        "run": run,
        "source": source,
        "sample_key": sample_key,
        "upload": upload,
        "fixel_map": {n: 1 if st.session_state.get(f"fit_{n}", True) else 0 for n in elnames},
        "fit_method": st.session_state.get("fit_method", "bounded"),
        "precess": False if st.session_state.get("precess_choice") == "no" else None,
    }


def run_new_fit(settings):
    def fail(message, details=None):
        st.session_state["fit_error"] = {"message": message, "details": details}

    st.session_state.pop("fit_error", None)
    if settings["source"] == "upload" and settings["upload"] is None:
        return fail("Choose a file to upload, or switch to a sample dataset.")
    if not any(settings["fixel_map"].values()):
        return fail("Tick at least one element to fit.")

    run_dir = Path(tempfile.mkdtemp(prefix="pysvorbit_"))
    try:
        if settings["source"] == "sample":
            source = EXAMPLES_DIR / SAMPLE_FILES[settings["sample_key"]]
            uploaded_path = run_dir / source.name
            shutil.copy2(source, uploaded_path)
        else:
            upload = settings["upload"]
            name = secure_filename(upload.name) or "data" + Path(upload.name).suffix.lower()
            uploaded_path = run_dir / name
            uploaded_path.write_bytes(upload.getbuffer())
        fit_options = {"fit_method": settings["fit_method"], "precess": settings["precess"]}
        with st.spinner("Fitting the orbit…"):
            summary = run_fit_to_dir(run_dir=run_dir, uploaded_path=uploaded_path,
                                     fixel_map=settings["fixel_map"], point_filter=None,
                                     **fit_options)
    except Exception as exc:
        shutil.rmtree(run_dir, ignore_errors=True)
        clear_run()          # do not leave the results of an earlier dataset on show
        return fail(str(exc), traceback.format_exc())
    store_run(summary, run_dir, uploaded_path, settings["fixel_map"], fit_options)
    st.session_state["open_tab"] = "Overview"


# ------------------------------------------------------------------ pages ---

def banner():
    show_html(
        f'<div class="pysv-banner">{LOGO_SVG}<div><div class="name">PySVOrbit</div>'
        '<div class="tag">Orbits of visual and spectroscopic binary stars</div></div></div>')


def render_fit_error(error):
    with st.container(border=True):
        st.error(f"**The fit did not run.** {error['message']}", icon=":material/error:")
        st.markdown(
            "**Common causes to check**\n"
            "- Not enough data points for the number of elements ticked as fitted. "
            "Try fixing more elements.\n"
            "- The header lines (`Object`, `RA`, `Dec`, `Parallax`) are not laid out the way the "
            "file type expects. Compare with the example file.\n"
            "- A data row is missing a column, or uses commas where the file type does not "
            "expect them (or the other way round).\n"
            "- Numbers use a comma as the decimal separator (`12,34`) instead of a full stop "
            "(`12.34`).")
        if error.get("details"):
            with st.expander("Technical details (for debugging)"):
                st.code(error["details"], language=None)


def render_welcome():
    left, right = st.columns([3, 2], gap="large")
    with left:
        show_html('<p class="pysv-eyebrow">New fit</p>')
        st.markdown("## Fit a binary-star orbit")
        st.markdown(
            "Fit positions on the sky (visual or interferometric astrometry), radial velocities, "
            "or both together. You get the orbital elements with their uncertainties and "
            "interactive plots and, when both kinds of data are present, the masses and orbital "
            "parallax.")
        with st.container(border=True):
            st.markdown("#### How to start")
            st.markdown(
                "1. **Choose your data** in the sidebar: a sample dataset, or your own file.\n"
                "2. **Tick the elements to fit.** The others stay at the values in your file.\n"
                "3. **Press Run fit.** Most fits take a few seconds.")
            st.caption("On a phone, open the sidebar with the arrow at the top left.")
        st.info("New here? Run the **Synthetic example** first: a made-up binary with known answers.",
                icon=":material/lightbulb:")
    with right:
        with st.container(border=True):
            st.markdown("#### What you will get")
            st.markdown(
                "- The best-fit orbital elements, each with its uncertainty (± 1σ).\n"
                "- Interactive orbit and velocity plots, with the residuals: how far the fit "
                "misses each point.\n"
                "- With velocities of both stars and astrometry: the masses, orbital parallax and "
                "distance measured by the fit itself.\n"
                "- With a parallax in the file: the masses of the two stars in solar masses.\n"
                "- A results file (CSV) and a PDF report to download.")
        with st.expander("What is a “fit”, exactly?"):
            st.markdown(
                "The tool starts from the elements in your file and adjusts the ticked ones, step "
                "by step, until the predicted orbit matches your observations as closely as "
                "possible. This is called **least-squares fitting**.\n\n"
                "The **error** on each element shows how tightly the data pin it down. A small "
                "error means the data constrain it well; a large one means it is only loosely "
                "determined, often because there are few observations or they are unevenly spread "
                "around the orbit.")


# ------------------------------------------------------------- the plots ---

def mark_styled(index, prop):
    """Remember which marker properties the visitor changed for a plot."""
    changed = set(st.session_state.get(f"plot_changed_{index}", ()))
    changed.add(prop)
    st.session_state[f"plot_changed_{index}"] = changed


def reset_style(index):
    st.session_state[f"plot_changed_{index}"] = set()
    st.session_state[f"plot_colour_{index}"] = DEFAULT_MARKER["colour"]
    st.session_state[f"plot_size_{index}"] = DEFAULT_MARKER["size"]
    st.session_state[f"plot_symbol_{index}"] = DEFAULT_MARKER["symbol"]


def styled_figure(item, index):
    """The figure as a dict, in the light theme, with the visitor's marker style."""
    fig = json.loads(item["fig_json"])
    changed = st.session_state.get(f"plot_changed_{index}", set())
    if changed:
        values = {"colour": ("color", st.session_state.get(f"plot_colour_{index}")),
                  "size": ("size", st.session_state.get(f"plot_size_{index}")),
                  "symbol": ("symbol", st.session_state.get(f"plot_symbol_{index}"))}
        for trace in fig.get("data", []):
            meta = trace.get("meta")
            editable = not (isinstance(meta, dict) and meta.get("marker_editable") is False)
            if "markers" in (trace.get("mode") or "") and editable:
                marker = trace.setdefault("marker", {})
                for prop in changed:
                    key, value = values[prop]
                    if value is not None:
                        marker[key] = value
    return fig


def style_signature(figs):
    return tuple(
        (tuple(sorted(st.session_state.get(f"plot_changed_{i}", ()))),
         st.session_state.get(f"plot_colour_{i}"), st.session_state.get(f"plot_size_{i}"),
         st.session_state.get(f"plot_symbol_{i}"))
        for i in range(len(figs)))


def plot_card(index, item, theme):
    heading, description, _ = PLOT_INFO.get(item.get("title"), (item.get("title", "Plot"), "", False))
    with st.container(border=True):
        st.markdown(f"**{heading}**")
        if description:
            st.caption(description)
        with st.popover("Marker style", icon=":material/palette:"):
            for prop, default in DEFAULT_MARKER.items():
                st.session_state.setdefault(f"plot_{prop}_{index}", default)
            st.color_picker("Colour", key=f"plot_colour_{index}",
                            on_change=mark_styled, args=(index, "colour"))
            st.slider("Size", 3, 18, key=f"plot_size_{index}",
                      on_change=mark_styled, args=(index, "size"))
            st.selectbox("Symbol", MARKER_SYMBOLS, key=f"plot_symbol_{index}",
                         on_change=mark_styled, args=(index, "symbol"))
            st.button("Reset", key=f"plot_reset_{index}", on_click=reset_style, args=(index,))
        fig = themed_figure(styled_figure(item, index), theme)
        # A vertical toolbar in the right margin keeps clear of the legend.
        fig["layout"]["modebar"] = {"orientation": "v"}
        fig["layout"]["margin"] = {**fig["layout"].get("margin", {}), "r": 56}
        file_stem = "pysvorbit_" + "".join(c if c.isalnum() else "_" for c in heading.lower()).strip("_")
        st.plotly_chart(
            go.Figure(fig), theme=None, width="stretch",
            key=f"chart_{st.session_state.get('fit_version', 0)}_{index}_{theme}",
            config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    "toImageButtonOptions": {"format": "png", "scale": 2, "filename": file_stem}})


def render_plots(summary):
    figs = summary.get("plotly_figs") or []
    if not figs:
        st.info("No plots were made for this fit. This usually means the dataset has no positions "
                "or velocities, or the plots could not be built.")
        return
    st.caption("Drag across a plot to zoom in and double-click to zoom out again. Click a legend "
               "entry to hide or show it. The toolbar on the right of each plot pans, zooms and "
               "saves it as an image.")
    theme = page_theme()
    pending = []

    def flush():
        if pending:
            columns = st.columns(2, gap="medium")
            for column, (i, it) in zip(columns, pending):
                with column:
                    plot_card(i, it, theme)
            pending.clear()

    for index, item in enumerate(figs):
        wide = PLOT_INFO.get(item.get("title"), ("", "", False))[2]
        if wide:
            flush()
            plot_card(index, item, theme)
        else:
            pending.append((index, item))
            if len(pending) == 2:
                flush()
    flush()


# --------------------------------------------------------------- overview ---

def render_overview(summary):
    stats = summary.get("stats") or {}
    elements = summary.get("elements") or []
    fit_derived = summary.get("fit_derived") or []
    derived = summary.get("derived") or {}
    npos, nrv1, nrv2 = (int(stats.get(k, 0) or 0) for k in ("npos", "nrv1", "nrv2"))

    left, right = st.columns([7, 5], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("#### Orbital elements")
            st.caption("Best-fit values with 1σ errors. Each value is rounded to match its error "
                       "(given to two significant figures).")
            rows = []
            for row in elements:
                fitted = row.get("fit") == 1
                value, error = value_error(row["value"], row.get("err") if fitted else None)
                name = row["name"]
                rows.append([
                    ("html", f'<span class="sym">{esc(SYMBOLS.get(name, name))}</span> '
                             f'<span class="sub">{esc(ELEMENT_FULL_NAMES.get(name, ""))}</span>'),
                    value, error if fitted and error else "—",
                    (row.get("unit") or "").replace('"', "″"),
                    ("html", '<span class="pysv-badge fitted">Fitted</span>' if fitted
                     else '<span class="pysv-badge">Fixed</span>'),
                ])
            show_html(html_table(["Element", "Value", "± 1σ", "Unit", "Status"], rows, numeric=(1, 2)))
            with st.expander("What do these elements mean?"):
                st.markdown("\n".join(
                    f"- **{SYMBOLS.get(r['name'], r['name'])}**: {ELEMENT_GLOSSARY[r['name']]}"
                    for r in elements if r["name"] in ELEMENT_GLOSSARY))

        if npos or nrv1 or nrv2:
            with st.container(border=True):
                st.markdown("#### Fit quality")
                st.caption("A reduced χ² close to 1 means the fit matches the data about as well "
                           "as the quoted errors predict. RMS is the typical miss, in real units.")
                rows = []
                if npos:
                    rows += [["Position angle θ", npos, f"{stats.get('chi2n_theta', 0):.3g}",
                              f"{stats.get('rms_theta', 0):.3g}°"],
                             ["Separation ρ", npos, f"{stats.get('chi2n_rho', 0):.3g}",
                              f"{stats.get('rms_rho', 0):.3g}″"]]
                if nrv1:
                    rows.append(["Velocity, primary", nrv1, f"{stats.get('chi2n_rv1', 0):.3g}",
                                 f"{stats.get('rms_rv1', 0):.3g} km/s"])
                if nrv2:
                    rows.append(["Velocity, secondary", nrv2, f"{stats.get('chi2n_rv2', 0):.3g}",
                                 f"{stats.get('rms_rv2', 0):.3g} km/s"])
                show_html(html_table(["Data", "N", "Reduced χ²", "RMS"], rows, numeric=(1, 2, 3)))
                with st.expander("How do I tell if this is a good fit?"):
                    st.markdown(
                        "Values of **reduced χ²** close to **1** mean the fit matches your data "
                        "about as well as your quoted errors predict. Much **larger than 1** "
                        "usually means the model does not quite match the data, or the errors are "
                        "too small; much **smaller than 1** usually means the errors are too "
                        "large.\n\nThe **RMS** (root-mean-square residual) tells you, in real "
                        "units, how far the fit typically misses each point. The plots show where "
                        "the misses are.")

    with right:
        if fit_derived:
            with st.container(border=True):
                st.markdown("#### Masses and orbital parallax from the fit")
                st.caption("The two velocity amplitudes give the size of the orbit in kilometres "
                           "and the astrometry gives it in arcseconds, so together they measure "
                           "the parallax without assuming one. Errors are 1σ, from random draws "
                           "from the full covariance of the fit.")
                rows = [[FIT_DERIVED_LABELS.get(r.get("key"), r.get("label", "")), r.get("value", ""),
                         r.get("error") or "—"] for r in fit_derived]
                show_html(html_table(["Quantity", "Value", "± 1σ"], rows, numeric=(1, 2)))

        with st.container(border=True):
            st.markdown("#### Masses from the parallax")
            st.caption("From the parallax in your file (or a value you enter below) and Kepler’s "
                       "third law.")
            for warning in derived.get("warnings", []):
                st.warning(warning, icon=":material/warning:")
            rows = []
            for key, label in PARALLAX_DERIVED_LABELS.items():
                if isinstance(derived.get(key), (int, float)):
                    shown = label + (" · entered" if derived.get("override_key") == key else "")
                    rows.append([shown, f"{derived[key]:.4g}"])
            if rows:
                show_html(html_table(["Quantity", "Value"], rows, numeric=(1,)))
            else:
                st.caption("Not available for this fit.")
            render_recalculate(summary)


def render_recalculate(summary):
    derived = summary.get("derived") or {}
    with st.expander("Know one of these instead? Enter it to work out the rest",
                     icon=":material/tune:", expanded=bool(derived.get("override_key"))):
        st.caption("Parallax, distance, physical size (a in AU), total mass and the individual "
                   "masses are linked by the same physics. If you do not have (or do not trust) "
                   "the parallax but know, say, the primary’s mass from its spectral type, enter "
                   "that instead and the rest is worked out from it.")
        with st.form("recalculate", border=False):
            key = st.selectbox(
                "Quantity you know", [""] + list(DERIVED_QUANTITY_LABELS),
                format_func=lambda k: ("Use the parallax from the file" if not k
                                       else PARALLAX_DERIVED_LABELS.get(k, DERIVED_QUANTITY_LABELS[k])),
                key="recompute_key")
            value = st.number_input("Its value", min_value=0.0, value=None, step=0.1,
                                           format="%.6g", placeholder="Value", key="recompute_value")
            submitted = st.form_submit_button("Recalculate", icon=":material/calculate:")
    if not submitted:
        return
    if key and not value:
        st.warning("Enter a positive value for that quantity.")
        return
    updated = dict(summary)
    updated["derived"] = compute_derived(summary.get("elements", []), summary.get("stats", {}),
                                         key or None, value if key else None)
    st.session_state["summary"] = updated
    st.session_state.pop("pdf_bytes", None)
    st.rerun()


# ------------------------------------------------------------ data points ---

def points_frame(key, rows, stats, preset):
    """The observations of one kind as an editable table, indexed by file row."""
    records = []
    for row in rows:
        used = row.get("included", True) if preset is None else preset
        if key == "pos":
            rms_t, rms_r = stats.get("rms_theta") or 0, stats.get("rms_rho") or 0
            outlier = (rms_t and abs(row["dtheta"]) > 3 * rms_t) or (rms_r and abs(row["drho"]) > 3 * rms_r)
            records.append({"Use": used, "Flip 180°": bool(row.get("flipped")),
                            "Epoch": row["epoch"], "θ (°)": row["theta"], "ρ (″)": row["rho"],
                            "Error (″)": row["err"], "Source": row.get("source", ""),
                            "Δθ (°)": row["dtheta"], "Δρ (″)": row["drho"],
                            "Note": "⚠ > 3× RMS" if outlier else ""})
        else:
            rms = stats.get(f"rms_{key}") or 0
            outlier = rms and abs(row["drv"]) > 3 * rms
            records.append({"Use": used, "Epoch": row["epoch"], "RV (km/s)": row["rv"],
                            "Error (km/s)": row["err"], "Source": row.get("source", ""),
                            "ΔRV (km/s)": row["drv"], "Note": "⚠ > 3× RMS" if outlier else ""})
    return pd.DataFrame(records, index=[row["idx"] for row in rows])


def render_data_points(summary):
    tables = summary.get("point_tables") or {}
    stats = summary.get("stats") or {}
    version = st.session_state.get("fit_version", 0)
    st.info("Untick points to leave them out, and tick **Flip 180°** to turn a position angle round. "
            "Then press **Refit**. Points marked ⚠ miss the fit by more than 3 times the typical "
            "(RMS) residual: worth a look, but not necessarily wrong.", icon=":material/info:")

    selections, flips, total = {}, set(), 0
    for key, title in (("pos", "Positions"), ("rv1", "Velocities, primary"),
                       ("rv2", "Velocities, secondary")):
        rows = tables.get(key) or []
        if not rows:
            continue
        total += len(rows)
        with st.container(border=True):
            head, all_col, none_col = st.columns([6, 1.3, 1.3], vertical_alignment="center")
            head.markdown(f"**{title}** · {len(rows)}")
            for column, label, value in ((all_col, "Select all", True), (none_col, "Select none", False)):
                if column.button(label, key=f"{label}_{key}", width="stretch"):
                    st.session_state[f"preset_{key}"] = value
                    st.session_state[f"preset_rev_{key}"] = st.session_state.get(f"preset_rev_{key}", 0) + 1
                    st.rerun()
            frame = points_frame(key, rows, stats, st.session_state.get(f"preset_{key}"))
            config = {c: st.column_config.NumberColumn(c, format="%.4f") for c in frame.columns
                      if frame[c].dtype.kind == "f"}
            config.update({
                "Use": st.column_config.CheckboxColumn("Use", help="Untick to leave this point out"),
                "Flip 180°": st.column_config.CheckboxColumn(
                    "Flip 180°", help="Turn this position angle round by 180°"),
                "Error (″)": st.column_config.NumberColumn("Error (″)", format="%.4g"),
                "Error (km/s)": st.column_config.NumberColumn("Error (km/s)", format="%.4g"),
            })
            edited = st.data_editor(
                frame, key=f"editor_{key}_{version}_{st.session_state.get(f'preset_rev_{key}', 0)}",
                hide_index=True, width="stretch", column_config=config,
                disabled=[c for c in frame.columns if c not in ("Use", "Flip 180°")])
            selections[key] = [int(i) for i in edited.index[edited["Use"].astype(bool)]]
            if key == "pos":
                flips = {int(i) for i in edited.index[edited["Flip 180°"].astype(bool)]}

    used = sum(len(v) for v in selections.values())
    note, action = st.columns([3, 2], vertical_alignment="center")
    note.caption(f"{used} of {total} points selected"
                 + (f" ({total - used} left out)." if used < total else "."))
    if action.button("Refit with the selected points", type="primary", icon=":material/refresh:",
                     width="stretch", key="refit"):
        refit(selections, flips)


def refit(selections, flips):
    if not any(selections.values()):
        st.warning("Select at least one observation before refitting.")
        return
    try:
        with st.spinner("Refitting with the selected points…"):
            summary = run_fit_to_dir(
                run_dir=Path(st.session_state["run_dir"]),
                uploaded_path=Path(st.session_state["uploaded_path"]),
                fixel_map=st.session_state["fixel_map"],
                point_filter=selections,
                flipped_positions=sorted(flips),
                **(st.session_state.get("fit_options") or {}))
    except Exception as exc:
        st.error(f"**The refit did not run.** {exc}", icon=":material/error:")
        with st.expander("Technical details (for debugging)"):
            st.code(traceback.format_exc(), language=None)
        return
    store_run(summary)
    st.session_state["open_tab"] = "Data points"
    st.rerun()


# ----------------------------------------------------------------- results ---

def make_pdf(summary):
    figs = [{"title": PLOT_INFO.get(item.get("title"), (item.get("title", ""),))[0],
             "fig_json": json.dumps(styled_figure(item, i))}
            for i, item in enumerate(summary.get("plotly_figs") or [])]
    run_dir = Path(st.session_state["run_dir"])
    return build_report_pdf(summary, figs, run_dir, summary.get("run_id", "pysvorbit"),
                            point_tables=summary.get("point_tables"))


def render_results(summary):
    stats = summary.get("stats") or {}
    run_dir = Path(st.session_state["run_dir"])
    figs = summary.get("plotly_figs") or []

    signature = style_signature(figs)
    if st.session_state.get("pdf_signature") != signature:
        st.session_state["pdf_signature"] = signature
        st.session_state.pop("pdf_bytes", None)

    show_html('<p class="pysv-eyebrow">Fit results</p>')
    st.markdown(f"## {stats.get('name') or 'Your binary star'}")
    badges = []
    if stats.get("fit_method"):
        badges.append(":blue-badge[Bounded fit]" if stats["fit_method"] == "bounded"
                      else ":blue-badge[Levenberg–Marquardt fit]")
    if stats.get("npos"):
        text = "Position angles as given"
        if stats.get("precessed"):
            text = "Position angles precessed to J2000.0"
            if stats.get("precession_range"):
                low, high = stats["precession_range"]
                text += f" ({low:.3f}° to {high:.3f}°)"
        badges.append(f":gray-badge[{text}]")
    badges.append(f":gray-badge[Run {str(summary.get('run_id', '')).removeprefix('pysvorbit_')}]")
    st.markdown(" ".join(badges))

    with st.container(horizontal=True, gap="small"):
        output_csv = summary.get("output_csv")
        csv_path = run_dir / output_csv if output_csv else None
        if "pdf_bytes" in st.session_state:
            st.download_button("Download the PDF report", st.session_state["pdf_bytes"],
                               file_name=f"{summary.get('run_id', 'pysvorbit')}_report.pdf",
                               mime="application/pdf", type="primary", icon=":material/download:")
        elif st.button("PDF report", type="primary", icon=":material/picture_as_pdf:",
                       help="Prepare the report; then download it"):
            try:
                with st.spinner("Preparing the PDF report…"):
                    st.session_state["pdf_bytes"] = make_pdf(summary)
                st.rerun()
            except Exception:
                st.error("Sorry, the PDF report could not be made.")
                st.code(traceback.format_exc(), language=None)
        if csv_path and csv_path.exists():
            st.download_button("Results (CSV)", csv_path.read_bytes(), file_name=csv_path.name,
                               icon=":material/table:")
        if st.button("New fit", icon=":material/add:"):
            clear_run()
            st.rerun()

    npos, nrv1, nrv2 = (int(stats.get(k, 0) or 0) for k in ("npos", "nrv1", "nrv2"))
    metrics = st.columns(4)
    metrics[0].metric("Positions", npos, border=True)
    metrics[1].metric("Velocities", f"{nrv1} + {nrv2}", border=True,
                      help="Radial velocities of the primary + the secondary")
    metrics[2].metric("Total χ²", f"{stats.get('chi2', 0) or 0:.4g}", border=True,
                      help="How far the fit is from the data, in units of the quoted errors")
    parallax = stats.get("parallax") or 0
    metrics[3].metric("Parallax in the file", f"{parallax:.4g} mas" if parallax else "not given",
                      border=True)

    balance = stats.get("balance")
    if balance:
        st.warning(
            f"**The two kinds of data disagree with their errors.** χ²/N is "
            f"{balance['astrometry']:.2f} for the astrometry ({balance['n_astrometry']} residuals) "
            f"and {balance['velocities']:.2f} for the velocities ({balance['n_velocities']}), so "
            "their relative weights in this fit may be wrong. Check the errors; if they cannot be "
            "improved, scale the errors of one kind until its χ²/N is close to 1, and fit again.",
            icon=":material/warning:")

    tab_names = ["Overview", "Plots", "Data points"]
    opening = st.session_state.pop("open_tab", None)
    overview, plots, data = st.tabs(tab_names, default=opening if opening in tab_names else None)
    with overview:
        render_overview(summary)
    with plots:
        render_plots(summary)
    with data:
        render_data_points(summary)


def footer():
    st.divider()
    show_html(
        '<div class="pysv-footer"><p>Python implementation of Tokovinin’s original OrbitX code. '
        "This version, enhanced by <b>Prof. Mashhoor Al-Wardat</b> and <b>Dr. Mohammed Hussin "
        "Talafha</b>, analyses the orbits of visual binaries (VB) using data from the 4th Catalogue "
        "of Interferometric Measurements or the SOAR telescope, spectroscopic binaries (SB) using "
        "SB9 catalogue data, or any binary system with both interferometric and spectroscopic "
        f'measurements.</p><p><a href="{REPO_URL}" target="_blank">Source code</a> · '
        f'<a href="{REPO_URL}/issues" target="_blank">Report a problem</a></p></div>')


def main():
    st.set_page_config(
        page_title="PySVOrbit · Binary-star orbit fitting",
        page_icon=str(ICON) if ICON.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "Get help": f"{REPO_URL}#readme",
            "Report a bug": f"{REPO_URL}/issues",
            "About": "**PySVOrbit** fits the orbits of visual and spectroscopic binary stars. "
                     f"Source code and documentation: {REPO_URL}",
        },
    )
    show_html(CSS)
    banner()
    settings = sidebar_settings()
    if settings["run"]:
        run_new_fit(settings)
    if st.session_state.get("fit_error"):
        render_fit_error(st.session_state["fit_error"])
    if st.session_state.get("summary") and st.session_state.get("run_dir"):
        try:
            render_results(st.session_state["summary"])
        except Exception:
            st.error("Could not display the results of this fit.")
            st.code(traceback.format_exc(), language=None)
    else:
        render_welcome()
    footer()


main()
