# PySVOrbit

**A Python package for combined spectroscopic and visual orbit fitting for
binary stars.**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21830265.svg)](https://doi.org/10.5281/zenodo.21830265)
[![Tests](https://github.com/mtalafha90/PySVOrbit/actions/workflows/tests.yml/badge.svg)](https://github.com/mtalafha90/PySVOrbit/actions/workflows/tests.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

PySVOrbit determines the Keplerian orbits of binary stars from relative
astrometry and radial-velocity measurements. The two kinds of observation
may be fitted jointly or on their own, by weighted non-linear least
squares, and the dynamical masses that follow from the solution are derived
along with their uncertainties.

An interactive version runs in the browser at
**<https://pysvorbit.onrender.com/>** — no installation required.

## What it does

- **Three fitting modes**: visual-only, spectroscopic-only, or a combined
  solution using both data types at once.
- **Weighted least squares**: each observation contributes according to its
  own measurement error, and the parameter uncertainties come from the
  resulting covariance matrix. By default the fit is bounded, so the orbit
  stays physical throughout (0 ≤ e < 1, 0° ≤ i ≤ 180°, P, a > 0, K1, K2 ≥ 0);
  the unbounded Levenberg–Marquardt fit of version 1.0 remains available.
- **Orbital parallax and masses from the fit**: for a double-lined binary
  with astrometry, the velocity amplitudes and the angular orbit together
  give the orbital parallax, the distance and the component masses, with
  uncertainties drawn from the full covariance matrix.
- **Derived masses from a known parallax**: total and individual dynamical
  masses, with parallax, distance and physical semi-major axis all linked
  and solvable from any one known quantity.
- **Precession**: position angles are referred to the equinox J2000.0 by
  default.
- **Multiple instruments**: radial velocities from different spectrographs
  are combined by fitting a zero-point offset per instrument alongside the
  orbital elements.
- **Interactive refitting**: individual observations can be excluded and
  the fit re-run without editing the input file.
- **Publication outputs**: plots of the orbit, the radial velocities against
  time and phase, and the residuals of every kind of observation, a results
  table, and a PDF report.

## Installation

Python 3.10 or newer is required. PySVOrbit now uses standard Python package
metadata in `pyproject.toml`, so the numerical library can be installed directly
from a checkout:

```bash
git clone https://github.com/mtalafha90/PySVOrbit.git
cd PySVOrbit
python -m venv .venv
source .venv/bin/activate
pip install .
```

For the browser interface and PDF/report dependencies, install the optional web
extra instead:

```bash
pip install ".[web]"
```

The historical `requirements.txt` is retained for deployment compatibility,
but `pyproject.toml` is the package metadata used by `pip install .`.

## Usage

### Web interface

```bash
python app.py
```

Then open <http://127.0.0.1:8000>, choose one of the sample datasets or
upload your own file, tick the elements to fit and press **Run fit**. The
results page has three tabs: an overview (elements, fit quality, masses), the
interactive plots, and the data points, where observations can be left out or
flipped by 180° before fitting again. The pages follow the light or dark
setting of your device; the button at the top right switches between them.

The same interface is available in Streamlit (version 1.68 or newer), with
the settings in the sidebar:

```bash
pip install "streamlit>=1.68"
streamlit run streamlit_app.py
```

The sample datasets are in `static/examples/`; two of them are:

| File | Description |
| --- | --- |
| `example_visual_binary.inp` | Synthetic visual binary with known elements |
| `GL765_Test1.inp` | Combined visual and spectroscopic data for GL 765.2 |

### Scripted use

The fitting engine can be driven directly, which is the route to take for
batch work or for reproducing a published solution:

```python
import pysvorbit

pysvorbit.readinp("static/examples/GL765_Test1.inp")
pysvorbit.fitorb()                     # bounded fit; method="lm" for version 1.0's

for name, value, error in zip(pysvorbit.orb.elname,
                              pysvorbit.orb.el,
                              pysvorbit.orb.elerr):
    print(f"{name:>6} = {value:12.6f} +/- {error:.6f}")

# Masses, orbital parallax and distance, each with a 1-sigma uncertainty
derived = pysvorbit.derived_quantities()
print(derived["parallax_orbital_mas"])  # {'value': ..., 'mean': ..., 'error': ...}

pysvorbit.orbsave()   # writes <name>_output.csv to the working directory
pysvorbit.orbplot(ps=True)   # and <name>_POS.png, _RV_time.png, ... alongside
```

A bounded fit also accepts your own limits on any element, for example
`pysvorbit.fitorb(ranges={"P": (10, 13), "a": (0.1, 0.3)})`. The starting
value must lie inside the range you give.

The legacy `import backend` interface remains available for backward
compatibility. The public `pysvorbit` module is a thin facade over that same
engine, so both names operate on the same module-level orbit object. One fit is
therefore in progress at any one time: call `readinp()` again to start a new
system, and do not run fits concurrently in the same process.

## Input formats

Two formats are accepted, both documented by the bundled examples.

**`.inp`** — the classical fixed-format file. Orbital elements may be held
fixed during the fit by prefixing the element name with an asterisk, for
example `*e 0.0` to force a circular orbit.

**Input validation and unit handling (November 2026):** You can explicitly
specify `Period_Unit: years` or `Period_Unit: days` in an `.inp` file.
If omitted, the unit is inferred from the periastron time `T`: ordinary
year epochs imply years, whereas MJD/JD epochs imply days. Periods greater
than 200 are **not** automatically days when `T` is known. The reader
accepts observation dates as years, MJD, or full JD and converts them to
the scale of `T`. Year epochs are interpreted as Besselian years, with
B1900.0 = JD 2415020.31352. This numerical conversion does not apply
heliocentric, barycentric, or UTC/TT time-scale corrections; reconcile
those at the source when required. The web interfaces respect `*K1`/`*K2` etc. in the
file even if a checkbox is selected; velocity parameters without the
corresponding velocity observations are always held fixed.

Fitting stops with an actionable error if the input has nonpositive
uncertainties, an impossible initial `P`, `a` or `e`, duplicate RV rows,
or too few residuals for the number of free parameters. Input files
explicitly named `*_INCOMPLETE.inp` are never fitted. Duplicate RV
rows should be inspected and de-duplicated at the source; no source
measurements or 180-degree astrometric quadrants are silently edited.

**CSV** — a more flexible variant in which each radial-velocity row may
carry a source label in its final column, identifying the instrument it
came from.

In both formats, `RA` and `Dec` accept either decimal values (hours and
degrees) or sexagesimal, separated by spaces or colons — `12 34 33.1` and
`-45:30:00` are both understood. A decimal `RA` between 24 and 360 is read
as degrees, with a warning. A declination just south of the equator, such
as `-00:30:00`, keeps its sign (a fault in some older readers).

**Precession.** Position angles are measured from the north direction of
the date of observation. Unless told otherwise, PySVOrbit refers them to the
equinox J2000.0 with the standard first-order correction,
Δθ = 0.00557° sin α sec δ (2000 − t), using the `RA` and `Dec` in the
file. Add the line `Precess: no` to a file whose angles are already
referred to J2000.0 (or pass `precess=False` to `readinp`). Without `RA`
and `Dec` the angles are left as given, with a warning. The output file
records which choice was made.

## Notes on orbital fitting

- **Excluding individual data points**: the **Data points** tab of the
  results lists every position/RV1/RV2 observation with a tick box (rows
  more than 3× the fit's typical residual are marked). Untick any points and
  press "Refit with the selected points" to re-run the fit on just the
  remaining ones — no need to edit and re-upload the file. Excluded points stay
  visible (struck through) so they can be brought back later. If
  excluding points removes every observation from one instrument in a
  multi-instrument CSV, that instrument's `dV0` zero-point offset
  parameter is automatically dropped too.
- **Flipping a position by 180°**: in the Flask interface, the
  **Flip 180°** button beside a position reverses its position angle and
  refits; **Undo flip** restores the original angle. In the Streamlit
  interface, tick **Flip 180°** in the table of positions and refit. The
  choice is retained on subsequent refits, including for excluded
  observations; the uploaded input file is not changed.
- **Solving derived quantities from any known value**: parallax,
  distance, physical semi-major axis (AU), total mass, M1, and M2 are all
  linked by the same physics (parallax ↔ distance ↔ a(AU) ↔ M_total ↔
  M1/M2). By default the parallax from the uploaded file is the known
  starting point and everything else is derived from it, but the results
  page has a "Know one of these instead?" panel — enter any *one* of
  these quantities (e.g. a mass from spectral typing) and the rest are
  solved from it, without re-running the orbital fit. This only affects
  the derived quantities; it never changes the fitted orbital elements
  themselves.
- **Period units**: the orbital period `P` is in the unit of the epoch of
  periastron `T` — years for year epochs, days for MJD or JD epochs — or
  as declared with `Period_Unit:` (see above). Keep `P` and `T` in one
  consistent convention within an input file.
- **Bounded or Levenberg–Marquardt fitting**: the default bounded fit
  (SciPy's trust-region-reflective method) keeps P, a > 0, 0 ≤ e < 1,
  K1, K2 ≥ 0 and 0° ≤ i ≤ 180° throughout. The node Ω and the argument of
  periastron ω are periodic, so they are not bounded but reduced to
  [0°, 360°) after the fit. The unbounded Levenberg–Marquardt fit
  (`method="lm"`) can only refuse an unphysical step, and from a poor
  starting orbit it often stops against e = 0. In a test on GJ 765.2 with
  starting elements perturbed by 20%, the bounded fit found the solution
  in 45 of 50 trials, against 29 of 50 for Levenberg–Marquardt; at 40%, in
  33 against 17. `scripts/perturbation_experiment.py` reproduces this test.
  If an element ends at a limit, the fit says so: its uncertainty is then
  only a local approximation.
- **Orbital parallax**: in a combined fit, K1 + K2 fix the size of the
  relative orbit in kilometres and the astrometry fixes it in arcseconds,
  so the fit measures the parallax. Fitting (a, K1, K2) and deriving the
  parallax is equivalent to fitting (a, parallax, mass ratio). The
  uncertainties of the parallax and of the masses come from 200 000
  random draws from the full covariance matrix of the fit (seeded, so
  they repeat exactly). They are printed after the fit, written to the
  output file and shown in the web interfaces.
- **Plentiful data of one kind, sparse data of the other**: every
  measurement is weighted by its own quoted error, so, for example, many
  velocities and a few astrometric points each constrain the elements they
  are sensitive to, in proportion to their number and precision. This is
  right only if both kinds of error are realistic. The fit reports χ²/N for
  each kind of data and prints a note (shown on the results page too) when
  the astrometry and the velocities differ by more than a factor of 4; scale
  the errors of one kind until its
  χ²/N is close to 1, then fit again. Elements that only the sparse data
  constrain (for example a, Ω and i with poor astrometry) keep
  correspondingly large uncertainties.
- **Plots**: the orbit is drawn with north up and east to the left, with
  the lines of nodes and apsides, an arrow for the direction of motion,
  and marker sizes that grow with the precision of each measurement.
  Velocities are plotted against time in MJD and against phase from −0.1
  to 1.1, with the systemic velocity and its ±1σ range. Every residual
  plot has a symmetric scale, with dashed lines at ± the rms residual.
- **Combining RVs from multiple instruments**: for CSV uploads, each RV
  point carries a source/instrument label (the last column). If more than
  one distinct label is present, the fit automatically adds a `dV0_<source>`
  zero-point offset parameter per extra instrument (relative to one
  reference instrument), fitted simultaneously with the orbital elements.
  RV plots and the results table show these offsets; `.inp` uploads have no
  source labels, so this doesn't apply to them.

## Tests

```bash
pip install ".[test]"
pytest tests/ -v
```

The suite covers the Kepler solver, checked against its own defining
equation; the ephemeris, checked against cases with analytic answers; input
parsing, coordinates and precession; the derived masses and the orbital
parallax, checked against Kepler's third law and against linear error
propagation; the covariance estimate; the bounded and Levenberg–Marquardt
fits; the geometry of the plots; the web interface's options; and
end-to-end fits of both bundled examples.

Several are regression tests for faults found during review — the `*`
prefix that holds an element fixed, the error-weighted Jacobian used for
the covariance, and the finite-difference step for elements whose value is
zero — so those faults cannot silently return. The suite runs on every push
and pull request through GitHub Actions against Python 3.10, 3.11 and 3.12.

## Citation

If you use PySVOrbit in work that leads to a publication, please cite
**both** the archived software release and the accompanying paper.

The archived release is the citation that pins the exact version of the
code you ran; the repository continues to develop, so it should not be
cited in its place. Each release has its own DOI on Zenodo. The DOI
[10.5281/zenodo.21830265](https://doi.org/10.5281/zenodo.21830265) always
leads to the latest release, and its page lists the DOI of every version.

> Talafha, M. H. (2026).
> *PySVOrbit: A Python Package for Combined Spectroscopic and Visual Orbit
> Fitting for Binary Stars* (version 1.1.0). Zenodo.
> <https://doi.org/10.5281/zenodo.21830265>

```bibtex
@software{talafha_pysvorbit_software_2026,
  author    = {Talafha, Mohammed H.},
  title     = {{PySVOrbit}: A Python Package for Combined Spectroscopic
               and Visual Orbit Fitting for Binary Stars},
  version   = {1.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21830265},
  url       = {https://doi.org/10.5281/zenodo.21830265}
}

@article{alwardat_pysvorbit_paper_2026,
  author  = {Al-Wardat, Mashhoor A. and
             Talafha, Mohammed H. and
             Alshamsi, Shaikha N.},
  title   = {{PySVOrbit}: A Python Package for Combined Spectroscopic
             and Visual Orbit Fitting for Binary Stars},
  journal = {Astronomy \& Computing},
  year    = {2026},
  note    = {Submitted}
}
```

The file [`CITATION.cff`](CITATION.cff) carries the same information in
machine-readable form. GitHub reads it to populate the **Cite this
repository** panel in the sidebar, which will export the citation in
BibTeX or APA on request.

## Deployment

`render.yaml` configures the repository as a Render Blueprint: it builds
with `pip install -r requirements.txt && kaleido_get_chrome`, serves with
`gunicorn -w 2 -b 0.0.0.0:$PORT app:app`, and generates a
`FLASK_SECRET_KEY` automatically. In the Render dashboard choose
**New > Blueprint** and point it at this repository.

To serve it behind your own reverse proxy instead:

```bash
gunicorn -w 2 -b 127.0.0.1:8000 app:app
```

Uploaded orbits, plots, CSVs and PDF reports are written to a local `runs/`
directory. On Render's free and standard instances this disk is ephemeral —
wiped on redeploy or restart, and not shared between instances — so it
suits interactive single-instance use, but is not a permanent results
store.

### PDF report plots

The PDF report renders the same Plotly figures shown on the results page,
using [Kaleido](https://github.com/plotly/Kaleido), so the two match
exactly. This needs a headless Chrome, which Kaleido manages itself but
does not fetch on demand; the Render build step runs `kaleido_get_chrome`
once at deploy time. Run that command yourself once if you are working
locally and want matching plots. If it is skipped, or Chrome is
unavailable, the report falls back to Matplotlib plots rather than failing.
Set `KALEIDO_CHROME_PATH` to point at an existing Chrome or Chromium
executable instead of Kaleido's managed copy.

## Licence

Released under the MIT Licence — see [`LICENSE`](LICENSE) for the full
text. You may use, modify and redistribute the software, including in
commercial work, provided the copyright notice is retained.
