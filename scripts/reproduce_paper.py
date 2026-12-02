"""Reproduce the PySVOrbit numbers and figures quoted in the paper.

Everything comes from the example files in static/examples and the code as
it stands; the literature values used for comparison are typed in below,
each with its source.  Run from the repository root:

    python scripts/reproduce_paper.py [--out paper_numbers.json]
                                      [--figures paper_figures] [--repeats 7]

The fits use the package defaults (bounded fit, position angles precessed
to J2000.0) unless stated.  The comparison with orbitize!, ORVARA and
ExoSOFT in Appendix B uses the position angles as given, as those codes
were run on them.  Wall-clock times are medians of --repeats runs, with
plotting switched off; run nothing else on the machine while timing.
The perturbation experiment has a script of its own,
scripts/perturbation_experiment.py.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import scipy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend  # noqa: E402
from scripts.optimizer_diagnostics import run_diagnostics  # noqa: E402

EXAMPLES = ROOT / "static" / "examples"
GL765 = EXAMPLES / "GL765_Test1.inp"
NAMES = ["P", "T", "e", "a", "W", "w", "i", "K1", "K2", "V0"]

# Balega et al. (2007, A&A 464, 635), speckle-spectroscopic orbit of
# GJ 765.2; Omega and omega reduced modulo 180 deg as in the paper.
BALEGA = {"P": (11.919, 0.003), "T": (1993.150, 0.004), "e": (0.240, 0.003),
          "a": (0.189, 0.002), "W": (113.0, 0.6), "w": (70.0, 0.1), "i": (80.2, 0.2),
          "K1": (7.40, 0.09), "K2": (8.05, 0.08), "V0": (-3.73, 0.05),
          "M_total": (1.594, 0.028), "parallax": (31.0, 0.5)}
# Tokovinin et al. (2017, AJ 154, 110), SOAR speckle orbits; and the
# literature total masses and parallaxes quoted in Table A.1.
TOKOVININ = {
    "HIP53206": {"P": (14.95, 0.26), "T": (2003.60, 0.22), "e": (0.553, 0.032),
                 "a": (0.1875, 0.0056), "W": (109.3, 0.3), "w": (61.8, 2.3),
                 "i": (97.0, 0.5), "parallax": 24.0, "M_total": 2.13},
    "HIP51360": {"P": (15.59, 0.11), "T": (2011.79, 0.36), "e": (0.372, 0.032),
                 "a": (0.0984, 0.0021), "W": (277.0, 29.7), "w": (286.3, 24.7),
                 "i": (24.6, 6.9), "parallax": 11.3, "M_total": 2.71},
}
EXTRA = {"HIP53206": "HIP53206.inp", "HIP51360": "HIP51360.inp", "HD25811": "HD_New.inp"}


def quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def angle_diff(a, b, period=360.0):
    return (a - b + period / 2) % period - period / 2


# ---------------------------------------------------------------------------
# Fitting in the three modes
# ---------------------------------------------------------------------------
def fit(path=GL765, mode="combined", precess=None, method=None):
    """Read and fit; return a snapshot of the solution."""
    quiet(backend.readinp, str(path), precess=precess)
    start = backend.orb.el[:10].copy()
    if mode == "visual":
        backend.restrict_points(rv1_keep=[], rv2_keep=[])
        for name in ("K1", "K2", "V0"):
            backend.orb.fixel[NAMES.index(name)] = 0
    elif mode == "spectroscopic":
        backend.restrict_points(pos_keep=[])
        for name in ("a", "W", "i"):
            backend.orb.fixel[NAMES.index(name)] = 0
    t0 = time.perf_counter()
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        backend.fitorb(method=method)
    seconds = time.perf_counter() - t0
    obj = backend.orb.obj
    n = 2 * obj["npos"] + obj["nrv1"] + obj["nrv2"]
    free = int((backend.orb.fixel[:10] > 0).sum())
    cond = None
    for line in log.getvalue().splitlines():
        if line.startswith("JTJ condition number:"):
            cond = float(line.split(":")[1])
    return {
        "mode": mode, "precessed": bool(obj.get("precessed")),
        "method": obj.get("fit_method"),
        "elements": dict(zip(NAMES, map(float, backend.orb.el[:10]))),
        "errors": dict(zip(NAMES, map(float, backend.orb.elerr[:10]))),
        "fixed": [nm for k, nm in enumerate(NAMES) if backend.orb.fixel[k] == 0],
        "start": dict(zip(NAMES, map(float, start))),
        "chi2": float(obj["chi2"]), "n": int(n), "free": free,
        "reduced_chi2": float(obj["chi2"]) / (n - free),
        "counts": {"theta": obj["npos"], "rho": obj["npos"], "rv1": obj["nrv1"], "rv2": obj["nrv2"]},
        "weighted_rms": dict(zip(["theta_deg", "rho_arcsec", "rv1_kms", "rv2_kms"],
                                 map(float, obj["rms"]))),
        "condition_number": cond,
        "seconds": seconds,
        "cov": None if backend.orb.cov is None else backend.orb.cov[:10, :10].tolist(),
    }


def median_time(repeats, **kwargs):
    return float(np.median([fit(**kwargs)["seconds"] for _ in range(repeats)]))


def astrometric_chi2(elements, path=GL765, precess=False):
    """Chi-squared of an orbit on the 22 astrometric residuals of GJ 765.2,
    weighted as in the fit."""
    quiet(backend.readinp, str(path), precess=precess)
    pos = backend.orb.pos
    el = np.array([elements[nm] for nm in NAMES])
    model = backend.eph(el, pos[:, 0], rho=True)
    sigma_theta = np.degrees(pos[:, 3] / pos[:, 2])
    dtheta = angle_diff(pos[:, 1], model[:, 0])
    return float(np.sum((dtheta / sigma_theta) ** 2 + ((pos[:, 2] - model[:, 1]) / pos[:, 3]) ** 2))


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------
def derived_for(solution, path=GL765):
    """backend.derived_quantities() for a stored solution."""
    quiet(backend.readinp, str(path), precess=None if solution["precessed"] else False)
    backend.orb.el[:10] = [solution["elements"][nm] for nm in NAMES]
    backend.orb.elerr[:10] = [solution["errors"][nm] for nm in NAMES]
    backend.orb.cov = np.array(solution["cov"])
    return backend.derived_quantities()


def visual_mass(solution, parallax, parallax_error=0.0, n=200_000, seed=20260811):
    """Total mass from a, P and a parallax (Kepler's third law), with a
    Monte-Carlo error from the covariance of a and P (and of the parallax)."""
    el = solution["elements"]
    cov = np.array(solution["cov"])[np.ix_([0, 3], [0, 3])]
    best = backend.calculate_total_mass(el["P"], el["a"], parallax, T=el["T"])
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal([el["P"], el["a"]], cov, size=n)
    plx = parallax + parallax_error * rng.standard_normal(n)
    ok = (draws[:, 0] > 0) & (draws[:, 1] > 0) & (plx > 0)
    p_yr = backend._period_in_years(draws[ok, 0], T=el["T"])
    masses = (draws[ok, 1] * 1000.0 / plx[ok]) ** 3 / p_yr ** 2
    return {"value": float(best), "mean": float(masses.mean()), "error": float(masses.std(ddof=1))}


def sigma_apart(a, sa, b, sb, period=None):
    d = a - b if period is None else angle_diff(a, b, period)
    return float(abs(d) / np.hypot(sa, sb))


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------
def gj765(repeats):
    out = {}
    combined = fit(mode="combined")
    visual = fit(mode="visual")
    spectro = fit(mode="spectroscopic")
    out["combined"], out["visual"], out["spectroscopic"] = combined, visual, spectro
    el, er = combined["elements"], combined["errors"]

    # where the fit started, in units of its final uncertainties
    out["start_distance_sigma"] = {
        nm: float(abs(angle_diff(combined["start"][nm], el[nm]) if nm in ("W", "w")
                      else combined["start"][nm] - el[nm]) / er[nm]) for nm in NAMES}
    out["optimiser"] = quiet(run_diagnostics)

    derived = derived_for(combined)
    out["derived"] = {k: v for k, v in derived.items() if k in backend.DERIVED_LABELS}
    out["derived_monte_carlo"] = derived.get("monte_carlo")

    # cross-mode checks
    out["mode_agreement_sigma"] = {
        "visual_vs_combined": {nm: sigma_apart(visual["elements"][nm], visual["errors"][nm],
                                               el[nm], er[nm], 360 if nm in ("W", "w") else None)
                               for nm in NAMES if nm not in visual["fixed"]},
        "spectroscopic_vs_combined": {nm: sigma_apart(spectro["elements"][nm], spectro["errors"][nm],
                                                      el[nm], er[nm], 360 if nm == "w" else None)
                                      for nm in NAMES if nm not in spectro["fixed"]},
    }
    s, v = spectro["elements"], visual["elements"]
    msin3i_spec = backend.calculate_spectroscopic_masses(s["P"], s["e"], 90.0, s["K1"], s["K2"], T=s["T"])[0]
    out["mass_from_two_single_mode_fits"] = float(msin3i_spec / np.sin(np.radians(v["i"])) ** 3)
    out["mass_from_combined_best_fit"] = derived["M_total"]["value"]

    # against Balega et al. (2007)
    cmp = {}
    for nm in NAMES:
        ours = el[nm] % 180 if nm in ("W", "w") else el[nm]
        ref, sref = BALEGA[nm]
        cmp[nm] = sigma_apart(ours, er[nm], ref, sref, 180 if nm in ("W", "w") else None)
    cmp["K1_vs_their_K2"] = sigma_apart(el["K1"], er["K1"], *BALEGA["K2"])
    cmp["K2_vs_their_K1"] = sigma_apart(el["K2"], er["K2"], *BALEGA["K1"])
    m = derived["M_total"]
    cmp["M_total_percent"] = float(100 * (m["mean"] - BALEGA["M_total"][0]) / BALEGA["M_total"][0])
    cmp["M_total_sigma"] = sigma_apart(m["mean"], m["error"], *BALEGA["M_total"])
    cmp["M_total_relative_error_percent"] = float(100 * m["error"] / m["mean"])
    plx = derived["parallax_orbital_mas"]
    cmp["parallax_sigma"] = sigma_apart(plx["value"], plx["error"], *BALEGA["parallax"])
    cmp["a_ratio"] = float(el["a"] / BALEGA["a"][0])
    cmp["K1_minus_K2_sigma"] = sigma_apart(el["K1"], er["K1"], el["K2"], er["K2"])
    q_ref = BALEGA["K1"][0] / BALEGA["K2"][0]
    cmp["their_q"] = q_ref
    # ratio of the two total masses, factor by factor
    p_ratio = el["P"] / BALEGA["P"][0]
    cmp["mass_ratio_factors"] = {
        "(K1+K2)^3": float(((el["K1"] + el["K2"]) / (BALEGA["K1"][0] + BALEGA["K2"][0])) ** 3),
        "P": float(p_ratio),
        "(1-e^2)^1.5": float(((1 - el["e"] ** 2) / (1 - BALEGA["e"][0] ** 2)) ** 1.5),
        "sin^3 i": float((np.sin(np.radians(BALEGA["i"][0])) / np.sin(np.radians(el["i"]))) ** 3),
    }
    cmp["mass_ratio_factors"]["product"] = float(np.prod(list(cmp["mass_ratio_factors"].values())))
    out["balega_comparison"] = cmp
    out["mass_with_balega_parallax"] = visual_mass(combined, *BALEGA["parallax"])
    mvis = out["mass_with_balega_parallax"]
    out["mass_routes_sigma"] = sigma_apart(mvis["mean"], mvis["error"], m["mean"], m["error"])

    # precession: the combined fit with the angles as given
    raw = fit(mode="combined", precess=False)
    out["precession_effect"] = {
        "shift_sigma": {nm: float((angle_diff(el[nm], raw["elements"][nm]) if nm in ("W", "w")
                                   else el[nm] - raw["elements"][nm]) / er[nm]) for nm in NAMES},
        "shift": {nm: float(angle_diff(el[nm], raw["elements"][nm]) if nm in ("W", "w")
                            else el[nm] - raw["elements"][nm]) for nm in NAMES},
    }
    quiet(backend.readinp, str(GL765))
    corr = backend.orb.obj["precession_deg"]
    out["precession_effect"]["corrections_deg"] = [float(corr.min()), float(corr.max())]

    # the method: both from the file start
    lm = fit(mode="combined", method="lm")
    out["lm_vs_bounded_max_sigma"] = max(abs(lm["elements"][nm] - el[nm]) / er[nm] for nm in NAMES)

    # Appendix B: the visual-only and combined fits on the angles as given,
    # and the reference orbit, on the same 22 residuals
    vis_raw = fit(mode="visual", precess=False)
    ref_el = {nm: BALEGA[nm][0] for nm in NAMES}
    out["appendix_b"] = {
        "visual_raw": vis_raw, "combined_raw": raw,
        "chi2_22": {"visual_only": astrometric_chi2(vis_raw["elements"]),
                    "combined": astrometric_chi2(raw["elements"]),
                    "balega": astrometric_chi2(ref_el)},
        "seconds": {"visual_only": median_time(repeats, mode="visual", precess=False),
                    "combined": median_time(repeats, mode="combined", precess=False)},
    }

    out["seconds"] = {mode: median_time(repeats, mode=mode)
                      for mode in ("combined", "visual", "spectroscopic")}
    return out


def extra_systems(repeats):
    out = {}
    for name, filename in EXTRA.items():
        path = EXAMPLES / filename
        sol = fit(path=path, mode="visual")
        parallax = backend.orb.obj["parallax"]
        sol["parallax"] = float(parallax)
        sol["mass"] = visual_mass(sol, parallax)
        sol["seconds_median"] = median_time(repeats, path=path, mode="visual")
        quiet(backend.readinp, str(path))
        corr = backend.orb.obj["precession_deg"]
        sol["precession_deg"] = [float(corr.min()), float(corr.max())] if len(corr) else None
        if name in TOKOVININ:
            lit = TOKOVININ[name]
            sol["deviation_sigma"] = {
                nm: sigma_apart(sol["elements"][nm], sol["errors"][nm], *lit[nm],
                                360 if nm in ("W", "w") else None)
                for nm in ("P", "T", "e", "a", "W", "w", "i")}
            sol["mass_at_literature_parallax"] = float(backend.calculate_total_mass(
                sol["elements"]["P"], sol["elements"]["a"], lit["parallax"], T=sol["elements"]["T"]))
        out[name] = sol
    return out


def figures(directory):
    directory.mkdir(parents=True, exist_ok=True)
    quiet(backend.readinp, str(GL765))
    quiet(backend.fitorb)
    names = {"POS": "Orbit.png", "RV_time": "RVvsTime.png", "RV_phase": "RVvsPhase.png",
             "RV_residuals": "RVResiduals.png"}
    for suffix, fig in backend._figures():
        fig.savefig(directory / names[suffix], dpi=200)
    fig_rho, fig_theta = backend.residual_plots()
    fig_rho.savefig(directory / "ResidualsRho.png", dpi=200)
    fig_theta.savefig(directory / "ResidualsTheta.png", dpi=200)
    return sorted(p.name for p in directory.glob("*.png"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="paper_numbers.json")
    parser.add_argument("--figures", default="paper_figures")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    backend.orbplot = lambda *a, **k: None

    report = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "machine": platform.machine(),
                        "processor_count": __import__("os").cpu_count()},
        "gj765": gj765(args.repeats),
        "extra_systems": extra_systems(args.repeats),
    }
    report["figures"] = figures(Path(args.figures))
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"Numbers written to {args.out}; figures to {args.figures}/")


if __name__ == "__main__":
    main()
