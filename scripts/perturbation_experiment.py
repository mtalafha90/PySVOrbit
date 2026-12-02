"""How far from the solution can a fit of GJ 765.2 start and still find it?

The combined fit is repeated from randomly perturbed starting orbits, once
with the bounded trust-region-reflective fit (the default) and once with
Levenberg-Marquardt, from the same starting points.

Protocol
--------
* Starting orbit: the elements in static/examples/GL765_Test1.inp.
* Perturbation at level f: every element x becomes x (1 + f z), with z an
  independent standard normal deviate.  The epoch of periastron is instead
  moved by f z P, since a fractional change of a calendar date has no
  meaning.  Draws with P, a, K1 or K2 <= 0 or e outside [0, 1) are redrawn,
  and i is reduced to [0, 180] deg (an exact symmetry of the model).
* Reference: the fit from the unperturbed file start.
* Success: final chi-squared within 0.5 of the reference, and every element
  within 5 sigma of the reference value (angles compared modulo 360 deg,
  T modulo P).
* Random numbers come from numpy's default generator seeded with
  (20261202, 1000 f, trial), so each trial starts from the same point
  whatever the method, the number of trials or the number of processes.

Usage (from the repository root)::

    python scripts/perturbation_experiment.py [--trials 50] [--jobs 4]
        [--levels 0.05,0.1,0.2,0.4] [--out perturbation_experiment.json]

With 50 trials it takes about 15 minutes on four cores: starts that do not
converge use up the optimiser's budget of 1000 iterations.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend  # noqa: E402

EXAMPLE = ROOT / "static" / "examples" / "GL765_Test1.inp"
LEVELS = (0.05, 0.10, 0.20, 0.40)
METHODS = ("bounded", "lm")
CHI2_MARGIN = 0.5
MAX_PULL = 5.0


def _quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def _canonical(el, ref):
    """Angles to one turn and T to the cycle nearest the reference."""
    el = np.array(el, dtype=float)
    el[4] %= 360.0
    el[5] %= 360.0
    el[6] = backend._canonical_inclination(el[6])[0]
    period = el[0]
    el[1] = ref[1] + (el[1] - ref[1] + period / 2) % period - period / 2
    return el


def starting_point(base, level, trial):
    rng = np.random.default_rng([20261202, int(round(level * 1000)), trial])
    while True:
        z = rng.standard_normal(10)
        start = base * (1 + level * z)
        start[1] = base[1] + level * base[0] * z[1]
        if (start[0] > 0 and start[3] > 0 and 0 <= start[2] < 1
                and start[7] > 0 and start[8] > 0):
            start[6] = backend._canonical_inclination(start[6])[0]
            return start


def _run(task):
    method, level, trial, start, ref, ref_err, chi2_ref = task
    backend.orbplot = lambda *a, **k: None
    calls = {"n": 0}
    real_least_squares = backend.least_squares

    def counting_least_squares(fun, *args, **kwargs):
        def counted(x):
            calls["n"] += 1
            return fun(x)
        return real_least_squares(counted, *args, **kwargs)

    out = {"method": method, "level": level, "trial": trial, "start": list(start)}
    backend.least_squares = counting_least_squares
    try:
        _quiet(backend.readinp, str(EXAMPLE))
        backend.orb.el[:10] = start
        t0 = time.perf_counter()
        _quiet(backend.fitorb, method=method)
        out["seconds"] = time.perf_counter() - t0
        el = _canonical(backend.orb.el[:10], ref)
        diff = el - ref
        diff[4:6] = (diff[4:6] + 180.0) % 360.0 - 180.0
        pull = float(np.max(np.abs(diff) / ref_err))
        chi2 = float(backend.orb.obj["chi2"])
        out.update(converged=True, chi2=chi2, max_pull=pull, elements=list(el),
                   success=bool(chi2 <= chi2_ref + CHI2_MARGIN and pull <= MAX_PULL))
    except (RuntimeError, ValueError) as exc:
        out.update(converged=False, success=False, error=str(exc)[:200])
    finally:
        backend.least_squares = real_least_squares
    out["residual_calls"] = calls["n"]
    return out


def run(trials=50, jobs=4, levels=LEVELS, methods=METHODS):
    backend.orbplot = lambda *a, **k: None
    _quiet(backend.readinp, str(EXAMPLE))
    base = backend.orb.el[:10].copy()
    _quiet(backend.fitorb)
    ref = _canonical(backend.orb.el[:10], backend.orb.el[:10])
    ref_err = backend.orb.elerr[:10].copy()
    chi2_ref = float(backend.orb.obj["chi2"])

    tasks = [(m, lv, t, starting_point(base, lv, t), ref, ref_err, chi2_ref)
             for lv in levels for t in range(trials) for m in methods]
    if jobs > 1:
        with mp.Pool(jobs) as pool:
            results = pool.map(_run, tasks, chunksize=1)
    else:
        results = [_run(task) for task in tasks]

    summary = []
    for method in methods:
        for lv in levels:
            rows = [r for r in results if r["method"] == method and r["level"] == lv]
            ok = [r for r in rows if r["success"]]
            summary.append({
                "method": method, "level": lv, "trials": len(rows), "successes": len(ok),
                "stopped_at_zero_e": int(sum(bool(r.get("converged") and not r["success"]
                                                  and r["elements"][2] < 1e-3) for r in rows)),
                "median_residual_calls": float(np.median([r["residual_calls"] for r in rows])),
            })
    return {"reference": {"elements": list(ref), "errors": list(ref_err), "chi2": chi2_ref},
            "protocol": {"levels": list(levels), "trials": trials, "chi2_margin": CHI2_MARGIN,
                         "max_pull": MAX_PULL, "seed": 20261202},
            "summary": summary, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--levels", default=",".join(f"{lv:g}" for lv in LEVELS),
                        help="comma-separated perturbation levels (default %(default)s)")
    parser.add_argument("--out", default="perturbation_experiment.json")
    args = parser.parse_args()
    levels = tuple(float(x) for x in args.levels.split(","))
    report = run(trials=args.trials, jobs=args.jobs, levels=levels)
    with open(args.out, "w") as handle:
        json.dump(report, handle, indent=1)
    print(f"Reference chi-squared {report['reference']['chi2']:.3f}; "
          f"success = chi-squared within {CHI2_MARGIN} and every element within "
          f"{MAX_PULL:g} sigma of the reference.")
    print(f"{'method':<8} {'level':>5}  {'success':>9}  {'stuck at e=0':>12}  {'median calls':>12}")
    for row in report["summary"]:
        print(f"{row['method']:<8} {row['level']:>5.2f}  "
              f"{row['successes']:>4d}/{row['trials']:<4d}  {row['stopped_at_zero_e']:>12d}  "
              f"{row['median_residual_calls']:>12.0f}")
    print(f"Per-trial results written to {args.out}")


if __name__ == "__main__":
    main()
