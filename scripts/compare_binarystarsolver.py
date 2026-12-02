"""Compare PySVOrbit with BinaryStarSolver on the GJ 765.2 velocities.

BinaryStarSolver (Milson, Barton & Bennett; arXiv:2011.13914) is an
independent least-squares code for spectroscopic orbits.  Both codes fit
the same 44 primary and 44 secondary velocities: PySVOrbit in its
spectroscopic-only mode (a, Omega and i held fixed), BinaryStarSolver in its
'both' mode, which fits without weights.  BinaryStarSolver's own period
search does not converge on these data, so it is given the starting period
of the input file, as PySVOrbit is.

Needs: pip install BinaryStarSolver==2.0.3.  Run from the repository root:

    python scripts/compare_binarystarsolver.py [--repeats 7]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import statistics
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
DAYS_PER_YEAR = 365.25


def quiet(func, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


def velocities():
    """(epoch, RV1, RV2) rows, as in the input file (epochs in MJD)."""
    v1, v2 = {}, {}
    for line in EXAMPLE.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[3] in ("Va", "Vb"):
            (v1 if parts[3] == "Va" else v2)[float(parts[0])] = float(parts[1])
    return np.array([[t, v1[t], v2[t]] for t in sorted(set(v1) & set(v2))])


def pysvorbit_setup():
    """Read the file and select the spectroscopic-only mode."""
    quiet(backend.readinp, str(EXAMPLE))
    backend.restrict_points(pos_keep=[])
    for name in ("a", "W", "i"):
        backend.orb.fixel[backend.orb.elname.index(name)] = 0


def pysvorbit_fit():
    pysvorbit_setup()
    quiet(backend.fitorb)
    return dict(zip(backend.orb.elname, backend.orb.el)), dict(zip(backend.orb.elname, backend.orb.elerr))


def bss_fit(data, period_guess_days):
    from binarystarsolve.binarystarsolve import StarSolve
    with contextlib.redirect_stdout(io.StringIO()):
        params, errors = StarSolve(data, star="both", Pguess=period_guess_days, graphs=False)
    # rows: primary, secondary; columns: gamma, K, omega, e, T0, P, a sin i, f(M)
    p, s = params
    ep, es = errors
    year = lambda mjd: 1900 + (mjd - 15019.81352) / 365.242198781   # as PySVOrbit
    return ({"P": p[5] / DAYS_PER_YEAR, "T": year(p[4]), "e": p[3], "w": p[2],
             "K1": p[1], "K2": s[1], "V0": p[0]},
            {"P": ep[5] / DAYS_PER_YEAR, "T": ep[4] / 365.242198781, "e": ep[3], "w": ep[2],
             "K1": ep[1], "K2": es[1], "V0": ep[0]})


def median_seconds(func, repeats, setup=None):
    """Median wall-clock time of func(), with setup() run untimed first."""
    times = []
    for _ in range(repeats):
        if setup:
            setup()
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    backend.orbplot = lambda *a, **k: None

    data = velocities()
    quiet(backend.readinp, str(EXAMPLE))
    guess = float(backend.orb.el[0])          # the starting period in the file
    ours, our_err = pysvorbit_fit()
    theirs, their_err = bss_fit(data, guess * DAYS_PER_YEAR)

    print(f"{len(data)} epochs with both velocities; starting period {guess} yr\n")
    print(f"{'':4s} {'BinaryStarSolver':>22s} {'PySVOrbit':>22s} {'sigma':>6s} {'error ratio':>11s}")
    ratios = {}
    for name in ("P", "T", "e", "w", "K1", "K2", "V0"):
        diff = theirs[name] - ours[name]
        if name == "w":
            diff = (diff + 180) % 360 - 180
        sigma = abs(diff) / np.hypot(their_err[name], our_err[name])
        ratios[name] = their_err[name] / our_err[name]
        print(f"{name:4s} {theirs[name]:12.4f} ± {their_err[name]:<7.4f} "
              f"{ours[name]:12.4f} ± {our_err[name]:<7.4f} {sigma:6.2f} {ratios[name]:11.2f}")
    print("\nmedian error ratio over P, e, K1, K2, V0: "
          f"{statistics.median([ratios[n] for n in ('P', 'e', 'K1', 'K2', 'V0')]):.2f}")

    t_bss = median_seconds(lambda: bss_fit(data, guess * DAYS_PER_YEAR), args.repeats)
    t_ours = median_seconds(lambda: quiet(backend.fitorb), args.repeats, setup=pysvorbit_setup)
    print(f"median wall clock of the fit alone: BinaryStarSolver {1000 * t_bss:.0f} ms, "
          f"PySVOrbit {1000 * t_ours:.0f} ms (ratio {t_bss / t_ours:.1f})")


if __name__ == "__main__":
    main()
