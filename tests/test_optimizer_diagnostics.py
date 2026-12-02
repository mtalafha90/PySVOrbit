import os

import pytest

from scripts.optimizer_diagnostics import EXAMPLE, run_diagnostics


@pytest.mark.skipif(not os.path.exists(EXAMPLE), reason="GL765 example not present")
@pytest.mark.parametrize("method", ["bounded", "lm"])
def test_optimizer_effort_is_measured_not_inferred(method):
    report = run_diagnostics(method=method)

    assert report["method"] == method
    assert report["scipy_nfev"] > 0
    # SciPy's nfev leaves out the residual calls spent on the numerical
    # Jacobian, so the residual-vector calls are counted separately rather
    # than inferred from nfev.
    assert report["residual_vector_calls"] > report["scipy_nfev"]
    assert report["ephemeris_calls"] >= report["residual_vector_calls"]
    if method == "lm":
        assert report["scipy_njev"] is None
    else:
        # One call per free element for each two-point Jacobian.
        assert report["residual_vector_calls"] == (
            report["scipy_nfev"] + report["scipy_njev"] * report["n_free"])
