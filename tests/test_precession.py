"""Precession of position angles to J2000.0, and the coordinates it relies on."""
from pathlib import Path

import numpy as np
import pytest

import matplotlib
matplotlib.use("Agg")

import backend

EXAMPLES = Path(__file__).resolve().parents[1] / "static" / "examples"


def _inp(tmp_path, *, ra="06 00 00", dec="+30 00 00", extra="", name="pa.inp"):
    lines = ["Object: Precession test"]
    if ra is not None:
        lines.append(f"RA: {ra}")
    if dec is not None:
        lines.append(f"Dec: {dec}")
    lines += [extra, "P 10.0", "T 2000.0", "e 0.3", "a 0.2", "W 30", "w 40", "i 50"]
    for k, year in enumerate((1950.0, 1975.0, 2000.0, 2025.0)):
        lines.append(f"{year:.4f} {100.0 + k:.1f} 0.20 0.01 I1 TEST")
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------- formula
def test_correction_vanishes_at_the_equinox():
    assert backend.precession_correction([2000.0], 90.0, 0.0)[0] == pytest.approx(0.0)


def test_correction_follows_the_first_order_formula():
    # 0.00557 deg/yr * sin(RA) * sec(Dec) * (2000 - t)
    assert backend.precession_correction([1990.0], 90.0, 0.0)[0] == pytest.approx(0.0557)
    assert backend.precession_correction([1990.0], 270.0, 0.0)[0] == pytest.approx(-0.0557)
    assert backend.precession_correction([1990.0], 90.0, 60.0)[0] == pytest.approx(0.1114)
    assert backend.precession_correction([2010.0], 90.0, 0.0)[0] == pytest.approx(-0.0557)


def test_correction_is_the_same_whatever_the_epoch_format():
    year = 1990.0
    jd = 2451545.0 + (year - 2000.0) * 365.25
    mjd = jd - 2400000.5
    values = backend.precession_correction([year, mjd, jd], 90.0, 20.0)
    assert np.allclose(values, values[0])


def test_correction_refuses_the_pole():
    with pytest.raises(ValueError):
        backend.precession_correction([1990.0], 90.0, 90.0)


# ---------------------------------------------------------------- readers
def test_inp_reader_precesses_by_default(tmp_path):
    path = _inp(tmp_path)
    backend.readinp(str(path), precess=False)
    raw = backend.orb.pos[:, 1].copy()
    backend.readinp(str(path))
    expected = backend.precession_correction(backend.orb.pos[:, 0], 90.0, 30.0)
    assert backend.orb.obj["precessed"]
    assert np.allclose(backend.orb.pos[:, 1] - raw, expected)
    assert np.allclose(backend.orb.obj["precession_deg"], expected)


def test_reading_twice_never_applies_the_correction_twice(tmp_path):
    path = _inp(tmp_path)
    backend.readinp(str(path))
    first = backend.orb.pos[:, 1].copy()
    backend.readinp(str(path))
    assert np.allclose(backend.orb.pos[:, 1], first)


def test_file_keyword_switches_precession_off(tmp_path):
    path = _inp(tmp_path, extra="Precess: no")
    backend.readinp(str(path))
    assert not backend.orb.obj["precessed"]
    assert np.allclose(backend.orb.pos[:, 1], [100.0, 101.0, 102.0, 103.0])


def test_argument_overrides_the_file_keyword(tmp_path):
    path = _inp(tmp_path, extra="Precess: no")
    backend.readinp(str(path), precess=True)
    assert backend.orb.obj["precessed"]


def test_invalid_keyword_value_is_refused(tmp_path):
    path = _inp(tmp_path, extra="Precess: maybe")
    with pytest.raises(ValueError):
        backend.readinp(str(path))


def test_missing_coordinates_leave_angles_unprecessed(tmp_path, capsys):
    path = _inp(tmp_path, ra=None, dec=None)
    backend.readinp(str(path))
    assert not backend.orb.obj["precessed"]
    assert np.allclose(backend.orb.pos[:, 1], [100.0, 101.0, 102.0, 103.0])
    assert "not precessed" in capsys.readouterr().out


def test_csv_reader_precesses_too(tmp_path):
    lines = ["Object, CSV test", "RA, 06 00 00", "Dec, +30 00 00",
             "P, 10.0", "T, 2000.0", "e, 0.3", "a, 0.2", "W, 30", "w, 40", "i, 50",
             "1950.0, 100.0, 0.20, 0.01, I1, TEST"]
    path = tmp_path / "pa.csv"
    path.write_text("\n".join(lines) + "\n")
    backend.readcsv_custom(str(path))
    assert backend.orb.obj["precessed"]
    assert backend.orb.pos[0, 1] == pytest.approx(100.0 + 0.00557 * 2.0 * 50.0 / np.sqrt(3.0))


# ---------------------------------------------------------------- coordinates
@pytest.mark.parametrize("text", ["-00:30:00", "-00 30 00", "-0 30 0", "-0.5"])
def test_negative_declination_below_one_degree_keeps_its_sign(tmp_path, text):
    # A known fault in some legacy readers turns -00:30:00 into +0.5 deg,
    # because the integer degrees part reads as zero and loses the sign.
    backend.readinp(str(_inp(tmp_path, dec=text)))
    assert backend.orb.obj["dedeg"] == pytest.approx(-0.5)


def test_right_ascension_in_hours(tmp_path):
    backend.readinp(str(_inp(tmp_path, ra="04 06 16.41")))
    assert backend.orb.obj["radeg"] == pytest.approx(61.568375, abs=1e-4)


def test_decimal_right_ascension_beyond_24_is_read_as_degrees(tmp_path, capsys):
    backend.readinp(str(_inp(tmp_path, ra="61.568375")))
    assert backend.orb.obj["radeg"] == pytest.approx(61.568375)
    assert "read as degrees" in capsys.readouterr().out


def test_declination_out_of_range_is_refused(tmp_path):
    with pytest.raises(ValueError):
        backend.readinp(str(_inp(tmp_path, dec="+95 00 00")))


# ---------------------------------------------------------------- bundled data
def test_gj765_is_precessed_by_the_expected_amount():
    # RA 19.4040 h, Dec +76.1812 deg: the sec(Dec) factor is about 4.2, so the
    # 1971-1993 measurements move by 0.13-0.62 deg.
    backend.readinp(str(EXAMPLES / "GL765_Test1.inp"))
    dth = backend.orb.obj["precession_deg"]
    assert dth.min() == pytest.approx(-0.619, abs=0.002)
    assert dth.max() == pytest.approx(-0.134, abs=0.002)


def test_synthetic_example_is_not_precessed():
    backend.readinp(str(EXAMPLES / "example_visual_binary.inp"))
    assert not backend.orb.obj["precessed"]
