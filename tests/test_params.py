"""Tests for ingest/params.py (config/param_map.yaml).

The real config first, then one broken entry per test: each mistake must
be refused when the file is loaded, with a message saying where.
"""

import pytest
import yaml

from ingest.models import load_models
from ingest.params import CONVERSIONS, ParamMapError, load_param_map

MODELS = load_models()

GOOD_U = {"source": "UGRD", "grib": {"discipline": 0, "parameterCategory": 2, "parameterNumber": 2,
                                     "typeOfFirstFixedSurface": 103, "level": 10}, "unit_in_file": "m s**-1"}
GOOD_V = {**GOOD_U, "source": "VGRD", "grib": {**GOOD_U["grib"], "parameterNumber": 3}}
GOOD_HS = {"source": "HTSGW", "grib": {"discipline": 10, "parameterCategory": 0, "parameterNumber": 3,
                                       "typeOfFirstFixedSurface": 1}, "unit_in_file": "m", "unit": "m"}


def _load(tmp_path, models_entry):
    """Write a param map with the given models section and load it."""
    path = tmp_path / "param_map.yaml"
    path.write_text(yaml.safe_dump({"models": models_entry}))
    return load_param_map(path, MODELS)


# --- the real file ---------------------------------------------------------

def test_real_config_loads():
    params = load_param_map()
    hrdps, rdwps = params["HRDPS"], params["RDWPS"]
    assert (hrdps.wind.u.source, hrdps.wind.v.source, hrdps.wind.check.source) == ("UGRD", "VGRD", "WDIR")
    assert hrdps.scalars == ()
    assert rdwps.wind is None
    assert [s.name for s in rdwps.scalars] == ["wave_height", "wave_period_peak"]


def test_real_config_tells_10m_from_surface():
    # The trap from Dec 9: ecCodes labels both "sfc". The codes must not.
    params = load_param_map()
    assert dict(params["HRDPS"].wind.u.grib)["typeOfFirstFixedSurface"] == 103
    assert dict(params["RDWPS"].scalars[0].field.grib)["typeOfFirstFixedSurface"] == 1


def test_surface_fields_ignore_level():
    # RDWPS writes the surface as level 0, GFS-Wave as level 1; for
    # type 1 the level is left out, so both pass.
    hs = load_param_map()["RDWPS"].scalars[0].field
    codes = {"discipline": 10, "parameterCategory": 0, "parameterNumber": 3, "typeOfFirstFixedSurface": 1}
    assert hs.mismatches({**codes, "level": 0}) == []
    assert hs.mismatches({**codes, "level": 1}) == []


def test_mismatch_says_which_code():
    u = load_param_map()["HRDPS"].wind.u
    actual = dict(u.grib) | {"parameterNumber": 3}  # it's really v
    assert u.mismatches(actual) == ["parameterNumber is 3, expected 2"]


# --- conversions -----------------------------------------------------------

def test_kelvin_to_celsius():
    assert CONVERSIONS[("K", "degC")](273.15) == pytest.approx(0.0)
    assert CONVERSIONS[("K", "degC")](283.15) == pytest.approx(10.0)


def test_scalar_converts(tmp_path):
    hs = _load(tmp_path, {"RDWPS": {"scalars": {"wave_height": GOOD_HS}}})["RDWPS"].scalars[0]
    assert hs.convert(1.34) == 1.34


# --- mistakes refused at load time -----------------------------------------

def test_unknown_conversion_is_refused(tmp_path):
    bad = {**GOOD_HS, "unit": "ft"}
    with pytest.raises(ParamMapError, match="no known conversion from 'm' to 'ft'"):
        _load(tmp_path, {"RDWPS": {"scalars": {"wave_height": bad}}})


def test_source_not_downloaded_is_refused(tmp_path):
    # Would make every run's values silently missing.
    bad = {**GOOD_HS, "source": "SWELL"}
    with pytest.raises(ParamMapError, match="SWELL isn't in models.yaml"):
        _load(tmp_path, {"RDWPS": {"scalars": {"wave_height": bad}}})


def test_misspelt_grib_key_is_refused(tmp_path):
    bad = {**GOOD_HS, "grib": {**GOOD_HS["grib"], "parameterNumbr": 3}}
    with pytest.raises(ParamMapError, match="unknown GRIB key"):
        _load(tmp_path, {"RDWPS": {"scalars": {"wave_height": bad}}})


def test_text_grib_code_is_refused(tmp_path):
    # "sfc" is exactly the ambiguous text label we avoid.
    bad = {**GOOD_HS, "grib": {**GOOD_HS["grib"], "typeOfFirstFixedSurface": "sfc"}}
    with pytest.raises(ParamMapError, match="must be a whole number"):
        _load(tmp_path, {"RDWPS": {"scalars": {"wave_height": bad}}})


def test_wind_without_v_is_refused(tmp_path):
    with pytest.raises(ParamMapError, match="needs both u and v"):
        _load(tmp_path, {"HRDPS": {"wind": {"u": GOOD_U}}})


def test_wind_in_wrong_unit_is_refused(tmp_path):
    bad_u = {**GOOD_U, "unit_in_file": "knots"}
    with pytest.raises(ParamMapError, match="wind UGRD"):
        _load(tmp_path, {"HRDPS": {"wind": {"u": bad_u, "v": GOOD_V}}})


def test_unknown_model_is_refused(tmp_path):
    with pytest.raises(ParamMapError, match="not a model in models.yaml"):
        _load(tmp_path, {"NOPE": {"scalars": {"wave_height": GOOD_HS}}})


def test_empty_model_is_refused(tmp_path):
    with pytest.raises(ParamMapError, match="nothing to extract"):
        _load(tmp_path, {"RDWPS": {}})


def test_missing_key_is_refused(tmp_path):
    bad = {k: v for k, v in GOOD_HS.items() if k != "unit_in_file"}
    with pytest.raises(ParamMapError, match="missing 'unit_in_file'"):
        _load(tmp_path, {"RDWPS": {"scalars": {"wave_height": bad}}})
