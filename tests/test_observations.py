"""Tests for ingest/observations.py.

Parsers are tested on real files saved in tests/fixtures/ on Dec 9:
two of buoy 44139's SWOB-ML files (Dec 9 14:05Z, and Dec 3 13:05Z when
its waves were missing), a SmartAtlantic ERDDAP extract and NDBC's text
file. Saving is tested against the test database (skips without Postgres).
"""

import dataclasses
from datetime import datetime, timezone
from pathlib import Path

import pytest

from ingest.observations import (
    ObsError,
    declination_for,
    load_buoy_sites,
    load_obs_map,
    parse_erddap_csv,
    parse_ndbc,
    parse_swob,
    run_qc,
    save_observations,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SOURCES, FIELDS, RULES = load_obs_map()
SITES = {s.id: s for s in load_buoy_sites()}
BANQ = SITES["banquereau_bank"]
SMA = SITES["st_johns_smartatlantic"]
BY_BUOY = {"44139": BANQ}


def _values(obs):
    return {o.variable: o for o in obs}


# --- config --------------------------------------------------------------------

def test_buoy_sites_from_config():
    assert BANQ.buoy_id == "44139" and BANQ.primary_source == "eccc_swob" and BANQ.anemometer_height_m == 5
    assert SMA.erddap_dataset == "SMA_st_johns" and SMA.anemometer_height_m is None  # unknown, not guessed


# --- SWOB --------------------------------------------------------------------------

def test_swob_dec_9_1405():
    v = _values(parse_swob(FIXTURES / "2026-12-09-1405-4400139-AUTO-swob.xml", BY_BUOY, FIELDS["eccc_swob"]))
    t = datetime(2026, 12, 9, 14, 5, tzinfo=timezone.utc)
    w = v["wind_speed"]
    assert w.value == pytest.approx(10.0)  # 36.0 km/h
    assert (w.unit, w.height_m, w.source_flag) == ("m/s", 5, 100)
    assert (w.obs_time, w.window_start) == (t, datetime(2026, 12, 9, 13, 55, tzinfo=timezone.utc))  # :55 to :05
    assert v["wind_speed_2"].value == pytest.approx(38.9 / 3.6)
    assert v["wind_direction"].value == 244
    assert v["wave_height"].value == 3.8                 # spectral
    assert v["wave_height_zero_crossing"].value == 3.7   # counted
    assert v["wave_height"].window_start == datetime(2026, 12, 9, 13, 45, tzinfo=timezone.utc)  # :45 to :05
    assert v["wave_height"].height_m is None             # not a wind sensor
    assert v["wave_period_peak"].value == 10.0
    assert (v["buoy_latitude"].value, v["buoy_longitude"].value) == (44.24008, -57.0875)
    # For the stability split: air 1.1 degC colder than the sea.
    assert (v["air_temperature"].value, v["sea_temperature"].value) == (6.6, 7.7)
    assert v["air_temperature"].unit == "degC"


def test_swob_missing_waves_become_gaps():
    # Dec 3 13:05Z: the waves are MSNG. Each still gets a row, with no value.
    v = _values(parse_swob(FIXTURES / "2026-12-03-1305-4400139-AUTO-swob.xml", BY_BUOY, FIELDS["eccc_swob"]))
    assert v["wave_height"].value is None
    assert v["wind_speed"].value is not None  # the wind was fine that hour


def test_swob_from_another_buoy_is_ignored():
    assert parse_swob(FIXTURES / "2026-12-09-1405-4400139-AUTO-swob.xml", {}, FIELDS["eccc_swob"]) == []


def test_swob_unit_change_is_refused():
    # If ECCC ever switched to m/s, reading it as km/h would store values
    # 3.6 times too small. The unit is checked in every file.
    fields = [dataclasses.replace(FIELDS["eccc_swob"][0], unit_in_file="m/s")]
    with pytest.raises(ObsError, match="unit is 'km/h'"):
        parse_swob(FIXTURES / "2026-12-09-1405-4400139-AUTO-swob.xml", BY_BUOY, fields)


# --- SmartAtlantic --------------------------------------------------------------

def test_erddap_rows():
    fields = [f for f in FIELDS["smartatlantic_erddap"] if f.name in ("wind_spd_avg", "wind_dir_avg", "wind_spd2_avg", "wave_ht_sig")]
    obs = parse_erddap_csv((FIXTURES / "SMA_st_johns_2026-12-08T00-06.csv").read_text(), SMA, fields, "test")
    first = _values([o for o in obs if o.obs_time == obs[0].obs_time])
    assert obs[0].obs_time == datetime(2026, 12, 8, 0, 0, 1, tzinfo=timezone.utc)  # seconds kept
    assert first["wind_speed"].unit == "m/s"
    assert first["wind_speed"].height_m is None   # unknown for this buoy
    assert first["wind_speed"].window_start is None  # averaging window not documented
    assert "wave_height_unspecified" in first     # not called spectral until confirmed
    assert len({o.obs_time for o in obs}) == 12   # 6 hours, half-hourly


def test_erddap_direction_turned_to_true_north():
    # 351 degrees from MAGNETIC north in the file; declination 2026 is
    # -17.25 (west), so from TRUE north it's 333.75.
    fields = [f for f in FIELDS["smartatlantic_erddap"] if f.name == "wind_dir_avg"]
    obs = parse_erddap_csv((FIXTURES / "SMA_st_johns_2026-12-08T00-06.csv").read_text(), SMA, fields, "test")
    assert obs[0].value == pytest.approx(333.75)


def test_declination_wraps_past_north():
    # 5 degrees magnetic is 347.75 true, not -12.25.
    fm = next(f for f in FIELDS["smartatlantic_erddap"] if f.name == "wind_dir_avg")
    assert fm.convert(5, 2026) == pytest.approx(347.75)


def test_declination_for_a_year_not_listed():
    table = ((2025, -17.45), (2026, -17.25))
    assert declination_for(table, 2025) == -17.45
    assert declination_for(table, 2027) == -17.25  # newest known, not a crash on Jan 1
    with pytest.raises(ObsError, match="no magnetic declination for 2020"):
        declination_for(table, 2020)


def test_magnetic_field_needs_a_declination(tmp_path):
    p = tmp_path / "obs_map.yaml"
    p.write_text("""
sources:
  s:
    fields:
      d: {variable: wind_direction, unit_in_file: degree, unit: degrees, magnetic: true}
qc: {}
""")
    with pytest.raises(ObsError, match="no magnetic_declination"):
        load_obs_map(p)


# --- NDBC ----------------------------------------------------------------------------

def test_ndbc_rows():
    obs = parse_ndbc((FIXTURES / "ndbc_44139_2026-12-09.txt").read_text(), BANQ, FIELDS["ndbc_realtime2"], "test")
    newest = _values([o for o in obs if o.obs_time == datetime(2026, 12, 9, 13, 0, tzinfo=timezone.utc)])
    assert newest["wind_speed"].value == 9.0
    assert newest["wind_direction"].value == 240
    assert newest["wave_height_zero_crossing"].value == 3.4
    # DPD holds the significant wave period for this buoy, not the peak.
    assert newest["wave_period_significant"].value == 9
    assert "wave_period_peak" not in newest
    assert len({o.obs_time for o in obs}) == 25  # all NDBC keeps


# --- saving and QC (test database) ---------------------------------------------------

def test_saving_twice_stores_once_and_revisions_update(conn):
    obs = parse_swob(FIXTURES / "2026-12-09-1405-4400139-AUTO-swob.xml", BY_BUOY, FIELDS["eccc_swob"])
    assert save_observations(conn, obs) == (len(obs), 0)
    assert save_observations(conn, obs) == (0, 0)  # the same report again: nothing
    revised = [dataclasses.replace(obs[0], value=11.0)]
    assert save_observations(conn, revised) == (0, 1)  # the source changed one value


def test_qc_pass_writes_verdicts(conn):
    obs = parse_swob(FIXTURES / "2026-12-09-1405-4400139-AUTO-swob.xml", BY_BUOY, FIELDS["eccc_swob"])
    save_observations(conn, obs)
    run_qc(conn, BANQ, "eccc_swob", None, RULES)
    rows = dict(conn.execute(
        "SELECT variable, qc_status FROM observations WHERE site_id = 'banquereau_bank'").fetchall())
    assert rows["wind_speed"] == "ok"
    assert rows["wave_height"] == "ok"
