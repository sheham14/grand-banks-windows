"""Tests for ingest/obsqc.py: one rule per test, with a handful of rows each.

The rows are small hand-made cases (not data), so each answer can be
worked out by hand; the rules' numbers are the real config's.
"""

from datetime import datetime, timedelta, timezone

import pytest

from ingest.observations import load_obs_map
from ingest.obsqc import Row, assess

RULES = load_obs_map()[2]
SITE = (44.24, -57.103333)  # Banquereau Bank
T0 = datetime(2026, 12, 9, 14, 5, tzinfo=timezone.utc)


def _h(n):
    return T0 + timedelta(hours=n)


def _verdicts(rows, source="eccc_swob"):
    return assess(rows, *SITE, RULES, source)


def test_passed_by_source_is_ok():
    v = _verdicts([Row(T0, "wind_speed", 10.0, 100)])
    assert v[(T0, "wind_speed")] == ("ok", None)


def test_no_source_flag_is_unchecked_not_ok():
    # ECCC's guide: no qa_summary = no quality check was done.
    v = _verdicts([Row(T0, "wind_speed", 10.0, None)])
    assert v[(T0, "wind_speed")] == ("unchecked", None)


def test_missing_value():
    v = _verdicts([Row(T0, "wave_height", None, -1)])
    assert v[(T0, "wave_height")] == ("missing", None)


@pytest.mark.parametrize("flag, status, word", [
    (0, "rejected", "Error"), (10, "rejected", "Doubtful"), (-10, "rejected", "Suppressed"),
    (15, "suspect", "Suspect"), (20, "suspect", "Inconsistent"),
])
def test_source_flags(flag, status, word):
    status_got, reason = _verdicts([Row(T0, "wind_speed", 10.0, flag)])[(T0, "wind_speed")]
    assert status_got == status
    assert word in reason


def test_out_of_range_is_rejected():
    status, reason = _verdicts([Row(T0, "wave_height", 31.0, 100)])[(T0, "wave_height")]
    assert status == "rejected"
    assert "outside 0 to 25" in reason


def test_buoy_off_station_rejects_the_whole_report():
    # 0.1 degree of latitude north of its station: 11 km.
    rows = [Row(T0, "buoy_latitude", 44.34, 100), Row(T0, "buoy_longitude", -57.103333, 100),
            Row(T0, "wind_speed", 10.0, 100), Row(T0, "wave_height", 3.8, 100)]
    v = _verdicts(rows)
    assert v[(T0, "wind_speed")][0] == "rejected"
    assert "11.1 km from its station" in v[(T0, "wave_height")][1]


def test_buoy_on_station_is_fine():
    # The real Dec 9 14:05Z position: 1.27 km from the nominal one.
    rows = [Row(T0, "buoy_latitude", 44.24008, 100), Row(T0, "buoy_longitude", -57.0875, 100),
            Row(T0, "wind_speed", 10.0, 100)]
    assert _verdicts(rows)[(T0, "wind_speed")] == ("ok", None)


def test_anemometers_disagreeing():
    # 10.0 vs 12.5 m/s: 2.5 apart, more than 1.5 m/s and more than 15%.
    rows = [Row(T0, "wind_speed", 10.0, 100), Row(T0, "wind_speed_2", 12.5, 100)]
    status, reason = _verdicts(rows)[(T0, "wind_speed")]
    assert status == "suspect"
    assert "anemometers disagree" in reason


def test_anemometers_close_enough():
    # The real Dec 9 14:05Z pair: 36.0 and 38.9 km/h = 10.0 and 10.8 m/s.
    rows = [Row(T0, "wind_speed", 10.0, 100), Row(T0, "wind_speed_2", 10.8, 100)]
    assert _verdicts(rows)[(T0, "wind_speed")] == ("ok", None)


def test_vanes_disagreeing_across_north():
    # 350 and 30 are 40 degrees apart (not 320), in a 10 m/s wind.
    rows = [Row(T0, "wind_speed", 10.0, 100), Row(T0, "wind_speed_2", 10.2, 100),
            Row(T0, "wind_direction", 350.0, 100), Row(T0, "wind_direction_2", 30.0, 100)]
    assert "vanes disagree by 40" in _verdicts(rows)[(T0, "wind_direction")][1]


def test_vanes_ignored_in_light_wind():
    rows = [Row(T0, "wind_speed", 2.0, 100), Row(T0, "wind_speed_2", 2.1, 100),
            Row(T0, "wind_direction", 350.0, 100), Row(T0, "wind_direction_2", 90.0, 100)]
    assert _verdicts(rows)[(T0, "wind_direction")] == ("ok", None)


def test_wave_heights_out_of_proportion():
    rows = [Row(T0, "wave_height", 3.8, 100), Row(T0, "wave_height_zero_crossing", 2.0, 100)]
    assert "ratio 1.90" in _verdicts(rows)[(T0, "wave_height")][1]


def test_real_wave_ratio_passes():
    # Dec 9 14:05Z: spectral 3.8, counted 3.7.
    rows = [Row(T0, "wave_height", 3.8, 100), Row(T0, "wave_height_zero_crossing", 3.7, 100)]
    assert _verdicts(rows)[(T0, "wave_height")] == ("ok", None)


def test_stuck_sensor_is_suspect():
    # 4 hourly reports of exactly 10.0: unchanged for 3 h, the limit.
    rows = [Row(_h(i), "wind_speed", 10.0, 100) for i in range(4)] + [Row(_h(4), "wind_speed", 10.4, 100)]
    v = _verdicts(rows)
    assert all(v[(_h(i), "wind_speed")][0] == "suspect" for i in range(4))
    assert v[(_h(4), "wind_speed")] == ("ok", None)


def test_steady_wind_is_not_a_stuck_vane():
    # The real Nov 5 case: vane 1 at 125 for 4 h, vane 2 moving only
    # 129 to 131. Both saw a steady wind; ECCC passed it, and so do we.
    vane2 = [129, 130, 130, 131]
    rows = [Row(_h(i), "wind_direction", 125.0, 100) for i in range(4)]
    rows += [Row(_h(i), "wind_direction_2", float(v), 100) for i, v in enumerate(vane2)]
    assert _verdicts(rows)[(_h(0), "wind_direction")] == ("ok", None)


def test_vane_stuck_while_the_other_turns():
    # Vane 1 frozen at 125 while vane 2 swings through 40 degrees: stuck.
    vane2 = [120, 135, 150, 160]
    rows = [Row(_h(i), "wind_direction", 125.0, 100) for i in range(4)]
    rows += [Row(_h(i), "wind_direction_2", float(v), 100) for i, v in enumerate(vane2)]
    status, reason = _verdicts(rows)[(_h(0), "wind_direction")]
    assert status == "suspect"
    assert "while the other sensor moved" in reason


def test_three_equal_hours_are_fine():
    rows = [Row(_h(i), "wind_speed", 10.0, 100) for i in range(3)]  # 2 h unchanged
    assert all(s == "ok" for s, _ in _verdicts(rows).values())


def test_calm_seas_are_not_a_stuck_sensor():
    # The real Nov 27 case: 0.9 m for 6 reports (5 h) in steady seas.
    rows = [Row(_h(i), "wave_height", 0.9, 100) for i in range(6)]
    assert all(s == "ok" for s, _ in _verdicts(rows).values())


def test_ndbc_rounding_is_not_a_stuck_sensor():
    # NDBC rounds to whole m/s: 12 m/s for 4 h is ordinary weather.
    rows = [Row(_h(i), "wind_speed", 12.0, None) for i in range(4)]
    assert all(s == "unchecked" for s, _ in _verdicts(rows, "ndbc_realtime2").values())


def test_spike_is_suspect():
    rows = [Row(_h(0), "wave_height", 2.0, 100), Row(_h(1), "wave_height", 4.0, 100),
            Row(_h(2), "wave_height", 2.1, 100)]
    status, reason = _verdicts(rows)[(_h(1), "wave_height")]
    assert status == "suspect"
    assert "spike" in reason


def test_a_step_is_not_a_spike():
    # A front: the wind jumps and stays up. Only a value that goes
    # straight back down is a spike.
    rows = [Row(_h(0), "wind_speed", 5.0, 100), Row(_h(1), "wind_speed", 15.0, 100),
            Row(_h(2), "wind_speed", 15.5, 100)]
    assert _verdicts(rows)[(_h(1), "wind_speed")] == ("ok", None)


def test_reasons_add_up():
    rows = [Row(T0, "wind_speed", 80.0, 15)]  # flagged suspect AND out of range
    status, reason = _verdicts(rows)[(T0, "wind_speed")]
    assert status == "rejected"  # rejected outranks suspect
    assert "outside 0 to 75" in reason
